#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# numeric.py -- L6 NUMERIC lane of the rocke differential harness.
#
# Where L1/L2/L3 (run_diff.py) prove the C engine and the Python engine emit
# byte/structurally-identical IR, L6 proves the *Python-engine* kernel produces
# numerically-correct output on real hardware: build -> compile (comgr) ->
# launch on the gfx950 GPU with torch input tensors -> compare against a torch
# reference within a per-dtype tolerance.
#
# Scope (this lane): "Python-engine kernel vs torch reference". Cross-backend
# C-vs-Python bit-identity is a separate (later) step and is NOT done here.
#
#   canonical build+run path (all from rocke, no hand-rolled hipModuleLaunch):
#     spec  = UniversalGemmSpec(...)              instances/common/gemm_universal.py
#     kern  = build_universal_gemm(spec, arch)    instances/common/gemm_universal.py
#     art   = compile_kernel(kern, arch=...)      helpers/compile.py  -> .hsaco
#     sig   = gemm_args_signature()               helpers/manifest.py
#     L     = KernelLauncher(hsaco, name, sig)    runtime/launcher.py
#     L(values, config=LaunchConfig(grid,block))  runtime/launcher.py (fenced)
#
#   GEMM ABI (authoritative source: instances/common/manifest_runner/gemm.py):
#     args  : (A_ptr, B_ptr, C_ptr, M:i32, N:i32, K:i32)
#     layout: RCR -- A is (M,K) row-major, B is (N,K) row-major (== B^T col-major),
#             C is (M,N) row-major.  reference = A @ B.T
#     grid  : grid_order "NM" (universal-GEMM default) ->
#             gx = ceil(N/block_n), gy = ceil(M/block_m), gz = 1
#     block : (block_size, 1, 1)
#
# NOTE: launching a kernel needs GPU access. If plain python cannot see the
# GPU, run under passwordless sudo with -E so PYTHONPATH survives, e.g.
#     sudo -n -E "$(command -v python)" \
#         <rocke/platform>/tests/instances/differential/numeric.py
# (build/compile via comgr does NOT need the GPU; only the launch does.)
#
# Build artifacts / dashboards go to /tmp.  No git operations.

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROCKE = HERE.parents[2]  # rocKE root (differential -> instances -> tests -> rocKE)
PYROOT = ROCKE / "python"  # holds rocke
if str(PYROOT) not in sys.path:
    sys.path.insert(0, str(PYROOT))

TMP = Path(tempfile.gettempdir()) / "rocke_numeric"
TMP.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------
# Per-dtype tolerance table
# ---------------------------------------------------------------------
#
# rtol/atol are applied as: pass iff max over elems of
#   |out - ref| <= atol + rtol * |ref|
# i.e. the numpy/torch allclose convention, reported as a single worst-case
# margin so a config that "just" passes is visible.
#
# The inputs are drawn from a small symmetric range (see _make_inputs) so the
# accumulation magnitude is bounded; these tolerances are calibrated against
# that. fp16/bf16 MFMA accumulates in fp32 (dtype_acc="fp32") then rounds the
# store to the I/O dtype, so the dominant error is a single output-rounding
# step plus input quantization, not catastrophic accumulation.
@dataclass(frozen=True)
class Tol:
    rtol: float
    atol: float


TOL: Dict[str, Tol] = {
    "fp32": Tol(rtol=1e-5, atol=1e-6),
    "fp16": Tol(rtol=1e-2, atol=1e-2),
    "bf16": Tol(rtol=1.5e-2, atol=1e-2),
    # fp64 computes natively; each elementwise op rounds like the reference, so
    # only reassociation in reductions contributes error (see _ROW_TOL_FP64).
    "fp64": Tol(rtol=1e-12, atol=1e-12),
}


# ---------------------------------------------------------------------
# GEMM config table
# ---------------------------------------------------------------------
@dataclass(frozen=True)
class GemmCfg:
    name: str
    m: int
    n: int
    k: int
    dtype: str  # "fp16" | "bf16"
    tile_m: int
    tile_n: int
    tile_k: int
    warp_m: int
    warp_n: int
    warp_tile_m: int = 16
    warp_tile_n: int = 16
    warp_tile_k: int = 16
    pipeline: str = "compv3"
    epilogue: str = "default"
    block_size: int = 0  # 0 -> derived warp_m*warp_n*wave_size
    batch: int = 0  # 0 -> non-batched; >0 -> batched GEMM (block_id_z = batch)
    # Padding (partial-tile) trait flags. Must be set whenever the matching
    # dim (M/N/K) is NOT a multiple of the tile, else the kernel reads/writes
    # the partial tile out of bounds (the masked load/store path is gated on
    # these flags -- see gemm_universal _store_masked / pad_n/pad_m guards).
    pad_m: bool = False
    pad_n: bool = False
    pad_k: bool = False
    # Documented known-unimplemented path: when set, a numeric DRIFT is
    # reported as XFAIL (expected) instead of a spurious red.
    xfail: str = ""


# The first three reuse the *valid, non-batched* shapes sampled by
# tests/parity/gemm_emit.py (configs 0, 3, 4 there); the rest add dtype
# (bf16) and shape coverage on the supported 16x16x16 MFMA atom. Shapes are
# kept multiples of the tile so no padding path is exercised by this lane
# (padding correctness is a separate axis).
GEMM_CONFIGS: List[GemmCfg] = [
    # gemm_emit cfg0: 128x128x32, compv3/default, fp16
    GemmCfg("emit0_fp16_128t", 512, 512, 256, "fp16", 128, 128, 32, 2, 2),
    # gemm_emit cfg3: 128x256x64, mem/default, fp16
    GemmCfg(
        "emit3_fp16_128x256", 512, 512, 256, "fp16", 128, 256, 64, 4, 1, pipeline="mem"
    ),
    # gemm_emit cfg4: 64x64x64, compv3/cshuffle, fp16
    GemmCfg(
        "emit4_fp16_64t", 256, 256, 128, "fp16", 64, 64, 64, 1, 1, epilogue="cshuffle"
    ),
    # bf16 variants on the supported atom
    GemmCfg("bf16_128t", 512, 512, 256, "bf16", 128, 128, 32, 2, 2),
    GemmCfg(
        "bf16_cshuffle_128t",
        384,
        256,
        192,
        "bf16",
        128,
        128,
        32,
        2,
        2,
        epilogue="cshuffle",
    ),
    # non-square / odd-ish (still tile-aligned) shapes, fp16
    GemmCfg("fp16_skinny_n", 1024, 128, 512, "fp16", 128, 128, 32, 2, 2),
    GemmCfg("fp16_tall_m", 2048, 256, 256, "fp16", 128, 128, 32, 2, 2),
    # --- batched GEMM (block_id_z is the batch index, +stride_a/b/c args) ---
    # gemm_emit "cfg5"-style batched shape: small per-batch GEMM, batch>1 so
    # the z grid axis + per-batch pointer-offset arithmetic is exercised.
    GemmCfg(
        "batched_fp16_b4",
        256,
        256,
        128,
        "fp16",
        64,
        64,
        64,
        1,
        1,
        epilogue="cshuffle",
        batch=4,
    ),
    GemmCfg(
        "batched_bf16_b8",
        128,
        128,
        64,
        "bf16",
        64,
        64,
        64,
        1,
        1,
        epilogue="cshuffle",
        batch=8,
    ),
    # --- padded / non-tile-aligned shapes (exercise the GEMM pad path) ---
    # M, N, K are deliberately NOT multiples of the tile so the partial-tile
    # masked load/store path runs; reference is the same A @ B.T.
    GemmCfg("pad_fp16_m_ragged", 500, 512, 256, "fp16", 128, 128, 32, 2, 2, pad_m=True),
    GemmCfg("pad_fp16_n_ragged", 512, 300, 256, "fp16", 128, 128, 32, 2, 2, pad_n=True),
    GemmCfg(
        "pad_fp16_k_ragged",
        512,
        512,
        200,
        "fp16",
        128,
        128,
        32,
        2,
        2,
        pad_k=True,
    ),
    GemmCfg(
        "pad_fp16_all_ragged",
        260,
        130,
        144,
        "fp16",
        64,
        64,
        64,
        1,
        1,
        epilogue="cshuffle",
        pad_m=True,
        pad_n=True,
        pad_k=True,
    ),
    GemmCfg(
        "pad_bf16_all_ragged",
        300,
        200,
        176,
        "bf16",
        128,
        128,
        32,
        2,
        2,
        pad_m=True,
        pad_n=True,
        pad_k=True,
    ),
    # K-aligned partial M & N (K multiple of block_k): proves the
    # pad_m+pad_n combo independently of the K-tail path.
    GemmCfg(
        "pad_fp16_mn_ragged",
        260,
        136,
        128,
        "fp16",
        64,
        64,
        64,
        1,
        1,
        epilogue="cshuffle",
        pad_m=True,
        pad_n=True,
    ),
    # Same partial M & N but on the DIRECT (default) epilogue, whose
    # _store_masked is element-granular (no vec-alignment precondition):
    # N=130 is allowed here.
    GemmCfg(
        "pad_fp16_mn_ragged_direct",
        260,
        130,
        128,
        "fp16",
        128,
        128,
        32,
        2,
        2,
        pad_m=True,
        pad_n=True,
    ),
]


# ---------------------------------------------------------------------
# Result record
# ---------------------------------------------------------------------
@dataclass
class NumericResult:
    family: str
    name: str
    status: str  # GREEN | DRIFT | REJECTED | BUILD_FAIL | LAUNCH_FAIL
    dtype: str = ""
    shape: Tuple[int, ...] = ()
    max_abs_diff: float = 0.0
    max_rel_diff: float = 0.0
    rtol: float = 0.0
    atol: float = 0.0
    margin: float = 0.0  # worst (|d| - (atol+rtol|ref|)); <=0 => pass
    detail: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def passed(self) -> bool:
        return self.status == "GREEN"


# ---------------------------------------------------------------------
# torch helpers
# ---------------------------------------------------------------------
def _torch_dtype(torch, dtype: str):
    return {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
        "fp64": torch.float64,
    }[dtype]


def _ref_dtype(torch, td):
    """Reference compute dtype: float64 for fp64 I/O, float32 otherwise."""
    return torch.float64 if td == torch.float64 else torch.float32


def _make_inputs(torch, m: int, n: int, k: int, dtype: str, seed: int = 0xC0FFEE):
    """Deterministic RCR inputs: A (M,K) row-major, B (N,K) row-major.

    Values are drawn from a small symmetric integer-ish range and scaled so
    fp16/bf16 round-trips are well-behaved but the test still exercises real
    (non-degenerate) accumulation. Fixed seed makes the run repeatable.
    """
    torch.manual_seed(seed)
    td = _torch_dtype(torch, dtype)
    dev = "cuda"
    # small magnitudes keep the reference within fp16/bf16 representable range
    A = (
        torch.randint(-4, 5, (m, k), device=dev, dtype=torch.int32).to(torch.float32)
        * 0.5
    ).to(td)
    B = (
        torch.randint(-4, 5, (n, k), device=dev, dtype=torch.int32).to(torch.float32)
        * 0.5
    ).to(td)
    return A, B


def _compare(torch, out, ref, tol: Tol) -> Tuple[float, float, float]:
    """Return (max_abs_diff, max_rel_diff, worst allclose margin).

    ``out`` is compared in ``ref``'s dtype (float32, or float64 for fp64).
    """
    diff = (out.to(ref.dtype) - ref).abs()
    max_abs = float(diff.max().item())
    denom = ref.abs().clamp_min(1e-12)
    max_rel = float((diff / denom).max().item())
    # allclose margin: |d| - (atol + rtol*|ref|), worst (max) over elems
    allowed = tol.atol + tol.rtol * ref.abs()
    margin = float((diff - allowed).max().item())
    return max_abs, max_rel, margin


# ---------------------------------------------------------------------
# GEMM lane
# ---------------------------------------------------------------------
def _build_gemm_spec(cfg: GemmCfg):
    from rocke.instances.common.gemm_universal import (
        DataSpec,
        TileSpec,
        TraitSpec,
        UniversalGemmSpec,
    )

    return UniversalGemmSpec(
        name=cfg.name,
        tile=TileSpec(
            tile_m=cfg.tile_m,
            tile_n=cfg.tile_n,
            tile_k=cfg.tile_k,
            warp_m=cfg.warp_m,
            warp_n=cfg.warp_n,
            warp_k=1,
            warp_tile_m=cfg.warp_tile_m,
            warp_tile_n=cfg.warp_tile_n,
            warp_tile_k=cfg.warp_tile_k,
        ),
        trait=TraitSpec(
            pipeline=cfg.pipeline,
            epilogue=cfg.epilogue,
            pad_m=cfg.pad_m,
            pad_n=cfg.pad_n,
            pad_k=cfg.pad_k,
        ),
        data=DataSpec(
            dtype_a=cfg.dtype,
            dtype_b=cfg.dtype,
            dtype_c=cfg.dtype,
            dtype_acc="fp32",
            layout="RCR",
        ),
        wave_size=64,
        block_size=cfg.block_size,
        batched=cfg.batch > 0,
    )


def run_gemm_config(cfg: GemmCfg, arch: str = "gfx950") -> NumericResult:
    import torch

    from rocke.core.arch import ArchTarget
    from rocke.helpers.compile import compile_kernel
    from rocke.helpers.manifest import gemm_args_signature
    from rocke.instances import GemmPipelinePolicy
    from rocke.instances.common.gemm_universal import build_universal_gemm
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig

    res = NumericResult(
        family="gemm",
        name=cfg.name,
        status="GREEN",
        dtype=cfg.dtype,
        shape=(cfg.m, cfg.n, cfg.k),
    )
    tol = TOL[cfg.dtype]
    res.rtol, res.atol = tol.rtol, tol.atol

    spec = _build_gemm_spec(cfg)

    # Validate first so an unsupported (spec,arch) is reported as a faithful
    # REJECTED rather than a crash -- parallels run_diff's BOTH_REJECTED.
    target = ArchTarget.from_gfx(arch)
    try:
        vr = GemmPipelinePolicy().validate(target, spec)
    except Exception as e:  # noqa: BLE001
        res.status = "REJECTED"
        res.detail = f"validate raised: {e}"
        return res
    if not vr.ok:
        res.status = "REJECTED"
        res.detail = f"validate: {vr.reason}"
        return res

    # Build + compile (comgr) -- no GPU needed for this part.
    try:
        kern = build_universal_gemm(spec, arch=arch)
        art = compile_kernel(kern, arch=arch)
    except Exception as e:  # noqa: BLE001
        res.status = "BUILD_FAIL"
        res.detail = f"build/compile raised: {e}"
        return res
    res.extra["kernel_name"] = art.kernel_name
    res.extra["hsaco_bytes"] = art.hsaco_bytes

    # Launch grid: universal-GEMM "NM" grid order -> gx=ceil(N/bn),
    # gy=ceil(M/bm). For ragged (non-tile-aligned) shapes the ceil-div
    # spawns the extra partial-tile CTA, exercising the masked load/store
    # (pad) path; the reference is the exact A @ B.T either way.
    gx = (cfg.n + cfg.tile_n - 1) // cfg.tile_n
    gy = (cfg.m + cfg.tile_m - 1) // cfg.tile_m
    block = (int(spec.block_size), 1, 1)
    td = _torch_dtype(torch, cfg.dtype)

    if cfg.batch > 0:
        # Batched: A (Z,M,K), B (Z,N,K), C (Z,M,N) contiguous; per-batch
        # element strides = M*K / N*K / M*N. block_id_z indexes the batch.
        bsz = cfg.batch
        torch.manual_seed(0xC0FFEE)
        A = (
            torch.randint(
                -4, 5, (bsz, cfg.m, cfg.k), device="cuda", dtype=torch.int32
            ).to(torch.float32)
            * 0.5
        ).to(td)
        B = (
            torch.randint(
                -4, 5, (bsz, cfg.n, cfg.k), device="cuda", dtype=torch.int32
            ).to(torch.float32)
            * 0.5
        ).to(td)
        C = torch.zeros((bsz, cfg.m, cfg.n), device="cuda", dtype=td)
        ref_f32 = torch.bmm(A.to(torch.float32), B.to(torch.float32).transpose(1, 2))
        grid = (gx, gy, bsz)
        # ABI param order: A,B,C,M,N,K,stride_a,stride_b,stride_c (i32 elems)
        sig = gemm_args_signature() + [
            {"name": "stride_a", "type": "i32", "size_bytes": 4},
            {"name": "stride_b", "type": "i32", "size_bytes": 4},
            {"name": "stride_c", "type": "i32", "size_bytes": 4},
        ]
        values = {
            "A": A,
            "B": B,
            "C": C,
            "M": cfg.m,
            "N": cfg.n,
            "K": cfg.k,
            "stride_a": cfg.m * cfg.k,
            "stride_b": cfg.n * cfg.k,
            "stride_c": cfg.m * cfg.n,
        }
    else:
        A, B = _make_inputs(torch, cfg.m, cfg.n, cfg.k, cfg.dtype)
        C = torch.zeros((cfg.m, cfg.n), device="cuda", dtype=td)
        ref_f32 = A.to(torch.float32) @ B.to(torch.float32).t()
        grid = (gx, gy, 1)
        sig = gemm_args_signature()
        values = {"A": A, "B": B, "C": C, "M": cfg.m, "N": cfg.n, "K": cfg.k}

    try:
        launcher = KernelLauncher(
            hsaco=art.hsaco, kernel_name=art.kernel_name, signature=sig
        )
        launcher(values, config=LaunchConfig(grid=grid, block=block, fence=True))
        torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001
        res.status = "LAUNCH_FAIL"
        res.detail = f"launch raised: {e}"
        return res

    max_abs, max_rel, margin = _compare(torch, C, ref_f32, tol)
    res.max_abs_diff = max_abs
    res.max_rel_diff = max_rel
    res.margin = margin
    ok = margin <= 0.0 and math.isfinite(margin)
    if ok:
        res.status = "GREEN"
    elif cfg.xfail:
        res.status = "XFAIL"
    else:
        res.status = "DRIFT"
    xnote = f" XFAIL[{cfg.xfail}]" if (cfg.xfail and not ok) else ""
    res.detail = (
        f"grid={grid} block={block} "
        f"max_abs={max_abs:.3e} max_rel={max_rel:.3e} "
        f"rtol={tol.rtol:.0e} atol={tol.atol:.0e} margin={margin:.3e}{xnote}"
    )
    return res


# ---------------------------------------------------------------------
# Elementwise lane (second family, proves the harness generalizes)
# ---------------------------------------------------------------------
# dtype here is the rocke elementwise spec dtype ("f16"/"bf16"); the harness
# TOL table is keyed by "fp16"/"bf16" so we map at compare time.
@dataclass(frozen=True)
class ElemCfg:
    name: str
    n: int  # numel (kept a multiple of block_size*vec -> fast path, no remainder)
    op: str  # binary: add|sub|mul|max|min   unary: relu|silu|...
    dtype: str  # "f16" | "bf16" | "f64"
    block_size: int = 256
    vec: int = 8


# numel = block_size*vec*<tiles>; 256*8 = 2048 elems/block.
ELEM_CONFIGS: List[ElemCfg] = [
    ElemCfg("add_f16_128k", 2048 * 64, "add", "f16"),
    ElemCfg("mul_f16_128k", 2048 * 64, "mul", "f16"),
    ElemCfg("max_f16_128k", 2048 * 64, "max", "f16"),
    ElemCfg("relu_f16_128k", 2048 * 64, "relu", "f16"),
    ElemCfg("tanh_f16_128k", 2048 * 64, "tanh", "f16"),
    ElemCfg("add_bf16_128k", 2048 * 64, "add", "bf16"),
    ElemCfg("silu_bf16_128k", 2048 * 64, "silu", "bf16"),
    ElemCfg("tanh_bf16_128k", 2048 * 64, "tanh", "bf16"),
    # f64: native f64 ops only, vec=2 (256*2 = 512 elems/block).
    ElemCfg("add_f64_128k", 2048 * 64, "add", "f64", vec=2),
    ElemCfg("sub_f64_128k", 2048 * 64, "sub", "f64", vec=2),
    ElemCfg("mul_f64_128k", 2048 * 64, "mul", "f64", vec=2),
    ElemCfg("min_f64_128k", 2048 * 64, "min", "f64", vec=2),
    ElemCfg("relu_f64_128k", 2048 * 64, "relu", "f64", vec=2),
    ElemCfg("abs_f64_128k", 2048 * 64, "abs", "f64", vec=2),
]

# map spec dtype -> TOL-table key
_ELEM_TOL_KEY = {"f16": "fp16", "bf16": "bf16", "f64": "fp64"}


def _torch_elementwise_ref(torch, op: str, A, B):
    """Reference for one elementwise op, computed in fp32 (fp64 for fp64 I/O)."""
    rd = _ref_dtype(torch, A.dtype)
    a = A.to(rd)
    if op == "add":
        return a + B.to(rd)
    if op == "sub":
        return a - B.to(rd)
    if op == "mul":
        return a * B.to(rd)
    if op == "max":
        return torch.fmax(a, B.to(rd))
    if op == "min":
        return torch.fmin(a, B.to(rd))
    if op == "relu":
        return torch.fmax(a, torch.zeros_like(a))
    if op == "silu":
        return a * torch.sigmoid(a)
    if op == "neg":
        return -a
    if op == "abs":
        return a.abs()
    if op == "tanh":
        return torch.tanh(a)
    if op == "sigmoid":
        return torch.sigmoid(a)
    raise ValueError(f"no torch reference for elementwise op {op!r}")


def run_elementwise_config(cfg: ElemCfg, arch: str = "gfx950") -> NumericResult:
    """Second family lane: build+launch an elementwise kernel, compare vs a
    torch reference. Proves the harness generalizes beyond GEMM."""
    import torch

    from rocke.helpers.compile import compile_kernel
    from rocke.instances.common.elementwise import (
        ElementwiseSpec,
        build_elementwise,
        elementwise_grid,
        elementwise_signature,
        is_valid_spec,
    )

    tol_key = _ELEM_TOL_KEY.get(cfg.dtype, cfg.dtype)
    res = NumericResult(
        family="elementwise",
        name=cfg.name,
        status="GREEN",
        dtype=tol_key,
        shape=(cfg.n,),
    )
    tol = TOL[tol_key]
    res.rtol, res.atol = tol.rtol, tol.atol

    spec = ElementwiseSpec(
        op=cfg.op,
        dtype=cfg.dtype,
        block_size=cfg.block_size,
        vec=cfg.vec,
        name=f"ew_{cfg.name}",
    )
    ok, reason = is_valid_spec(spec)
    if not ok:
        res.status = "REJECTED"
        res.detail = f"is_valid_spec: {reason}"
        return res

    try:
        kern = build_elementwise(spec)
        art = compile_kernel(kern, arch=arch)
    except Exception as e:  # noqa: BLE001
        res.status = "BUILD_FAIL"
        res.detail = f"build/compile raised: {e}"
        return res
    res.extra["kernel_name"] = art.kernel_name
    res.extra["hsaco_bytes"] = art.hsaco_bytes

    td = _torch_dtype(torch, tol_key)
    torch.manual_seed(0xC0FFEE)
    input_device = "cpu" if cfg.op == "tanh" else "cuda"
    if td == torch.float64:
        A = torch.randn((cfg.n,), device=input_device, dtype=td)
    else:
        A = (
            torch.randint(-4, 5, (cfg.n,), device=input_device, dtype=torch.int32).to(
                torch.float32
            )
            * 0.5
        ).to(td)
    if cfg.op == "tanh":
        edge_values = torch.tensor(
            [
                -float("inf"),
                -100.0,
                -10.0,
                -1.0,
                -0.0,
                0.0,
                1.0,
                10.0,
                100.0,
                float("inf"),
                float("nan"),
            ],
            device="cpu",
            dtype=torch.float32,
        ).to(td)
        A[: edge_values.numel()] = edge_values
        reference = _torch_elementwise_ref(torch, cfg.op, A, None)
        A = A.to(device="cuda")
    is_binary = spec.is_binary()
    B = None
    if is_binary and td == torch.float64:
        B = torch.randn((cfg.n,), device="cuda", dtype=td)
    elif is_binary:
        B = (
            torch.randint(-4, 5, (cfg.n,), device="cuda", dtype=torch.int32).to(
                torch.float32
            )
            * 0.5
        ).to(td)
    C = torch.empty((cfg.n,), device="cuda", dtype=td)

    ref = (
        reference
        if cfg.op == "tanh"
        else _torch_elementwise_ref(torch, cfg.op, A, B if is_binary else None)
    )

    grid = elementwise_grid(cfg.n, spec)
    block = (spec.block_size, 1, 1)
    sig = elementwise_signature(spec)
    values: Dict[str, Any] = {"A": A, "C": C, "N": cfg.n}
    if is_binary:
        values["B"] = B
    try:
        from rocke.runtime.launcher import KernelLauncher, LaunchConfig

        launcher = KernelLauncher(
            hsaco=art.hsaco, kernel_name=art.kernel_name, signature=sig
        )
        launcher(values, config=LaunchConfig(grid=grid, block=block, fence=True))
        torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001
        res.status = "LAUNCH_FAIL"
        res.detail = f"launch raised: {e}"
        return res

    compare_actual = C
    compare_reference = ref
    if cfg.op == "tanh":
        compare_actual = C.cpu()
        actual_nan = torch.isnan(compare_actual)
        reference_nan = torch.isnan(ref)
        if not torch.equal(actual_nan, reference_nan):
            res.status = "DRIFT"
            res.detail = "tanh NaN classification mismatch"
            return res
        zero_mask = ref == 0
        if not torch.equal(
            torch.signbit(compare_actual[zero_mask]),
            torch.signbit(ref[zero_mask]),
        ):
            res.status = "DRIFT"
            res.detail = "tanh signed-zero mismatch"
            return res
        compare_actual = compare_actual[~reference_nan]
        compare_reference = ref[~reference_nan]

    max_abs, max_rel, margin = _compare(torch, compare_actual, compare_reference, tol)
    res.max_abs_diff = max_abs
    res.max_rel_diff = max_rel
    res.margin = margin
    res.status = "GREEN" if margin <= 0.0 and math.isfinite(margin) else "DRIFT"
    res.detail = (
        f"op={cfg.op} grid={grid} block={block} "
        f"max_abs={max_abs:.3e} max_rel={max_rel:.3e} margin={margin:.3e}"
    )
    return res


# ---------------------------------------------------------------------
# Direct f32 tanh lane (ElementwiseSpec exposes only f16/bf16 I/O)
# ---------------------------------------------------------------------
def _build_tanh_f32_kernel(block_size: int = 64):
    from rocke.core.ir import F32, I32, IRBuilder, PtrType

    b = IRBuilder("tanh_f32_direct")
    b.kernel.attrs["max_workgroup_size"] = block_size
    A = b.param("A", PtrType(F32, "global"), readonly=True, align=4)
    C = b.param("C", PtrType(F32, "global"), writeonly=True, align=4)
    N = b.param("N", I32)
    idx = b.add(b.mul(b.block_id_x(), b.const_i32(block_size)), b.thread_id_x())
    with b.scf_if(b.cmp_lt(idx, N)):
        x = b.global_load_f32(A, idx)
        b.global_store(C, idx, b.tanh(x), align=4)
    return b.kernel


def run_tanh_f32_direct(arch: str = "gfx950") -> NumericResult:
    """Build and launch a direct f32 tanh kernel, including tiny bit checks."""
    import torch

    from rocke.helpers import SignatureBuilder
    from rocke.helpers.compile import compile_kernel
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig

    input_values = np.array(
        [
            -np.inf,
            -10.0,
            -1.0,
            -0.0,
            0.0,
            1.0,
            10.0,
            np.inf,
            np.nan,
            np.nextafter(np.float32(0.625), np.float32(0.0)),
            np.float32(0.625),
            np.nextafter(np.float32(0.625), np.float32(np.inf)),
            -np.nextafter(np.float32(0.625), np.float32(0.0)),
            -np.float32(0.625),
            -np.nextafter(np.float32(0.625), np.float32(np.inf)),
            np.float32(2.0**-27),
            -np.float32(2.0**-27),
            np.float32(2.0**-26),
            -np.float32(2.0**-26),
            np.finfo(np.float32).tiny,
            -np.finfo(np.float32).tiny,
            np.nextafter(np.float32(0.0), np.float32(1.0)),
            -np.nextafter(np.float32(0.0), np.float32(1.0)),
        ],
        dtype=np.float32,
    )
    n = int(input_values.size)
    block_size = 64
    tol = TOL["fp32"]
    res = NumericResult(
        family="elementwise",
        name="tanh_f32_direct",
        status="GREEN",
        dtype="fp32",
        shape=(n,),
        rtol=tol.rtol,
        atol=tol.atol,
    )

    try:
        art = compile_kernel(_build_tanh_f32_kernel(block_size), arch=arch)
    except Exception as e:  # noqa: BLE001
        res.status = "BUILD_FAIL"
        res.detail = f"build/compile raised: {e}"
        return res
    res.extra["kernel_name"] = art.kernel_name
    res.extra["hsaco_bytes"] = art.hsaco_bytes

    host_input = torch.from_numpy(input_values.copy())
    device_input = host_input.to(device="cuda")
    device_output = torch.empty_like(device_input)
    reference = torch.from_numpy(np.tanh(input_values))
    signature = (
        SignatureBuilder().ptr("A", "f32").ptr("C", "f32").scalar("N", "i32").build()
    )
    grid = ((n + block_size - 1) // block_size, 1, 1)
    block = (block_size, 1, 1)
    try:
        launcher = KernelLauncher(
            hsaco=art.hsaco, kernel_name=art.kernel_name, signature=signature
        )
        launcher(
            {"A": device_input, "C": device_output, "N": n},
            config=LaunchConfig(grid=grid, block=block, fence=True),
        )
        torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001
        res.status = "LAUNCH_FAIL"
        res.detail = f"launch raised: {e}"
        return res

    host_output = device_output.cpu()
    actual_nan = torch.isnan(host_output)
    reference_nan = torch.isnan(reference)
    if not torch.equal(actual_nan, reference_nan):
        res.status = "DRIFT"
        res.detail = "direct f32 tanh NaN classification mismatch"
        return res

    input_bits = input_values.view(np.uint32)
    zero_indices = np.flatnonzero((input_bits & np.uint32(0x7FFFFFFF)) == 0)
    if not torch.equal(
        torch.signbit(host_output[zero_indices.tolist()]),
        torch.signbit(host_input[zero_indices.tolist()]),
    ):
        res.status = "DRIFT"
        res.detail = "direct f32 tanh signed-zero mismatch"
        return res

    tiny_indices = np.arange(n - 8, n)
    output_bits = host_output.numpy().view(np.uint32)
    if not np.array_equal(output_bits[tiny_indices], input_bits[tiny_indices]):
        res.status = "DRIFT"
        res.detail = "direct f32 tanh tiny-value bit mismatch"
        return res

    finite = ~reference_nan
    max_abs, max_rel, margin = _compare(
        torch, host_output[finite], reference[finite], tol
    )
    res.max_abs_diff = max_abs
    res.max_rel_diff = max_rel
    res.margin = margin
    res.status = "GREEN" if margin <= 0.0 and math.isfinite(margin) else "DRIFT"
    res.detail = (
        f"grid={grid} block={block} tiny_bits=exact "
        f"max_abs={max_abs:.3e} max_rel={max_rel:.3e} margin={margin:.3e}"
    )
    return res


# ---------------------------------------------------------------------
# Row-norm / reduce lane (layernorm2d, rmsnorm2d, reduce2d)
# ---------------------------------------------------------------------
# These are one-CTA-per-row kernels (grid = (M,1,1), block = (block_size,
# 1,1)) over an (M, N) activation tensor with N == n_per_block (one CTA
# covers a full row). The spec dtype is "f16"/"bf16"; the TOL table is
# keyed "fp16"/"bf16" so we map at compare time.
#
# Tolerance note: layernorm/rmsnorm divide by a per-row inv_std/inv_rms
# whose magnitude depends on the row variance; relative error in that
# single reciprocal-sqrt dominates, so the per-element rtol below is
# looser than the GEMM table (and matches the manifest_runner's own
# verify thresholds in manifest_runner/simple_ops.py).
@dataclass(frozen=True)
class RowCfg:
    name: str
    family: str  # "layernorm2d" | "rmsnorm2d" | "reduce2d"
    m: int
    n: int  # == n_per_block
    dtype: str  # "f16" | "bf16" | "f64" (reduce2d only)
    op: str = ""  # reduce only: sum|max|min|mean
    block_size: int = 256
    vec: int = 8


ROW_CONFIGS: List[RowCfg] = [
    # layernorm2d
    RowCfg("ln_f16_512x4096", "layernorm2d", 512, 4096, "f16"),
    RowCfg("ln_bf16_512x4096", "layernorm2d", 512, 4096, "bf16"),
    RowCfg("ln_f16_1024x2048", "layernorm2d", 1024, 2048, "f16"),
    # rmsnorm2d
    RowCfg("rms_f16_512x4096", "rmsnorm2d", 512, 4096, "f16"),
    RowCfg("rms_bf16_512x4096", "rmsnorm2d", 512, 4096, "bf16"),
    RowCfg("rms_f16_1024x2048", "rmsnorm2d", 1024, 2048, "f16"),
    # reduce2d (sum / max / mean over the N axis)
    RowCfg("red_sum_f16_512x4096", "reduce2d", 512, 4096, "f16", op="sum"),
    RowCfg("red_max_f16_512x4096", "reduce2d", 512, 4096, "f16", op="max"),
    RowCfg("red_mean_f16_512x4096", "reduce2d", 512, 4096, "f16", op="mean"),
    RowCfg("red_sum_bf16_512x4096", "reduce2d", 512, 4096, "bf16", op="sum"),
    # reduce2d f64 (native f64 accumulate, vec=2); min takes the wave-XOR prologue.
    RowCfg("red_sum_f64_512x4096", "reduce2d", 512, 4096, "f64", op="sum", vec=2),
    RowCfg("red_max_f64_512x4096", "reduce2d", 512, 4096, "f64", op="max", vec=2),
    RowCfg("red_mean_f64_512x4096", "reduce2d", 512, 4096, "f64", op="mean", vec=2),
    RowCfg("red_min_f64_512x4096", "reduce2d", 512, 4096, "f64", op="min", vec=2),
]

# Per-family tolerance overrides. layernorm/rmsnorm carry a divide by a
# per-row reciprocal so they get a looser rtol than the elementwise table.
_ROW_TOL: Dict[str, Tol] = {
    "layernorm2d": Tol(rtol=2e-1, atol=1e-1),
    "rmsnorm2d": Tol(rtol=5e-2, atol=5e-3),
    # reduce sum over 4096 f16 terms: each add quantizes, error grows ~sqrt(N);
    # keep an absolute floor proportional to N and a modest rtol.
    "reduce2d": Tol(rtol=5e-2, atol=5e-2),
}
# fp64 reduce: only the summation order differs from the reference, so the
# error is ~N * eps64 * max|partial| (well under 1e-10 for these shapes).
_ROW_TOL_FP64 = Tol(rtol=1e-10, atol=1e-10)


def _row_tol(cfg: RowCfg) -> Tol:
    if cfg.dtype == "f64":
        return _ROW_TOL_FP64
    return _ROW_TOL[cfg.family]


def run_row_config(cfg: RowCfg, arch: str = "gfx950") -> NumericResult:
    """Build+launch one row-norm / reduce kernel, compare vs a torch ref."""
    import torch

    from rocke.helpers.compile import compile_kernel
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig

    tol_key = _ELEM_TOL_KEY.get(cfg.dtype, cfg.dtype)
    res = NumericResult(
        family=cfg.family,
        name=cfg.name,
        status="GREEN",
        dtype=tol_key,
        shape=(cfg.m, cfg.n),
    )
    tol = _row_tol(cfg)
    res.rtol, res.atol = tol.rtol, tol.atol

    td = _torch_dtype(torch, tol_key)
    eps = 1e-5

    # --- build spec + kernel for the requested family ---
    try:
        # Thread the running arch's wave size into the row-reduction specs so the
        # cross-wave fold matches the hardware wavefront (wave32 on RDNA, wave64
        # on CDNA). Defaulting to 64 on a wave32 part does a cross-half butterfly
        # over lanes that do not exist and miscounts the waves per CTA, dropping
        # partials -> wrong reduction.
        from rocke.core.arch import ArchTarget as _ArchTarget

        _wave = _ArchTarget.from_gfx(arch).wave_size
        if cfg.family == "layernorm2d":
            from rocke.instances.common.layernorm2d import (
                LayerNorm2DSpec,
                build_layernorm2d,
                is_valid_spec,
                layernorm2d_grid,
                layernorm2d_signature,
            )

            spec = LayerNorm2DSpec(
                n_per_block=cfg.n,
                block_size=cfg.block_size,
                vec=cfg.vec,
                dtype=cfg.dtype,
                wave_size=_wave,
            )
            ok, reason = is_valid_spec(spec, arch=arch)
            builder, grid_fn, sig_fn = (
                build_layernorm2d,
                layernorm2d_grid,
                layernorm2d_signature,
            )
        elif cfg.family == "rmsnorm2d":
            from rocke.instances.common.rmsnorm2d import (
                RMSNorm2DSpec,
                build_rmsnorm2d,
                is_valid_spec,
                rmsnorm2d_grid,
                rmsnorm2d_signature,
            )

            spec = RMSNorm2DSpec(
                n_per_block=cfg.n,
                block_size=cfg.block_size,
                vec=cfg.vec,
                dtype=cfg.dtype,
                wave_size=_wave,
            )
            ok, reason = is_valid_spec(spec, arch=arch)
            builder, grid_fn, sig_fn = (
                build_rmsnorm2d,
                rmsnorm2d_grid,
                rmsnorm2d_signature,
            )
        elif cfg.family == "reduce2d":
            from rocke.instances.common.reduce import (
                Reduce2DSpec,
                build_reduce2d,
                is_valid_spec,
                reduce2d_grid,
                reduce2d_signature,
            )

            spec = Reduce2DSpec(
                n_per_block=cfg.n,
                op=cfg.op,
                block_size=cfg.block_size,
                vec=cfg.vec,
                dtype=cfg.dtype,
                wave_size=_wave,
            )
            ok, reason = is_valid_spec(spec)
            builder, grid_fn, sig_fn = (
                build_reduce2d,
                reduce2d_grid,
                reduce2d_signature,
            )
        else:  # pragma: no cover - config typo guard
            res.status = "REJECTED"
            res.detail = f"unknown row family {cfg.family!r}"
            return res
    except Exception as e:  # noqa: BLE001
        res.status = "BUILD_FAIL"
        res.detail = f"spec import raised: {e}"
        return res

    if not ok:
        res.status = "REJECTED"
        res.detail = f"is_valid_spec: {reason}"
        return res

    try:
        kern = builder(spec)
        art = compile_kernel(kern, arch=arch)
    except Exception as e:  # noqa: BLE001
        res.status = "BUILD_FAIL"
        res.detail = f"build/compile raised: {e}"
        return res
    res.extra["kernel_name"] = art.kernel_name
    res.extra["hsaco_bytes"] = art.hsaco_bytes

    # --- deterministic inputs + torch reference (f32, or f64 for fp64) ---
    torch.manual_seed(0xC0FFEE)
    # small magnitudes so f16/bf16 round-trips and accumulation are tame
    X = (
        torch.randn((cfg.m, cfg.n), device="cuda", dtype=_ref_dtype(torch, td)) * 0.5
    ).to(td)
    x_ref = X.to(_ref_dtype(torch, td))
    grid = grid_fn(cfg.m, spec)
    block = (spec.block_size, 1, 1)
    sig = sig_fn(spec)

    if cfg.family == "layernorm2d":
        Gamma = (
            torch.randn((cfg.n,), device="cuda", dtype=torch.float32) * 0.1 + 1.0
        ).to(td)
        Beta = (torch.randn((cfg.n,), device="cuda", dtype=torch.float32) * 0.1).to(td)
        Y = torch.zeros((cfg.m, cfg.n), device="cuda", dtype=td)
        mean = x_ref.mean(dim=-1, keepdim=True)
        var = ((x_ref - mean) ** 2).mean(dim=-1, keepdim=True)
        inv_std = 1.0 / torch.sqrt(var + eps)
        ref = (x_ref - mean) * inv_std * Gamma.to(torch.float32)[None, :] + Beta.to(
            torch.float32
        )[None, :]
        out = Y
        values = {
            "X": X,
            "Gamma": Gamma,
            "Beta": Beta,
            "Y": Y,
            "M": cfg.m,
            "N": cfg.n,
            "eps": eps,
        }
    elif cfg.family == "rmsnorm2d":
        Gamma = (
            torch.randn((cfg.n,), device="cuda", dtype=torch.float32) * 0.1 + 1.0
        ).to(td)
        Y = torch.zeros((cfg.m, cfg.n), device="cuda", dtype=td)
        rms = torch.sqrt((x_ref**2).mean(dim=-1, keepdim=True) + eps)
        ref = (x_ref / rms) * Gamma.to(torch.float32)[None, :]
        out = Y
        values = {"X": X, "Gamma": Gamma, "Y": Y, "M": cfg.m, "N": cfg.n, "eps": eps}
    else:  # reduce2d
        Y = torch.zeros((cfg.m,), device="cuda", dtype=td)
        if cfg.op == "sum":
            ref = x_ref.sum(dim=-1)
        elif cfg.op == "max":
            ref = torch.fmax(x_ref, torch.full_like(x_ref, float("-inf"))).amax(dim=-1)
        elif cfg.op == "min":
            ref = torch.fmin(x_ref, torch.full_like(x_ref, float("inf"))).amin(dim=-1)
        elif cfg.op == "mean":
            ref = x_ref.mean(dim=-1)
        else:  # pragma: no cover
            res.status = "REJECTED"
            res.detail = f"no torch ref for reduce op {cfg.op!r}"
            return res
        out = Y
        values = {"X": X, "Y": Y, "M": cfg.m, "N": cfg.n}

    try:
        launcher = KernelLauncher(
            hsaco=art.hsaco, kernel_name=art.kernel_name, signature=sig
        )
        launcher(values, config=LaunchConfig(grid=grid, block=block, fence=True))
        torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001
        res.status = "LAUNCH_FAIL"
        res.detail = f"launch raised: {e}"
        return res

    max_abs, max_rel, margin = _compare(torch, out, ref, tol)
    res.max_abs_diff = max_abs
    res.max_rel_diff = max_rel
    res.margin = margin
    res.status = "GREEN" if margin <= 0.0 and math.isfinite(margin) else "DRIFT"
    extra = f"op={cfg.op} " if cfg.op else ""
    res.detail = (
        f"{extra}grid={grid} block={block} "
        f"max_abs={max_abs:.3e} max_rel={max_rel:.3e} "
        f"rtol={tol.rtol:.0e} atol={tol.atol:.0e} margin={margin:.3e}"
    )
    return res


# ---------------------------------------------------------------------
# BatchNorm2D lane (its own family: one-CTA-per-channel, not one-CTA-per-row)
# ---------------------------------------------------------------------
# Unlike the ROW_CONFIGS families above (grid = (M,1,1) over an (M,N) tensor),
# batchnorm2d's grid is (C,1,1) over an (N,C,H,W) tensor -- it reduces across
# N*H*W *per channel*, not within a row -- so it gets its own config shape and
# runner rather than being shoehorned into RowCfg.
#
# Tolerance: same Welford-then-divide-by-inv_std shape as layernorm2d (a
# single reciprocal-sqrt's relative error dominates), so it reuses
# layernorm2d's (looser) rtol/atol rather than the tighter elementwise table.
@dataclass(frozen=True)
class BatchNormCfg:
    name: str
    n: int
    c: int
    h: int
    w: int
    dtype: str  # "f16" | "bf16"
    training: bool = True
    block_size: int = 64
    vec: int = 4
    momentum: float = 0.1
    channels_per_block: int = 1
    n_groups: int = 1
    fast_reduce: bool = False
    mean_offset: float = 0.0
    """Shift the generated X data by this constant before the numpy
    reference / kernel both see it. 0.0 reproduces the original narrow-band
    input; a large value (e.g. 1000.0) exercises whether the per-thread
    M2 = sumsq - mean*sum formula cancels catastrophically on large-offset
    data (see the ``_offset`` configs below)."""


# H*W no longer needs to be divisible by block_size*vec for n_groups=1 (the
# in-kernel scalar tail handles the remainder -- see
# rocke.instances.common.batchnorm2d's "HW scalar tail" docs); most shapes
# below still use an exact-fit H*W=256 (block_size=64, vec=4), and the
# "_hwtail" configs near the end deliberately pick a non-divisible H*W to
# exercise that path. n_groups>1 (the spatial-split lever) now shares the
# same masked-tail support, scoped to hw_threads = block_size // n_groups
# instead of block_size -- the "_ng{N}_hwtail" configs near the end pick a
# non-divisible H*W (7x7=49, 14x14=196) that no power-of-two hw_threads
# can tile exactly, to exercise that path.
BATCHNORM_CONFIGS: List[BatchNormCfg] = [
    BatchNormCfg("bn_train_f16_2x64x16x16", 2, 64, 16, 16, "f16", training=True),
    BatchNormCfg("bn_train_bf16_2x64x16x16", 2, 64, 16, 16, "bf16", training=True),
    BatchNormCfg("bn_infer_f16_2x64x16x16", 2, 64, 16, 16, "f16", training=False),
    BatchNormCfg("bn_infer_bf16_2x64x16x16", 2, 64, 16, 16, "bf16", training=False),
    BatchNormCfg("bn_train_f16_4x128x8x32", 4, 128, 8, 32, "f16", training=True),
    BatchNormCfg("bn_infer_bf16_4x128x8x32", 4, 128, 8, 32, "bf16", training=False),
    # --- channels_per_block > 1 lever: fewer, bigger CTAs, same math ---
    BatchNormCfg(
        "bn_train_f16_2x64x16x16_cpb2",
        2,
        64,
        16,
        16,
        "f16",
        training=True,
        channels_per_block=2,
    ),
    BatchNormCfg(
        "bn_infer_bf16_2x64x16x16_cpb4",
        2,
        64,
        16,
        16,
        "bf16",
        training=False,
        channels_per_block=4,
    ),
    BatchNormCfg(
        "bn_train_bf16_4x128x8x32_cpb8",
        4,
        128,
        8,
        32,
        "bf16",
        training=True,
        channels_per_block=8,
    ),
    # --- n_groups > 1 lever, training=False: N and H*W split across the
    # CTA's threads simultaneously (mirrors MIOpen's spatial thread
    # mapping) ---
    BatchNormCfg(
        "bn_infer_f16_4x32x16x16_ng2",
        4,
        32,
        16,
        16,
        "f16",
        training=False,
        block_size=256,
        vec=2,
        n_groups=2,
    ),
    BatchNormCfg(
        "bn_infer_bf16_4x32x16x16_ng4",
        4,
        32,
        16,
        16,
        "bf16",
        training=False,
        block_size=256,
        vec=2,
        n_groups=4,
    ),
    BatchNormCfg(
        "bn_infer_f16_4x64x16x16_cpb2_ng2",
        4,
        64,
        16,
        16,
        "f16",
        training=False,
        block_size=256,
        vec=2,
        channels_per_block=2,
        n_groups=2,
    ),
    # --- n_groups > 1 lever, training=True: each thread accumulates its own
    # Welford partial over its (og, tid_within_row) slice, merged via the
    # same welford_block_reduce_stable/_wave_prologue call the n_groups==1
    # path uses -- always reloads X (no register cache) across pass 1/2 ---
    BatchNormCfg(
        "bn_train_f16_4x32x16x16_ng2",
        4,
        32,
        16,
        16,
        "f16",
        training=True,
        block_size=256,
        vec=2,
        n_groups=2,
    ),
    BatchNormCfg(
        "bn_train_bf16_4x32x16x16_ng4",
        4,
        32,
        16,
        16,
        "bf16",
        training=True,
        block_size=256,
        vec=2,
        n_groups=4,
    ),
    BatchNormCfg(
        "bn_train_f16_4x64x16x16_cpb2_ng2",
        4,
        64,
        16,
        16,
        "f16",
        training=True,
        block_size=256,
        vec=2,
        channels_per_block=2,
        n_groups=2,
    ),
    BatchNormCfg(
        "bn_train_f16_4x32x16x16_ng2_fr",
        4,
        32,
        16,
        16,
        "f16",
        training=True,
        block_size=128,
        vec=2,
        n_groups=2,
        fast_reduce=True,
    ),
    # --- fast_reduce lever: training-only, wave-shuffle-first Welford merge
    # instead of the flat block_size-wide LDS tree ---
    BatchNormCfg(
        "bn_train_f16_16x256x16x16_fr",
        16,
        256,
        16,
        16,
        "f16",
        training=True,
        block_size=128,
        vec=2,
        fast_reduce=True,
    ),
    BatchNormCfg(
        "bn_train_bf16_16x256x16x16_fr",
        16,
        256,
        16,
        16,
        "bf16",
        training=True,
        block_size=128,
        vec=2,
        fast_reduce=True,
    ),
    BatchNormCfg(
        "bn_train_f16_2x64x16x16_fr_sw",
        2,
        64,
        16,
        16,
        "f16",
        training=True,
        block_size=64,
        vec=4,
        fast_reduce=True,
    ),
    # --- HW scalar tail: real CNN feature maps whose H*W has no divisor
    # large enough to satisfy the old hard n_per_block % (block_size*vec)
    # == 0 requirement (14x14=196, 24x24=576, 56x56=3136) ---
    BatchNormCfg(
        "bn_train_f16_1x16x14x14_hwtail",
        1,
        16,
        14,
        14,
        "f16",
        training=True,
        block_size=64,
        vec=2,
    ),
    BatchNormCfg(
        "bn_infer_f16_1x16x14x14_hwtail",
        1,
        16,
        14,
        14,
        "f16",
        training=False,
        block_size=64,
        vec=2,
    ),
    BatchNormCfg(
        "bn_train_bf16_1x480x24x24_hwtail",
        1,
        480,
        24,
        24,
        "bf16",
        training=True,
        block_size=128,
        vec=4,
    ),
    BatchNormCfg(
        "bn_train_f16_1x144x56x56_hwtail",
        1,
        144,
        56,
        56,
        "f16",
        training=True,
        block_size=256,
        vec=4,
    ),
    BatchNormCfg(
        "bn_train_f16_1x16x14x14_hwtail_cpb2",
        1,
        16,
        14,
        14,
        "f16",
        training=True,
        block_size=64,
        vec=2,
        channels_per_block=2,
    ),
    BatchNormCfg(
        "bn_train_f16_1x16x14x14_hwtail_fr",
        1,
        16,
        14,
        14,
        "f16",
        training=True,
        block_size=64,
        vec=2,
        fast_reduce=True,
    ),
    BatchNormCfg(
        "bn_train_f16_2x16x14x14_hwtail",
        2,
        16,
        14,
        14,
        "f16",
        training=True,
        block_size=64,
        vec=2,
    ),
    # --- n_groups > 1 masked tail: HW does not divide hw_threads*vec
    # exactly (7x7=49 pure tail, 14x14=196 mixed main+tail) ---
    BatchNormCfg(
        "bn_train_f16_4x4x7x7_ng4_hwtail",
        4,
        4,
        7,
        7,
        "f16",
        training=True,
        block_size=256,
        vec=2,
        n_groups=4,
    ),
    BatchNormCfg(
        "bn_train_f16_4x4x14x14_ng4_hwtail",
        4,
        4,
        14,
        14,
        "f16",
        training=True,
        block_size=256,
        vec=2,
        n_groups=4,
    ),
    BatchNormCfg(
        "bn_infer_f16_4x4x7x7_ng4_hwtail",
        4,
        4,
        7,
        7,
        "f16",
        training=False,
        block_size=256,
        vec=2,
        n_groups=4,
    ),
    BatchNormCfg(
        "bn_train_f16_4x4x7x7_cpb2_ng2_hwtail",
        4,
        4,
        7,
        7,
        "f16",
        training=True,
        block_size=256,
        vec=2,
        channels_per_block=2,
        n_groups=2,
    ),
    BatchNormCfg(
        "bn_train_f16_4x4x7x7_ng2_hwtail_fr",
        4,
        4,
        7,
        7,
        "f16",
        training=True,
        block_size=128,
        vec=2,
        n_groups=2,
        fast_reduce=True,
    ),
    BatchNormCfg(
        "bn_train_bf16_4x4x7x7_ng4_hwtail",
        4,
        4,
        7,
        7,
        "bf16",
        training=True,
        block_size=256,
        vec=2,
        n_groups=4,
    ),
    # --- RunningVar Bessel-correction regression (N7): momentum=1.0
    # eliminates the old-value blend, isolating the unbiased-variance
    # factor. Each config is sized so the PER-THREAD reduction count
    # (elems_per_thread, what the old buggy code divided by) is tiny (2)
    # while the TRUE per-channel count (N*H*W, what the fix divides by) is
    # two orders of magnitude larger -- the old bug's factor (2/1 = 2.0)
    # vs. the correct factor (~1.0005) differ by ~100%, far past this
    # family's loose tolerance, so this fails loudly without the fix and
    # passes cleanly with it. ---
    BatchNormCfg(
        "bn_train_f16_1x8x32x64_momentum1_smallcount",
        1,
        8,
        32,
        64,
        "f16",
        training=True,
        block_size=1024,
        vec=2,
        momentum=1.0,
    ),
    BatchNormCfg(
        "bn_train_f16_8x4x4x8_ng8_momentum1_smallcount",
        8,
        4,
        4,
        8,
        "f16",
        training=True,
        block_size=128,
        vec=2,
        n_groups=8,
        momentum=1.0,
    ),
    # --- Welford M2 catastrophic-cancellation regression (N2): X sits far
    # from zero (mean_offset ~= 1000, stdev ~= 0.5), where the naive
    # M2 = sumsq - mean*sum formula loses precision unless the per-channel
    # x0 shift is applied first. ---
    BatchNormCfg(
        "bn_train_f16_2x64x16x16_offset",
        2,
        64,
        16,
        16,
        "f16",
        training=True,
        mean_offset=1000.0,
    ),
    BatchNormCfg(
        "bn_train_f16_4x32x16x16_ng2_offset",
        4,
        32,
        16,
        16,
        "f16",
        training=True,
        block_size=256,
        vec=2,
        n_groups=2,
        mean_offset=1000.0,
    ),
]

_BATCHNORM_TOL = Tol(rtol=2e-1, atol=1e-1)


def _compare_np(out, ref, tol: Tol) -> Tuple[float, float, float]:
    """numpy twin of :func:`_compare`: (max_abs_diff, max_rel_diff, worst
    allclose margin) of host ``out`` against ``ref``, both float64."""
    out = np.asarray(out, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    diff = np.abs(out - ref)
    max_abs = float(diff.max())
    max_rel = float((diff / np.maximum(np.abs(ref), 1e-12)).max())
    margin = float((diff - (tol.atol + tol.rtol * np.abs(ref))).max())
    return max_abs, max_rel, margin


def _bn_reference(x_ref, gamma, beta, mean, var, eps: float):
    """Per-channel batchnorm of an NCHW ``x_ref`` (see the shared reference)."""
    from rocke.numeric.references import batchnorm2d_reference

    return batchnorm2d_reference(x_ref, gamma, beta, eps, mean=mean, var=var)


def run_batchnorm_config(cfg: BatchNormCfg, arch: str = "gfx950") -> NumericResult:
    """Build+launch one batchnorm2d instance, compare vs a numpy reference.

    Training mode also checks the updated running mean / variance against the
    expected EMA update -- the kernel writes those in place (the In and Out
    pointers are the same buffers).
    """
    from rocke.core.arch import ArchTarget as _ArchTarget
    from rocke.helpers.compile import compile_kernel
    from rocke.instances.common.batchnorm2d import (
        BatchNorm2DSpec,
        batchnorm2d_grid,
        batchnorm2d_signature,
        build_batchnorm2d,
        is_valid_spec,
    )
    from rocke.numeric.storage import decode, encode
    from rocke.runtime.device_array import DeviceArray
    from rocke.runtime.launcher import (
        KernelLauncher,
        LaunchConfig,
        synchronize_and_release,
    )

    tol_key = _ELEM_TOL_KEY.get(cfg.dtype, cfg.dtype)
    res = NumericResult(
        family="batchnorm2d",
        name=cfg.name,
        status="GREEN",
        dtype=tol_key,
        shape=(cfg.n, cfg.c, cfg.h, cfg.w),
    )
    tol = _BATCHNORM_TOL
    res.rtol, res.atol = tol.rtol, tol.atol

    eps = 1e-5
    _wave = _ArchTarget.from_gfx(arch).wave_size

    spec = BatchNorm2DSpec(
        n=cfg.n,
        c=cfg.c,
        h=cfg.h,
        w=cfg.w,
        block_size=cfg.block_size,
        vec=cfg.vec,
        dtype=cfg.dtype,
        training=cfg.training,
        channels_per_block=cfg.channels_per_block,
        n_groups=cfg.n_groups,
        fast_reduce=cfg.fast_reduce,
        wave_size=_wave,
    )
    ok, reason = is_valid_spec(spec, arch=arch)
    if not ok:
        res.status = "REJECTED"
        res.detail = f"is_valid_spec: {reason}"
        return res

    try:
        kern = build_batchnorm2d(spec, arch=arch)
        art = compile_kernel(kern, arch=arch)
    except Exception as e:  # noqa: BLE001
        res.status = "BUILD_FAIL"
        res.detail = f"build/compile raised: {e}"
        return res
    res.extra["kernel_name"] = art.kernel_name
    res.extra["hsaco_bytes"] = art.hsaco_bytes

    # --- deterministic inputs + numpy reference (f64) ---
    rng = np.random.default_rng(0xC0FFEE)
    x_host = encode(
        rng.standard_normal((cfg.n, cfg.c, cfg.h, cfg.w)) * 0.5 + cfg.mean_offset,
        tol_key,
    )
    # Gamma / Beta and every statistic buffer are f32 (the MIOpen / hipDNN contract).
    gamma_host = (rng.standard_normal(cfg.c) * 0.1 + 1.0).astype(np.float32)
    beta_host = (rng.standard_normal(cfg.c) * 0.1).astype(np.float32)
    x_ref = decode(x_host, tol_key).astype(np.float64)
    gamma_ref = gamma_host.astype(np.float64)
    beta_ref = beta_host.astype(np.float64)
    X = DeviceArray(x_host, tol_key)
    Gamma = DeviceArray(gamma_host)
    Beta = DeviceArray(beta_host)
    # NaN-filled, not zeroed: an element the kernel never writes then fails
    # the comparison (NaN margin is not finite) instead of matching a
    # near-zero reference.
    Y = DeviceArray(encode(np.full(x_host.shape, np.nan), tol_key), tol_key)

    # RunningMean/RunningVar are always f32 buffers. Training mode starts
    # from an arbitrary prior (not zeros/ones -- that would hide an EMA bug
    # where the kernel just stored the batch stat verbatim) and the kernel
    # updates them in place; inference mode supplies them as pure inputs.
    if cfg.training:
        running_mean_in = (rng.standard_normal(cfg.c) * 0.3).astype(np.float32)
        running_var_in = (rng.random(cfg.c) * 0.5 + 0.75).astype(np.float32)
    else:
        running_mean_in = (rng.standard_normal(cfg.c) * 0.2).astype(np.float32)
        running_var_in = (rng.random(cfg.c) * 0.5 + 0.5).astype(np.float32)
    RunningMean = DeviceArray(running_mean_in.copy())
    RunningVar = DeviceArray(running_var_in.copy())

    batch_mean = x_ref.mean(axis=(0, 2, 3))
    batch_var = ((x_ref - batch_mean[None, :, None, None]) ** 2).mean(axis=(0, 2, 3))
    if cfg.training:
        mean_use, var_use = batch_mean, batch_var
        # RunningVar tracks the UNBIASED (Bessel-corrected) batch variance,
        # same as PyTorch/MIOpen -- normalization itself still uses the
        # biased `batch_var` above (`var_use`), only the EMA fed into
        # RunningVar is rescaled by n/(n-1) (n = N*H*W).
        n = cfg.n * cfg.h * cfg.w
        batch_var_unbiased = batch_var * (n / (n - 1)) if n > 1 else batch_var
        ref_running_mean = (
            1.0 - cfg.momentum
        ) * running_mean_in + cfg.momentum * batch_mean
        ref_running_var = (
            1.0 - cfg.momentum
        ) * running_var_in + cfg.momentum * batch_var_unbiased
    else:
        mean_use, var_use = running_mean_in, running_var_in

    ref = _bn_reference(x_ref, gamma_ref, beta_ref, mean_use, var_use, eps)

    grid = batchnorm2d_grid(cfg.c, spec)
    block = (spec.block_size, 1, 1)
    sig = batchnorm2d_signature(spec)
    values: Dict[str, Any] = {
        "X": X,
        "Gamma": Gamma,
        "Beta": Beta,
        "Y": Y,
        "N": cfg.n,
        "C": cfg.c,
        "H": cfg.h,
        "W": cfg.w,
        "eps": eps,
    }
    if cfg.training:
        # running statistics updated in place (In == Out); saved statistics not requested
        values.update(
            {
                "RunningMeanIn": RunningMean,
                "RunningVarIn": RunningVar,
                "RunningMeanOut": RunningMean,
                "RunningVarOut": RunningVar,
                "SavedMean": 0,
                "SavedInvStd": 0,
                "momentum": cfg.momentum,
            }
        )
    else:
        values.update({"Mean": RunningMean, "VarOrInvVar": RunningVar, "inv_var": 0})

    try:
        launcher = KernelLauncher(
            hsaco=art.hsaco, kernel_name=art.kernel_name, signature=sig
        )
        launcher(values, config=LaunchConfig(grid=grid, block=block, fence=True))
        synchronize_and_release()
    except Exception as e:  # noqa: BLE001
        res.status = "LAUNCH_FAIL"
        res.detail = f"launch raised: {e}"
        return res

    max_abs, max_rel, margin = _compare_np(decode(Y.values(), tol_key), ref, tol)
    res.max_abs_diff = max_abs
    res.max_rel_diff = max_rel
    res.margin = margin
    status_ok = margin <= 0.0 and math.isfinite(margin)

    rm_margin = rv_margin = 0.0
    if cfg.training:
        _, _, rm_margin = _compare_np(RunningMean.values(), ref_running_mean, tol)
        _, _, rv_margin = _compare_np(RunningVar.values(), ref_running_var, tol)
        res.extra["running_mean_margin"] = rm_margin
        res.extra["running_var_margin"] = rv_margin
        status_ok = (
            status_ok
            and rm_margin <= 0.0
            and rv_margin <= 0.0
            and math.isfinite(rm_margin)
            and math.isfinite(rv_margin)
        )

    res.status = "GREEN" if status_ok else "DRIFT"
    res.detail = (
        f"train={cfg.training} grid={grid} block={block} "
        f"max_abs={max_abs:.3e} max_rel={max_rel:.3e} margin={margin:.3e}"
        + (
            f" running_mean_margin={rm_margin:.3e} running_var_margin={rv_margin:.3e}"
            if cfg.training
            else ""
        )
    )
    return res


# ---------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------
def _check_gpu() -> Optional[str]:
    """Gate this in-process torch harness on torch.cuda, not the rocke HIP probe.

    Unlike the test *gates* (which detect the GPU via rocke.runtime.hip_module so they
    stay torch-free), this driver imports torch and drives torch.cuda in the SAME
    process below. It must gate on the resource it actually uses: probing HIP first here
    would dlopen the system HIP runtime before torch binds its own, the exact ordering
    that makes torch.cuda miss the device. So torch.cuda.is_available() is the correct,
    intentional check — the sudo/device-group hint is likewise torch-accurate.
    """
    try:
        import torch
    except Exception as e:  # noqa: BLE001
        return f"torch import failed: {e}"
    if not torch.cuda.is_available():
        return (
            "torch.cuda.is_available() is False -- run under sudo -E "
            "(the login user is not in the GPU device group)"
        )
    return None


@dataclass(frozen=True)
class BatchNormSplitCfg:
    """One cross-CTA spatial-split batchnorm2d config (N13): kernel A
    (:func:`build_batchnorm2d_reduce_partial`) then kernel B
    (:func:`build_batchnorm2d_combine_apply`), sharing one Workspace
    buffer, compared against the same numpy reference shape
    :func:`run_batchnorm_config` uses. Training-only, momentum=0.1 and
    mean_offset=0.0 fixed (the split path shares build_batchnorm2d's x0
    shift and RunningVar fix; it does not need its own momentum/offset
    matrix, just one config per lever to prove the two-kernel wiring and
    numerics work end-to-end)."""

    name: str
    n: int
    c: int
    h: int
    w: int
    split_hw: int
    dtype: str = "f16"
    block_size: int = 256
    vec: int = 4
    momentum: float = 0.1
    channels_per_block: int = 1
    fast_reduce: bool = False


BATCHNORM_SPLIT_CONFIGS: List[BatchNormSplitCfg] = [
    BatchNormSplitCfg("bn_split_f16_1x16x64x64_split4", 1, 16, 64, 64, split_hw=4),
    BatchNormSplitCfg(
        "bn_split_f16_1x16x64x64_split4_cpb2",
        1,
        16,
        64,
        64,
        split_hw=4,
        channels_per_block=2,
    ),
    # H*W=4096 not evenly divided by split_hw=3 -- exercises the masked,
    # variable-length last split (hw_chunk vs. the true HW remainder).
    BatchNormSplitCfg("bn_split_f16_1x8x64x64_split3_uneven", 1, 8, 64, 64, split_hw=3),
]


def run_batchnorm_split_config(
    cfg: BatchNormSplitCfg, arch: str = "gfx950"
) -> NumericResult:
    """Build+launch both halves of the cross-CTA split-reduction pair,
    sharing one Workspace buffer, and compare against the same numpy
    reference :func:`run_batchnorm_config` uses for the single-kernel path.
    """
    from rocke.core.arch import ArchTarget as _ArchTarget
    from rocke.helpers.compile import compile_kernel
    from rocke.instances.common.batchnorm2d import (
        BatchNorm2DSplitSpec,
        batchnorm2d_combine_apply_grid,
        batchnorm2d_reduce_partial_grid,
        batchnorm2d_split_signature,
        batchnorm2d_split_workspace_floats,
        build_batchnorm2d_combine_apply,
        build_batchnorm2d_reduce_partial,
        is_valid_split_spec,
    )
    from rocke.numeric.storage import decode, encode
    from rocke.runtime.device_array import DeviceArray
    from rocke.runtime.launcher import (
        KernelLauncher,
        LaunchConfig,
        synchronize_and_release,
    )

    tol_key = _ELEM_TOL_KEY.get(cfg.dtype, cfg.dtype)
    res = NumericResult(
        family="batchnorm2d_split",
        name=cfg.name,
        status="GREEN",
        dtype=tol_key,
        shape=(cfg.n, cfg.c, cfg.h, cfg.w),
    )
    tol = _BATCHNORM_TOL
    res.rtol, res.atol = tol.rtol, tol.atol

    eps = 1e-5
    _wave = _ArchTarget.from_gfx(arch).wave_size

    spec = BatchNorm2DSplitSpec(
        n=cfg.n,
        c=cfg.c,
        h=cfg.h,
        w=cfg.w,
        split_hw=cfg.split_hw,
        block_size=cfg.block_size,
        vec=cfg.vec,
        dtype=cfg.dtype,
        channels_per_block=cfg.channels_per_block,
        fast_reduce=cfg.fast_reduce,
        wave_size=_wave,
    )
    ok, reason = is_valid_split_spec(spec, arch=arch)
    if not ok:
        res.status = "REJECTED"
        res.detail = f"is_valid_split_spec: {reason}"
        return res

    try:
        reduce_kern = build_batchnorm2d_reduce_partial(spec, arch=arch)
        reduce_art = compile_kernel(reduce_kern, arch=arch)
        combine_kern = build_batchnorm2d_combine_apply(spec, arch=arch)
        combine_art = compile_kernel(combine_kern, arch=arch)
    except Exception as e:  # noqa: BLE001
        res.status = "BUILD_FAIL"
        res.detail = f"build/compile raised: {e}"
        return res
    res.extra["kernel_name"] = f"{reduce_art.kernel_name}+{combine_art.kernel_name}"
    res.extra["hsaco_bytes"] = reduce_art.hsaco_bytes + combine_art.hsaco_bytes

    rng = np.random.default_rng(0xC0FFEE)
    x_host = encode(rng.standard_normal((cfg.n, cfg.c, cfg.h, cfg.w)) * 0.5, tol_key)
    # Gamma / Beta and every statistic buffer are f32 (the MIOpen / hipDNN contract).
    gamma_host = (rng.standard_normal(cfg.c) * 0.1 + 1.0).astype(np.float32)
    beta_host = (rng.standard_normal(cfg.c) * 0.1).astype(np.float32)
    x_ref = decode(x_host, tol_key).astype(np.float64)
    gamma_ref = gamma_host.astype(np.float64)
    beta_ref = beta_host.astype(np.float64)
    X = DeviceArray(x_host, tol_key)
    Gamma = DeviceArray(gamma_host)
    Beta = DeviceArray(beta_host)
    # NaN-filled, not zeroed: an element the kernel never writes then fails
    # the comparison (NaN margin is not finite) instead of matching a
    # near-zero reference.
    Y = DeviceArray(encode(np.full(x_host.shape, np.nan), tol_key), tol_key)
    Workspace = DeviceArray.zeros((batchnorm2d_split_workspace_floats(spec),), "fp32")

    running_mean_in = (rng.standard_normal(cfg.c) * 0.3).astype(np.float32)
    running_var_in = (rng.random(cfg.c) * 0.5 + 0.75).astype(np.float32)
    RunningMean = DeviceArray(running_mean_in.copy())
    RunningVar = DeviceArray(running_var_in.copy())

    batch_mean = x_ref.mean(axis=(0, 2, 3))
    batch_var = ((x_ref - batch_mean[None, :, None, None]) ** 2).mean(axis=(0, 2, 3))
    n = cfg.n * cfg.h * cfg.w
    batch_var_unbiased = batch_var * (n / (n - 1)) if n > 1 else batch_var
    ref_running_mean = (
        1.0 - cfg.momentum
    ) * running_mean_in + cfg.momentum * batch_mean
    ref_running_var = (
        1.0 - cfg.momentum
    ) * running_var_in + cfg.momentum * batch_var_unbiased
    ref = _bn_reference(x_ref, gamma_ref, beta_ref, batch_mean, batch_var, eps)

    reduce_grid = batchnorm2d_reduce_partial_grid(cfg.c, spec)
    combine_grid = batchnorm2d_combine_apply_grid(cfg.c, spec)
    block = (spec.block_size, 1, 1)
    reduce_sig = batchnorm2d_split_signature(spec, kind="reduce")
    combine_sig = batchnorm2d_split_signature(spec, kind="combine")

    try:
        reduce_launcher = KernelLauncher(
            hsaco=reduce_art.hsaco,
            kernel_name=reduce_art.kernel_name,
            signature=reduce_sig,
        )
        reduce_launcher(
            {
                "X": X,
                "Workspace": Workspace,
                "N": cfg.n,
                "C": cfg.c,
                "H": cfg.h,
                "W": cfg.w,
            },
            config=LaunchConfig(grid=reduce_grid, block=block, fence=True),
        )
        combine_launcher = KernelLauncher(
            hsaco=combine_art.hsaco,
            kernel_name=combine_art.kernel_name,
            signature=combine_sig,
        )
        combine_launcher(
            {
                "X": X,
                "Workspace": Workspace,
                "Gamma": Gamma,
                "Beta": Beta,
                "Y": Y,
                # running statistics updated in place (In == Out); saved
                # statistics not requested
                "RunningMeanIn": RunningMean,
                "RunningVarIn": RunningVar,
                "RunningMeanOut": RunningMean,
                "RunningVarOut": RunningVar,
                "SavedMean": 0,
                "SavedInvStd": 0,
                "N": cfg.n,
                "C": cfg.c,
                "H": cfg.h,
                "W": cfg.w,
                "eps": eps,
                "momentum": cfg.momentum,
            },
            config=LaunchConfig(grid=combine_grid, block=block, fence=True),
        )
        synchronize_and_release()
    except Exception as e:  # noqa: BLE001
        res.status = "LAUNCH_FAIL"
        res.detail = f"launch raised: {e}"
        return res

    max_abs, max_rel, margin = _compare_np(decode(Y.values(), tol_key), ref, tol)
    res.max_abs_diff = max_abs
    res.max_rel_diff = max_rel
    res.margin = margin
    _, _, rm_margin = _compare_np(RunningMean.values(), ref_running_mean, tol)
    _, _, rv_margin = _compare_np(RunningVar.values(), ref_running_var, tol)
    res.extra["running_mean_margin"] = rm_margin
    res.extra["running_var_margin"] = rv_margin
    status_ok = (
        margin <= 0.0
        and rm_margin <= 0.0
        and rv_margin <= 0.0
        and math.isfinite(margin)
        and math.isfinite(rm_margin)
        and math.isfinite(rv_margin)
    )
    res.status = "GREEN" if status_ok else "DRIFT"
    res.detail = (
        f"grid={reduce_grid}+{combine_grid} block={block} "
        f"max_abs={max_abs:.3e} max_rel={max_rel:.3e} margin={margin:.3e} "
        f"running_mean_margin={rm_margin:.3e} running_var_margin={rv_margin:.3e}"
    )
    return res


def run_all(arch: str = "gfx950", only: str = "") -> List[NumericResult]:
    results: List[NumericResult] = []
    subs = [s for s in only.split(",") if s]

    def want(family: str, name: str) -> bool:
        if not subs:
            return True
        return any(s in family or s in name for s in subs)

    for cfg in GEMM_CONFIGS:
        if want("gemm", cfg.name):
            results.append(run_gemm_config(cfg, arch=arch))
    for cfg in ELEM_CONFIGS:
        if want("elementwise", cfg.name):
            results.append(run_elementwise_config(cfg, arch=arch))
    if want("elementwise", "tanh_f32_direct"):
        results.append(run_tanh_f32_direct(arch=arch))
    for cfg in ROW_CONFIGS:
        if want(cfg.family, cfg.name):
            results.append(run_row_config(cfg, arch=arch))
    for cfg in BATCHNORM_CONFIGS:
        if want("batchnorm2d", cfg.name):
            results.append(run_batchnorm_config(cfg, arch=arch))
    for cfg in BATCHNORM_SPLIT_CONFIGS:
        if want("batchnorm2d_split", cfg.name):
            results.append(run_batchnorm_split_config(cfg, arch=arch))
    return results


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arch", default="gfx950")
    ap.add_argument("--only", default="", help="comma-separated family/name substrings")
    ap.add_argument("--json", default=str(TMP / "numeric_dashboard.json"))
    args = ap.parse_args(argv)

    gpu_err = _check_gpu()
    if gpu_err is not None:
        sys.stderr.write(f"GPU unavailable: {gpu_err}\n")
        return 3

    import torch

    print(f"L6 NUMERIC  arch={args.arch}  device={torch.cuda.get_device_name(0)}")
    results = run_all(arch=args.arch, only=args.only)

    rows: List[Dict[str, Any]] = []
    npass = nfail = nrej = nskip = nerr = nxfail = 0
    for r in results:
        rows.append(
            {
                "family": r.family,
                "name": r.name,
                "status": r.status,
                "dtype": r.dtype,
                "shape": list(r.shape),
                "max_abs_diff": r.max_abs_diff,
                "max_rel_diff": r.max_rel_diff,
                "rtol": r.rtol,
                "atol": r.atol,
                "margin": r.margin,
                "detail": r.detail,
                "extra": r.extra,
            }
        )
        if r.status == "GREEN":
            npass += 1
        elif r.status == "DRIFT":
            nfail += 1
        elif r.status == "REJECTED":
            nrej += 1
        elif r.status == "SKIPPED":
            nskip += 1
        elif r.status == "XFAIL":
            nxfail += 1
        else:
            nerr += 1
        tag = r.status
        line = f"  {tag:11s} {r.family}/{r.name}"
        if r.status in ("GREEN", "DRIFT", "XFAIL"):
            line += (
                f"  {r.dtype} {tuple(r.shape)}  "
                f"max_abs={r.max_abs_diff:.3e} max_rel={r.max_rel_diff:.3e} "
                f"margin={r.margin:.3e} (rtol={r.rtol:.0e} atol={r.atol:.0e})"
            )
        elif r.detail:
            line += f"  {r.detail}"
        print(line)

    Path(args.json).write_text(json.dumps(rows, indent=2))
    print(
        f"\n=== L6 NUMERIC SUMMARY ===\n"
        f"  PASS={npass}  FAIL={nfail}  XFAIL={nxfail}  REJECTED={nrej}  "
        f"SKIPPED={nskip}  ERROR={nerr}"
    )
    print(f"dashboard: {args.json}")
    # exit nonzero only on a real numeric drift or an unexpected build/launch error
    return 1 if (nfail or nerr) else 0


if __name__ == "__main__":
    raise SystemExit(main())
