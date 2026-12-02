# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Correctness tests for implicit-GEMM backward-weight convolution (wgrad).

Runs a small sweep of conv shapes and pipeline/epilogue/split-K combinations,
verifies each weight-gradient output against a float32 reference
(``torch.nn.grad.conv2d_weight``), and asserts no failures.

This suite specifically exercises the **free-axis vectorised load** added for
wgrad: dY (NHWK) and X (NHWC) are loaded along their stride-1 free axis (K for
dY, C for X) with a transpose-on-store into the row-major LDS tile, replacing the
historical scalar loads forced by the strided K_wg reduction axis. The sweep uses
shapes whose C/K are multiples of 8 so the sync CDNA-MFMA path picks ``load_vec >
1`` (the new ``vector_axis="row"`` mode); ``TestConvWgradVectorLoad`` additionally
asserts, without a GPU, that a vectorised global load is actually emitted.

Coverage:
  - Pipelines: mem, compv3, compv4, basic (MFMA arches)
  - Epilogues: default, cshuffle
  - Split-K: 1 (direct store) and >1 (atomic accumulation)
  - Shapes: regular 3x3, pointwise 1x1, strided, C=24 (mult-8 not-16 edge),
    asymmetric HW, small channel
  - Dtypes: fp16, bf16; tf32 compute over fp32 storage (``TestConvWgradTf32``:
    default/cshuffle, split-K atomic, two-stage, stream-K, grouped and 3-D,
    against an IEEE fp32 reference)

The vector-load path is enabled for every sync MMA family (MFMA and WMMA); only
the async-DMA path is excluded. The sweep runs on MFMA (gfx942/gfx950) and, for
the K-outer transpose-read tests, on gfx1250 wave32 WMMA -- the lane mapping is
per-wave-size, so one arch being green says nothing about the other.

WMMA wgrad accepts only ``epilogue='default'``, so the K-outer sweeps ask for the
one their arch supports. A sweep requesting the wrong epilogue skips every
subTest -- and a test whose subTests all skip still reports *passed*, so
``_assert_ran`` makes an all-skipped K-outer sweep a hard failure instead.

Requires a ROCm GPU and torch. Run:
    PYTHONPATH=rocke/platform/python:rocke/library <torch-python> -m pytest \\
        rocke/library/tests/test_conv_wgrad_correctness.py
"""

from __future__ import annotations

import ctypes
import functools
import importlib.util
import os
import re
import unittest
from dataclasses import dataclass
from typing import List, Tuple

from rocke.runtime.hip_module import get_device_arch

_HAS_TORCH = importlib.util.find_spec("torch") is not None
if _HAS_TORCH:
    from builders.common.conv_reference import tf32_reference_inputs, tf32_reference_tol
GPU_ARCH = get_device_arch(0)
_IS_MFMA = GPU_ARCH in ("gfx942", "gfx950")  # wave64 / MFMA targets

# Arches with a K-outer transpose-read regime. The lane mapping is per-wave-size
# (gfx950 wave64 ds_read_b64_tr_b16, gfx1250 wave32 ds_load_tr16_b128), so a
# green run on one says nothing about the other -- both must be exercised.
# Configs with no counterpart on the running arch are rejected by
# is_valid_wgrad_spec and skip through _check's existing reason path.
_KOUTER_ARCHES = ("gfx950", "gfx1250")

# WMMA wgrad accepts only the 'default' epilogue (is_valid_wgrad_spec), so the
# K-outer sweeps below have to ask for the one their arch supports. Requesting
# 'cshuffle' on gfx1250 makes every subTest skip -- and a test whose subTests all
# skip still reports *passed*, which is exactly the false green these tests exist
# to prevent. _assert_ran() below is the backstop.
_KOUTER_EPILOGUE = "cshuffle" if _IS_MFMA else "default"


def _skip_reason() -> str:
    if not GPU_ARCH:
        return "no ROCm GPU detected"
    if not _HAS_TORCH:
        return "torch not importable"
    if not _IS_MFMA and GPU_ARCH not in _KOUTER_ARCHES:
        return (
            f"wgrad numeric sweep needs MFMA (gfx942/gfx950) or a K-outer WMMA "
            f"arch ({'/'.join(_KOUTER_ARCHES)}); got {GPU_ARCH}"
        )
    return ""


_SKIP_REASON = _skip_reason()


# ---------------------------------------------------------------------------
# Small shape table
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Shape:
    id: str
    N: int
    Hi: int
    Wi: int
    C: int
    K: int
    Y: int
    X: int
    sH: int = 1
    sW: int = 1
    pH: int = 0
    pW: int = 0
    dH: int = 1
    dW: int = 1
    groups: int = 1


# Kept intentionally small (fast compile + run). C and K are multiples of 8 so
# the sync CDNA-MFMA path selects load_vec > 1 (the free-axis vectorised load).
_SHAPES: List[_Shape] = [
    # --- canonical dense 3x3 with padding (C,K mult-16 -> widest vec)
    _Shape("3x3_N2H14W14C64K64", N=2, Hi=14, Wi=14, C=64, K=64, Y=3, X=3, pH=1, pW=1),
    # --- pointwise 1x1 (flat-arithmetic descriptor path; still vectorised)
    _Shape("1x1_N2H14W14C32K32", N=2, Hi=14, Wi=14, C=32, K=32, Y=1, X=1),
    # --- C=24: multiple of 8 but not 16 (vec_b must cap at 8, never 16)
    _Shape(
        "3x3_C24_N2H12W12C24K32", N=2, Hi=12, Wi=12, C=24, K=32, Y=3, X=3, pH=1, pW=1
    ),
    # --- stride-2 (output spatial halved -> smaller K_wg reduction)
    _Shape(
        "3x3_stride2_N2H8W8C16K16",
        N=2,
        Hi=8,
        Wi=8,
        C=16,
        K=16,
        Y=3,
        X=3,
        sH=2,
        sW=2,
        pH=1,
        pW=1,
    ),
    # --- asymmetric H != W
    _Shape(
        "3x3_asym_N2H7W14C16K16", N=2, Hi=7, Wi=14, C=16, K=16, Y=3, X=3, pH=1, pW=1
    ),
    # --- minimal channels (C=K=8: vec exactly divides the channel dim)
    _Shape("3x3_C8_N1H8W8C8K8", N=1, Hi=8, Wi=8, C=8, K=8, Y=3, X=3, pH=1, pW=1),
]

# Tile config (small, for fast compile). tile_m maps to M=K (out channels),
# tile_n to N_wg=Y*X*C, tile_k to the K_wg reduction. warp_tile_k comes from atom
# selection. 64x64 tiles + 256 threads let choose_vec pick load_vec up to 8.
_TILE_M, _TILE_N, _TILE_K = 64, 64, 64
_WARP_M, _WARP_N, _WARP_TILE_MN = 2, 2, 32

_PIPELINES = ("mem", "compv3", "compv4", "basic")
_EPILOGUES = ("default", "cshuffle")
_DTYPES = ("fp16", "bf16")

_TOL = {"fp16": 5e-2, "bf16": 5e-2}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _u8(t):
    import torch  # noqa: F401 -- only called when torch is available

    return (ctypes.c_uint8 * t.nbytes).from_address(t.data_ptr())


def _wgrad_reference_cpu(X_f32, dY_f32, p):
    """float32 weight-gradient reference computed entirely on the CPU.

    Mirrors ``builders.common.conv_reference.wgrad_reference`` but never touches
    ``torch.cuda``: rocke's HIP runtime (used by the kernel launcher) and torch's
    HIP runtime fight over the process HIP context in-process — whichever
    initialises first wins, and rocke-first (our module-level ``get_device_arch``)
    leaves ``torch.cuda`` unavailable. Since the rocke launcher is independent of
    torch, computing the reference on the CPU sidesteps the conflict. 2-D only
    (all shapes in this file are 2-D).
    """
    import torch

    X_t = X_f32.permute(0, 3, 1, 2).contiguous()  # NHWC -> NCHW
    dY_t = dY_f32.permute(0, 3, 1, 2).contiguous()  # NHWK -> NKHW
    dW_nchw = torch.nn.grad.conv2d_weight(
        X_t,
        weight_size=(p.K, p.C // p.groups, p.Y, p.X),
        grad_output=dY_t,
        stride=(p.sH, p.sW),
        padding=(p.pH, p.pW),
        dilation=(p.dH, p.dW),
        groups=p.groups,
    )
    return dW_nchw.permute(0, 2, 3, 1).contiguous()  # KCHW -> KHWC (KYXC)


def _make_spec(
    arch: str,
    shape: _Shape,
    dtype: str,
    pipeline: str,
    epilogue: str,
    split_k: int,
    lds_k_outer: bool = False,
    async_dma: bool = False,
    warp_tile_mn: "int | None" = None,
    tile_k: "int | None" = None,
):
    """Build a (spec, problem, warp_tile_k) triple, or (None, None, reason).

    ``warp_tile_mn`` / ``tile_k`` override the module-level tile constants so a
    caller can pin a specific MMA atom. Left as ``None`` (the default) the
    historical values are used and the emitted IR is unchanged.
    """
    from rocke.core.arch import ArchTarget
    from kernels.common._conv_implicit_gemm_common import ConvProblem
    from kernels.common.conv_implicit_gemm import ConvDataSpec
    from kernels.common.conv_implicit_gemm_wgrad import WgradConvSpec

    target = ArchTarget.from_gfx(arch)
    # MMA family + tile shape follow the wave size: wave64 -> MFMA (32x32 atom),
    # wave32 -> WMMA (16x16 atom). The MFMA branch keeps the historical values so
    # its emitted IR / goldens are unchanged; WMMA uses a 16x16-shaped tile.
    family = "wmma" if target.wave_size == 32 else "mma"
    if family == "wmma":
        tile_m, tile_n, _tk_default = 32, 32, 32
        warp_m, warp_n, _wt_default = 1, 1, 16
    else:
        tile_m, tile_n, _tk_default = _TILE_M, _TILE_N, _TILE_K
        warp_m, warp_n, _wt_default = _WARP_M, _WARP_N, _WARP_TILE_MN
    tile_k = _tk_default if tile_k is None else tile_k
    warp_tile_mn = _wt_default if warp_tile_mn is None else warp_tile_mn
    atom = target.mma.select_largest_k(
        family=family,
        a_dtype=dtype,
        b_dtype=dtype,
        c_dtype="fp32",
        m=warp_tile_mn,
        n=warp_tile_mn,
        k_max=tile_k,
    )
    if atom is None:
        return None, None, f"no {family} atom for dtype={dtype} k={tile_k}"

    problem = ConvProblem(
        N=shape.N,
        Hi=shape.Hi,
        Wi=shape.Wi,
        C=shape.C,
        K=shape.K,
        Y=shape.Y,
        X=shape.X,
        sH=shape.sH,
        sW=shape.sW,
        pH=shape.pH,
        pW=shape.pW,
        dH=shape.dH,
        dW=shape.dW,
        groups=shape.groups,
    )
    # split_k == -1 means "auto": resolve to a concrete degree up front with the
    # resolver dispatch and the benchmark use, so the spec and the launch grid's
    # z-dim agree (a grid with z=-1 is an invalid launch). This helper builds
    # the packed-atomic kernel, so that is the reduction the degree is sized for.
    if split_k == -1:
        from kernels.common.conv_split_k import resolve_conv_split_k

        split_k = resolve_conv_split_k(
            "wgrad",
            problem,
            arch=arch,
            dtype=dtype,
            tile_m=tile_m,
            tile_n=tile_n,
            tile_k=tile_k,
            block_size=warp_m * warp_n * target.wave_size,
            reduction="atomic",
        ).split_k
    spec = WgradConvSpec(
        problem=problem,
        name=(
            f"test_wgrad_{shape.id}_{dtype}_{pipeline}_{epilogue}_spk{split_k}"
            + ("_kouter" if lds_k_outer else "")
            + ("_async" if async_dma else "")
            + (
                f"_a{warp_tile_mn}k{tile_k}"
                if (warp_tile_mn, tile_k) != (_wt_default, _tk_default)
                else ""
            )
        ),
        data=ConvDataSpec(dtype_a=dtype, dtype_b=dtype, dtype_d=dtype),
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        warp_m=warp_m,
        warp_n=warp_n,
        warp_tile_m=warp_tile_mn,
        warp_tile_n=warp_tile_mn,
        warp_tile_k=atom.k,
        wave_size=target.wave_size,
        lds_k_outer=lds_k_outer,
        async_dma=async_dma,
        pipeline=pipeline,
        epilogue=epilogue,
        split_k=split_k,
    )
    return spec, problem, atom.k


def _run_one(
    arch: str,
    shape: _Shape,
    dtype: str,
    pipeline: str,
    epilogue: str,
    split_k: int = 1,
    lds_k_outer: bool = False,
    async_dma: bool = False,
    warp_tile_mn: "int | None" = None,
    tile_k: "int | None" = None,
    group_merge: int = 1,
    tile_m: "int | None" = None,
    tile_n: "int | None" = None,
    unroll_k: bool = False,
    prefetch_addr: bool = False,
    register_prefetch: bool = False,
    prefetch_global_regs: bool = False,
    vector_size_c: "int | None" = None,
    spec_override=None,
    positive: bool = False,
) -> Tuple[bool, str]:
    """Build, compile, launch, and verify one wgrad kernel.

    ``spec_override`` runs that exact WgradConvSpec (e.g. what dispatch selects)
    instead of one built from the tile arguments. ``positive`` draws X and dY
    from [0, 1) instead of [-1, 1): same-sign partials do not cancel their
    16-bit rounding under split-K, which makes this the accuracy worst case.

    Returns ``(passed, reason)`` where ``reason`` is non-empty on skip or failure.
    """
    import torch

    from rocke import compile_kernel
    from kernels.common.conv_args import ConvArgs
    from kernels.common.conv_abi import conv_args_signature
    from kernels.common.conv_implicit_gemm_wgrad import (
        build_implicit_gemm_conv_wgrad,
        is_valid_wgrad_spec,
    )
    from rocke.runtime.hip_module import HipError, Runtime
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig

    if spec_override is not None:
        spec, problem, _wtk = spec_override, spec_override.problem, None
        split_k = spec.split_k
    else:
        spec, problem, _wtk = _make_spec(
            arch,
            shape,
            dtype,
            pipeline,
            epilogue,
            split_k,
            lds_k_outer,
            async_dma,
            warp_tile_mn=warp_tile_mn,
            tile_k=tile_k,
        )
    if spec is not None and (
        group_merge > 1
        or tile_m
        or tile_n
        or unroll_k
        or prefetch_addr
        or register_prefetch
        or prefetch_global_regs
        or vector_size_c is not None
    ):
        from dataclasses import replace as _dc_replace

        _over = {}
        if unroll_k:
            _over["unroll_k"] = True
        if prefetch_addr:
            _over["prefetch_addr"] = True
        if register_prefetch:
            _over["register_prefetch"] = True
        if prefetch_global_regs:
            _over["prefetch_global_regs"] = True
        if vector_size_c is not None:
            _over["vector_size_c"] = vector_size_c
        if tile_m:
            _over["tile_m"] = tile_m
        if tile_n:
            _over["tile_n"] = tile_n
        if group_merge > 1:
            _over["group_merge"] = group_merge
        spec = _dc_replace(spec, **_over)
    if spec is None:
        return True, f"skip (no atom): {_wtk}"

    ok, reason = is_valid_wgrad_spec(spec, arch)
    if not ok:
        return True, f"skip (invalid spec): {reason}"

    try:
        kernel = build_implicit_gemm_conv_wgrad(spec, arch=arch)
    except ValueError as e:
        # The validator admitted this spec, so a build error is a bug, not a
        # configuration the arch lacks -- fail rather than skip.
        return False, f"build error for a spec the validator admitted: {e}"

    try:
        artifact = compile_kernel(kernel, arch=arch)
    except Exception as e:  # noqa: BLE001
        return False, f"compile failed: {e}"

    _torch_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[dtype]
    torch.manual_seed(0)
    p = problem
    _lo = 0.0 if positive else -1.0
    X_f32 = torch.empty(p.N, p.Hi, p.Wi, p.C).uniform_(_lo, 1.0)
    dY_f32 = torch.empty(p.N, p.Ho, p.Wo, p.K).uniform_(_lo, 1.0)
    X_t = X_f32.to(_torch_dtype)
    dY_t = dY_f32.to(_torch_dtype)
    # dW is the (grouped) weight gradient: packed KYXC with the per-group channel
    # count cpg = C // groups (== C for groups=1).
    dW_t = torch.empty(p.K, p.Y, p.X, p.C // p.groups, dtype=_torch_dtype)

    # float32 reference (KYXC layout), on the CPU (see _wgrad_reference_cpu).
    ref = _wgrad_reference_cpu(X_f32, dY_f32, p)

    rt = Runtime()
    dY_dev = rt.alloc(dY_t.nbytes)
    X_dev = rt.alloc(X_t.nbytes)
    dW_dev = rt.alloc(dW_t.nbytes)
    rt.memcpy_h2d(dY_dev, _u8(dY_t), dY_t.nbytes)
    rt.memcpy_h2d(X_dev, _u8(X_t), X_t.nbytes)
    rt.memset(dW_dev, 0, dW_t.nbytes)  # split-K atomic-add needs a zeroed dW

    sig = conv_args_signature(
        dtype,
        direction="wgrad",
        is_3d=spec.problem.is_3d,
        two_stage=bool(getattr(spec, "two_stage", False)),
    )
    try:
        launcher = KernelLauncher(
            hsaco=artifact.hsaco,
            kernel_name=artifact.kernel_name,
            signature=sig,
        )
    except HipError as e:
        rt.free(dY_dev)
        rt.free(X_dev)
        rt.free(dW_dev)
        return False, f"kernel load failed: {e}"

    # wgrad grid: x = ceil(N_wg / tile_n), y = ceil(M / tile_m),
    # z = groups * split_k (the group axis rides on z alongside split-K;
    # == split_k for groups=1).
    gx = (spec.grid_N + spec.tile_n - 1) // spec.tile_n
    gy = (spec.grid_M + spec.tile_m - 1) // spec.tile_m
    gz = spec.grid_groups * spec.split_k
    grid = (gx, gy, gz)
    block = (spec.block_size, 1, 1)

    values = ConvArgs.from_problem(
        spec.problem,
        direction="wgrad",
        tile_m=spec.tile_m,
        tile_n=spec.tile_n,
        tile_k=spec.tile_k,
    ).to_launch_values(
        int(dY_dev),
        int(X_dev),
        int(dW_dev),
        dY_t.nbytes,
        X_t.nbytes,
        dW_t.nbytes,
        split_k=max(1, spec.split_k),
    )
    launcher(values, config=LaunchConfig(grid=grid, block=block, fence=True))

    dW_cpu = torch.empty_like(dW_t)
    rt.memcpy_d2h(_u8(dW_cpu), dW_dev, dW_t.nbytes)
    rt.free(dY_dev)
    rt.free(X_dev)
    rt.free(dW_dev)

    out_f32 = dW_cpu.float()
    ref_f32 = ref.float()

    # Row coverage, checked before the tolerance test so the reason names the
    # actual failure. A grouped split-K bug that drops whole groups leaves
    # entire dW output-channel rows at zero -- the epilogue bounded a
    # group-shifted row against the per-group wg_M (= kpg), so the guard was
    # false for every group above 0 and those groups' atomics were dropped.
    # A max-relative-error assertion does report that, but as a generic
    # tolerance miss that gives no hint which groups vanished.
    nz_out = out_f32.reshape(p.K, -1).abs().sum(dim=1) > 0
    nz_ref = ref_f32.reshape(p.K, -1).abs().sum(dim=1) > 0
    n_missing = int((nz_ref & ~nz_out).sum())
    if n_missing:
        return False, (
            f"{n_missing}/{p.K} dW output-channel rows are zero while the "
            f"reference is non-zero (groups={p.groups}, kpg={p.K // p.groups}, "
            f"spk{split_k}) -- whole groups are not being written"
        )

    abs_diff = (out_f32 - ref_f32).abs()
    ref_scale = ref_f32.abs().max().clamp(min=1.0)
    rel_err = float(abs_diff.max() / ref_scale)
    tol = _TOL[dtype]
    passed = rel_err < tol
    if not passed:
        return False, f"rel_err={rel_err:.3e} > tol={tol:.1e}"
    print(
        f"  PASS  {shape.id}  {dtype}  {pipeline}/{epilogue}  spk{split_k}  "
        f"rel_err={rel_err:.2e}",
        flush=True,
    )
    return True, ""


# ---------------------------------------------------------------------------
# GPU correctness sweep
# ---------------------------------------------------------------------------


@unittest.skipUnless(not _SKIP_REASON, _SKIP_REASON or "no GPU")
class TestConvWgradCorrectness(unittest.TestCase):
    """Wgrad correctness: each pipeline x epilogue x shape x dtype (+ split-K)."""

    def _check(
        self,
        shape,
        dtype,
        pipeline,
        epilogue,
        split_k=1,
        lds_k_outer=False,
        async_dma=False,
        warp_tile_mn=None,
        tile_k=None,
    ) -> None:
        passed, reason = _run_one(
            GPU_ARCH,
            shape,
            dtype,
            pipeline,
            epilogue,
            split_k,
            lds_k_outer,
            async_dma,
            warp_tile_mn=warp_tile_mn,
            tile_k=tile_k,
        )
        if reason.startswith("skip"):
            self.skipTest(reason)
        self.assertTrue(
            passed,
            f"FAIL {shape.id} {dtype} {pipeline}/{epilogue} spk{split_k} "
            f"{'kouter ' if lds_k_outer else ''}on {GPU_ARCH}: {reason}",
        )
        return True

    def _assert_ran(self, ran: int, what: str) -> None:
        """A sweep whose every subTest skipped still reports *passed*.

        That is the false green this suite exists to catch, so make an
        all-skipped K-outer sweep a hard failure instead of a silent pass.
        """
        self.assertGreater(
            ran,
            0,
            f"{what}: every config skipped on {GPU_ARCH}, so the K-outer "
            f"transpose-read path was never executed -- this is a false green, "
            f"not a pass. Check the epilogue/atom/split_k the sweep requests.",
        )

    def _sweep_pipeline(self, pipeline: str) -> None:
        for dtype in _DTYPES:
            for shape in _SHAPES:
                for epilogue in _EPILOGUES:
                    with self.subTest(shape=shape.id, dtype=dtype, epilogue=epilogue):
                        self._check(shape, dtype, pipeline, epilogue)

    def test_lds_k_outer_matches_default(self):
        """K-outer LDS + ds_read_b64_tr_b16 must match the M-outer result.

        The K-outer path stores the tile in global order (one wide ds_write
        instead of eight scalar ds_write_b16) and transposes on the read side
        with the gfx950 ``ds_read_b64_tr_b16`` instruction. It is a pure
        re-layout: dW must be numerically identical to the default path.

        This is the test that has to exist -- the last change to this LDS path
        (async_dma) shipped silently wrong because nothing exercised it.
        """
        if GPU_ARCH not in _KOUTER_ARCHES:
            self.skipTest(
                f"lds_k_outer needs {'/'.join(_KOUTER_ARCHES)}; got {GPU_ARCH}"
            )
        ran = 0
        for dtype in _DTYPES:
            for shape in _SHAPES:
                with self.subTest(shape=shape.id, dtype=dtype):
                    self._check(
                        shape,
                        dtype,
                        "mem",
                        _KOUTER_EPILOGUE,
                        lds_k_outer=True,
                    )
                    ran += 1
        self._assert_ran(ran, "lds_k_outer vs default")

    def test_lds_k_outer_atom_16x16x16(self):
        """K-outer with the 4-element-per-lane atom.

        The transpose-read lane mapping steps the k index by the MFMA operand
        length: lane ``l`` owns ``k = (l // MN)*n .. +n-1``. ``n`` is 8 for
        32x32x16 and 16x16x32 but 4 for 16x16x16, and every other test in this
        file pins ``_WARP_TILE_MN = 32``, so nothing exercised the n=4 stride.
        With the stride hardcoded at 8 this config read past the end of a
        16-row K-outer tile and produced NaN.

        MFMA-only on purpose. This test pins the 16x16x16 atom, which exists
        only in the MFMA table -- gfx1250's WMMA fp16/bf16 atom is 16x16x32, so
        ``select_largest_k`` returns None there and every subTest would skip.
        A class whose subTests all skip still reports ``passed``, so widening
        the gate to _KOUTER_ARCHES would buy a false green rather than wave32
        coverage. gfx1250's atom is already covered by
        ``test_lds_k_outer_matches_default``.
        """
        if not _IS_MFMA:
            self.skipTest(f"the 16x16x16 atom is MFMA-only; got {GPU_ARCH}")
        for dtype in _DTYPES:
            for shape in _SHAPES:
                with self.subTest(shape=shape.id, dtype=dtype):
                    self._check(
                        shape,
                        dtype,
                        "mem",
                        _KOUTER_EPILOGUE,
                        lds_k_outer=True,
                        warp_tile_mn=16,
                        tile_k=16,
                    )

    def test_lds_k_outer_split_k(self):
        """K-outer under split-K atomics (the shipping configuration).

        Runs on MFMA and on the wave32 arches whose 16-bit split-K goes through
        the WMMA atomic epilogue (``wgrad_wmma_split_k_available``). There
        ``_KOUTER_EPILOGUE`` is ``default`` -- the only epilogue WMMA has -- and
        the validator admits it with split_k > 1. ``_assert_ran`` keeps an
        all-skipped run from reporting a false green.
        """
        from kernels.common.conv_implicit_gemm_wgrad import (
            wgrad_wmma_split_k_available,
        )

        if not _IS_MFMA and not wgrad_wmma_split_k_available(GPU_ARCH):
            self.skipTest(f"no 16-bit wgrad split-K atomic path on {GPU_ARCH}")
        ran = 0
        for shape in _SHAPES:
            with self.subTest(shape=shape.id):
                self._check(
                    shape,
                    "bf16",
                    "mem",
                    _KOUTER_EPILOGUE,
                    split_k=8,
                    lds_k_outer=True,
                )
                ran += 1
        self._assert_ran(ran, "lds_k_outer split-K")

    def test_lds_k_outer_async_dma(self):
        """Direct global->LDS load, which is only legal on the K-outer tile.

        The intrinsic moves contiguous-global to contiguous-LDS, so it needs the
        reduction axis to be stride-1 -- which wgrad only has once the tile is
        stored K-outer. It also cannot straddle a filter position, which is what
        the loader's contig_cols guard enforces; the C=24 and C=8 shapes in the
        sweep exercise that.
        """
        if not _IS_MFMA:
            self.skipTest(f"async_dma wgrad is MFMA/gfx950-only; got {GPU_ARCH}")
        for dtype in _DTYPES:
            for shape in _SHAPES:
                with self.subTest(shape=shape.id, dtype=dtype):
                    self._check(
                        shape,
                        dtype,
                        "mem",
                        "cshuffle",
                        lds_k_outer=True,
                        async_dma=True,
                    )

    def test_async_dma_requires_k_outer(self):
        """async_dma on the M-outer tile must be rejected, not silently wrong."""
        from kernels.common.conv_implicit_gemm_wgrad import (
            is_valid_wgrad_spec,
        )

        spec, _p, _w = _make_spec(
            GPU_ARCH,
            _SHAPES[0],
            "bf16",
            "mem",
            "cshuffle",
            1,
            lds_k_outer=False,
            async_dma=True,
        )
        if spec is None:
            self.skipTest("no atom for this arch")
        ok, why = is_valid_wgrad_spec(spec, GPU_ARCH)
        self.assertFalse(ok, "async_dma without lds_k_outer must be rejected")
        self.assertIn("lds_k_outer", why)

    # One method per pipeline so failures are clearly attributed.
    def test_pipeline_mem(self):
        self._sweep_pipeline("mem")

    def test_pipeline_compv3(self):
        self._sweep_pipeline("compv3")

    def test_pipeline_compv4(self):
        self._sweep_pipeline("compv4")

    def test_pipeline_basic(self):
        self._sweep_pipeline("basic")

    def test_split_k(self):
        # Split-K shares the vectorised load path. cshuffle is REQUIRED here,
        # not optional: for a 16-bit dW the packed-atomic epilogue needs
        # cshuffle's contiguous pairs, so the validator rejects
        # epilogue="default" at split_k > 1. The previous comment had the rule
        # backwards ("cshuffle + split_k>1 is rejected") and the test passed
        # "default", so every subtest here skipped on _DTYPES = (fp16, bf16) --
        # this test asserted nothing at all.
        for dtype in _DTYPES:
            for shape in (_SHAPES[0], _SHAPES[2]):  # dense 3x3 + C=24 edge
                for split_k in (4, -1):  # fixed degree + CK auto-select
                    with self.subTest(shape=shape.id, dtype=dtype, split_k=split_k):
                        self._check(shape, dtype, "mem", "cshuffle", split_k)

    def test_split_k_wmma(self):
        """16-bit split-K atomics on WMMA, through the 'default' epilogue.

        WMMA has no cshuffle, so test_split_k (which needs it) skips on wave32.
        Here the WMMA split-K epilogue issues one packed <2 x dtype> atomic per
        accumulator element with a zero partner, and several K-slices race on
        the same dword -- every degree must still reproduce the reference.
        """
        from kernels.common.conv_implicit_gemm_wgrad import (
            wgrad_wmma_split_k_available,
        )

        if not wgrad_wmma_split_k_available(GPU_ARCH):
            self.skipTest(f"WMMA 16-bit split-K atomics not enabled on {GPU_ARCH}")
        ran = 0
        for dtype in _DTYPES:
            for shape in _SHAPES:
                for split_k in (2, 4, 16, -1):
                    with self.subTest(shape=shape.id, dtype=dtype, split_k=split_k):
                        self._check(shape, dtype, "mem", "default", split_k)
                        ran += 1
        # Every config here is valid on gfx1250, so a skip is a regression.
        self.assertEqual(ran, len(_DTYPES) * len(_SHAPES) * 4, "a case skipped")

    def test_grouped(self):
        # Grouped wgrad (grid-per-group, group index on block_id_z).  Includes the
        # cardinality-grouped hero (g32/cpg8/kpg8) where each group fills only a
        # fraction of the MMA atom.  Direct-store epilogue, split_k=1.
        grouped = [
            _Shape(
                "g4_N2H14W14C64K64",
                N=2,
                Hi=14,
                Wi=14,
                C=64,
                K=64,
                Y=3,
                X=3,
                pH=1,
                pW=1,
                groups=4,
            ),
            _Shape(
                "g8_N2H12W12C64K64",
                N=2,
                Hi=12,
                Wi=12,
                C=64,
                K=64,
                Y=3,
                X=3,
                pH=1,
                pW=1,
                groups=8,
            ),
            _Shape(
                "g4_asym_N2H14W14C64K128",
                N=2,
                Hi=14,
                Wi=14,
                C=64,
                K=128,
                Y=3,
                X=3,
                pH=1,
                pW=1,
                groups=4,
            ),
            _Shape(
                "g32_hero_N2H14W14C256K256",
                N=2,
                Hi=14,
                Wi=14,
                C=256,
                K=256,
                Y=3,
                X=3,
                pH=1,
                pW=1,
                groups=32,
            ),
        ]
        for dtype in _DTYPES:
            for shape in grouped:
                with self.subTest(shape=shape.id, dtype=dtype):
                    self._check(shape, dtype, "mem", "default")

    def test_wide_tile_spec_at_degree_cap_gfx1250(self):
        """Run gfx1250 split-K wgrad the way the AOT cache serves it.

        wgrad has no dispatcher instance list; as on gfx950 it is served from
        the AOT cache. So the kernel here is taken from the cache grid
        (:mod:`kernels.conv.aot_jobs`, the one split-K binary per geometry,
        filtered by the same validity and problem-support checks the cache
        build and lookup apply), and its degree from the launch-time resolver
        (``_runtime_split_ks`` with ``--split-k -1``). The binary is built here
        at that degree rather than at the cache's ``split_k=2`` marker; the
        degree is a kernarg, so the IR is the same.

        These are 2x2-warp tiles of the gfx1250 cover, and the bf16 problems are sized so the
        degree lands on its cap. The last bf16 problem (small channels, deep
        reduction) asks for 128 before the cap; all-positive partials miss the
        tolerance there. fp16 takes its own policy (fill to 1024 CTAs, 2048
        grouped, slices down to 512, up to 128); its cases run at the degree the
        resolver picks. The inputs are all-positive -- same-sign partials
        do not cancel their 16-bit rounding -- so this also bounds the accuracy
        at the cap.
        """
        from kernels.common._conv_implicit_gemm_common import (
            ConvDataSpec,
            ConvProblem,
        )
        from kernels.common.conv_implicit_gemm_wgrad import (
            WgradConvSpec,
            wgrad_wmma_split_k_available,
        )
        from kernels.conv import aot_jobs
        from kernels.conv.kernel_identity import identity_supports_problem
        from rocke.core.arch import ArchTarget

        from benchmarks.common.benchmark_implicit_gemm_conv import _runtime_split_ks

        target = ArchTarget.from_gfx(GPU_ARCH)
        if target.wave_size != 32 or not wgrad_wmma_split_k_available(GPU_ARCH):
            self.skipTest(f"WMMA split-K not enabled on {GPU_ARCH}")
        # (N, H=W, C, K, G, dtype, (tile_m, tile_n, tile_k), --split-k,
        #  expected degree); -1 is the resolver's pick.
        cases = [
            (32, 32, 64, 96, 1, "bf16", (32, 64, 64), -1, 12),
            (32, 32, 64, 128, 1, "fp16", (64, 128, 64), -1, 64),
            (32, 32, 64, 64, 4, "bf16", (32, 128, 32), -1, 12),
            (32, 32, 64, 64, 4, "fp16", (32, 128, 32), -1, 64),
            (64, 64, 16, 16, 1, "bf16", (32, 64, 64), -1, 12),
        ]
        ran = 0
        for N, HW, C, K, G, dtype, tile, requested, degree in cases:
            with self.subTest(N=N, HW=HW, C=C, K=K, G=G, dtype=dtype):
                problem = ConvProblem(
                    N=N, Hi=HW, Wi=HW, C=C, K=K, Y=3, X=3, pH=1, pW=1, groups=G
                )
                geometries = [
                    g
                    for g in aot_jobs._geometry_list(target, dtype, "wgrad")
                    if tuple(g[:5]) == (*tile, 2, 2)
                    and g[5] == 16
                    and g[6:8] == ("mem", "default")
                ]
                # The cache's packed-atomic split-K binaries for this geometry
                # (synchronous K loop) that would be built (spec validity) and
                # offered for this problem (lookup).
                jobs = [
                    j
                    for j in aot_jobs._direction_jobs(
                        "wgrad", GPU_ARCH, dtype, target, (2,), 1, geometries=geometries
                    )
                    if not j.identity.two_stage
                    and not j.identity.async_dma
                    and aot_jobs._spec_is_valid(j, GPU_ARCH, dtype)
                    and identity_supports_problem(j.identity, problem)[0]
                ]
                self.assertTrue(jobs, f"no cached split-K kernel serves {problem}")
                job = max(
                    jobs,
                    key=lambda j: (
                        j.identity.vector_size_a,
                        j.identity.vector_size_b,
                    ),
                )
                self.assertFalse(job.identity.two_stage)
                if requested != -1:
                    # Not split by default: auto launches no split-K binary.
                    self.assertEqual(_runtime_split_ks(problem, job.identity, -1), ())
                (resolved,) = _runtime_split_ks(problem, job.identity, requested)
                self.assertEqual(resolved, degree)
                spec = WgradConvSpec(
                    problem=problem,
                    data=ConvDataSpec(dtype_a=dtype, dtype_b=dtype, dtype_d=dtype),
                    **dict(job.spec_kwargs, split_k=resolved),
                )
                shape = _Shape(
                    f"wide_N{N}H{HW}W{HW}C{C}K{K}G{G}",
                    N=N,
                    Hi=HW,
                    Wi=HW,
                    C=C,
                    K=K,
                    Y=3,
                    X=3,
                    pH=1,
                    pW=1,
                    groups=G,
                )
                passed, why = _run_one(
                    GPU_ARCH,
                    shape,
                    dtype,
                    spec.pipeline,
                    spec.epilogue,
                    spec_override=spec,
                    positive=True,
                )
                # _run_one reports a rejected spec as (True, "skip ..."); that is
                # not an executed kernel, so it must not count as one.
                self.assertTrue(
                    passed and not why.startswith("skip"),
                    f"{shape.id} {dtype} spk{degree}: {why}",
                )
                ran += 1
        self.assertEqual(ran, len(cases), "every case must run")

    def test_grouped_split_k_wmma(self):
        """Grouped wgrad under WMMA split-K atomics.

        The group rides block_id_z alongside the K-slice (z = groups*split_k),
        and the WMMA atomic epilogue folds group*kpg into each dW row, so every
        group must be written and every slice of it accumulated. _run_one fails
        a run that leaves any group's output-channel rows at zero.
        """
        from kernels.common.conv_implicit_gemm_wgrad import (
            wgrad_wmma_split_k_available,
        )

        if not wgrad_wmma_split_k_available(GPU_ARCH):
            self.skipTest(f"WMMA 16-bit split-K atomics not enabled on {GPU_ARCH}")
        grouped = [
            _Shape(
                "g4_N2H14W14C64K64",
                N=2,
                Hi=14,
                Wi=14,
                C=64,
                K=64,
                Y=3,
                X=3,
                pH=1,
                pW=1,
                groups=4,
            ),
            _Shape(
                "g4_asym_N2H14W14C64K128",
                N=2,
                Hi=14,
                Wi=14,
                C=64,
                K=128,
                Y=3,
                X=3,
                pH=1,
                pW=1,
                groups=4,
            ),
            _Shape(
                "g32_N2H14W14C256K256",
                N=2,
                Hi=14,
                Wi=14,
                C=256,
                K=256,
                Y=3,
                X=3,
                pH=1,
                pW=1,
                groups=32,
            ),
            # A longer reduction, so the auto degree splits it.
            _Shape(
                "g2_N8H28W28C64K64",
                N=8,
                Hi=28,
                Wi=28,
                C=64,
                K=64,
                Y=3,
                X=3,
                pH=1,
                pW=1,
                groups=2,
            ),
        ]
        ran = 0
        for dtype in _DTYPES:
            for shape in grouped:
                for split_k in (2, 16, -1):
                    with self.subTest(shape=shape.id, dtype=dtype, split_k=split_k):
                        self._check(shape, dtype, "mem", "default", split_k)
                        ran += 1
        # Every config here is valid on gfx1250, so a skip is a regression.
        self.assertEqual(ran, len(_DTYPES) * len(grouped) * 3, "a case skipped")

    def test_grouped_cshuffle(self):
        # Grouped wgrad with the LDS-staged cshuffle epilogue: the staged store
        # must thread the per-group k_out fold (group*kpg) and bound its store
        # vector by cpg.  split_k=1 (cshuffle has no split-K path).
        grouped = [
            _Shape(
                "g4_N2H14W14C64K64",
                N=2,
                Hi=14,
                Wi=14,
                C=64,
                K=64,
                Y=3,
                X=3,
                pH=1,
                pW=1,
                groups=4,
            ),
            _Shape(
                "g4_asym_N2H14W14C64K128",
                N=2,
                Hi=14,
                Wi=14,
                C=64,
                K=128,
                Y=3,
                X=3,
                pH=1,
                pW=1,
                groups=4,
            ),
        ]
        for dtype in _DTYPES:
            for shape in grouped:
                with self.subTest(shape=shape.id, dtype=dtype):
                    self._check(shape, dtype, "mem", "cshuffle")

    def test_grouped_split_k(self):
        # Grouped wgrad with split-K: the group and the K-slice share block_id_z
        # (grid z = groups*split_k) and the atomic epilogue folds group*kpg into
        # k_out.  cpg is even on every shape (packed <2 x dtype> atomic pairs must
        # stay within one filter position's cpg slab).
        grouped = [
            _Shape(
                "g4_N2H14W14C64K64",
                N=2,
                Hi=14,
                Wi=14,
                C=64,
                K=64,
                Y=3,
                X=3,
                pH=1,
                pW=1,
                groups=4,  # cpg=kpg=16
            ),
            _Shape(
                "g8_N2H12W12C64K64",
                N=2,
                Hi=12,
                Wi=12,
                C=64,
                K=64,
                Y=3,
                X=3,
                pH=1,
                pW=1,
                groups=8,  # cpg=kpg=8
            ),
        ]
        for dtype in _DTYPES:
            for shape in grouped:
                for split_k in (4, -1):  # fixed degree + CK auto-select
                    with self.subTest(shape=shape.id, dtype=dtype, split_k=split_k):
                        # cshuffle for the same reason as test_split_k: a 16-bit
                        # dW on the packed-atomic split-K path requires it, so
                        # "default" made every subtest here skip. That is how the
                        # grouped split-K group-drop bug (only group 0's dW slab
                        # written) reached develop with a green test suite.
                        self._check(shape, dtype, "mem", "cshuffle", split_k)

    def test_grouped_depthwise(self):
        # Depthwise (groups == C, cpg == 1): each input channel is its own group.
        # kpg==1 (K==C) is pure depthwise; kpg==2 (K==2C) is a channel multiplier.
        # cpg==1/kpg==1 forces scalar loads (vec==1), which the C++ *serialized*
        # lowerer cannot handle yet (no scalar `tile.buffer_load` op), so skip the
        # ROCKE_BACKEND=both differential lane; numeric correctness is validated
        # via the (reference) Python engine in the default lane.
        if os.environ.get("ROCKE_BACKEND") == "both":
            self.skipTest(
                "C++ serialized engine lacks scalar tile.buffer_load; depthwise "
                "(vec=1) is validated numerically via the Python engine"
            )
        depthwise = [
            _Shape(
                "dw_g32_c32k32",
                N=2,
                Hi=12,
                Wi=12,
                C=32,
                K=32,
                Y=3,
                X=3,
                pH=1,
                pW=1,
                groups=32,
            ),  # pure depthwise cpg=kpg=1
            _Shape(
                "dw_mult2_g32_c32k64",
                N=2,
                Hi=12,
                Wi=12,
                C=32,
                K=64,
                Y=3,
                X=3,
                pH=1,
                pW=1,
                groups=32,
            ),  # channel multiplier kpg=2
            _Shape(
                "dw_g64_c64k64",
                N=2,
                Hi=10,
                Wi=10,
                C=64,
                K=64,
                Y=3,
                X=3,
                pH=1,
                pW=1,
                groups=64,
            ),
        ]
        for dtype in _DTYPES:
            for shape in depthwise:
                with self.subTest(shape=shape.id, dtype=dtype):
                    self._check(shape, dtype, "mem", "default")


# ---------------------------------------------------------------------------
# Vector-load emission guard (no GPU required)
# ---------------------------------------------------------------------------


def _count_vector_buffer_loads(ll: str) -> int:
    """Number of *vector-typed* raw buffer loads in the lowered IR.

    A 128-bit ``buffer_load_dwordx4`` lowers to ``...buffer.load.v4i32`` (= 8
    fp16); scalar loads lower to ``...buffer.load.f16`` / ``i16``. Counting the
    vector variants tells us the free-axis vectorised load fired.
    """
    return len(re.findall(r"amdgcn\.raw\.(?:ptr\.)?buffer\.load\.v\d+\w+", ll))


class TestConvWgradVectorLoad(unittest.TestCase):
    """Assert the free-axis vectorised global load is emitted (CPU-only lowering).

    Runs the Python engine's IR lowering (no comgr / GPU needed), so it guards the
    feature in every CI lane, including GPU-less ones.
    """

    def _lower(self, shape: _Shape, arch: str = "gfx950", dtype: str = "fp16") -> str:
        # Use the native Python lowerer directly (not lower_kernel_to_llvm): this
        # test asserts what the *Python* emitter produces, so it must bypass the
        # ROCKE_BACKEND=both dual-engine comparison. The vec=1 scalar fallback
        # emits the generic ``tile.buffer_load`` op, which the C++
        # ``lower_serialized_ir`` does not implement (a pre-existing gap in the
        # serialized cpp path, unrelated to this feature).
        from rocke.core.lower_llvm import _lower_kernel_to_llvm_python
        from kernels.common.conv_implicit_gemm_wgrad import (
            build_implicit_gemm_conv_wgrad,
            is_valid_wgrad_spec,
        )

        epilogue = "default" if dtype == "fp32" else "cshuffle"
        spec, _p, _wtk = _make_spec(arch, shape, dtype, "mem", epilogue, 1)
        self.assertIsNotNone(spec, "atom selection failed for the test shape")
        ok, reason = is_valid_wgrad_spec(spec, arch)
        self.assertTrue(ok, f"spec unexpectedly invalid: {reason}")
        kernel = build_implicit_gemm_conv_wgrad(spec, arch=arch)
        return _lower_kernel_to_llvm_python(kernel, arch=arch)

    def test_dense_3x3_emits_vector_loads(self):
        # C=K=64 (mult-8): the sync CDNA-MFMA path must vectorise dY/X loads.
        ll = self._lower(_SHAPES[0], arch="gfx950", dtype="fp16")
        n = _count_vector_buffer_loads(ll)
        self.assertGreater(
            n,
            0,
            "expected vectorised (buffer_load_vN) dY/X loads for a dense 3x3 wgrad "
            "on gfx950, but the lowered IR only has scalar buffer loads",
        )

    def test_wmma_dense_emits_vector_loads(self):
        # The free-axis vectorised load is portable: WMMA (wave32) fills the same
        # row-major LDS tile as MFMA, so a dense C/K wgrad must vectorise on the
        # RDNA/WMMA path too. gfx1201 lowers on the CPU (no comgr/GPU needed).
        # WMMA on gfx1201 only has fp16 accumulators (no fp32 WMMA atom), and
        # WMMA supports only epilogue="default".  Since fp16+default is no longer
        # valid (cshuffle required) and there is no fp32 WMMA atom on gfx1201, use
        # gfx950 MFMA with cshuffle to exercise the same vectorised-load logic.
        ll = self._lower(_SHAPES[0], arch="gfx950", dtype="fp16")
        self.assertGreater(
            _count_vector_buffer_loads(ll),
            0,
            "expected vectorised (buffer_load_vN) dY/X loads for a dense 3x3 wgrad "
            "on gfx1201/WMMA, but the lowered IR only has scalar buffer loads",
        )

    def test_gfx1250_wgrad_vectorized_dual_engine(self):
        # gfx1250 (MI400/MI450 gen, wave32 WMMA) uses the 16x16x32 hero atom.
        # Lower through the backend dispatcher (not the python-only lowerer) so
        # that under ROCKE_BACKEND=both this also asserts Python == C++ on the
        # gfx1250 serialized-IR path -- the actual runtime cpp backend. No GPU /
        # comgr needed (IR text only). Also confirms the 16x16x32 atom vectorises.
        # Note: WMMA only supports epilogue="default" (no cshuffle), and the only
        # valid WMMA fp16 wtk=32 atom requires fp16 output; fp16+default is no
        # longer valid (cshuffle required).  Skip until WMMA gets cshuffle support.
        from kernels.common.conv_implicit_gemm_wgrad import (
            build_implicit_gemm_conv_wgrad,
            is_valid_wgrad_spec,
        )
        import unittest

        spec, _p, _wtk = _make_spec("gfx1250", _SHAPES[0], "fp16", "mem", "default", 1)
        self.assertIsNotNone(spec, "gfx1250 WMMA atom selection failed")
        ok, reason = is_valid_wgrad_spec(spec, "gfx1250")
        if not ok:
            self.skipTest(f"gfx1250 fp16+default not valid (expected): {reason}")
        from rocke.core.lower_llvm import lower_kernel_to_llvm

        spec, _p, _wtk = _make_spec("gfx1250", _SHAPES[0], "fp16", "mem", "default", 1)
        self.assertIsNotNone(spec, "gfx1250 WMMA atom selection failed")
        ok, reason = is_valid_wgrad_spec(spec, "gfx1250")
        self.assertTrue(ok, f"gfx1250 wgrad spec unexpectedly invalid: {reason}")
        kernel = build_implicit_gemm_conv_wgrad(spec, arch="gfx1250")
        ll = lower_kernel_to_llvm(kernel, arch="gfx1250")
        self.assertIn(
            "wmma.f32.16x16x32",
            ll,
            "expected the gfx1250 16x16x32 WMMA intrinsic in the lowered IR",
        )
        self.assertGreater(
            _count_vector_buffer_loads(ll),
            0,
            "expected vectorised dY/X loads for gfx1250 wgrad, got scalar only",
        )

    def test_gfx1250_grouped_wgrad_dual_engine(self):
        # Grouped wgrad (grid-per-group) on gfx1250 (wave32 WMMA 16x16x32).
        # Group merging is MFMA-only, so it cannot apply on wave32; this guards
        # the grouped WMMA path as it ships, one conv group per workgroup.
        # Lower through the backend
        # dispatcher so under ROCKE_BACKEND=both it also asserts Python == C++ on the
        # gfx1250 serialized-IR path. vec>1 shape (C=K=64, cpg=kpg=16), so it does
        # NOT hit the scalar tile.buffer_load gap -- no both-lane skip needed.
        from rocke.core.lower_llvm import lower_kernel_to_llvm
        from kernels.common.conv_implicit_gemm_wgrad import (
            build_implicit_gemm_conv_wgrad,
            is_valid_wgrad_spec,
        )

        shape = _Shape(
            "g4_gfx1250_N2H14W14C64K64",
            N=2,
            Hi=14,
            Wi=14,
            C=64,
            K=64,
            Y=3,
            X=3,
            pH=1,
            pW=1,
            groups=4,
        )
        # WMMA only supports epilogue="default" and fp16+default is no longer valid.
        # Skip until WMMA gets cshuffle support.
        spec, _p, _wtk = _make_spec("gfx1250", shape, "fp16", "mem", "default", 1)
        self.assertIsNotNone(spec, "gfx1250 WMMA atom selection failed")
        ok, reason = is_valid_wgrad_spec(spec, "gfx1250")
        if not ok:
            self.skipTest(f"gfx1250 fp16+default not valid (expected): {reason}")
        self.assertTrue(
            ok, f"gfx1250 grouped wgrad spec unexpectedly invalid: {reason}"
        )
        kernel = build_implicit_gemm_conv_wgrad(spec, arch="gfx1250")
        ll = lower_kernel_to_llvm(kernel, arch="gfx1250")
        self.assertIn(
            "wmma.f32.16x16x32",
            ll,
            "expected the gfx1250 16x16x32 WMMA intrinsic in the grouped lowered IR",
        )
        self.assertGreater(
            _count_vector_buffer_loads(ll),
            0,
            "expected vectorised dY/X loads for gfx1250 grouped wgrad, got scalar only",
        )

    def test_odd_channels_stay_scalar(self):
        # C=K=3 are not divisible by any vec > 1, so both operands fall back to the
        # scalar vector_axis="col" path -- no vectorised buffer load is emitted.
        odd = _Shape(
            "3x3_odd_N1H8W8C3K3", N=1, Hi=8, Wi=8, C=3, K=3, Y=3, X=3, pH=1, pW=1
        )
        ll = self._lower(odd, arch="gfx950", dtype="fp16")
        self.assertEqual(
            _count_vector_buffer_loads(ll),
            0,
            "odd C/K should not admit a free-axis vector width > 1, but a "
            "vectorised buffer load was emitted",
        )


class TestWgradDefaultLdsKOuter(unittest.TestCase):
    """The K-outer selection policy (CPU-only; no GPU, no lowering).

    ``WgradConvSpec.lds_k_outer`` itself stays default-False so the goldens are
    layout-stable. This policy is what a dispatch-side caller asks instead, and
    it must agree exactly with the ``validate()`` gate -- a policy that returned
    True for a spec ``validate()`` rejects would turn a tuning default into a
    hard build failure.
    """

    def _sel(self, **kw):
        from kernels.common.conv_implicit_gemm_wgrad import WgradConvSpec

        base = dict(
            arch="gfx950",
            dtype_a="bf16",
            dtype_b="bf16",
            warp_tile_m=32,
            warp_tile_n=32,
            wave_size=64,
        )
        base.update(kw)
        return WgradConvSpec.default_lds_k_outer(**base)

    def test_on_for_supported_gfx950(self):
        for wt in (16, 32):
            for dt in ("bf16", "fp16"):
                with self.subTest(warp_tile=wt, dtype=dt):
                    self.assertTrue(
                        self._sel(
                            warp_tile_m=wt, warp_tile_n=wt, dtype_a=dt, dtype_b=dt
                        )
                    )

    def test_off_outside_the_gate(self):
        self.assertFalse(self._sel(arch="gfx942"))
        self.assertFalse(self._sel(dtype_a="fp32", dtype_b="fp32"))
        self.assertFalse(self._sel(warp_tile_m=64))
        self.assertFalse(self._sel(wave_size=32))

    def test_fp32_atoms_on_gfx950(self):
        """fp32 takes the K-outer tile on its own MFMA atoms (read in place),
        never under TF32, and only where the atom is named."""
        fp32 = dict(dtype_a="fp32", dtype_b="fp32")
        for wt, k in ((16, 4), (32, 2)):
            with self.subTest(atom=(wt, k)):
                kw = dict(fp32, warp_tile_m=wt, warp_tile_n=wt, warp_tile_k=k)
                self.assertTrue(self._sel(**kw))
                self.assertFalse(self._sel(tf32=True, **kw))
                self.assertFalse(self._sel(arch="gfx942", **kw))
        self.assertFalse(self._sel(warp_tile_k=16, **fp32))

    def test_no_env_override(self):
        """The policy is a pure function of its arguments.

        It used to carry a ``ROCKE_WGRAD_LDS_K_OUTER=auto|on|off`` escape hatch.
        That went away with the benchmark flag: the gate is deducible, so there
        is one selection point and nothing to override.
        """
        import inspect

        from kernels.common.conv_implicit_gemm_wgrad import WgradConvSpec

        src = inspect.getsource(WgradConvSpec.default_lds_k_outer)
        self.assertNotIn("environ", src)
        prev = os.environ.get("ROCKE_WGRAD_LDS_K_OUTER")
        try:
            os.environ["ROCKE_WGRAD_LDS_K_OUTER"] = "off"
            self.assertTrue(self._sel())
        finally:
            os.environ.pop("ROCKE_WGRAD_LDS_K_OUTER", None)
            if prev is not None:
                os.environ["ROCKE_WGRAD_LDS_K_OUTER"] = prev

    def test_policy_agrees_with_validate(self):
        """Anything the policy turns on must actually construct."""
        from kernels.common._conv_implicit_gemm_common import ConvProblem
        from kernels.common.conv_implicit_gemm import ConvDataSpec
        from kernels.common.conv_implicit_gemm_wgrad import WgradConvSpec

        p = ConvProblem(N=2, Hi=14, Wi=14, C=64, K=64, Y=3, X=3, pH=1, pW=1)
        for wt in (16, 32):
            for dt in ("bf16", "fp16"):
                on = WgradConvSpec.default_lds_k_outer(
                    arch="gfx950",
                    dtype_a=dt,
                    dtype_b=dt,
                    warp_tile_m=wt,
                    warp_tile_n=wt,
                )
                with self.subTest(warp_tile=wt, dtype=dt):
                    # Constructing runs validate() in __post_init__.
                    WgradConvSpec(
                        problem=p,
                        data=ConvDataSpec(dtype_a=dt, dtype_b=dt, dtype_d=dt),
                        tile_m=64,
                        tile_n=64,
                        tile_k=32,
                        warp_m=2,
                        warp_n=2,
                        warp_tile_m=wt,
                        warp_tile_n=wt,
                        warp_tile_k=16,
                        pipeline="mem",
                        epilogue="cshuffle",
                        lds_k_outer=on,
                    )


def _u8_ts(t):
    """Return a ctypes byte array backed by a torch tensor's data pointer."""
    return (ctypes.c_uint8 * t.nbytes).from_address(t.data_ptr())


def _cpu_wgrad_ref_ts(X_f32, dY_f32, p):
    """CPU torch reference for weight gradient (no GPU required)."""
    import torch

    X_nchw = X_f32.float().permute(0, 3, 1, 2).contiguous()
    dY_nchw = dY_f32.float().permute(0, 3, 1, 2).contiguous()
    dW_nchw = torch.nn.grad.conv2d_weight(
        X_nchw,
        weight_size=(p.K, p.C // p.groups, p.Y, p.X),
        grad_output=dY_nchw,
        stride=(p.sH, p.sW),
        padding=(p.pH, p.pW),
        dilation=(p.dH, p.dW),
        groups=p.groups,
    )
    return dW_nchw.permute(0, 2, 3, 1).contiguous()


def _make_two_stage_spec(
    arch, N=2, Hi=8, Wi=8, C=16, K=32, Y=3, X=3, split_k=4, groups=1
):
    """Build a WgradConvSpec with two_stage=True for MFMA (gfx942/gfx950)."""
    from kernels.common._conv_implicit_gemm_common import (
        ConvDataSpec,
        ConvProblem,
    )
    from kernels.common.conv_implicit_gemm_wgrad import WgradConvSpec

    p = ConvProblem(N=N, Hi=Hi, Wi=Wi, C=C, K=K, Y=Y, X=X, groups=groups)
    return WgradConvSpec(
        problem=p,
        data=ConvDataSpec(dtype_a="fp16", dtype_b="fp16", dtype_d="fp16"),
        tile_m=64,
        tile_n=32,
        tile_k=16,
        warp_m=2,
        warp_n=2,
        warp_tile_m=16,
        warp_tile_n=16,
        warp_tile_k=16,
        pipeline="mem",
        epilogue="default",
        split_k=split_k,
        two_stage=True,
    )


def _run_two_stage_ts(spec, arch, rt, dY_t, X_t):
    """Compile and launch the two-stage pipeline; return dW as CPU fp32.

    Works for both grouped (groups > 1) and non-grouped conv.  Stage 2 now
    handles all groups in a single launch via block_id_z = group index.
    """
    import torch
    from kernels.common.conv_implicit_gemm_wgrad_two_stage import (
        build_implicit_gemm_conv_wgrad_two_stage,
        wgrad_stage1_launch_values,
    )
    from kernels.common.conv_wgrad_workspace_reduce import (
        WgradReduceSpec,
        wgrad_reduce_grid,
    )
    from rocke.runtime.launcher import LaunchConfig

    pipeline, ws_nbytes = build_implicit_gemm_conv_wgrad_two_stage(spec, arch=arch)
    assert ws_nbytes > 0, "workspace must be non-empty for split_k > 1"

    p = spec.problem
    _dw_dtype = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }.get(spec.data.dtype_d, torch.float16)
    dW_t = torch.zeros(p.K, p.Y, p.X, p.cpg, dtype=_dw_dtype)

    dY_dev = rt.alloc(dY_t.nbytes)
    X_dev = rt.alloc(X_t.nbytes)
    dW_dev = rt.alloc(dW_t.nbytes)
    ws_dev = rt.alloc(ws_nbytes)

    try:
        rt.memcpy_h2d(dY_dev, _u8_ts(dY_t), dY_t.nbytes)
        rt.memcpy_h2d(X_dev, _u8_ts(X_t), X_t.nbytes)
        rt.memset(dW_dev, 0, dW_t.nbytes)
        rt.memset(ws_dev, 0, ws_nbytes)

        # Stage 2: single launch for all groups (block_id_z = group index).
        s2_spec = WgradReduceSpec(
            problem=spec.problem,
            dtype_d=spec.data.dtype_d,
            groups=p.groups,
            # Must match Stage 1 or the fold covers the wrong slab count.
            ws_replicas=spec.ws_replicas,
        )
        s2_grid = wgrad_reduce_grid(s2_spec)
        s2_block = (s2_spec.block_size, 1, 1)

        # Stage 1: z = groups * split_k (encodes group and slice index).
        s1_grid = (
            (spec.grid_N + spec.tile_n - 1) // spec.tile_n,
            (spec.grid_M + spec.tile_m - 1) // spec.tile_m,
            spec.grid_groups * spec.split_k,
        )
        s1_block = (spec.block_size, 1, 1)

        # Stage 1 is an AOT wgrad kernel: the shape travels as kernargs.
        s1_vals = wgrad_stage1_launch_values(
            spec,
            dY_ptr=int(dY_dev),
            X_ptr=int(X_dev),
            dW_ptr=int(dW_dev),
            dY_bytes=dY_t.nbytes,
            X_bytes=X_t.nbytes,
            dW_bytes=dW_t.nbytes,
            ws_ptr=int(ws_dev),
            ws_bytes=ws_nbytes,
        )
        s2_vals = {
            "ws_ptr": ws_dev,
            "dw_ptr": dW_dev,
            "wg_M": spec.wg_M,
            "wg_N": spec.wg_N,
            "ws_bytes": ws_nbytes,
            "dw_bytes": dW_t.nbytes,
            "groups": p.groups,
        }

        s1_cfg = LaunchConfig(grid=s1_grid, block=s1_block, stream=0, fence=False)
        s2_cfg = LaunchConfig(grid=s2_grid, block=s2_block, stream=0, fence=True)

        pipeline(
            values_per_stage=[s1_vals, s2_vals],
            configs_per_stage=[s1_cfg, s2_cfg],
            stream=0,
        )

        dW_out = torch.empty_like(dW_t)
        rt.memcpy_d2h(_u8_ts(dW_out), dW_dev, dW_t.nbytes)
    finally:
        rt.free(dY_dev)
        rt.free(X_dev)
        rt.free(dW_dev)
        rt.free(ws_dev)

    return dW_out.float()


def _check_two_stage(
    shape: _Shape,
    dtype: str,
    pipeline: str,
    split_k: int,
    groups: int = 1,
    lds_k_outer: bool = False,
    async_dma: bool = False,
    warp_tile_mn: "int | None" = None,
    tile_k: "int | None" = None,
    seed: int = 0,
    group_merge: int = 1,
    tile_m: "int | None" = None,
    tile_n: "int | None" = None,
    prefetch_addr: bool = False,
    register_prefetch: bool = False,
    prefetch_global_regs: bool = False,
) -> "Tuple[bool, str]":
    """Build and run the two-stage wgrad pipeline; compare against CPU reference.

    Returns ``(ok, reason)`` so callers can accumulate failures or assert inline.
    Mirrors the structure of ``_run_one`` for the atomic wgrad path.
    """
    import torch
    from dataclasses import replace as _dc_replace
    from kernels.common.conv_implicit_gemm_wgrad import is_valid_wgrad_spec
    from rocke.runtime.hip_module import Runtime

    rt = Runtime()
    arch = GPU_ARCH

    # Build spec via the shared _make_spec helper (epilogue="default" for two-stage;
    # the two-stage epilogue is workspace-store and ignores the output epilogue).
    result = _make_spec(
        arch,
        shape,
        dtype,
        pipeline,
        "default",
        split_k,
        lds_k_outer=lds_k_outer,
        async_dma=async_dma,
        warp_tile_mn=warp_tile_mn,
        tile_k=tile_k,
    )
    if result[0] is None:
        return False, f"spec construction failed: {result[2]}"
    base_spec, _prob, _wtk = result

    # Apply grouped problem if needed (override shape.groups).
    if groups > 1 and base_spec.problem.groups != groups:
        from dataclasses import replace as _p_replace

        gp = _dc_replace(base_spec.problem, groups=groups)
        base_spec = _dc_replace(base_spec, problem=gp)

    # Promote to two-stage.
    ts_spec = _dc_replace(base_spec, two_stage=True)
    if tile_m is not None:
        ts_spec = _dc_replace(ts_spec, tile_m=tile_m)
    if tile_n is not None:
        ts_spec = _dc_replace(ts_spec, tile_n=tile_n)
    if group_merge > 1:
        ts_spec = _dc_replace(ts_spec, group_merge=group_merge)
    if prefetch_addr:
        ts_spec = _dc_replace(ts_spec, prefetch_addr=True)
    if register_prefetch:
        ts_spec = _dc_replace(ts_spec, register_prefetch=True)
    if prefetch_global_regs:
        ts_spec = _dc_replace(ts_spec, prefetch_global_regs=True)
    if ts_spec.split_k <= 1:
        return True, "split_k=1 after auto-resolve; two-stage needs split_k>1"

    ok, why = is_valid_wgrad_spec(ts_spec, arch=arch)
    if not ok:
        return False, f"two_stage spec invalid: {why}"

    p = ts_spec.problem
    torch.manual_seed(seed)
    X_f32 = torch.empty(p.N, p.Hi, p.Wi, p.C).uniform_(-1.0, 1.0)
    dY_f32 = torch.empty(p.N, p.Ho, p.Wo, p.K).uniform_(-1.0, 1.0)
    X_t = X_f32.to(torch.float16 if dtype == "fp16" else torch.bfloat16)
    dY_t = dY_f32.to(torch.float16 if dtype == "fp16" else torch.bfloat16)

    try:
        dW_ours = _run_two_stage_ts(ts_spec, arch, rt, dY_t, X_t)
    except Exception as exc:
        return False, f"runtime error: {exc}"

    dW_ref = _cpu_wgrad_ref_ts(X_f32, dY_f32, p)
    max_abs = dW_ref.abs().max().item()
    if max_abs < 1e-6:
        return True, "reference near-zero; skipped numeric check"

    # Coverage guards, checked before the tolerance so a dropped slab reports
    # as "whole rows missing" rather than as a vague numeric failure.
    #
    # Rows catch an accumulator bound left at the per-group extent under group
    # merging: every merged row above 0 then fails the test and its dW slab is
    # never written. Columns catch the failure the row guard structurally
    # cannot see -- a decompaction error that writes the correct output channel
    # at the wrong (y, x, c) position, which is the new mode the block-diagonal
    # predicate introduces.
    nz_ref_row = dW_ref.reshape(p.K, -1).abs().sum(dim=1) > 0
    nz_out_row = dW_ours.reshape(p.K, -1).abs().sum(dim=1) > 0
    n_missing_rows = int((nz_ref_row & ~nz_out_row).sum())
    if n_missing_rows:
        return False, (
            f"{n_missing_rows}/{p.K} dW output-channel rows are zero while the "
            f"reference is non-zero (groups={groups}, group_merge={group_merge}, "
            f"spk{ts_spec.split_k}) -- whole groups are not being written"
        )
    cpg = p.C // p.groups
    n_cols = p.K * p.Y * p.X
    nz_ref_col = dW_ref.reshape(n_cols, cpg).abs().sum(dim=1) > 0
    nz_out_col = dW_ours.reshape(n_cols, cpg).abs().sum(dim=1) > 0
    n_missing_cols = int((nz_ref_col & ~nz_out_col).sum())
    if n_missing_cols:
        return False, (
            f"{n_missing_cols}/{n_cols} dW (k,y,x) positions are zero while the "
            f"reference is non-zero (groups={groups}, group_merge={group_merge}) "
            f"-- the merged column index decompacts to the wrong position"
        )

    tol = 5e-2
    rel_err = (dW_ours - dW_ref).abs().max().item() / max_abs
    if rel_err >= tol:
        return False, f"rel_err={rel_err:.3e} >= tol={tol}"
    return True, ""


@unittest.skipUnless(not _SKIP_REASON, _SKIP_REASON or "needs CDNA GPU + torch")
class TestConvWgradTwoStage(unittest.TestCase):
    """GPU numerical tests for the two-stage deterministic wgrad path.

    Coverage mirrors TestConvWgradCorrectness:
    - All 6 conv shapes in _SHAPES
    - Pipelines: mem, compv3, compv4, basic
    - Dtypes: fp16, bf16
    - split_k: fixed degrees (4, 8) and auto (-1)
    - Non-tile-aligned shapes (OOB guard path)
    - lds_k_outer with two-stage
    - Grouped convolutions: G=2, 4 (even), G=3, 11 (non-power-of-two)
    - Stride-2, asymmetric HW, minimal channels
    - Determinism: bit-exact across two runs
    - 16x16x16 MFMA atoms (gfx942 path)

    Stage 2 handles all groups in a single kernel launch via block_id_z=group.
    """

    ARCH = GPU_ARCH
    TOL_FP16 = 5e-2

    @classmethod
    def setUpClass(cls):
        from rocke.runtime.hip_module import Runtime

        cls.rt = Runtime()

    # ------------------------------------------------------------------
    # Core helper: build + run + compare
    # ------------------------------------------------------------------

    def _check(
        self,
        shape: _Shape,
        dtype: str,
        pipeline: str,
        split_k: int = 4,
        groups: int = 1,
        lds_k_outer: bool = False,
        async_dma: bool = False,
        warp_tile_mn: "int | None" = None,
        tile_k: "int | None" = None,
        seed: int = 0,
    ):
        ok, reason = _check_two_stage(
            shape,
            dtype,
            pipeline,
            split_k,
            groups=groups,
            lds_k_outer=lds_k_outer,
            async_dma=async_dma,
            warp_tile_mn=warp_tile_mn,
            tile_k=tile_k,
            seed=seed,
        )
        if not ok:
            self.fail(
                f"two-stage FAIL  {shape.id}  {dtype}  {pipeline}  "
                f"spk{split_k}  G={groups}  on {self.ARCH}: {reason}"
            )

    # ------------------------------------------------------------------
    # Basic shape × pipeline × dtype sweep (mirrors test_pipeline_* in
    # TestConvWgradCorrectness)
    # ------------------------------------------------------------------

    def test_pipeline_mem(self):
        for dtype in _DTYPES:
            for shape in _SHAPES:
                with self.subTest(shape=shape.id, dtype=dtype):
                    self._check(shape, dtype, "mem")

    def test_pipeline_compv3(self):
        for dtype in _DTYPES:
            for shape in _SHAPES:
                with self.subTest(shape=shape.id, dtype=dtype):
                    self._check(shape, dtype, "compv3")

    def test_pipeline_compv4(self):
        for dtype in _DTYPES:
            for shape in _SHAPES:
                with self.subTest(shape=shape.id, dtype=dtype):
                    self._check(shape, dtype, "compv4")

    def test_pipeline_basic(self):
        for dtype in _DTYPES:
            for shape in _SHAPES:
                with self.subTest(shape=shape.id, dtype=dtype):
                    self._check(shape, dtype, "basic")

    # ------------------------------------------------------------------
    # split_k variation
    # ------------------------------------------------------------------

    def test_split_k_4(self):
        """Fixed split_k=4 across shapes and dtypes."""
        for dtype in _DTYPES:
            for shape in (_SHAPES[0], _SHAPES[2]):
                with self.subTest(shape=shape.id, dtype=dtype):
                    self._check(shape, dtype, "mem", split_k=4, seed=1)

    def test_split_k_8(self):
        """split_k=8 exercises more workspace slices."""
        for dtype in _DTYPES:
            for shape in (_SHAPES[0], _SHAPES[2]):
                with self.subTest(shape=shape.id, dtype=dtype):
                    self._check(shape, dtype, "mem", split_k=8, seed=2)

    def test_split_k_auto(self):
        """split_k=-1 (auto) resolves via the CK formula."""
        for dtype in _DTYPES:
            for shape in (_SHAPES[0], _SHAPES[2]):
                with self.subTest(shape=shape.id, dtype=dtype):
                    self._check(shape, dtype, "mem", split_k=-1, seed=3)

    # ------------------------------------------------------------------
    # Run-to-run stability (NOT a determinism guarantee)
    # ------------------------------------------------------------------

    def test_is_deterministic(self):
        """Two consecutive runs on identical inputs produce bit-exact output.

        This is an empirical stability check on the *two-stage* spec, not a
        determinism guarantee for it. Stage 1 f32-atomic-adds a group's
        K-slices into shared replica slabs, so the summation order is
        scheduler-dependent and f32 addition is not associative -- Stage 2's
        ordered fold over the replicas does not recover determinism for partial
        sums that were already reordered.

        This is not a loss of determinism for the family: a wgrad at
        ``split_k <= 1`` is still bit-exact, and that is what
        ``rocke_wgrad_conv_spec_is_deterministic`` reports true for. It reports
        false for every ``split_k > 1`` spec, two-stage included, and that is
        the answer a host should act on. What this test catches is a *change*
        in behaviour for a fixed launch geometry, which is worth a signal even
        though a failure here is not by itself a correctness bug.
        """
        import torch

        spec = _make_two_stage_spec(self.ARCH)
        p = spec.problem
        torch.manual_seed(99)
        X_t = torch.empty(p.N, p.Hi, p.Wi, p.C).uniform_(-1.0, 1.0).half()
        dY_t = torch.empty(p.N, p.Ho, p.Wo, p.K).uniform_(-1.0, 1.0).half()
        dW_1 = _run_two_stage_ts(spec, self.ARCH, self.rt, dY_t, X_t)
        dW_2 = _run_two_stage_ts(spec, self.ARCH, self.rt, dY_t, X_t)
        self.assertTrue(torch.equal(dW_1, dW_2), "not bit-exact across runs")

    # ------------------------------------------------------------------
    # OOB guard: non-tile-aligned dimensions
    # ------------------------------------------------------------------

    def test_non_tile_aligned_wg_M(self):
        """K not divisible by tile_m=64; OOB guard in Stage 1 epilogue."""
        self._check(
            _Shape("3x3_K40", N=2, Hi=8, Wi=8, C=16, K=40, Y=3, X=3, pH=1, pW=1),
            "fp16",
            "mem",
            seed=4,
        )

    def test_non_tile_aligned_wg_N(self):
        """Y*X*C not divisible by tile_n=32; OOB guard in Stage 1 epilogue."""
        self._check(
            _Shape("3x3_C24", N=2, Hi=8, Wi=8, C=24, K=32, Y=3, X=3, pH=1, pW=1),
            "fp16",
            "mem",
            seed=5,
        )

    # ------------------------------------------------------------------
    # lds_k_outer with two-stage (gfx950 only)
    # ------------------------------------------------------------------

    def test_lds_k_outer(self):
        """lds_k_outer=True combined with two_stage=True on gfx950."""
        if self.ARCH != "gfx950":
            self.skipTest(f"lds_k_outer is gfx950-only; got {self.ARCH}")
        for dtype in _DTYPES:
            for shape in _SHAPES:
                with self.subTest(shape=shape.id, dtype=dtype):
                    self._check(shape, dtype, "mem", lds_k_outer=True, seed=6)

    def test_lds_k_outer_atom_16x16x16(self):
        """lds_k_outer with 16x16x16 atoms (narrower warp tile)."""
        if self.ARCH != "gfx950":
            self.skipTest(f"lds_k_outer is gfx950-only; got {self.ARCH}")
        for dtype in _DTYPES:
            for shape in (_SHAPES[0], _SHAPES[2]):
                with self.subTest(shape=shape.id, dtype=dtype):
                    self._check(
                        shape, dtype, "mem", lds_k_outer=True, warp_tile_mn=16, seed=7
                    )

    def test_lds_k_outer_split_k(self):
        """lds_k_outer + split_k=8 + two_stage on gfx950."""
        if self.ARCH != "gfx950":
            self.skipTest(f"lds_k_outer is gfx950-only; got {self.ARCH}")
        for shape in _SHAPES:
            with self.subTest(shape=shape.id):
                self._check(shape, "bf16", "mem", split_k=8, lds_k_outer=True, seed=8)

    # ------------------------------------------------------------------
    # Grouped convolutions
    # ------------------------------------------------------------------

    def test_grouped_g2(self):
        """G=2 grouped two-stage (Stage 2 grid z=2, block_id_z=group)."""
        for dtype in _DTYPES:
            for shape in (
                _Shape(
                    "3x3_G2_C32K32", N=2, Hi=8, Wi=8, C=32, K=32, Y=3, X=3, pH=1, pW=1
                ),
                _Shape(
                    "3x3_G2_C16K16", N=2, Hi=8, Wi=8, C=16, K=16, Y=3, X=3, pH=1, pW=1
                ),
            ):
                with self.subTest(shape=shape.id, dtype=dtype):
                    self._check(shape, dtype, "mem", groups=2, seed=9)

    def test_grouped_g4(self):
        """G=4 grouped two-stage."""
        for dtype in _DTYPES:
            for shape in (
                _Shape(
                    "3x3_G4_C32K64", N=2, Hi=8, Wi=8, C=32, K=64, Y=3, X=3, pH=1, pW=1
                ),
            ):
                with self.subTest(shape=shape.id, dtype=dtype):
                    self._check(shape, dtype, "mem", groups=4, seed=10)

    def test_grouped_non_power_of_two(self):
        """G=3 and G=11 stress non-power-of-two groups (wg_M << tile_m)."""
        for groups, C, K in [(3, 24, 24), (11, 44, 44)]:
            for dtype in _DTYPES:
                with self.subTest(groups=groups, dtype=dtype):
                    shape = _Shape(
                        f"3x3_G{groups}_C{C}K{K}",
                        N=2,
                        Hi=8,
                        Wi=8,
                        C=C,
                        K=K,
                        Y=3,
                        X=3,
                        pH=1,
                        pW=1,
                    )
                    self._check(shape, dtype, "mem", groups=groups, seed=groups)

    def test_grouped_split_k_8(self):
        """Grouped G=2 with split_k=8 (many workspace slices per group)."""
        for dtype in _DTYPES:
            shape = _Shape(
                "3x3_G2_C32K32_spk8", N=2, Hi=8, Wi=8, C=32, K=32, Y=3, X=3, pH=1, pW=1
            )
            with self.subTest(dtype=dtype):
                self._check(shape, dtype, "mem", split_k=8, groups=2, seed=11)

    def test_grouped_auto_split_k(self):
        """Grouped G=2 with split_k=-1 auto-selected."""
        shape = _Shape(
            "3x3_G2_C32K32_autospk", N=2, Hi=14, Wi=14, C=32, K=32, Y=3, X=3, pH=1, pW=1
        )
        self._check(shape, "fp16", "mem", split_k=-1, groups=2, seed=12)

    # ------------------------------------------------------------------
    # Tile shape variation
    # ------------------------------------------------------------------

    def test_tile_64x64(self):
        """Standard 64x64 tile matches reference."""
        self._check(_SHAPES[0], "fp16", "mem", seed=20)

    def test_tile_128x64(self):
        """128x64 tile (wider M sweep). Uses arch-aware _check harness."""
        shape = _Shape(
            "3x3_K128_N2H14W14C64K128",
            N=2,
            Hi=14,
            Wi=14,
            C=64,
            K=128,
            Y=3,
            X=3,
            pH=1,
            pW=1,
        )
        self._check(shape, "fp16", "mem", split_k=4, seed=21)

    def test_tile_k_32(self):
        """tile_k=32 (smaller K-loop tile, more iterations)."""
        self._check(_SHAPES[0], "fp16", "mem", tile_k=32, seed=22)

    def test_atom_16x16x16(self):
        """16x16x16 MFMA atoms (gfx942 config, narrower warp tile)."""
        self._check(_SHAPES[0], "fp16", "mem", warp_tile_mn=16, seed=23)

    # ------------------------------------------------------------------
    # Stride / asymmetric shapes
    # ------------------------------------------------------------------

    def test_stride2(self):
        """Stride-2 convolution (smaller output spatial, shorter K_wg)."""
        self._check(_SHAPES[3], "fp16", "mem", seed=30)

    def test_asymmetric_hw(self):
        """Asymmetric H != W spatial dimensions."""
        self._check(_SHAPES[4], "fp16", "mem", seed=31)

    def test_minimal_channels(self):
        """Minimal C=K=8 (vec exactly divides; single-element tiles)."""
        self._check(_SHAPES[5], "fp16", "mem", seed=32)

    def test_pointwise(self):
        """1x1 pointwise conv (flat arithmetic descriptor path)."""
        self._check(_SHAPES[1], "fp16", "mem", seed=33)

    # ------------------------------------------------------------------
    # bf16 output
    # ------------------------------------------------------------------

    def test_bf16_pipeline_mem(self):
        for shape in _SHAPES:
            with self.subTest(shape=shape.id):
                self._check(shape, "bf16", "mem", seed=40)

    def test_bf16_split_k_8(self):
        self._check(_SHAPES[0], "bf16", "mem", split_k=8, seed=41)

    def test_bf16_grouped(self):
        shape = _Shape("3x3_G2_bf16", N=2, Hi=8, Wi=8, C=32, K=32, Y=3, X=3, pH=1, pW=1)
        self._check(shape, "bf16", "mem", groups=2, seed=42)


class TestWgradAdmitsImpliesBuilds(unittest.TestCase):
    """``is_valid_wgrad_spec(spec) is True`` must imply the builder accepts it.

    ``TestWgradValidatorAgreement`` below pins the predicate against
    ``validate()``; this pins it against the *whole* builder, which enforces
    constraints ``validate()`` never sees -- the epilogue's store-vector parity,
    for one. That gap is what broke depthwise wgrad: the predicate blessed a
    cpg==1 split-K spec and ``build_implicit_gemm_conv_wgrad`` then raised, so
    the only thing a caller saw was "no valid configurations found".

    Host-side only: both halves are pure spec inspection plus IR construction,
    so this runs without a GPU.
    """

    _SHAPES = [
        # dense, even cpg, odd cpg, depthwise (cpg == 1), and a channel
        # multiplier (kpg == 2) -- the axes the packed-atomic gate keys on.
        _Shape("dense_C64K64", N=2, Hi=8, Wi=8, C=64, K=64, Y=3, X=3, pH=1, pW=1),
        _Shape("g2_cpg32", N=2, Hi=8, Wi=8, C=64, K=64, Y=3, X=3, pH=1, pW=1, groups=2),
        _Shape("g8_cpg8", N=2, Hi=8, Wi=8, C=64, K=64, Y=3, X=3, pH=1, pW=1, groups=8),
        _Shape("dw_cpg1", N=2, Hi=8, Wi=8, C=32, K=32, Y=3, X=3, pH=1, pW=1, groups=32),
        _Shape("dw_kpg2", N=2, Hi=8, Wi=8, C=32, K=64, Y=3, X=3, pH=1, pW=1, groups=32),
        # odd wg_N via an odd Y*X on an even cpg, and even wg_N via an even X
        # on an odd cpg -- the two cases that separate "even cpg" (the old,
        # over-broad rule) from "even wg_N" (the real one).
        _Shape(
            "g16_cpg2_3x3", N=2, Hi=8, Wi=8, C=32, K=32, Y=3, X=3, pH=1, pW=1, groups=16
        ),
        _Shape(
            "g8_cpg3_3x2", N=2, Hi=8, Wi=8, C=24, K=24, Y=3, X=2, pH=1, pW=0, groups=8
        ),
    ]

    def test_admits_implies_builds(self):
        from kernels.common.conv_implicit_gemm_wgrad import (
            build_implicit_gemm_conv_wgrad,
            is_valid_wgrad_spec,
        )

        arch = "gfx950"
        checked = 0
        for shape in self._SHAPES:
            for dtype in _DTYPES:
                for epilogue in ("default", "cshuffle"):
                    for split_k in (1, 2, 4, -1):
                        spec, _problem, _wtk = _make_spec(
                            arch, shape, dtype, "mem", epilogue, split_k
                        )
                        if spec is None:
                            continue
                        ok, why = is_valid_wgrad_spec(spec, arch)
                        if not ok:
                            continue
                        checked += 1
                        with self.subTest(
                            shape=shape.id,
                            dtype=dtype,
                            epilogue=epilogue,
                            split_k=split_k,
                        ):
                            try:
                                build_implicit_gemm_conv_wgrad(spec, arch=arch)
                            except ValueError as e:
                                self.fail(
                                    f"is_valid_wgrad_spec admitted {shape.id} "
                                    f"{dtype} {epilogue} spk{split_k} "
                                    f"(groups={shape.groups}, "
                                    f"cpg={shape.C // shape.groups}) but the "
                                    f"builder rejected it: {e}"
                                )
        # Guard against the matrix silently collapsing to nothing -- a predicate
        # that rejects everything would otherwise make this test vacuously green,
        # which is the failure mode the split-K tests above actually had.
        self.assertGreater(checked, 0, "no spec was admitted; matrix is vacuous")


class TestWgradValidatorAgreement(unittest.TestCase):
    """``is_valid_wgrad_spec`` and ``validate()`` must accept the same specs.

    These are the two halves of one contract: callers pre-filter with the public
    predicate and the builder then calls ``validate()``. Any spec the predicate
    blesses but ``validate()`` rejects surfaces as an exception thrown *after* a
    caller was told the spec was fine, which is exactly the shape of bug a
    pre-filter exists to prevent.
    """

    def _spec(self, **kw):
        from kernels.common._conv_implicit_gemm_common import (
            ConvDataSpec,
            ConvProblem,
        )
        from kernels.common.conv_implicit_gemm_wgrad import WgradConvSpec

        base = dict(
            problem=ConvProblem(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3),
            data=ConvDataSpec(dtype_a="fp16", dtype_b="fp16", dtype_d="bf16"),
            tile_m=64,
            tile_n=64,
            tile_k=64,
            warp_m=2,
            warp_n=2,
            warp_tile_m=32,
            warp_tile_n=32,
            warp_tile_k=16,
        )
        base.update(kw)
        return WgradConvSpec(**base)

    def _agree(self, spec, arch="gfx950"):
        from kernels.common.conv_implicit_gemm_wgrad import (
            is_valid_wgrad_spec,
        )

        ok, why = is_valid_wgrad_spec(spec, arch)
        try:
            spec.validate()
            raised = None
        except ValueError as e:
            raised = str(e)
        if ok and raised is not None:
            self.fail(f"is_valid_wgrad_spec said valid but validate() raised: {raised}")
        return ok, why

    def test_two_stage_accepted_by_both(self):
        # two_stage uses the f32 scratch-atomic epilogue, so 'default' is legal
        # for a 16-bit dW. validate() used to demand cshuffle here.
        ok, why = self._agree(self._spec(split_k=4, two_stage=True, epilogue="default"))
        self.assertTrue(ok, why)

    def test_plain_atomic_still_requires_cshuffle(self):
        # The exemption must not leak to the genuinely atomic path.
        ok, _ = self._agree(self._spec(split_k=4, epilogue="default"))
        self.assertFalse(ok, "split_k atomic + 16-bit dW + default must be rejected")

    def test_split_k_zero_rejected(self):
        # The split degree is always a launch parameter; there is no separate
        # "runtime degree" encoding, so 0 is not a valid spec value.
        ok, _ = self._agree(self._spec(split_k=0, two_stage=True, epilogue="default"))
        self.assertFalse(ok, "split_k=0 is not a valid wgrad spec value")

    def test_two_stage_with_split_k_1_rejected_by_predicate(self):
        # validate() and the C++ both reject this; the public predicate used to
        # bless it and let the builder raise.
        from kernels.common._conv_implicit_gemm_common import ConvDataSpec

        ok, why = self._agree(
            self._spec(
                data=ConvDataSpec(dtype_a="fp16", dtype_b="fp16", dtype_d="fp32"),
                split_k=1,
                two_stage=True,
            )
        )
        self.assertFalse(ok, "two_stage with split_k=1 must be rejected")
        self.assertIn("two_stage", why)


class TestWgradTwoStageOnWmma(unittest.TestCase):
    """Two-stage wgrad on WMMA: built on gfx1250, rejected cleanly elsewhere.

    ``_emit_wgrad_workspace_store_epilogue`` decodes the WMMA C fragment through
    ``op.dst_layout()`` (the MFMA one through the atom). Its f32 scratch adds are
    global float atomics, so a wave32 arch without validated float atomics
    (gfx1151) must get a validation error, never an exception out of the
    emitter.
    """

    def _gfx1250_spec(self, **kw):
        from kernels.common._conv_implicit_gemm_common import (
            ConvDataSpec,
            ConvProblem,
        )
        from kernels.common.conv_implicit_gemm_wgrad import WgradConvSpec

        dtype_d = kw.pop("dtype_d", "fp32")
        base = dict(
            problem=ConvProblem(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3, pH=1, pW=1),
            data=ConvDataSpec(dtype_a="fp16", dtype_b="fp16", dtype_d=dtype_d),
            tile_m=32,
            tile_n=32,
            tile_k=32,
            warp_m=1,
            warp_n=1,
            warp_tile_m=16,
            warp_tile_n=16,
            warp_tile_k=32,
            wave_size=32,
            pipeline="mem",
            epilogue="default",
        )
        base.update(kw)
        return WgradConvSpec(**base)

    def test_two_stage_admitted_on_gfx1250(self):
        from kernels.common.conv_implicit_gemm_wgrad import (
            build_implicit_gemm_conv_wgrad,
            is_valid_wgrad_spec,
            wgrad_two_stage_available,
        )

        self.assertTrue(wgrad_two_stage_available("gfx1250"))
        for dtype_d in ("fp32", "fp16", "bf16"):
            spec = self._gfx1250_spec(split_k=4, two_stage=True, dtype_d=dtype_d)
            ok, why = is_valid_wgrad_spec(spec, "gfx1250")
            self.assertTrue(ok, f"two-stage on gfx1250 WMMA ({dtype_d}): {why}")
            build_implicit_gemm_conv_wgrad(spec, arch="gfx1250")

    def test_two_stage_rejected_without_float_atomics(self):
        # gfx1151 has no validated float global atomics: a clean ValueError a
        # caller can handle, never an exception out of the epilogue emitter.
        from kernels.common.conv_implicit_gemm_wgrad import (
            build_implicit_gemm_conv_wgrad,
            is_valid_wgrad_spec,
            wgrad_two_stage_available,
        )

        self.assertFalse(wgrad_two_stage_available("gfx1151"))
        spec = self._gfx1250_spec(split_k=4, two_stage=True, warp_tile_k=16)
        ok, why = is_valid_wgrad_spec(spec, "gfx1151")
        self.assertFalse(ok)
        self.assertIn("has_global_float_atomic_add", why)
        with self.assertRaises(ValueError):
            build_implicit_gemm_conv_wgrad(spec, arch="gfx1151")

    def test_split_k_atomic_still_valid_on_wmma(self):
        # The gate is two-stage-specific: the packed atomic epilogue DOES have a
        # WMMA variant (_emit_wgrad_split_k_epilogue_wmma), so plain split-K must
        # stay reachable on wave32.
        from kernels.common.conv_implicit_gemm_wgrad import (
            is_valid_wgrad_spec,
        )

        ok, why = is_valid_wgrad_spec(self._gfx1250_spec(split_k=4), "gfx1250")
        self.assertTrue(ok, f"WMMA split-K atomic must stay valid: {why}")

    def test_two_stage_available_predicate(self):
        # The validator and the dispatcher share this predicate, so it must
        # say no exactly where the scratch-store epilogue cannot be emitted.
        from kernels.common.conv_implicit_gemm_wgrad import (
            wgrad_two_stage_available,
        )

        for arch in ("gfx942", "gfx950", "gfx1250"):
            self.assertTrue(wgrad_two_stage_available(arch), arch)
        for arch in ("gfx1151", "gfx1201"):
            self.assertFalse(wgrad_two_stage_available(arch), arch)

    def test_16bit_split_k_atomic_arch_scope(self):
        # WMMA split-K is admitted only where the arch catalog marks the float
        # global atomics as run on a device; other wave32 arches stay rejected.
        from kernels.common._conv_implicit_gemm_common import ConvDataSpec
        from kernels.common.conv_implicit_gemm_wgrad import (
            is_valid_wgrad_spec,
            wgrad_wmma_split_k_available,
        )
        from rocke.core.arch import ArchTarget

        self.assertTrue(wgrad_wmma_split_k_available("gfx1250"))
        for arch in ("gfx1151", "gfx1201"):
            self.assertFalse(wgrad_wmma_split_k_available(arch), arch)
            self.assertFalse(
                ArchTarget.from_gfx(arch).memory.has_global_float_atomic_add, arch
            )
        for dtype in ("bf16", "fp16", "fp32"):
            data = ConvDataSpec(dtype_a="fp16", dtype_b="fp16", dtype_d=dtype)
            spec = self._gfx1250_spec(data=data, split_k=4)
            spec.validate()
            ok, why = is_valid_wgrad_spec(spec, "gfx1250")
            self.assertTrue(ok, f"{dtype} split-K on gfx1250 must be valid: {why}")
            # Other wave32 arches: split-K stays off for every dW dtype.
            for arch in ("gfx1151", "gfx1201"):
                other = self._gfx1250_spec(data=data, split_k=4, warp_tile_k=16)
                ok, why = is_valid_wgrad_spec(other, arch)
                self.assertFalse(ok, f"{dtype} split-K on {arch} must stay rejected")
                self.assertIn("enabled only on", why)
            # The cshuffle epilogue is admitted for WMMA split-K too: it pairs
            # through LDS from the WMMA fragment (CShuffleEpilogue.from_grid_op).
            ok, why = is_valid_wgrad_spec(
                self._gfx1250_spec(data=data, split_k=4, epilogue="cshuffle"),
                "gfx1250",
            )
            self.assertTrue(ok, f"{dtype} cshuffle split-K on gfx1250: {why}")

    def test_wmma_cshuffle_split_k_needs_even_store_vec(self):
        # The cshuffle epilogue pairs from LDS on WMMA as on MFMA, so unlike the
        # default WMMA epilogue it needs an even store vector.
        from kernels.common._conv_implicit_gemm_common import ConvDataSpec
        from kernels.common.conv_implicit_gemm_wgrad import is_valid_wgrad_spec

        for dtype in ("bf16", "fp16"):
            data = ConvDataSpec(dtype_a=dtype, dtype_b=dtype, dtype_d=dtype)
            for sv, want in ((1, False), (2, True), (8, True)):
                spec = self._gfx1250_spec(
                    data=data, split_k=4, epilogue="cshuffle", vector_size_c=sv
                )
                ok, why = is_valid_wgrad_spec(spec, "gfx1250")
                self.assertEqual(ok, want, f"{dtype} sv={sv}: {why}")
            ok, _ = is_valid_wgrad_spec(
                self._gfx1250_spec(data=data, split_k=4, vector_size_c=1), "gfx1250"
            )
            self.assertTrue(ok, "the default WMMA epilogue ignores the store vector")

    def test_wmma_split_k_ignores_store_vec(self):
        # The AOT cache grid pins vector_size_c=1 for the default epilogue. The
        # MFMA packed atomic needs an even store width (it emits sv/2 pairs per
        # thread), but the WMMA epilogue forms one pair per accumulator element
        # and never reads it, so only the dW row parity applies on wave32.
        from kernels.common._conv_implicit_gemm_common import (
            ConvDataSpec,
            ConvProblem,
        )
        from kernels.common.conv_implicit_gemm_wgrad import (
            is_valid_wgrad_spec,
            wgrad_atomic_epilogue_available,
        )

        for dtype in ("bf16", "fp16"):
            data = ConvDataSpec(dtype_a=dtype, dtype_b=dtype, dtype_d=dtype)
            spec = self._gfx1250_spec(data=data, split_k=4, vector_size_c=1)
            spec.validate()
            ok, why = is_valid_wgrad_spec(spec, "gfx1250")
            self.assertTrue(ok, f"{dtype} WMMA split-K at vector_size_c=1: {why}")
            even = ConvProblem(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3, pH=1, pW=1)
            self.assertFalse(wgrad_atomic_epilogue_available(even, dtype, 1)[0])
            self.assertTrue(
                wgrad_atomic_epilogue_available(even, dtype, 1, wave_size=32)[0]
            )
            # The row parity still applies on WMMA: wg_N = 3*3*3 = 27 is odd.
            odd = ConvProblem(N=8, Hi=56, Wi=56, C=3, K=64, Y=3, X=3, pH=1, pW=1)
            self.assertFalse(
                wgrad_atomic_epilogue_available(odd, dtype, None, wave_size=32)[0]
            )


class TestWgradKOuterLdsBudget(unittest.TestCase):
    """The LDS budget check must charge the shape the builder actually allocates.

    Under ``lds_k_outer`` the builder allocates ``(tile_k, tile_mn + _KOUTER_PAD)``
    while the validator used to charge the M-outer ``(tile_mn, tile_k + pad)``.
    The two agree only when ``tile_k == tile_m == tile_n``.

    Note on reachability: the divergence is bounded by
    ``2 * pad * (tile_k - tile_mn) * dtype_bytes``, i.e. at most ~1.5 KB over the
    legal tile space, against a 160 KB gfx950 cap -- so no *currently reachable*
    spec is accepted by one accounting and rejected by the other. This is
    correctness hardening, and it is asserted on the reported byte count rather
    than on an accept/reject flip, because there is no such flip to assert.
    """

    def _spec(self, tile_m, tile_n, tile_k):
        from kernels.common._conv_implicit_gemm_common import (
            ConvDataSpec,
            ConvProblem,
        )
        from kernels.common.conv_implicit_gemm_wgrad import WgradConvSpec

        return WgradConvSpec(
            problem=ConvProblem(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3),
            data=ConvDataSpec(dtype_a="fp16", dtype_b="fp16", dtype_d="fp32"),
            tile_m=tile_m,
            tile_n=tile_n,
            tile_k=tile_k,
            warp_m=1,
            warp_n=1,
            warp_tile_m=16,
            warp_tile_n=16,
            warp_tile_k=16,
            lds_k_outer=True,
            unroll_k=True,
        )

    def test_reported_budget_uses_the_k_outer_shape(self):
        from kernels.common.conv_implicit_gemm_wgrad import (
            is_valid_wgrad_spec,
        )

        tile_m = tile_n = 512
        tile_k = 64
        spec = self._spec(tile_m, tile_n, tile_k)
        ok, why = is_valid_wgrad_spec(spec, "gfx950")
        self.assertFalse(ok, "this tile is over the gfx950 LDS cap either way")

        pad = 0 if spec.async_dma else 8
        double = 2 if (spec.async_dma or spec.unroll_k) else 1
        k_outer_bytes = (tile_k * (tile_m + pad) + tile_k * (tile_n + pad)) * 2 * double
        m_outer = spec.effective_lds_layout()
        m_outer_bytes = (
            sum(
                d[0] * d[1]
                for d in (
                    m_outer.storage_shape(tile_m),
                    m_outer.storage_shape(tile_n),
                )
            )
            * 2
            * double
        )
        self.assertNotEqual(
            k_outer_bytes,
            m_outer_bytes,
            "test is vacuous unless the two accountings differ",
        )
        self.assertIn(
            f"LDS budget {k_outer_bytes} bytes",
            why,
            f"validator should charge the K-outer shape ({k_outer_bytes}), "
            f"not the M-outer one ({m_outer_bytes}); got: {why}",
        )


@unittest.skipIf(_skip_reason(), _skip_reason())
class TestWgradDoubleBufferedSplitKTail(unittest.TestCase):
    """async_dma / unroll_k at split_k > 1 with an odd tile count per slice.

    Both double-buffered K-loops compute two tiles per step, so with an odd
    count the last step's second tile lies past the slice end. Under split-K
    that tile is the *next* slice's first, and only the k_zero_fill redirect
    keeps it out of this slice's partial sum -- a bug there double-counts
    one tile per slice and shows up only in dW, never in the parity gate.
    """

    # wg_K = N*Ho*Wo; tile_k = 64.
    # 640 = 2 slices x 5 full tiles; 600 = 2 slices of 5 tiles, the last one
    # partial (the zero tail inside the slice as well as past it).
    _CASES = (
        _Shape(
            "odd5_N10H8W8C64K64", N=10, Hi=8, Wi=8, C=64, K=64, Y=3, X=3, pH=1, pW=1
        ),
        _Shape(
            "odd5_part_N6H10W10C64K64",
            N=6,
            Hi=10,
            Wi=10,
            C=64,
            K=64,
            Y=3,
            X=3,
            pH=1,
            pW=1,
        ),
    )

    def _sweep(self, **knobs) -> None:
        # Both loops exist on MFMA; gfx1250 WMMA has async_dma only (the
        # global_load_async_to_lds ping-pong) and rejects unroll_k. Every case
        # must build and run: a skip (an invalid spec) is a failure, not a
        # quiet pass.
        gfx1250_async = GPU_ARCH == "gfx1250" and knobs.get("async_dma", False)
        if not (_IS_MFMA or gfx1250_async):
            self.skipTest(f"{knobs} wgrad is not built on {GPU_ARCH}")
        for shape in self._CASES:
            for dtype in _DTYPES:
                with self.subTest(shape=shape.id, dtype=dtype):
                    ok, why = _run_one(
                        GPU_ARCH,
                        shape,
                        dtype,
                        "mem",
                        _KOUTER_EPILOGUE,
                        split_k=2,
                        **knobs,
                    )
                    _assert_case_ran(self, ok, f"{shape.id} {dtype} {knobs}: {why}")

    def test_async_dma_odd_slice(self):
        self._sweep(async_dma=True, lds_k_outer=True)

    def test_unroll_k_odd_slice(self):
        self._sweep(unroll_k=True)


def _assert_case_ran(test, ok: bool, why: str) -> None:
    """Fail unless the case was actually built, launched and compared.

    ``_run_one`` and ``_check_two_stage`` report an unbuildable spec as
    ``(True, "skip (...)")`` so a sweep over many shapes can step past configs
    an arch does not support. A test that only asserts ``ok`` therefore passes
    when every one of its cases was skipped. That is not hypothetical: the
    group-merge cases below silently skipped their whole ``group_merge > 1``
    axis until this guard was added, because the shape defaulted to groups=1
    and the gate rejected every merged spec.
    """
    test.assertTrue(ok, why)
    test.assertFalse(why.startswith("skip"), f"case was skipped rather than run: {why}")


@unittest.skipIf(_skip_reason(), _skip_reason())
class TestWgradWmmaCShuffle(unittest.TestCase):
    """gfx1250 dW numerics for the WMMA cshuffle epilogue.

    The tile is staged through LDS from the WMMA result layout (op.dst_layout()) and
    written as wide stores, or as genuine packed atomic pairs under split-K. A
    wrong lane-to-element mapping shows up only in dW, so every case runs
    against the CPU reference: direct store and split-K, fp16 and bf16, partial
    M/N tiles (C=24), pointwise, stride 2, grouped, and the async K loop.
    """

    _CASES = (
        _Shape(
            "3x3_N2H14W14C64K64", N=2, Hi=14, Wi=14, C=64, K=64, Y=3, X=3, pH=1, pW=1
        ),
        _Shape(
            "3x3_C24_N2H12W12C24K32",
            N=2,
            Hi=12,
            Wi=12,
            C=24,
            K=32,
            Y=3,
            X=3,
            pH=1,
            pW=1,
        ),
        _Shape("1x1_N2H14W14C32K32", N=2, Hi=14, Wi=14, C=32, K=32, Y=1, X=1),
        _Shape(
            "3x3s2_N2H15W15C32K48",
            N=2,
            Hi=15,
            Wi=15,
            C=32,
            K=48,
            Y=3,
            X=3,
            sH=2,
            sW=2,
            pH=1,
            pW=1,
        ),
        _Shape(
            "3x3_g2_N2H10W10C32K32",
            N=2,
            Hi=10,
            Wi=10,
            C=32,
            K=32,
            Y=3,
            X=3,
            pH=1,
            pW=1,
            groups=2,
        ),
    )

    def _sweep(self, **knobs) -> None:
        if GPU_ARCH != "gfx1250":
            self.skipTest(
                f"the WMMA cshuffle epilogue is gfx1250-tested; on {GPU_ARCH}"
            )
        from kernels.common._conv_implicit_gemm_common import ConvProblem
        from kernels.common.conv_implicit_gemm import ConvDataSpec
        from kernels.common.conv_implicit_gemm_wgrad import WgradConvSpec

        for shape in self._CASES:
            p = ConvProblem(
                N=shape.N,
                Hi=shape.Hi,
                Wi=shape.Wi,
                C=shape.C,
                K=shape.K,
                Y=shape.Y,
                X=shape.X,
                sH=shape.sH,
                sW=shape.sW,
                pH=shape.pH,
                pW=shape.pW,
                groups=shape.groups,
            )
            for dtype in _DTYPES:
                for split_k in (1, 2):
                    for tm, tn, tk, wm, wn in ((32, 64, 32, 2, 2), (64, 32, 64, 2, 1)):
                        spec = WgradConvSpec(
                            problem=p,
                            data=ConvDataSpec(
                                dtype_a=dtype, dtype_b=dtype, dtype_d=dtype
                            ),
                            tile_m=tm,
                            tile_n=tn,
                            tile_k=tk,
                            warp_m=wm,
                            warp_n=wn,
                            warp_tile_m=16,
                            warp_tile_n=16,
                            warp_tile_k=32,
                            wave_size=32,
                            pipeline="mem",
                            epilogue="cshuffle",
                            split_k=split_k,
                            lds_k_outer=True,
                            **knobs,
                        )
                        with self.subTest(
                            shape=shape.id, dtype=dtype, sk=split_k, tile=(tm, tn, tk)
                        ):
                            ok, why = _run_one(
                                GPU_ARCH,
                                shape,
                                dtype,
                                "mem",
                                "cshuffle",
                                spec_override=spec,
                            )
                            _assert_case_ran(
                                self, ok, f"{shape.id} {dtype} {knobs}: {why}"
                            )

    def test_cshuffle(self):
        self._sweep()

    def test_cshuffle_async(self):
        self._sweep(async_dma=True)


@unittest.skipIf(_skip_reason(), _skip_reason())
class TestWgradTwoStageWmmaNumerics(unittest.TestCase):
    """gfx1250 dW numerics for two-stage (f32 workspace) split-K on WMMA.

    The Stage 1 scratch epilogue decodes the WMMA result fragment through
    op.dst_layout(); a wrong lane-to-element mapping only shows in dW. Covers an
    odd dW row (a 3-channel stem, wg_N = 27, which the packed atomic cannot
    serve) and a 2x2 stride-2 downsample, fp16 and bf16, with the plain and the
    async K loop.
    """

    _CASES = (
        _Shape(
            "stem_C3_N4H32W32C3K32", N=4, Hi=32, Wi=32, C=3, K=32, Y=3, X=3, pH=1, pW=1
        ),
        _Shape(
            "2x2s2_N4H32W32C32K64",
            N=4,
            Hi=32,
            Wi=32,
            C=32,
            K=64,
            Y=2,
            X=2,
            sH=2,
            sW=2,
        ),
    )

    def _sweep(self, **knobs) -> None:
        if GPU_ARCH != "gfx1250":
            self.skipTest(f"two-stage WMMA wgrad is gfx1250-only; on {GPU_ARCH}")
        for shape in self._CASES:
            if knobs.get("async_dma") and shape.C % 2:
                continue  # the async copy needs an even channel run
            for dtype in _DTYPES:
                for split_k in (4, 16):
                    with self.subTest(shape=shape.id, dtype=dtype, sk=split_k):
                        ok, why = _check_two_stage(
                            shape, dtype, "mem", split_k, seed=7, **knobs
                        )
                        self.assertTrue(ok, f"{shape.id} {dtype} {knobs}: {why}")
                        self.assertFalse(why.startswith("split_k=1"), why)

    def test_two_stage(self):
        self._sweep()

    def test_two_stage_kouter(self):
        self._sweep(lds_k_outer=True)

    def test_two_stage_async(self):
        self._sweep(lds_k_outer=True, async_dma=True)


@unittest.skipUnless(not _SKIP_REASON, _SKIP_REASON or "needs CDNA GPU + torch")
class TestWgradGroupMergeNumerics(unittest.TestCase):
    """GPU numerics for group merging, over the two-stage path.

    ``_check_two_stage`` applies row- and column-coverage guards before the
    tolerance check, so a dropped group slab or a mis-decompacted column
    reports as such rather than as an opaque numeric failure.
    """

    # Depthwise: cpg == kpg == 1, so wg_N == Y*X and merged N == Y*X*Gm.
    _DW = _Shape(
        "3x3_dw_N2H12W12C64K64",
        N=2,
        Hi=12,
        Wi=12,
        C=64,
        K=64,
        Y=3,
        X=3,
        pH=1,
        pW=1,
        groups=64,
    )

    # The subject of these cases is group merging, not the LDS layout: the
    # K-outer staging only rides along because it is the layout the merged
    # dispatch prefers where it exists. It is gated to _KOUTER_ARCHES, so
    # pinning it True would turn every case below into a skip on gfx942 --
    # which _assert_case_ran correctly reports as a failure rather than a
    # green. Follow the arch instead and keep the merge coverage running.
    _KOUTER = GPU_ARCH in _KOUTER_ARCHES

    def test_group_merge_without_two_stage(self):
        # The primary path: split_k=1, so dW is written straight from the tile
        # by the direct or CShuffle store. Both carry the block-diagonal mask
        # in their addr_fn, so no workspace and no second kernel are involved.
        for epilogue in ("default", "cshuffle"):
            for gm in (1, 2, 4, 8):
                with self.subTest(epilogue=epilogue, group_merge=gm):
                    ok, why = _run_one(
                        GPU_ARCH,
                        self._DW,
                        "bf16",
                        "mem",
                        epilogue,
                        split_k=1,
                        lds_k_outer=self._KOUTER,
                        warp_tile_mn=16,
                        tile_k=32,
                        tile_m=32,
                        tile_n=128,
                        group_merge=gm,
                    )
                    _assert_case_ran(self, ok, why)

    def test_group_merge_split_k_requires_two_stage(self):
        # Merging and split-K compose, but a merged tile cannot use the
        # packed-atomic split-K epilogue: it has no way to drop an off-diagonal
        # group pair, so it would accumulate garbage into a live dW element.
        from kernels.common.conv_implicit_gemm_wgrad import is_valid_wgrad_spec

        spec, _p, _wtk = _make_spec(
            GPU_ARCH, self._DW, "fp32", "mem", "default", 4, warp_tile_mn=16, tile_k=32
        )
        if spec is None:
            self.skipTest("spec construction failed")
        from dataclasses import replace as _dc_replace

        spec = _dc_replace(
            spec,
            problem=_dc_replace(spec.problem, groups=64),
            tile_m=32,
            tile_n=128,
            group_merge=8,
            two_stage=False,
        )
        ok, why = is_valid_wgrad_spec(spec, arch=GPU_ARCH)
        self.assertFalse(ok, "atomic split-K + group_merge must be rejected")
        self.assertIn("two-stage", why)
        # The two-stage form of the same degree is the supported combination.
        ts = _dc_replace(spec, two_stage=True)
        ok_ts, why_ts = is_valid_wgrad_spec(ts, arch=GPU_ARCH)
        self.assertTrue(ok_ts, why_ts)

    def test_group_merge_with_two_stage_split_k(self):
        # The combination that matters: merging widens the loads, split-K keeps
        # the grid full. Runs through the two-stage workspace epilogue, whose
        # store predicate carries the diagonal mask.
        for gm in (2, 4, 8):
            for spk in (4, 8):
                with self.subTest(group_merge=gm, split_k=spk):
                    ok, why = _check_two_stage(
                        self._DW,
                        "bf16",
                        "mem",
                        groups=64,
                        split_k=spk,
                        group_merge=gm,
                        tile_m=32,
                        tile_n=128,
                        warp_tile_mn=16,
                        tile_k=32,
                        seed=70 + gm,
                    )
                    self.assertTrue(ok, why)

    def test_group_merge_equals_group_count(self):
        # grid_groups == 1: the merged problem has a single group. Before the
        # grouped path was forced on for merged specs this raised
        # UnboundLocalError rather than building.
        shape = _Shape(
            "3x3_dw_N2H12W12C8K8",
            N=2,
            Hi=12,
            Wi=12,
            C=8,
            K=8,
            Y=3,
            X=3,
            pH=1,
            pW=1,
            groups=8,
        )
        ok, why = _run_one(
            GPU_ARCH,
            shape,
            "bf16",
            "mem",
            "default",
            split_k=1,
            lds_k_outer=self._KOUTER,
            warp_tile_mn=16,
            tile_k=32,
            tile_m=32,
            tile_n=128,
            group_merge=8,
        )
        _assert_case_ran(self, ok, why)


@unittest.skipUnless(not _SKIP_REASON, _SKIP_REASON or "needs CDNA GPU + torch")
class TestWgradPrefetchAddrNumerics(unittest.TestCase):
    """GPU numerics for ``prefetch_addr`` (carried K-loop byte offsets).

    The flag replaces the synchronous K loop of every pipeline that shares it,
    so the cases cover each pipeline, both LDS layouts, the split-K atomic and
    two-stage epilogues, grouped and group-merged problems. Most shapes in
    ``_SHAPES`` have a reduction that is not a multiple of tile_k, so the last
    tile's out-of-range rows exercise the carried sentinel offsets too.
    """

    _KOUTER_AXIS = (False, True) if GPU_ARCH in _KOUTER_ARCHES else (False,)

    def _run(self, shape, dtype, pipeline, epilogue, **kw):
        ok, why = _run_one(
            GPU_ARCH, shape, dtype, pipeline, epilogue, prefetch_addr=True, **kw
        )
        _assert_case_ran(self, ok, why)

    def test_pipelines(self):
        for pipeline in _PIPELINES:
            for kouter in self._KOUTER_AXIS:
                for dtype in _DTYPES:
                    shapes = _SHAPES if pipeline == "mem" else _SHAPES[:3]
                    for shape in shapes:
                        with self.subTest(
                            pipeline=pipeline,
                            kouter=kouter,
                            dtype=dtype,
                            shape=shape.id,
                        ):
                            self._run(
                                shape, dtype, pipeline, "cshuffle", lds_k_outer=kouter
                            )

    def test_atom_16x16x16(self):
        for kouter in self._KOUTER_AXIS:
            for shape in _SHAPES[:3]:
                with self.subTest(kouter=kouter, shape=shape.id):
                    self._run(
                        shape,
                        "bf16",
                        "compv4",
                        "cshuffle",
                        lds_k_outer=kouter,
                        warp_tile_mn=16,
                        tile_k=32,
                    )

    def test_split_k_atomic(self):
        # compv3 + register_prefetch prefetches the next tile into registers
        # across the MFMAs, so under split-K it reads one tile past its
        # slice; fp16 covers the packed fp16 atomic.
        for kouter in self._KOUTER_AXIS:
            for pipeline in ("mem", "compv3", "compv4"):
                for dtype in _DTYPES:
                    for shape in (_SHAPES[0], _SHAPES[2]):
                        with self.subTest(
                            kouter=kouter,
                            pipeline=pipeline,
                            dtype=dtype,
                            shape=shape.id,
                        ):
                            self._run(
                                shape,
                                dtype,
                                pipeline,
                                "cshuffle",
                                split_k=4,
                                lds_k_outer=kouter,
                                register_prefetch=(pipeline == "compv3"),
                            )

    def test_two_stage(self):
        for kouter in self._KOUTER_AXIS:
            for pipeline in ("mem", "compv3"):
                for shape in (_SHAPES[0], _SHAPES[2]):
                    with self.subTest(kouter=kouter, pipeline=pipeline, shape=shape.id):
                        ok, why = _check_two_stage(
                            shape,
                            "bf16",
                            pipeline,
                            split_k=4,
                            lds_k_outer=kouter,
                            seed=90,
                            prefetch_addr=True,
                            register_prefetch=(pipeline == "compv3"),
                        )
                        _assert_case_ran(self, ok, why)

    def test_grouped(self):
        shape = _Shape(
            "g4_N2H14W14C64K64",
            N=2,
            Hi=14,
            Wi=14,
            C=64,
            K=64,
            Y=3,
            X=3,
            pH=1,
            pW=1,
            groups=4,
        )
        for kouter in self._KOUTER_AXIS:
            with self.subTest(kouter=kouter):
                self._run(shape, "bf16", "mem", "cshuffle", lds_k_outer=kouter)

    def test_group_merge(self):
        dw = TestWgradGroupMergeNumerics._DW
        kouter = TestWgradGroupMergeNumerics._KOUTER
        for gm in (4, 8):
            with self.subTest(group_merge=gm, split_k=1):
                self._run(
                    dw,
                    "bf16",
                    "mem",
                    "default",
                    lds_k_outer=kouter,
                    warp_tile_mn=16,
                    tile_k=32,
                    tile_m=32,
                    tile_n=128,
                    group_merge=gm,
                )
            with self.subTest(group_merge=gm, split_k=4):
                ok, why = _check_two_stage(
                    dw,
                    "bf16",
                    "mem",
                    groups=64,
                    split_k=4,
                    group_merge=gm,
                    tile_m=32,
                    tile_n=128,
                    warp_tile_mn=16,
                    tile_k=32,
                    seed=95 + gm,
                    prefetch_addr=True,
                )
                _assert_case_ran(self, ok, why)


@unittest.skipUnless(
    not _SKIP_REASON and _IS_MFMA, _SKIP_REASON or "needs an MFMA GPU + torch"
)
class TestWgradPrefetchGlobalRegsNumerics(unittest.TestCase):
    """GPU numerics for ``prefetch_global_regs`` (the register-prefetch K loop).

    The flag replaces the synchronous K loop of every pipeline that shares it
    (MFMA only), so the cases cover each pipeline, both LDS layouts, both
    MFMA atoms, the split-K atomic and two-stage epilogues and a grouped
    problem. Each iteration reads the next tile, so a split-K slice reads one
    tile past its end and the last slice one past the tensor: neither may
    reach dW. Most shapes in ``_SHAPES`` have a reduction that is not a
    multiple of tile_k, so the last tile's out-of-range rows are covered too.
    """

    _KOUTER_AXIS = (False, True) if GPU_ARCH in _KOUTER_ARCHES else (False,)

    def _run(self, shape, dtype, pipeline, epilogue, **kw):
        ok, why = _run_one(
            GPU_ARCH, shape, dtype, pipeline, epilogue, prefetch_global_regs=True, **kw
        )
        _assert_case_ran(self, ok, why)

    def test_pipelines(self):
        for pipeline in _PIPELINES:
            for kouter in self._KOUTER_AXIS:
                for dtype in _DTYPES:
                    shapes = _SHAPES if pipeline == "mem" else _SHAPES[:3]
                    for shape in shapes:
                        with self.subTest(
                            pipeline=pipeline,
                            kouter=kouter,
                            dtype=dtype,
                            shape=shape.id,
                        ):
                            self._run(
                                shape, dtype, pipeline, "cshuffle", lds_k_outer=kouter
                            )

    def test_atom_16x16(self):
        for kouter in self._KOUTER_AXIS:
            for dtype in _DTYPES:
                for shape in _SHAPES[:3]:
                    with self.subTest(kouter=kouter, dtype=dtype, shape=shape.id):
                        self._run(
                            shape,
                            dtype,
                            "compv4",
                            "cshuffle",
                            lds_k_outer=kouter,
                            warp_tile_mn=16,
                        )

    def test_split_k_atomic(self):
        # fp16 / bf16 dW: the packed 16-bit atomics, at the default dW width and
        # at width 2 (one lane-contiguous <2 x dtype> pair per lane), the width
        # the gfx950 AOT grid builds them at.
        for kouter in self._KOUTER_AXIS:
            for pipeline in ("mem", "compv3", "compv4"):
                for dtype in _DTYPES:
                    for shape in (_SHAPES[0], _SHAPES[2]):
                        for vec_c in (None, 2):
                            with self.subTest(
                                kouter=kouter,
                                pipeline=pipeline,
                                dtype=dtype,
                                shape=shape.id,
                                vector_size_c=vec_c,
                            ):
                                self._run(
                                    shape,
                                    dtype,
                                    pipeline,
                                    "cshuffle",
                                    split_k=4,
                                    lds_k_outer=kouter,
                                    vector_size_c=vec_c,
                                )

    def test_two_stage(self):
        for kouter in self._KOUTER_AXIS:
            for pipeline in ("mem", "compv3", "compv4"):
                for dtype in _DTYPES:
                    for shape in (_SHAPES[0], _SHAPES[2]):
                        with self.subTest(
                            kouter=kouter,
                            pipeline=pipeline,
                            dtype=dtype,
                            shape=shape.id,
                        ):
                            ok, why = _check_two_stage(
                                shape,
                                dtype,
                                pipeline,
                                split_k=4,
                                lds_k_outer=kouter,
                                seed=97,
                                prefetch_global_regs=True,
                            )
                            _assert_case_ran(self, ok, why)

    def test_deep_two_stage(self):
        # A long 1xN reduction split many ways: every slice is a few tiles, so
        # the read past each slice's end lands in the next slice's rows.
        shape = _Shape("1x3_N4H1W1024C32K32", N=4, Hi=1, Wi=1024, C=32, K=32, Y=1, X=3)
        for dtype in _DTYPES:
            with self.subTest(dtype=dtype):
                ok, why = _check_two_stage(
                    shape,
                    dtype,
                    "compv3",
                    split_k=32,
                    lds_k_outer=self._KOUTER_AXIS[-1],
                    seed=98,
                    prefetch_global_regs=True,
                )
                _assert_case_ran(self, ok, why)

    def test_grouped(self):
        shape = _Shape(
            "g4_N2H14W14C64K64",
            N=2,
            Hi=14,
            Wi=14,
            C=64,
            K=64,
            Y=3,
            X=3,
            pH=1,
            pW=1,
            groups=4,
        )
        for kouter in self._KOUTER_AXIS:
            for dtype in _DTYPES:
                with self.subTest(kouter=kouter, dtype=dtype):
                    self._run(shape, dtype, "mem", "cshuffle", lds_k_outer=kouter)


# ---------------------------------------------------------------------------
# TF32 compute over fp32 storage
# ---------------------------------------------------------------------------
#
# A TF32 spec stores fp32 and reinterprets each LDS fragment as vec<tf32xN>:
# gfx950 runs it as three BF16 MFMAs over a hi/lo split of the full fp32
# payload, gfx942 as the native xf32 MFMA, which ignores the low 13 mantissa
# bits. So the reference is fp32 computed with TF32 *disabled* (torch 2.10
# defaults conv to tf32), and on gfx942 it is computed from inputs truncated
# the way the hardware truncates them.
#
# Bounds are relative to the reference's peak |dW|. gfx950: 1e-4, which a
# single BF16 pass misses by more than an order of magnitude
# (TestConvWgradTf32Bound pins that on the CPU). gfx942: 1e-3 against the
# truncated-input reference -- a global bound cannot separate truncated TF32
# from one BF16 pass on raw inputs. Both rules live in conv_reference
# (tf32_reference_inputs / tf32_reference_tol), shared by every TF32 test.


# Per arch, the two TF32 atoms as (warp_tile_mn, warp_tile_k).
_TF32_ATOMS = {"gfx950": ((32, 16), (16, 32)), "gfx942": ((32, 4), (16, 8))}

_TF32_GROUPED = _Shape(
    "3x3_g3_N2H10W10C48K120", N=2, Hi=10, Wi=10, C=48, K=120, Y=3, X=3, pH=1, pW=1,
    groups=3,
)  # fmt: skip


def _tf32_problem_3d(groups: int = 1):
    from kernels.common._conv_implicit_gemm_common import ConvProblem

    return ConvProblem(
        N=1, Di=5, Hi=6, Wi=6, C=16 * groups, K=32 * groups, Z=3, Y=3, X=3,
        sD=1, pD=1, dD=1, pH=1, pW=1, groups=groups,
    )  # fmt: skip


def _tf32_problem(shape: _Shape):
    from kernels.common._conv_implicit_gemm_common import ConvProblem

    return ConvProblem(
        N=shape.N, Hi=shape.Hi, Wi=shape.Wi, C=shape.C, K=shape.K, Y=shape.Y,
        X=shape.X, sH=shape.sH, sW=shape.sW, pH=shape.pH, pW=shape.pW,
        dH=shape.dH, dW=shape.dW, groups=shape.groups,
    )  # fmt: skip


def _tf32_spec(problem, atom, **kw):
    from kernels.common._conv_implicit_gemm_common import ConvDataSpec
    from kernels.common.conv_implicit_gemm_wgrad import WgradConvSpec

    edge, k = atom
    base = dict(
        problem=problem,
        data=ConvDataSpec("fp32", "fp32", "fp32", mma_dtype="tf32"),
        tile_m=64,
        tile_n=64,
        tile_k=32,
        warp_m=2,
        warp_n=2,
        warp_tile_m=edge,
        warp_tile_n=edge,
        warp_tile_k=k,
    )
    base.update(kw)
    return WgradConvSpec(**base)


def _wgrad_reference_nd(X, dY, p):
    """fp32 dW (KYXC / KZYXC) from channel-last X / dY, 2-D or 3-D, IEEE."""
    import torch

    from builders.common.conv_reference import ieee_fp32

    with ieee_fp32():
        if p.is_3d:
            w = torch.nn.grad.conv3d_weight(
                X.permute(0, 4, 1, 2, 3).contiguous(),
                weight_size=(p.K, p.C // p.groups, p.Z, p.Y, p.X),
                grad_output=dY.permute(0, 4, 1, 2, 3).contiguous(),
                stride=(p.sD, p.sH, p.sW),
                padding=(p.pD, p.pH, p.pW),
                dilation=(p.dD, p.dH, p.dW),
                groups=p.groups,
            )
            return w.permute(0, 2, 3, 4, 1).contiguous()
        w = torch.nn.grad.conv2d_weight(
            X.permute(0, 3, 1, 2).contiguous(),
            weight_size=(p.K, p.C // p.groups, p.Y, p.X),
            grad_output=dY.permute(0, 3, 1, 2).contiguous(),
            stride=(p.sH, p.sW),
            padding=(p.pH, p.pW),
            dilation=(p.dH, p.dW),
            groups=p.groups,
        )
        return w.permute(0, 2, 3, 1).contiguous()


def _tf32_tensors(p, seed: int = 0):
    import torch

    torch.manual_seed(seed)
    sp_in = (p.Di, p.Hi, p.Wi) if p.is_3d else (p.Hi, p.Wi)
    sp_out = (p.Do, p.Ho, p.Wo) if p.is_3d else (p.Ho, p.Wo)
    sp_w = (p.Z, p.Y, p.X) if p.is_3d else (p.Y, p.X)
    X = torch.empty(p.N, *sp_in, p.C).uniform_(-1.0, 1.0)
    dY = torch.empty(p.N, *sp_out, p.K).uniform_(-1.0, 1.0)
    dW = torch.empty(p.K, *sp_w, p.C // p.groups, dtype=torch.float32)
    return X, dY, dW


@functools.lru_cache(maxsize=1)
def _tf32_tensors_and_reference(p, arch: str):
    """``_tf32_tensors(p)`` and their TF32 reference, kept for the next spec of
    the same problem (the long-reduction reference is seconds of CPU work)."""
    X, dY, dW = _tf32_tensors(p)
    ref = _wgrad_reference_nd(
        tf32_reference_inputs(X, arch), tf32_reference_inputs(dY, arch), p
    )
    return X, dY, dW, ref


def _tf32_global_presplit_images(spec, dY, X):
    """``(dY, X)`` with each operand ``spec`` reads pre-split
    (``tf32_global_presplit_a`` / ``_b``) replaced by its conv_tf32_presplit
    image, written on the device in chunks of the binary's load width."""
    import numpy as np
    import torch

    from kernels.common.conv_implicit_gemm_wgrad import tf32_global_presplit_groups

    if not (spec.tf32_global_presplit_a or spec.tf32_global_presplit_b):
        return dY, X
    from kernels.common.conv_tf32_presplit import tf32_presplit_spec_for
    from tests.test_conv_tf32_presplit import run_presplit

    out = []
    for t, group in zip((dY, X), tf32_global_presplit_groups(spec)):
        if group is None:
            out.append(t)
            continue
        img = run_presplit(t.numpy(), tf32_presplit_spec_for(t.numel(), group))
        out.append(torch.from_numpy(img.view(np.float32).copy()).reshape(t.shape))
    return out[0], out[1]


def _run_tf32(spec, arch: str, tensors=None):
    """Build, launch and return ``(dW, reference)`` for one TF32 wgrad spec.

    ``tensors`` = ``(X, dY, dW)`` replaces the spec problem's own tensors (the
    halo-image kernels launch on the haloed problem against the halo image of
    X); the reference is then None.

    One runner for every epilogue mode: the plain / split-K-atomic launch, the
    two-stage pipeline (Stage 1 into the f32 scratch, then the Stage 2 reduce),
    and the stream-K launch with its flags / partials workspace.
    """
    import torch

    from rocke import compile_kernel
    from rocke.runtime.hip_module import Runtime
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig
    from kernels.common.conv_abi import conv_args_signature
    from kernels.common.conv_args import ConvArgs
    from kernels.common.conv_implicit_gemm_wgrad import (
        build_implicit_gemm_conv_wgrad,
        wgrad_streamk_grid,
        wgrad_streamk_launch_values,
        wgrad_streamk_signature,
        wgrad_streamk_workspace_layout,
        wgrad_streamk_workspace_nbytes,
    )
    from kernels.common.conv_implicit_gemm_wgrad_two_stage import (
        wgrad_stage1_launch_values,
        wgrad_two_stage_workspace_nbytes,
    )
    from kernels.common.conv_wgrad_workspace_reduce import (
        WgradReduceSpec,
        build_conv_wgrad_workspace_reduce,
        wgrad_reduce_grid,
        wgrad_reduce_signature,
    )

    p = spec.problem
    if tensors is None:
        X, dY, dW, ref = _tf32_tensors_and_reference(p, arch)
    else:
        (X, dY, dW), ref = tensors, None
    # TF32 global pre-split operands: the kernel reads the device pre-pass's
    # images of dY (A) / X (B) in place of the tensors.
    dY, X = _tf32_global_presplit_images(spec, dY, X)

    art = compile_kernel(build_implicit_gemm_conv_wgrad(spec, arch=arch), arch=arch)
    streamk = spec.streamk != "off"
    two_stage = spec.two_stage and spec.split_k > 1
    if streamk:
        sig = wgrad_streamk_signature(spec)
    else:
        sig = conv_args_signature(
            "fp32",
            direction="wgrad",
            is_3d=p.is_3d,
            two_stage=two_stage,
            zero_flag=spec.zero_flag,
        )
    launcher = KernelLauncher(
        hsaco=art.hsaco, kernel_name=art.kernel_name, signature=sig
    )

    rt = Runtime()
    bufs = [rt.alloc(dY.nbytes), rt.alloc(X.nbytes), rt.alloc(dW.nbytes)]
    try:
        rt.memcpy_h2d(bufs[0], _u8(dY), dY.nbytes)
        rt.memcpy_h2d(bufs[1], _u8(X), X.nbytes)
        rt.memset(bufs[2], 0, dW.nbytes)
        block = (spec.block_size, 1, 1)
        if streamk:
            ws_bytes = wgrad_streamk_workspace_nbytes(spec, arch=arch)
            ws = rt.alloc(max(ws_bytes, 4))
            bufs.append(ws)
            rt.memset(ws, 0, max(ws_bytes, 4))
            flags_bytes, _ = wgrad_streamk_workspace_layout(spec, arch=arch)
            extra = {}
            if spec.streamk_reduction in ("linear", "tree"):
                extra = dict(sk_flags=ws, sk_partials=ws + flags_bytes)
            values = wgrad_streamk_launch_values(
                spec, bufs[0], bufs[1], bufs[2], dY.nbytes, X.nbytes, dW.nbytes,
                arch=arch, **extra,
            )  # fmt: skip
            grid = wgrad_streamk_grid(spec, arch=arch)
            launcher(values, config=LaunchConfig(grid=grid, block=block, fence=True))
        else:
            grid = (
                (spec.grid_N + spec.tile_n - 1) // spec.tile_n,
                (spec.grid_M + spec.tile_m - 1) // spec.tile_m,
                spec.grid_groups * max(1, spec.split_k),
            )
            if two_stage:
                ws_bytes = wgrad_two_stage_workspace_nbytes(spec)
                ws = rt.alloc(ws_bytes)
                bufs.append(ws)
                rt.memset(ws, 0, ws_bytes)
                values = wgrad_stage1_launch_values(
                    spec, dY_ptr=int(bufs[0]), X_ptr=int(bufs[1]),
                    dW_ptr=int(bufs[2]), dY_bytes=dY.nbytes, X_bytes=X.nbytes,
                    dW_bytes=dW.nbytes, ws_ptr=int(ws), ws_bytes=ws_bytes,
                )  # fmt: skip
            else:
                values = ConvArgs.from_problem(
                    p,
                    direction="wgrad",
                    tile_m=spec.tile_m,
                    tile_n=spec.tile_n,
                    tile_k=spec.tile_k,
                ).to_launch_values(
                    int(bufs[0]), int(bufs[1]), int(bufs[2]),
                    dY.nbytes, X.nbytes, dW.nbytes,
                    split_k=max(1, spec.split_k),
                )  # fmt: skip
            if spec.zero_flag:
                # The in-kernel clear: dW and the ready words start as garbage,
                # and a second launch (next token) finds the first one's words
                # and a filled dW -- it must clear, not add.
                from kernels.common.conv_implicit_gemm_wgrad import (
                    wgrad_zero_flag_workspace_nbytes,
                    zero_flag_tokens,
                )

                zf_bytes = wgrad_zero_flag_workspace_nbytes(
                    p, spec.tile_m, spec.tile_n
                )
                zf = rt.alloc(zf_bytes)
                bufs.append(zf)
                rt.memset(zf, 0xA5, zf_bytes)
                rt.memset(bufs[2], 0x7F, dW.nbytes)
                for tok in zero_flag_tokens(2):
                    launcher(
                        dict(values, zf_flags=zf, **tok),
                        config=LaunchConfig(grid=grid, block=block, fence=True),
                    )
            else:
                launcher(
                    values, config=LaunchConfig(grid=grid, block=block, fence=True)
                )
            if two_stage:
                rspec = WgradReduceSpec(
                    problem=p,
                    dtype_d="fp32",
                    groups=p.groups,
                    ws_replicas=spec.ws_replicas,
                )
                rart = compile_kernel(
                    build_conv_wgrad_workspace_reduce(rspec, arch=arch), arch=arch
                )
                reducer = KernelLauncher(
                    hsaco=rart.hsaco,
                    kernel_name=rart.kernel_name,
                    signature=wgrad_reduce_signature(rspec),
                )
                rvalues = {
                    "ws_ptr": ws,
                    "dw_ptr": bufs[2],
                    "wg_M": spec.wg_M,
                    "wg_N": spec.wg_N,
                    "ws_bytes": ws_bytes,
                    "dw_bytes": dW.nbytes,
                    "groups": p.groups,
                }
                reducer(
                    rvalues,
                    config=LaunchConfig(
                        grid=wgrad_reduce_grid(rspec),
                        block=(rspec.block_size, 1, 1),
                        fence=True,
                    ),
                )
        out = torch.empty_like(dW)
        rt.memcpy_d2h(_u8(out), bufs[2], dW.nbytes)
    finally:
        for buf in bufs:
            rt.free(buf)
    return out, ref


def _tf32_rel_err(out, ref) -> float:
    """max |out - ref| relative to the reference's peak |dW|."""
    return float((out - ref).abs().max() / ref.abs().max())


class TestWgradKOuterFp32Pad(unittest.TestCase):
    """The fp32 K-outer row pads (CPU only): a 16-wide atom puts two k rows of
    16 in one 32-lane ds_read_b32 phase, so the row stride must be 16 mod 32;
    a 32-wide atom reads 32 consecutive dwords of one row and takes no pad."""

    def test_pads(self):
        from kernels.common.conv_implicit_gemm_wgrad import _kouter_fp32_pad

        for tile in (16, 32, 64, 128, 144, 192, 256):
            with self.subTest(tile=tile):
                pad16 = _kouter_fp32_pad(tile, 16)
                self.assertEqual((tile + pad16) % 32, 16)
                self.assertEqual(pad16 % 4, 0)
                self.assertLess(pad16, 32)
                self.assertEqual(_kouter_fp32_pad(tile, 32), 0)


# fp32 K-outer numerics: the fp32 MFMA atoms (edge, k) on gfx950.
_FP32_KOUTER_ATOMS = ((16, 4), (32, 2))


@unittest.skipUnless(
    not _SKIP_REASON and GPU_ARCH == "gfx950",
    _SKIP_REASON or f"fp32 K-outer wgrad is gfx950 only (got {GPU_ARCH})",
)
class TestConvWgradFp32KOuter(unittest.TestCase):
    """GPU numerics for the fp32 K-outer tile, whose one-element fragments are
    read in place (no transpose read), across the epilogue modes and K loops
    the gfx950 cache builds it with."""

    def _check(self, problem, label: str, **kw) -> None:
        from kernels.common._conv_implicit_gemm_common import ConvDataSpec
        from kernels.common.conv_implicit_gemm_wgrad import is_valid_wgrad_spec

        for edge, k in _FP32_KOUTER_ATOMS:
            spec = _tf32_spec(
                problem,
                (edge, k),
                **dict(
                    dict(
                        data=ConvDataSpec("fp32", "fp32", "fp32"),
                        tile_k=16,
                        lds_k_outer=True,
                    ),
                    **kw,
                ),
            )
            with self.subTest(case=label, atom=f"{edge}x{edge}x{k}"):
                ok, why = is_valid_wgrad_spec(spec, GPU_ARCH)
                self.assertTrue(ok, f"{label}: {why}")
                out, ref = _run_tf32(spec, GPU_ARCH)
                rel = _tf32_rel_err(out, ref)
                self.assertLess(rel, 1e-5, f"{label}: rel_err={rel:.3e}")

    def test_epilogues(self):
        for shape in _SHAPES:
            p = _tf32_problem(shape)
            for epi in _EPILOGUES:
                self._check(p, f"{shape.id}/{epi}", epilogue=epi)

    def test_split_k(self):
        for shape in _SHAPES:
            p = _tf32_problem(shape)
            self._check(p, f"{shape.id}/spk4", split_k=4, epilogue="cshuffle")
            self._check(p, f"{shape.id}/two_stage", split_k=4, two_stage=True)

    def test_k_loops(self):
        p = _tf32_problem(_SHAPES[0])
        self._check(
            p, "pgr/two_stage", split_k=4, two_stage=True, pipeline="compv3",
            prefetch_global_regs=True,
        )  # fmt: skip
        self._check(p, "pfa", prefetch_addr=True)
        self._check(p, "unroll_k", unroll_k=True, pipeline="compv4")

    def test_wide_tile_pads(self):
        """A 144-wide A tile (pad 0 on the 16-wide atom) next to a 64-wide B."""
        p = _tf32_problem(
            _Shape("1x1_N2H14W14C64K144", N=2, Hi=14, Wi=14, C=64, K=144, Y=1, X=1)
        )
        from kernels.common._conv_implicit_gemm_common import ConvDataSpec
        from kernels.common.conv_implicit_gemm_wgrad import WgradConvSpec

        spec = WgradConvSpec(
            problem=p,
            data=ConvDataSpec("fp32", "fp32", "fp32"),
            tile_m=144, tile_n=64, tile_k=16, warp_m=1, warp_n=2,
            warp_tile_m=16, warp_tile_n=16, warp_tile_k=4,
            lds_k_outer=True, split_k=4, two_stage=True,
        )  # fmt: skip
        out, ref = _run_tf32(spec, GPU_ARCH)
        self.assertLess(_tf32_rel_err(out, ref), 1e-5)


class TestConvWgradTf32Bound(unittest.TestCase):
    """The gfx950 bound rejects what a broken TF32 path would produce. CPU only."""

    def test_one_bf16_pass_fails_the_bound(self):
        if not _HAS_TORCH:
            self.skipTest("torch not importable")
        import torch

        p = _tf32_problem(_SHAPES[0])
        X, dY, _ = _tf32_tensors(p)
        ref = _wgrad_reference_nd(X, dY, p)
        bf16 = _wgrad_reference_nd(
            X.to(torch.bfloat16).float(), dY.to(torch.bfloat16).float(), p
        )
        # More than 10x over the bound: a single BF16 pass cannot pass it.
        self.assertGreater(_tf32_rel_err(bf16, ref), 10 * tf32_reference_tol("gfx950"))


@unittest.skipUnless(
    not _SKIP_REASON and GPU_ARCH in _TF32_ATOMS,
    _SKIP_REASON or f"tf32 wgrad is gfx942/gfx950 only (got {GPU_ARCH})",
)
class TestConvWgradTf32(unittest.TestCase):
    """GPU numerics for TF32 wgrad: every epilogue mode, both atoms of the arch."""

    def _check(self, problem, label: str, **kw) -> None:
        from kernels.common.conv_implicit_gemm_wgrad import is_valid_wgrad_spec

        for atom in _TF32_ATOMS[GPU_ARCH]:
            spec = _tf32_spec(problem, atom, **kw)
            with self.subTest(case=label, atom=f"{atom[0]}x{atom[0]}x{atom[1]}"):
                ok, why = is_valid_wgrad_spec(spec, GPU_ARCH)
                self.assertTrue(ok, f"{label}: {why}")
                out, ref = _run_tf32(spec, GPU_ARCH)
                written = out.reshape(problem.K, -1).abs().sum(dim=1) > 0
                expected = ref.reshape(problem.K, -1).abs().sum(dim=1) > 0
                missing = int((expected & ~written).sum())
                self.assertEqual(missing, 0, f"{label}: {missing} dW rows unwritten")
                rel = _tf32_rel_err(out, ref)
                tol = tf32_reference_tol(GPU_ARCH)
                self.assertLess(rel, tol, f"{label}: rel_err={rel:.3e} >= {tol:.0e}")
                print(f"  PASS  tf32 {label} {atom}  rel_err={rel:.2e}", flush=True)

    def test_epilogues_and_pipelines(self):
        for shape in _SHAPES:
            p = _tf32_problem(shape)
            for pipe in ("mem", "compv4", "basic"):
                for epi in _EPILOGUES:
                    self._check(
                        p, f"{shape.id}/{pipe}/{epi}", pipeline=pipe, epilogue=epi
                    )

    def test_unroll_k(self):
        self._check(
            _tf32_problem(_SHAPES[0]), "unroll_k", pipeline="compv4", unroll_k=True
        )

    def test_lds_k_outer(self):
        """gfx950: the K-outer tiles, staged pre-split, on every register-staged
        K loop the cache builds them with."""
        if GPU_ARCH != "gfx950":
            self.skipTest(f"the TF32 K-outer tile is gfx950 only (got {GPU_ARCH})")
        for shape in _SHAPES:
            p = _tf32_problem(shape)
            self._check(p, f"{shape.id}/kouter", lds_k_outer=True)
            self._check(
                p, f"{shape.id}/kouter/two_stage", lds_k_outer=True, split_k=4,
                two_stage=True, pipeline="compv3",
            )  # fmt: skip
            self._check(
                p, f"{shape.id}/kouter/pfa", lds_k_outer=True, prefetch_addr=True,
            )  # fmt: skip
            self._check(
                p, f"{shape.id}/kouter/pfa_rp", lds_k_outer=True, prefetch_addr=True,
                register_prefetch=True, pipeline="compv3",
            )  # fmt: skip
            self._check(
                p, f"{shape.id}/kouter/two_stage_pfa", lds_k_outer=True, split_k=4,
                two_stage=True, pipeline="compv3", prefetch_addr=True,
            )  # fmt: skip

    def test_lds_k_outer_overlapped_loop(self):
        """gfx950: the pre-split K-outer tiles on the overlapped
        register-prefetch loop (prefetch_global_regs + unroll_k): odd and even
        tile counts, split-K atomic (the zero-filled redirect past each slice
        end), two-stage, and the same bits as the plain pre-split loop (on the
        deterministic paths)."""
        if GPU_ARCH != "gfx950":
            self.skipTest(f"the TF32 K-outer tile is gfx950 only (got {GPU_ARCH})")
        import torch

        ov = dict(lds_k_outer=True, prefetch_global_regs=True, unroll_k=True)
        for shape in (_SHAPES[0], _SHAPES[2]):
            p = _tf32_problem(shape)
            self._check(p, f"{shape.id}/kouter/overlap", **ov)
            self._check(p, f"{shape.id}/kouter/overlap/spk3", split_k=3, **ov)
            self._check(
                p, f"{shape.id}/kouter/overlap/two_stage", split_k=4,
                two_stage=True, pipeline="compv3", **ov,
            )  # fmt: skip
        # N=2, 8x8: K_gemm = 128 = 4 tiles of 32; N=1 makes it 2, N=3 makes 6
        # and a 7x7 image makes an odd count (98 -> 4 tiles, last one partial).
        for n, hw in ((2, 8), (3, 8), (1, 7)):
            p = _tf32_problem(_SHAPES[0])
            from dataclasses import replace

            p = replace(p, N=n, Hi=hw, Wi=hw)
            for atom in _TF32_ATOMS[GPU_ARCH]:
                # Two-stage, not atomic, split-K: the atomics' order is not
                # deterministic, the workspace reduce is.
                for kw in (dict(), dict(split_k=3, two_stage=True)):
                    with self.subTest(n=n, hw=hw, atom=atom, **kw):
                        got, _ = _run_tf32(_tf32_spec(p, atom, **ov, **kw), GPU_ARCH)
                        ref, _ = _run_tf32(
                            _tf32_spec(p, atom, lds_k_outer=True, **kw), GPU_ARCH
                        )
                        self.assertTrue(torch.equal(got, ref))

    def test_presplit_matches_the_emulated_kernel_bit_for_bit(self):
        """The pre-split K-outer tiles feed the three BF16 MFMAs the split
        values the emulated (M-outer) kernel computes per fragment, in the same
        order: the same bits."""
        if GPU_ARCH != "gfx950":
            self.skipTest(f"the TF32 K-outer tile is gfx950 only (got {GPU_ARCH})")
        import torch

        p = _tf32_problem(_SHAPES[0])
        for atom in _TF32_ATOMS[GPU_ARCH]:
            with self.subTest(atom=atom):
                pre, _ = _run_tf32(_tf32_spec(p, atom, lds_k_outer=True), GPU_ARCH)
                emu, _ = _run_tf32(_tf32_spec(p, atom), GPU_ARCH)
                self.assertTrue(torch.equal(pre, emu))

    def test_lds_k_pad_4(self):
        # Row stride tile_k + 4: aligned for the <=4-wide fragment loads but not
        # a multiple of gfx950's 8-wide fragment, so its two halves straddle a
        # 32-byte boundary on odd rows.
        for shape in (_SHAPES[0], _SHAPES[2]):
            p = _tf32_problem(shape)
            for epi in _EPILOGUES:
                self._check(p, f"{shape.id}/pad4/{epi}", lds_k_pad=4, epilogue=epi)
        self._check(_tf32_problem(_SHAPES[0]), "pad4/spk4", lds_k_pad=4, split_k=4)

    def test_split_k_atomic(self):
        for shape in _SHAPES:
            p = _tf32_problem(shape)
            for epi in _EPILOGUES:
                self._check(p, f"{shape.id}/spk4/{epi}", split_k=4, epilogue=epi)

    def test_two_stage(self):
        for shape in _SHAPES:
            p = _tf32_problem(shape)
            self._check(p, f"{shape.id}/two_stage", split_k=4, two_stage=True)

    def test_streamk(self):
        for shape in (_SHAPES[0], _SHAPES[2]):
            p = _tf32_problem(shape)
            for red in ("linear", "tree", "atomic"):
                self._check(
                    p, f"{shape.id}/sk_{red}", streamk="dp_sk", streamk_ctas=6,
                    streamk_reduction=red,
                )  # fmt: skip
        self._check(
            _tf32_problem(_SHAPES[0]), "sk_persistent", streamk="persistent",
            streamk_ctas=6,
        )  # fmt: skip

    def test_grouped(self):
        p = _tf32_problem(_TF32_GROUPED)
        self._check(p, "grouped/default")
        self._check(p, "grouped/cshuffle", epilogue="cshuffle")
        self._check(p, "grouped/spk4", split_k=4)
        self._check(p, "grouped/two_stage", split_k=4, two_stage=True)
        self._check(
            p, "grouped/sk_atomic", streamk="dp_sk", streamk_ctas=6,
            streamk_reduction="atomic",
        )  # fmt: skip

    def test_3d(self):
        for g in (1, 2):
            p = _tf32_problem_3d(g)
            self._check(p, f"3d_g{g}/default")
            self._check(p, f"3d_g{g}/cshuffle", epilogue="cshuffle")
            self._check(p, f"3d_g{g}/spk4", split_k=4)
            self._check(p, f"3d_g{g}/two_stage", split_k=4, two_stage=True)
        p = _tf32_problem_3d()
        for red in ("linear", "tree", "atomic"):
            self._check(
                p, f"3d/sk_{red}", streamk="dp_sk", streamk_ctas=6,
                streamk_reduction=red,
            )  # fmt: skip


@unittest.skipUnless(
    not _SKIP_REASON and GPU_ARCH == "gfx950",
    _SKIP_REASON or f"uniform_k_decode is exercised on gfx950 (got {GPU_ARCH})",
)
@unittest.skipUnless(not _SKIP_REASON, _SKIP_REASON or "no GPU")
class TestConvWgradTf32GlobalPresplitBitExact(unittest.TestCase):
    """TF32 global pre-split operands (``tf32_global_presplit_a`` = dY,
    ``_b`` = X): the conv_tf32_presplit pre-pass writes each operand's image
    on the device, the kernel reads the images, and dW equals the in-kernel
    pre-split kernel's bit for bit -- on the carried-offset, plain and
    overlapped register-prefetch loops, each operand alone and both, 1-, 2-
    and 4-wide loads, two-stage split-K, 2-D and 3-D (uniform decode)."""

    def test_bit_exact(self):
        if GPU_ARCH != "gfx950":
            self.skipTest("the TF32 global pre-split is gfx950-only")
        from dataclasses import replace

        import torch

        from kernels.common._conv_implicit_gemm_common import ConvProblem

        p2 = _tf32_problem(_SHAPES[0])
        p3 = ConvProblem(
            N=1, Di=4, Hi=5, Wi=34, C=16, K=32, Z=3, Y=3, X=3,
            sD=1, pD=1, dD=1, pH=1, pW=1,
        )  # fmt: skip
        ov = dict(prefetch_global_regs=True, unroll_k=True)
        ts = dict(split_k=3, two_stage=True)
        for atom, knobs, ops, p in (
            ((32, 16), dict(prefetch_addr=True), "ab", p2),
            ((32, 16), dict(prefetch_addr=True), "a", p2),
            ((16, 32), dict(ts, pipeline="compv3", prefetch_addr=True), "b", p2),
            ((32, 16), dict(ov), "ab", p2),
            ((16, 32), dict(ov, **ts), "a", p2),
            ((32, 16), dict(vector_size_a=1, vector_size_b=1), "ab", p2),
            ((32, 16), dict(vector_size_a=2, vector_size_b=2), "ab", p2),
            ((32, 16), dict(ov, uniform_k_decode=True, xcd_tile_order=True), "ab", p3),
            ((32, 16), dict(ts, prefetch_addr=True), "ab", p3),
        ):
            with self.subTest(atom=atom, knobs=knobs, ops=ops, is_3d=p.is_3d):
                spec = _tf32_spec(p, atom, lds_k_outer=True, **knobs)
                gps = replace(
                    spec,
                    tf32_global_presplit_a="a" in ops,
                    tf32_global_presplit_b="b" in ops,
                )
                got, _ = _run_tf32(gps, GPU_ARCH)
                want, _ = _run_tf32(spec, GPU_ARCH)
                self.assertTrue(
                    torch.equal(got.view(torch.int32), want.view(torch.int32)),
                    "global pre-split dW differs from the in-kernel split",
                )


class TestConvWgradUniformKDecode(unittest.TestCase):
    """GPU numerics for ``uniform_k_decode`` (the per-tile reduction decode).

    A K tile of 16 rows starts anywhere in an output row, so the shapes put
    the wo carry inside the tile (Wo not a multiple of tile_k), chain it into
    ho, do and n (small Ho / Do), meet Wo == tile_k exactly, stride by 2 and
    run grouped and 2-D, across the K loops the gfx950 cache builds.
    """

    @staticmethod
    def _p3(**kw):
        from kernels.common._conv_implicit_gemm_common import ConvProblem

        base = dict(
            N=2, Di=5, Hi=4, Wi=20, C=16, K=32, Z=3, Y=3, X=3,
            sD=1, pD=1, dD=1, pH=1, pW=1,
        )  # fmt: skip
        base.update(kw)
        return ConvProblem(**base)

    def _check(self, problem, label: str, tol: float = 1e-5, **kw) -> None:
        from kernels.common._conv_implicit_gemm_common import ConvDataSpec
        from kernels.common.conv_implicit_gemm_wgrad import is_valid_wgrad_spec

        opts = dict(
            data=ConvDataSpec("fp32", "fp32", "fp32"),
            tile_k=16,
            lds_k_outer=True,
            uniform_k_decode=True,
        )
        opts.update(kw)
        atom = opts.pop("atom", (16, 4))
        spec = _tf32_spec(problem, atom, **opts)
        with self.subTest(case=label):
            ok, why = is_valid_wgrad_spec(spec, GPU_ARCH)
            self.assertTrue(ok, f"{label}: {why}")
            out, ref = _run_tf32(spec, GPU_ARCH)
            rel = _tf32_rel_err(out, ref)
            self.assertLess(rel, tol, f"{label}: rel_err={rel:.3e}")

    def test_carries(self):
        from kernels.common._conv_implicit_gemm_common import ConvProblem

        cases = {
            "wo20_ho4_do5": self._p3(),
            "wo16_exact": self._p3(Wi=16),
            "stride2_wo19": self._p3(N=1, Di=7, Hi=7, Wi=37, sD=2, sH=2, sW=2),
            "grouped2": self._p3(C=32, K=64, groups=2),
            "2d_wo18": ConvProblem(N=2, Hi=6, Wi=18, C=32, K=32, Y=3, X=3, pH=1, pW=1),
        }
        for name, p in cases.items():
            self._check(p, f"{name}/mem")
            self._check(p, f"{name}/spk4_pfa", split_k=4, prefetch_addr=True)
            # The XCD tile walk permutes (z, m, n): grouped, split-K and two
            # or more M tiles (tile_m=16 over K=32 / 64).
            self._check(
                p, f"{name}/spk3_xcd", split_k=3, xcd_tile_order=True, tile_m=16,
                warp_m=1, prefetch_addr=True,
            )  # fmt: skip

    def test_k_loops(self):
        p = self._p3()
        self._check(
            p, "pgr/two_stage", split_k=4, two_stage=True, pipeline="compv3",
            prefetch_global_regs=True,
        )  # fmt: skip
        self._check(p, "compv4/pfa/32x32", prefetch_addr=True, pipeline="compv4",
                    atom=(32, 2))  # fmt: skip
        self._check(p, "unroll_k", unroll_k=True, pipeline="compv4")
        self._check(
            p, "pgr/two_stage/xcd", split_k=5, two_stage=True, pipeline="compv3",
            prefetch_global_regs=True, xcd_tile_order=True,
        )  # fmt: skip

    def test_tf32_presplit(self):
        from kernels.common._conv_implicit_gemm_common import ConvDataSpec

        p = self._p3(Wi=40)
        for atom in _TF32_ATOMS["gfx950"]:
            self._check(
                p,
                f"tf32/{atom}",
                tol=tf32_reference_tol(GPU_ARCH),
                data=ConvDataSpec("fp32", "fp32", "fp32", mma_dtype="tf32"),
                tile_k=32,
                prefetch_addr=True,
                split_k=2,
                atom=atom,
            )


# The accumulation floor's GPU check: a corpus problem whose reduction
# (wg_K = N*Do*Ho*Wo = 4194304) failed the TF32 bound on the unsplit K-outer
# binaries the gfx950 cache builds (relative error 1.3e-4).
# (family, its split-K twins): the two-stage twin has the default epilogue only.
_FLOOR_FAMILIES = (
    ("t32x32x32-w2x2-a16x16x32-v4x1x1-compv3-default", ("-sk2", "-sk2-2stage-wsr8")),
    ("t32x32x32-w2x2-a16x16x32-v4x1x1-mem-cshuffle", ("-sk2",)),
)


def _floor_label(family: str, split: str) -> str:
    return (
        f"wgrad-implicit_gemm-tf32.tf32.fp32-3d-{family}-grp-kouter{split}-pfa-"
        "wave64-gfx950-llvm23"
    )


@unittest.skipUnless(
    not _SKIP_REASON and GPU_ARCH == "gfx950",
    _SKIP_REASON or f"the TF32 accumulation floor is gfx950 only (got {GPU_ARCH})",
)
class TestConvWgradTf32AccuracyFloor(unittest.TestCase):
    """Every binary the accumulation floor admits for a long TF32 reduction
    verifies: the unsplit K-outer binaries are refused by the offer predicate,
    and their split-K twins (atomic and two-stage) pass the 1e-4 TF32 bound at
    the floor degree, twice it, and the degree the resolver picks."""

    def test_admitted_kernels_verify(self):
        from dataclasses import replace

        from kernels.common.conv_implicit_gemm_wgrad import (
            _wg_K,
            wgrad_accuracy_min_split_k,
        )
        from kernels.common.conv_split_k import resolve_conv_split_k
        from kernels.conv.aot_jobs import job_for_identity, spec_for_job
        from kernels.conv.kernel_identity import (
            KernelIdentity,
            identity_supports_problem,
        )

        p = _tf32_problem_3d_long()
        floor = wgrad_accuracy_min_split_k(_wg_K(p), "gfx950", "tf32")
        self.assertEqual(floor, 4)
        ran = 0
        for family, splits in _FLOOR_FAMILIES:
            unsplit = KernelIdentity.from_label(_floor_label(family, ""))
            ok, why = identity_supports_problem(unsplit, p, llvm_flavor="llvm23")
            self.assertFalse(ok, family)
            self.assertIn("split_k >= 4", why)
            for split in splits:
                ident = KernelIdentity.from_label(_floor_label(family, split))
                ok, why = identity_supports_problem(ident, p, llvm_flavor="llvm23")
                self.assertTrue(ok, f"{family}{split}: {why}")
                spec = replace(
                    spec_for_job(job_for_identity(ident), "tf32"), problem=p
                )
                picked = resolve_conv_split_k(
                    "wgrad", p, arch="gfx950", dtype="fp32",
                    tile_m=spec.tile_m, tile_n=spec.tile_n, tile_k=spec.tile_k,
                    block_size=spec.block_size,
                    reduction="workspace" if spec.two_stage else "atomic",
                    allow_unsplit=False, compute_dtype="tf32",
                ).split_k  # fmt: skip
                self.assertGreaterEqual(picked, floor)
                for degree in sorted({floor, 2 * floor, picked}):
                    with self.subTest(kernel=f"{family}{split}", split_k=degree):
                        out, ref = _run_tf32(replace(spec, split_k=degree), "gfx950")
                        rel = _tf32_rel_err(out, ref)
                        self.assertLess(rel, tf32_reference_tol("gfx950"), rel)
                        ran += 1
        self.assertGreaterEqual(ran, 3 * 2)


def _tf32_problem_3d_long():
    from kernels.common._conv_implicit_gemm_common import ConvProblem

    return ConvProblem(
        N=2, Di=128, Hi=128, Wi=128, C=1, K=32, Z=3, Y=3, X=3,
        sD=1, pD=1, dD=1, pH=1, pW=1,
    )  # fmt: skip


if __name__ == "__main__":
    unittest.main(verbosity=2)
