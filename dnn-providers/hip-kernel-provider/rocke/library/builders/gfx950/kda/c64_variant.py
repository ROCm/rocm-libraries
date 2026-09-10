#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Uniform entry point for the chunk=64 GDN prefill prep variant in this tree.

Two independent ways of getting the chunkwise GDN prep kernel to chunk=64 are
being raced head to head on gfx950. Both expose this module, with the same four
entry points, so one harness can drive either without knowing which it has.

This tree is the **banded** variant: prep stays a single kernel, and the fp32
``C x C`` staging family is allocated by the support its consumers actually
read instead of by the logical shape of the matrix it holds. See
:func:`kernels.gfx950.kda_chunkwise._emit_chunk_tiles_banded` and
``NOTES.md`` at the worktree root.

Why chunk=64 is worth the trouble: the state scan costs ``NC x per-step`` with
``NC = T / C``, so halving the number of chunks halves the serial chain.
Measured on MI355X at B1 T2048 Hk16 Hv32 D128 with h0 on, the scan is 280.2 us
at C=16 and 176.3 us at C=32.

``specs_c64`` and ``lds_report`` are pure host arithmetic and IR construction:
they need neither torch nor a GPU. ``alloc`` and ``run_prep`` need both, so
torch is imported lazily.
"""
from __future__ import annotations

import dataclasses
import os
import sys

try:
    import rocke  # noqa: F401
except ImportError:  # running as a bare script outside the editable install
    _HERE = os.path.dirname(__file__)
    _RK = os.path.abspath(os.path.join(_HERE, "../../../.."))
    sys.path[:0] = [_RK + "/library", _RK + "/platform/python"]

from kernels.gfx950.kda_chunkwise import (  # noqa: E402
    LDS_LIMIT,
    KdaChunkPrepSpec,
    KdaChunkScanSpec,
    KdaTileSpec,
    build_kda_chunk_prep_banded,
    is_valid_scan_spec,
    is_valid_spec,
    kda_chunk_prep_grid,
    kda_chunk_prep_signature,
)

VARIANT = "banded"

# The chunk=64 knobs. ``solve_block == solve_band`` is the tight setting: the
# band is exactly the rows the substitution has in flight, so nothing resident
# is idle. 16 is the smallest legal value -- it is the M extent of the bf16
# 16x16x32 atom the banded rank update issues on.
_CHUNK = 64
_SOLVE_BLOCK = 16
_SOLVE_BAND = 16
_DK = _DV = 128
_KV_GROUP = 2
_PREP_BLOCK = 256
# The scan wants eight waves to cover DV=128 at scan_atom_m=16; prep wants four
# for its 2x2 grid of 32x32 C x C panels. ``prep_spec_of``-style, the two
# differ only in block_size.
_SCAN_BLOCK = 512
_SCAN_ATOM_M = 16

_LAUNCHER_CACHE = {}


def specs_c64(*, with_h0: bool = True):
    """``(scan_spec, prep_spec)`` for the chunk=64 banded configuration.

    The prep spec is the raw GDN one: token-major ``[B,T,H,D]`` inputs with the
    q/k L2 norm, the softplus gate, and the beta sigmoid fused in, GQA
    ``kv_group=2``, and ``dt_bias``.

    The scan spec carries ``min_occupancy=1``. That is a scan-side fact, not a
    banding one: the scan's staged tiles are 125,440 B at C=64, over the 81,920
    B that two workgroups per CU would need. Halving scan occupancy is a real
    cost and the parent owns that trade -- ``value_splits`` is the lever, and
    ``value_splits=8`` at ``block_size=64`` is the one C=64 point that keeps two
    workgroups per CU. Prep is unaffected either way: it is one workgroup per
    chunk and its own LDS request is what this worktree changes.
    """
    tile = KdaTileSpec(
        chunk=_CHUNK,
        block_size=_SCAN_BLOCK,
        solve_block=_SOLVE_BLOCK,
        solve_band=_SOLVE_BAND,
        scan_atom_m=_SCAN_ATOM_M,
    )
    scan = KdaChunkScanSpec(
        head_k=_DK,
        head_v=_DV,
        tile=tile,
        value_splits=1,
        token_major_io=True,
        has_initial_state=with_h0,
        min_occupancy=1,
    )
    prep = KdaChunkPrepSpec(
        head_k=_DK,
        head_v=_DV,
        dtype=scan.dtype,
        tile=dataclasses.replace(tile, block_size=_PREP_BLOCK),
        raw_inputs=True,
        fuse_qk_l2norm=True,
        fuse_gate=True,
        fuse_beta_sigmoid=True,
        has_dt_bias=True,
        lower_bound=-5.0,
        gate_kind="gdn",
        kv_group=_KV_GROUP,
    )
    for spec, ok_why in ((prep, is_valid_spec(prep)), (scan, is_valid_scan_spec(scan))):
        ok, why = ok_why
        if not ok:
            raise ValueError(f"{spec.kernel_name()} is not a valid C=64 spec: {why}")
    return scan, prep


def alloc(nt, prep):
    """Workspace for ``nt = BH * NC`` chunks.

    Identical to ``kda_chunk_prep.alloc_tiles``: the banded variant is one
    kernel writing the same six tiles in the same HBM layouts, so it needs no
    scratch of its own. Nothing is spilled to global -- the band is small enough
    that everything the solve reads back stays in LDS. Delegating rather than
    copying keeps the two in step.
    """
    from . import kda_chunk_prep as _prep_mod  # noqa: PLC0415 -- needs torch

    return _prep_mod.alloc_tiles(nt, prep)


def make_launcher(spec: KdaChunkPrepSpec):
    """Compile-and-cache the banded prep kernel for ``spec``."""
    from rocke.helpers.compile import compile_kernel  # noqa: PLC0415 -- needs torch
    from rocke.runtime import KernelLauncher  # noqa: PLC0415

    key = spec.kernel_name()
    if key not in _LAUNCHER_CACHE:
        ok, why = is_valid_spec(spec)
        if not ok:
            raise ValueError(f"unsupported spec: {why}")
        art = compile_kernel(
            build_kda_chunk_prep_banded(spec),
            arch="gfx950",
            backend="python",
            capture_ir_text=False,
        )
        _LAUNCHER_CACHE[key] = KernelLauncher(
            hsaco=art.hsaco,
            kernel_name=art.kernel_name,
            signature=kda_chunk_prep_signature(spec),
        )
    return _LAUNCHER_CACHE[key]


def run_prep(
    spec,
    q,
    k,
    g,
    beta,
    ws,
    scale,
    stream=None,
    *,
    batch=None,
    heads=None,
    tseq=None,
    nc=None,
    a_log=None,
    dt_bias=None,
):
    """Launch the banded prep kernel. Same signature as ``kda_chunk_prep.run_prep``.

    One launch: banding does not split the kernel. On return ``ws`` holds the
    same six tiles (``a``, ``gk``, ``gq``, ``aqk``, ``kt``, ``dec``) in the same
    layouts the shipping prep writes, so ``kda_chunk_split.run_scan`` consumes
    them unchanged.
    """
    import torch  # noqa: PLC0415
    from rocke.runtime import LaunchConfig  # noqa: PLC0415

    num_tiles = q.shape[0] if not spec.raw_inputs else batch * heads * nc
    launcher = make_launcher(spec)
    if stream is None:
        stream = torch.cuda.current_stream().cuda_stream
    cfg = LaunchConfig(
        grid=kda_chunk_prep_grid(spec, num_tiles),
        block=(spec.tile.block_size, 1, 1),
        stream=stream,
    )
    args = {
        "q_ptr": q,
        "k_ptr": k,
        "g_ptr": g,
        "beta_ptr": beta,
        "a_ptr": ws["a"],
        "gk_ptr": ws["gk"],
        "gq_ptr": ws["gq"],
        "aqk_ptr": ws["aqk"],
        "kt_ptr": ws["kt"],
        "dec_ptr": ws["dec"],
        "scale": float(scale),
    }
    if spec.raw_inputs:
        if dt_bias is None:
            dt_bias = torch.zeros(
                heads * spec.head_k, dtype=torch.float32, device=q.device
            )
        args.update(
            {
                "a_log_ptr": a_log,
                "dt_bias_ptr": dt_bias,
                "batch": int(batch),
                "heads": int(heads),
                "tseq": int(tseq),
                "nc": int(nc),
            }
        )
    launcher(args, config=cfg)


def lds_report() -> dict:
    """``{kernel name: LDS bytes}`` for every kernel this variant launches, plus
    ``budget``.

    One entry: the banded variant is a single prep kernel. Compare against
    189,184 B for the same shape with the family fully resident, which is
    25,344 B over budget.
    """
    _, prep = specs_c64()
    return {prep.kernel_name(): prep.lds_bytes(), "budget": LDS_LIMIT}


def lds_breakdown() -> dict:
    """Per-tile LDS bytes at C=64, banded and fully resident, side by side.

    Not part of the two-variant contract -- ``lds_report`` is -- but this is
    what makes the number auditable, and it is derived from the same spec
    fields ``lds_bytes`` reads rather than transcribed.
    """
    _, prep = specs_c64()
    t = prep.tile
    c, dk = t.chunk, prep.head_k
    pdk, pc, pcb = dk + t.pad_dk, c + t.pad_c, c + t.pad_cb
    rows = [
        ("g_cum  f32", 4 * c * dk, 4 * c * dk),
        ("k_s    bf16", 2 * c * dk, 2 * c * dk),
        ("q_s    bf16", 2 * c * dk, 2 * c * dk),
        ("x_s    bf16", 2 * c * pdk, 2 * c * pdk),
        ("y_s    bf16", 2 * c * pdk, 2 * c * pdk),
        ("xq_s   bf16", 2 * c * pdk, 2 * c * pdk),
        ("m_mat  f32", 4 * c * pc, 4 * c * (t.solve_block + t.pad_c)),
        ("a_mat  f32", 4 * c * pc, 4 * t.solve_band * pc),
        ("aqk_mat f32", 4 * c * pc, 4 * prep.aqk_band * pc),
        ("tb_s   bf16", 2 * c * pcb, 2 * c * pcb),
        ("zs_s   bf16", 2 * c * pcb, 2 * c * pcb),
        ("beta_s f32", 4 * c, 4 * c),
        ("gl_s   f32", 4 * dk, 4 * dk),
    ]
    return {
        "chunk": c,
        "solve_block": t.solve_block,
        "solve_band": t.solve_band,
        "aqk_band": prep.aqk_band,
        "budget": LDS_LIMIT,
        "resident": sum(r[2] for r in rows),
        "fully_resident": sum(r[1] for r in rows),
        "tiles": {name: {"resident": got, "unbanded": was} for name, was, got in rows},
    }


def main() -> int:
    scan, prep = specs_c64()
    bd = lds_breakdown()
    print(f"variant     {VARIANT}")
    print(f"prep        {prep.kernel_name()}")
    print(f"scan        {scan.kernel_name()}")
    print(f"prep valid  {is_valid_spec(prep)}")
    print(f"scan valid  {is_valid_scan_spec(scan)}")
    print()
    print(f"{'tile':<12}{'unbanded':>12}{'resident':>12}{'saved':>12}")
    for name, v in bd["tiles"].items():
        d = v["unbanded"] - v["resident"]
        print(f"{name:<12}{v['unbanded']:>12}{v['resident']:>12}{d or '':>12}")
    print(f"{'TOTAL':<12}{bd['fully_resident']:>12}{bd['resident']:>12}"
          f"{bd['fully_resident'] - bd['resident']:>12}")
    print(f"\nbudget      {bd['budget']}  headroom {bd['budget'] - bd['resident']}")
    build_kda_chunk_prep_banded(prep)
    print("IR          emitted without error")
    return 0 if bd["resident"] <= bd["budget"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
