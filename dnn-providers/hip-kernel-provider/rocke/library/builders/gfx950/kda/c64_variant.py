#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Option A (split prep) behind the uniform ``C=64`` variant entry point.

One harness drives either ``C=64`` experiment through the four functions below;
this file is the *split* flavour. The prep kernel is cut between phase 5 (the
two ``C x C`` MFMAs that produce ``T'`` and ``Aqk``) and phase 6 (the triangular
solve), so neither half holds the other's working set and both fit the 163,840 B
LDS budget at ``C=64``:

.. code-block:: text

    half A  rocke_kda_chunk_prep_tiles   153,344 B   phases 1-5 + Aqk/Kt/T' out
    half B  rocke_kda_chunk_prep_solve    53,504 B   phases 6-7, A out
    (single-kernel prep at C=64          189,184 B   over budget by 25,344 B)

:func:`run_prep` launches both halves in order on one stream, so the parent sees
a single call with the same signature and the same six output tiles as
``kda_chunk_prep.run_prep``; ``kda_chunk_split.run_scan`` consumes them
unchanged.

``torch`` is imported lazily. ``specs_c64`` and ``lds_report`` are pure host-side
spec arithmetic and must stay usable on a box with no ROCm runtime installed --
which is exactly where the LDS budget question gets answered.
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
)
from kernels.gfx950.kda_chunkwise_c64 import (  # noqa: E402
    KdaChunkPrepSolveSpec,
    KdaChunkPrepTilesSpec,
    build_kda_chunk_prep_solve,
    build_kda_chunk_prep_tiles,
    is_valid_prep_solve_spec,
    is_valid_prep_tiles_spec,
    kda_chunk_prep_solve_grid,
    kda_chunk_prep_solve_signature,
    kda_chunk_prep_tiles_grid,
    kda_chunk_prep_tiles_signature,
    split_prep_specs,
)

VARIANT = "split"

# The target configuration for the A/B race. ``chunk=64`` is the point of the
# exercise; the rest is the shape the GDN prefill measurements were taken at.
CHUNK = 64
HEAD_K = HEAD_V = 128
PREP_BLOCK = 256

_LAUNCHER_CACHE: dict = {}


# Scan shapes that are legal at C=64, as ``value_splits -> (block_size,
# scan_atom_m, min_occupancy)``. The scan's partition rule is
# ``head_v / value_splits == num_waves * scan_atom.m``, and its LDS request is
# checked against ``LDS_LIMIT / min_occupancy``. A longer chunk widens every
# staged scan tile, so ``vs=8`` is the only shape that still keeps two
# workgroups resident; the wider-v shapes are legal only at occupancy 1. This
# matters for the A/B: the C=16 and C=32 baselines were measured at
# ``value_splits=1``, so the honest comparison sweeps this knob.
_SCAN_SHAPES = {
    1: (256, 0, 1),   # 125,440 B
    2: (256, 16, 1),  #  98,816 B
    4: (128, 16, 1),  #  85,504 B
    8: (64, 16, 2),   #  78,848 B -- the only one under half the budget
}


def specs_c64(*, with_h0: bool = True, kv_group: int = 2, value_splits: int = 8):
    """``(scan_spec, (tiles_spec, solve_spec))`` for the ``C=64`` split prep.

    The scan spec comes first and the prep pair is derived from it, the same
    direction ``kda_chunk_split.prep_spec_of`` derives in, so the tile layouts
    cannot drift: the scan's staging copies assume exactly the flat per-chunk
    layouts half A and half B write. Raw prep keeps its own 256-thread block, as
    it does at ``C=32``, whatever the scan's block is.
    """
    block_size, scan_atom_m, min_occupancy = _SCAN_SHAPES[value_splits]
    scan = KdaChunkScanSpec(
        head_k=HEAD_K,
        head_v=HEAD_V,
        tile=KdaTileSpec(
            chunk=CHUNK, block_size=block_size, scan_atom_m=scan_atom_m
        ),
        value_splits=value_splits,
        min_occupancy=min_occupancy,
        token_major_io=True,
        has_initial_state=with_h0,
    )
    prep = KdaChunkPrepSpec(
        head_k=scan.head_k,
        head_v=scan.head_v,
        dtype=scan.dtype,
        tile=dataclasses.replace(scan.tile, block_size=PREP_BLOCK),
        raw_inputs=True,
        fuse_qk_l2norm=True,
        fuse_gate=True,
        fuse_beta_sigmoid=True,
        has_dt_bias=True,
        lower_bound=-5.0,
        gate_kind="gdn",
        kv_group=kv_group,
    )
    return scan, split_prep_specs(prep)


def _pair(prep):
    """Accept the ``(tiles, solve)`` pair, or a plain prep spec to split now."""
    if isinstance(prep, tuple):
        return prep
    if isinstance(prep, KdaChunkPrepTilesSpec):
        raise TypeError("pass both halves: (tiles_spec, solve_spec)")
    return split_prep_specs(prep)


def _launcher(spec):
    """Compile-and-cache one half. Keyed by kernel name, like every builder here."""
    from rocke.helpers.compile import compile_kernel
    from rocke.runtime import KernelLauncher

    key = spec.kernel_name()
    if key not in _LAUNCHER_CACHE:
        if isinstance(spec, KdaChunkPrepTilesSpec):
            ok, why = is_valid_prep_tiles_spec(spec)
            build, signature = build_kda_chunk_prep_tiles, kda_chunk_prep_tiles_signature
        else:
            ok, why = is_valid_prep_solve_spec(spec)
            build, signature = build_kda_chunk_prep_solve, kda_chunk_prep_solve_signature
        if not ok:
            raise ValueError(f"unsupported spec {key}: {why}")
        art = compile_kernel(
            build(spec), arch="gfx950", backend="python", capture_ir_text=False
        )
        _LAUNCHER_CACHE[key] = KernelLauncher(
            hsaco=art.hsaco,
            kernel_name=art.kernel_name,
            signature=signature(spec),
        )
    return _LAUNCHER_CACHE[key]


def alloc(nt, prep, device="cuda"):
    """Workspace for ``nt`` chunks: ``kda_chunk_prep.alloc_tiles`` plus ``T'``.

    The six scan-visible tiles keep their existing shapes, layouts and pooling
    exactly -- the scan reads them the same way it always has. ``tp`` is this
    variant's extra: the fp32 ``[NT, C, C + pad_c]`` hand-off half A writes and
    half B reads back. Only columns ``[0, C)`` of each row are ever touched; the
    padded pitch is carried so both sides index with the same arithmetic.
    """
    import torch

    tiles_spec, _ = _pair(prep)
    C, DK = tiles_spec.tile.chunk, tiles_spec.head_k
    shapes = [
        ("a", (nt, C, C)),
        ("gk", (nt, C, DK)),
        ("gq", (nt, C, DK)),
        ("aqk", (nt, C, C)),
        ("kt", (nt, DK, C)),
    ]
    counts = [s[0] * s[1] * s[2] for _, s in shapes]
    pool = torch.empty(sum(counts), dtype=torch.bfloat16, device=device)
    ws, off = {}, 0
    for (name, shape), cnt in zip(shapes, counts):
        ws[name] = pool[off : off + cnt].view(*shape)
        off += cnt
    ws["dec"] = torch.empty(nt, DK, dtype=torch.float32, device=device)
    ws["_pool"] = pool
    pc = C + tiles_spec.tile.pad_c
    ws["tp"] = torch.empty(nt, C, pc, dtype=torch.float32, device=device)
    return ws


def run_prep(
    prep,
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
    """Both halves, back to back on one stream.

    Same signature and same six output tiles as ``kda_chunk_prep.run_prep``. No
    fence between the two launches: they run in FIFO order on the same stream,
    so half B already sees the ``T'`` half A wrote -- the same argument
    ``run_split`` makes for prep -> scan.
    """
    import torch

    tiles_spec, solve_spec = _pair(prep)
    num_tiles = q.shape[0] if not tiles_spec.raw_inputs else batch * heads * nc
    if stream is None:
        stream = torch.cuda.current_stream().cuda_stream

    from rocke.runtime import LaunchConfig

    cfg_a = LaunchConfig(
        grid=kda_chunk_prep_tiles_grid(tiles_spec, num_tiles),
        block=(tiles_spec.tile.block_size, 1, 1),
        stream=stream,
    )
    args_a = {
        "q_ptr": q,
        "k_ptr": k,
        "g_ptr": g,
        "beta_ptr": beta,
        "gk_ptr": ws["gk"],
        "gq_ptr": ws["gq"],
        "aqk_ptr": ws["aqk"],
        "kt_ptr": ws["kt"],
        "dec_ptr": ws["dec"],
        "tp_ptr": ws["tp"],
        "scale": float(scale),
    }
    raw_scalars = {}
    if tiles_spec.raw_inputs:
        if dt_bias is None:
            dt_bias = torch.zeros(
                heads * tiles_spec.head_k, dtype=torch.float32, device=q.device
            )
        raw_scalars = {
            "batch": int(batch),
            "heads": int(heads),
            "tseq": int(tseq),
            "nc": int(nc),
        }
        args_a.update({"a_log_ptr": a_log, "dt_bias_ptr": dt_bias}, **raw_scalars)
    _launcher(tiles_spec)(args_a, config=cfg_a)

    cfg_b = LaunchConfig(
        grid=kda_chunk_prep_solve_grid(solve_spec, num_tiles),
        block=(solve_spec.tile.block_size, 1, 1),
        stream=stream,
    )
    args_b = {"tp_ptr": ws["tp"], "beta_ptr": beta, "a_ptr": ws["a"]}
    if solve_spec.raw_inputs:
        args_b.update(raw_scalars)
    _launcher(solve_spec)(args_b, config=cfg_b)


def lds_report() -> dict:
    """Per-kernel LDS request at ``C=64``, against the gfx950 budget.

    These are the spec formulas; they are checked against the allocations the
    builders actually emit (and against the ``addrspace(3)`` pool in the
    compiled code object) by ``verify_c64_split.py``.
    """
    _, (tiles_spec, solve_spec) = specs_c64()
    single = KdaChunkPrepSpec(
        head_k=tiles_spec.head_k,
        head_v=tiles_spec.head_v,
        dtype=tiles_spec.dtype,
        tile=tiles_spec.tile,
        raw_inputs=True,
        fuse_qk_l2norm=True,
        fuse_gate=True,
        fuse_beta_sigmoid=True,
        has_dt_bias=True,
        gate_kind="gdn",
        kv_group=tiles_spec.kv_group,
    )
    a, b = tiles_spec.lds_bytes(), solve_spec.lds_bytes()
    return {
        tiles_spec.name: a,
        solve_spec.name: b,
        "peak": max(a, b),
        "rocke_kda_chunk_prep": single.lds_bytes(),  # the single kernel, for scale
        "budget": LDS_LIMIT,
    }


def main() -> int:
    """Host-side report: specs validate, LDS fits, both halves emit IR."""
    scan, (tiles_spec, solve_spec) = specs_c64()
    from kernels.gfx950.kda_chunkwise import is_valid_scan_spec

    rows = [
        ("scan", scan, is_valid_scan_spec(scan), scan.lds_bytes()),
        ("prep tiles (A)", tiles_spec, is_valid_prep_tiles_spec(tiles_spec),
         tiles_spec.lds_bytes()),
        ("prep solve (B)", solve_spec, is_valid_prep_solve_spec(solve_spec),
         solve_spec.lds_bytes()),
    ]
    failed = False
    for label, spec, (ok, why), lds in rows:
        failed |= not ok
        print(f"{label:16s} {spec.kernel_name()}")
        print(f"{'':16s}   valid={ok} ({why})  lds={lds:,} B")
    build_kda_chunk_prep_tiles(tiles_spec)
    build_kda_chunk_prep_solve(solve_spec)
    print(f"variant={VARIANT}  lds_report={lds_report()}")
    print("both halves emitted IR without raising")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
