#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# library/tests/parity/gfx942_kda_chunkwise_emit.py -- Python reference emitter
# for the gfx942 chunkwise KDA kernel family (prep, fused, scan).
#
# Each index selects a (kind, spec, arch) tuple and runs the shared parity
# driver: LLVM (`ll`), serialized IR (`ir`), verifier diagnostics (`verify`) or
# HIP source identity (`hip-case`). For example, from rocke/:
#   PYTHONPATH=library:platform/python python3 \
#       library/tests/parity/gfx942_kda_chunkwise_emit.py 0 ir
#
# Keep indices stable: the native emitter (gfx942_kda_chunkwise_emit.c) will
# mirror every index.
from __future__ import annotations

from kernels.gfx942.kda_chunkwise import (
    KdaChunkFusedSpec,
    KdaChunkPrepSpec,
    KdaChunkScanSpec,
    KdaTileSpec,
    build_kda_chunk_fused,
    build_kda_chunk_prep,
    build_kda_chunk_scan,
)

_ARCH = "gfx942"

_CONFIGS = (
    # ---- 0..4: the five existing golden cases ----
    ("prep", KdaChunkPrepSpec(), _ARCH),  # 0: c16_prep_default
    ("scan", KdaChunkScanSpec(), _ARCH),  # 1: c16_scan_default
    (
        "scan",
        KdaChunkScanSpec(has_initial_state=True),
        _ARCH,
    ),  # 2: c16_scan_initial_state
    ("fused", KdaChunkFusedSpec(), _ARCH),  # 3: c16_fused_prefetch
    (
        "fused",
        KdaChunkFusedSpec(has_initial_state=True),
        _ARCH,
    ),  # 4: c16_fused_initial_state
    # ---- 5..8: additional valid prep configs ----
    # 5: degenerate single-block triangular solve (solve_block == chunk)
    (
        "prep",
        KdaChunkPrepSpec(tile=KdaTileSpec(solve_block=16)),
        _ARCH,
    ),
    # 6: non-default LDS pads + waves_per_eu hint
    (
        "prep",
        KdaChunkPrepSpec(
            tile=KdaTileSpec(pad_dk=16, pad_c=8, pad_cb=16, waves_per_eu=2)
        ),
        _ARCH,
    ),
    # 7: C32 multi-panel (16x16x16 tile atom, 32x32x8 solve atom) with DK=64
    (
        "prep",
        KdaChunkPrepSpec(
            head_k=64,
            tile=KdaTileSpec(chunk=32, tile_atom_m=16, solve_block=8),
        ),
        _ARCH,
    ),
    # 8: C32 single-panel (32x32x8 tile atom) with DK=64
    (
        "prep",
        KdaChunkPrepSpec(
            head_k=64,
            tile=KdaTileSpec(chunk=32, tile_atom_m=32, solve_block=16),
        ),
        _ARCH,
    ),
    # ---- 9..12: additional valid fused configs ----
    # 9: non-prefetch staging + no final state store
    (
        "fused",
        KdaChunkFusedSpec(store_final_state=False, prefetch_inputs=False),
        _ARCH,
    ),
    # 10: h0 + noht + nopf + scan_atom_m=0 fallback + waves_per_eu
    (
        "fused",
        KdaChunkFusedSpec(
            has_initial_state=True,
            store_final_state=False,
            prefetch_inputs=False,
            tile=KdaTileSpec(scan_atom_m=0, waves_per_eu=2),
        ),
        _ARCH,
    ),
    # 11: C32 overlay_lds (_LdsTile / _fused_lds_layout / _init_overlay_lds)
    (
        "fused",
        KdaChunkFusedSpec(
            head_k=64,
            head_v=64,
            tile=KdaTileSpec(chunk=32, tile_atom_m=16, scan_atom_m=16, solve_block=8),
            prefetch_inputs=False,
            overlay_lds=True,
        ),
        _ARCH,
    ),
    # 12: C32 overlay_lds with 32x32x8 tile & scan atoms (DV=128) + h0
    (
        "fused",
        KdaChunkFusedSpec(
            head_k=64,
            head_v=128,
            tile=KdaTileSpec(chunk=32, tile_atom_m=32, scan_atom_m=32, solve_block=16),
            has_initial_state=True,
            prefetch_inputs=False,
            overlay_lds=True,
        ),
        _ARCH,
    ),
    # ---- 13..15: additional valid scan configs ----
    # 13: scan without final state store
    (
        "scan",
        KdaChunkScanSpec(store_final_state=False),
        _ARCH,
    ),
    # 14: scan with h0 + noht + scan_atom_m=0 fallback + waves_per_eu
    (
        "scan",
        KdaChunkScanSpec(
            has_initial_state=True,
            store_final_state=False,
            tile=KdaTileSpec(scan_atom_m=0, waves_per_eu=2),
        ),
        _ARCH,
    ),
    # 15: scan C32 with 32x32x8 scan atom (DK=64, DV=128)
    (
        "scan",
        KdaChunkScanSpec(
            head_k=64,
            head_v=128,
            tile=KdaTileSpec(chunk=32, tile_atom_m=32, scan_atom_m=32),
        ),
        _ARCH,
    ),
    # ---- 16..31: invalid prep specs (every reachable is_valid_spec path) ----
    # 16: wrong arch
    ("prep", KdaChunkPrepSpec(), "gfx950"),
    # 17: unsupported dtype
    ("prep", KdaChunkPrepSpec(dtype="fp16"), _ARCH),
    # 18: unsupported tile_atom_m
    ("prep", KdaChunkPrepSpec(tile=KdaTileSpec(tile_atom_m=24)), _ARCH),
    # 19: unsupported chunk size
    ("prep", KdaChunkPrepSpec(tile=KdaTileSpec(chunk=64)), _ARCH),
    # 20: tile atom does not divide chunk
    ("prep", KdaChunkPrepSpec(tile=KdaTileSpec(chunk=16, tile_atom_m=32)), _ARCH),
    # 21: waves not a multiple of C x C panels
    (
        "prep",
        KdaChunkPrepSpec(
            head_k=64,
            tile=KdaTileSpec(chunk=32, tile_atom_m=16, block_size=128),
        ),
        _ARCH,
    ),
    # 22: head_k not a multiple of MFMA K
    ("prep", KdaChunkPrepSpec(head_k=24), _ARCH),
    # 23: chunk + pad_cb < solve_atom.k
    ("prep", KdaChunkPrepSpec(tile=KdaTileSpec(chunk=16, pad_cb=-8)), _ARCH),
    # 24: block_size < 2 * head_k
    ("prep", KdaChunkPrepSpec(tile=KdaTileSpec(block_size=128)), _ARCH),
    # 25: chunk not divisible by cumsum n_groups
    (
        "prep",
        KdaChunkPrepSpec(head_k=64, tile=KdaTileSpec(block_size=384)),
        _ARCH,
    ),
    # 26: cumsum group height not divisible by n_groups
    (
        "prep",
        KdaChunkPrepSpec(head_k=32, tile=KdaTileSpec(block_size=256)),
        _ARCH,
    ),
    # 27: solve_block not a multiple of 8
    ("prep", KdaChunkPrepSpec(tile=KdaTileSpec(solve_block=4)), _ARCH),
    # 28: solve_block does not divide chunk
    ("prep", KdaChunkPrepSpec(tile=KdaTileSpec(solve_block=12)), _ARCH),
    # 29: block_size not a wave multiple
    (
        "prep",
        KdaChunkPrepSpec(head_k=16, tile=KdaTileSpec(block_size=32)),
        _ARCH,
    ),
    # 30: pad_dk not a multiple of 8
    ("prep", KdaChunkPrepSpec(tile=KdaTileSpec(pad_dk=4)), _ARCH),
    # 31: pad_c not a multiple of 4
    ("prep", KdaChunkPrepSpec(tile=KdaTileSpec(pad_c=2)), _ARCH),
    # 32: chunk + pad_cb not a multiple of 8
    ("prep", KdaChunkPrepSpec(tile=KdaTileSpec(pad_cb=4)), _ARCH),
    # 33: prep LDS exceeds 64 KiB budget
    (
        "prep",
        KdaChunkPrepSpec(
            tile=KdaTileSpec(chunk=32, tile_atom_m=16, scan_atom_m=16)
        ),
        _ARCH,
    ),
    # ---- 34..41: invalid fused specs (is_valid_fused_spec + _check_scan_partition) ----
    # 34: wrong arch
    ("fused", KdaChunkFusedSpec(), "gfx950"),
    # 35: overlay_lds with prefetch_inputs=True
    ("fused", KdaChunkFusedSpec(overlay_lds=True), _ARCH),
    # 36: overlay_lds with chunk != 32
    (
        "fused",
        KdaChunkFusedSpec(overlay_lds=True, prefetch_inputs=False),
        _ARCH,
    ),
    # 37: head_v != scan_atom.m * waves
    ("fused", KdaChunkFusedSpec(head_v=128), _ARCH),
    # 38: head_k not a multiple of scan_atom.n (in _check_scan_partition)
    (
        "scan",
        KdaChunkScanSpec(
            head_k=48,
            head_v=128,
            tile=KdaTileSpec(
                chunk=32, tile_atom_m=16, scan_atom_m=32, block_size=256
            ),
        ),
        _ARCH,
    ),
    # 39: scan_atom.m does not divide chunk
    (
        "fused",
        KdaChunkFusedSpec(
            head_v=128,
            tile=KdaTileSpec(chunk=16, tile_atom_m=16, scan_atom_m=32),
        ),
        _ARCH,
    ),
    # 40: fused LDS exceeds 64 KiB budget (non-overlay C32 DK64)
    (
        "fused",
        KdaChunkFusedSpec(
            head_k=64,
            head_v=64,
            tile=KdaTileSpec(chunk=32, tile_atom_m=16, scan_atom_m=16),
            prefetch_inputs=False,
            overlay_lds=False,
        ),
        _ARCH,
    ),
    # 41: invalid scan_atom_m (raises ValueError in _scan_atom)
    ("fused", KdaChunkFusedSpec(tile=KdaTileSpec(scan_atom_m=24)), _ARCH),
    # ---- 42..49: invalid scan specs (every reachable is_valid_scan_spec path) ----
    # 42: wrong arch
    ("scan", KdaChunkScanSpec(), "gfx950"),
    # 43: unsupported dtype
    ("scan", KdaChunkScanSpec(dtype="f32"), _ARCH),
    # 44: head_v != scan_atom.m * waves
    ("scan", KdaChunkScanSpec(head_v=128), _ARCH),
    # 45: padded head_k pitch not a multiple of 8
    ("scan", KdaChunkScanSpec(tile=KdaTileSpec(pad_dk=4)), _ARCH),
    # 46: padded chunk pitch not a multiple of 8
    ("scan", KdaChunkScanSpec(tile=KdaTileSpec(pad_cb=4)), _ARCH),
    # 47: LDS exceeds budget for min_occupancy=2
    ("scan", KdaChunkScanSpec(min_occupancy=2), _ARCH),
    # 48: non-positive min_occupancy (0)
    ("scan", KdaChunkScanSpec(min_occupancy=0), _ARCH),
    # 49: negative min_occupancy (-1)
    ("scan", KdaChunkScanSpec(min_occupancy=-1), _ARCH),
)


def _spec(idx: int):
    if not 0 <= idx < len(_CONFIGS):
        raise SystemExit(f"unknown config index {idx}")
    kind, spec, arch = _CONFIGS[idx]
    return (kind, spec), arch


def _build(selected, *, arch: str = _ARCH):
    kind, spec = selected
    if kind == "prep":
        return build_kda_chunk_prep(spec, arch=arch)
    if kind == "fused":
        return build_kda_chunk_fused(spec, arch=arch)
    if kind == "scan":
        return build_kda_chunk_scan(spec, arch=arch)
    raise ValueError(f"unknown kda_chunkwise kind {kind!r}")


def main() -> int:
    from _emit_common import run_emit

    return run_emit(
        _spec,
        _build,
        usage=(
            f"usage: gfx942_kda_chunkwise_emit.py "
            f"<config_index 0..{len(_CONFIGS) - 1}> [ll|ir|verify|hip-case]\n"
        ),
        arch=_ARCH,
    )


if __name__ == "__main__":
    raise SystemExit(main())
