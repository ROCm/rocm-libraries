#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# library/tests/parity/gfx950_kda_chunkwise_emit.py -- Python reference emitter
# for the gfx950 chunkwise KDA & GDN kernel family (prep, fused, scan).
#
# Each index selects a (kind, spec, arch) tuple and runs the shared parity
# driver: LLVM (`ll`), serialized IR (`ir`), verifier diagnostics (`verify`) or
# HIP source identity (`hip-case`). For example, from rocke/:
#   PYTHONPATH=library:platform/python python3 \
#       library/tests/parity/gfx950_kda_chunkwise_emit.py 0 ir
#
# Keep indices stable: the native emitter (gfx950_kda_chunkwise_emit.c) mirrors
# every index.
from __future__ import annotations

from kernels.gfx950.kda_chunkwise import (
    KdaChunkFusedSpec,
    KdaChunkPrepSpec,
    KdaChunkScanSpec,
    KdaTileSpec,
    build_kda_chunk_fused,
    build_kda_chunk_prep,
    build_kda_chunk_scan,
)

_ARCH = "gfx950"

_C16 = KdaTileSpec(
    chunk=16,
    block_size=512,
    pad_cb=16,
    tile_atom_m=16,
    scan_atom_m=16,
)

_CONFIGS = (
    # ---- 0..19: the 20 existing golden cases (test_kda_gfx950_golden.py) ----
    # 0: kda_gfx950/split_c32_prep
    ("prep", KdaChunkPrepSpec(), _ARCH),
    # 1: kda_gfx950/split_c16_prep
    ("prep", KdaChunkPrepSpec(tile=_C16), _ARCH),
    # 2: kda_gfx950/split_c32_prep_raw_fusions
    (
        "prep",
        KdaChunkPrepSpec(
            raw_inputs=True,
            fuse_qk_l2norm=True,
            fuse_gate=True,
            fuse_beta_sigmoid=True,
            has_dt_bias=True,
        ),
        _ARCH,
    ),
    # 3: kda_gfx950/split_c32_prep_gdn
    (
        "prep",
        KdaChunkPrepSpec(
            raw_inputs=True,
            fuse_qk_l2norm=True,
            fuse_gate=True,
            fuse_beta_sigmoid=True,
            has_dt_bias=True,
            gate_kind="gdn",
        ),
        _ARCH,
    ),
    # 4: kda_gfx950/split_c32_prep_gdn_g2
    (
        "prep",
        KdaChunkPrepSpec(
            raw_inputs=True,
            fuse_qk_l2norm=True,
            fuse_gate=True,
            fuse_beta_sigmoid=True,
            has_dt_bias=True,
            gate_kind="gdn",
            kv_group=2,
        ),
        _ARCH,
    ),
    # 5: kda_gfx950/split_c32_scan_sa32
    ("scan", KdaChunkScanSpec(), _ARCH),
    # 6: kda_gfx950/split_c16_scan_sa16
    ("scan", KdaChunkScanSpec(tile=_C16), _ARCH),
    # 7: kda_gfx950/split_c32_scan_h0
    ("scan", KdaChunkScanSpec(has_initial_state=True), _ARCH),
    # 8: kda_gfx950/split_c32_scan_noht
    ("scan", KdaChunkScanSpec(store_final_state=False), _ARCH),
    # 9: kda_gfx950/split_c32_scan_h0_noht
    (
        "scan",
        KdaChunkScanSpec(has_initial_state=True, store_final_state=False),
        _ARCH,
    ),
    # 10: kda_gfx950/split_c32_scan_vs2
    (
        "scan",
        KdaChunkScanSpec(
            tile=KdaTileSpec(block_size=128, scan_atom_m=0),
            value_splits=2,
            token_major_io=True,
        ),
        _ARCH,
    ),
    # 11: kda_gfx950/split_c32_scan_vs4
    (
        "scan",
        KdaChunkScanSpec(
            tile=KdaTileSpec(block_size=64, scan_atom_m=0),
            value_splits=4,
            token_major_io=True,
        ),
        _ARCH,
    ),
    # 12: kda_gfx950/split_c32_scan_vs8
    (
        "scan",
        KdaChunkScanSpec(
            tile=KdaTileSpec(block_size=64, scan_atom_m=16),
            value_splits=8,
            token_major_io=True,
        ),
        _ARCH,
    ),
    # 13: kda_gfx950/fused_c32_sa16
    ("fused", KdaChunkFusedSpec(), _ARCH),
    # 14: kda_gfx950/fused_c32_sa32
    ("fused", KdaChunkFusedSpec(tile=KdaTileSpec()), _ARCH),
    # 15: kda_gfx950/fused_c16_sa16
    ("fused", KdaChunkFusedSpec(tile=_C16), _ARCH),
    # 16: kda_gfx950/fused_c32_h0
    ("fused", KdaChunkFusedSpec(has_initial_state=True), _ARCH),
    # 17: kda_gfx950/fused_c32_noht
    ("fused", KdaChunkFusedSpec(store_final_state=False), _ARCH),
    # 18: kda_gfx950/fused_c32_h0_noht
    (
        "fused",
        KdaChunkFusedSpec(has_initial_state=True, store_final_state=False),
        _ARCH,
    ),
    # 19: kda_gfx950/fused_c32_overlay
    (
        "fused",
        KdaChunkFusedSpec(
            tile=KdaTileSpec(),
            prefetch_inputs=False,
            overlay_lds=True,
        ),
        _ARCH,
    ),
    # ---- 20..25: additional valid modes covering remaining knobs & paths ----
    # 20: raw KDA prep with fuse_gate only, no dt_bias, non-default lower_bound
    (
        "prep",
        KdaChunkPrepSpec(
            raw_inputs=True,
            fuse_gate=True,
            lower_bound=-3.5,
        ),
        _ARCH,
    ),
    # 21: raw KDA prep with fuse_qk_l2norm + fuse_beta_sigmoid (no fuse_gate)
    (
        "prep",
        KdaChunkPrepSpec(
            raw_inputs=True,
            fuse_qk_l2norm=True,
            fuse_beta_sigmoid=True,
        ),
        _ARCH,
    ),
    # 22: raw GDN prep without dt_bias and kv_group=4
    (
        "prep",
        KdaChunkPrepSpec(
            raw_inputs=True,
            fuse_qk_l2norm=True,
            fuse_gate=True,
            fuse_beta_sigmoid=True,
            has_dt_bias=False,
            gate_kind="gdn",
            kv_group=4,
        ),
        _ARCH,
    ),
    # 23: prep with single-block solve (solve_block=32), NG=4 cumsum, custom pads & wpe
    (
        "prep",
        KdaChunkPrepSpec(
            tile=KdaTileSpec(
                block_size=512,
                pad_dk=16,
                pad_c=8,
                pad_cb=16,
                tile_atom_m=16,
                solve_block=32,
                waves_per_eu=2,
            ),
        ),
        _ARCH,
    ),
    # 24: fused 512-thread overlay + h0 + noht + wpe (exercises overlay + v_lds + 512 overlap)
    (
        "fused",
        KdaChunkFusedSpec(
            has_initial_state=True,
            store_final_state=False,
            prefetch_inputs=False,
            overlay_lds=True,
            tile=KdaTileSpec(
                block_size=512,
                pad_dk=8,
                pad_cb=8,
                tile_atom_m=16,
                scan_atom_m=16,
                solve_block=16,
                waves_per_eu=2,
            ),
        ),
        _ARCH,
    ),
    # 25: scan with min_occupancy=1, custom pads, waves_per_eu, token_major_io + vs=1
    (
        "scan",
        KdaChunkScanSpec(
            tile=KdaTileSpec(
                pad_dk=16,
                pad_cb=16,
                waves_per_eu=2,
            ),
            min_occupancy=1,
            token_major_io=True,
        ),
        _ARCH,
    ),
    # ---- 26..54: invalid prep specs (every reachable is_valid_spec path) ----
    # 26: wrong arch
    ("prep", KdaChunkPrepSpec(), "gfx942"),
    # 27: unsupported dtype
    ("prep", KdaChunkPrepSpec(dtype="fp16"), _ARCH),
    # 28: invalid gate_kind
    ("prep", KdaChunkPrepSpec(gate_kind="banana"), _ARCH),
    # 29: gdn missing raw_inputs
    ("prep", KdaChunkPrepSpec(gate_kind="gdn"), _ARCH),
    # 30: gdn missing fuse_gate
    (
        "prep",
        KdaChunkPrepSpec(raw_inputs=True, fuse_qk_l2norm=True, gate_kind="gdn"),
        _ARCH,
    ),
    # 31: gdn missing fuse_qk_l2norm
    (
        "prep",
        KdaChunkPrepSpec(
            raw_inputs=True, fuse_gate=True, fuse_beta_sigmoid=True, gate_kind="gdn"
        ),
        _ARCH,
    ),
    # 32: gdn missing fuse_beta_sigmoid
    (
        "prep",
        KdaChunkPrepSpec(
            raw_inputs=True, fuse_gate=True, fuse_qk_l2norm=True, gate_kind="gdn"
        ),
        _ARCH,
    ),
    # 33: kv_group < 1
    ("prep", KdaChunkPrepSpec(kv_group=0), _ARCH),
    # 34: kv_group not a power of two
    (
        "prep",
        KdaChunkPrepSpec(
            raw_inputs=True,
            fuse_qk_l2norm=True,
            fuse_gate=True,
            fuse_beta_sigmoid=True,
            gate_kind="gdn",
            kv_group=3,
        ),
        _ARCH,
    ),
    # 35: kv_group > 1 with gate_kind="kda"
    ("prep", KdaChunkPrepSpec(kv_group=2), _ARCH),
    # 36: has_dt_bias without fuse_gate
    ("prep", KdaChunkPrepSpec(raw_inputs=True, has_dt_bias=True), _ARCH),
    # 37: fusion flag without raw_inputs
    ("prep", KdaChunkPrepSpec(fuse_gate=True), _ARCH),
    # 38: fuse_qk_l2norm with head_k != 128
    (
        "prep",
        KdaChunkPrepSpec(head_k=64, raw_inputs=True, fuse_qk_l2norm=True),
        _ARCH,
    ),
    # 39: raw_inputs with no fusion flags
    ("prep", KdaChunkPrepSpec(raw_inputs=True), _ARCH),
    # 40: unsupported tile_atom_m
    ("prep", KdaChunkPrepSpec(tile=KdaTileSpec(tile_atom_m=24)), _ARCH),
    # 41: unsupported chunk size
    ("prep", KdaChunkPrepSpec(tile=KdaTileSpec(chunk=64)), _ARCH),
    # 42: tile atom does not divide chunk
    ("prep", KdaChunkPrepSpec(tile=KdaTileSpec(chunk=16, tile_atom_m=32)), _ARCH),
    # 43: waves not a multiple of C x C panels
    (
        "prep",
        KdaChunkPrepSpec(
            head_k=64,
            tile=KdaTileSpec(chunk=32, tile_atom_m=16, block_size=128),
        ),
        _ARCH,
    ),
    # 44: head_k not a multiple of MFMA K
    ("prep", KdaChunkPrepSpec(head_k=24), _ARCH),
    # 45: chunk + pad_cb < solve_atom.k
    (
        "prep",
        KdaChunkPrepSpec(
            tile=KdaTileSpec(chunk=16, block_size=512, pad_cb=8, tile_atom_m=16)
        ),
        _ARCH,
    ),
    # 46: block_size < 2 * head_k
    ("prep", KdaChunkPrepSpec(tile=KdaTileSpec(block_size=128)), _ARCH),
    # 47: chunk not divisible by cumsum n_groups
    (
        "prep",
        KdaChunkPrepSpec(head_k=64, tile=KdaTileSpec(block_size=384)),
        _ARCH,
    ),
    # 48: cumsum group height not divisible by n_groups
    (
        "prep",
        KdaChunkPrepSpec(head_k=32, tile=KdaTileSpec(block_size=256)),
        _ARCH,
    ),
    # 49: solve_block not a multiple of 8
    ("prep", KdaChunkPrepSpec(tile=KdaTileSpec(solve_block=4)), _ARCH),
    # 50: solve_block does not divide chunk
    ("prep", KdaChunkPrepSpec(tile=KdaTileSpec(solve_block=12)), _ARCH),
    # 51: block_size not a wave multiple
    (
        "prep",
        KdaChunkPrepSpec(head_k=16, tile=KdaTileSpec(block_size=32)),
        _ARCH,
    ),
    # 52: pad_dk not a multiple of 8
    ("prep", KdaChunkPrepSpec(tile=KdaTileSpec(pad_dk=4)), _ARCH),
    # 53: pad_c not a multiple of 4
    ("prep", KdaChunkPrepSpec(tile=KdaTileSpec(pad_c=2)), _ARCH),
    # 54: chunk + pad_cb not a multiple of 8
    ("prep", KdaChunkPrepSpec(tile=KdaTileSpec(pad_cb=4)), _ARCH),
    # 55: prep LDS exceeds 160 KiB budget
    (
        "prep",
        KdaChunkPrepSpec(head_k=512, tile=KdaTileSpec(block_size=1024)),
        _ARCH,
    ),
    # ---- 56..63: invalid fused specs (is_valid_fused_spec + _check_scan_partition) ----
    # 56: wrong arch
    ("fused", KdaChunkFusedSpec(), "gfx942"),
    # 57: overlay_lds with prefetch_inputs=True
    ("fused", KdaChunkFusedSpec(tile=KdaTileSpec(), overlay_lds=True), _ARCH),
    # 58: overlay_lds with chunk != 32
    (
        "fused",
        KdaChunkFusedSpec(tile=_C16, prefetch_inputs=False, overlay_lds=True),
        _ARCH,
    ),
    # 59: head_v != scan_atom.m * waves
    ("fused", KdaChunkFusedSpec(head_v=64), _ARCH),
    # 60: head_k not a multiple of scan_atom.n (in _check_scan_partition)
    (
        "scan",
        KdaChunkScanSpec(
            head_k=48,
            head_v=128,
            tile=KdaTileSpec(chunk=32, tile_atom_m=32, scan_atom_m=32, block_size=256),
        ),
        _ARCH,
    ),
    # 61: scan_atom.m does not divide chunk
    (
        "fused",
        KdaChunkFusedSpec(
            head_v=128,
            tile=KdaTileSpec(
                chunk=16, block_size=256, pad_cb=16, tile_atom_m=16, scan_atom_m=32
            ),
        ),
        _ARCH,
    ),
    # 62: fused LDS exceeds 160 KiB budget
    (
        "fused",
        KdaChunkFusedSpec(
            head_k=256,
            head_v=256,
            tile=KdaTileSpec(
                block_size=512,
                pad_dk=16,
                pad_cb=16,
                tile_atom_m=32,
                scan_atom_m=32,
            ),
            prefetch_inputs=False,
            overlay_lds=False,
        ),
        _ARCH,
    ),
    # 63: invalid scan_atom_m (raises ValueError in _scan_atom)
    ("fused", KdaChunkFusedSpec(tile=KdaTileSpec(scan_atom_m=24)), _ARCH),
    # ---- 64..76: invalid scan specs (every reachable is_valid_scan_spec path) ----
    # 64: wrong arch
    ("scan", KdaChunkScanSpec(), "gfx942"),
    # 65: unsupported dtype
    ("scan", KdaChunkScanSpec(dtype="f32"), _ARCH),
    # 66: unsupported value_splits
    ("scan", KdaChunkScanSpec(value_splits=3), _ARCH),
    # 67: head_v not divisible by value_splits
    ("scan", KdaChunkScanSpec(head_v=100, value_splits=8), _ARCH),
    # 68: v slice not divisible by scan_atom.n
    (
        "scan",
        KdaChunkScanSpec(
            head_v=16,
            tile=KdaTileSpec(block_size=64, scan_atom_m=32),
        ),
        _ARCH,
    ),
    # 69: v slice != waves * scan_atom.m
    ("scan", KdaChunkScanSpec(head_v=64), _ARCH),
    # 70: padded head_k pitch not a multiple of 8
    ("scan", KdaChunkScanSpec(tile=KdaTileSpec(pad_dk=4)), _ARCH),
    # 71: padded chunk pitch not a multiple of 8
    ("scan", KdaChunkScanSpec(tile=KdaTileSpec(pad_cb=4)), _ARCH),
    # 72: staging tile slots not a multiple of block_size
    ("scan", KdaChunkScanSpec(head_k=96), _ARCH),
    # 73: dec tile exceeds 4 * block_size
    ("scan", KdaChunkScanSpec(head_k=2048), _ARCH),
    # 74: LDS exceeds budget for min_occupancy=3
    ("scan", KdaChunkScanSpec(min_occupancy=3), _ARCH),
    # 75: non-positive min_occupancy (0)
    ("scan", KdaChunkScanSpec(min_occupancy=0), _ARCH),
    # 76: negative min_occupancy (-1)
    ("scan", KdaChunkScanSpec(min_occupancy=-1), _ARCH),
    # 77: overlay_lds scan-only tiles exceed tile-only region (_fused_lds_layout ValueError)
    (
        "fused",
        KdaChunkFusedSpec(
            prefetch_inputs=False,
            overlay_lds=True,
            tile=KdaTileSpec(
                block_size=512,
                pad_dk=16,
                pad_cb=16,
                tile_atom_m=16,
                scan_atom_m=16,
            ),
        ),
        _ARCH,
    ),
    # ---- 78..81: additional valid parity reach (custom name, head_k=64, single fusion, no-prefetch/no-overlay) ----
    # 78: prep with custom kernel name
    ("prep", KdaChunkPrepSpec(name="custom_kda_prep"), _ARCH),
    # 79: prep with valid non-D128 geometry (head_k=64)
    ("prep", KdaChunkPrepSpec(head_k=64), _ARCH),
    # 80: raw prep with single-fusion-only (fuse_qk_l2norm=True alone)
    ("prep", KdaChunkPrepSpec(raw_inputs=True, fuse_qk_l2norm=True), _ARCH),
    # 81: fused with prefetch_inputs=False and overlay_lds=False
    (
        "fused",
        KdaChunkFusedSpec(prefetch_inputs=False, overlay_lds=False),
        _ARCH,
    ),
    # ---- 82..85: non-positive head_k refused identically by both engines ----
    # 82: prep with head_k=0 (block_size % head_k would divide by zero)
    ("prep", KdaChunkPrepSpec(head_k=0), _ARCH),
    # 83: prep with negative head_k
    ("prep", KdaChunkPrepSpec(head_k=-8), _ARCH),
    # 84: scan with head_k=0
    ("scan", KdaChunkScanSpec(head_k=0), _ARCH),
    # 85: fused with head_k=0 (refused through its prep validator)
    ("fused", KdaChunkFusedSpec(head_k=0), _ARCH),
    # ---- 86..88: non-positive head_v refused identically by the fused and scan validators ----
    # 86: fused head_v == 0 (must equal scan atom.m * waves)
    ("fused", KdaChunkFusedSpec(head_v=0), _ARCH),
    # 87: scan head_v == 0 (the v slice must equal waves * scan atom m)
    ("scan", KdaChunkScanSpec(head_v=0), _ARCH),
    # 88: scan head_v < 0
    ("scan", KdaChunkScanSpec(head_v=-16), _ARCH),
    # ---- 89..91: zero or negative waves, which satisfy the v-slice == atom.m * waves equality ----
    # 89: scan head_v == 0 with block_size == 0 (zero waves; the equality holds)
    ("scan", KdaChunkScanSpec(head_v=0, tile=KdaTileSpec(block_size=0)), _ARCH),
    # 90: scan head_v == 0 with a sub-wavefront block_size (zero waves; the equality holds)
    ("scan", KdaChunkScanSpec(head_v=0, tile=KdaTileSpec(block_size=32)), _ARCH),
    # 91: scan default head_v with block_size == 0 (the equality refuses it as before)
    ("scan", KdaChunkScanSpec(tile=KdaTileSpec(block_size=0)), _ARCH),
    # 92: scan head_v < 0 with block_size < 0: negative waves pass the v-slice equality
    # and reach the n_slot % block_size slot check, where floor-mod signs decide the refusal
    ("scan", KdaChunkScanSpec(head_v=-128, tile=KdaTileSpec(block_size=-256)), _ARCH),
    # ---- 93..99: refusals (single-wave prep, solve_block == 0, lower_bound) ----
    # 93: single-wave prep block (no helper waves to overlap Kt with the solve)
    (
        "prep",
        KdaChunkPrepSpec(
            head_k=32,
            tile=KdaTileSpec(chunk=32, tile_atom_m=32, block_size=64, solve_block=16),
        ),
        _ARCH,
    ),
    # 94: prep solve_block == 0 (chunk % solve_block would divide by zero)
    ("prep", KdaChunkPrepSpec(tile=KdaTileSpec(solve_block=0)), _ARCH),
    # 95: fused solve_block == 0 (refused through the shared prep geometry check)
    (
        "fused",
        KdaChunkFusedSpec(
            tile=KdaTileSpec(
                block_size=512,
                pad_dk=16,
                pad_cb=16,
                tile_atom_m=16,
                scan_atom_m=16,
                solve_block=0,
            )
        ),
        _ARCH,
    ),
    # 96..99: the fused KDA gate needs a finite negative lower_bound
    ("prep", KdaChunkPrepSpec(raw_inputs=True, fuse_gate=True, lower_bound=0.0), _ARCH),
    ("prep", KdaChunkPrepSpec(raw_inputs=True, fuse_gate=True, lower_bound=1.5), _ARCH),
    (
        "prep",
        KdaChunkPrepSpec(raw_inputs=True, fuse_gate=True, lower_bound=float("-inf")),
        _ARCH,
    ),
    (
        "prep",
        KdaChunkPrepSpec(raw_inputs=True, fuse_gate=True, lower_bound=float("nan")),
        _ARCH,
    ),
    # ---- 100..107: valid configs ----
    # 100: single-wave fused block (the fused kernel does not overlap Kt below 512)
    (
        "fused",
        KdaChunkFusedSpec(
            head_k=16,
            head_v=16,
            tile=KdaTileSpec(
                chunk=32, block_size=64, tile_atom_m=32, solve_block=8, scan_atom_m=16
            ),
        ),
        _ARCH,
    ),
    # 101..107: the raw-prep fusion combinations not covered above
    ("prep", KdaChunkPrepSpec(raw_inputs=True, fuse_beta_sigmoid=True), _ARCH),
    (
        "prep",
        KdaChunkPrepSpec(raw_inputs=True, fuse_gate=True, has_dt_bias=True),
        _ARCH,
    ),
    (
        "prep",
        KdaChunkPrepSpec(raw_inputs=True, fuse_qk_l2norm=True, fuse_gate=True),
        _ARCH,
    ),
    (
        "prep",
        KdaChunkPrepSpec(
            raw_inputs=True, fuse_qk_l2norm=True, fuse_gate=True, has_dt_bias=True
        ),
        _ARCH,
    ),
    (
        "prep",
        KdaChunkPrepSpec(raw_inputs=True, fuse_gate=True, fuse_beta_sigmoid=True),
        _ARCH,
    ),
    (
        "prep",
        KdaChunkPrepSpec(
            raw_inputs=True, fuse_gate=True, fuse_beta_sigmoid=True, has_dt_bias=True
        ),
        _ARCH,
    ),
    (
        "prep",
        KdaChunkPrepSpec(
            raw_inputs=True,
            fuse_qk_l2norm=True,
            fuse_gate=True,
            fuse_beta_sigmoid=True,
        ),
        _ARCH,
    ),
    # Config 108: non-negative decimal lower_bound refusal (pins shortest float repr).
    (
        "prep",
        KdaChunkPrepSpec(raw_inputs=True, fuse_gate=True, lower_bound=0.1),
        _ARCH,
    ),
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
            f"usage: gfx950_kda_chunkwise_emit.py "
            f"<config_index 0..{len(_CONFIGS) - 1}> [ll|ir|verify|hip-case]\n"
        ),
        arch=_ARCH,
    )


if __name__ == "__main__":
    raise SystemExit(main())
