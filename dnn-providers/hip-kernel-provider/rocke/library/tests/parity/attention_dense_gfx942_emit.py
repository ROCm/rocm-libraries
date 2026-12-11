#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# Python reference for the gfx942 dense attention builder. Each index selects
# a spec and runs the shared parity driver: LLVM (`ll`), serialized IR (`ir`),
# verifier diagnostics (`verify`) or HIP source identity (`hip-case`).
# For example, from rocke/:
#   PYTHONPATH=library:platform/python python3 library/tests/parity/attention_dense_gfx942_emit.py 0 ir
#
# Keep indices stable: attention_dense_gfx942_emit.c supplies the exact same
# spec at each index.
from kernels.gfx942.attention_dense import (
    Gfx942AttentionDenseSpec,
    build_attention_dense,
)

# Shared base problem: GQA-4, D128, bf16, top-left causal, tile-aligned lengths.
_BASE = dict(
    batch=1,
    seqlen_q=512,
    seqlen_kv=512,
    num_query_heads=16,
    num_kv_heads=4,
    head_size=128,
    dtype="bf16",
    causal=True,
    block_n=64,
)
_PERSIST = dict(persistent=True, num_persistent=304)
_EMPTY_WINDOW = dict(seqlen_q=256, seqlen_kv=64, sliding_window=64)
_PAGED = dict(
    paged=True,
    block_size=16,
    num_kv_blocks=64,
    sliding_window=256,
)
_BIAS = dict(use_additive_bias=True)
_KDB = dict(**_PERSIST, lds_num_buffers=2)
_VPF = dict(**_PERSIST, v_reg_prefetch=True)
_KDBVPF = dict(**_PERSIST, lds_num_buffers=2, v_reg_prefetch=True)

_CONFIGS = (
    # --- 0..11: default grid: dtype x head_size x causal/full x kpad x tile ---
    dict(),  # 0: default D128 bf16 causal (CFVST, exp2, strided)
    dict(dtype="fp16"),  # 1: D128 fp16 causal (exp2_fast)
    dict(causal=False),  # 2: D128 bf16 full (LDS_ROW_VGPR path)
    dict(dtype="fp16", causal=False),  # 3: D128 fp16 full
    dict(head_size=64, lds_k_group_pad=0),  # 4: D64 bf16 causal unpadded
    dict(head_size=64, dtype="fp16", lds_k_group_pad=0),  # 5: D64 fp16 causal unpadded
    dict(head_size=64, causal=False, lds_k_group_pad=0),  # 6: D64 bf16 full unpadded
    dict(
        head_size=64, dtype="fp16", causal=False, lds_k_group_pad=0
    ),  # 7: D64 fp16 full unpadded
    dict(head_size=64, waves_per_eu=4),  # 8: D64 bf16 shipped (kpad=8, wpe=4)
    dict(head_size=64, dtype="fp16"),  # 9: D64 fp16 shipped (kpad=8, wpe=2)
    dict(head_size=64, block_n=128, lds_k_group_pad=0),  # 10: D64 bf16 BN128 unpadded
    dict(head_size=64, block_n=128, waves_per_eu=4),  # 11: D64 bf16 BN128 kpad=8
    # --- 12..18: tile sizes, nonpersist decodes, bottom-right, dsplit, kvs ---
    dict(block_m=128),  # 12: BM128 D128
    dict(block_m=128, block_n=32),  # 13: BM128 BN32 D128 (derived v_row_pad=32)
    dict(block_m=64, block_n=64, head_size=64, waves_per_eu=4),  # 14: BM64 D64
    dict(nonpersist_decode="qb_minor"),  # 15: explicit qb_minor
    dict(nonpersist_decode="bt_hkv_minor"),  # 16: explicit bt_hkv_minor
    dict(nonpersist_decode="hq_minor_swz"),  # 17: hq_minor_swz
    dict(causal_diag_split=True),  # 18: top-left causal diag split
    # --- 19..24: bottom-right and KV-segment split ---
    dict(causal_bottom_right=True),  # 19: bottom-right causal
    dict(causal_bottom_right=True, causal_diag_split=True),  # 20: BR + dsplit
    dict(
        causal_bottom_right=True, causal_diag_split=True, kv_segments=4
    ),  # 21: BR + dsplit + kvs4
    dict(
        causal_bottom_right=True, causal_diag_split=True, head_size=64
    ),  # 22: BR + dsplit D64
    dict(kv_segments=2),  # 23: top-left kvs2
    dict(kv_segments=2, causal_diag_split=True),  # 24: top-left kvs2 + dsplit
    # --- 25..34: persistent grid & decodes ---
    dict(**_PERSIST),  # 25: persistent D128 bf16 auto (bt_hkv_minor)
    dict(dtype="fp16", **_PERSIST),  # 26: persistent D128 fp16
    dict(causal=False, **_PERSIST),  # 27: persistent D128 bf16 full
    dict(head_size=64, lds_k_group_pad=0, **_PERSIST),  # 28: persistent D64 unpadded
    dict(head_size=64, waves_per_eu=4, **_PERSIST),  # 29: persistent D64 kpad=8 wpe=4
    dict(persist_decode="qb_major", **_PERSIST),  # 30: persistent qb_major
    dict(
        persist_decode="hkv_major", dtype="fp16", **_PERSIST
    ),  # 31: persistent hkv_major fp16
    dict(persist_decode="hq_minor_swz", **_PERSIST),  # 32: persistent hq_minor_swz
    dict(interleave=True, **_PERSIST),  # 33: persistent interleave
    dict(causal_bottom_right=True, **_PERSIST),  # 34: persistent bottom-right
    # --- 35..45: sliding window, wave skip, empty window, sinks ---
    dict(sliding_window=128),  # 35: narrow window (SWt < n_per)
    dict(sliding_window=256),  # 36: 3-phase window (SWt == n_per)
    dict(sliding_window=128, window_wave_skip=True),  # 37: narrow window + wave skip
    dict(sliding_window=256, window_wave_skip=True),  # 38: 3-phase window + wave skip
    dict(sliding_window=128, head_size=64, waves_per_eu=4),  # 39: D64 SWA
    dict(sliding_window=128, **_PERSIST),  # 40: persistent SWA narrow
    dict(sliding_window=256, **_PERSIST),  # 41: persistent SWA 3-phase
    dict(
        sliding_window=128, window_wave_skip=True, **_PERSIST
    ),  # 42: persistent SWA + wskip
    dict(**_EMPTY_WINDOW),  # 43: keyless rows, no LSE
    dict(**_EMPTY_WINDOW, **_PERSIST),  # 44: persistent keyless rows, no LSE
    dict(use_sinks=True),  # 45: sinks ordinary
    # --- 46..54: sinks + LSE combinations ---
    dict(use_sinks=True, head_size=64, waves_per_eu=4),  # 46: sinks D64
    dict(use_sinks=True, sliding_window=128),  # 47: sinks + SWA
    dict(use_sinks=True, sliding_window=128, **_PERSIST),  # 48: persistent sinks + SWA
    dict(use_sinks=True, **_PERSIST),  # 49: persistent sinks
    dict(emit_lse=True),  # 50: LSE ordinary
    dict(emit_lse=True, **_PERSIST),  # 51: LSE persistent
    dict(emit_lse=True, **_EMPTY_WINDOW),  # 52: LSE empty window
    dict(emit_lse=True, **_EMPTY_WINDOW, **_PERSIST),  # 53: LSE persistent empty window
    dict(
        emit_lse=True, use_sinks=True, **_EMPTY_WINDOW, **_PERSIST
    ),  # 54: LSE + sinks empty window
    # --- 55..60: paged KV (all 6 harness variants) ---
    dict(_PAGED, dtype="fp16"),  # 55: paged SWA fp16 D128
    dict(_PAGED, dtype="fp16", sliding_window=0),  # 56: paged causal fp16 D128
    dict(_PAGED, dtype="fp16", head_size=64),  # 57: paged SWA fp16 D64
    dict(
        _PAGED, dtype="fp16", sliding_window=0, block_m=128
    ),  # 58: paged causal fp16 BM128
    dict(
        _PAGED, dtype="fp16", block_m=128, block_n=32, window_wave_skip=True
    ),  # 59: paged SWA BM128 BN32 wskip
    dict(
        _PAGED, dtype="bf16", head_size=64, block_m=64, block_size=32
    ),  # 60: paged SWA bf16 D64 BM64
    # --- 61..70: KDB / VPF pipeline matrix ---
    dict(**_KDB),  # 61: KDB bt_hkv_minor
    dict(**_VPF),  # 62: VPF bt_hkv_minor
    dict(**_KDBVPF),  # 63: KDB+VPF bt_hkv_minor
    dict(**_KDB, persist_decode="qb_major"),  # 64: KDB qb_major
    dict(**_VPF, persist_decode="qb_major"),  # 65: VPF qb_major
    dict(**_KDBVPF, persist_decode="qb_major"),  # 66: KDB+VPF qb_major
    dict(**_KDBVPF, emit_lse=True),  # 67: KDB+VPF + LSE
    dict(**_KDB, causal_diag_split=True),  # 68: KDB + dsplit
    dict(**_VPF, causal_diag_split=True),  # 69: VPF + dsplit
    dict(
        **_KDBVPF, lds_row_pad=4, causal_diag_split=True
    ),  # 70: KDB+VPF + pad4 + dsplit
    # --- 71..84: additive bias (x4 + scalar, both grids, LSE, SWA, wskip, sinks, BR, catalog tiles) ---
    dict(**_BIAS),  # 71: bias x4 D128 bf16 causal
    dict(**_BIAS, use_bias_x4=False),  # 72: bias scalar D128 bf16 causal
    dict(**_BIAS, dtype="fp16", causal=False),  # 73: bias x4 D128 fp16 full
    dict(**_BIAS, head_size=64, waves_per_eu=4),  # 74: bias x4 D64 bf16 causal
    dict(**_BIAS, head_size=64, use_bias_x4=False),  # 75: bias scalar D64 bf16 causal
    dict(
        **_BIAS, head_size=64, dtype="fp16", causal=False
    ),  # 76: bias x4 D64 fp16 full
    dict(**_BIAS, **_PERSIST),  # 77: bias persistent D128 bf16 causal
    dict(**_BIAS, use_bias_x4=False, **_PERSIST),  # 78: bias scalar persistent
    dict(
        **_BIAS, dtype="fp16", persist_decode="hkv_major", **_PERSIST
    ),  # 79: bias persistent fp16 hkvmaj
    dict(**_BIAS, emit_lse=True, sliding_window=128),  # 80: bias + LSE + SWA
    dict(
        **_BIAS, sliding_window=128, window_wave_skip=True, dtype="fp16"
    ),  # 81: bias + SWA + wskip
    dict(**_BIAS, emit_lse=True, use_sinks=True),  # 82: bias + LSE + sinks
    dict(
        **_BIAS, causal_bottom_right=True, causal_diag_split=True
    ),  # 83: bias + BR + dsplit
    dict(
        **_BIAS, nonpersist_decode="qb_minor", block_m=256, block_n=32, emit_lse=True
    ),  # 84: shipped bias catalog tile
    # --- 85..97: explicit codegen / scheduling / layout overrides & shipped catalog knobs ---
    dict(iglp=True, iglp_mode=0),  # 85: iglp mode 0
    dict(iglp=True, iglp_mode=1),  # 86: iglp mode 1
    dict(pv_loop_order="k_major"),  # 87: pv k_major (strided issue order)
    dict(
        pv_loop_order="k_major", pv_priority=1
    ),  # 88: pv k_major (block order + prio1)
    dict(o_store_width=1),  # 89: o_store_width=1
    dict(o_store_width=2),  # 90: o_store_width=2
    dict(pv_priority=2),  # 91: pv_priority=2
    dict(pv_sched_fence_mask=0x10),  # 92: pv_sched_fence_mask
    dict(use_cfvst=False),  # 93: D128 naive V (cfvst off)
    dict(use_v_swizzle=False),  # 94: CFVST without XOR swizzle
    dict(v_row_pad=8, use_v_swizzle=False),  # 95: explicit v_row_pad=8 without swizzle
    dict(use_exp2_fast=True),  # 96: explicit exp2_fast=True on default bf16 D128
    dict(use_exp2_fast=False, **_PERSIST),  # 97: explicit exp2_fast=False on persistent
    dict(lds_row_pad=0, **_PERSIST),  # 98: shipped non-default lds_row_pad=0
)


def spec_for_index(idx: int) -> Gfx942AttentionDenseSpec:
    if not 0 <= idx < len(_CONFIGS):
        raise SystemExit(f"unknown config index {idx}")
    return Gfx942AttentionDenseSpec(**{**_BASE, **_CONFIGS[idx]})


def main() -> int:
    from _emit_common import run_emit

    return run_emit(spec_for_index, build_attention_dense, arch="gfx942")


if __name__ == "__main__":
    raise SystemExit(main())
