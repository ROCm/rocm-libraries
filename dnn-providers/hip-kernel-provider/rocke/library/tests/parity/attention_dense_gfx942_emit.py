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
#
# These rows sweep the lever space, including the dispatcher's chunked-prefill
# kv-split specs (rows 114..121 and 135..138) and every IR body of the gfx942
# library golden (gated without pybind by rocke_library_gfx942_dense_builder_pytest).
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
_ALIBI = dict(use_alibi=True)
_KDB = dict(**_PERSIST, lds_num_buffers=2)
_VPF = dict(**_PERSIST, v_reg_prefetch=True)
_KDBVPF = dict(**_PERSIST, lds_num_buffers=2, v_reg_prefetch=True)
# Dispatcher-chosen chunked-prefill problem: a 256-row chunk over 1024 keys.
_CHUNKED = dict(
    seqlen_q=256,
    seqlen_kv=1024,
    causal_bottom_right=True,
    causal_diag_split=True,
    num_persistent=304,
)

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
    dict(
        nonpersist_decode="bt_hkv_minor"
    ),  # 16: explicit-default bt_hkv_minor parse check (same IR as 0)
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
    # --- 99..113: full golden KDB/VPF + additive-bias parity coverage ---
    dict(**_KDB, persist_decode="bt_hkv_minor", emit_lse=True),  # 99: KDB + LSE
    dict(**_VPF, persist_decode="bt_hkv_minor", emit_lse=True),  # 100: VPF + LSE
    dict(**_BIAS, sliding_window=128),  # 101: bias + SWA128 (no LSE)
    dict(**_BIAS, sliding_window=128, **_PERSIST),  # 102: bias + persistent + SWA128
    dict(
        **_BIAS, sliding_window=128, emit_lse=True, **_PERSIST
    ),  # 103: bias + persistent + LSE + SWA128
    dict(
        **_BIAS,
        dtype="fp16",
        sliding_window=128,
        block_m=128,
        block_n=32,
        window_wave_skip=True,
    ),  # 104: bias + fp16 + BM128/BN32 + SWA128 + wave skip
    dict(
        **_BIAS, seqlen_kv=1024, causal_bottom_right=True, causal_diag_split=True
    ),  # 105: bias + bottom-right + dsplit (Sq != Skv)
    dict(
        **_BIAS, head_size=64, emit_lse=True, use_bias_x4=True, **_PERSIST
    ),  # 106: bias x4 + persistent + LSE + D64
    dict(**_BIAS, head_size=64),  # 107: bias x4 + D64 bf16 causal (wpe=2)
    dict(
        **_BIAS, head_size=64, emit_lse=True, use_bias_x4=False, **_PERSIST
    ),  # 108: bias scalar + persistent + LSE + D64
    dict(
        **_BIAS, block_m=128, block_n=32, nonpersist_decode="bt_hkv_minor"
    ),  # 109: bias geom D128 bf16 causal
    dict(
        **_BIAS,
        block_m=128,
        block_n=32,
        nonpersist_decode="bt_hkv_minor",
        emit_lse=True,
    ),  # 110: bias geom LSE D128 bf16 causal
    dict(
        **_BIAS,
        causal=False,
        dtype="fp16",
        block_m=128,
        block_n=32,
        nonpersist_decode="qb_minor",
    ),  # 111: bias geom D128 fp16 full
    dict(
        **_BIAS,
        head_size=64,
        causal=False,
        block_m=128,
        nonpersist_decode="qb_minor",
    ),  # 112: bias geom D64 bf16 full
    dict(
        **_BIAS,
        head_size=64,
        block_m=128,
        nonpersist_decode="bt_hkv_minor",
        emit_lse=True,
    ),  # 113: bias geom LSE D64 bf16 causal
    # --- 114..125: chunked prefill (Sq != Skv), bottom-right + KV-segment split. ---
    # 114..121 are the eight specs the dispatcher (tuned_base_spec) emits for a
    # bottom-right causal chunk of Sq 256 over Skv 1024, Hq 16 / Hkv 4, on the
    # default 304 CUs: D64/D128 x bf16/fp16 at batch 1 (kv_segments 8) and batch 4
    # (kv_segments 4); batch 8 (kv_segments 2) is rows 135..138. Each is the
    # non-persistent grid at the default 256-row tile with the diagonal split and
    # num_persistent left at the dispatcher's 304, plus the D64 bf16 waves_per_eu
    # bump. Every other field is the dispatcher's default.
    dict(**_CHUNKED, kv_segments=8),  # 114: dispatch kvs8 D128 bf16
    dict(**_CHUNKED, kv_segments=8, dtype="fp16"),  # 115: dispatch kvs8 D128 fp16
    dict(
        **_CHUNKED, kv_segments=8, head_size=64, waves_per_eu=4
    ),  # 116: dispatch kvs8 D64 bf16
    dict(
        **_CHUNKED, kv_segments=8, head_size=64, dtype="fp16"
    ),  # 117: dispatch kvs8 D64 fp16
    dict(**_CHUNKED, kv_segments=4, batch=4),  # 118: dispatch kvs4 D128 bf16
    dict(
        **_CHUNKED, kv_segments=4, batch=4, dtype="fp16"
    ),  # 119: dispatch kvs4 D128 fp16
    dict(
        **_CHUNKED, kv_segments=4, batch=4, head_size=64, waves_per_eu=4
    ),  # 120: dispatch kvs4 D64 bf16
    dict(
        **_CHUNKED, kv_segments=4, batch=4, head_size=64, dtype="fp16"
    ),  # 121: dispatch kvs4 D64 fp16
    dict(seqlen_kv=1024, causal_bottom_right=True),  # 122: BR Sq<Skv (golden br_d128)
    dict(
        seqlen_kv=2048,
        block_m=128,
        causal_bottom_right=True,
        causal_diag_split=True,
        kv_segments=4,
    ),  # 123: BR + dsplit + kvs4 BM128 Skv2048 (golden br_dsplit_kvs4_d128_bf16)
    dict(
        seqlen_kv=1024,
        head_size=64,
        causal_bottom_right=True,
        causal_diag_split=True,
    ),  # 124: BR + dsplit D64 Sq<Skv (golden br_dsplit_d64_bf16)
    dict(
        seqlen_kv=1024, causal_bottom_right=True, **_PERSIST
    ),  # 125: persistent BR Sq<Skv (golden br_persist_d128)
    dict(
        lazy_rescale=False
    ),  # 126: kernel-name token only (lazyrs); body matches row 0 on gfx942
    dict(
        lazy_rescale=False, **_PERSIST
    ),  # 127: kernel-name token only (lazyrs); body matches row 25 on gfx942
    dict(
        nonpersist_decode="hq_minor_swz", chiplet_num_xcds=4
    ),  # 128: ordinary hq_minor_swz grid, 4 XCDs
    dict(
        nonpersist_decode="hq_minor_swz", chiplet_num_xcds=1
    ),  # 129: ordinary hq_minor_swz grid, 1 XCD
    dict(
        persist_decode="hq_minor_swz", chiplet_num_xcds=4, **_PERSIST
    ),  # 130: persistent hq_minor_swz grid, 4 XCDs
    dict(
        persist_decode="hq_minor_swz", chiplet_num_xcds=1, **_PERSIST
    ),  # 131: persistent hq_minor_swz grid, 1 XCD
    dict(
        batch=32, seqlen_q=4096, seqlen_kv=4096, num_kv_heads=16, chiplet_num_xcds=4
    ),  # 132: auto nonpersist decode resolves to hq_minor_swz (MHA, nqb 16, 8192 units)
    # --- 133..134: tile extremes ---
    dict(block_m=512),  # 133: BM512 (16 waves) D128 bf16
    dict(
        head_size=64, block_n=256, block_m=256, lds_k_group_pad=0
    ),  # 134: D64 BN256 BM256 unpadded, K+V LDS fills the 65536 B capacity exactly
    # --- 135..138: the dispatcher's batch-8 kv-split specs (kvs2); the same as
    # 118..121 except batch 8 and kv_segments 2 ---
    dict(**_CHUNKED, kv_segments=2, batch=8),  # 135: dispatch kvs2 D128 bf16
    dict(
        **_CHUNKED, kv_segments=2, batch=8, dtype="fp16"
    ),  # 136: dispatch kvs2 D128 fp16
    dict(
        **_CHUNKED, kv_segments=2, batch=8, head_size=64, waves_per_eu=4
    ),  # 137: dispatch kvs2 D64 bf16
    dict(
        **_CHUNKED, kv_segments=2, batch=8, head_size=64, dtype="fp16"
    ),  # 138: dispatch kvs2 D64 fp16
    # --- 139..146: iglp / k_major crossed with the grids and features they support ---
    dict(**_KDB, iglp=True, iglp_mode=0),  # 139: iglp mode 0 + KDB
    dict(**_VPF, iglp=True, iglp_mode=1),  # 140: iglp mode 1 + VPF
    dict(**_KDBVPF, iglp=True, iglp_mode=1),  # 141: iglp mode 1 + KDB+VPF
    dict(iglp=True, iglp_mode=0, **_PERSIST),  # 142: iglp mode 0 + persistent
    dict(iglp=True, iglp_mode=0, **_BIAS),  # 143: iglp mode 0 + bias
    dict(
        iglp=True, iglp_mode=1, head_size=64, waves_per_eu=4
    ),  # 144: iglp mode 1 + D64
    dict(
        pv_loop_order="k_major", head_size=64, waves_per_eu=4, **_PERSIST
    ),  # 145: k_major + persistent D64
    dict(pv_loop_order="k_major", **_BIAS),  # 146: k_major + bias
    # --- 147..151: o_store_width (bf16 only) with LSE / bias, and paged + LSE ---
    dict(o_store_width=1, emit_lse=True),  # 147: o_store_width=1 + LSE
    dict(o_store_width=2, emit_lse=True),  # 148: o_store_width=2 + LSE
    dict(o_store_width=1, **_BIAS),  # 149: o_store_width=1 + bias
    dict(o_store_width=2, **_BIAS),  # 150: o_store_width=2 + bias
    dict(_PAGED, dtype="fp16", emit_lse=True),  # 151: paged SWA fp16 D128 + LSE
    # --- 152..169: remaining library golden specs not already IR-identical to 0..151 ---
    dict(
        head_size=64, block_m=128, waves_per_eu=4, num_persistent=304
    ),  # 152: golden dispatch_d64_bf16_causal
    dict(
        head_size=64, dtype="fp16", block_m=128, num_persistent=304
    ),  # 153: golden dispatch_d64_fp16_causal
    dict(head_size=64, block_n=128),  # 154: golden default_d64_bf16_bn128
    dict(
        head_size=64, dtype="fp16", persist_decode="qb_major", **_PERSIST
    ),  # 155: golden persist_d64_fp16_qbmaj
    dict(
        head_size=64, persist_decode="hkv_major", **_PERSIST
    ),  # 156: golden persist_d64_bf16_hkvmaj
    dict(dtype="fp16", sliding_window=256),  # 157: golden swa_d128_fp16_w256
    dict(
        sliding_window=128,
        block_m=128,
        block_n=32,
        num_persistent=304,
        window_wave_skip=True,
    ),  # 158: golden dispatch_swa_d128_bf16_w128
    dict(
        head_size=64,
        sliding_window=128,
        block_m=64,
        waves_per_eu=4,
        num_persistent=304,
        use_sinks=True,
    ),  # 159: golden dispatch_swa_sink_d64_bf16_w128
    dict(
        dtype="fp16",
        sliding_window=128,
        block_m=128,
        block_n=32,
        persist_decode="qb_major",
        window_wave_skip=True,
        **_PERSIST,
    ),  # 160: golden persist_swa_wskip_d128_fp16_w128
    dict(head_size=64, sliding_window=128),  # 161: golden swa_d64_bf16_w128
    dict(causal=False, dtype="fp16", use_sinks=True),  # 162: golden sink_d128_fp16_full
    dict(
        head_size=64, dtype="fp16", lds_k_group_pad=0, use_sinks=True
    ),  # 163: golden sink_d64_fp16_causal
    dict(
        persist_decode="qb_major", use_sinks=True, **_PERSIST
    ),  # 164: golden persist_sink_d128_bf16_qbmaj
    dict(
        dtype="fp16", persist_decode="hkv_major", use_sinks=True, **_PERSIST
    ),  # 165: golden persist_sink_d128_fp16_hkvmaj
    dict(
        head_size=64, block_m=128, waves_per_eu=4, num_persistent=304, use_sinks=True
    ),  # 166: golden dispatch_sink_d64_bf16_causal
    dict(
        block_m=128, emit_lse=True, **_PERSIST
    ),  # 167: golden dispatch_lse_d128_bf16_causal
    dict(
        causal=False,
        dtype="fp16",
        block_m=128,
        block_n=32,
        num_persistent=304,
        nonpersist_decode="qb_minor",
        emit_lse=True,
        use_additive_bias=True,
    ),  # 168: golden dispatch_bias_lse_d128_fp16_full
    dict(
        head_size=64,
        dtype="fp16",
        block_m=128,
        num_persistent=304,
        use_additive_bias=True,
    ),  # 169: golden dispatch_bias_d64_fp16_causal
    dict(
        num_query_heads=32, num_kv_heads=8, persist_decode="xcd_local", **_PERSIST
    ),  # 170: golden persist_xcdlocal_d128_bf16_causal
    # --- 171..174: fp8 KV cache (e4m3fnuz sync-dequant loader) ---
    dict(
        head_size=64, kv_storage_dtype="fp8e4m3"
    ),  # 171: fp8 KV D64 bf16 causal (packed K)
    dict(
        head_size=64, dtype="fp16", kv_storage_dtype="fp8e4m3"
    ),  # 172: fp8 KV D64 fp16 causal (packed K)
    dict(
        use_cfvst=False, kv_storage_dtype="fp8e4m3"
    ),  # 173: fp8 KV D128 bf16 causal (natural V)
    dict(
        dtype="fp16",
        seqlen_kv=1024,
        causal_bottom_right=True,
        use_cfvst=False,
        emit_lse=True,
        kv_storage_dtype="fp8e4m3",
    ),  # 174: fp8 KV D128 fp16 bottom-right + LSE
    # --- 175..202: ALiBi: every mode on each grid and pipeline, windows, sinks, LSE, fp8 ---
    dict(**_ALIBI),  # 175: ALiBi auto (pre_qk) D128 bf16 causal
    dict(
        **_ALIBI, causal=False, dtype="fp16"
    ),  # 176: ALiBi auto (invariant) D128 fp16 full
    dict(**_ALIBI, alibi_mode="post_qk"),  # 177: ALiBi post_qk D128 causal
    dict(**_ALIBI, alibi_mode="pre_qk_invariant"),  # 178: ALiBi invariant D128 causal
    dict(**_ALIBI, causal=False, alibi_mode="pre_qk"),  # 179: ALiBi pre_qk D128 full
    dict(
        **_ALIBI, head_size=64, waves_per_eu=4
    ),  # 180: ALiBi auto (post_qk) D64 causal wpe=4
    dict(**_ALIBI, head_size=64),  # 181: ALiBi auto (invariant) D64 causal wpe=2
    dict(
        **_ALIBI, head_size=64, causal=False, block_n=128, lds_k_group_pad=0
    ),  # 182: ALiBi D64 full BN128 unpadded
    dict(
        **_ALIBI, seqlen_kv=1024, causal_bottom_right=True
    ),  # 183: ALiBi bottom-right Sq<Skv (invariant)
    dict(
        **_ALIBI,
        seqlen_kv=1024,
        causal_bottom_right=True,
        causal_diag_split=True,
        alibi_mode="pre_qk",
    ),  # 184: ALiBi bottom-right dsplit pre_qk
    dict(**_ALIBI, **_CHUNKED, kv_segments=4),  # 185: ALiBi chunked bottom-right kvs4
    dict(
        **_ALIBI, sliding_window=128, window_wave_skip=True
    ),  # 186: ALiBi narrow window + wave skip
    dict(
        **_ALIBI, sliding_window=256, alibi_mode="pre_qk_invariant"
    ),  # 187: ALiBi 3-phase window, invariant
    dict(**_ALIBI, emit_lse=True, use_sinks=True),  # 188: ALiBi LSE + sinks
    dict(**_ALIBI, emit_lse=True, causal=False),  # 189: ALiBi full + LSE (row shift)
    dict(
        **_ALIBI, emit_lse=True, causal=False, alibi_mode="post_qk", **_PERSIST
    ),  # 190: ALiBi persistent full + LSE, post_qk
    dict(**_ALIBI, **_PERSIST),  # 191: ALiBi persistent D128 causal
    dict(**_ALIBI, causal=False, **_PERSIST),  # 192: ALiBi persistent D128 full
    dict(**_ALIBI, head_size=64, **_PERSIST),  # 193: ALiBi persistent D64 causal
    dict(
        **_ALIBI, **_KDBVPF, causal_diag_split=True
    ),  # 194: ALiBi KDB+VPF + dsplit, pre_qk
    dict(**_ALIBI, **_KDB, alibi_mode="post_qk"),  # 195: ALiBi KDB, post_qk
    dict(
        **_ALIBI, **_KDBVPF, alibi_mode="pre_qk_invariant"
    ),  # 196: ALiBi KDB+VPF, invariant
    dict(**_ALIBI, head_size=64, kv_storage_dtype="fp8e4m3"),  # 197: ALiBi fp8 KV D64
    dict(
        **_ALIBI, use_cfvst=False, kv_storage_dtype="fp8e4m3"
    ),  # 198: ALiBi fp8 KV D128
    dict(
        **_ALIBI, block_m=128, **_PERSIST
    ),  # 199: golden dispatch_alibi_d128_bf16_causal
    dict(
        **_ALIBI, dtype="fp16", causal=False, emit_lse=True, block_m=128, **_PERSIST
    ),  # 200: golden dispatch_alibi_lse_d128_fp16_full
    dict(
        **_ALIBI, head_size=64, block_m=128, waves_per_eu=4, num_persistent=304
    ),  # 201: golden dispatch_alibi_d64_bf16_causal
    dict(
        **_ALIBI, head_size=64, dtype="fp16", block_m=128, num_persistent=304
    ),  # 202: golden dispatch_alibi_d64_fp16_causal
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
