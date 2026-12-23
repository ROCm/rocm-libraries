#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/gfx942_attention_tiled_2d_emit.py -- Python reference emitter for
# the gfx942 narrow-atom tiled-2D unified-attention kernel parity harness.
# Selects one of the sampled configs by argv[1], builds a
# UnifiedAttention2DTiledSpec, emits the kernel via
# build_unified_attention_2d_tiled(spec, arch="gfx942") and prints
# lower_kernel_to_llvm(kernel, arch="gfx942") to stdout so it can be
# byte-compared with the C emitter gfx942_attention_tiled_2d_emit.c.
# prove_parity_binding keeps a copy of _CONFIGS in
# platform/cpp/bindings/attention_tiled_parity_configs.py; update it in step.
from kernels.gfx942.attention_tiled_2d import (
    UnifiedAttention2DTiledSpec,
    build_unified_attention_2d_tiled,
)
from _emit_common import run_emit


_CONFIGS = {
    0: dict(
        head_size=64,
        block_size=32,
        num_query_heads=32,
        num_kv_heads=32,
        dtype="bf16",
        use_sinks=True,
        sliding_window=2048,
        has_softcap=False,
    ),
    1: dict(
        head_size=128,
        block_size=32,
        num_query_heads=32,
        num_kv_heads=32,
        dtype="fp16",
        use_sinks=True,
        sliding_window=0,
        has_softcap=True,
    ),
    2: dict(
        head_size=64,
        block_size=128,
        num_query_heads=16,
        num_kv_heads=4,
        dtype="bf16",
        use_sinks=False,
        sliding_window=4096,
        has_softcap=False,
    ),
    3: dict(
        head_size=128,
        block_size=64,
        num_query_heads=32,
        num_kv_heads=8,
        dtype="fp16",
        use_sinks=True,
        sliding_window=2048,
        has_softcap=True,
    ),
    4: dict(
        head_size=256,
        block_size=32,
        num_query_heads=32,
        num_kv_heads=32,
        dtype="bf16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
    ),
    # cfg5: gfx942 bf16 D128 small-tile double-K (the landed prefill lever).
    # T=32, nw=2, double-K (use_k_single_buffer=False), transposed-x8. Pins the
    # C-twin byte-identity gate for the small-tile geometry (PASS, sha-identical).
    5: dict(
        head_size=128,
        block_size=32,
        num_query_heads=8,
        num_kv_heads=1,
        dtype="bf16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        num_warps=2,
        block_m_per_warp=32,
        tile_size=32,
        use_mfma_32x32x8=True,
        use_transposed_qk_32x32=True,
        use_k_single_buffer=False,
    ),
    # cfg6: cfg5 + use_agpr_alloc_zero (the ck83 Fix-A residency lever). Same
    # D128 small-tile double-K geometry; the only delta vs cfg5 is the
    # "amdgpu-agpr-alloc"="0,0" kernel attr (-> VGPR-form MFMA). Pins the
    # C-twin byte-identity gate for the agpr0 wide-x8 path.
    6: dict(
        head_size=128,
        block_size=32,
        num_query_heads=8,
        num_kv_heads=1,
        dtype="bf16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        num_warps=2,
        block_m_per_warp=32,
        tile_size=32,
        use_mfma_32x32x8=True,
        use_transposed_qk_32x32=True,
        use_k_single_buffer=False,
        use_agpr_alloc_zero=True,
    ),
    # cfg7: the selector's spec for bf16 D128 decode (B=256, Skv=4096, GQA 32/8,
    # block 16) on a paged cache past the i32 buffer range: i64 K/V addressing
    # with four pages per tile, so the K/V copies take per-page resources.
    7: dict(
        head_size=128,
        block_size=16,
        num_query_heads=32,
        num_kv_heads=8,
        dtype="bf16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        num_seqs=256,
        waves_per_eu=2,
        use_register_pv=True,
        tile_size=64,
        use_i64_kv_addr=True,
    ),
    # cfg8-cfg10: other i64 geometries of the per-page K/V loader. cfg8 has four
    # warps and two 32-token pages per tile, cfg9 one 64-token page per tile,
    # cfg10 is cfg7 with K copied by global_load_lds.
    8: dict(
        head_size=128,
        block_size=32,
        num_query_heads=32,
        num_kv_heads=8,
        dtype="bf16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        num_seqs=256,
        num_warps=4,
        waves_per_eu=2,
        use_register_pv=True,
        tile_size=64,
        use_i64_kv_addr=True,
    ),
    9: dict(
        head_size=128,
        block_size=64,
        num_query_heads=32,
        num_kv_heads=8,
        dtype="bf16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        num_seqs=256,
        waves_per_eu=2,
        use_register_pv=True,
        tile_size=64,
        use_i64_kv_addr=True,
    ),
    10: dict(
        head_size=128,
        block_size=16,
        num_query_heads=32,
        num_kv_heads=8,
        dtype="bf16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        num_seqs=256,
        waves_per_eu=2,
        use_register_pv=True,
        tile_size=64,
        use_i64_kv_addr=True,
        use_global_load_lds_k=True,
    ),
    # --- idx11: head_size=192 MHA prefill selector spec
    11: dict(
        head_size=192,
        block_size=16,
        num_query_heads=96,
        num_kv_heads=96,
        dtype="bf16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        num_seqs=1,
        num_warps=2,
        waves_per_eu=2,
        use_register_pv=True,
        tile_size=32,
    ),
    # --- idx12: head_size=192 MHA prefill on the wide flash geometry (an explicit spec;
    #     the bf16 causal selector now routes D192 to the lean 4-warp body)
    12: dict(
        head_size=192,
        block_size=16,
        num_query_heads=96,
        num_kv_heads=96,
        dtype="bf16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        num_seqs=1,
        num_warps=2,
        waves_per_eu=2,
        tile_size=64,
        block_m_per_warp=32,
        use_mfma_32x32x8=True,
        use_transposed_qk_32x32=True,
        use_k_single_buffer=True,
        kv_cache_policy="all",
    ),
    # cfg13-cfg17: emit_lse=True, one per LSE store site. cfg13 is cfg5 + LSE
    # (transposed-x8, 16 state slots, slot 0 stored). cfg14 is the transposed
    # one-slot state with NQK=6 (VALID_ROWS < BLOCK_M). cfg15 is the
    # non-transposed x8 Acc_lds epilogue (16 slots, lane_col32 == 0). cfg16 and
    # cfg17 are the striped16 epilogue (NQK=6 guard; two atoms per warp + the
    # q-major grid).
    13: dict(
        head_size=128,
        block_size=32,
        num_query_heads=8,
        num_kv_heads=1,
        dtype="bf16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        num_warps=2,
        block_m_per_warp=32,
        tile_size=32,
        use_mfma_32x32x8=True,
        use_transposed_qk_32x32=True,
        use_k_single_buffer=False,
        emit_lse=True,
    ),
    14: dict(
        head_size=128,
        block_size=32,
        num_query_heads=12,
        num_kv_heads=2,
        dtype="bf16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        num_warps=2,
        block_m_per_warp=32,
        tile_size=32,
        use_mfma_32x32x8=True,
        use_transposed_qk_32x32=True,
        use_transposed_scalar_state=True,
        use_k_single_buffer=False,
        emit_lse=True,
    ),
    15: dict(
        head_size=128,
        block_size=32,
        num_query_heads=12,
        num_kv_heads=2,
        dtype="bf16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        num_warps=2,
        block_m_per_warp=32,
        tile_size=32,
        use_mfma_32x32x8=True,
        emit_lse=True,
    ),
    16: dict(
        head_size=128,
        block_size=32,
        num_query_heads=12,
        num_kv_heads=2,
        dtype="bf16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        emit_lse=True,
    ),
    17: dict(
        head_size=128,
        block_size=32,
        num_query_heads=32,
        num_kv_heads=8,
        dtype="bf16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        block_m_per_warp=32,
        use_q_major_grid=True,
        emit_lse=True,
    ),
    # cfg18: conflict-free V store (cfvst) on the bf16 D64 GQA 32/8 prefill
    # geometry, i32 K/V addressing.
    18: dict(
        head_size=64,
        block_size=32,
        num_query_heads=32,
        num_kv_heads=8,
        dtype="bf16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        num_warps=4,
        block_m_per_warp=32,
        tile_size=64,
        use_mfma_32x32x8=True,
        use_transposed_qk_32x32=True,
        use_conflict_free_v_store=True,
    ),
    # cfg19: cfg18 with i64 K/V addressing, so the cfvst V loader and the K
    # loader take their I64_KV_ADDR branches (paged caches past 2^31 bytes).
    19: dict(
        head_size=64,
        block_size=32,
        num_query_heads=32,
        num_kv_heads=8,
        dtype="bf16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        num_warps=4,
        block_m_per_warp=32,
        tile_size=64,
        use_mfma_32x32x8=True,
        use_transposed_qk_32x32=True,
        use_conflict_free_v_store=True,
        use_i64_kv_addr=True,
    ),
    # idx51: additive bias on gfx942; both engines reject it (BOTH_REJECTED).
    # The gfx942 Python spec has no use_additive_bias field at all, so this
    # raises TypeError at construction. The C twin's spec validator rejects it
    # on the build path, and the ctx-init refuses it for a caller that skips
    # the validator.
    51: dict(
        head_size=64,
        block_size=32,
        num_query_heads=32,
        num_kv_heads=32,
        dtype="bf16",
        use_sinks=True,
        sliding_window=2048,
        has_softcap=False,
        use_additive_bias=True,
    ),
    # Fast paged-KV descriptor (bounded V tail per call).
    52: dict(
        head_size=64,
        block_size=32,
        num_query_heads=64,
        num_kv_heads=8,
        dtype="bf16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        num_warps=4,
        tile_size=64,
        use_fast_paged_kv_desc=True,
    ),
    # Page copies whose copy spans pages (one 8-warp copy is two 16-token pages
    # of head size 32): each copy's page comes from the wave, and each lane sits
    # at the same row of its page in every copy.
    53: dict(
        head_size=32,
        block_size=16,
        num_query_heads=32,
        num_kv_heads=8,
        dtype="bf16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        num_seqs=2,
        num_warps=8,
        tile_size=64,
    ),
    # cfg56: cfg5 with Q read straight from global memory (K stays in K_lds).
    56: {
        "head_size": 128,
        "block_size": 32,
        "num_query_heads": 8,
        "num_kv_heads": 1,
        "dtype": "bf16",
        "use_sinks": False,
        "sliding_window": 0,
        "has_softcap": False,
        "num_warps": 2,
        "block_m_per_warp": 32,
        "tile_size": 32,
        "use_mfma_32x32x8": True,
        "use_transposed_qk_32x32": True,
        "use_k_single_buffer": False,
        "use_q_direct_global": True,
    },
    # cfg57: cfg5 with K read straight from global memory (the K_lds stub), so Q
    # is read straight from global memory too.
    57: {
        "head_size": 128,
        "block_size": 32,
        "num_query_heads": 8,
        "num_kv_heads": 1,
        "dtype": "bf16",
        "use_sinks": False,
        "sliding_window": 0,
        "has_softcap": False,
        "num_warps": 2,
        "block_m_per_warp": 32,
        "tile_size": 32,
        "use_mfma_32x32x8": True,
        "use_transposed_qk_32x32": True,
        "use_k_single_buffer": False,
        "use_k_hbm_direct": True,
    },
    # cfg58: fp16 D64, four warps, sinks, K read from global memory.
    58: {
        "head_size": 64,
        "block_size": 32,
        "num_query_heads": 32,
        "num_kv_heads": 8,
        "dtype": "fp16",
        "use_sinks": True,
        "sliding_window": 0,
        "has_softcap": False,
        "num_warps": 4,
        "block_m_per_warp": 32,
        "tile_size": 64,
        "use_mfma_32x32x8": True,
        "use_transposed_qk_32x32": True,
        "use_k_hbm_direct": True,
    },
    # cfg59: bf16 D128 single-buffer K with the one-slot transposed softmax state,
    # K read from global memory (a one-slot K_lds stub).
    59: {
        "head_size": 128,
        "block_size": 64,
        "num_query_heads": 32,
        "num_kv_heads": 8,
        "dtype": "bf16",
        "use_sinks": False,
        "sliding_window": 0,
        "has_softcap": False,
        "num_seqs": 1,
        "num_warps": 2,
        "waves_per_eu": 2,
        "tile_size": 64,
        "block_m_per_warp": 32,
        "use_mfma_32x32x8": True,
        "use_transposed_qk_32x32": True,
        "use_transposed_scalar_state": True,
        "use_transposed_mask_once": True,
        "use_k_single_buffer": True,
        "kv_cache_policy": "all",
        "use_k_hbm_direct": True,
    },
}
# cfg60: cfg57 with V read from global memory too: neither K nor V takes page
# copies.
_CONFIGS[60] = {**_CONFIGS[57], "use_v_hbm_direct": True}

# Configs both engines must reject, with the reason each one pins: run_diff
# requires the regex in both engines' stderr (BOTH_REJECTED alone accepts any
# reason, a typo included).
_EXPECTED_REJECTIONS = {
    # The Python gfx942 spec has no bias field, so Python fails on the keyword.
    51: (
        r"unexpected keyword argument 'use_additive_bias'"
        r"|use_additive_bias is not implemented on gfx942"
    ),
    # use_boundary_tile_mask with a feature or layout its branch does not cover.
    93: r"use_boundary_tile_mask does not support ALiBi - use_alibi=True, expected False",
    94: (
        r"use_boundary_tile_mask does not support the causal mask phase split - "
        r"use_causal_mask_phase_split=True, expected False"
    ),
    95: (
        r"use_boundary_tile_mask requires the transposed 32x32 or the 16x16 "
        r"score layout - use_transposed_qk_32x32=False, expected True"
    ),
}
# cfg53 with i64 K/V (one resource per page), and cfg11 with i64 K/V: copies
# that end mid-row on a per-page resource.
_CONFIGS[54] = {**_CONFIGS[53], "use_i64_kv_addr": True}
_CONFIGS[55] = {**_CONFIGS[11], "use_i64_kv_addr": True}

# D64 fp16 flash prefill with the transposed VALU stack (scalar state,
# invariant hoist, mask-once, mask-limit), non-ring.
_CONFIGS[20] = dict(
    head_size=64,
    block_size=64,
    num_query_heads=32,
    num_kv_heads=8,
    dtype="fp16",
    use_sinks=False,
    sliding_window=0,
    has_softcap=False,
    num_seqs=1,
    num_warps=4,
    waves_per_eu=2,
    tile_size=64,
    block_m_per_warp=32,
    use_mfma_32x32x8=True,
    use_transposed_qk_32x32=True,
    use_transposed_scalar_state=True,
    use_transposed_invariant_hoist=True,
    use_transposed_mask_once=True,
    use_transposed_mask_limit=True,
    use_conflict_free_v_store=True,
    use_q_direct_global=True,
    kv_cache_policy="all",
)

# D128 bf16 wide flash (nw2, single-buffered K) with the VALU stack.
_CONFIGS[21] = dict(
    head_size=128,
    block_size=64,
    num_query_heads=32,
    num_kv_heads=8,
    dtype="bf16",
    use_sinks=False,
    sliding_window=0,
    has_softcap=False,
    num_seqs=1,
    num_warps=2,
    waves_per_eu=2,
    tile_size=64,
    block_m_per_warp=32,
    use_mfma_32x32x8=True,
    use_transposed_qk_32x32=True,
    use_transposed_scalar_state=True,
    use_transposed_invariant_hoist=True,
    use_transposed_mask_once=True,
    use_transposed_mask_limit=True,
    use_k_single_buffer=True,
    kv_cache_policy="all",
)

# Mask-limit from the per-iteration invariants (no hoist), with sinks and
# NQK=6 so VALID_ROWS < BLOCK_M folds the row guard into the threshold.
_CONFIGS[22] = dict(
    head_size=64,
    block_size=32,
    num_query_heads=12,
    num_kv_heads=2,
    dtype="bf16",
    use_sinks=True,
    sliding_window=0,
    has_softcap=False,
    num_warps=4,
    block_m_per_warp=32,
    tile_size=64,
    use_mfma_32x32x8=True,
    use_transposed_qk_32x32=True,
    use_transposed_scalar_state=True,
    use_transposed_mask_once=True,
    use_transposed_mask_limit=True,
)

# Invariant hoist alone, with ALiBi (hoisted slope), QQ bias (hoisted
# query position) and a sliding window (hoisted causal limit).
_CONFIGS[23] = dict(
    head_size=128,
    block_size=32,
    num_query_heads=8,
    num_kv_heads=1,
    dtype="bf16",
    use_sinks=True,
    sliding_window=1024,
    has_softcap=False,
    use_alibi=True,
    use_qq_bias=True,
    num_warps=2,
    block_m_per_warp=32,
    tile_size=32,
    use_mfma_32x32x8=True,
    use_transposed_qk_32x32=True,
    use_transposed_invariant_hoist=True,
)

# Hoist + mask-once together (hoist wins) with ALiBi and NQK=6.
_CONFIGS[24] = dict(
    head_size=64,
    block_size=32,
    num_query_heads=12,
    num_kv_heads=2,
    dtype="fp16",
    use_sinks=False,
    sliding_window=0,
    has_softcap=True,
    use_alibi=True,
    num_warps=4,
    block_m_per_warp=32,
    tile_size=64,
    use_mfma_32x32x8=True,
    use_transposed_qk_32x32=True,
    use_transposed_scalar_state=True,
    use_transposed_invariant_hoist=True,
    use_transposed_mask_once=True,
)

# Plain transposed path with ALiBi: the slope is loaded inline per tile.
_CONFIGS[25] = dict(
    head_size=64,
    block_size=32,
    num_query_heads=32,
    num_kv_heads=8,
    dtype="fp16",
    use_sinks=False,
    sliding_window=0,
    has_softcap=False,
    use_alibi=True,
    num_warps=4,
    block_m_per_warp=32,
    tile_size=64,
    use_mfma_32x32x8=True,
    use_transposed_qk_32x32=True,
)

# D64 fp16 flash prefill on the sliced-K ring: depth 3, 16-wide slices
# (4 groups, so the default slot map reuses slot 0 and drains on reuse).
_CONFIGS[26] = dict(
    head_size=64,
    block_size=64,
    num_query_heads=32,
    num_kv_heads=8,
    dtype="fp16",
    use_sinks=False,
    sliding_window=0,
    has_softcap=False,
    num_seqs=1,
    waves_per_eu=2,
    num_warps=4,
    block_m_per_warp=32,
    tile_size=64,
    use_mfma_32x32x8=True,
    use_transposed_qk_32x32=True,
    use_conflict_free_v_store=True,
    use_k_sliced_ring=True,
    use_transposed_scalar_state=True,
    use_transposed_invariant_hoist=True,
    use_transposed_mask_once=True,
    use_transposed_mask_limit=True,
    k_slice_hd=16,
    use_q_direct_global=True,
    kv_cache_policy="all",
)

# D128 fp16 flash prefill on the depth-2 ring (32-wide slices, 4 groups).
_CONFIGS[27] = dict(
    head_size=128,
    block_size=64,
    num_query_heads=32,
    num_kv_heads=8,
    dtype="fp16",
    use_sinks=False,
    sliding_window=0,
    has_softcap=False,
    num_seqs=1,
    waves_per_eu=2,
    num_warps=4,
    block_m_per_warp=32,
    tile_size=64,
    use_mfma_32x32x8=True,
    use_transposed_qk_32x32=True,
    use_conflict_free_v_store=True,
    use_k_sliced_ring=True,
    use_transposed_scalar_state=True,
    use_transposed_invariant_hoist=True,
    use_transposed_mask_once=True,
    use_transposed_mask_limit=True,
    ring_depth=2,
    kv_cache_policy="all",
)

# D128 bf16 depth-3 ring with the CK LdsSeq slot map (4 groups).
_CONFIGS[28] = dict(
    head_size=128,
    block_size=32,
    num_query_heads=32,
    num_kv_heads=8,
    dtype="bf16",
    use_sinks=False,
    sliding_window=0,
    has_softcap=False,
    num_warps=4,
    block_m_per_warp=32,
    tile_size=64,
    use_mfma_32x32x8=True,
    use_transposed_qk_32x32=True,
    use_conflict_free_v_store=True,
    use_k_sliced_ring=True,
    use_transposed_scalar_state=True,
    use_transposed_invariant_hoist=True,
    use_transposed_mask_once=True,
    use_transposed_mask_limit=True,
    use_k_sliced_ldsseq=True,
)

# D64 bf16 depth-3 ring, 32-wide slices (2 groups) with the LdsSeq map,
# sinks and the iglp sched barrier.
_CONFIGS[29] = dict(
    head_size=64,
    block_size=16,
    num_query_heads=16,
    num_kv_heads=2,
    dtype="bf16",
    use_sinks=True,
    sliding_window=0,
    has_softcap=False,
    num_warps=4,
    block_m_per_warp=32,
    tile_size=64,
    use_mfma_32x32x8=True,
    use_transposed_qk_32x32=True,
    use_conflict_free_v_store=True,
    use_k_sliced_ring=True,
    use_k_sliced_ldsseq=True,
    use_iglp_opt=True,
)

# D128 fp16 depth-3 ring on the plain transposed path (no VALU stack),
# with softcap and a sliding window.
_CONFIGS[30] = dict(
    head_size=128,
    block_size=64,
    num_query_heads=8,
    num_kv_heads=8,
    dtype="fp16",
    use_sinks=False,
    sliding_window=512,
    has_softcap=True,
    num_warps=4,
    block_m_per_warp=32,
    tile_size=64,
    use_mfma_32x32x8=True,
    use_transposed_qk_32x32=True,
    use_conflict_free_v_store=True,
    use_k_sliced_ring=True,
)

# Causal mask phase split on the D64 fp16 mask-limit flash spec (the
# unmasked phase drops the mask-limit compare).
_CONFIGS[31] = dict(
    head_size=64,
    block_size=64,
    num_query_heads=32,
    num_kv_heads=8,
    dtype="fp16",
    use_sinks=False,
    sliding_window=0,
    has_softcap=False,
    num_seqs=1,
    num_warps=4,
    waves_per_eu=2,
    tile_size=64,
    block_m_per_warp=32,
    use_mfma_32x32x8=True,
    use_transposed_qk_32x32=True,
    use_transposed_scalar_state=True,
    use_transposed_invariant_hoist=True,
    use_transposed_mask_once=True,
    use_transposed_mask_limit=True,
    use_conflict_free_v_store=True,
    use_q_direct_global=True,
    kv_cache_policy="all",
    use_causal_mask_phase_split=True,
)

# Causal mask phase split on the narrow 16x16 path, sinks + softcap.
_CONFIGS[32] = dict(
    head_size=128,
    block_size=32,
    num_query_heads=32,
    num_kv_heads=8,
    dtype="bf16",
    use_sinks=True,
    sliding_window=0,
    has_softcap=True,
    use_causal_mask_phase_split=True,
)

# Causal mask phase split on the D128 fp16 depth-2 ring flash spec.
_CONFIGS[33] = dict(
    head_size=128,
    block_size=64,
    num_query_heads=32,
    num_kv_heads=8,
    dtype="fp16",
    use_sinks=False,
    sliding_window=0,
    has_softcap=False,
    num_seqs=1,
    waves_per_eu=2,
    num_warps=4,
    block_m_per_warp=32,
    tile_size=64,
    use_mfma_32x32x8=True,
    use_transposed_qk_32x32=True,
    use_conflict_free_v_store=True,
    use_k_sliced_ring=True,
    use_transposed_scalar_state=True,
    use_transposed_invariant_hoist=True,
    use_transposed_mask_once=True,
    use_transposed_mask_limit=True,
    ring_depth=2,
    kv_cache_policy="all",
    use_causal_mask_phase_split=True,
)

# Causal mask phase split with a sliding window: guarded off (one loop).
_CONFIGS[34] = dict(
    head_size=64,
    block_size=128,
    num_query_heads=16,
    num_kv_heads=4,
    dtype="bf16",
    use_sinks=False,
    sliding_window=4096,
    has_softcap=False,
    use_causal_mask_phase_split=True,
)

# V read straight from HBM on the plain transposed-x8 PV.
_CONFIGS[35] = dict(
    head_size=64,
    block_size=32,
    num_query_heads=32,
    num_kv_heads=8,
    dtype="fp16",
    use_sinks=False,
    sliding_window=0,
    has_softcap=False,
    use_alibi=True,
    num_warps=4,
    block_m_per_warp=32,
    tile_size=64,
    use_mfma_32x32x8=True,
    use_transposed_qk_32x32=True,
    use_v_hbm_direct=True,
)

# V read straight from HBM on the narrow 16x16 PV.
_CONFIGS[36] = dict(
    head_size=64,
    block_size=32,
    num_query_heads=16,
    num_kv_heads=4,
    dtype="bf16",
    use_sinks=False,
    sliding_window=0,
    has_softcap=False,
    use_v_hbm_direct=True,
)

# V read straight from HBM on the transposed-x8 conflict-free-V PV.
_CONFIGS[37] = dict(
    head_size=64,
    block_size=32,
    num_query_heads=32,
    num_kv_heads=8,
    dtype="fp16",
    use_sinks=False,
    sliding_window=0,
    has_softcap=False,
    num_warps=4,
    block_m_per_warp=32,
    tile_size=64,
    use_mfma_32x32x8=True,
    use_transposed_qk_32x32=True,
    use_conflict_free_v=True,
    use_v_hbm_direct=True,
)

# V read straight from HBM on the D128 bf16 wide flash spec.
_CONFIGS[38] = dict(
    head_size=128,
    block_size=64,
    num_query_heads=32,
    num_kv_heads=8,
    dtype="bf16",
    use_sinks=False,
    sliding_window=0,
    has_softcap=False,
    num_seqs=1,
    num_warps=2,
    waves_per_eu=2,
    tile_size=64,
    block_m_per_warp=32,
    use_mfma_32x32x8=True,
    use_transposed_qk_32x32=True,
    use_transposed_scalar_state=True,
    use_transposed_invariant_hoist=True,
    use_transposed_mask_once=True,
    use_transposed_mask_limit=True,
    use_k_single_buffer=True,
    kv_cache_policy="all",
    use_v_hbm_direct=True,
)

# V read straight from HBM with the causal mask phase split and sinks.
_CONFIGS[39] = dict(
    head_size=64,
    block_size=32,
    num_query_heads=32,
    num_kv_heads=8,
    dtype="fp16",
    use_sinks=True,
    sliding_window=0,
    has_softcap=False,
    num_warps=4,
    block_m_per_warp=32,
    tile_size=64,
    use_mfma_32x32x8=True,
    use_transposed_qk_32x32=True,
    use_v_hbm_direct=True,
    use_causal_mask_phase_split=True,
)

# The selector's D64 fp16 flash prefill spec on a cache past the i32 voffset
# range: the depth-3 ring loads each K slice through a 64-bit block base.
_CONFIGS[40] = dict(
    head_size=64,
    block_size=16,
    dtype="fp16",
    num_query_heads=32,
    num_kv_heads=8,
    use_sinks=False,
    sliding_window=0,
    has_softcap=False,
    num_seqs=1,
    waves_per_eu=2,
    num_warps=4,
    block_m_per_warp=32,
    tile_size=64,
    use_mfma_32x32x8=True,
    use_transposed_qk_32x32=True,
    use_conflict_free_v_store=True,
    use_k_sliced_ring=True,
    use_transposed_scalar_state=True,
    use_transposed_invariant_hoist=True,
    use_transposed_mask_once=True,
    use_transposed_mask_limit=True,
    k_slice_hd=16,
    use_q_direct_global=True,
    kv_cache_policy="all",
    use_i64_kv_addr=True,
)

# D128 fp16 depth-2 ring (32-wide slices) with i64 K/V addressing.
_CONFIGS[41] = dict(
    head_size=128,
    block_size=64,
    dtype="fp16",
    num_query_heads=32,
    num_kv_heads=8,
    use_sinks=False,
    sliding_window=0,
    has_softcap=False,
    num_seqs=1,
    waves_per_eu=2,
    num_warps=4,
    block_m_per_warp=32,
    tile_size=64,
    use_mfma_32x32x8=True,
    use_transposed_qk_32x32=True,
    use_conflict_free_v_store=True,
    use_k_sliced_ring=True,
    use_transposed_scalar_state=True,
    use_transposed_invariant_hoist=True,
    use_transposed_mask_once=True,
    use_transposed_mask_limit=True,
    ring_depth=2,
    kv_cache_policy="all",
    use_i64_kv_addr=True,
)

# D64 bf16 depth-3 ring on the plain transposed path with i64 K/V addressing
# and K copied by global_load_lds (the 64-bit K pointer, not the resource).
_CONFIGS[42] = dict(
    head_size=64,
    block_size=32,
    dtype="bf16",
    num_query_heads=32,
    num_kv_heads=8,
    use_sinks=False,
    sliding_window=0,
    has_softcap=False,
    num_seqs=1,
    waves_per_eu=2,
    num_warps=4,
    block_m_per_warp=32,
    tile_size=64,
    use_mfma_32x32x8=True,
    use_transposed_qk_32x32=True,
    use_conflict_free_v_store=True,
    use_k_sliced_ring=True,
    k_slice_hd=16,
    use_q_direct_global=True,
    kv_cache_policy="all",
    use_i64_kv_addr=True,
    use_global_load_lds_k=True,
)

# D128 fp16 depth-3 ring, 8-wide slices, with i64 K/V addressing.
_CONFIGS[43] = dict(
    head_size=128,
    block_size=32,
    dtype="fp16",
    num_query_heads=32,
    num_kv_heads=8,
    use_sinks=False,
    sliding_window=0,
    has_softcap=False,
    num_seqs=1,
    waves_per_eu=2,
    num_warps=4,
    block_m_per_warp=32,
    tile_size=64,
    use_mfma_32x32x8=True,
    use_transposed_qk_32x32=True,
    use_conflict_free_v_store=True,
    use_k_sliced_ring=True,
    use_transposed_scalar_state=True,
    use_transposed_invariant_hoist=True,
    use_transposed_mask_once=True,
    use_transposed_mask_limit=True,
    k_slice_hd=8,
    kv_cache_policy="all",
    use_i64_kv_addr=True,
)

# bf16 h64/kv8 D64 fast paged-KV descriptor (its only admitted geometry).
_CONFIGS[44] = dict(
    head_size=64,
    block_size=32,
    num_query_heads=64,
    num_kv_heads=8,
    dtype="bf16",
    use_sinks=True,
    sliding_window=0,
    has_softcap=False,
    num_warps=4,
    block_m_per_warp=32,
    tile_size=64,
    use_mfma_32x32x8=True,
    use_transposed_qk_32x32=True,
    use_transposed_scalar_state=True,
    use_transposed_mask_once=True,
    use_transposed_mask_limit=True,
    use_fast_paged_kv_desc=True,
)

# Mask-limit path with the early-V schedule.
_CONFIGS[45] = dict(
    head_size=64,
    block_size=32,
    num_query_heads=12,
    num_kv_heads=2,
    dtype="bf16",
    use_sinks=True,
    sliding_window=0,
    has_softcap=False,
    num_warps=4,
    block_m_per_warp=32,
    tile_size=64,
    use_mfma_32x32x8=True,
    use_transposed_qk_32x32=True,
    use_transposed_scalar_state=True,
    use_transposed_mask_once=True,
    use_transposed_mask_limit=True,
    use_early_v_schedule=True,
)

# Depth-3 ring with the unsplit conflict-free V store.
_CONFIGS[46] = dict(
    head_size=128,
    block_size=64,
    num_query_heads=8,
    num_kv_heads=8,
    dtype="fp16",
    use_sinks=False,
    sliding_window=512,
    has_softcap=True,
    num_warps=4,
    block_m_per_warp=32,
    tile_size=64,
    use_mfma_32x32x8=True,
    use_transposed_qk_32x32=True,
    use_conflict_free_v_store=True,
    use_k_sliced_ring=True,
    use_conflict_free_v_store_split=False,
)

# Conflict-free V through the CK V-LDS layout, V via LDS.
_CONFIGS[47] = dict(
    head_size=64,
    block_size=32,
    num_query_heads=12,
    num_kv_heads=2,
    dtype="bf16",
    use_sinks=True,
    sliding_window=0,
    has_softcap=False,
    num_warps=4,
    block_m_per_warp=32,
    tile_size=64,
    use_mfma_32x32x8=True,
    use_transposed_qk_32x32=True,
    use_transposed_scalar_state=True,
    use_transposed_mask_once=True,
    use_transposed_mask_limit=True,
    use_conflict_free_v=True,
)

# Conflict-free V with the plain V-LDS layout.
_CONFIGS[48] = dict(
    head_size=64,
    block_size=32,
    num_query_heads=12,
    num_kv_heads=2,
    dtype="bf16",
    use_sinks=True,
    sliding_window=0,
    has_softcap=False,
    num_warps=4,
    block_m_per_warp=32,
    tile_size=64,
    use_mfma_32x32x8=True,
    use_transposed_qk_32x32=True,
    use_transposed_scalar_state=True,
    use_transposed_mask_once=True,
    use_transposed_mask_limit=True,
    use_conflict_free_v=True,
    use_conflict_free_v_ck_vlds=False,
)

# Depth-3 ring with QK/PV sched_group_barrier pinning.
_CONFIGS[49] = dict(
    head_size=128,
    block_size=64,
    num_query_heads=8,
    num_kv_heads=8,
    dtype="fp16",
    use_sinks=False,
    sliding_window=512,
    has_softcap=True,
    num_warps=4,
    block_m_per_warp=32,
    tile_size=64,
    use_mfma_32x32x8=True,
    use_transposed_qk_32x32=True,
    use_conflict_free_v_store=True,
    use_k_sliced_ring=True,
    use_qk_pv_sched_group_barrier=True,
)

# bf16 D128 decode selector spec on the Q-major grid.
_CONFIGS[50] = dict(
    head_size=128,
    block_size=16,
    num_query_heads=32,
    num_kv_heads=8,
    dtype="bf16",
    use_sinks=False,
    sliding_window=0,
    has_softcap=False,
    num_seqs=256,
    waves_per_eu=2,
    use_register_pv=True,
    tile_size=64,
    use_i64_kv_addr=True,
    use_q_major_grid=True,
)

# --- idx61-74: use_exp2_fast on. Each row is an existing config with the knob
# on, so every score layout (16x16, register-P, non-transposed and transposed
# 32x32, the K ring, the causal mask phase split) and every feature the softmax
# carries into the score (sinks, window, softcap, ALiBi, QQ bias, LSE) reaches
# both engines' exponential sites. The rows come after the last config above;
# the bindings' parity table appends its copies in the same order.
_EXP2_FAST_BASES = (
    36,  # 16x16, plain
    7,  # 16x16, register-P
    15,  # non-transposed 32x32, LSE
    5,  # transposed 32x32
    18,  # transposed, conflict-free V store
    27,  # fp16 K ring
    28,  # bf16 K ring, mask limit
    0,  # 16x16, sinks, sliding window
    1,  # fp16, sinks, softcap
    23,  # transposed, sinks, ALiBi, QQ bias, sliding window
    24,  # fp16 transposed, softcap, ALiBi
    13,  # transposed, LSE
    31,  # causal mask phase split, conflict-free V store
    32,  # narrow, mask phase split, softcap, sinks
)
for _i, _base in enumerate(_EXP2_FAST_BASES):
    _CONFIGS[61 + _i] = {**_CONFIGS[_base], "use_exp2_fast": True}

# --- idx75-92: use_boundary_tile_mask on. Each row is an existing config with the
# knob on (and the causal mask phase split off where the base has it, the two are
# mutually exclusive), so every score layout the branch covers (16x16, register-P,
# transposed 32x32 with and without the mask-limit threshold, with and without the
# hoisted and per-iteration row terms) and every feature the mask carries (sinks,
# sliding window, softcap, LSE) reaches both engines' boundary branch. A dict entry
# is a complete spec: the one the spec-selection layer resolves for a production
# problem of a body the knob defaults on for (the bindings' parity table and the C
# emitter carry the same specs).
_BTM_FP16_D128_RING_BS16_G4 = dict(
    head_size=128,
    block_size=16,
    num_query_heads=32,
    num_kv_heads=8,
    dtype="fp16",
    use_sinks=False,
    sliding_window=0,
    has_softcap=False,
    num_seqs=4,
    num_warps=4,
    waves_per_eu=2,
    tile_size=64,
    block_m_per_warp=32,
    use_mfma_32x32x8=True,
    use_transposed_qk_32x32=True,
    use_transposed_scalar_state=True,
    use_transposed_invariant_hoist=True,
    use_transposed_mask_once=True,
    use_transposed_mask_limit=True,
    use_conflict_free_v_store=True,
    use_k_sliced_ring=True,
    ring_depth=2,
    kv_cache_policy="all",
    use_exp2_fast=True,
    use_boundary_tile_mask=True,
)
_BTM_D256_FP16_SW_NARROW = dict(
    head_size=256,
    block_size=16,
    num_query_heads=16,
    num_kv_heads=2,
    dtype="fp16",
    use_sinks=False,
    sliding_window=128,
    has_softcap=False,
    num_seqs=1,
    waves_per_eu=2,
    tile_size=32,
    use_boundary_tile_mask=True,
)
_BTM_BF16_D64_RING_BS16_G8 = dict(
    head_size=64,
    block_size=16,
    num_query_heads=32,
    num_kv_heads=4,
    dtype="bf16",
    use_sinks=False,
    sliding_window=0,
    has_softcap=False,
    num_seqs=1,
    num_warps=4,
    waves_per_eu=2,
    tile_size=64,
    block_m_per_warp=32,
    use_mfma_32x32x8=True,
    use_transposed_qk_32x32=True,
    use_transposed_scalar_state=True,
    use_transposed_invariant_hoist=True,
    use_transposed_mask_once=True,
    use_transposed_mask_limit=True,
    use_conflict_free_v_store=True,
    use_k_sliced_ring=True,
    k_slice_hd=16,
    use_q_direct_global=True,
    kv_cache_policy="all",
    use_exp2_fast=True,
    use_boundary_tile_mask=True,
)
_BTM_FP16_D64_RING_BS32_G8 = {
    **_BTM_BF16_D64_RING_BS16_G8,
    "block_size": 32,
    "num_query_heads": 64,
    "num_kv_heads": 8,
    "dtype": "fp16",
}
_BTM_BASES = (
    36,  # 16x16, plain
    0,  # 16x16, sinks, sliding window
    2,  # 16x16, wide sliding window
    1,  # fp16, sinks, softcap
    7,  # 16x16, register-P
    5,  # transposed 32x32, plain
    13,  # transposed, LSE
    30,  # transposed, sliding window, softcap
    29,  # transposed, sinks
    59,  # transposed, mask-once
    20,  # fp16 transposed, mask limit, invariant hoist, mask-once
    22,  # transposed, mask limit, mask-once, sinks
    28,  # bf16 K ring, mask limit
    _BTM_FP16_D128_RING_BS16_G4,  # production: fp16 D128 K ring, block size 16, 4 groups
    32,  # narrow, softcap, sinks, causal mask phase split (off in the row)
    _BTM_D256_FP16_SW_NARROW,  # fp16 D256 sliding window, 16x16, 8 groups (off by default)
    67,  # bf16 K ring, mask limit, exp2_fast
    73,  # mask limit, causal mask phase split (off in the row), exp2_fast
)
for _i, _base in enumerate(_BTM_BASES):
    _CONFIGS[75 + _i] = (
        dict(_base)
        if isinstance(_base, dict)
        else {
            **_CONFIGS[_base],
            "use_boundary_tile_mask": True,
            "use_causal_mask_phase_split": False,
        }
    )

# --- idx93-95: the knob on a config its branch does not cover; both engines refuse
# with the same reason (_EXPECTED_REJECTIONS): ALiBi (idx23), the causal mask phase
# split (idx31), the non-transposed 32x32 layout (idx15).
_CONFIGS[93] = {**_CONFIGS[23], "use_boundary_tile_mask": True}
_CONFIGS[94] = {**_CONFIGS[31], "use_boundary_tile_mask": True}
_CONFIGS[95] = {**_CONFIGS[15], "use_boundary_tile_mask": True}

# --- idx96-97: the other production bodies the knob defaults on for (D64 K ring, bf16
# at block size 16 and fp16 at block size 32, 8 groups).
_CONFIGS[96] = dict(_BTM_BF16_D64_RING_BS16_G8)
_CONFIGS[97] = dict(_BTM_FP16_D64_RING_BS32_G8)


def _kernel(idx: int):
    if idx not in _CONFIGS:
        raise SystemExit(f"unknown config index {idx}")
    spec = UnifiedAttention2DTiledSpec(**_CONFIGS[idx])
    return build_unified_attention_2d_tiled(spec, arch="gfx942")


def _emit_build(kernel, arch=None):
    return kernel


def main() -> int:
    return run_emit(
        _kernel,
        _emit_build,
        usage="usage: gfx942_attention_tiled_2d_emit.py <config_index>\n",
        arch="gfx942",
    )


if __name__ == "__main__":
    raise SystemExit(main())
