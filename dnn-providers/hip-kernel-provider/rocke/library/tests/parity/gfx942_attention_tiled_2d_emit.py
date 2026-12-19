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
    # ALiBi: per-row hoist (GQA, 24 heads so the built-in slope formula's
    # tail heads appear), then the transposed x8 per-iter slope (mask-once).
    61: dict(
        head_size=64,
        block_size=32,
        num_query_heads=24,
        num_kv_heads=6,
        dtype="fp16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        use_alibi=True,
    ),
    62: dict(
        head_size=64,
        block_size=32,
        num_query_heads=32,
        num_kv_heads=32,
        dtype="fp16",
        use_sinks=False,
        sliding_window=0,
        has_softcap=False,
        use_alibi=True,
        num_warps=2,
        block_m_per_warp=32,
        tile_size=64,
        use_mfma_32x32x8=True,
        use_transposed_qk_32x32=True,
        use_transposed_mask_once=True,
    ),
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
    # gfx942 aligns causal masks bottom-right only, where ALiBi takes neither.
    73: r"ALiBi with LSE output is only defined on the top-left diagonal",
    78: r"ALiBi with sinks is only defined on the top-left diagonal",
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

# Invariant hoist alone, with sinks, QQ bias (hoisted query position) and a
# sliding window (hoisted causal limit).
_CONFIGS[23] = dict(
    head_size=128,
    block_size=32,
    num_query_heads=8,
    num_kv_heads=1,
    dtype="bf16",
    use_sinks=True,
    sliding_window=1024,
    has_softcap=False,
    use_alibi=False,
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

# cfg63-74: the ALiBi arms (alibi_mode) on the corpus specs of each family:
# 63-65 each arm on the x8 k1buf mask-limit softmax (bf16 D128) and 66 its D64
# default (pre_qk_invariant); default arms 67 x8 cfvst fp16 D128 (mask-limit)
# and 68 register-P D128; 69 register-P D256 mw32 with pre_qk; 70-72 each arm on
# the 16x16 path (fp16 D128); 73 LSE on the x8 k1buf default (refused); 74
# pre_qk_invariant on the x8 mask-once softmax (no mask limit).
_X8_MLIM_ALIBI = dict(
    head_size=128,
    block_size=64,
    num_query_heads=32,
    num_kv_heads=8,
    dtype="bf16",
    use_sinks=False,
    sliding_window=0,
    has_softcap=False,
    use_alibi=True,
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
_ALIBI_16X16 = dict(
    head_size=128,
    block_size=64,
    num_query_heads=64,
    num_kv_heads=8,
    dtype="fp16",
    use_sinks=False,
    sliding_window=0,
    has_softcap=False,
    use_alibi=True,
    num_seqs=1,
    num_warps=2,
    waves_per_eu=2,
    tile_size=64,
)
_CONFIGS[63] = dict(_X8_MLIM_ALIBI, alibi_mode="pre_qk")
_CONFIGS[64] = dict(_X8_MLIM_ALIBI, alibi_mode="post_qk")
_CONFIGS[65] = dict(_X8_MLIM_ALIBI, alibi_mode="pre_qk_invariant")
_CONFIGS[66] = dict(_X8_MLIM_ALIBI, head_size=64)
_CONFIGS[67] = {
    **{k: v for k, v in _X8_MLIM_ALIBI.items() if k != "use_k_single_buffer"},
    "dtype": "fp16",
    "num_warps": 4,
    "use_conflict_free_v_store": True,
}
_CONFIGS[68] = dict(_ALIBI_16X16, dtype="bf16", use_register_pv=True)
_CONFIGS[69] = dict(
    head_size=256,
    block_size=16,
    num_query_heads=16,
    num_kv_heads=2,
    dtype="bf16",
    use_sinks=False,
    sliding_window=0,
    has_softcap=False,
    use_alibi=True,
    num_seqs=1,
    waves_per_eu=2,
    use_register_pv=True,
    tile_size=32,
    block_m_per_warp=32,
    alibi_mode="pre_qk",
)
_CONFIGS[70] = dict(_ALIBI_16X16, alibi_mode="pre_qk")
_CONFIGS[71] = dict(_ALIBI_16X16, alibi_mode="post_qk")
_CONFIGS[72] = dict(_ALIBI_16X16, alibi_mode="pre_qk_invariant")
_CONFIGS[73] = dict(_X8_MLIM_ALIBI, emit_lse=True)
_CONFIGS[74] = dict(_CONFIGS[62], alibi_mode="pre_qk_invariant")
# cfg75-76: the x8 k1buf spec dispatch picks for bf16 D192 at block_size 64, whose
# transposed softmax has no sub-flags (full mask, inline per-lane slope): 75 the
# per-score add (no mode), 76 post_qk on the same full-mask softmax.
_D192_X8_FULL_MASK_ALIBI = dict(
    head_size=192,
    block_size=64,
    num_query_heads=32,
    num_kv_heads=8,
    dtype="bf16",
    use_sinks=False,
    sliding_window=0,
    has_softcap=False,
    use_alibi=True,
    num_seqs=1,
    num_warps=2,
    waves_per_eu=2,
    tile_size=64,
    block_m_per_warp=32,
    use_mfma_32x32x8=True,
    use_transposed_qk_32x32=True,
    use_k_single_buffer=True,
    kv_cache_policy="all",
)
_CONFIGS[75] = dict(_D192_X8_FULL_MASK_ALIBI)
_CONFIGS[76] = dict(_D192_X8_FULL_MASK_ALIBI, alibi_mode="post_qk")
# cfg77-78: pre_qk_invariant on register-P (cfg68) and the x8 k1buf with sinks
# (refused).
_CONFIGS[77] = dict(_CONFIGS[68], alibi_mode="pre_qk_invariant")
_CONFIGS[78] = dict(_X8_MLIM_ALIBI, use_sinks=True, alibi_mode="pre_qk_invariant")
# cfg79: the 16x16 spec of cfg70-72 without a mode (its default arm, post_qk).
_CONFIGS[79] = dict(_ALIBI_16X16)
# cfg80: cfg61 (16x16 at KV block 32, the per-score add) at block 64, where the
# default is post_qk.
_CONFIGS[80] = dict(_CONFIGS[61], block_size=64)
# cfg81-82: the K-sliced rings dispatch builds for ALiBi: cfg26 (D64, the
# pre_qk_invariant default) and cfg27 (fp16 D128 depth 2, pre_qk).
_CONFIGS[81] = dict(_CONFIGS[26], use_alibi=True)
_CONFIGS[82] = dict(_CONFIGS[27], use_alibi=True)
# cfg83: post_score on register-P (cfg68), the arm cfg68/69/77 leave out.
_CONFIGS[83] = dict(_CONFIGS[68], alibi_mode="post_score")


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
