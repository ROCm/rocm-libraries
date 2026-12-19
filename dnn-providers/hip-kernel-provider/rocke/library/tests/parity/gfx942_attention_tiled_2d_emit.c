/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * tests/parity/gfx942_attention_tiled_2d_emit.c -- C-side emitter for the
 * gfx942 narrow-atom tiled-2D unified-attention parity harness.
 *
 * Selects one of the sampled configs by argv[1], fills a
 * rocke_attention_tiled_2d_spec_t identically to the Python emitter
 * gfx942_attention_tiled_2d_emit.py, builds the kernel via
 * rocke_build_unified_attention_2d_tiled_scalar(&b, &spec, "gfx942"), lowers it
 * with rocke_lower_kernel_to_llvm(kernel, AUTO, "gfx942", ...) and prints the .ll
 * to stdout for byte comparison.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "parity_stdio.h"
#include "rocke/instance_gfx942_attention_tiled_2d.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

static const char* const alibi_mode_order[3] = {"pre_qk", "post_qk", "pre_qk_invariant"};

/* Fill `s` for config index `idx`. Returns 0 on success, -1 on unknown idx. */
static int make_spec(int idx, rocke_attention_tiled_2d_spec_t* s)
{
    *s = rocke_attention_tiled_2d_spec_default();
    switch(idx)
    {
    case 0:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "bf16";
        s->use_sinks = true;
        s->sliding_window = 2048;
        s->has_softcap = false;
        break;
    case 1:
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "fp16";
        s->use_sinks = true;
        s->sliding_window = 0;
        s->has_softcap = true;
        break;
    case 2:
        s->head_size = 64;
        s->block_size = 128;
        s->num_query_heads = 16;
        s->num_kv_heads = 4;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 4096;
        s->has_softcap = false;
        break;
    case 3:
        s->head_size = 128;
        s->block_size = 64;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "fp16";
        s->use_sinks = true;
        s->sliding_window = 2048;
        s->has_softcap = true;
        break;
    case 4:
        s->head_size = 256;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        break;
    case 5: /* gfx942 bf16 D128 small-tile double-K (landed prefill lever). */
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 8;
        s->num_kv_heads = 1;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_warps = 2;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 32;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_k_single_buffer = false;
        break;
    case 6: /* cfg5 + use_agpr_alloc_zero (ck83 Fix-A residency lever). */
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 8;
        s->num_kv_heads = 1;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_warps = 2;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 32;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_k_single_buffer = false;
        s->use_agpr_alloc_zero = true;
        break;
    case 7: /* Selector spec for bf16 D128 decode with i64 K/V addressing. */
        s->head_size = 128;
        s->block_size = 16;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 256;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 2;
        s->use_register_pv = true;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_i64_kv_addr = true;
        break;
    case 8: /* i64 K/V, four warps, two pages per tile. */
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 256;
        s->num_warps = 4;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 2;
        s->use_register_pv = true;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_i64_kv_addr = true;
        break;
    case 9: /* i64 K/V, one page per tile. */
        s->head_size = 128;
        s->block_size = 64;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 256;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 2;
        s->use_register_pv = true;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_i64_kv_addr = true;
        break;
    case 10: /* cfg7 with K copied by global_load_lds. */
        s->head_size = 128;
        s->block_size = 16;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 256;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 2;
        s->use_register_pv = true;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_i64_kv_addr = true;
        s->use_global_load_lds_k = true;
        break;
    /* head_size=192 MHA prefill selector spec */
    case 11:
        s->head_size = 192;
        s->block_size = 16;
        s->num_query_heads = 96;
        s->num_kv_heads = 96;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 1;
        s->num_warps = 2;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 2;
        s->use_register_pv = true;
        s->has_tile_size = true;
        s->tile_size = 32;
        break;
    /* head_size=192 MHA prefill selector spec (wide flash geometry) */
    case 12:
        s->head_size = 192;
        s->block_size = 16;
        s->num_query_heads = 96;
        s->num_kv_heads = 96;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 1;
        s->num_warps = 2;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 2;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->block_m_per_warp = 32;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_k_single_buffer = true;
        s->kv_cache_policy = "all";
        break;
    case 13: /* cfg5 + emit_lse (transposed-x8, 16 slots, slot 0 stored). */
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 8;
        s->num_kv_heads = 1;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_warps = 2;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 32;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_k_single_buffer = false;
        s->emit_lse = true;
        break;
    case 14: /* emit_lse, transposed-x8 one-slot state, NQK=6. */
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 12;
        s->num_kv_heads = 2;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_warps = 2;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 32;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_k_single_buffer = false;
        s->emit_lse = true;
        break;
    case 15: /* emit_lse, non-transposed x8 Acc_lds epilogue, NQK=6. */
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 12;
        s->num_kv_heads = 2;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_warps = 2;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 32;
        s->use_mfma_32x32x8 = true;
        s->emit_lse = true;
        break;
    case 16: /* emit_lse, striped16 epilogue, NQK=6. */
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 12;
        s->num_kv_heads = 2;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->emit_lse = true;
        break;
    case 17: /* emit_lse, striped16, two atoms per warp, q-major grid. */
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->block_m_per_warp = 32;
        s->use_q_major_grid = true;
        s->emit_lse = true;
        break;
    case 18: /* cfvst on the bf16 D64 GQA 32/8 prefill geometry, i32 K/V. */
    case 19: /* cfg18 with i64 K/V addressing. */
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_warps = 4;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_conflict_free_v_store = true;
        s->use_i64_kv_addr = (idx == 19);
        break;

    case 20: /* D64 fp16 flash prefill, transposed VALU stack, non-ring. */
        s->head_size = 64;
        s->block_size = 64;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "fp16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 1;
        s->num_warps = 4;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 2;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->block_m_per_warp = 32;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_invariant_hoist = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_mask_limit = true;
        s->use_conflict_free_v_store = true;
        s->use_q_direct_global = true;
        s->kv_cache_policy = "all";
        break;

    case 21: /* D128 bf16 wide flash (nw2, single-buffered K), VALU stack. */
        s->head_size = 128;
        s->block_size = 64;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 1;
        s->num_warps = 2;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 2;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->block_m_per_warp = 32;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_invariant_hoist = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_mask_limit = true;
        s->use_k_single_buffer = true;
        s->kv_cache_policy = "all";
        break;

    case 22: /* mask-limit from per-iter invariants, sinks, NQK=6. */
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 12;
        s->num_kv_heads = 2;
        s->dtype = "bf16";
        s->use_sinks = true;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_warps = 4;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_mask_limit = true;
        break;

    case 23: /* invariant hoist alone + sinks + QQ bias + sliding window. */
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 8;
        s->num_kv_heads = 1;
        s->dtype = "bf16";
        s->use_sinks = true;
        s->sliding_window = 1024;
        s->has_softcap = false;
        s->use_alibi = false;
        s->use_qq_bias = true;
        s->num_warps = 2;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 32;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_invariant_hoist = true;
        break;

    case 24: /* hoist + mask-once (hoist wins), ALiBi, softcap, NQK=6. */
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 12;
        s->num_kv_heads = 2;
        s->dtype = "fp16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = true;
        s->use_alibi = true;
        s->num_warps = 4;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_invariant_hoist = true;
        s->use_transposed_mask_once = true;
        break;

    case 25: /* plain transposed + ALiBi: inline per-tile slope load. */
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "fp16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->use_alibi = true;
        s->num_warps = 4;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        break;

    case 26: /* D64 fp16 ring: depth 3, 16-wide slices, drain on slot reuse. */
        s->head_size = 64;
        s->block_size = 64;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "fp16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 1;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 2;
        s->num_warps = 4;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_conflict_free_v_store = true;
        s->use_k_sliced_ring = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_invariant_hoist = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_mask_limit = true;
        s->k_slice_hd = 16;
        s->use_q_direct_global = true;
        s->kv_cache_policy = "all";
        break;

    case 27: /* D128 fp16 depth-2 ring, 32-wide slices. */
        s->head_size = 128;
        s->block_size = 64;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "fp16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 1;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 2;
        s->num_warps = 4;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_conflict_free_v_store = true;
        s->use_k_sliced_ring = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_invariant_hoist = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_mask_limit = true;
        s->ring_depth = 2;
        s->kv_cache_policy = "all";
        break;

    case 28: /* D128 bf16 depth-3 ring, CK LdsSeq slot map. */
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_warps = 4;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_conflict_free_v_store = true;
        s->use_k_sliced_ring = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_invariant_hoist = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_mask_limit = true;
        s->use_k_sliced_ldsseq = true;
        break;

    case 29: /* D64 bf16 depth-3 ring, 2 groups, LdsSeq, sinks, iglp. */
        s->head_size = 64;
        s->block_size = 16;
        s->num_query_heads = 16;
        s->num_kv_heads = 2;
        s->dtype = "bf16";
        s->use_sinks = true;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_warps = 4;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_conflict_free_v_store = true;
        s->use_k_sliced_ring = true;
        s->use_k_sliced_ldsseq = true;
        s->use_iglp_opt = true;
        break;

    case 30: /* D128 fp16 depth-3 ring, plain transposed, softcap + SW. */
        s->head_size = 128;
        s->block_size = 64;
        s->num_query_heads = 8;
        s->num_kv_heads = 8;
        s->dtype = "fp16";
        s->use_sinks = false;
        s->sliding_window = 512;
        s->has_softcap = true;
        s->num_warps = 4;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_conflict_free_v_store = true;
        s->use_k_sliced_ring = true;
        break;

    case 31: /* Causal mask phase split on the D64 fp16 mask-limit flash spec (the. */
        s->head_size = 64;
        s->block_size = 64;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "fp16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 1;
        s->num_warps = 4;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 2;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->block_m_per_warp = 32;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_invariant_hoist = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_mask_limit = true;
        s->use_conflict_free_v_store = true;
        s->use_q_direct_global = true;
        s->kv_cache_policy = "all";
        s->use_causal_mask_phase_split = true;
        break;

    case 32: /* Causal mask phase split on the narrow 16x16 path, sinks + softcap. */
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = true;
        s->sliding_window = 0;
        s->has_softcap = true;
        s->use_causal_mask_phase_split = true;
        break;

    case 33: /* Causal mask phase split on the D128 fp16 depth-2 ring flash spec. */
        s->head_size = 128;
        s->block_size = 64;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "fp16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 1;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 2;
        s->num_warps = 4;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_conflict_free_v_store = true;
        s->use_k_sliced_ring = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_invariant_hoist = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_mask_limit = true;
        s->ring_depth = 2;
        s->kv_cache_policy = "all";
        s->use_causal_mask_phase_split = true;
        break;

    case 34: /* Causal mask phase split with a sliding window: guarded off (one loop). */
        s->head_size = 64;
        s->block_size = 128;
        s->num_query_heads = 16;
        s->num_kv_heads = 4;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 4096;
        s->has_softcap = false;
        s->use_causal_mask_phase_split = true;
        break;

    case 35: /* V read straight from HBM on the plain transposed-x8 PV. */
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "fp16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->use_alibi = true;
        s->num_warps = 4;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_v_hbm_direct = true;
        break;

    case 36: /* V read straight from HBM on the narrow 16x16 PV. */
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 16;
        s->num_kv_heads = 4;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->use_v_hbm_direct = true;
        break;

    case 37: /* V read straight from HBM on the transposed-x8 conflict-free-V PV. */
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "fp16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_warps = 4;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_conflict_free_v = true;
        s->use_v_hbm_direct = true;
        break;

    case 38: /* V read straight from HBM on the D128 bf16 wide flash spec. */
        s->head_size = 128;
        s->block_size = 64;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 1;
        s->num_warps = 2;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 2;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->block_m_per_warp = 32;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_invariant_hoist = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_mask_limit = true;
        s->use_k_single_buffer = true;
        s->kv_cache_policy = "all";
        s->use_v_hbm_direct = true;
        break;

    case 39: /* V read straight from HBM with the causal mask phase split and sinks. */
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "fp16";
        s->use_sinks = true;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_warps = 4;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_v_hbm_direct = true;
        s->use_causal_mask_phase_split = true;
        break;

    case 40: /* D64 fp16 depth-3 ring with i64 K/V addressing. */
        s->head_size = 64;
        s->block_size = 16;
        s->dtype = "fp16";
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 1;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 2;
        s->num_warps = 4;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_conflict_free_v_store = true;
        s->use_k_sliced_ring = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_invariant_hoist = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_mask_limit = true;
        s->k_slice_hd = 16;
        s->use_q_direct_global = true;
        s->kv_cache_policy = "all";
        s->use_i64_kv_addr = true;
        break;

    case 41: /* D128 fp16 depth-2 ring with i64 K/V addressing. */
        s->head_size = 128;
        s->block_size = 64;
        s->dtype = "fp16";
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 1;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 2;
        s->num_warps = 4;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_conflict_free_v_store = true;
        s->use_k_sliced_ring = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_invariant_hoist = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_mask_limit = true;
        s->ring_depth = 2;
        s->kv_cache_policy = "all";
        s->use_i64_kv_addr = true;
        break;

    case 42: /* D64 bf16 depth-3 ring, i64 K/V, K by global_load_lds. */
        s->head_size = 64;
        s->block_size = 32;
        s->dtype = "bf16";
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 1;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 2;
        s->num_warps = 4;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_conflict_free_v_store = true;
        s->use_k_sliced_ring = true;
        s->k_slice_hd = 16;
        s->use_q_direct_global = true;
        s->kv_cache_policy = "all";
        s->use_i64_kv_addr = true;
        s->use_global_load_lds_k = true;
        break;

    case 43: /* D128 fp16 depth-3 ring, 8-wide slices, i64 K/V. */
        s->head_size = 128;
        s->block_size = 32;
        s->dtype = "fp16";
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 1;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 2;
        s->num_warps = 4;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_conflict_free_v_store = true;
        s->use_k_sliced_ring = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_invariant_hoist = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_mask_limit = true;
        s->k_slice_hd = 8;
        s->kv_cache_policy = "all";
        s->use_i64_kv_addr = true;
        break;

    case 44: /* bf16 D64 h64/kv8 fast paged-KV descriptor. */
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = true;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_warps = 4;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_mask_limit = true;
        s->use_fast_paged_kv_desc = true;
        break;

    case 45: /* mask-limit path with the early-V schedule. */
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 12;
        s->num_kv_heads = 2;
        s->dtype = "bf16";
        s->use_sinks = true;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_warps = 4;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_mask_limit = true;
        s->use_early_v_schedule = true;
        break;

    case 46: /* depth-3 ring, unsplit conflict-free V store. */
        s->head_size = 128;
        s->block_size = 64;
        s->num_query_heads = 8;
        s->num_kv_heads = 8;
        s->dtype = "fp16";
        s->use_sinks = false;
        s->sliding_window = 512;
        s->has_softcap = true;
        s->num_warps = 4;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_conflict_free_v_store = true;
        s->use_k_sliced_ring = true;
        s->use_conflict_free_v_store_split = false;
        break;

    case 47: /* conflict-free V, CK V-LDS layout, V via LDS. */
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 12;
        s->num_kv_heads = 2;
        s->dtype = "bf16";
        s->use_sinks = true;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_warps = 4;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_mask_limit = true;
        s->use_conflict_free_v = true;
        break;

    case 48: /* conflict-free V, plain V-LDS layout. */
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 12;
        s->num_kv_heads = 2;
        s->dtype = "bf16";
        s->use_sinks = true;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_warps = 4;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_mask_limit = true;
        s->use_conflict_free_v = true;
        s->use_conflict_free_v_ck_vlds = false;
        break;

    case 49: /* depth-3 ring, QK/PV sched_group_barrier. */
        s->head_size = 128;
        s->block_size = 64;
        s->num_query_heads = 8;
        s->num_kv_heads = 8;
        s->dtype = "fp16";
        s->use_sinks = false;
        s->sliding_window = 512;
        s->has_softcap = true;
        s->num_warps = 4;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_conflict_free_v_store = true;
        s->use_k_sliced_ring = true;
        s->use_qk_pv_sched_group_barrier = true;
        break;

    case 50: /* bf16 D128 decode on the Q-major grid. */
        s->head_size = 128;
        s->block_size = 16;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 256;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 2;
        s->use_register_pv = true;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_i64_kv_addr = true;
        s->use_q_major_grid = true;
        break;

    case 51:
        /* Additive bias on gfx942; both engines reject it (BOTH_REJECTED). */
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "bf16";
        s->use_sinks = true;
        s->sliding_window = 2048;
        s->has_softcap = false;
        s->use_additive_bias = true;
        break;
    case 52: /* Fast paged-KV descriptor (bounded V tail per call). */
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_warps = 4;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_fast_paged_kv_desc = true;
        break;
    case 53: /* Page copies whose copy spans pages (blocks from the wave). */
        s->head_size = 32;
        s->block_size = 16;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 2;
        s->num_warps = 8;
        s->has_tile_size = true;
        s->tile_size = 64;
        break;
    case 54: /* cfg53 with i64 K/V. */
        make_spec(53, s);
        s->use_i64_kv_addr = true;
        break;
    case 55: /* cfg11 with i64 K/V (mid-row copies, per-page resource). */
        make_spec(11, s);
        s->use_i64_kv_addr = true;
        break;
    case 56: /* cfg5 with Q read from global memory (K stays in K_lds). */
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 8;
        s->num_kv_heads = 1;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_warps = 2;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 32;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_k_single_buffer = false;
        s->use_q_direct_global = true;
        break;
    case 57: /* cfg5 with K read from global memory (K_lds stub, direct Q). */
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 8;
        s->num_kv_heads = 1;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_warps = 2;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 32;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_k_single_buffer = false;
        s->use_k_hbm_direct = true;
        break;
    case 58: /* fp16 D64, four warps, sinks, K read from global memory. */
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "fp16";
        s->use_sinks = true;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_warps = 4;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_k_hbm_direct = true;
        break;
    case 59: /* bf16 D128 one-slot K stub, one-slot softmax state, K from global memory. */
        s->head_size = 128;
        s->block_size = 64;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 1;
        s->num_warps = 2;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 2;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->block_m_per_warp = 32;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_mask_once = true;
        s->use_k_single_buffer = true;
        s->kv_cache_policy = "all";
        s->use_k_hbm_direct = true;
        break;
    case 60: /* cfg57 with V from global memory too: neither K nor V takes page copies. */
        make_spec(57, s);
        s->use_v_hbm_direct = true;
        break;
    case 61: /* ALiBi, per-row hoist, GQA with 24 heads. */
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 24;
        s->num_kv_heads = 6;
        s->dtype = "fp16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->use_alibi = true;
        break;
    case 62: /* ALiBi, transposed x8 per-iter slope (mask-once). */
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "fp16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->use_alibi = true;
        s->num_warps = 2;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_mask_once = true;
        break;
    /* cfg63-65: each ALiBi arm on the x8 k1buf mask-limit softmax (bf16 D128),
     * cfg66 its D64 default; cfg67: x8 cfvst fp16 D128 default arm; cfg73: the
     * k1buf default + LSE (refused). */
    case 63:
    case 64:
    case 65:
    case 66:
    case 67:
    case 73:
        s->head_size = idx == 66 ? 64 : 128;
        s->block_size = 64;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = idx == 67 ? "fp16" : "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->use_alibi = true;
        s->num_seqs = 1;
        s->num_warps = idx == 67 ? 4 : 2;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 2;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->block_m_per_warp = 32;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_invariant_hoist = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_mask_limit = true;
        s->use_k_single_buffer = idx != 67;
        s->use_conflict_free_v_store = idx == 67;
        s->kv_cache_policy = "all";
        s->emit_lse = idx == 73;
        if(idx <= 65)
            s->alibi_mode = alibi_mode_order[idx - 63];
        break;
    /* cfg68: register-P D128 default arm; cfg70-72: each arm on the 16x16 path
     * (fp16 D128); cfg79: its default arm. */
    case 68:
    case 70:
    case 71:
    case 72:
    case 79:
        s->head_size = 128;
        s->block_size = 64;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = idx == 68 ? "bf16" : "fp16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->use_alibi = true;
        s->num_seqs = 1;
        s->num_warps = 2;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 2;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_register_pv = idx == 68;
        if(idx >= 70 && idx <= 72)
            s->alibi_mode = alibi_mode_order[idx - 70];
        break;
    case 69: /* register-P D256 mw32, pre_qk. */
        s->head_size = 256;
        s->block_size = 16;
        s->num_query_heads = 16;
        s->num_kv_heads = 2;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->use_alibi = true;
        s->num_seqs = 1;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 2;
        s->use_register_pv = true;
        s->has_tile_size = true;
        s->tile_size = 32;
        s->block_m_per_warp = 32;
        s->alibi_mode = "pre_qk";
        break;
    /* cfg75-76: the x8 k1buf spec dispatch picks for bf16 D192 at block_size 64
     * (full-mask transposed softmax, inline per-lane slope): 75 the per-score
     * add, 76 post_qk. */
    case 75:
    case 76:
        s->head_size = 192;
        s->block_size = 64;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->use_alibi = true;
        s->num_seqs = 1;
        s->num_warps = 2;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 2;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->block_m_per_warp = 32;
        s->use_mfma_32x32x8 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_k_single_buffer = true;
        s->kv_cache_policy = "all";
        if(idx == 76)
            s->alibi_mode = "post_qk";
        break;
    case 74: /* cfg62 (x8 mask-once, no mask limit) with pre_qk_invariant. */
        make_spec(62, s);
        s->alibi_mode = "pre_qk_invariant";
        break;
    /* cfg77-78: pre_qk_invariant on register-P (cfg68) and cfg63's spec with
     * sinks (refused). */
    case 77:
        make_spec(68, s);
        s->alibi_mode = "pre_qk_invariant";
        break;
    case 78:
        make_spec(63, s);
        s->use_sinks = true;
        s->alibi_mode = "pre_qk_invariant";
        break;
    case 80: /* cfg61 at block 64: the 16x16 default arm (post_qk). */
        make_spec(61, s);
        s->block_size = 64;
        break;
    /* cfg81-82: the K-sliced rings dispatch builds for ALiBi: cfg26 (D64, the
     * pre_qk_invariant default) and cfg27 (fp16 D128 depth 2, pre_qk). */
    case 81:
    case 82:
        make_spec(idx == 81 ? 26 : 27, s);
        s->use_alibi = true;
        break;
    /* cfg83: post_score on register-P (cfg68), the arm cfg68/69/77 leave out. */
    case 83:
        make_spec(68, s);
        s->alibi_mode = "post_score";
        break;
    default:
        return -1;
    }
    return 0;
}

int main(int argc, char** argv)
{
    rocke_parity_stdio_binary();
    if(argc < 2)
    {
        fprintf(stderr, "usage: %s <config_index>\n", argv[0]);
        return 2;
    }
    int idx = atoi(argv[1]);

    rocke_attention_tiled_2d_spec_t s;
    if(make_spec(idx, &s) != 0)
    {
        fprintf(stderr, "unknown config index %d\n", idx);
        return 1;
    }

    rocke_ir_builder_t b;
    rocke_kernel_def_t* kernel
        = rocke_build_unified_attention_2d_tiled_scalar_new(&b, &s, "gfx942");
    if(!kernel)
    {
        fprintf(stderr, "build failed: err=%s\n", b.err);
        rocke_ir_builder_free(&b);
        return 1;
    }

    const char* mode = (argc > 2) ? argv[2] : "ll";

    if(strcmp(mode, "ll") == 0)
    {
        char* llvm_text = NULL;
        rocke_status_t st
            = rocke_lower_kernel_to_llvm(kernel, ROCKE_LLVM_FLAVOR_AUTO, "gfx942", &llvm_text);
        if(st != ROCKE_OK || !llvm_text)
        {
            fprintf(stderr, "lower failed: status=%d\n", (int)st);
            rocke_ir_builder_free(&b);
            return 1;
        }
        fputs(llvm_text, stdout);
        free(llvm_text);
    }
    else if(strcmp(mode, "ir") == 0)
    {
        char* t = NULL;
        rocke_status_t st = rocke_ir_serialize(kernel, &t);
        if(st != ROCKE_OK || !t)
        {
            fprintf(stderr, "ir_serialize failed: status=%d\n", (int)st);
            rocke_ir_builder_free(&b);
            return 1;
        }
        fputs(t, stdout);
        free(t);
    }
    else if(strcmp(mode, "verify") == 0)
    {
        rocke_diag_t* d = NULL;
        size_t n = 0;
        rocke_verify(kernel, &d, &n);
        for(size_t i = 0; i < n; i++)
        {
            char* s = rocke_diag_to_string(&d[i]);
            if(s)
            {
                puts(s);
                free(s);
            }
        }
        rocke_diags_free(d, n);
    }
    else
    {
        fprintf(stderr, "unknown mode %s\n", mode);
        rocke_ir_builder_free(&b);
        return 2;
    }

    rocke_ir_builder_free(&b);
    return 0;
}
