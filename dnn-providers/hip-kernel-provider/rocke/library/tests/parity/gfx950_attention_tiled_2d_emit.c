/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * tests/parity/gfx950_attention_tiled_2d_emit.c -- C-side emitter for the gfx950
 * WIDE-ATOM tiled-2D unified-attention parity harness.
 *
 * Selects one of the sampled configs by argv[1], fills a
 * rocke_attention_tiled_2d_spec_t identically to the Python emitter
 * gfx950_attention_tiled_2d_emit.py, builds the kernel via
 * rocke_gfx950_build_unified_attention_2d_tiled_new(&b, &spec, "gfx950"), lowers it
 * with rocke_lower_kernel_to_llvm(kernel, AUTO, "gfx950", ...) and prints the .ll
 * to stdout for byte comparison.
 *
 * The config table is kept IN LOCKSTEP with the Python emitter's _CONFIGS dict
 * (same index -> same UnifiedAttention2DTiledSpec). This is the "edge /
 * feature-flag" cluster: minimal dims, GQA ratios, and every feature-flag path.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "parity_stdio.h"
#include "rocke/instance_gfx950_attention_tiled_2d.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

/* Fill `s` for config index `idx`. Returns 0 on success, -1 on unknown idx. */
static int make_spec(int idx, rocke_attention_tiled_2d_spec_t* s)
{
    *s = rocke_attention_tiled_2d_spec_default();
    switch(idx)
    {
    /* --- idx0-4: minimal dims, block_size=16, head_size {64,128,256}, GQA --- */
    case 0:
        s->head_size = 64;
        s->block_size = 16;
        s->num_query_heads = 1;
        s->num_kv_heads = 1;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        break;
    case 1:
        s->head_size = 128;
        s->block_size = 16;
        s->num_query_heads = 1;
        s->num_kv_heads = 1;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        break;
    case 2:
        s->head_size = 256;
        s->block_size = 16;
        s->num_query_heads = 1;
        s->num_kv_heads = 1;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        break;
    case 3:
        s->head_size = 64;
        s->block_size = 16;
        s->num_query_heads = 16;
        s->num_kv_heads = 1;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        break;
    case 4:
        s->head_size = 64;
        s->block_size = 16;
        s->num_query_heads = 2;
        s->num_kv_heads = 1;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        break;

    /* --- idx5-14: baseline dtype / mask / head-size / block-size variety --- */
    case 5:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        break;
    case 6:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "fp16";
        s->use_sinks = true;
        s->sliding_window = 2048;
        s->has_softcap = true;
        break;
    case 7:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "bf16";
        s->use_sinks = true;
        s->sliding_window = 1;
        s->has_softcap = false;
        break;
    case 8:
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "fp16";
        s->use_sinks = true;
        s->sliding_window = 0;
        s->has_softcap = true;
        break;
    case 9:
        s->head_size = 256;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        break;
    case 10:
        s->head_size = 64;
        s->block_size = 64;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        break;
    case 11:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 7;
        s->num_kv_heads = 7;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        break;
    case 12:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        break;
    case 13:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 40;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        break;
    case 14:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 128;
        s->num_kv_heads = 1;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        break;

    /* --- idx15: QQ-bias feature flag --- */
    case 15:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->use_qq_bias = true;
        break;

    /* --- idx16,17: ALiBi / composite mask features --- */
    case 16:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->use_alibi = true;
        break;
    case 17:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "fp16";
        s->use_sinks = true;
        s->sliding_window = 512;
        s->has_softcap = true;
        s->use_alibi = true;
        s->use_qq_bias = true;
        break;

    /* --- idx18: num_warps=8 (BLOCK_M=128), no tile_size --- */
    case 18:
        s->head_size = 64;
        s->block_size = 64;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_warps = 8;
        break;

    /* --- idx19-26: num_warps / tile_size / waves_per_eu / num_seqs --- */
    case 19:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_warps = 2;
        break;
    case 20:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_warps = 4;
        break;
    case 21:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->has_tile_size = true;
        s->tile_size = 64;
        break;
    case 22:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->has_tile_size = true;
        s->tile_size = 128;
        break;
    case 23:
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "fp16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_warps = 2;
        s->has_tile_size = true;
        s->tile_size = 128;
        break;
    case 24:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 2;
        break;
    case 25:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 1;
        break;
    case 26:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 257;
        break;

    /* --- idx27: fp8 KV cache with native fp8 PV MFMA --- */
    case 27:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->kv_storage_dtype = "fp8e4m3";
        s->use_fp8_mfma_pv = true;
        break;

    /* --- idx28: 64-bit paged-KV addressing --- */
    case 28:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->use_i64_kv_addr = true;
        break;

    /* --- idx29: register-PV bf16 path --- */
    case 29:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->use_register_pv = true;
        break;

    /* --- idx30-32: fp8 KV (dequant), fp8 QK MFMA, mfma_32x32 base --- */
    case 30:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->kv_storage_dtype = "fp8e4m3";
        break;
    case 31:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->kv_storage_dtype = "fp8e4m3";
        s->use_fp8_mfma_qk = true;
        break;
    case 32:
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "fp16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->use_mfma_32x32 = true;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        break;

    /* --- idx33-35: transposed 32x32 + scalar-state + invariant-hoist +
     *     mask-once + grouped-KV2 softmax stack (bf16, 32-row warp slice) --- */
    case 33:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_invariant_hoist = true;
        s->use_transposed_mask_once = true;
        s->use_grouped_kv2_softmax = true;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        break;
    case 34:
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_invariant_hoist = true;
        s->use_transposed_mask_once = true;
        s->use_grouped_kv2_softmax = true;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        break;
    case 35:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_invariant_hoist = true;
        s->use_transposed_mask_once = true;
        s->use_grouped_kv2_softmax = true;
        s->num_warps = 4;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        break;

    /* --- idx36: early-V schedule --- */
    case 36:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->use_early_v_schedule = true;
        break;

    /* --- idx37: fast paged-KV descriptor (bf16 h64kv8 HD=64 BS=32 T=64 nw=4) --- */
    case 37:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_warps = 4;
        s->block_m_per_warp = 16;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_fast_paged_kv_desc = true;
        break;

    /* --- idx38-41: transposed 32x32 + half-local-PV (hlpv) reschedule.
     *     hlpv requires use_transposed_qk_32x32; d64/d128 x fp16/bf16. --- */
    case 38:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_half_local_pv = true;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        break;
    case 39:
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_half_local_pv = true;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        break;
    case 40:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "fp16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_half_local_pv = true;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        break;
    case 41:
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "fp16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_half_local_pv = true;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        break;

    /* --- idx42: exact provider build_sdpa_tiled hlpv shape (combo multi_batch
     *     GQA-8 h64kv8 bf16: the shape the provider prefill path routes to). --- */
    case 42:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 2;
        s->num_warps = 4;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_half_local_pv = true;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        break;

    /* idx43-49: gfx950 PRODUCTION combo knobs (mirrors the .py). */
    case 43:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_warps = 4;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_invariant_hoist = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_mask_limit = true;
        s->use_mfma32_skip_legacy_qreg = true;
        s->use_transposed_half_local_pv = true;
        s->use_fast_paged_kv_desc = true;
        break;
    case 44:
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_warps = 4;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_invariant_hoist = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_mask_limit = true;
        s->use_mfma32_skip_legacy_qreg = true;
        s->use_transposed_half_local_pv = true;
        break;
    case 45:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "fp16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_warps = 4;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_invariant_hoist = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_mask_limit = true;
        s->use_mfma32_skip_legacy_qreg = true;
        s->use_transposed_half_local_pv = true;
        break;
    case 46:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_warps = 2;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_invariant_hoist = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_mask_limit = true;
        s->use_mfma32_skip_legacy_qreg = true;
        break;
    case 47:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_warps = 4;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_mask_limit = true;
        s->use_transposed_half_local_pv = true;
        s->use_early_v_schedule = true;
        break;
    case 48:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_warps = 4;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_grouped_kv2_softmax = true;
        break;
    case 49:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 1;
        s->num_warps = 4;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_invariant_hoist = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_mask_limit = true;
        s->use_mfma32_skip_legacy_qreg = true;
        s->use_transposed_half_local_pv = true;
        s->use_early_v_schedule = true;
        break;
    /* idx50: lever-3 sched_barrier on the single-batch d128 combo (nw=1). */
    case 50:
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 1;
        s->num_warps = 1;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_invariant_hoist = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_mask_limit = true;
        s->use_mfma32_skip_legacy_qreg = true;
        s->use_transposed_half_local_pv = true;
        s->use_sched_barrier = true;
        break;
    /* idx51: #66 small-tile d128 2-WG/CU win path (tile_size=32 on the combo,
     * num_warps=2). Pure existing code path -> must be C/Python byte-identical. */
    case 51:
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 1;
        s->num_warps = 2;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 32;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_invariant_hoist = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_mask_limit = true;
        s->use_mfma32_skip_legacy_qreg = true;
        s->use_transposed_half_local_pv = true;
        break;
    /* idx52 (renumbered from 53; kept contiguous so the gate does not stop
     * early on a hole; the ring-3 config is idx93): #69 K single-buffer
     * at T=64 -- the d128 long-context 2-WG/CU win. tile_size=64 +
     * use_k_single_buffer (K_lds 2->1 slot, next-K deferred to after the PV-wait
     * barrier). Ported to the gfx950 C twin -> must be C/Python byte-identical. */
    case 52:
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 1;
        s->num_warps = 2;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_k_single_buffer = true;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_invariant_hoist = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_mask_limit = true;
        s->use_mfma32_skip_legacy_qreg = true;
        s->use_transposed_half_local_pv = true;
        break;

    /* idx53: production nw=4 softmax<->MFMA interleave config (idx52 +
       use_softmax_mfma_interleave mode 1 + num_warps=4). Emits one iglp_opt(1)
       after the iter-start K drain; ported in kv_body_qk_softmax.cpp, so it MUST
       be C/Python byte-identical. Kept in lockstep with the Python _CONFIGS. */
    case 53:
        s->head_size = 128;
        s->block_size = 64;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 1;
        s->num_warps = 4;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 128;
        s->use_k_single_buffer = true;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_invariant_hoist = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_mask_limit = true;
        s->use_mfma32_skip_legacy_qreg = true;
        s->use_transposed_half_local_pv = true;
        s->use_softmax_mfma_interleave = true;
        s->softmax_interleave_mode = 1;
        break;

    /* fp16 + sinks combo (D64/b32/GQA-8): shipping spec for the fp16-sink combo
     * path -- exactly what _tiled_spec_from_problem emits, incl.
     * use_transposed_mask_limit + skip_legacy_qreg. fp16 cannot set
     * use_fast_paged_kv_desc (bf16-only), so it stays off. */
    case 54:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "fp16";
        s->use_sinks = true;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 2;
        s->num_warps = 4;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_mask_limit = true;
        s->use_mfma32_skip_legacy_qreg = true;
        s->use_transposed_half_local_pv = true;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        break;

    /* bf16 + sinks combo (D64/b32/GQA-8): shipping spec for the bf16-sink combo
     * path. Same as case 54 but dtype=bf16, which additionally enables
     * use_fast_paged_kv_desc (bf16-only). */
    case 55:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = true;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 2;
        s->num_warps = 4;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_mask_limit = true;
        s->use_mfma32_skip_legacy_qreg = true;
        s->use_transposed_half_local_pv = true;
        s->use_fast_paged_kv_desc = true;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        break;

    /* FP8 K/V single-batch combo (sync-dequant loader feeding the transposed
     * 32x32 stack): d128 T64 and d64 T64, nw=4. */
    case 56:
        s->head_size = 128;
        s->block_size = 64;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 1;
        s->num_warps = 4;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 2;
        s->kv_storage_dtype = "fp8e4m3";
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_mask_limit = true;
        s->use_mfma32_skip_legacy_qreg = true;
        s->use_transposed_half_local_pv = true;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        break;
    case 57:
        s->head_size = 64;
        s->block_size = 64;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 1;
        s->num_warps = 4;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 2;
        s->kv_storage_dtype = "fp8e4m3";
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_mask_limit = true;
        s->use_mfma32_skip_legacy_qreg = true;
        s->use_transposed_half_local_pv = true;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        break;

    /* head_size=192 MHA prefill selector spec */
    case 58:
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
    /* head_size=192 single-batch combo prefill selector spec (T=64, softmax/MFMA interleave) */
    case 59:
        s->head_size = 192;
        s->block_size = 16;
        s->num_query_heads = 96;
        s->num_kv_heads = 96;
        s->dtype = "bf16";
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
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_half_local_pv = true;
        s->use_mfma32_skip_legacy_qreg = true;
        s->use_transposed_mask_limit = true;
        s->use_softmax_mfma_interleave = true;
        break;
    /* d128 single-batch sliding-window + sinks combo selector spec
     * (T=64, nw=4, transposed 32x32 + scalar state + half-local PV + interleave) */
    case 60:
        s->head_size = 128;
        s->block_size = 64;
        s->num_query_heads = 128;
        s->num_kv_heads = 8;
        s->dtype = "fp16";
        s->use_sinks = true;
        s->sliding_window = 128;
        s->has_softcap = false;
        s->num_seqs = 1;
        s->num_warps = 4;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 2;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->block_m_per_warp = 32;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_half_local_pv = true;
        s->use_softmax_mfma_interleave = true;
        break;
    /* d128 single-batch sinks (no window) full-combo selector spec
     * (T=2*block_size, K single buffer, softmax/MFMA interleave) */
    case 61:
        s->head_size = 128;
        s->block_size = 64;
        s->num_query_heads = 128;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = true;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 1;
        s->num_warps = 4;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 2;
        s->has_tile_size = true;
        s->tile_size = 128;
        s->block_m_per_warp = 32;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_half_local_pv = true;
        s->use_mfma32_skip_legacy_qreg = true;
        s->use_transposed_mask_limit = true;
        s->use_k_single_buffer = true;
        s->use_softmax_mfma_interleave = true;
        break;
    /* d64 single-batch sliding-window + sinks combo selector spec (long: early V; the
     * short-prefill V double buffer has no C twin yet) */
    case 62:
        s->head_size = 64;
        s->block_size = 64;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = true;
        s->sliding_window = 128;
        s->has_softcap = false;
        s->num_seqs = 1;
        s->num_warps = 4;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 2;
        s->has_tile_size = true;
        s->tile_size = 128;
        s->block_m_per_warp = 32;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_half_local_pv = true;
        s->use_early_v_schedule = true;
        break;
    /* Longest-first query blocks (D256/b16/GQA-8, two sequences): the reversed
     * grid-y decode reads total_q from cu_q[num_seqs]. */
    case 63:
        s->head_size = 256;
        s->block_size = 16;
        s->num_query_heads = 16;
        s->num_kv_heads = 2;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 2;
        s->use_qblock_reverse = true;
        break;

    /* --- idx64-67: emit_lse, one per epilogue store site, each an existing
     *     config plus emit_lse (lockstep with the Python _CONFIGS[64..67]).
     *     64: transposed32 scalar-state (55); 65: coalesced mfma32 (32);
     *     66: striped16 GQA-16 (3); 67: striped16 + ALiBi (5 + use_alibi). */
    case 64:
        make_spec(55, s);
        s->emit_lse = true;
        break;
    case 65:
        make_spec(32, s);
        s->emit_lse = true;
        break;
    case 66:
        make_spec(3, s);
        s->emit_lse = true;
        break;
    case 67:
        make_spec(5, s);
        s->use_alibi = true;
        s->emit_lse = true;
        break;
    /* cfg68: bf16 D64/b16 GQA-4 multi-batch: the shipping spec, whose one K/V copy per
     * tile (32 tokens) spans two pages, so each wave's page comes from the wave. */
    case 68:
        s->head_size = 64;
        s->block_size = 16;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 2;
        s->num_warps = 4;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 2;
        s->has_tile_size = true;
        s->tile_size = 32;
        s->block_m_per_warp = 32;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_half_local_pv = true;
        s->use_mfma32_skip_legacy_qreg = true;
        s->use_transposed_mask_limit = true;
        break;
    /* cfg69/70: page copies over 16 and 18 pages per tile (page ids read in place). */
    case 69:
        s->head_size = 64;
        s->block_size = 16;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 2;
        s->has_tile_size = true;
        s->tile_size = 256;
        s->block_m_per_warp = 32;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        break;
    case 70:
        s->head_size = 64;
        s->block_size = 16;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 2;
        s->has_tile_size = true;
        s->tile_size = 288;
        s->block_m_per_warp = 32;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        break;
    /* cfg71: bf16 D192/b16 one warp, the spec dispatch picks for short D192
     * prefill. One copy is 512 halves, 2 2/3 rows, so it is not a whole number
     * of tokens and each lane's position in its page is split per copy. */
    case 71:
        s->head_size = 192;
        s->block_size = 16;
        s->num_query_heads = 16;
        s->num_kv_heads = 2;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 4;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 2;
        s->use_register_pv = true;
        s->has_tile_size = true;
        s->tile_size = 32;
        break;

    /* --- idx72-74: lse_layout="head_major" at each store site (64-66 + head-major). */
    /* idx71 is cfg71 above (bf16 D192 one warp); these three sit after it. */
    case 72:
    case 73:
    case 74:
        make_spec(idx - 8, s);
        s->lse_head_major = true;
        break;

    /* --- idx75-76: fp8 K in LDS on each 32x32 QK path. */
    /* fp8 KV cache kept as raw fp8 in K_lds (use_fp8_mfma_qk) on the
     * non-transposed 32x32 QK path: K is read as fp8 and dequantized with
     * k_scale before the bf16 MFMA, as on the transposed path. */
    case 75:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->kv_storage_dtype = "fp8e4m3";
        s->use_fp8_mfma_qk = true;
        s->use_mfma_32x32 = true;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        break;
    /* The same fp8 K in LDS on the transposed 32x32 QK path, which reads K
     * through the same shared reader. */
    case 76:
        make_spec(75, s);
        s->use_transposed_qk_32x32 = true;
        break;

    /* ALiBi on the transposed 32x32 path without mask-once: the slope is
     * loaded inline per lane. Case 77 is the multi-batch fp16 D128 spec
     * _tiled_spec_from_problem selects, case 78 the bf16 combo spec (scalar
     * state, still no mask-once). Case 79 takes the hoisted slope. */
    case 77:
        s->head_size = 128;
        s->block_size = 16;
        s->num_query_heads = 8;
        s->num_kv_heads = 8;
        s->dtype = "fp16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->use_alibi = true;
        s->num_seqs = 4;
        s->num_warps = 4;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 2;
        s->has_tile_size = true;
        s->tile_size = 32;
        s->block_m_per_warp = 32;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_half_local_pv = true;
        break;

    case 78:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->use_alibi = true;
        s->num_seqs = 4;
        s->num_warps = 4;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 4;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->block_m_per_warp = 32;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_half_local_pv = true;
        s->use_mfma32_skip_legacy_qreg = true;
        s->use_fast_paged_kv_desc = true;
        break;

    case 79:
        s->head_size = 128;
        s->block_size = 16;
        s->num_query_heads = 8;
        s->num_kv_heads = 8;
        s->dtype = "fp16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->use_alibi = true;
        s->num_seqs = 4;
        s->num_warps = 4;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 2;
        s->has_tile_size = true;
        s->tile_size = 32;
        s->block_m_per_warp = 32;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_half_local_pv = true;
        s->use_transposed_invariant_hoist = true;
        s->use_transposed_mask_once = true;
        break;

    case 80:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 1;
        s->num_warps = 4;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 2;
        s->use_v_double_buffer = true;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->block_m_per_warp = 32;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_half_local_pv = true;
        s->use_mfma32_skip_legacy_qreg = true;
        s->use_transposed_mask_limit = true;
        s->use_fast_paged_kv_desc = true;
        break;

    case 81:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "fp16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 1;
        s->num_warps = 4;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 2;
        s->use_v_double_buffer = true;
        s->use_staggered_iter_wait = true;
        s->has_tile_size = true;
        s->tile_size = 128;
        s->block_m_per_warp = 32;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_half_local_pv = true;
        s->use_mfma32_skip_legacy_qreg = true;
        s->use_transposed_mask_limit = true;
        break;

    case 82:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 8;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 1;
        s->num_warps = 2;
        s->use_v_double_buffer = true;
        break;

    case 83:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 8;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 1;
        s->num_warps = 2;
        s->block_m_per_warp = 32;
        s->use_mfma_32x32 = true;
        s->use_v_double_buffer = true;
        s->use_staggered_iter_wait = true;
        break;

    case 84:
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 8;
        s->num_kv_heads = 8;
        s->dtype = "fp16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 1;
        s->num_warps = 1;
        s->use_v_double_buffer = true;
        s->use_early_v_schedule = true;
        s->use_sched_barrier = true;
        break;

    case 85:
        s->head_size = 256;
        s->block_size = 32;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 2;
        s->num_warps = 2;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 2;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->block_m_per_warp = 32;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_kq_lds_pad = true;
        s->kq_lds_pad_halves = 16;
        s->use_transposed_scalar_state = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_half_local_pv = true;
        s->use_transposed_mask_limit = true;
        s->use_k_single_buffer = true;
        s->use_q_direct_reg = true;
        s->use_softmax_mfma_interleave = true;
        s->softmax_interleave_mode = 2;
        s->use_mask_phase_split = true;
        break;

    case 86:
        s->head_size = 256;
        s->block_size = 32;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 2;
        s->num_warps = 2;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 2;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->block_m_per_warp = 32;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_kq_lds_pad = true;
        s->kq_lds_pad_halves = 16;
        s->use_transposed_scalar_state = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_half_local_pv = true;
        s->use_transposed_mask_limit = true;
        s->use_k_single_buffer = true;
        s->use_q_direct_reg = true;
        s->use_softmax_mfma_interleave = true;
        s->softmax_interleave_mode = 2;
        s->use_mask_phase_split = true;
        s->use_transposed_invariant_hoist = true;
        break;

    case 87:
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 2;
        s->num_warps = 4;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->block_m_per_warp = 32;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_half_local_pv = true;
        s->use_transposed_mask_limit = true;
        s->use_q_direct_reg = true;
        break;

    case 88:
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "fp16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 1;
        s->num_warps = 2;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->block_m_per_warp = 32;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_half_local_pv = true;
        s->use_transposed_mask_limit = true;
        s->use_k_single_buffer = true;
        s->use_kq_lds_pad = true;
        s->use_q_direct_reg = true;
        s->use_mask_phase_split = true;
        s->use_softmax_mfma_interleave = true;
        s->softmax_interleave_mode = 2;
        s->softmax_interleave_groups = 2;
        break;

    case 89:
        s->head_size = 256;
        s->block_size = 16;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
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
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_kq_lds_pad = true;
        s->kq_lds_pad_halves = 16;
        s->use_transposed_scalar_state = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_half_local_pv = true;
        s->use_transposed_mask_limit = true;
        s->use_k_single_buffer = true;
        s->use_q_direct_reg = true;
        s->use_softmax_mfma_interleave = true;
        s->softmax_interleave_mode = 2;
        s->use_mask_phase_split = true;
        break;

    case 90:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 2;
        s->num_warps = 4;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->block_m_per_warp = 32;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_half_local_pv = true;
        s->kv_storage_dtype = "fp8e4m3";
        s->use_fp8_mfma_qk = true;
        break;

    /* Q re-read and the depth-3 deep K prefetch ring. idx91 re-reads Q on the
     * transposed 32x32 combo, idx92 adds the grouped-KV2 second score tile,
     * idx93 is the d128 small-tile ring with the two-phase mask peel, idx94
     * combines both. */
    case 91:
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 2;
        s->num_warps = 4;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->block_m_per_warp = 32;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_half_local_pv = true;
        s->use_transposed_mask_limit = true;
        s->use_q_reread = true;
        break;

    case 92:
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_invariant_hoist = true;
        s->use_transposed_mask_once = true;
        s->use_grouped_kv2_softmax = true;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_q_reread = true;
        break;

    case 93:
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 1;
        s->num_warps = 4;
        s->has_tile_size = true;
        s->tile_size = 32;
        s->block_m_per_warp = 32;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_half_local_pv = true;
        s->use_transposed_mask_limit = true;
        s->use_mask_phase_split = true;
        s->kv_ring_depth = 3;
        break;

    case 94:
        s->head_size = 64;
        s->block_size = 16;
        s->num_query_heads = 16;
        s->num_kv_heads = 16;
        s->dtype = "fp16";
        s->use_sinks = true;
        s->sliding_window = 128;
        s->has_softcap = true;
        s->num_seqs = 2;
        s->num_warps = 2;
        s->has_tile_size = true;
        s->tile_size = 32;
        s->block_m_per_warp = 32;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_half_local_pv = true;
        s->kv_ring_depth = 3;
        s->use_q_reread = true;
        break;

    case 95: /* selector spec: single-batch fp16 D128 SW prefill combo. */
        s->head_size = 128;
        s->block_size = 16;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "fp16";
        s->use_sinks = false;
        s->sliding_window = 256;
        s->has_softcap = false;
        s->num_seqs = 1;
        s->num_warps = 4;
        s->has_waves_per_eu = true;
        s->waves_per_eu = 2;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->block_m_per_warp = 32;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_half_local_pv = true;
        s->use_softmax_mfma_interleave = true;
        break;

    case 96: /* config 50 with sched_barrier mask 8 (MFMA may cross). */
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 1;
        s->num_warps = 1;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_invariant_hoist = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_mask_limit = true;
        s->use_mfma32_skip_legacy_qreg = true;
        s->use_transposed_half_local_pv = true;
        s->use_sched_barrier = true;
        s->sched_barrier_mask = 8;
        break;

    case 97: /* top-left mask on the 16x16 body. */
        s->head_size = 64;
        s->block_size = 16;
        s->num_query_heads = 8;
        s->num_kv_heads = 2;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 2;
        s->causal_top_left = true;
        break;

    case 98: /* right_bound=5 + sliding window, MFMA 32x32. */
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 16;
        s->num_kv_heads = 4;
        s->dtype = "fp16";
        s->use_sinks = false;
        s->sliding_window = 64;
        s->has_softcap = false;
        s->num_warps = 2;
        s->use_mfma_32x32 = true;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->right_bound = 5;
        break;

    case 99: /* unbounded band, transposed 32x32 without mask-limit. */
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = true;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_seqs = 2;
        s->num_warps = 4;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->block_m_per_warp = 32;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_half_local_pv = true;
        s->right_bound = -1;
        break;

    case 100: /* top-left + right_bound=3 + sliding window, transposed hoist. */
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 128;
        s->has_softcap = true;
        s->num_seqs = 1;
        s->num_warps = 1;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_invariant_hoist = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_half_local_pv = true;
        s->causal_top_left = true;
        s->right_bound = 3;
        break;

    case 101: /* fp8 K/V cache with a top-left mask. */
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->kv_storage_dtype = "fp8e4m3";
        s->use_fp8_mfma_pv = true;
        s->causal_top_left = true;
        break;

    /* --- idx104-106: the band on the transposed mask-limit path. --- */
    case 102: /* config 44 (hoisted causal limit) with right_bound=4. */
        make_spec(44, s);
        s->right_bound = 4;
        break;

    case 103: /* config 46 unbounded. */
        make_spec(46, s);
        s->right_bound = -1;
        break;

    case 104: /* D256 fast path (config 83, mask phase split) unbounded. */
        make_spec(85, s);
        s->right_bound = -1;
        break;

    case 105: /* D256 fast path with top-left + right_bound=7. */
        make_spec(85, s);
        s->causal_top_left = true;
        s->right_bound = 7;
        break;

    case 106: /* config 46, per-iteration causal limit, top-left + right_bound=2. */
        make_spec(46, s);
        s->use_transposed_invariant_hoist = false;
        s->causal_top_left = true;
        s->right_bound = 2;
        break;

    case 107:
        /* Additive bias on the 16x16 path with two M atoms per warp (GQA). */
        s->head_size = 128;
        s->block_size = 16;
        s->num_query_heads = 16;
        s->num_kv_heads = 4;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->use_additive_bias = true;
        s->num_seqs = 3;
        s->num_warps = 2;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 32;
        break;
    case 108:
        /* Additive bias on the 16x16 path composed with ALiBi, QQ bias, softcap,
         * sinks and a sliding window (the ALiBi slope replaces the hoisted
         * query head). */
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "fp16";
        s->use_sinks = true;
        s->sliding_window = 512;
        s->has_softcap = true;
        s->use_alibi = true;
        s->use_qq_bias = true;
        s->use_additive_bias = true;
        break;
    case 109:
        /* Additive bias on the transposed 32x32 combo the selector builds for a
         * biased d64/b32/GQA-8 problem (mask-once and mask-limit off). */
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->use_additive_bias = true;
        s->num_seqs = 2;
        s->num_warps = 4;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_half_local_pv = true;
        s->use_mfma32_skip_legacy_qreg = true;
        s->use_fast_paged_kv_desc = true;
        break;
    case 110:
        /* Additive bias on the bare transposed 32x32 path with QQ bias. */
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 16;
        s->num_kv_heads = 4;
        s->dtype = "fp16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->use_qq_bias = true;
        s->use_additive_bias = true;
        s->num_warps = 2;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        break;

    /* idx141, 112: additive bias with paths that do not emit it; both engines
     * reject these (BOTH_REJECTED). */
    case 111:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->use_additive_bias = true;
        s->num_warps = 4;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_mask_once = true;
        break;
    case 112:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->use_additive_bias = true;
        s->use_register_pv = true;
        break;
    /* idx143-116: more additive-bias paths that do not emit it (BOTH_REJECTED).
     * 81/82 cover mask-once and register-PV; these four cover the remaining
     * rejections, see the Python emitter for why each one matters. */
    case 113:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->use_additive_bias = true;
        s->num_warps = 4;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_invariant_hoist = true;
        break;
    case 114:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->use_additive_bias = true;
        s->num_warps = 4;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = false;
        break;
    case 115:
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->use_additive_bias = true;
        s->num_warps = 4;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_grouped_kv2_softmax = true;
        break;
    case 116:
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 32;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->use_additive_bias = true;
        s->num_warps = 4;
        s->block_m_per_warp = 32;
        s->has_tile_size = true;
        s->tile_size = 64;
        s->use_mfma_32x32 = true;
        s->use_transposed_qk_32x32 = true;
        s->use_transposed_scalar_state = true;
        s->use_transposed_mask_once = true;
        s->use_transposed_mask_limit = true;
        s->use_mfma32_skip_legacy_qreg = true;
        s->use_transposed_half_local_pv = true;
        break;

    case 117: /* idx107 + emit_lse: bias params precede lse_ptr. */
        make_spec(107, s);
        s->emit_lse = true;
        break;

    /* --- idx118-122: K/V page copies (i64 page base, pages from the wave, one 64-token page per tile). */
    case 118: /* i64 K/V, two pages per tile, one page per copy (page copies, i64 page base). */
        s->head_size = 128;
        s->block_size = 16;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->has_tile_size = true;
        s->tile_size = 32;
        s->use_i64_kv_addr = true;
        break;
    case 119: /* cfg71 with i64 K/V (mid-row copies, i64 page base). */
        make_spec(71, s);
        s->use_i64_kv_addr = true;
        break;
    case 120: /* cfg68 with i64 K/V (pages from the wave, whole-row copies). */
        make_spec(68, s);
        s->use_i64_kv_addr = true;
        break;
    case 121: /* cfg59 with i64 K/V (pages from the wave, mid-row copies). */
        make_spec(59, s);
        s->use_i64_kv_addr = true;
        break;
    case 122: /* cfg48 with one 64-token page per tile (page base in soffset). */
        make_spec(48, s);
        s->block_size = 64;
        break;
    case 123: /* cfg85 with V double buffered: phase 1 still bounds V. */
        make_spec(85, s);
        s->use_k_single_buffer = false;
        s->use_v_double_buffer = true;
        break;

    /* --- idx124-140: use_exp2_fast on. Each row is an existing config with the knob
     * on (the Python emitter's _EXP2_FAST_BASES, in the same order). */
    case 124: /* 16x16, plain */
        make_spec(0, s);
        s->use_exp2_fast = true;
        break;
    case 125: /* 16x16, register-P */
        make_spec(29, s);
        s->use_exp2_fast = true;
        break;
    case 126: /* non-transposed 32x32 */
        make_spec(83, s);
        s->use_exp2_fast = true;
        break;
    case 127: /* transposed 32x32 */
        make_spec(38, s);
        s->use_exp2_fast = true;
        break;
    case 128: /* transposed 32x32, mask limit */
        make_spec(43, s);
        s->use_exp2_fast = true;
        break;
    case 129: /* transposed, grouped KV2 */
        make_spec(48, s);
        s->use_exp2_fast = true;
        break;
    case 130: /* transposed, sinks */
        make_spec(55, s);
        s->use_exp2_fast = true;
        break;
    case 131: /* D128 softmax-MFMA interleave */
        make_spec(53, s);
        s->use_exp2_fast = true;
        break;
    case 132: /* D256 mask phase split */
        make_spec(85, s);
        s->use_exp2_fast = true;
        break;
    case 133: /* transposed, ALiBi */
        make_spec(78, s);
        s->use_exp2_fast = true;
        break;
    case 134: /* QQ bias */
        make_spec(15, s);
        s->use_exp2_fast = true;
        break;
    case 135: /* transposed, additive bias */
        make_spec(109, s);
        s->use_exp2_fast = true;
        break;
    case 136: /* softcap, sinks, sliding window */
        make_spec(94, s);
        s->use_exp2_fast = true;
        break;
    case 137: /* sinks, LSE */
        make_spec(64, s);
        s->use_exp2_fast = true;
        break;
    case 138: /* sinks, sliding window, block size 64 */
        make_spec(62, s);
        s->use_exp2_fast = true;
        break;
    case 139: /* fp16 sinks, sliding window, interleave */
        make_spec(60, s);
        s->use_exp2_fast = true;
        break;
    case 140: /* ALiBi, LSE */
        make_spec(67, s);
        s->use_exp2_fast = true;
        break;

    /* --- idx141-165: use_boundary_tile_mask on. Each row is an existing config with
     * the knob on and the mask phase split off (the Python emitter's _BTM_BASES, in
     * the same order). */
    case 141: /* 16x16, plain */
        make_spec(0, s);
        s->use_boundary_tile_mask = true;
        break;
    case 142: /* 16x16, sinks, softcap, sliding window */
        make_spec(6, s);
        s->use_boundary_tile_mask = true;
        break;
    case 143: /* 16x16, sinks, window of one key */
        make_spec(7, s);
        s->use_boundary_tile_mask = true;
        break;
    case 144: /* 16x16, top-left */
        make_spec(97, s);
        s->use_boundary_tile_mask = true;
        break;
    case 145: /* 16x16, LSE */
        make_spec(66, s);
        s->use_boundary_tile_mask = true;
        break;
    case 146: /* transposed 32x32, plain */
        make_spec(38, s);
        s->use_boundary_tile_mask = true;
        break;
    case 147: /* transposed, mask-once */
        make_spec(42, s);
        s->use_boundary_tile_mask = true;
        break;
    case 148: /* transposed, sinks, sliding window */
        make_spec(60, s);
        s->use_boundary_tile_mask = true;
        break;
    case 149: /* transposed, softcap, sinks, sliding window */
        make_spec(94, s);
        s->use_boundary_tile_mask = true;
        break;
    case 150: /* fp16 D128 sliding window, interleave */
        make_spec(95, s);
        s->use_boundary_tile_mask = true;
        break;
    case 151: /* transposed, sinks, unbounded band */
        make_spec(99, s);
        s->use_boundary_tile_mask = true;
        break;
    case 152: /* transposed, top-left, right bound, softcap, sliding window */
        make_spec(100, s);
        s->use_boundary_tile_mask = true;
        break;
    case 153: /* mask limit, right bound 4 */
        make_spec(102, s);
        s->use_boundary_tile_mask = true;
        break;
    case 154: /* mask limit, unbounded band */
        make_spec(103, s);
        s->use_boundary_tile_mask = true;
        break;
    case 155: /* mask limit, top-left, right bound 2 */
        make_spec(106, s);
        s->use_boundary_tile_mask = true;
        break;
    case 156: /* transposed, mask limit */
        make_spec(43, s);
        s->use_boundary_tile_mask = true;
        break;
    case 157: /* mask limit, mask-once */
        make_spec(47, s);
        s->use_boundary_tile_mask = true;
        break;
    case 158: /* mask limit, sinks */
        make_spec(54, s);
        s->use_boundary_tile_mask = true;
        break;
    case 159: /* mask limit, sinks, LSE */
        make_spec(64, s);
        s->use_boundary_tile_mask = true;
        break;
    case 160: /* transposed, fp8 K in LDS */
        make_spec(90, s);
        s->use_boundary_tile_mask = true;
        break;
    case 161: /* D256 (the mask phase split off) */
        make_spec(85, s);
        s->use_mask_phase_split = false;
        s->use_boundary_tile_mask = true;
        break;
    case 162: /* D256, top-left, right bound 7 (the mask phase split off) */
        make_spec(105, s);
        s->use_mask_phase_split = false;
        s->use_boundary_tile_mask = true;
        break;
    case 163: /* mask limit, exp2_fast */
        make_spec(128, s);
        s->use_boundary_tile_mask = true;
        break;
    case 164: /* D256, exp2_fast (the mask phase split off) */
        make_spec(132, s);
        s->use_mask_phase_split = false;
        s->use_boundary_tile_mask = true;
        break;
    case 165: /* softcap, sinks, sliding window, exp2_fast */
        make_spec(136, s);
        s->use_boundary_tile_mask = true;
        break;

    /* --- idx166-171: the knob on a config its branch does not cover; the builder
     * must refuse (the .py's _EXPECTED_REJECTIONS pins the reason). */
    case 166: /* ALiBi */
        make_spec(16, s);
        s->use_boundary_tile_mask = true;
        break;
    case 167: /* QQ bias */
        make_spec(15, s);
        s->use_boundary_tile_mask = true;
        break;
    case 168: /* additive bias */
        make_spec(107, s);
        s->use_boundary_tile_mask = true;
        break;
    case 169: /* mask phase split */
        make_spec(85, s);
        s->use_boundary_tile_mask = true;
        break;
    case 170: /* grouped KV2 */
        make_spec(33, s);
        s->use_boundary_tile_mask = true;
        break;
    case 171: /* non-transposed 32x32 */
        make_spec(32, s);
        s->use_boundary_tile_mask = true;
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
    const char* mode = (argc > 2) ? argv[2] : "ll";

    rocke_attention_tiled_2d_spec_t s;
    if(make_spec(idx, &s) != 0)
    {
        fprintf(stderr, "unknown config index %d\n", idx);
        return 1;
    }

    rocke_ir_builder_t b;
    rocke_kernel_def_t* kernel
        = rocke_gfx950_build_unified_attention_2d_tiled_new(&b, &s, "gfx950");
    if(!kernel)
    {
        fprintf(stderr, "build failed: err=%s\n", b.err);
        rocke_ir_builder_free(&b);
        return 1;
    }

    if(strcmp(mode, "ll") == 0)
    {
        char* llvm_text = NULL;
        rocke_status_t st
            = rocke_lower_kernel_to_llvm(kernel, ROCKE_LLVM_FLAVOR_AUTO, "gfx950", &llvm_text);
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
            fprintf(stderr, "serialize failed: status=%d\n", (int)st);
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
            char* s2 = rocke_diag_to_string(&d[i]);
            if(s2)
            {
                puts(s2);
                free(s2);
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
