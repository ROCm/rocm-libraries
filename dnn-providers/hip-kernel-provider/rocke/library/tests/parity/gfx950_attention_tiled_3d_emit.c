/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * tests/parity/gfx950_attention_tiled_3d_emit.c -- C-side emitter for the
 * gfx950 (CDNA4) WIDE-K tiled split-KV 3D attention parity harness.
 *
 * Selects one of the sampled configs by argv[1], fills a
 * rocke_unified_attention_3d_tiled_spec_t identically to the Python emitter
 * gfx950_attention_tiled_3d_emit.py, then emits, in the same Python execution
 * order, BOTH kernels the module exposes:
 *   1. the per-segment SEGMENT kernel via
 *      rocke_build_unified_attention_3d_tiled_gfx950(&b, &s, "gfx950")
 *   2. the arch-neutral REDUCE kernel via
 *      rocke_build_unified_attention_reduce_tiled_gfx950(&rb, &rs, "gfx950")
 * whose rocke_unified_attention_reduce_tiled_spec_t is derived from the same
 * config (head_size / num_query_heads / num_kv_heads / dtype / num_segments).
 *
 * Each kernel is lowered with rocke_lower_kernel_to_llvm(kernel, AUTO, "gfx950",
 * ...) and the two .ll texts are concatenated (segment first, then reduce) to
 * stdout for byte comparison.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "parity_stdio.h"
#include "rocke/instance_gfx950_attention_tiled_3d.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

/* Fill the segment spec `s` for config index `idx`. Returns 0 on success,
 * -1 on unknown idx. Mirrors the Python emitter's _CONFIGS exactly. */
static int make_spec(int idx, rocke_unified_attention_3d_tiled_spec_t* s)
{
    *s = rocke_unified_attention_3d_tiled_spec_default();
    switch(idx)
    {
    case 0:
        s->head_size = 64;
        s->block_size = 16;
        s->num_query_heads = 8;
        s->num_kv_heads = 8;
        s->dtype = "fp16";
        s->num_segments = 8;
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->kv_storage_dtype = NULL;
        break;
    case 1:
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 16;
        s->num_kv_heads = 16;
        s->dtype = "bf16";
        s->num_segments = 16;
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->kv_storage_dtype = NULL;
        break;
    case 2:
        s->head_size = 256;
        s->block_size = 64;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "fp16";
        s->num_segments = 8;
        s->use_sinks = false;
        s->sliding_window = 4096;
        s->has_softcap = false;
        s->kv_storage_dtype = NULL;
        break;
    case 3:
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->num_segments = 16;
        s->use_sinks = true;
        s->sliding_window = 0;
        s->has_softcap = true;
        s->kv_storage_dtype = "fp8e4m3";
        break;
    case 4:
        s->head_size = 64;
        s->block_size = 16;
        s->num_query_heads = 16;
        s->num_kv_heads = 4;
        s->dtype = "fp16";
        s->num_segments = 8;
        s->use_sinks = false;
        s->sliding_window = 2048;
        s->has_softcap = false;
        s->use_alibi = true;
        s->use_qq_bias = false;
        s->kv_storage_dtype = NULL;
        break;
    case 5:
        /* 64-bit paged-KV addressing (caches > 2 GiB). Decode-shaped MHA. */
        s->head_size = 128;
        s->block_size = 16;
        s->num_query_heads = 16;
        s->num_kv_heads = 16;
        s->dtype = "fp16";
        s->num_segments = 16;
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->kv_storage_dtype = NULL;
        s->use_i64_kv_addr = true;
        break;
    case 6:
        /* All-decode grid (seq_idx = block_id_x, no search). Decode-shaped GQA. */
        s->head_size = 128;
        s->block_size = 16;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "fp16";
        s->num_segments = 16;
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->kv_storage_dtype = NULL;
        s->use_decode_grid = true;
        break;
    case 7:
        /* All-decode grid at NQK=16 (BLOCK_Q=1) with fp8 KV and sinks. */
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 16;
        s->num_kv_heads = 1;
        s->dtype = "bf16";
        s->num_segments = 32;
        s->use_sinks = true;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->kv_storage_dtype = "fp8e4m3";
        s->use_decode_grid = true;
        break;
    case 8:
        /* Multi-page KV tile T=32 over 16-token pages (page-id loader), decode grid. */
        s->head_size = 128;
        s->block_size = 16;
        s->num_query_heads = 128;
        s->num_kv_heads = 8;
        s->dtype = "fp16";
        s->num_segments = 8;
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->kv_storage_dtype = NULL;
        s->has_tile_size_override = true;
        s->tile_size_override = 32;
        s->use_decode_grid = true;
        break;
    case 9:
        /* Multi-page T=64 over 16-token pages with 64-bit paged-KV addressing. */
        s->head_size = 128;
        s->block_size = 16;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->num_segments = 16;
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->kv_storage_dtype = NULL;
        s->has_tile_size_override = true;
        s->tile_size_override = 64;
        s->use_i64_kv_addr = true;
        break;
    case 10:
        /* Decode grid with streaming (NT) K/V copies, as dispatched for decode. */
        s->head_size = 128;
        s->block_size = 16;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->num_segments = 16;
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->kv_storage_dtype = NULL;
        s->use_decode_grid = true;
        s->kv_cache_policy = "stream";
        break;
    case 11:
        /* Multi-page T=32 with 64-bit paged-KV addressing and NT K/V copies. */
        s->head_size = 128;
        s->block_size = 16;
        s->num_query_heads = 32;
        s->num_kv_heads = 4;
        s->dtype = "fp16";
        s->num_segments = 8;
        s->use_sinks = true;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->kv_storage_dtype = NULL;
        s->has_tile_size_override = true;
        s->tile_size_override = 32;
        s->use_i64_kv_addr = true;
        s->use_decode_grid = true;
        s->kv_cache_policy = "stream";
        break;
    case 12:
        /* Single-sequence decode policy: T=64, 64 segments, swizzled K/V LDS. */
        s->head_size = 128;
        s->block_size = 16;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->num_segments = 64;
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->kv_storage_dtype = NULL;
        s->has_tile_size_override = true;
        s->tile_size_override = 64;
        s->use_decode_grid = true;
        s->kv_cache_policy = "stream";
        s->use_kv_lds_swizzle = true;
        break;
    case 13:
        /* D256 swizzled K/V LDS with 64-bit paged-KV addressing, sinks, softcap. */
        s->head_size = 256;
        s->block_size = 16;
        s->num_query_heads = 16;
        s->num_kv_heads = 2;
        s->dtype = "fp16";
        s->num_segments = 16;
        s->use_sinks = true;
        s->sliding_window = 0;
        s->has_softcap = true;
        s->kv_storage_dtype = NULL;
        s->use_i64_kv_addr = true;
        s->use_kv_lds_swizzle = true;
        break;
    case 14:
        /* Batched decode with the wave page-id load (64-page id window). */
        s->head_size = 128;
        s->block_size = 16;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->num_segments = 8;
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->kv_storage_dtype = NULL;
        s->use_decode_grid = true;
        s->kv_cache_policy = "stream";
        s->use_wave_page_id_load = true;
        break;
    case 15:
        /* 64-token tiles, swizzled K/V LDS, wave page-id load, 64-bit paged-KV
         * addressing and sinks. */
        s->head_size = 128;
        s->block_size = 16;
        s->num_query_heads = 32;
        s->num_kv_heads = 4;
        s->dtype = "fp16";
        s->num_segments = 64;
        s->use_sinks = true;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->kv_storage_dtype = NULL;
        s->has_tile_size_override = true;
        s->tile_size_override = 64;
        s->use_i64_kv_addr = true;
        s->use_decode_grid = true;
        s->kv_cache_policy = "stream";
        s->use_kv_lds_swizzle = true;
        s->use_wave_page_id_load = true;
        break;
    case 16:
        /* num_queries_per_kv=5 does not divide BLOCK_M=16: padded q-block. */
        s->head_size = 128;
        s->block_size = 16;
        s->num_query_heads = 40;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->num_segments = 16;
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->kv_storage_dtype = NULL;
        break;
    /* head_size=192 MHA decode selector spec */
    case 17:
        s->head_size = 192;
        s->block_size = 16;
        s->num_query_heads = 96;
        s->num_kv_heads = 96;
        s->dtype = "bf16";
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->num_segments = 16;
        s->num_seqs = 1;
        s->use_decode_grid = true;
        s->kv_cache_policy = "stream";
        break;
    case 18:
        /* Reduce with emit_lse (see make_reduce_spec): bf16 D128 GQA. */
        s->head_size = 128;
        s->block_size = 16;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->num_segments = 16;
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->kv_storage_dtype = NULL;
        break;
    case 19:
        /* Reduce with emit_lse (see make_reduce_spec): fp16 D64. */
        s->head_size = 64;
        s->block_size = 16;
        s->num_query_heads = 8;
        s->num_kv_heads = 8;
        s->dtype = "fp16";
        s->num_segments = 8;
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->kv_storage_dtype = NULL;
        break;
    case 20:
        /* Segment AND reduce with emit_lse (see make_reduce_spec): the real
         * catalog pairing, where the segment's own kernel name also gains the
         * trailing "lse". Same fields as case 1. */
        s->head_size = 128;
        s->block_size = 32;
        s->num_query_heads = 16;
        s->num_kv_heads = 16;
        s->dtype = "bf16";
        s->num_segments = 16;
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->kv_storage_dtype = NULL;
        s->emit_lse = true;
        break;

    case 21:
        /* Two-page tiles from strided (non-paged) K/V into swizzled LDS, with
         * softcap. */
        s->head_size = 128;
        s->block_size = 16;
        s->num_query_heads = 32;
        s->num_kv_heads = 4;
        s->dtype = "fp16";
        s->num_segments = 32;
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = true;
        s->kv_storage_dtype = NULL;
        s->num_seqs = 4;
        s->has_tile_size_override = true;
        s->tile_size_override = 32;
        s->use_decode_grid = true;
        s->kv_cache_policy = "stream";
        s->use_kv_lds_swizzle = true;
        s->kv_layout = "strided";
        break;

    case 22:
        /* Decode grid with SC0 + NT K/V copies. */
        s->head_size = 128;
        s->block_size = 16;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->num_segments = 16;
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->kv_storage_dtype = NULL;
        s->use_decode_grid = true;
        s->kv_cache_policy = "nt";
        break;

    case 23:
        /* Decode grid with globally cached K/V copies. */
        s->head_size = 128;
        s->block_size = 16;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->num_segments = 16;
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->kv_storage_dtype = NULL;
        s->use_decode_grid = true;
        s->kv_cache_policy = "global";
        break;

    case 24:
        /* Reduce with the LSE output, decode grid. */
        s->head_size = 128;
        s->block_size = 16;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->num_segments = 16;
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->kv_storage_dtype = NULL;
        s->use_decode_grid = true;
        break;

    case 25:
        /* Reduce with the LSE output. */
        s->head_size = 64;
        s->block_size = 16;
        s->num_query_heads = 8;
        s->num_kv_heads = 8;
        s->dtype = "fp16";
        s->num_segments = 8;
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->kv_storage_dtype = NULL;
        break;

    case 26:
        /* Top-left causal mask (context_len pinned to 0). */
        s->head_size = 128;
        s->block_size = 16;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->num_segments = 16;
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->kv_storage_dtype = NULL;
        s->causal_top_left = true;
        break;

    case 27:
        /* Right bound of 8 keys with a sliding window and sinks. */
        s->head_size = 64;
        s->block_size = 16;
        s->num_query_heads = 8;
        s->num_kv_heads = 8;
        s->dtype = "fp16";
        s->num_segments = 8;
        s->use_sinks = true;
        s->sliding_window = 128;
        s->has_softcap = false;
        s->kv_storage_dtype = NULL;
        s->right_bound = 8;
        break;

    case 28:
        /* Top-left unbounded band, fp8 K/V, decode grid. */
        s->head_size = 128;
        s->block_size = 16;
        s->num_query_heads = 64;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->num_segments = 16;
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->kv_storage_dtype = "fp8e4m3";
        s->use_decode_grid = true;
        s->causal_top_left = true;
        s->right_bound = -1;
        break;

    case 29:
        /* Additive bias composed with ALiBi, QQ bias and softcap (all on the
         * score before the mask select). */
        s->head_size = 128;
        s->block_size = 16;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->num_segments = 8;
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = true;
        s->use_alibi = true;
        s->use_qq_bias = true;
        s->use_additive_bias = true;
        s->kv_storage_dtype = NULL;
        break;
    case 30:
        /* Additive bias on the decode grid with multi-page tiles and sinks. */
        s->head_size = 64;
        s->block_size = 32;
        s->num_query_heads = 16;
        s->num_kv_heads = 2;
        s->dtype = "fp16";
        s->num_segments = 16;
        s->use_sinks = true;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->use_additive_bias = true;
        s->kv_storage_dtype = NULL;
        s->has_tile_size_override = true;
        s->tile_size_override = 64;
        s->use_decode_grid = true;
        s->kv_cache_policy = "stream";
        break;
    case 31:
        /* Additive bias with an fp8 K/V cache and a sliding window. */
        s->head_size = 128;
        s->block_size = 16;
        s->num_query_heads = 8;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->num_segments = 4;
        s->use_sinks = false;
        s->sliding_window = 256;
        s->has_softcap = false;
        s->use_additive_bias = true;
        s->kv_storage_dtype = "fp8e4m3";
        break;
    case 32:
        /* QQ bias alone, so the bound cmp_ge/cmp_lt order of the QQ mask is
         * pinned without additive bias, ALiBi or softcap riding along. */
        s->head_size = 64;
        s->block_size = 16;
        s->num_query_heads = 16;
        s->num_kv_heads = 4;
        s->dtype = "fp16";
        s->num_segments = 8;
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->use_qq_bias = true;
        s->kv_storage_dtype = NULL;
        break;

    case 33:
        /* Scalar reduce with the reduce LSE output, D128 over 16 segments. */
        s->head_size = 128;
        s->block_size = 16;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->num_segments = 16;
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->kv_storage_dtype = NULL;
        break;
    case 34:
        /* Scalar reduce, D256 over 64 segments (pair-chunked accumulators). */
        s->head_size = 256;
        s->block_size = 16;
        s->num_query_heads = 16;
        s->num_kv_heads = 2;
        s->dtype = "bf16";
        s->num_segments = 64;
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->kv_storage_dtype = NULL;
        break;
    case 35:
        /* Scalar reduce past one segment per lane: D128 over 128 segments
         * (the factors stay in LDS). */
        s->head_size = 128;
        s->block_size = 16;
        s->num_query_heads = 16;
        s->num_kv_heads = 4;
        s->dtype = "fp16";
        s->num_segments = 128;
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->kv_storage_dtype = NULL;
        break;
    case 36:
        /* Scalar reduce, D192 over 64 segments (pair-chunked accumulators). */
        s->head_size = 192;
        s->block_size = 16;
        s->num_query_heads = 32;
        s->num_kv_heads = 8;
        s->dtype = "bf16";
        s->num_segments = 64;
        s->use_sinks = false;
        s->sliding_window = 0;
        s->has_softcap = false;
        s->kv_storage_dtype = NULL;
        break;
    default:
        return -1;
    }
    return 0;
}

/* Derive the reduce spec from the segment spec, exactly as the Python emitter
 * (head_size / num_query_heads / num_kv_heads / dtype / num_segments /
 * waves_per_eu; the _REDUCE_LSE configs also set emit_lse, 20 on the segment
 * too, in make_spec, and the _REDUCE_SCALAR configs set use_scalar_reduce). */
static void make_reduce_spec(int idx,
                             const rocke_unified_attention_3d_tiled_spec_t* s,
                             rocke_unified_attention_reduce_tiled_spec_t* r)
{
    *r = rocke_unified_attention_reduce_tiled_spec_default();
    r->head_size = s->head_size;
    r->num_query_heads = s->num_query_heads;
    r->num_kv_heads = s->num_kv_heads;
    r->dtype = s->dtype;
    r->num_segments = s->num_segments;
    r->has_waves_per_eu = s->has_waves_per_eu;
    r->waves_per_eu = s->waves_per_eu;
    r->emit_lse = (idx == 18 || idx == 19 || idx == 20 || idx == 24 || idx == 25 || idx == 33);
    r->use_scalar_reduce = (idx == 33 || idx == 34 || idx == 35 || idx == 36);
}

/* Build kernel via `which` (0=segment, 1=reduce), lower to .ll, print to stdout.
 * Returns 0 on success, 1 on failure. */
static int emit_segment(const rocke_unified_attention_3d_tiled_spec_t* s)
{
    rocke_ir_builder_t b;
    if(rocke_ir_builder_init(&b, "attention_tiled_3d_segment") != ROCKE_OK)
    {
        fprintf(stderr, "segment builder init failed\n");
        return 1;
    }
    rocke_kernel_def_t* kernel = rocke_build_unified_attention_3d_tiled_gfx950(&b, s, "gfx950");
    if(!kernel)
    {
        fprintf(stderr, "segment build failed: err=%s\n", rocke_ir_builder_error(&b));
        rocke_ir_builder_free(&b);
        return 1;
    }
    char* llvm_text = NULL;
    rocke_status_t st
        = rocke_lower_kernel_to_llvm(kernel, ROCKE_LLVM_FLAVOR_AUTO, "gfx950", &llvm_text);
    if(st != ROCKE_OK || !llvm_text)
    {
        fprintf(stderr, "segment lower failed: status=%d\n", (int)st);
        rocke_ir_builder_free(&b);
        return 1;
    }
    fputs(llvm_text, stdout);
    free(llvm_text);
    rocke_ir_builder_free(&b);
    return 0;
}

static int emit_reduce(const rocke_unified_attention_reduce_tiled_spec_t* r)
{
    rocke_ir_builder_t b;
    if(rocke_ir_builder_init(&b, "attention_tiled_3d_reduce") != ROCKE_OK)
    {
        fprintf(stderr, "reduce builder init failed\n");
        return 1;
    }
    rocke_kernel_def_t* kernel = rocke_build_unified_attention_reduce_tiled_gfx950(&b, r, "gfx950");
    if(!kernel)
    {
        fprintf(stderr, "reduce build failed: err=%s\n", rocke_ir_builder_error(&b));
        rocke_ir_builder_free(&b);
        return 1;
    }
    char* llvm_text = NULL;
    rocke_status_t st
        = rocke_lower_kernel_to_llvm(kernel, ROCKE_LLVM_FLAVOR_AUTO, "gfx950", &llvm_text);
    if(st != ROCKE_OK || !llvm_text)
    {
        fprintf(stderr, "reduce lower failed: status=%d\n", (int)st);
        rocke_ir_builder_free(&b);
        return 1;
    }
    fputs(llvm_text, stdout);
    free(llvm_text);
    rocke_ir_builder_free(&b);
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

    rocke_unified_attention_3d_tiled_spec_t s;
    if(make_spec(idx, &s) != 0)
    {
        fprintf(stderr, "unknown config index %d\n", idx);
        return 1;
    }

    rocke_unified_attention_reduce_tiled_spec_t r;
    make_reduce_spec(idx, &s, &r);

    if(strcmp(mode, "ll") == 0)
    {
        if(emit_segment(&s) != 0)
        {
            return 1;
        }
        if(emit_reduce(&r) != 0)
        {
            return 1;
        }
    }
    else if(strcmp(mode, "ir") == 0)
    {
        /* segment */
        rocke_ir_builder_t b;
        if(rocke_ir_builder_init(&b, "attention_tiled_3d_segment") != ROCKE_OK)
        {
            fprintf(stderr, "segment builder init failed\n");
            return 1;
        }
        rocke_kernel_def_t* seg_k = rocke_build_unified_attention_3d_tiled_gfx950(&b, &s, "gfx950");
        if(!seg_k)
        {
            fprintf(stderr, "segment build failed: err=%s\n", rocke_ir_builder_error(&b));
            rocke_ir_builder_free(&b);
            return 1;
        }
        char* t = NULL;
        rocke_status_t st = rocke_ir_serialize(seg_k, &t);
        if(st != ROCKE_OK || !t)
        {
            fprintf(stderr, "serialize failed: status=%d\n", (int)st);
            rocke_ir_builder_free(&b);
            return 1;
        }
        fputs(t, stdout);
        free(t);
        rocke_ir_builder_free(&b);

        /* reduce */
        rocke_ir_builder_t rb;
        if(rocke_ir_builder_init(&rb, "attention_tiled_3d_reduce") != ROCKE_OK)
        {
            fprintf(stderr, "reduce builder init failed\n");
            return 1;
        }
        rocke_kernel_def_t* red_k
            = rocke_build_unified_attention_reduce_tiled_gfx950(&rb, &r, "gfx950");
        if(!red_k)
        {
            fprintf(stderr, "reduce build failed: err=%s\n", rocke_ir_builder_error(&rb));
            rocke_ir_builder_free(&rb);
            return 1;
        }
        char* t2 = NULL;
        rocke_status_t st2 = rocke_ir_serialize(red_k, &t2);
        if(st2 != ROCKE_OK || !t2)
        {
            fprintf(stderr, "reduce serialize failed: status=%d\n", (int)st2);
            rocke_ir_builder_free(&rb);
            return 1;
        }
        fputs(t2, stdout);
        free(t2);
        rocke_ir_builder_free(&rb);
    }
    else if(strcmp(mode, "verify") == 0)
    {
        /* segment */
        rocke_ir_builder_t b;
        if(rocke_ir_builder_init(&b, "attention_tiled_3d_segment") != ROCKE_OK)
        {
            fprintf(stderr, "segment builder init failed\n");
            return 1;
        }
        rocke_kernel_def_t* seg_k = rocke_build_unified_attention_3d_tiled_gfx950(&b, &s, "gfx950");
        if(!seg_k)
        {
            fprintf(stderr, "segment build failed: err=%s\n", rocke_ir_builder_error(&b));
            rocke_ir_builder_free(&b);
            return 1;
        }
        rocke_diag_t* d = NULL;
        size_t n = 0;
        rocke_verify(seg_k, &d, &n);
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
        rocke_ir_builder_free(&b);

        /* reduce */
        rocke_ir_builder_t rb;
        if(rocke_ir_builder_init(&rb, "attention_tiled_3d_reduce") != ROCKE_OK)
        {
            fprintf(stderr, "reduce builder init failed\n");
            return 1;
        }
        rocke_kernel_def_t* red_k
            = rocke_build_unified_attention_reduce_tiled_gfx950(&rb, &r, "gfx950");
        if(!red_k)
        {
            fprintf(stderr, "reduce build failed: err=%s\n", rocke_ir_builder_error(&rb));
            rocke_ir_builder_free(&rb);
            return 1;
        }
        rocke_diag_t* d2 = NULL;
        size_t n2 = 0;
        rocke_verify(red_k, &d2, &n2);
        for(size_t i = 0; i < n2; i++)
        {
            char* s2 = rocke_diag_to_string(&d2[i]);
            if(s2)
            {
                puts(s2);
                free(s2);
            }
        }
        rocke_diags_free(d2, n2);
        rocke_ir_builder_free(&rb);
    }
    else
    {
        fprintf(stderr, "unknown mode %s\n", mode);
        return 2;
    }
    return 0;
}
