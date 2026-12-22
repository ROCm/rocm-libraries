// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * helper_helper_rocke.instances.common.attention_unified_selectors.c --
 *   C99 port of selected SELECTOR + descriptor + emit symbols from
 *   rocke/instances/common/attention_unified.py.
 *
 * The host-side selectors reproduce the Python branch structure exactly
 * (same comparisons, same order, same gate predicates). The IR-emitting
 * helpers reproduce the Python rocke_b_* builder-call sequence byte-faithfully
 * (same ops, same order, same operands).
 *
 * Lifetime: every emitted node is arena-owned (rocke_ir_builder_t.arena). Nothing
 * is freed individually; the arena bulk-frees the whole graph.
 */

#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#include <string>
#include <vector>

#include "rocke/arch_target.h" /* rocke_arch_target_from_gfx, lds_capacity_bytes */
#include "rocke/error.hpp"
#include "rocke/helper_helper_rocke.instances.common.attention_unified_selectors.h"
#include "rocke/helper_rocke.helpers.transforms.h"
#include "rocke/instance_gfx950_attention_tiled_2d.h" /* gfx950 lever rules */
#include "rocke/ir.h"

/* ------------------------------------------------------- arch resolution */

/* Selection-path arch test. ``arch`` is already canonical (Python compares the
 * raw argument); NULL matches no arch, as None does in Python. */
static bool arch_is(const char* arch, const char* want)
{
    return arch != NULL && strcmp(arch, want) == 0;
}

/* ------------------------------------------------- development knobs
 *
 * The Python selectors also read HIPDNN_GFX9* environment variables, build-time
 * development knobs of the (not installed) library tree. This engine reads no
 * process environment: every selector here takes the choice Python makes when
 * its knob is unset, so a spec depends on the problem alone. */

/* ----------------------------------------------------- num_queries_per_kv */

int rocke_unified_attn_num_queries_per_kv(rocke_ir_builder_t* b,
                                          const rocke_unified_attention_problem_t* p)
{
    if(p->num_kv_heads == 0 || (p->num_query_heads % p->num_kv_heads) != 0)
    {
        if(b != NULL && b->status == ROCKE_OK)
        {
            b->status = ROCKE_ERR_VALUE;
            (void)snprintf(b->err,
                           (size_t)ROCKE_ERR_MSG_CAP,
                           "num_query_heads must be divisible by num_kv_heads");
        }
        return 0;
    }
    return p->num_query_heads / p->num_kv_heads;
}

/* Internal convenience: same value without a builder (the selectors call the
 * property freely; the divisibility precondition is guaranteed for any problem
 * that reached the spec stage). */
static int nqpk(const rocke_unified_attention_problem_t* p)
{
    if(p->num_kv_heads == 0)
    {
        return 0;
    }
    return p->num_query_heads / p->num_kv_heads;
}

/* Python: _has_score_bias(problem). Fast paths that skip per-score bias
 * handling exclude ALiBi, QQ bias and additive bias alike. */
static bool has_score_bias(const rocke_unified_attention_problem_t* p)
{
    return p->use_alibi || p->use_qq_bias || p->use_additive_bias;
}

/* ----------------------------------------------------- gate predicates */
/* These mirror the Python private predicates (_enable_*). They are static so
 * the selectors stay byte-faithful; not part of the public ABI. */

static int select_2d_tile_size(const rocke_unified_attention_problem_t* p,
                               const char* arch); /* fwd */

/* Python: _enable_combo_2d(problem). */
static bool enable_combo_2d(const rocke_unified_attention_problem_t* p, const char* arch)
{
    if(!arch_is(arch, "gfx950"))
    {
        return false;
    }
    if(strcmp(p->dtype, "fp16") == 0)
    {
        /* fp16 combo is sink-prefill only (the fp16 widening was measured on
         * sinks); non-sink fp16 stays on its existing path. */
        if(!p->use_sinks)
        {
            return false;
        }
    }
    else if(strcmp(p->dtype, "bf16") != 0)
    {
        /* bf16 admits the whole combo cohort; every other dtype is rejected. */
        return false;
    }
    /* ALiBi, QQ bias and softcap ride the combo: the transposed softmax body
       applies them per score. */
    if(p->head_size != 64 || p->block_size != 32)
    {
        return false;
    }
    if(nqpk(p) != 8)
    {
        return false;
    }
    if(p->max_seqlen_q <= 256)
    {
        return false;
    }
    return true;
}

/* Python: _enable_single_batch_combo(problem). Single-batch (num_seqs == 1)
 * d128/d64 prefill -> full 32x32 combo. The combinatorial autotuner proved
 * the full combo is 1.5-2.7x faster than the legacy 16x16x32 path for this cohort
 * and correctness-equal; the old gate's num_seqs>=2 restriction was stale (it was
 * measured on the bare transposed path, not the full combo). */
static bool enable_single_batch_combo(const rocke_unified_attention_problem_t* p, const char* arch)
{
    if(!arch_is(arch, "gfx950"))
    {
        return false;
    }
    if(p->num_seqs != 1)
    {
        return false;
    }
    if(strcmp(p->dtype, "bf16") != 0 && strcmp(p->dtype, "fp16") != 0)
    {
        return false;
    }
    /* ALiBi and QQ bias are admitted: the transposed softmax body applies them
       per score. */
    if(p->softcap > 0)
    {
        return false;
    }
    /* FP8 K/V rides the combo through the sync-dequant loader (K/V land in LDS
       at the working dtype), with no sliding window and no sinks. */
    if(p->use_fp8 && (p->sliding_window > 0 || p->use_sinks))
    {
        return false;
    }
    /* Sliding window and sinks ride the combo at D64 and D128 only. */
    if((p->sliding_window > 0 || p->use_sinks) && p->head_size != 64 && p->head_size != 128)
    {
        return false;
    }
    if(p->head_size != 64 && p->head_size != 128 && p->head_size != 192)
    {
        return false;
    }
    if(p->max_seqlen_q <= 256)
    {
        return false;
    }
    return true;
}

/* Python: _enable_d128_small_tile(problem). d128 occupancy lever: select
 * T = block_size (small tile) + nw=2 for the single-batch d128 combo so the
 * kernel drops from 1 -> 2 WG/CU (the d128 combo is purely LDS-bound; halving
 * the tile takes LDS 48->24 KB and crosses flash on S=2048/S=4096).
 *
 * Enabled for the gfx950 single-batch d128 no-FP8 combo (per-spec golden emit
 * unchanged -- T=block_size is an existing tile_size value). */
static bool enable_d128_small_tile(const rocke_unified_attention_problem_t* p, const char* arch)
{
    return p->head_size == 128 && !p->use_fp8 && enable_single_batch_combo(p, arch);
}

/* Python: _enable_softmax_mfma_interleave(problem). gfx950 single-batch d128
 * prefill: enable use_softmax_mfma_interleave (iglp_opt(1)) and widen to nw=4.
 * The widened kernel is occupancy-BETTER than the shipped nw=2 (250 vs 296 VGPR,
 * 8 vs 4 waves/CU), so it does not trip the d128 small-tile nw=2 reconciliation. */
static bool enable_softmax_mfma_interleave(const rocke_unified_attention_problem_t* p,
                                           const char* arch)
{
    /* d192 takes the d128 interleave + nw=4 geometry. */
    return (p->head_size == 128 || p->head_size == 192) && !p->use_fp8
           && enable_single_batch_combo(p, arch);
}

/* Python: _enable_i64_kv_addr(problem). Switch to i64 addressing when the paged
 * KV-cache exceeds the i32 buffer range. The K/V buffer resources are bounded at
 * num_records=0x7FFF0000, so loads at or past that offset read zeros.
 * num_kv_blocks==0 means unknown size -> assume small / fast i32 path. */
static bool enable_i64_kv_addr(const rocke_unified_attention_problem_t* p)
{
    if(p->num_kv_blocks <= 0)
    {
        return false;
    }
    int elem_bytes = p->use_fp8 ? 1 : 2;
    uint64_t block_stride = (uint64_t)p->block_size * (uint64_t)p->num_kv_heads
                            * (uint64_t)p->head_size * (uint64_t)elem_bytes;
    uint64_t cache_bytes = (uint64_t)p->num_kv_blocks * block_stride;
    return cache_bytes > 0x7FFF0000ULL; /* Python _I32_KV_BUFFER_BYTES */
}

/* Python: _d256_gfx950_cohort(problem). */
static bool d256_gfx950_cohort(const rocke_unified_attention_problem_t* p)
{
    return p->head_size == 256 && strcmp(p->dtype, "bf16") == 0 && !p->use_fp8
           && p->sliding_window == 0 && p->softcap == 0 && !p->use_sinks && !has_score_bias(p)
           && p->max_seqlen_q > 1;
}

/* Python: _d256_gfx950_fast(problem). */
static bool d256_gfx950_fast(const rocke_unified_attention_problem_t* p, const char* arch)
{
    return arch_is(arch, "gfx950") && d256_gfx950_cohort(p);
}

/* Python: _gfx942_4warp_eligible(problem) -- the clauses shared by the gfx942
 * 4-warp GQA cohorts. Caches > 2 GiB need the i64 path, and an LSE request
 * needs the default builder's LSE store; both fall back to it. */
static bool gfx942_4warp_eligible(const rocke_unified_attention_problem_t* p, const char* arch)
{
    return arch_is(arch, "gfx942") && !p->use_fp8 && p->softcap == 0 && !p->use_sinks
           && !has_score_bias(p) && p->max_seqlen_q > 1 && !enable_i64_kv_addr(p) && !p->emit_lse;
}

/* Python: _d256_gfx942_fast(problem). */
static bool d256_gfx942_fast(const rocke_unified_attention_problem_t* p, const char* arch)
{
    /* d192 rides the same lean 4-warp body as d256. */
    return gfx942_4warp_eligible(p, arch) && (p->head_size == 192 || p->head_size == 256)
           && strcmp(p->dtype, "bf16") == 0 && p->sliding_window == 0
           && (p->block_size == 16 || p->block_size == 32);
}

/* Python: _d128_gfx942_swa_fast(problem). */
static bool d128_gfx942_swa_fast(const rocke_unified_attention_problem_t* p, const char* arch)
{
    return gfx942_4warp_eligible(p, arch) && p->head_size == 128
           && (strcmp(p->dtype, "bf16") == 0 || strcmp(p->dtype, "fp16") == 0)
           && p->sliding_window > 0
           && (p->block_size == 16 || p->block_size == 32 || p->block_size == 64);
}

/* Python: _TiledRoute.disc -- the cache-key discriminator knobs a gfx942 4-warp
 * cohort pins on the tiled-2D spec. The real launch geometry lives elsewhere. */
typedef struct gfx942_4warp_route
{
    int num_warps;
    int tile_size;
    int block_m_per_warp;
} gfx942_4warp_route_t;

/* Python: _gfx942_4warp_route(problem). Returns false outside both cohorts. */
static bool gfx942_4warp_route(const rocke_unified_attention_problem_t* p,
                               const char* arch,
                               gfx942_4warp_route_t* route)
{
    if(!d256_gfx942_fast(p, arch) && !d128_gfx942_swa_fast(p, arch))
    {
        return false;
    }
    route->num_warps = 1;
    route->tile_size = p->block_size > 32 ? p->block_size : 32;
    route->block_m_per_warp = 32;
    return true;
}

/* Python: _enable_transposed_qk_32x32(problem). */
static bool enable_transposed_qk_32x32(const rocke_unified_attention_problem_t* p, const char* arch)
{
    if(!arch_is(arch, "gfx950"))
    {
        return false;
    }
    if(enable_combo_2d(p, arch))
    {
        return true;
    }
    /* Single-batch d128/d64 prefill full-combo cohort: the routing fix.
       num_seqs == 1 now gets the 32x32 transposed combo. */
    if(enable_single_batch_combo(p, arch))
    {
        return true;
    }
    /* fp16 and bf16 both ride the validated transposed-32x32 path. Gating this
       to bf16 only left fp16 d128/d64 prefill on a legacy path that is
       numerically wrong at d128 with KV >= 1024 (mirrors the Python selector
       _enable_transposed_qk_32x32). */
    if(strcmp(p->dtype, "bf16") != 0 && strcmp(p->dtype, "fp16") != 0)
    {
        return false;
    }
    if(p->use_fp8)
    {
        return false;
    }
    /* Only softcap and sinks are gated here: the transposed softmax body applies
       ALiBi and QQ bias per score. */
    if(p->softcap > 0 || p->use_sinks)
    {
        return false;
    }
    if(p->head_size != 64 && p->head_size != 128)
    {
        return false;
    }
    bool multi_batch = (p->max_seqlen_q > 256) && (p->num_seqs >= 2);
    bool single_seq_hd64 = (p->head_size == 64) && (p->block_size == 16) && (p->num_seqs <= 1)
                           && (nqpk(p) >= 4) && (p->max_seqlen_q > 768);
    if(!(multi_batch || single_seq_hd64))
    {
        return false;
    }
    if(p->sliding_window > 0 && !p->use_fp8)
    {
        return false;
    }
    return true;
}

/* Python: _enable_early_v_schedule(problem). Long d64 single-batch combo prefill
 * (head_size==64, max_seqlen_q >= 2048) issues the V load early; bit-identical,
 * supersedes the V double-buffer. d128 long gets no V schedule flag (early-V
 * regresses d128 -- see the Python docstring's ablation). */
static bool enable_early_v_schedule(const rocke_unified_attention_problem_t* p, const char* arch)
{
    if(!enable_single_batch_combo(p, arch))
    {
        return false;
    }
    /* The FP8 sync-dequant loader has no async V issue to move earlier. */
    if(p->use_fp8)
    {
        return false;
    }
    return p->head_size == 64 && p->max_seqlen_q >= 2048;
}

/* Python: _enable_v_double_buffer(problem). Short single-batch combo prefill
 * (max_seqlen_q <= 1024) on d64 stacks the V[i+1] double-buffer prefetch;
 * bit-identical, mutually exclusive with early-V. d128: vdbuf is a NET DRAG
 * (joint num_warps x schedule sweep: the win path is nw=2 with NO prefetch =
 * 1.30x flash) -> OFF for d128, which also auto-disables sched_barrier (it
 * gates on this predicate). */
static bool enable_v_double_buffer(const rocke_unified_attention_problem_t* p, const char* arch)
{
    if(!enable_single_batch_combo(p, arch))
    {
        return false;
    }
    /* The FP8 sync-dequant loader has no in-flight V DMA to prefetch. */
    if(p->use_fp8)
    {
        return false;
    }
    if(enable_early_v_schedule(p, arch))
    {
        return false;
    }
    /* d128 (and d192, which follows it): vdbuf is a net drag -> OFF. */
    if(p->head_size != 64)
    {
        return false;
    }
    return p->max_seqlen_q <= 1024;
}

/* Python: _enable_transposed_subflags(problem). The no-SW transposed-softmax
 * VALU sub-flags fire for the whole no-SW transposed-32x32 cohort (combo,
 * single-batch, AND the multi-batch transposed path the prod selector previously
 * left them off -- the autotuner's ~1.19x multi-batch miss). */
static bool enable_transposed_subflags(const rocke_unified_attention_problem_t* p, const char* arch)
{
    if(p->sliding_window > 0)
    {
        return false;
    }
    /* The VALU sub-flags (mask-limit among them) do not support softcap or any
     * score bias; the spec validator enforces this. */
    if(p->softcap > 0 || has_score_bias(p))
    {
        return false;
    }
    return enable_transposed_qk_32x32(p, arch);
}

/* Python: _enable_gfx942_small_q_narrow(problem). */
static bool enable_gfx942_small_q_narrow(const rocke_unified_attention_problem_t* p,
                                         const char* arch)
{
    return arch_is(arch, "gfx942")
           && (strcmp(p->dtype, "fp16") == 0 || strcmp(p->dtype, "bf16") == 0) && !p->use_fp8
           && (p->head_size == 64 || p->head_size == 128)
           && (p->max_seqlen_q > 1 && p->max_seqlen_q <= 768) && p->sliding_window == 0
           && !p->use_sinks && p->softcap == 0 && !has_score_bias(p);
}

/* Python: _enable_gfx942_fp16_flash(problem). */
static bool enable_gfx942_fp16_flash(const rocke_unified_attention_problem_t* p, const char* arch)
{
    return arch_is(arch, "gfx942") && (p->head_size == 64 || p->head_size == 128)
           && strcmp(p->dtype, "fp16") == 0 && !p->use_fp8
           && (p->sliding_window == 0 || p->head_size == 128) && !p->use_sinks && p->softcap == 0
           && !has_score_bias(p) && !(enable_gfx942_small_q_narrow(p, arch) && nqpk(p) > 1);
}

/* Python: _enable_gfx942_d128_fp16_flash(problem). */
static bool enable_gfx942_d128_fp16_flash(const rocke_unified_attention_problem_t* p,
                                          const char* arch)
{
    return enable_gfx942_fp16_flash(p, arch) && p->head_size == 128;
}

/* Python: _enable_gfx942_l4(problem) -- alias for the D128 fp16 flash family. */
static bool enable_gfx942_l4(const rocke_unified_attention_problem_t* p, const char* arch)
{
    return enable_gfx942_d128_fp16_flash(p, arch);
}

/* Python: _enable_gfx942_sink_prefill_tuned(problem). gfx942 full-causal bf16
 * attention-sink prefill -> nw2/mw16/T32 + register_pv. */
static bool enable_gfx942_sink_prefill_tuned(const rocke_unified_attention_problem_t* p,
                                             const char* arch)
{
    return arch_is(arch, "gfx942") && strcmp(p->dtype, "bf16") == 0 && !p->use_fp8
           && p->head_size == 64 && p->block_size == 16 && p->num_seqs <= 1 && p->max_seqlen_q > 1
           && p->use_sinks && p->sliding_window == 0 && p->softcap == 0 && !has_score_bias(p);
}

/* Python: _enable_gfx950_sink_prefill_wpe3(problem). gfx950 full-causal bf16/fp16
 * attention-sink prefill -> waves_per_eu=3 (occupancy hint only). */
static bool enable_gfx950_sink_prefill_wpe3(const rocke_unified_attention_problem_t* p,
                                            const char* arch)
{
    return arch_is(arch, "gfx950")
           && (strcmp(p->dtype, "bf16") == 0 || strcmp(p->dtype, "fp16") == 0) && !p->use_fp8
           && p->head_size == 64 && p->block_size == 16 && p->num_seqs <= 1 && p->max_seqlen_q > 1
           && p->use_sinks && p->sliding_window == 0 && p->softcap == 0 && !has_score_bias(p);
}

/* Python: _gfx942_flash_wide_setting() with HIPDNN_GFX942_FLASH_WIDE unset: the
 * wide flash geometry runs 4 warps. */
static const int k_gfx942_flash_wide_num_warps = 4;

bool rocke_unified_attn_enable_i64_kv_addr(const rocke_unified_attention_problem_t* p)
{
    return enable_i64_kv_addr(p);
}

bool rocke_unified_attn_gfx942_4warp_fast(const rocke_unified_attention_problem_t* p,
                                          const char* arch)
{
    gfx942_4warp_route_t route;
    return gfx942_4warp_route(p, arch, &route);
}

bool rocke_unified_attn_enable_gfx942_fp16_flash(const rocke_unified_attention_problem_t* p,
                                                 const char* arch)
{
    return enable_gfx942_fp16_flash(p, arch);
}

bool rocke_unified_attn_enable_gfx942_bf16_flash(const rocke_unified_attention_problem_t* p,
                                                 const char* arch)
{
    /* Prefill only, and every small_q_narrow shape (GQA and MHA) stays on the
     * narrow path: the bf16 D128 ring is not validated. */
    return arch_is(arch, "gfx942") && (p->head_size == 64 || p->head_size == 128)
           && strcmp(p->dtype, "bf16") == 0 && !p->use_fp8
           && (p->sliding_window == 0 || p->head_size == 128) && !p->use_sinks && p->softcap == 0
           && !has_score_bias(p) && p->max_seqlen_q > 1 && !enable_gfx942_small_q_narrow(p, arch);
}

bool rocke_unified_attn_enable_gfx942_d128_smalltile_doublek(
    const rocke_unified_attention_problem_t* p, const char* arch)
{
    if(!arch_is(arch, "gfx942") || p->head_size != 128 || p->block_size != 32)
    {
        return false;
    }
    return rocke_unified_attn_enable_gfx942_bf16_flash(p, arch);
}

int rocke_unified_attn_gfx942_bf16_wide_tile_size(const rocke_unified_attention_problem_t* p,
                                                  const char* arch)
{
    if(rocke_unified_attn_enable_gfx942_d128_smalltile_doublek(p, arch))
    {
        return p->block_size;
    }
    return 64;
}

void rocke_unified_attn_gfx942_bf16_wide_geometry(const rocke_unified_attention_problem_t* p,
                                                  const char* arch,
                                                  int* num_warps,
                                                  bool* use_k_single_buffer)
{
    int nw = 4;
    bool single_k = false;

    if(p->head_size == 128)
    {
        /* The small-tile cohort keeps the K double buffer. Otherwise K
         * single-buffer needs block_m <= tile_size (Q aliases the lone K slot);
         * mw is the 32x32x8 atom's fixed 32. */
        nw = 2;
        single_k = !rocke_unified_attn_enable_gfx942_d128_smalltile_doublek(p, arch)
                   && nw * 32 <= rocke_unified_attn_gfx942_bf16_wide_tile_size(p, arch);
    }
    if(num_warps != NULL)
    {
        *num_warps = nw;
    }
    if(use_k_single_buffer != NULL)
    {
        *use_k_single_buffer = single_k;
    }
}

bool rocke_unified_attn_gfx942_bf16_wide_use_cfvst(const rocke_unified_attention_problem_t* p)
{
    /* D64 prefill only: D128 nw=4 cfvst overflows LDS. */
    return p->head_size == 64 && p->max_seqlen_q > 1;
}

bool rocke_unified_attn_gfx942_flash_use_cfvst(const rocke_unified_attention_problem_t* p)
{
    /* cfvst needs the nw=4 wide geometry, which D128 sliding window cannot use. */
    return !(p->head_size == 128 && p->sliding_window > 0);
}

bool rocke_unified_attn_gfx942_flash_use_single_buffer(const rocke_unified_attention_problem_t* p)
{
    return !rocke_unified_attn_gfx942_flash_use_cfvst(p);
}

bool rocke_unified_attn_enable_gfx942_flash_mask_limit(const rocke_unified_attention_problem_t* p,
                                                       const char* arch)
{
    if(!(enable_gfx942_fp16_flash(p, arch) || rocke_unified_attn_enable_gfx942_bf16_flash(p, arch)))
    {
        return false;
    }
    /* The mask-limit stack elides the per-element causal compare, which a
     * sliding window needs. */
    return p->sliding_window == 0;
}

bool rocke_unified_attn_enable_gfx942_flash_k_sliced_ring(
    const rocke_unified_attention_problem_t* p, const char* arch)
{
    bool bf16_flash = rocke_unified_attn_enable_gfx942_bf16_flash(p, arch);

    /* D128: sliding window routes to the 4-warp kernel and bf16 stays non-ring;
     * only fp16 D128 takes the (depth-2) ring. */
    if(arch_is(arch, "gfx942") && p->head_size == 128 && (p->sliding_window > 0 || bf16_flash))
    {
        return false;
    }
    if(!((enable_gfx942_fp16_flash(p, arch) || bf16_flash)
         && (p->head_size == 64 || p->head_size == 128)))
    {
        return false;
    }
    return p->max_seqlen_q > 1;
}

int rocke_unified_attn_select_gfx942_flash_ring_depth(const rocke_unified_attention_problem_t* p,
                                                      const char* arch)
{
    if(arch_is(arch, "gfx942") && p->head_size == 128 && enable_gfx942_fp16_flash(p, arch))
    {
        return 2;
    }
    return 3;
}

int rocke_unified_attn_select_gfx942_flash_k_slice_hd(const rocke_unified_attention_problem_t* p)
{
    return (p->head_size == 64) ? 16 : 32;
}

/* Python: _select_gfx942_flash_num_warps(problem, arch). */
static int select_gfx942_flash_num_warps(const rocke_unified_attention_problem_t* p,
                                         const char* arch)
{
    /* D128 sliding window runs non-ring, where nw=4 overflows LDS. */
    if(p->head_size == 128 && p->sliding_window > 0)
    {
        return 2;
    }
    if(rocke_unified_attn_enable_gfx942_bf16_flash(p, arch)
       && !rocke_unified_attn_enable_gfx942_flash_k_sliced_ring(p, arch))
    {
        int nw;
        rocke_unified_attn_gfx942_bf16_wide_geometry(p, arch, &nw, NULL);
        return nw;
    }
    return k_gfx942_flash_wide_num_warps;
}

int rocke_unified_attn_select_gfx942_flash_num_warps(const rocke_unified_attention_problem_t* p,
                                                     const char* arch)
{
    return select_gfx942_flash_num_warps(p, arch);
}

bool rocke_unified_attn_enable_gfx942_flash_q_direct(const rocke_unified_attention_problem_t* p,
                                                     const char* arch)
{
    return (enable_gfx942_fp16_flash(p, arch)
            || rocke_unified_attn_enable_gfx942_bf16_flash(p, arch))
           && p->head_size == 64;
}

const char*
    rocke_unified_attn_gfx942_flash_kv_cache_policy(const rocke_unified_attention_problem_t* p)
{
    (void)p;
    return "all";
}

bool rocke_unified_attn_enable_gfx942_flash_k_sliced_ldsseq(
    const rocke_unified_attention_problem_t* p, const char* arch)
{
    /* The LdsSeq K-slice slot order is opt-in in Python (HIPDNN_GFX942_K_LDSSEQ),
     * off by default, so no problem selects it here. */
    (void)p;
    (void)arch;
    return false;
}

/* ----------------------------------------------------- select_2d_tile_size */

/* Python: _enable_gfx942_fp16_flash gate inside _select_2d_tile_size for the
 * D64 force-T=64 branch. */
static int select_2d_tile_size(const rocke_unified_attention_problem_t* p, const char* arch)
{
    gfx942_4warp_route_t route;

    if(d256_gfx950_fast(p, arch))
    {
        return 64;
    }
    if(gfx942_4warp_route(p, arch, &route))
    {
        return route.tile_size;
    }
    if(arch_is(arch, "gfx1250"))
    {
        return p->block_size;
    }
    /* Sliding-window long-prefill FP8 exception. */
    if(p->use_fp8 && p->sliding_window > 0 && p->max_seqlen_q > 256)
    {
        return p->block_size;
    }
    /* gfx942 full-causal sink prefill: T=2*block_size (paired with mw16). */
    if(enable_gfx942_sink_prefill_tuned(p, arch))
    {
        return 2 * p->block_size;
    }
    /* gfx942 D64. */
    if(arch_is(arch, "gfx942") && p->head_size == 64)
    {
        if(enable_gfx942_fp16_flash(p, arch))
        {
            return 64;
        }
        return p->block_size;
    }
    /* gfx942 D128 (ALL dtypes): T=64. */
    if(arch_is(arch, "gfx942") && p->head_size == 128)
    {
        return 64;
    }
    /* bf16 transposed-combo sliding-window. */
    if(enable_combo_2d(p, arch) && p->sliding_window > 0)
    {
        return p->block_size;
    }
    /* Single-batch d128 sliding-window combo: T=64. */
    if(enable_single_batch_combo(p, arch) && p->sliding_window > 0 && p->head_size == 128)
    {
        return 64;
    }
    /* Single-batch d128/d64 prefill full-combo cohort: d128 -> 2*BS, d64 -> 128. */
    if(enable_single_batch_combo(p, arch))
    {
        if(p->head_size == 64)
        {
            /* bf16 h64kv8 no-SW fast_paged_kv_desc exception. */
            if(strcmp(p->dtype, "bf16") == 0 && p->num_query_heads == 64 && p->num_kv_heads == 8
               && p->sliding_window == 0)
            {
                return 64;
            }

            return 128;
        }
        /* FP8 K/V d128 and d192: T=64 (measured on gfx950). */
        if(p->use_fp8 || p->head_size == 192)
        {
            return 64;
        }
        /* d128 occupancy lever: K-single-buffer (see enable_d128_small_tile). */
        if(enable_d128_small_tile(p, arch))
        {
            return 2 * p->block_size;
        }
        return 2 * p->block_size;
    }
    /* Qwen3-30B-A3B prefill specialization. */
    if(p->head_size == 64 && p->block_size == 16 && p->num_seqs <= 1 && !p->use_fp8
       && strcmp(p->dtype, "bf16") == 0 && nqpk(p) >= 4)
    {
        if(p->max_seqlen_q >= 512 && p->max_seqlen_q <= 768)
        {
            return 128;
        }
        if(p->max_seqlen_q > 64)
        {
            return 64;
        }
    }
    return 2 * p->block_size;
}

int rocke_unified_attn_select_2d_tile_size(const rocke_unified_attention_problem_t* p,
                                           const char* arch)
{
    return select_2d_tile_size(p, arch);
}

/* ----------------------------------------------------- select_2d_num_warps */

int rocke_unified_attn_select_2d_num_warps(const rocke_unified_attention_problem_t* p,
                                           const char* arch)
{
    int target;
    gfx942_4warp_route_t route;

    if(d256_gfx950_fast(p, arch))
    {
        return 2;
    }
    if(gfx942_4warp_route(p, arch, &route))
    {
        return route.num_warps;
    }
    if(arch_is(arch, "gfx1250"))
    {
        return 1;
    }
    /* Small/medium gfx942 prefill light narrow path. */
    if(enable_gfx942_small_q_narrow(p, arch))
    {
        return (nqpk(p) == 1) ? 1 : 2;
    }
    /* gfx942 D128 fp16 flash/L4. */
    if(enable_gfx942_l4(p, arch))
    {
        return select_gfx942_flash_num_warps(p, arch);
    }
    /* gfx942 full-causal sink prefill: nw2 (with mw16/T32/register_pv) beats the
       nw4 D64 oracle up to 1.46x. */
    if(enable_gfx942_sink_prefill_tuned(p, arch))
    {
        return 2;
    }
    /* gfx942 D64 oracle. */
    if(arch_is(arch, "gfx942") && p->head_size == 64)
    {
        if(p->max_seqlen_q == 1 && !p->use_fp8)
        {
            return 1;
        }
        return 4;
    }
    if(enable_combo_2d(p, arch))
    {
        int t2 = (p->sliding_window > 0 && !p->use_fp8) ? 2 : 4;
        int HD = p->head_size;
        int BS = p->block_size;
        int T = select_2d_tile_size(p, arch);
        while(t2 > 1)
        {
            if((T * HD) < 64 * t2 * 8)
            {
                t2 /= 2;
                continue;
            }
            if((64 * 8) / HD > BS)
            {
                t2 /= 2;
                continue;
            }
            break;
        }
        return (t2 > 1) ? t2 : 1;
    }
    /* Single-batch d128/d64 prefill full-combo cohort (re-tuned by the
       joint num_warps x schedule sweep): d64 -> nw=4 (T=128); d128 -> nw=2
       (S<=1024, nw=2 + V-double-buffer OFF = 1.30x flash) / nw=4 (S>=2048,
       nw=4 wpe=2 lifts S=4096 to 0.885x). Subject to the same step-down. */
    if(enable_single_batch_combo(p, arch))
    {
        int t2;
        int HD = p->head_size;
        int BS = p->block_size;
        int T = select_2d_tile_size(p, arch);
        if(p->head_size == 64)
        {
            t2 = 4;
        }
        /* d128 softmax-MFMA-interleave cohort: widen to nw=4. The interleaved
           kernel is occupancy-BETTER than the shipped nw=2 (250 vs 296 VGPR,
           8 vs 4 waves/CU -- see enable_softmax_mfma_interleave), so the
           small-tile nw=2 reconciliation below does not apply. Overrides the
           _enable_d128_small_tile -> nw=2 rule for this cohort only. */
        else if(enable_softmax_mfma_interleave(p, arch))
        {
            t2 = 4;
        }
        /* RECONCILIATION: the d128 small-tile occupancy win (T=block_size
           -> 2 WG/CU) REQUIRES num_warps=2 for ALL seqlens; nw=4 + T=32 is
           occupancy-WORSE (56 KB LDS -> 1 WG/CU). Override the S>=2048 -> nw=4
           rule when the small-tile cohort is active. */
        else if(enable_d128_small_tile(p, arch))
        {
            t2 = 2;
        }
        else if(p->max_seqlen_q <= 1024)
        {
            t2 = 2;
        }
        else
        {
            t2 = 4;
        }
        while(t2 > 1)
        {
            if((T * HD) < 64 * t2 * 8)
            {
                t2 /= 2;
                continue;
            }
            if((64 * 8) / HD > BS)
            {
                t2 /= 2;
                continue;
            }
            break;
        }
        return (t2 > 1) ? t2 : 1;
    }
    /* Qwen3-30B-A3B prefill specialization. */
    if(p->head_size == 64 && p->block_size == 16 && p->num_seqs <= 1 && !p->use_fp8
       && strcmp(p->dtype, "bf16") == 0 && nqpk(p) >= 4)
    {
        if(p->max_seqlen_q <= 128)
        {
            target = 1;
        }
        else if(p->max_seqlen_q <= 768)
        {
            target = 2;
        }
        else
        {
            target = 4;
        }
    }
    else if(p->max_seqlen_q <= 64)
    {
        target = 1;
    }
    else if(p->max_seqlen_q <= 128)
    {
        target = 2;
    }
    else if(p->max_seqlen_q <= 256)
    {
        target = 4;
    }
    else if(p->num_seqs <= 1)
    {
        target = 2;
    }
    else if(nqpk(p) == 1 && p->head_size == 64 && !enable_combo_2d(p, arch))
    {
        target = (p->max_seqlen_q <= 512 || p->max_seqlen_q >= 1536) ? 2 : 4;
    }
    else
    {
        target = 4;
    }

    {
        int HD = p->head_size;
        int BS = p->block_size;
        int T = select_2d_tile_size(p, arch);
        const int WORK_BYTES = 2;
        /* Step down until all constraints are satisfied. */
        while(target > 1)
        {
            int THREADS = 64 * target;
            int BLOCK_M = 16 * target;
            int per_wave_tokens;
            int lds_bytes;
            if((T * HD) < THREADS * 8)
            {
                target /= 2;
                continue;
            }
            per_wave_tokens = (64 * 8) / HD;
            if(per_wave_tokens > BS)
            {
                target /= 2;
                continue;
            }
            lds_bytes = BLOCK_M * HD * WORK_BYTES + 2 * T * HD * WORK_BYTES
                        + 2 * T * HD * WORK_BYTES + BLOCK_M * T * WORK_BYTES + BLOCK_M * HD * 4;
            if(lds_bytes <= 96 * 1024)
            {
                break;
            }
            target /= 2;
        }
    }
    return (target > 1) ? target : 1;
}

/* ------------------------------------------------ select_2d_block_m_per_warp */

int rocke_unified_attn_select_2d_block_m_per_warp(const rocke_unified_attention_problem_t* p,
                                                  const char* arch)
{
    gfx942_4warp_route_t route;

    if(d256_gfx950_fast(p, arch))
    {
        return 32;
    }
    if(gfx942_4warp_route(p, arch, &route))
    {
        return route.block_m_per_warp;
    }
    if(arch_is(arch, "gfx1250"))
    {
        return 16;
    }
    if(enable_gfx942_small_q_narrow(p, arch) && !enable_gfx942_fp16_flash(p, arch))
    {
        return 16;
    }
    if(enable_gfx942_sink_prefill_tuned(p, arch))
    {
        return 16;
    }
    if(arch_is(arch, "gfx942") && p->head_size == 64)
    {
        return 32;
    }
    if(enable_gfx942_l4(p, arch))
    {
        return 32;
    }
    if(enable_transposed_qk_32x32(p, arch)) /* includes _enable_combo_2d */
    {
        return 32;
    }
    if(p->use_fp8 && p->max_seqlen_q > 256 && p->num_seqs >= 2)
    {
        return 32;
    }
    /* Qwen3-30B-A3B prefill specialization. */
    if(p->head_size == 64 && p->block_size == 16 && p->num_seqs <= 1 && !p->use_fp8
       && strcmp(p->dtype, "bf16") == 0 && nqpk(p) >= 4 && p->max_seqlen_q > 768
       && p->sliding_window == 0 && p->softcap == 0 && !p->use_sinks && !has_score_bias(p))
    {
        return 32;
    }
    return 16;
}

/* ----------------------------------------------------- kv_storage_dtype */

const char* rocke_unified_attn_kv_storage_dtype(const rocke_unified_attention_problem_t* p)
{
    return p->use_fp8 ? "fp8e4m3" : NULL;
}

/* ------------------------------------------------- select_2d_waves_per_eu */

/* Python: _select_2d_waves_per_eu(problem). Returns false (Python None) only on
 * gfx1250 without a waves_per_eu pin; a pin wins on every arch. */
bool rocke_unified_attn_select_2d_waves_per_eu(const rocke_unified_attention_problem_t* p,
                                               const char* arch,
                                               int* out_wpe)
{
    int wpe = 2;
    if(arch_is(arch, "gfx1250") && !p->waves_per_eu_set)
    {
        return false;
    }
    if(p->waves_per_eu_set)
    {
        wpe = p->waves_per_eu;
    }
    else if(enable_single_batch_combo(p, arch))
    {
        /* Single-batch combo (re-tuned by the joint num_warps x schedule
           sweep): wpe=2 across all seqlens. The prior wpe=3-at-S>=4096 rule
           regressed the cohort (d128 S4096 nw=4: wpe=2 0.881 > wpe=3 0.856). */
        wpe = 2;
    }
    else if(enable_combo_2d(p, arch))
    {
        wpe = 4;
    }
    else if(p->use_fp8 && p->max_seqlen_q > 256 && p->num_seqs >= 2)
    {
        wpe = 3;
    }
    /* gfx950 full-causal sink prefill: wpe=3 is a consistent 1.07-1.15x at
       Sq>=1024 over the shipped wpe=2 (same nw4/mw16/T64 geometry). Occupancy
       hint only, output-preserving. */
    else if(enable_gfx950_sink_prefill_wpe3(p, arch))
    {
        wpe = 3;
    }
    if(out_wpe != NULL)
    {
        *out_wpe = wpe;
    }
    return true;
}

/* ----------------------------------------------- 2D feature-gate predicates */

/* Python: _enable_register_pv(problem). */
static bool enable_register_pv(const rocke_unified_attention_problem_t* p, const char* arch)
{
    if(strcmp(p->dtype, "bf16") != 0)
    {
        return false;
    }
    if(p->use_sinks && !enable_gfx942_sink_prefill_tuned(p, arch))
    {
        return false;
    }
    if(p->sliding_window > 0)
    {
        return false;
    }
    if(p->softcap > 0 || has_score_bias(p))
    {
        return false;
    }
    if(rocke_unified_attn_kv_storage_dtype(p) != NULL)
    {
        return false;
    }
    /* use_register_pv requires the 16x16x32 path; conflicts with mfma_32x32. */
    if(enable_transposed_qk_32x32(p, arch)) /* == _enable_mfma_32x32 */
    {
        return false;
    }
    return true;
}

bool rocke_unified_attn_enable_combo_2d(const rocke_unified_attention_problem_t* p,
                                        const char* arch)
{
    return enable_combo_2d(p, arch);
}

bool rocke_unified_attn_enable_transposed_qk_32x32(const rocke_unified_attention_problem_t* p,
                                                   const char* arch)
{
    return enable_transposed_qk_32x32(p, arch);
}

bool rocke_unified_attn_enable_mfma_32x32(const rocke_unified_attention_problem_t* p,
                                          const char* arch)
{
    /* Python: _enable_mfma_32x32(problem) == _enable_transposed_qk_32x32. */
    return enable_transposed_qk_32x32(p, arch);
}

bool rocke_unified_attn_enable_transposed_half_local_pv(const rocke_unified_attention_problem_t* p,
                                                        const char* arch)
{
    /* Python: _enable_transposed_half_local_pv == _enable_transposed_qk_32x32. */
    return enable_transposed_qk_32x32(p, arch);
}

bool rocke_unified_attn_enable_register_pv(const rocke_unified_attention_problem_t* p,
                                           const char* arch)
{
    return enable_register_pv(p, arch);
}

/* Python: _gfx942_2d_body(problem, arch) -- the gfx942 tiled 2D body the main
 * builder resolves, from the selectors the spec builders read. `flash` is "" for
 * the narrow bodies, else how the wide transposed body stages K: "ring", "cfvst"
 * or "k1buf" ("plain" for neither). */
typedef struct
{
    const char* dtype;
    int head_size;
    int block_size;
    int num_warps;
    int tile_size;
    int block_m_per_warp;
    bool register_pv;
    bool sinks;
    bool windowed;
    const char* flash;
} gfx942_2d_body_t;

static gfx942_2d_body_t gfx942_2d_body(const rocke_unified_attention_problem_t* p, const char* arch)
{
    gfx942_2d_body_t body;
    body.dtype = p->dtype;
    body.head_size = p->head_size;
    body.block_size = p->block_size;
    body.register_pv = false;
    body.sinks = p->use_sinks;
    body.windowed = p->sliding_window > 0;
    body.flash = "";
    if(rocke_unified_attn_enable_gfx942_bf16_flash(p, arch))
    {
        body.block_m_per_warp = 32;
        if(rocke_unified_attn_enable_gfx942_flash_k_sliced_ring(p, arch))
        {
            body.num_warps = k_gfx942_flash_wide_num_warps;
            body.tile_size = 64;
            body.flash = "ring";
        }
        else
        {
            bool single_k;
            rocke_unified_attn_gfx942_bf16_wide_geometry(p, arch, &body.num_warps, &single_k);
            body.tile_size = rocke_unified_attn_gfx942_bf16_wide_tile_size(p, arch);
            body.flash = rocke_unified_attn_gfx942_bf16_wide_use_cfvst(p) ? "cfvst"
                         : single_k                                       ? "k1buf"
                                                                          : "plain";
        }
        return body;
    }
    body.num_warps = rocke_unified_attn_select_2d_num_warps(p, arch);
    body.tile_size = rocke_unified_attn_select_2d_tile_size(p, arch);
    body.block_m_per_warp = rocke_unified_attn_select_2d_block_m_per_warp(p, arch);
    if(enable_gfx942_fp16_flash(p, arch))
    {
        body.num_warps = select_gfx942_flash_num_warps(p, arch);
        body.flash = rocke_unified_attn_enable_gfx942_flash_k_sliced_ring(p, arch) ? "ring"
                     : rocke_unified_attn_gfx942_flash_use_cfvst(p)                ? "cfvst"
                     : rocke_unified_attn_gfx942_flash_use_single_buffer(p)        ? "k1buf"
                                                                                   : "plain";
        return body;
    }
    body.register_pv = enable_register_pv(p, arch);
    return body;
}

/* Python: _GFX942_2D_EXP2_FAST_WAVES_PER_EU. Waves per EU every measured body ran
 * at; a pin to another value keeps the knob off. */
#define G942_EXP2_FAST_WAVES_PER_EU 2

/* Python: _GFX942_2D_EXP2_FAST_BODIES. A body the gfx942 tiled 2D main builder
 * resolves, at the group sizes (query heads per KV head) it is on at; group[0]
 * == 0 is every group size. */
typedef struct
{
    gfx942_2d_body_t body;
    int group[3];
} gfx942_2d_fast_body_t;

#define G942_ANY \
    {            \
        0, 0, 0  \
    }
static const gfx942_2d_fast_body_t k_gfx942_2d_exp2_fast_bodies[] = {
    /* bf16, head size 128: narrow register-P bodies. */
    {{"bf16", 128, 16, 2, 64, 16, true, false, false, ""}, G942_ANY},
    {{"bf16", 128, 64, 2, 64, 16, true, false, false, ""}, G942_ANY},
    /* bf16, head size 128: narrow with sinks, wide transposed with K single buffer. */
    {{"bf16", 128, 64, 2, 64, 16, false, true, false, ""}, {4, 8, 0}},
    {{"bf16", 128, 16, 2, 64, 32, false, false, false, "k1buf"}, {1, 4, 0}},
    /* bf16, head size 64. */
    {{"bf16", 64, 64, 1, 64, 32, true, false, false, ""}, {8, 0, 0}},
    {{"bf16", 64, 16, 2, 16, 16, true, false, false, ""}, {8, 0, 0}},
    {{"bf16", 64, 32, 2, 32, 16, true, false, false, ""}, {8, 0, 0}},
    {{"bf16", 64, 16, 2, 32, 16, true, true, false, ""}, {8, 0, 0}},
    {{"bf16", 64, 16, 4, 16, 32, false, true, false, ""}, {8, 0, 0}},
    {{"bf16", 64, 16, 4, 16, 32, false, true, true, ""}, {8, 0, 0}},
    {{"bf16", 64, 16, 4, 16, 32, false, false, true, ""}, {4, 0, 0}},
    {{"bf16", 64, 16, 4, 64, 32, false, false, false, "ring"}, {8, 0, 0}},
    {{"bf16", 64, 32, 4, 64, 32, false, false, false, "ring"}, {8, 0, 0}},
    /* fp16, head size 128. */
    {{"fp16", 128, 16, 2, 64, 16, false, false, false, ""}, {4, 0, 0}},
    {{"fp16", 128, 64, 2, 64, 16, false, false, false, ""}, G942_ANY},
    {{"fp16", 128, 64, 2, 64, 16, false, true, false, ""}, {4, 8, 0}},
    {{"fp16", 128, 64, 4, 64, 32, false, false, false, "cfvst"}, {4, 0, 0}},
    {{"fp16", 128, 16, 4, 64, 32, false, false, false, "ring"}, {1, 4, 0}},
    {{"fp16", 128, 64, 4, 64, 32, false, false, false, "ring"}, G942_ANY},
    /* fp16, head size 256 and 64. */
    {{"fp16", 256, 16, 1, 32, 16, false, false, false, ""}, {8, 0, 0}},
    {{"fp16", 64, 16, 2, 16, 16, false, false, false, ""}, {8, 0, 0}},
    {{"fp16", 64, 32, 2, 32, 16, false, false, false, ""}, {8, 0, 0}},
    {{"fp16", 64, 16, 4, 16, 32, false, true, false, ""}, {8, 0, 0}},
    {{"fp16", 64, 16, 4, 16, 32, false, false, true, ""}, {4, 0, 0}},
    {{"fp16", 64, 64, 4, 64, 32, false, false, false, "cfvst"}, {8, 0, 0}},
    {{"fp16", 64, 16, 4, 64, 32, false, false, false, "ring"}, {8, 0, 0}},
    {{"fp16", 64, 32, 4, 64, 32, false, false, false, "ring"}, {8, 0, 0}},
};
#undef G942_ANY

/* Python: _exp2_fast_excluded(problem). A feature no exp2_fast cohort of any arch
 * was measured with: softcap, ALiBi, QQ bias or additive bias, FP8 K/V storage, an
 * LSE output, a non-default mask and 64-bit KV addressing. */
static bool exp2_fast_excluded(const rocke_unified_attention_problem_t* p)
{
    return p->softcap > 0 || has_score_bias(p) || p->use_fp8 || p->emit_lse || p->causal_top_left
           || p->right_bound != 0 || enable_i64_kv_addr(p);
}

/* Python: _enable_gfx942_2d_exp2_fast(problem). Off for a waves-per-EU pin other
 * than the measured value and for an explicit hipcc backend pin (every measured
 * shape ran the LLVM backend; gfx942 never auto-selects hipcc). The bf16 rows (13
 * of the 27) carry the bf16 |V| <= 2^64 precondition described at
 * rocke_unified_attn_enable_2d_exp2_fast below; the fp16 rows are unaffected. */
static bool enable_gfx942_2d_exp2_fast(const rocke_unified_attention_problem_t* p)
{
    const char* arch = "gfx942";
    gfx942_2d_body_t body;
    const int group = nqpk(p);
    int wpe = 0;
    size_t i;

    if(exp2_fast_excluded(p) || rocke_unified_attn_gfx942_4warp_fast(p, arch)
       || !rocke_unified_attn_select_2d_waves_per_eu(p, arch, &wpe)
       || wpe != G942_EXP2_FAST_WAVES_PER_EU
       || (p->compile_backend != NULL && strcmp(p->compile_backend, "hipcc") == 0))
    {
        return false;
    }
    body = gfx942_2d_body(p, arch);
    for(i = 0; i < sizeof(k_gfx942_2d_exp2_fast_bodies) / sizeof(k_gfx942_2d_exp2_fast_bodies[0]);
        ++i)
    {
        const gfx942_2d_fast_body_t* e = &k_gfx942_2d_exp2_fast_bodies[i];
        if(strcmp(e->body.dtype, body.dtype) != 0 || e->body.head_size != body.head_size
           || e->body.block_size != body.block_size || e->body.num_warps != body.num_warps
           || e->body.tile_size != body.tile_size
           || e->body.block_m_per_warp != body.block_m_per_warp
           || e->body.register_pv != body.register_pv || e->body.sinks != body.sinks
           || e->body.windowed != body.windowed || strcmp(e->body.flash, body.flash) != 0)
        {
            continue;
        }
        if(e->group[0] == 0)
        {
            return true;
        }
        for(int g = 0; g < 3 && e->group[g] != 0; ++g)
        {
            if(e->group[g] == group)
            {
                return true;
            }
        }
        return false;
    }
    return false;
}

/* Python: _GFX942_2D_BOUNDARY_TILE_MASK_BODIES. The gfx942 tiled 2D bodies whose
 * use_boundary_tile_mask default is on, at the group sizes (query heads per KV head)
 * they are on at: the wide transposed K-ring body without a window (bf16 and fp16 at
 * head size 64, fp16 at head size 128) and the head size 256 fp16 sliding-window
 * 16x16 body. */
static const gfx942_2d_fast_body_t k_gfx942_2d_boundary_tile_mask_bodies[] = {
    {{"bf16", 64, 16, 4, 64, 32, false, false, false, "ring"}, {8, 0, 0}},
    {{"bf16", 64, 32, 4, 64, 32, false, false, false, "ring"}, {8, 0, 0}},
    {{"fp16", 64, 16, 4, 64, 32, false, false, false, "ring"}, {8, 0, 0}},
    {{"fp16", 64, 32, 4, 64, 32, false, false, false, "ring"}, {8, 0, 0}},
    {{"fp16", 128, 16, 4, 64, 32, false, false, false, "ring"}, {1, 4, 0}},
    {{"fp16", 256, 16, 1, 32, 16, false, false, true, ""}, {1, 0, 0}},
};

/* Python: _GFX942_2D_BOUNDARY_TILE_MASK_NARROW_WINDOW_MAX / _WIDE_WINDOW_MIN. The
 * window widths the windowed body was measured at; a width in between keeps the
 * always-masked softmax. */
#define G942_BTM_NARROW_WINDOW_MAX 256
#define G942_BTM_WIDE_WINDOW_MIN 512

/* Python: _enable_gfx942_2d_boundary_tile_mask(problem). The same off-rules as the
 * exp2_fast selector above (the shared exp2_fast_excluded list, a waves-per-EU pin,
 * an explicit hipcc pin, the 4-wave GQA cohorts, whose builders refuse the knob) plus
 * pure-decode batches (max_seqlen_q == 1): the A/B measured prefill shapes only. */
static bool enable_gfx942_2d_boundary_tile_mask(const rocke_unified_attention_problem_t* p)
{
    const char* arch = "gfx942";
    gfx942_2d_body_t body;
    const int group = nqpk(p);
    int wpe = 0;
    size_t i;

    if(exp2_fast_excluded(p) || p->max_seqlen_q == 1
       || rocke_unified_attn_gfx942_4warp_fast(p, arch)
       || !rocke_unified_attn_select_2d_waves_per_eu(p, arch, &wpe)
       || wpe != G942_EXP2_FAST_WAVES_PER_EU
       || (p->compile_backend != NULL && strcmp(p->compile_backend, "hipcc") == 0))
    {
        return false;
    }
    if(p->sliding_window > G942_BTM_NARROW_WINDOW_MAX
       && p->sliding_window < G942_BTM_WIDE_WINDOW_MIN)
    {
        return false;
    }
    body = gfx942_2d_body(p, arch);
    for(i = 0; i < sizeof(k_gfx942_2d_boundary_tile_mask_bodies)
                       / sizeof(k_gfx942_2d_boundary_tile_mask_bodies[0]);
        ++i)
    {
        const gfx942_2d_fast_body_t* e = &k_gfx942_2d_boundary_tile_mask_bodies[i];
        if(strcmp(e->body.dtype, body.dtype) != 0 || e->body.head_size != body.head_size
           || e->body.block_size != body.block_size || e->body.num_warps != body.num_warps
           || e->body.tile_size != body.tile_size
           || e->body.block_m_per_warp != body.block_m_per_warp
           || e->body.register_pv != body.register_pv || e->body.sinks != body.sinks
           || e->body.windowed != body.windowed || strcmp(e->body.flash, body.flash) != 0)
        {
            continue;
        }
        for(int g = 0; g < 3 && e->group[g] != 0; ++g)
        {
            if(e->group[g] == group)
            {
                return true;
            }
        }
        return false;
    }
    return false;
}

/* Python: _enable_2d_boundary_tile_mask(problem, arch). Tiled 2D: whether the spec
 * for the problem takes use_boundary_tile_mask. Only gfx942 has adopted bodies; every
 * gfx950 problem resolves off. */
bool rocke_unified_attn_enable_2d_boundary_tile_mask(const rocke_unified_attention_problem_t* p,
                                                     const char* arch)
{
    return arch_is(arch, "gfx942") && enable_gfx942_2d_boundary_tile_mask(p);
}

/* Python: _enable_2d_exp2_fast(problem, arch). gfx942 decides through
 * enable_gfx942_2d_exp2_fast; the rest of this comment is the gfx950 rule.
 * Both arches take P and alpha through the single-instruction exp2_fast, which
 * flushes results below 2^-126. That cannot move the running sum or an fp16
 * output; for bf16 V, O moves by at most (keys seen) * 2^-126 * max|V| (below
 * 2^-42 for |V| <= 2^64 and 2^20 keys).
 * Precondition of the bf16 bodies: |V| <= 2^64. Past it the knob drops terms with
 * p < 2^-126 that the guarded exponential keeps; at |V| near 2^127 with a key more
 * than 126 log2 units below the row max that is an O(1) term (the knob gives 0
 * where the guarded form gives about 1). A caller whose bf16 V can exceed the
 * bound keeps the guarded form through an explicit tuning spec, which is knob-off
 * unless its knob axis sets the flag.
 * gfx950 tiled 2D is on only for the kernel bodies an on-silicon A/B put ahead
 * as a whole cohort.
 * A body is a resolved spec family, never a sequence length. 64-bit KV
 * addressing is off everywhere (no measured body used it), and a case that names
 * a group size is measured at that group only:
 *   - head size 128, the single-sequence softmax-MFMA interleave body, no sinks,
 *     at block size 16 or 64, any group size (measured at group sizes 1, 4, 5, 7,
 *     8 and 16 and ahead at every one, so the group size does not define the body):
 *       - without a window: bf16 at either block size, fp16 at block size 64;
 *       - with a sliding window: bf16, block size 16, group size 4;
 *   - head size 64, bf16, group size 8: the no-window, no-sinks transposed combo
 *     at tile 64 or 128 (block size 32), and the single-sequence sink combo at
 *     block size 16: tile 64 without a window, tile 128 with one;
 *   - register-resident P, bf16, one-token queries: head size 64 at block 16 /
 *     tile 32 / group 8, head size 128 at block 64 / tile 128 / group 4, head size
 *     256 at block 64 / tile 128 / group 8.
 * Off for everything else, notably head size 128 multi-sequence prefill and head
 * size 256 prefill (measured, rejected), every body that was not measured, fp16
 * at block size 16 or with a window, non-default masks, and any spec with
 * softcap, ALiBi, QQ bias, additive bias, FP8 K/V storage or an LSE output. */
bool rocke_unified_attn_enable_2d_exp2_fast(const rocke_unified_attention_problem_t* p,
                                            const char* arch)
{
    if(arch_is(arch, "gfx942"))
    {
        return enable_gfx942_2d_exp2_fast(p);
    }
    if(!arch_is(arch, "gfx950"))
    {
        return false;
    }
    if(exp2_fast_excluded(p))
    {
        return false;
    }
    const bool bf16 = strcmp(p->dtype, "bf16") == 0;
    const int group = nqpk(p);
    const bool windowed = p->sliding_window != 0;
    if(p->head_size == 128 && (p->block_size == 16 || p->block_size == 64) && !p->use_sinks)
    {
        if(enable_softmax_mfma_interleave(p, arch))
        {
            if(windowed)
            {
                return bf16 && p->block_size == 16 && group == 4;
            }
            return bf16 || p->block_size == 64;
        }
    }
    if(!bf16)
    {
        return false;
    }
    if(p->head_size == 64 && group == 8)
    {
        const int tile = select_2d_tile_size(p, arch);
        if(p->use_sinks)
        {
            if(p->block_size == 16 && tile == (windowed ? 128 : 64) && p->num_seqs == 1
               && enable_single_batch_combo(p, arch))
            {
                return true;
            }
        }
        else if((tile == 64 || tile == 128) && !windowed && enable_combo_2d(p, arch))
        {
            return true;
        }
    }
    /* Register-P decode bodies: (block size, tile size, group size) by head size. */
    int block = 0;
    int tile = 0;
    int body_group = 0;
    switch(p->head_size)
    {
    case 64:
        block = 16;
        tile = 32;
        body_group = 8;
        break;
    case 128:
        block = 64;
        tile = 128;
        body_group = 4;
        break;
    case 256:
        block = 64;
        tile = 128;
        body_group = 8;
        break;
    default:
        return false;
    }
    return p->max_seqlen_q == 1 && p->block_size == block && select_2d_tile_size(p, arch) == tile
           && group == body_group && !d256_gfx950_fast(p, arch) && enable_register_pv(p, arch);
}

bool rocke_unified_attn_enable_single_batch_combo(const rocke_unified_attention_problem_t* p,
                                                  const char* arch)
{
    return enable_single_batch_combo(p, arch);
}

bool rocke_unified_attn_enable_transposed_subflags(const rocke_unified_attention_problem_t* p,
                                                   const char* arch)
{
    return enable_transposed_subflags(p, arch);
}

bool rocke_unified_attn_enable_d128_small_tile(const rocke_unified_attention_problem_t* p,
                                               const char* arch)
{
    return enable_d128_small_tile(p, arch);
}

bool rocke_unified_attn_enable_softmax_mfma_interleave(const rocke_unified_attention_problem_t* p,
                                                       const char* arch)
{
    return enable_softmax_mfma_interleave(p, arch);
}

bool rocke_unified_attn_enable_v_double_buffer(const rocke_unified_attention_problem_t* p,
                                               const char* arch)
{
    return enable_v_double_buffer(p, arch);
}

bool rocke_unified_attn_enable_early_v_schedule(const rocke_unified_attention_problem_t* p,
                                                const char* arch)
{
    return enable_early_v_schedule(p, arch);
}

/* --------------------------------------------------------- fp8 MFMA QK */

bool rocke_unified_attn_fp8_qk_loader_fits(const rocke_unified_attention_problem_t* p,
                                           const char* arch,
                                           int tile_size,
                                           int num_warps)
{
    /* The async fp8 K loader moves 16, 12 or 4 bytes per lane per call; one of
     * those payloads must evenly tile the T*HD K bytes of an iteration. */
    static const int bytes_per_lane[] = {16, 12, 4};
    int tile_bytes;
    int threads;
    size_t i;

    if(tile_size <= 0)
    {
        tile_size = rocke_unified_attn_select_2d_tile_size(p, arch);
    }
    if(num_warps <= 0)
    {
        num_warps = rocke_unified_attn_select_2d_num_warps(p, arch);
    }
    tile_bytes = tile_size * p->head_size;
    threads = num_warps * 64;
    for(i = 0; i < sizeof(bytes_per_lane) / sizeof(bytes_per_lane[0]); ++i)
    {
        int payload = threads * bytes_per_lane[i];
        if(tile_bytes >= payload && tile_bytes % payload == 0)
        {
            return true;
        }
    }
    return false;
}

bool rocke_unified_attn_enable_fp8_mfma_qk(const rocke_unified_attention_problem_t* p,
                                           const char* arch,
                                           int tile_size,
                                           int num_warps)
{
    if(!p->use_fp8)
    {
        return false;
    }
    /* The combo reads K from LDS at the working dtype, so it needs the
     * sync-dequant loader. */
    if(enable_combo_2d(p, arch))
    {
        return false;
    }
    /* Long prefill stays on the sync-dequant path. */
    if(p->max_seqlen_q > 256)
    {
        return false;
    }
    if(tile_size <= 0)
    {
        tile_size = rocke_unified_attn_select_2d_tile_size(p, arch);
    }
    if(!rocke_unified_attn_fp8_qk_loader_fits(p, arch, tile_size, num_warps))
    {
        return false;
    }
    return p->sliding_window > 0 || p->max_seqlen_k <= 16 * tile_size;
}

/* ----------------------------------------- tiled_spec_from_problem */

/* The problem-shape fields every spec builder copies (spec_builder). */
static rocke_attention_tiled_2d_spec_t
    spec_problem_fields(const rocke_unified_attention_problem_t* p)
{
    rocke_attention_tiled_2d_spec_t s = rocke_attention_tiled_2d_spec_default();
    s.head_size = p->head_size;
    s.block_size = p->block_size;
    s.num_query_heads = p->num_query_heads;
    s.num_kv_heads = p->num_kv_heads;
    s.dtype = p->dtype;
    s.use_sinks = p->use_sinks;
    s.sliding_window = p->sliding_window;
    s.has_softcap = (p->softcap > 0);
    s.use_alibi = p->use_alibi;
    s.use_qq_bias = p->use_qq_bias;
    s.use_additive_bias = p->use_additive_bias; /* gfx950 only, like the Python tail */
    s.num_seqs = p->num_seqs;
    return s;
}

static void spec_set_waves_per_eu(rocke_attention_tiled_2d_spec_t* s,
                                  const rocke_unified_attention_problem_t* p,
                                  const char* arch)
{
    int wpe = 2;
    if(rocke_unified_attn_select_2d_waves_per_eu(p, arch, &wpe))
    {
        s->has_waves_per_eu = true;
        s->waves_per_eu = wpe;
    }
}

/* Python: spec_builder._base_2d_generic_fields(problem, arch) -- the generic
 * (non-flash) fields every arch's generic builder shares. */
static rocke_attention_tiled_2d_spec_t
    spec_base_2d_generic(const rocke_unified_attention_problem_t* p, const char* arch)
{
    rocke_attention_tiled_2d_spec_t s = spec_problem_fields(p);
    bool combo = enable_combo_2d(p, arch);
    bool combo_no_sw = combo && (p->sliding_window == 0);
    bool subflags = enable_transposed_subflags(p, arch);
    /* Sinks on the transposed 32x32 path seed the running max per lane row, which
     * only the scalar-state layout maps correctly, so sinks always take it. */
    bool scalar_state = combo || subflags || (p->use_sinks && enable_transposed_qk_32x32(p, arch));
    bool bias_active = (p->softcap > 0) || has_score_bias(p);
    bool mask_opts = (combo_no_sw && !bias_active) || subflags;
    int tile_size = rocke_unified_attn_select_2d_tile_size(p, arch);

    s.num_warps = rocke_unified_attn_select_2d_num_warps(p, arch);
    spec_set_waves_per_eu(&s, p, arch);
    s.kv_storage_dtype = rocke_unified_attn_kv_storage_dtype(p);
    s.has_tile_size = true;
    s.tile_size = tile_size;
    s.block_m_per_warp = rocke_unified_attn_select_2d_block_m_per_warp(p, arch);
    /* _enable_mfma_32x32 and _enable_transposed_half_local_pv are both
     * _enable_transposed_qk_32x32. */
    s.use_mfma_32x32 = enable_transposed_qk_32x32(p, arch);
    s.use_transposed_qk_32x32 = s.use_mfma_32x32;
    s.use_transposed_half_local_pv = s.use_mfma_32x32;
    s.use_transposed_scalar_state = scalar_state;
    s.use_transposed_mask_once = mask_opts;
    s.use_transposed_mask_limit = mask_opts;
    s.use_mfma32_skip_legacy_qreg = combo || subflags;
    s.use_early_v_schedule = enable_early_v_schedule(p, arch);
    /* The fast descriptor is bf16-only (the spec validator enforces it). */
    s.use_fast_paged_kv_desc = combo_no_sw && (strcmp(p->dtype, "bf16") == 0) && !p->use_fp8
                               && (p->num_query_heads == 64) && (p->num_kv_heads == 8)
                               && tile_size == 64;
    s.use_register_pv = enable_register_pv(p, arch);
    s.use_fp8_mfma_qk = rocke_unified_attn_enable_fp8_mfma_qk(p, arch, 0, 0);
    s.use_i64_kv_addr = enable_i64_kv_addr(p);
    return s;
}

/* Python: spec_builder._spec_generic_2d_non_gfx950(problem, arch). */
static rocke_attention_tiled_2d_spec_t
    spec_generic_2d_non_gfx950(const rocke_unified_attention_problem_t* p, const char* arch)
{
    rocke_attention_tiled_2d_spec_t s = spec_base_2d_generic(p, arch);
    s.use_exp2_fast = rocke_unified_attn_enable_2d_exp2_fast(p, arch);
    s.use_boundary_tile_mask = rocke_unified_attn_enable_2d_boundary_tile_mask(p, arch);
    return s;
}

/* Python: spec_builder._spec_gfx950_generic(problem, arch). */
static rocke_attention_tiled_2d_spec_t
    spec_gfx950_generic(const rocke_unified_attention_problem_t* p, const char* arch)
{
    rocke_attention_tiled_2d_spec_t s = spec_base_2d_generic(p, arch);

    s.use_v_double_buffer = enable_v_double_buffer(p, arch);
    /* _enable_sched_barrier: the V-double-buffer cohort at head_size 128. */
    s.use_sched_barrier = s.use_v_double_buffer && (p->head_size == 128);
    /* _enable_k_single_buffer: the d128 small-tile cohort, when Q fits the lone
     * K slot (block_m <= tile_size). */
    {
        int block_m_ks = s.num_warps * s.block_m_per_warp;
        int t_eff_ks = s.has_tile_size ? s.tile_size : s.block_size;
        s.use_k_single_buffer = enable_d128_small_tile(p, arch) && (block_m_ks <= t_eff_ks);
    }
    if(enable_softmax_mfma_interleave(p, arch))
    {
        s.use_softmax_mfma_interleave = true;
        s.softmax_interleave_mode = 1;
    }
    s.causal_top_left = p->causal_top_left;
    s.right_bound = p->right_bound;
    s.use_exp2_fast = rocke_unified_attn_enable_2d_exp2_fast(p, arch);
    s.use_boundary_tile_mask = rocke_unified_attn_enable_2d_boundary_tile_mask(p, arch);

    /* D256 bf16 prefill fast route: pin the 32x32 transposed stack, the
     * direct-to-register Q gather, the mask phase split, the K-slab LDS pad and
     * the mode-2 softmax<->MFMA interleave on top of the gated geometry
     * (Python _d256_gfx950_spec_overrides). */
    if(d256_gfx950_fast(p, arch))
    {
        s.use_mfma_32x32 = true;
        s.use_transposed_qk_32x32 = true;
        s.use_q_direct_reg = true;
        s.use_transposed_half_local_pv = true;
        s.use_transposed_scalar_state = true;
        s.use_transposed_mask_once = true;
        s.use_transposed_mask_limit = true;
        s.use_mask_phase_split = true;
        s.use_register_pv = false;
        s.use_k_single_buffer = true;
        s.use_v_double_buffer = false;
        s.use_early_v_schedule = false;
        s.use_sched_barrier = false;
        s.use_softmax_mfma_interleave = true;
        s.softmax_interleave_mode = 2;
        s.softmax_interleave_groups = 4;
        s.use_fast_paged_kv_desc = false;
        s.use_mfma32_skip_legacy_qreg = false;
        s.use_kq_lds_pad = true;
        s.kq_lds_pad_halves = 16;
        s.use_qblock_reverse = true;
    }
    return s;
}

/* The gfx942 flash builders share everything but the geometry and K staging. */
static rocke_attention_tiled_2d_spec_t spec_gfx942_flash(const rocke_unified_attention_problem_t* p,
                                                         const char* arch,
                                                         int num_warps,
                                                         int tile_size,
                                                         int block_m_per_warp,
                                                         bool use_cfvst,
                                                         bool use_k_single_buffer,
                                                         bool use_k_sliced_ring)
{
    rocke_attention_tiled_2d_spec_t s = spec_problem_fields(p);
    bool use_mask_limit = rocke_unified_attn_enable_gfx942_flash_mask_limit(p, arch);

    s.num_warps = num_warps;
    spec_set_waves_per_eu(&s, p, arch);
    s.kv_storage_dtype = rocke_unified_attn_kv_storage_dtype(p);
    s.has_tile_size = true;
    s.tile_size = tile_size;
    s.block_m_per_warp = block_m_per_warp;
    s.use_mfma_32x32x8 = true;
    s.use_transposed_qk_32x32 = true;
    s.use_transposed_scalar_state = use_mask_limit;
    s.use_transposed_invariant_hoist = use_mask_limit;
    s.use_transposed_mask_once = use_mask_limit;
    s.use_transposed_mask_limit = use_mask_limit;
    s.use_conflict_free_v_store = use_cfvst;
    s.use_k_single_buffer = use_k_single_buffer;
    s.use_k_sliced_ring = use_k_sliced_ring;
    s.ring_depth = rocke_unified_attn_select_gfx942_flash_ring_depth(p, arch);
    s.k_slice_hd = rocke_unified_attn_select_gfx942_flash_k_slice_hd(p);
    s.use_k_sliced_ldsseq = rocke_unified_attn_enable_gfx942_flash_k_sliced_ldsseq(p, arch);
    s.use_q_direct_global = rocke_unified_attn_enable_gfx942_flash_q_direct(p, arch);
    s.kv_cache_policy = rocke_unified_attn_gfx942_flash_kv_cache_policy(p);
    s.use_i64_kv_addr = enable_i64_kv_addr(p);
    s.use_exp2_fast = rocke_unified_attn_enable_2d_exp2_fast(p, arch);
    s.use_boundary_tile_mask = rocke_unified_attn_enable_2d_boundary_tile_mask(p, arch);
    return s;
}

/* Python: spec_builder._spec_gfx942_fp16_flash(problem, arch). */
static rocke_attention_tiled_2d_spec_t
    spec_gfx942_fp16_flash(const rocke_unified_attention_problem_t* p, const char* arch)
{
    return spec_gfx942_flash(p,
                             arch,
                             select_gfx942_flash_num_warps(p, arch),
                             rocke_unified_attn_select_2d_tile_size(p, arch),
                             rocke_unified_attn_select_2d_block_m_per_warp(p, arch),
                             rocke_unified_attn_gfx942_flash_use_cfvst(p),
                             rocke_unified_attn_gfx942_flash_use_single_buffer(p),
                             rocke_unified_attn_enable_gfx942_flash_k_sliced_ring(p, arch));
}

/* Python: spec_builder._spec_gfx942_bf16_flash(problem, arch). With the sliced-K
 * ring it takes the fp16 ring geometry (the wide warp count, cfvst, T=64);
 * otherwise the bf16-wide geometry. */
static rocke_attention_tiled_2d_spec_t
    spec_gfx942_bf16_flash(const rocke_unified_attention_problem_t* p, const char* arch)
{
    bool use_ring = rocke_unified_attn_enable_gfx942_flash_k_sliced_ring(p, arch);
    int nw;
    bool single_k;
    bool use_cfvst;

    if(use_ring)
    {
        nw = k_gfx942_flash_wide_num_warps;
        single_k = false;
        use_cfvst = true;
    }
    else
    {
        rocke_unified_attn_gfx942_bf16_wide_geometry(p, arch, &nw, &single_k);
        use_cfvst = rocke_unified_attn_gfx942_bf16_wide_use_cfvst(p);
    }
    return spec_gfx942_flash(p,
                             arch,
                             nw,
                             use_ring ? 64 : rocke_unified_attn_gfx942_bf16_wide_tile_size(p, arch),
                             32,
                             use_cfvst,
                             single_k,
                             use_ring);
}

/* Python: attention_spec_builder._tiled_spec_from_problem(problem, arch), branch
 * for branch. gfx1250 (no C++ tiled-2D spec) and a NULL arch return the
 * default spec. Python's caller (attention_unified._tiled_spec_from_problem)
 * then runs _resolve_lds_budget; here the caller runs
 * rocke_unified_attn_resolve_lds_budget, and on gfx942 the spec validator
 * (Python runs __post_init__ when it constructs the spec). */
rocke_attention_tiled_2d_spec_t
    rocke_unified_attn_tiled_spec_from_problem(const rocke_unified_attention_problem_t* p,
                                               const char* arch)
{
    if(arch == NULL || arch_is(arch, "gfx1250"))
    {
        return rocke_attention_tiled_2d_spec_default();
    }
    /* The gfx942 4-warp GQA cohort takes the generic spec, not the flash one. */
    if(rocke_unified_attn_enable_gfx942_bf16_flash(p, arch)
       && !rocke_unified_attn_gfx942_4warp_fast(p, arch))
    {
        return spec_gfx942_bf16_flash(p, arch);
    }
    if(enable_gfx942_fp16_flash(p, arch) && !rocke_unified_attn_gfx942_4warp_fast(p, arch))
    {
        return spec_gfx942_fp16_flash(p, arch);
    }
    if(arch_is(arch, "gfx950"))
    {
        return spec_gfx950_generic(p, arch);
    }
    return spec_generic_2d_non_gfx950(p, arch);
}

/* --------------------------------------------------- LDS-budget resolver */
/* Python: _out_stripe_cols / _tiled_2d_lds_bytes / _kv_lds_elem_bytes /
 * _lds_bytes_regpv / _ldsfix_single_k / _ldsfix_tile64 / _resolve_lds_budget
 * (rocke/instances/common/attention_unified.py). Mirrors the selection-layer
 * LDS-budget shrink so a gfx950 register-PV D256 spec that would overflow the
 * 160 KB cap is deterministically reduced (single-buffer K, then T=64) instead
 * of failing comgr CODEGEN. Byte-faithful with the Python arithmetic; the
 * provider spec-assembly path calls the resolver right after it builds a spec
 * from the selectors above. */

/* Acc is always 16-bit: the fp8 lever changes only the K/V *cache* width, never
 * the output accumulator (mirrors Python _ACC_LDS_ELEM_BYTES). */
#define ROCKE_ATTN_ACC_LDS_ELEM_BYTES 2

static int attn_out_stripe_cols(int head_size)
{
    return (head_size <= 64) ? 32 : head_size;
}

int rocke_unified_attn_tiled_2d_lds_bytes(int tile_size,
                                          int head_size,
                                          int block_m,
                                          int kv_elem_bytes,
                                          int k_slots,
                                          int v_slots,
                                          bool include_q_lds,
                                          bool include_p_lds,
                                          int v_pad)
{
    int k_bytes = k_slots * tile_size * head_size * kv_elem_bytes;
    int v_bytes = v_slots * (tile_size + v_pad) * head_size * kv_elem_bytes;
    int p_bytes = include_p_lds ? block_m * (tile_size + 8) * kv_elem_bytes : 0;
    /* Q aliases the K slab when it fits under the double-buffer window. */
    int q_bytes
        = (include_q_lds && block_m > 2 * tile_size) ? block_m * head_size * kv_elem_bytes : 0;
    int acc_bytes = block_m * attn_out_stripe_cols(head_size) * ROCKE_ATTN_ACC_LDS_ELEM_BYTES;
    return k_bytes + v_bytes + p_bytes + q_bytes + acc_bytes;
}

/* Byte width of one K/V element as stored in LDS: 1 for the fp8 cache, else 2 (bf16/fp16). */
static int attn_kv_lds_elem_bytes(const rocke_attention_tiled_2d_spec_t* s)
{
    const char* kv = s->kv_storage_dtype;
    if(kv != NULL
       && (strcmp(kv, "fp8e4m3") == 0 || strcmp(kv, "bf8e5m2") == 0 || strcmp(kv, "fp8") == 0
           || strcmp(kv, "bf8") == 0 || strcmp(kv, "e4m3") == 0 || strcmp(kv, "e5m2") == 0))
        return 1;
    return 2; /* bf16 / fp16 K/V in LDS */
}

static int attn_spec_tile_size_eff(const rocke_attention_tiled_2d_spec_t* s)
{
    return s->has_tile_size ? s->tile_size : s->block_size;
}

/* Python: _lds_bytes_regpv -- exact register-PV footprint (K/V tiles + Acc;
 * Q/P^T/O register-resident). */
static int attn_lds_bytes_regpv(const rocke_attention_tiled_2d_spec_t* s)
{
    int block_m = s->num_warps * s->block_m_per_warp;
    return rocke_unified_attn_tiled_2d_lds_bytes(attn_spec_tile_size_eff(s),
                                                 s->head_size,
                                                 block_m,
                                                 attn_kv_lds_elem_bytes(s),
                                                 s->use_k_single_buffer ? 1 : 2,
                                                 s->use_v_double_buffer ? 2 : 1,
                                                 /*include_q_lds=*/false,
                                                 /*include_p_lds=*/false,
                                                 /*v_pad=*/0);
}

/* Python builds a gfx950 lever candidate with dataclasses.replace(), which re-runs
 * the spec's __post_init__; a ValueError makes the lever n/a and any other error
 * propagates. Returns the ValueError text, or "" when the candidate is valid. */
static std::string attn_gfx950_lever_rejection(const rocke_attention_tiled_2d_spec_t* s)
{
    char reason[ROCKE_ERR_MSG_CAP];
    const rocke_status_t st
        = rocke_gfx950_attention_tiled_2d_validate_spec(s, reason, sizeof(reason));
    if(st == ROCKE_OK)
        return "";
    if(st != ROCKE_ERR_VALUE)
        ckc::raise_status(st, reason);
    return reason;
}

/* Python's lever helpers build each candidate with dataclasses.replace(), which
 * re-runs the arch spec class's __post_init__; a ValueError makes the lever n/a.
 * Returns the ValueError text, or "" when the candidate is valid. */
static std::string attn_lever_rejection(const rocke_attention_tiled_2d_spec_t* c, const char* arch)
{
    if(!arch_is(arch, "gfx942"))
        return attn_gfx950_lever_rejection(c);
    rocke_ir_builder_t b;
    if(rocke_ir_builder_init(&b, "resolve_lds_budget") != ROCKE_OK)
        ckc::raise_status(ROCKE_ERR_OOM, "resolve_lds_budget: builder init failed");
    std::string why;
    try
    {
        if(!rocke_attention_tiled_2d_spec_validate(&b, c))
            why = rocke_ir_builder_error(&b);
    }
    catch(const ckc::Error& e)
    {
        if(e.code() != ROCKE_ERR_VALUE)
        {
            rocke_ir_builder_free(&b);
            throw;
        }
        why = e.what();
    }
    rocke_ir_builder_free(&b);
    return why;
}

bool rocke_unified_attn_resolve_lds_budget(rocke_attention_tiled_2d_spec_t* spec,
                                           const char* arch,
                                           char* reason,
                                           size_t reason_cap)
{
    /* Arch-agnostic: key off the register-PV path + the target arch's LDS cap
     * read dynamically from the arch-target API (no hard-coded arch or capacity).
     * Validated on gfx950 (CDNA4); a strict no-op on other arches because their
     * over-budget 2D specs are filtered upstream by the (more conservative)
     * supports_tiled_2d gate, so any spec reaching the resolver already fits. */
    if(!spec->use_register_pv)
        return true;
    const rocke_arch_target_t* t = rocke_arch_target_from_gfx(arch);
    if(t == NULL)
        return true; /* arch has no declared LDS cap -> nothing to resolve against */
    const int cap = t->lds_capacity_bytes;
    if(attn_lds_bytes_regpv(spec) <= cap)
        return true;

    std::vector<std::string> tried; /* per-lever diagnostics, reported if nothing fits */
    /* Python _consider: true when the candidate fits; otherwise records why not. */
    auto consider
        = [&](const char* label, const rocke_attention_tiled_2d_spec_t* c, const std::string& why) {
              if(c == NULL)
              {
                  tried.push_back(std::string(label) + " n/a (" + why + ")");
                  return false;
              }
              const int used = attn_lds_bytes_regpv(c);
              if(used <= cap)
                  return true;
              tried.push_back(std::string(label) + " still " + std::to_string(used) + " B > "
                              + std::to_string(cap) + " B");
              return false;
          };
    /* Python _ldsfix_tile64. */
    auto tile64 = [&](const rocke_attention_tiled_2d_spec_t& from,
                      rocke_attention_tiled_2d_spec_t& out,
                      std::string& why) {
        if(attn_spec_tile_size_eff(&from) <= 64)
        {
            why = "tile_size already <= 64";
            return false;
        }
        out = from;
        out.tile_size = 64;
        out.has_tile_size = true;
        why = attn_lever_rejection(&out, arch);
        if(!why.empty())
        {
            why = "rejected by spec validation: " + why;
            return false;
        }
        return true;
    };

    /* Cheapest-first ladder: single-buffer K, then T=64, then both. */
    rocke_attention_tiled_2d_spec_t single_k = *spec;
    bool have_single_k = false;
    std::string why;
    if(spec->use_k_single_buffer)
        why = "K already single-buffered";
    else if(spec->num_warps * spec->block_m_per_warp > attn_spec_tile_size_eff(spec))
        why = "block_m > tile_size (Q would not fit the lone K slot)";
    else
    {
        single_k.use_k_single_buffer = true;
        why = attn_lever_rejection(&single_k, arch);
        have_single_k = why.empty();
        if(!have_single_k)
            why = "rejected by spec validation: " + why;
    }
    if(consider("single-K", have_single_k ? &single_k : NULL, why))
    {
        *spec = single_k;
        return true;
    }

    rocke_attention_tiled_2d_spec_t t64;
    bool have_t64 = tile64(*spec, t64, why);
    if(consider("T=64", have_t64 ? &t64 : NULL, why))
    {
        *spec = t64;
        return true;
    }

    if(have_single_k)
    {
        rocke_attention_tiled_2d_spec_t both;
        bool have_both = tile64(single_k, both, why);
        if(consider("single-K+T=64", have_both ? &both : NULL, why))
        {
            *spec = both;
            return true;
        }
    }

    if(reason != NULL && reason_cap > 0)
    {
        std::string joined;
        for(const std::string& entry : tried)
            joined += (joined.empty() ? "" : "; ") + entry;
        snprintf(reason,
                 reason_cap,
                 "LDS budget: 2D register-PV D%d block_size=%d T=%d needs %d B > cap %d B "
                 "on %s; no validated reduction fits [%s].",
                 spec->head_size,
                 spec->block_size,
                 attn_spec_tile_size_eff(spec),
                 attn_lds_bytes_regpv(spec),
                 cap,
                 arch,
                 joined.c_str());
    }
    return false;
}

/* ----------------------------------------------------------- magic div */

rocke_value_t*
    rocke_unified_attn_magic_div(rocke_ir_builder_t* b, rocke_value_t* dividend, int divisor)
{
    uint64_t mult = 0;
    int shift = 0;
    if(!rocke_calculate_magic_numbers(b, divisor, &mult, &shift))
    {
        return NULL;
    }
    return rocke_do_magic_division(b, dividend, mult, shift);
}

bool rocke_unified_attn_magic_div_mod(rocke_ir_builder_t* b,
                                      rocke_value_t* dividend,
                                      int divisor,
                                      rocke_value_t** out_quotient,
                                      rocke_value_t** out_remainder)
{
    rocke_value_t* quotient = rocke_unified_attn_magic_div(b, dividend, divisor);
    rocke_value_t* remainder
        = rocke_b_sub(b, dividend, rocke_b_mul(b, quotient, rocke_b_const_i32(b, divisor)));
    if(out_quotient != NULL)
    {
        *out_quotient = quotient;
    }
    if(out_remainder != NULL)
    {
        *out_remainder = remainder;
    }
    return b != NULL && b->status == ROCKE_OK;
}

/* --------------------------------------------------------- descriptors */

rocke_tensor_descriptor_t*
    rocke_unified_attn_q_descriptor(rocke_ir_builder_t* b,
                                    const rocke_unified_attention_problem_t* p)
{
    int lengths[3];
    static const char* const coord_names[3] = {"token", "head", "dim"};
    lengths[0] = p->max_seqlen_q + 1;
    lengths[1] = p->num_query_heads;
    lengths[2] = p->head_size;
    return rocke_tensor_descriptor_naive(b, "Q", lengths, 3, NULL, coord_names, 3);
}

rocke_unified_attn_paged_kv_descriptor_t
    rocke_unified_attn_paged_kv_descriptor(const rocke_unified_attention_problem_t* p)
{
    rocke_unified_attn_paged_kv_descriptor_t d;
    d.block_size = p->block_size;
    d.stride_0 = p->block_size * p->num_kv_heads * p->head_size;
    d.stride_1 = p->num_kv_heads * p->head_size;
    d.stride_2 = p->head_size;
    d.stride_3 = 1;
    return d;
}

rocke_value_t* rocke_unified_attn_paged_kv_offset(rocke_ir_builder_t* b,
                                                  const rocke_unified_attn_paged_kv_descriptor_t* d,
                                                  rocke_value_t* physical_block,
                                                  rocke_value_t* token_in_block,
                                                  rocke_value_t* kv_head,
                                                  rocke_value_t* dim)
{
    rocke_value_t* off = rocke_b_mul(b, physical_block, rocke_b_const_i32(b, d->stride_0));
    off = rocke_b_add(b, off, rocke_b_mul(b, token_in_block, rocke_b_const_i32(b, d->stride_1)));
    off = rocke_b_add(b, off, rocke_b_mul(b, kv_head, rocke_b_const_i32(b, d->stride_2)));
    off = rocke_b_add(b, off, rocke_b_mul(b, dim, rocke_b_const_i32(b, d->stride_3)));
    return off;
}

bool rocke_unified_attn_segm_descriptors(rocke_ir_builder_t* b,
                                         const rocke_unified_attention_problem_t* p,
                                         int num_segments,
                                         rocke_tensor_descriptor_t** out_ml,
                                         rocke_tensor_descriptor_t** out_output)
{
    int ml_lengths[3];
    int out_lengths[4];
    static const char* const ml_coords[3] = {"token", "head", "seg"};
    static const char* const out_coords[4] = {"token", "head", "seg", "dim"};
    rocke_tensor_descriptor_t* ml;
    rocke_tensor_descriptor_t* out;

    ml_lengths[0] = p->max_seqlen_q + 1;
    ml_lengths[1] = p->num_query_heads;
    ml_lengths[2] = num_segments;
    ml = rocke_tensor_descriptor_naive(b, "segm_ml", ml_lengths, 3, NULL, ml_coords, 3);

    out_lengths[0] = p->max_seqlen_q + 1;
    out_lengths[1] = p->num_query_heads;
    out_lengths[2] = num_segments;
    out_lengths[3] = p->head_size;
    out = rocke_tensor_descriptor_naive(b, "segm_output", out_lengths, 4, NULL, out_coords, 4);

    if(out_ml != NULL)
    {
        *out_ml = ml;
    }
    if(out_output != NULL)
    {
        *out_output = out;
    }
    return ml != NULL && out != NULL;
}

/* ------------------------------------------------------- IR emit helpers */

bool rocke_unified_attn_physical_block_and_token(rocke_ir_builder_t* b,
                                                 const rocke_unified_attention_problem_t* p,
                                                 rocke_value_t* block_tables,
                                                 rocke_value_t* bt_stride,
                                                 rocke_value_t* seq_idx,
                                                 rocke_value_t* kpos,
                                                 rocke_value_t** out_physical,
                                                 rocke_value_t** out_token_in_block)
{
    rocke_value_t* block_idx = NULL;
    rocke_value_t* token_in_block = NULL;
    rocke_value_t* physical;

    if(!rocke_unified_attn_magic_div_mod(b, kpos, p->block_size, &block_idx, &token_in_block))
    {
        return false;
    }
    physical
        = rocke_b_global_load_i32(b,
                                  block_tables,
                                  rocke_b_add(b, rocke_b_mul(b, seq_idx, bt_stride), block_idx),
                                  0 /* align default */);

    if(out_physical != NULL)
    {
        *out_physical = physical;
    }
    if(out_token_in_block != NULL)
    {
        *out_token_in_block = token_in_block;
    }
    return b != NULL && b->status == ROCKE_OK;
}

rocke_value_t* rocke_unified_attn_emit_qk_score(rocke_ir_builder_t* b,
                                                const rocke_unified_attention_problem_t* p,
                                                const rocke_type_t* dtype,
                                                rocke_value_t* query,
                                                rocke_value_t* key,
                                                rocke_value_t* block_tables,
                                                rocke_value_t* bt_stride,
                                                rocke_value_t* seq_idx,
                                                rocke_value_t* q_tok,
                                                rocke_value_t* q_head,
                                                rocke_value_t* kv_head,
                                                rocke_value_t* kpos,
                                                rocke_value_t* scale,
                                                rocke_value_t* rcp_ln2)
{
    const int VEC = 8;
    rocke_value_t* score = rocke_b_const_f32(b, 0.0);
    rocke_value_t* physical = NULL;
    rocke_value_t* token_in_block = NULL;
    rocke_tensor_descriptor_t* q_desc;
    rocke_unified_attn_paged_kv_descriptor_t kv_desc;
    rocke_value_t* q_off_base = NULL;
    rocke_value_t* k_off_base;
    int n_vec;
    int d8;
    int d;

    if(!rocke_unified_attn_physical_block_and_token(
           b, p, block_tables, bt_stride, seq_idx, kpos, &physical, &token_in_block))
    {
        return NULL;
    }
    q_desc = rocke_unified_attn_q_descriptor(b, p);
    kv_desc = rocke_unified_attn_paged_kv_descriptor(p);

    /* q_off_base, _ = q_desc.offset(b, token=q_tok, head=q_head, dim=const_i32(0)) */
    {
        const char* in_names[3] = {"token", "head", "dim"};
        rocke_value_t* in_values[3];
        rocke_value_t* valid = NULL;
        in_values[0] = q_tok;
        in_values[1] = q_head;
        in_values[2] = rocke_b_const_i32(b, 0);
        if(!rocke_transforms_descriptor_offset(
               b, q_desc, in_names, in_values, 3, &q_off_base, &valid))
        {
            return NULL;
        }
    }
    k_off_base = rocke_unified_attn_paged_kv_offset(
        b, &kv_desc, physical, token_in_block, kv_head, rocke_b_const_i32(b, 0));

    n_vec = p->head_size / VEC;
    for(d8 = 0; d8 < n_vec; ++d8)
    {
        rocke_value_t* d_base = rocke_b_const_i32(b, d8 * VEC);
        rocke_value_t* qv
            = rocke_b_global_load_vN(b, query, rocke_b_add(b, q_off_base, d_base), dtype, VEC, 16);
        rocke_value_t* kv
            = rocke_b_global_load_vN(b, key, rocke_b_add(b, k_off_base, d_base), dtype, VEC, 16);
        int i;
        for(i = 0; i < VEC; ++i)
        {
            /* C leaves argument evaluation order unspecified: emit the q extract
             * before the k extract, as Python does. */
            rocke_value_t* qf = rocke_b_cast_to_f32(b, rocke_b_vec_extract(b, qv, i));
            rocke_value_t* kf = rocke_b_cast_to_f32(b, rocke_b_vec_extract(b, kv, i));
            score = rocke_b_fadd(b, score, rocke_b_fmul(b, qf, kf));
        }
    }
    /* Tail scalar fold for head_size not a multiple of VEC (empty for the
     * supported {64,128,256} head sizes). */
    for(d = n_vec * VEC; d < p->head_size; ++d)
    {
        rocke_value_t* d_v = rocke_b_const_i32(b, d);
        rocke_value_t* q_off = NULL;
        rocke_value_t* k_off;
        rocke_value_t* qv_s;
        rocke_value_t* kv_s;
        {
            const char* in_names[3] = {"token", "head", "dim"};
            rocke_value_t* in_values[3];
            rocke_value_t* valid = NULL;
            in_values[0] = q_tok;
            in_values[1] = q_head;
            in_values[2] = d_v;
            if(!rocke_transforms_descriptor_offset(
                   b, q_desc, in_names, in_values, 3, &q_off, &valid))
            {
                return NULL;
            }
        }
        k_off = rocke_unified_attn_paged_kv_offset(
            b, &kv_desc, physical, token_in_block, kv_head, d_v);
        qv_s = rocke_b_cast_to_f32(b, rocke_b_global_load(b, query, q_off, dtype, 2));
        kv_s = rocke_b_cast_to_f32(b, rocke_b_global_load(b, key, k_off, dtype, 2));
        score = rocke_b_fadd(b, score, rocke_b_fmul(b, qv_s, kv_s));
    }
    return rocke_b_fmul(b, rocke_b_fmul(b, score, scale), rcp_ln2);
}

rocke_value_t* rocke_unified_attn_emit_v_load(rocke_ir_builder_t* b,
                                              const rocke_unified_attention_problem_t* p,
                                              const rocke_type_t* dtype,
                                              rocke_value_t* value,
                                              rocke_value_t* block_tables,
                                              rocke_value_t* bt_stride,
                                              rocke_value_t* seq_idx,
                                              rocke_value_t* kv_head,
                                              rocke_value_t* kpos,
                                              rocke_value_t* dim)
{
    rocke_value_t* physical = NULL;
    rocke_value_t* token_in_block = NULL;
    rocke_unified_attn_paged_kv_descriptor_t kv_desc;
    rocke_value_t* v_off;

    if(!rocke_unified_attn_physical_block_and_token(
           b, p, block_tables, bt_stride, seq_idx, kpos, &physical, &token_in_block))
    {
        return NULL;
    }
    kv_desc = rocke_unified_attn_paged_kv_descriptor(p);
    v_off = rocke_unified_attn_paged_kv_offset(b, &kv_desc, physical, token_in_block, kv_head, dim);
    return rocke_b_cast_to_f32(b, rocke_b_global_load(b, value, v_off, dtype, 2));
}
