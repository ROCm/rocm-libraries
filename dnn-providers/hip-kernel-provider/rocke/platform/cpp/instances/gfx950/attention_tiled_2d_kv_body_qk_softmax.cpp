// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * instance_gfx950_attention_tiled_2d_gfx950_attention_tiled_2d_kv_body_qk_softmax.c
 *
 * BUCKET: KV-LOOP BODY -- QK + MASK + SOFTMAX (the FRONT half of the gfx950
 *   ``_emit_kv_body`` closure, rocke/instances/gfx950/attention_tiled_2d.py) plus
 *   the two prologue helpers that were declared in the internal header but whose
 *   bodies belong to this front-half scope:
 *
 *     - rocke_gfx950_attn2d_emit_kv_body        QK MFMA + mask/scale/softcap/alibi/
 *                                             qq-bias + online softmax, then hands
 *                                             the softmax state to the PEER
 *                                             rocke_gfx950_attn2d_emit_pv_bucket.
 *     - rocke_gfx950_attn2d_emit_licm_hoist     per-reg row/pos/head/mask invariants
 *                                             hoisted out of the KV-loop.
 *     - rocke_gfx950_attn2d_permute_p_c_to_a16  P C-dist -> A16 register permute.
 *     - rocke_gfx950_attn2d_pack_p_a16          pack permuted P into the 16-K MFMA A.
 *     - rocke_gfx950_attn2d_pack_p_a32          pack two permuted P groups into the
 *                                             32-K MFMA A operand.
 *
 *   The gfx950 closure set is the SUBSET documented in the internal header: it has
 *   NONE of gfx942's transposed-V-store / K-sliced-ring / IGLP / single-buffer
 *   families, so the corresponding gfx942 ctx fields and code branches are absent
 *   here by design. The kept paths are the narrow 16x16x16 QK + the wide/transposed
 *   32x32x16 QK, both of which the gfx950 ctx fully supports.
 *
 * SHARED STATE. Everything is read from / written to rocke_gfx950_attn2d_build_ctx_t
 * (the internal header). The lane-decomposition + scalar invariants the front half
 * needs are cached on the ctx by the loop-bounds / q-gather phases (ctx->lane_*_v,
 * ctx->neg_inf_v, ctx->rcp_ln2_v, ctx->qk_scale_v, ctx->sw_const_v,
 * ctx->max_seq_prefix_len_v); where a cache is NULL the helper recomputes the value
 * exactly as the prologue did (LLVM CSE folds the duplicate). This TU edits no
 * header.
 *
 * Lifetime: every emitted node is arena-owned (ctx->b->arena).
 */
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <string.h>

#include "rocke/helper_helper_rocke.helpers.attention.h" /* softcap_log2 / mfma_16x16x16 */
#include "rocke/helper_rocke.helpers.attention.h" /* warp_xor_reduce_sum   */
#include "rocke/helper_rocke.helpers.mfma_attention.h" /* 32x32x16_for_dtype    */
#include "rocke/helper_rocke.instances.common._attention_alibi.h"
#include "rocke/instance_gfx950_attention_tiled_2d.h" /* mfma_32x32_c_row/_col */
#include "rocke/instance_gfx950_attention_tiled_2d_internal.h"

/* ===================================================================== *
 *  Local recompute of the prologue-derived scalar / lane invariants.
 *  Each mirrors the cached ctx field and recomputes only when the cache is
 *  NULL (DCE/CSE-identical to the Python prologue's shared SSA value).
 * ===================================================================== */

static rocke_value_t* fh_neg_inf(rocke_gfx950_attn2d_build_ctx_t* ctx)
{
    if(ctx->neg_inf_v != NULL)
        return ctx->neg_inf_v;
    return rocke_b_const_f32(ctx->b, -INFINITY);
}

static rocke_value_t* fh_rcp_ln2(rocke_gfx950_attn2d_build_ctx_t* ctx)
{
    if(ctx->rcp_ln2_v != NULL)
        return ctx->rcp_ln2_v;
    return rocke_b_const_f32(ctx->b, 1.4426950408889634);
}

static rocke_value_t* fh_sw_const(rocke_gfx950_attn2d_build_ctx_t* ctx)
{
    if(ctx->sw_const_v != NULL)
        return ctx->sw_const_v;
    return rocke_b_const_i32(ctx->b, ctx->SLIDING_WINDOW);
}

static rocke_value_t* fh_qk_scale(rocke_gfx950_attn2d_build_ctx_t* ctx)
{
    return ctx->qk_scale_v;
}

static rocke_value_t* fh_lane_rg(rocke_gfx950_attn2d_build_ctx_t* ctx)
{
    if(ctx->lane_rg_v != NULL)
        return ctx->lane_rg_v;
    return rocke_b_div(ctx->b, ctx->lane, rocke_b_const_i32(ctx->b, 16));
}
static rocke_value_t* fh_lane_col(rocke_gfx950_attn2d_build_ctx_t* ctx)
{
    if(ctx->lane_col_v != NULL)
        return ctx->lane_col_v;
    return rocke_b_mod(ctx->b, ctx->lane, rocke_b_const_i32(ctx->b, 16));
}
static rocke_value_t* fh_lane_col32(rocke_gfx950_attn2d_build_ctx_t* ctx)
{
    if(ctx->lane_col32_v != NULL)
        return ctx->lane_col32_v;
    return rocke_b_mod(ctx->b, ctx->lane, rocke_b_const_i32(ctx->b, 32));
}
static rocke_value_t* fh_lane_half32(rocke_gfx950_attn2d_build_ctx_t* ctx)
{
    if(ctx->lane_half32_v != NULL)
        return ctx->lane_half32_v;
    return rocke_b_div(ctx->b, ctx->lane, rocke_b_const_i32(ctx->b, 32));
}

static rocke_value_t* fh_max_seq_prefix_len(rocke_gfx950_attn2d_build_ctx_t* ctx)
{
    if(ctx->max_seq_prefix_len_v != NULL)
        return ctx->max_seq_prefix_len_v;
    const int RIGHT = ctx->spec->right_bound;
    if(RIGHT < 0)
        return ctx->seq_len;
    int bm1_div_nqk = (ctx->BLOCK_M - 1) / ctx->NQK;
    rocke_value_t* msp_inner = rocke_b_add(ctx->b, ctx->context_len, ctx->qb_start_pos);
    rocke_value_t* msp_raw
        = rocke_b_add(ctx->b, msp_inner, rocke_b_const_i32(ctx->b, bm1_div_nqk + 1 + RIGHT));
    return rocke_b_select(
        ctx->b, rocke_b_cmp_lt(ctx->b, msp_raw, ctx->seq_len), msp_raw, ctx->seq_len);
}

static rocke_value_t* fh_upper_lim(rocke_gfx950_attn2d_build_ctx_t* ctx, rocke_value_t* causal_lim)
{
    const int RIGHT = ctx->spec->right_bound;
    return RIGHT > 0 ? rocke_b_add(ctx->b, causal_lim, rocke_b_const_i32(ctx->b, RIGHT))
                     : causal_lim;
}

/* Band upper bound: ``col <= d + right_bound``; NULL when unbounded. */
static rocke_value_t* fh_upper_ok(rocke_gfx950_attn2d_build_ctx_t* ctx,
                                  rocke_value_t* col_abs,
                                  rocke_value_t* causal_lim)
{
    if(ctx->spec->right_bound < 0)
        return NULL;
    return rocke_b_cmp_le(ctx->b, col_abs, fh_upper_lim(ctx, causal_lim));
}

static rocke_value_t* fh_band_row_mask(rocke_gfx950_attn2d_build_ctx_t* ctx,
                                       rocke_value_t* row_ok,
                                       rocke_value_t* upper_ok,
                                       rocke_value_t* in_prefix)
{
    if(upper_ok == NULL)
        return rocke_b_land(ctx->b, row_ok, in_prefix);
    return rocke_b_land(ctx->b, rocke_b_land(ctx->b, row_ok, upper_ok), in_prefix);
}

static rocke_value_t* fh_warp_xor_reduce_max(rocke_gfx950_attn2d_build_ctx_t* ctx, rocke_value_t* v)
{
    rocke_value_t* cur = v;
    for(int k = 0; k < 4; ++k)
    {
        rocke_value_t* remote = rocke_b_warp_shuffle_xor(ctx->b, cur, 1 << k);
        cur = rocke_b_fmax(ctx->b, cur, remote);
    }
    return cur;
}

static rocke_value_t* fh_warp_xor_reduce_sum(rocke_gfx950_attn2d_build_ctx_t* ctx, rocke_value_t* v)
{
    return rocke_warp_xor_reduce_sum(ctx->b, v, 4);
}

/* Parity anchor for helpers/attention.py's narrow-K atom; the gfx950 path uses
 * the 16x16x32 variant below. Kept for module symmetry, hence the attribute. */
__attribute__((unused)) static rocke_value_t* fh_mfma_16x16x16(rocke_gfx950_attn2d_build_ctx_t* ctx,
                                                               rocke_value_t* a,
                                                               rocke_value_t* bv,
                                                               rocke_value_t* c)
{
    return rocke_mfma_16x16x16_for_dtype(ctx->b, ctx->dtype, a, bv, c);
}

/* mfma_16x16x32_for_dtype (helpers/attention.py lines 593-601): dispatch
 * mfma_f32_16x16x32_<dtype> for fp16 / bf16 (the gfx950 wide-K QK atom). */
static rocke_value_t* fh_mfma_16x16x32(rocke_gfx950_attn2d_build_ctx_t* ctx,
                                       rocke_value_t* a,
                                       rocke_value_t* bv,
                                       rocke_value_t* c)
{
    if(ctx->dtype != NULL && ctx->dtype->name != NULL && strcmp(ctx->dtype->name, "f16") == 0)
        return rocke_b_mfma_f32_16x16x32_f16(ctx->b, a, bv, c);
    return rocke_b_mfma_f32_16x16x32_bf16(ctx->b, a, bv, c);
}

static rocke_value_t* fh_mfma_32x32x16(rocke_gfx950_attn2d_build_ctx_t* ctx,
                                       rocke_value_t* a,
                                       rocke_value_t* bv,
                                       rocke_value_t* c)
{
    return rocke_mfma_attn_mfma_32x32x16_for_dtype(ctx->b, ctx->dtype, a, bv, c);
}

static rocke_value_t* fh_apply_softcap(rocke_gfx950_attn2d_build_ctx_t* ctx, rocke_value_t* s)
{
    return rocke_apply_softcap_log2(ctx->b, s, ctx->softcap_p);
}

static rocke_value_t*
    fh_in_warp_row(rocke_gfx950_attn2d_build_ctx_t* ctx, rocke_value_t* lane_rg, int r)
{
    int atom_idx = r / 4;
    int in_atom = r % 4;
    return rocke_b_add(ctx->b,
                       rocke_b_mul(ctx->b, lane_rg, rocke_b_const_i32(ctx->b, 4)),
                       rocke_b_const_i32(ctx->b, atom_idx * 16 + in_atom));
}

/* 32-lane intra-half XOR reductions for the gfx950 mfma_32x32x16 output tiles
 * (helpers/attention.py warp_xor_reduce_{max,sum}_32lane): 5 stages, masks
 * 1,2,4,8,16. */
static rocke_value_t* fh_warp_xor_reduce_max_32lane(rocke_gfx950_attn2d_build_ctx_t* ctx,
                                                    rocke_value_t* v)
{
    rocke_value_t* cur = v;
    for(int k = 0; k < 5; ++k)
        cur = rocke_b_fmax(ctx->b, cur, rocke_b_warp_shuffle_xor(ctx->b, cur, 1 << k));
    return cur;
}
static rocke_value_t* fh_warp_xor_reduce_sum_32lane(rocke_gfx950_attn2d_build_ctx_t* ctx,
                                                    rocke_value_t* v)
{
    rocke_value_t* cur = v;
    for(int k = 0; k < 5; ++k)
        cur = rocke_b_fadd(ctx->b, cur, rocke_b_warp_shuffle_xor(ctx->b, cur, 1 << k));
    return cur;
}

/* 32x32 C-distribution row/col, gfx950 spelling. */
static rocke_value_t* fh_c32_row(rocke_gfx950_attn2d_build_ctx_t* ctx, int reg)
{
    return rocke_gfx950_attention_tiled_2d_mfma_32x32_c_row(ctx->b, ctx->lane, reg);
}
static rocke_value_t* fh_c32_col(rocke_gfx950_attn2d_build_ctx_t* ctx, int n_tile32)
{
    return rocke_gfx950_attention_tiled_2d_mfma_32x32_c_col(ctx->b, ctx->lane, n_tile32);
}

/* ===================================================================== *
 *  LICM hoist of per-reg invariants (gfx942 prologue lines 3609-3651 analogue).
 *
 *  Fills ctx->hoist_* before the KV-loop with the per-reg query position / head /
 *  row-validity / causal-limit invariants the QK/softmax bucket reads. Field-name
 *  mapping consumed by the front half:
 *      hoist_q_pos   <- qp_r        hoist_row_mask <- row_ok
 *      hoist_state_row <- causal_lim   hoist_q_head <- qh_r (or ALiBi slope)
 *  hoist_in_warp_row caches the per-reg row.
 * ===================================================================== */
static void rocke_gfx950_attn2d_emit_alibi_arm_state(rocke_gfx950_attn2d_build_ctx_t* ctx);

void rocke_gfx950_attn2d_emit_licm_hoist(rocke_gfx950_attn2d_build_ctx_t* ctx)
{
    rocke_ir_builder_t* b = ctx->b;
    int reg;
    for(reg = 0; reg < ctx->REGS_PER_LANE; ++reg)
    {
        rocke_value_t* row;
        if(ctx->USE_MFMA_32X32)
            row = rocke_b_add(b, ctx->wave_row_base, fh_c32_row(ctx, reg));
        else
            row = rocke_b_add(b, ctx->wave_row_base, rocke_gfx950_attn2d_in_warp_row(ctx, reg));

        rocke_value_t* qp_r = rocke_b_add(
            b, ctx->qb_start_pos, rocke_b_div(b, row, rocke_b_const_i32(b, ctx->NQK)));
        rocke_value_t* qh_mul = rocke_b_mul(b, ctx->kv_head_idx, rocke_b_const_i32(b, ctx->NQK));
        rocke_value_t* qh_mod = rocke_b_mod(b, row, rocke_b_const_i32(b, ctx->NQK));
        rocke_value_t* qh_r = rocke_b_add(b, qh_mul, qh_mod);
        rocke_value_t* row_ok_pos = rocke_b_cmp_lt(b, qp_r, ctx->cur_batch_q_len);
        rocke_value_t* row_ok_qh = rocke_b_cmp_lt(b, qh_r, ctx->num_qh_p);
        rocke_value_t* row_ok_inner = rocke_b_land(b, row_ok_pos, row_ok_qh);
        rocke_value_t* row_ok;
        if(ctx->VALID_ROWS < ctx->BLOCK_M)
        {
            rocke_value_t* row_ok_vr
                = rocke_b_cmp_lt(b, row, rocke_b_const_i32(b, ctx->VALID_ROWS));
            row_ok = rocke_b_land(b, row_ok_inner, row_ok_vr);
        }
        else
        {
            row_ok = row_ok_inner;
        }
        rocke_value_t* causal_lim = rocke_b_add(b, ctx->context_len, qp_r);

        ctx->hoist_in_warp_row[reg] = row;
        ctx->hoist_q_pos[reg] = qp_r;
        ctx->hoist_q_head[reg] = qh_r;
        ctx->hoist_qh_r[reg] = qh_r;
        ctx->hoist_row_mask[reg] = row_ok;
        ctx->hoist_state_row[reg] = causal_lim;
    }

    /* The transposed modes load one slope per lane (alibi_log2_slope). */
    if(ctx->USE_ALIBI
       && !(ctx->ALIBI_MODE != ROCKE_GFX950_ATTN2D_ALIBI_NONE
            && ctx->ALIBI_MODE != ROCKE_GFX950_ATTN2D_ALIBI_POST_SCORE && ctx->TRANSPOSED_QK_32X32))
    {
        rocke_value_t* slopes = ctx->alibi_slopes_ptr;
        for(reg = 0; reg < ctx->REGS_PER_LANE; ++reg)
        {
            rocke_value_t* slope
                = rocke_attn_alibi_slope(b, ctx->hoist_q_head[reg], ctx->num_qh_p, slopes);
            ctx->hoist_q_head[reg] = slope;
        }
    }

    /* Transposed-32x32 invariant hoist (Python 2446-2480): compute the per-lane
     * st_q_row/st_qp/st_qh/st_row_ok/st_causal_lim once before the KV loop. */
    ctx->st_qp_hoist = NULL;
    ctx->st_qh_hoist = NULL;
    ctx->st_row_ok_hoist = NULL;
    ctx->st_causal_lim_hoist = NULL;
    ctx->st_alibi_slope_hoist = NULL;
    if(ctx->USE_MFMA_32X32 && ctx->TRANSPOSED_QK_32X32 && ctx->TRANSPOSED_INVARIANT_HOIST)
    {
        rocke_value_t* st_q_row = rocke_b_add(b, ctx->wave_row_base, fh_c32_col(ctx, 0));
        rocke_value_t* st_qp = rocke_b_add(
            b, ctx->qb_start_pos, rocke_b_div(b, st_q_row, rocke_b_const_i32(b, ctx->NQK)));
        rocke_value_t* st_qh_mul = rocke_b_mul(b, ctx->kv_head_idx, rocke_b_const_i32(b, ctx->NQK));
        rocke_value_t* st_qh_mod = rocke_b_mod(b, st_q_row, rocke_b_const_i32(b, ctx->NQK));
        rocke_value_t* st_qh = rocke_b_add(b, st_qh_mul, st_qh_mod);
        rocke_value_t* st_ok_qp = rocke_b_cmp_lt(b, st_qp, ctx->cur_batch_q_len);
        rocke_value_t* st_ok_qh = rocke_b_cmp_lt(b, st_qh, ctx->num_qh_p);
        rocke_value_t* st_ok_inner = rocke_b_land(b, st_ok_qp, st_ok_qh);
        ctx->st_qp_hoist = st_qp;
        ctx->st_qh_hoist = st_qh;
        if(ctx->VALID_ROWS < ctx->BLOCK_M)
        {
            rocke_value_t* st_ok_vr
                = rocke_b_cmp_lt(b, st_q_row, rocke_b_const_i32(b, ctx->VALID_ROWS));
            ctx->st_row_ok_hoist = rocke_b_land(b, st_ok_inner, st_ok_vr);
        }
        else
        {
            ctx->st_row_ok_hoist = st_ok_inner;
        }
        ctx->st_causal_lim_hoist = rocke_b_add(b, ctx->context_len, st_qp);
        if(ctx->ALIBI_MODE == ROCKE_GFX950_ATTN2D_ALIBI_POST_SCORE)
        {
            ctx->st_alibi_slope_hoist
                = rocke_attn_alibi_slope(b, st_qh, ctx->num_qh_p, ctx->alibi_slopes_ptr);
        }
    }

    rocke_gfx950_attn2d_emit_alibi_arm_state(ctx);
}

/* ALiBi arm state, loop-invariant (Python ad_* before the KV loop). Transposed
 * 32x32: one query per lane, the key of element i of 32-key block n is the block
 * start + (lane / 32) * 4 + (i / 4) * 8 + i % 4. 16x16: query rows per reg, key =
 * block start + lane % 16. */
static void rocke_gfx950_attn2d_emit_alibi_arm_state(rocke_gfx950_attn2d_build_ctx_t* ctx)
{
    rocke_ir_builder_t* b = ctx->b;
    if(ctx->ALIBI_MODE == ROCKE_GFX950_ATTN2D_ALIBI_NONE
       || ctx->ALIBI_MODE == ROCKE_GFX950_ATTN2D_ALIBI_POST_SCORE)
        return;
    rocke_value_t* qk_scale = fh_qk_scale(ctx);
    if(ctx->ALIBI_INVARIANT)
    {
        /* pre_qk_invariant: the offsets take the wave's first anchor, the seed each
         * query's distance to it (packed GQA rows share a query position, so the
         * distance stays below the wave's row count). */
        rocke_value_t* nqk = rocke_b_const_i32(b, ctx->NQK);
        rocke_value_t* row0 = rocke_b_div(b, ctx->wave_row_base, nqk);
        rocke_value_t* qp0 = rocke_b_add(b, ctx->qb_start_pos, row0);
        ctx->alibi_anchor0 = rocke_b_add(b, ctx->context_len, qp0);
    }
    if(ctx->TRANSPOSED_QK_32X32)
    {
        rocke_value_t* qh;
        if(ctx->st_qh_hoist != NULL)
        {
            /* The invariant hoist already holds the lane's query head and diagonal. */
            qh = ctx->st_qh_hoist;
            ctx->alibi_anchor = ctx->st_causal_lim_hoist;
        }
        else
        {
            rocke_value_t* row = rocke_b_add(b, ctx->wave_row_base, fh_c32_col(ctx, 0));
            rocke_value_t* nqk_a = rocke_b_const_i32(b, ctx->NQK);
            rocke_value_t* qh_mul = rocke_b_mul(b, ctx->kv_head_idx, nqk_a);
            rocke_value_t* nqk_b = rocke_b_const_i32(b, ctx->NQK);
            rocke_value_t* qh_mod = rocke_b_mod(b, row, nqk_b);
            qh = rocke_b_add(b, qh_mul, qh_mod);
            rocke_value_t* nqk_c = rocke_b_const_i32(b, ctx->NQK);
            rocke_value_t* q_off = rocke_b_div(b, row, nqk_c);
            rocke_value_t* q_pos = rocke_b_add(b, ctx->qb_start_pos, q_off);
            ctx->alibi_anchor = rocke_b_add(b, ctx->context_len, q_pos);
        }
        ctx->alibi_log2_slope
            = rocke_attn_alibi_slope_log2(b, qh, ctx->num_qh_p, ctx->alibi_slopes_ptr);
        rocke_value_t* four = rocke_b_const_i32(b, 4);
        ctx->alibi_key_off = rocke_b_mul(b, fh_lane_half32(ctx), four);
        if(ctx->ALIBI_PRE_QK)
            ctx->alibi_raw_slope = rocke_b_fdiv(b, ctx->alibi_log2_slope, qk_scale);
        if(ctx->ALIBI_INVARIANT)
        {
            rocke_value_t* dist = rocke_b_sub(b, ctx->alibi_anchor, ctx->alibi_anchor0);
            rocke_value_t* lane_key = rocke_b_sub(b, ctx->alibi_key_off, dist);
            rocke_attn_alibi_invariant_lane_terms(
                b, ctx->alibi_raw_slope, lane_key, ctx->alibi_lane_terms);
            ctx->alibi_seed_vec = rocke_b_vec_pack(b, ctx->alibi_lane_terms, 16, rocke_f32());
        }
        return;
    }
    rocke_value_t* rcp_ln2 = fh_rcp_ln2(ctx);
    const int REGS_PER_LANE = ctx->REGS_PER_LANE;
    for(int r = 0; r < REGS_PER_LANE; ++r)
        ctx->alibi_log2_slope_r[r] = rocke_b_fmul(b, ctx->hoist_q_head[r], rcp_ln2);
    if(ctx->ALIBI_PRE_QK)
        for(int r = 0; r < REGS_PER_LANE; ++r)
            ctx->alibi_raw_slope_r[r] = rocke_b_fdiv(b, ctx->alibi_log2_slope_r[r], qk_scale);
    if(ctx->ALIBI_INVARIANT)
    {
        rocke_value_t* lane_col = fh_lane_col(ctx);
        rocke_value_t* lane_key[ROCKE_GFX950_ATTN2D_MAX_REGS_PER_LANE];
        for(int r = 0; r < REGS_PER_LANE; ++r)
        {
            rocke_value_t* dist = rocke_b_sub(b, ctx->hoist_state_row[r], ctx->alibi_anchor0);
            lane_key[r] = rocke_b_sub(b, lane_col, dist);
        }
        for(int r = 0; r < REGS_PER_LANE; ++r)
            for(int n = 0; n < ctx->QK_N_TILES; ++n)
            {
                rocke_value_t* key_base = rocke_b_const_i32(b, n * 16);
                rocke_value_t* key = rocke_b_add(b, key_base, lane_key[r]);
                ctx->alibi_lane_terms16[r][n]
                    = rocke_b_fmul(b, ctx->alibi_raw_slope_r[r], rocke_b_sitofp_f32(b, key));
            }
    }
}

/* Transposed 32x32: the [n][i] term of one KV tile in the units of ``unit``. */
static void fh_alibi_tile_terms(rocke_gfx950_attn2d_build_ctx_t* ctx,
                                rocke_value_t* unit,
                                rocke_value_t* group_tile_off,
                                rocke_value_t** out)
{
    rocke_attn_alibi_tile_bias(
        ctx->b, unit, group_tile_off, ctx->alibi_key_off, ctx->alibi_anchor, ctx->QK_N_TILES, out);
}

/* ===================================================================== *
 *  P permute / pack helpers (gfx950 lines 1292-1384).
 *
 *  _permute_p_c_to_a16: one 16-col P tile, from 16x16 MFMA-C regs (the QK C
 *  distribution) to the PV-A register layout. The transform is (A,B,C,R) ->
 *  (B,A,R,C): two bit-level transposes swap C with R inside a lane quad, then
 *  lane-field swaps exchange A and B. The per-lane scalars (lane_col_mod4 /
 *  lane_rg / lane_col_div4) are read from the cached ctx fields (recomputed if
 *  NULL), DCE-identical to Python's shared SSA values.
 * ===================================================================== */
void rocke_gfx950_attn2d_permute_p_c_to_a16(rocke_gfx950_attn2d_build_ctx_t* ctx,
                                            rocke_value_t* const* p_regs_f32,
                                            int n,
                                            rocke_value_t** out,
                                            int* out_n)
{
    rocke_ir_builder_t* b = ctx->b;
    rocke_value_t* lane_col_mod4 = (ctx->lane_col_mod4_v != NULL)
                                       ? ctx->lane_col_mod4_v
                                       : rocke_b_mod(b, fh_lane_col(ctx), rocke_b_const_i32(b, 4));
    rocke_value_t* lane_col_div4 = (ctx->lane_col_div4_v != NULL)
                                       ? ctx->lane_col_div4_v
                                       : rocke_b_div(b, fh_lane_col(ctx), rocke_b_const_i32(b, 4));
    rocke_value_t* lane_rg = fh_lane_rg(ctx);

    rocke_value_t* vals[4];
    int i;
    for(i = 0; i < 4; ++i)
        vals[i] = (i < n) ? p_regs_f32[i] : NULL;

    /* Two bit-level transposes: swap C (lane_col_mod4) with R (reg index). */
    for(int bit = 0; bit < 2; ++bit)
    {
        rocke_value_t* lane_bit = rocke_gfx950_attn2d_bit2(ctx, lane_col_mod4, bit);
        int reg_bit = 1 << bit; /* 1 or 2: intra-quad -> dpp (quad_perm), no ds_swizzle */
        rocke_value_t* old[4];
        for(i = 0; i < 4; ++i)
            old[i] = vals[i];
        for(int reg = 0; reg < 4; ++reg)
        {
            rocke_value_t* partner = rocke_b_warp_shuffle_xor_dpp(b, old[reg ^ reg_bit], reg_bit);
            rocke_value_t* same_bit
                = rocke_b_cmp_eq(b, lane_bit, rocke_b_const_i32(b, (reg >> bit) & 1));
            vals[reg] = rocke_b_select(b, same_bit, old[reg], partner);
        }
    }

    /* Lane-field swaps: exchange A (lane_rg) and B (lane_col_div4). */
    {
        const int bits[2] = {0, 1};
        const int lane_xors[2] = {20, 40};
        for(int j = 0; j < 2; ++j)
        {
            int bit = bits[j];
            int lane_xor = lane_xors[j];
            rocke_value_t* a_bit = rocke_gfx950_attn2d_bit2(ctx, lane_rg, bit);
            rocke_value_t* b_bit = rocke_gfx950_attn2d_bit2(ctx, lane_col_div4, bit);
            rocke_value_t* swap = rocke_b_cmp_ne(b, a_bit, b_bit);
            for(i = 0; i < 4; ++i)
                vals[i] = rocke_b_select(
                    b, swap, rocke_b_warp_shuffle_xor(b, vals[i], lane_xor), vals[i]);
        }
    }

    for(i = 0; i < 4; ++i)
        out[i] = vals[i];
    if(out_n != NULL)
        *out_n = 4;
}

rocke_value_t* rocke_gfx950_attn2d_pack_p_a16(rocke_gfx950_attn2d_build_ctx_t* ctx,
                                              rocke_value_t* const* p_regs_f32,
                                              int n)
{
    rocke_ir_builder_t* b = ctx->b;
    const rocke_type_t* dtype = ctx->dtype;
    rocke_value_t* permuted[4];
    rocke_value_t* casted[4];
    int out_n = 0;
    rocke_gfx950_attn2d_permute_p_c_to_a16(ctx, p_regs_f32, n, permuted, &out_n);
    for(int i = 0; i < 4; ++i)
        casted[i] = rocke_b_cast_f32_to(b, permuted[i], dtype);
    return rocke_b_vec_pack(b, casted, 4, dtype);
}

rocke_value_t* rocke_gfx950_attn2d_pack_p_a32(rocke_gfx950_attn2d_build_ctx_t* ctx,
                                              rocke_value_t* const* p_regs0_f32,
                                              rocke_value_t* const* p_regs1_f32,
                                              int n)
{
    rocke_ir_builder_t* b = ctx->b;
    const rocke_type_t* dtype = ctx->dtype;
    rocke_value_t* vals0[4];
    rocke_value_t* vals1[4];
    rocke_value_t* lohi[8];
    int dummy = 0;
    rocke_gfx950_attn2d_permute_p_c_to_a16(ctx, p_regs0_f32, n, vals0, &dummy);
    rocke_gfx950_attn2d_permute_p_c_to_a16(ctx, p_regs1_f32, n, vals1, &dummy);
    for(int j = 0; j < 4; ++j)
    {
        rocke_value_t* v0 = vals0[j];
        rocke_value_t* v1 = vals1[j];
        rocke_value_t* v0_x16 = rocke_b_warp_shuffle_xor(b, v0, 16);
        rocke_value_t* v0_x32 = rocke_b_warp_shuffle_xor(b, v0, 32);
        rocke_value_t* v0_x48 = rocke_b_warp_shuffle_xor(b, v0, 48);
        rocke_value_t* v1_x16 = rocke_b_warp_shuffle_xor(b, v1, 16);
        rocke_value_t* v1_x32 = rocke_b_warp_shuffle_xor(b, v1, 32);
        rocke_value_t* v1_x48 = rocke_b_warp_shuffle_xor(b, v1, 48);
        lohi[j] = rocke_gfx950_attn2d_select_lane_rg(ctx, v0, v0_x48, v1_x32, v1_x16);
        lohi[4 + j] = rocke_gfx950_attn2d_select_lane_rg(ctx, v0_x16, v0_x32, v1_x48, v1);
    }
    {
        rocke_value_t* casted[8];
        for(int i = 0; i < 8; ++i)
            casted[i] = rocke_b_cast_f32_to(b, lohi[i], dtype);
        return rocke_b_vec_pack(b, casted, 8, dtype);
    }
}

/* REGISTER_PV scratch: P kept in registers, flattened [reg][n] (stride
 * QK_N_TILES) to hand from the softmax sub-block to the PV bucket within one
 * emit_kv_body call (Python p_regs_f32[reg][n]). It is filled in the softmax
 * emit and read in the PV emit of the SAME build, so it must outlive the softmax
 * sub-block -- hence file scope rather than a stack local.
 *
 * Re-entrancy: the slots hold builder-bound rocke_value_t* that dangle once a
 * build's arena is freed. Each build's fill loop overwrites only the slots its
 * own (REGS_PER_LANE x QK_N_TILES) geometry touches, so a later build with a
 * smaller extent could otherwise hand a previous build's freed pointer to the PV
 * bucket. rocke_gfx950_attn2d_reset_softmax_scratch() zeroes the buffer at the
 * build entry so every build starts from clean NULL. */
static rocke_value_t*
    p_regs_f32_buf[ROCKE_GFX950_ATTN2D_MAX_REGS_PER_LANE * ROCKE_GFX950_ATTN2D_MAX_N_TILES];

/* Re-entrancy reset: clear the REGISTER_PV scratch before a new build. */
void rocke_gfx950_attn2d_reset_softmax_scratch(void)
{
    memset(p_regs_f32_buf, 0, sizeof(p_regs_f32_buf));
}

/* (x + c) mod 3 for x in [0, 3), as a single conditional subtract. */
static rocke_value_t* mod3_add(rocke_ir_builder_t* b, rocke_value_t* x, int c)
{
    rocke_value_t* sum = rocke_b_add(b, x, rocke_b_const_i32(b, c));
    rocke_value_t* wraps = rocke_b_cmp_ge(b, sum, rocke_b_const_i32(b, 3));
    rocke_value_t* wrapped = rocke_b_sub(b, sum, rocke_b_const_i32(b, 3));
    return rocke_b_select(b, wraps, wrapped, sum);
}

/* The 32x32 QK Q operand for k-step ``k``: held in q32_regs, or re-read from
 * the dedicated Q_lds under Q_REREAD. */
static rocke_value_t* q32_operand(rocke_gfx950_attn2d_build_ctx_t* ctx, int k)
{
    if(!ctx->Q_REREAD)
        return ctx->q32_regs[k];
    rocke_ir_builder_t* b = ctx->b;
    rocke_value_t* col_base = rocke_b_const_i32(b, k * 16);
    rocke_value_t* col
        = rocke_b_add(b, col_base, rocke_b_mul(b, ctx->lane_half_qg_v, rocke_b_const_i32(b, 8)));
    rocke_value_t* idx[2] = {ctx->q32_row_v, col};
    return rocke_b_smem_load_vN(b, ctx->Q_lds, idx, 2, ctx->dtype, 8);
}

/* Post-QK prefetch issue: once QK no longer reads VMEM, start the loads the
 * rest of the iteration (or the next one) needs. The branch order mirrors the
 * Python builder; the PV wait counts depend on which stream is older. */
static void emit_post_qk_issue(rocke_gfx950_attn2d_build_ctx_t* ctx, rocke_value_t* safe_next_tile)
{
    rocke_value_t* cur_buf = ctx->cur_buf;
    rocke_value_t* nxt_buf = ctx->nxt_buf_v;
    if(ctx->RING3)
    {
        /* V[i] first so the PV partial wait can drain it while K[i+2] streams
         * into the slot QK[i-1] freed. */
        rocke_gfx950_attn2d_issue_v(ctx, ctx->kv_tile_iv, cur_buf);
        rocke_gfx950_attn2d_issue_k(ctx, ctx->ring_pf_tile_v, nxt_buf);
    }
    else if(ctx->GROUPED_KV2)
    {
        rocke_gfx950_attn2d_issue_v(ctx, ctx->kv_tile_iv, cur_buf);
        rocke_gfx950_attn2d_issue_k(ctx, safe_next_tile, cur_buf);
    }
    else if(ctx->EARLY_V_SCHEDULE)
    {
        rocke_gfx950_attn2d_issue_k(ctx, safe_next_tile, nxt_buf);
    }
    else if(ctx->V_DOUBLE_BUF && ctx->STAGGER_ITER_WAIT)
    {
        /* K first, so K[i+1] is the older stream at the next iter-start wait. */
        rocke_gfx950_attn2d_issue_k(ctx, safe_next_tile, nxt_buf);
        rocke_gfx950_attn2d_issue_v(ctx, safe_next_tile, nxt_buf);
    }
    else if(ctx->V_DOUBLE_BUF)
    {
        rocke_gfx950_attn2d_issue_v(ctx, safe_next_tile, nxt_buf);
        rocke_gfx950_attn2d_issue_k(ctx, safe_next_tile, nxt_buf);
    }
    else if(ctx->K_SINGLE_BUFFER)
    {
        /* single K slot: issue V[i] now; DEFER the next-K prefetch to after the
         * PV-wait barrier (avoids WAR-racing QK[i] ds_reads). */
        rocke_gfx950_attn2d_issue_v(ctx, ctx->kv_tile_iv, cur_buf);
    }
    else
    {
        rocke_gfx950_attn2d_issue_v(ctx, ctx->kv_tile_iv, cur_buf);
        rocke_gfx950_attn2d_issue_k(ctx, safe_next_tile, nxt_buf);
    }
}

/* ===================================================================== *
 *  Front half of the QK + mask + softmax body.
 *
 *  Narrow 16x16x16 and transposed-32x32 QK/softmax paths; both supported by the
 *  gfx950 ctx. On return the softmax-derived state (alpha / new_l / m_carry,
 *  the raw running max, and, on the transposed path, the PT32 register-P
 *  groups) is handed to the peer
 *  rocke_gfx950_attn2d_emit_pv_bucket, which runs acc *= alpha; acc += P @ V and
 *  emits the scf_yield carry.
 * ===================================================================== */
void rocke_gfx950_attn2d_emit_kv_body(rocke_gfx950_attn2d_build_ctx_t* ctx)
{
    rocke_ir_builder_t* b = ctx->b;

    /* ---- recompute the prologue-derived invariants this half needs ---- */
    rocke_value_t* neg_inf = fh_neg_inf(ctx);
    rocke_value_t* rcp_ln2 = fh_rcp_ln2(ctx);
    rocke_value_t* sw_const = fh_sw_const(ctx);
    rocke_value_t* qk_scale = fh_qk_scale(ctx);
    rocke_value_t* zero_f = ctx->zero_f;
    rocke_value_t* lane_rg = fh_lane_rg(ctx);
    rocke_value_t* lane_col = fh_lane_col(ctx);
    rocke_value_t* lane_half = fh_lane_half32(ctx);
    rocke_value_t* lane_col32 = fh_lane_col32(ctx);
    rocke_value_t* max_seq_prefix_len = fh_max_seq_prefix_len(ctx);
    (void)lane_half;
    (void)lane_col32;

    const int REGS_PER_LANE = ctx->REGS_PER_LANE;
    const int QK_N_TILES = ctx->QK_N_TILES;
    const int QK_K_ITERS = ctx->QK_K_ITERS;
    const int QK_K_STEP = ctx->QK_K_STEP;
    const int M_ATOMS_PER_WARP = ctx->M_ATOMS_PER_WARP;
    const int SOFTMAX_STATE_SLOTS = ctx->SOFTMAX_STATE_SLOTS;

    /* nxt_buf = 1 - cur_buf (double-buffer); K single-buffer single slot -> const 0.
     * Depth-3 ring: nxt_buf is the K[i+2] slot (cur_buf+2)%3 and the next
     * iteration reads (cur_buf+1)%3. */
    if(ctx->RING3)
    {
        ctx->nxt_buf_v = mod3_add(b, ctx->cur_buf, 2);
        ctx->ring_next_cur_v = mod3_add(b, ctx->cur_buf, 1);
    }
    else
    {
        ctx->nxt_buf_v = ctx->K_SINGLE_BUFFER
                             ? rocke_b_const_i32(b, 0)
                             : rocke_b_sub(b, rocke_b_const_i32(b, 1), ctx->cur_buf);
    }

    rocke_value_t* tile_off = rocke_b_mul(b, ctx->kv_tile_iv, rocke_b_const_i32(b, ctx->T));

    /* GROUPED_KV2 second-tile index + tile_off_g1. NULL on the default path. */
    rocke_value_t* safe_tile1 = NULL;
    rocke_value_t* tile_off_g1 = NULL;
    if(ctx->GROUPED_KV2)
    {
        rocke_value_t* tile1_iv_raw = rocke_b_add(b, ctx->kv_tile_iv, rocke_b_const_i32(b, 1));
        rocke_value_t* tile1_in_range = rocke_b_cmp_lt(b, tile1_iv_raw, ctx->tile_end);
        safe_tile1 = rocke_b_select(b, tile1_in_range, tile1_iv_raw, ctx->kv_tile_iv);
        tile_off_g1 = rocke_b_add(b, tile_off, rocke_b_const_i32(b, ctx->T));
    }

    /* Transposed-32x32 mask-once iter-scoped invariant hoist. */
    rocke_value_t* st_qp_iter = NULL;
    rocke_value_t* st_row_ok_iter = NULL;
    rocke_value_t* st_causal_lim_iter = NULL;
    rocke_value_t* st_alibi_slope_iter = NULL;
    if(ctx->USE_MFMA_32X32 && ctx->TRANSPOSED_QK_32X32 && ctx->TRANSPOSED_MASK_ONCE)
    {
        rocke_value_t* st_q_row_iter = rocke_b_add(b, ctx->wave_row_base, fh_c32_col(ctx, 0));
        st_qp_iter = rocke_b_add(
            b, ctx->qb_start_pos, rocke_b_div(b, st_q_row_iter, rocke_b_const_i32(b, ctx->NQK)));
        rocke_value_t* st_qh_mul = rocke_b_mul(b, ctx->kv_head_idx, rocke_b_const_i32(b, ctx->NQK));
        rocke_value_t* st_qh_mod = rocke_b_mod(b, st_q_row_iter, rocke_b_const_i32(b, ctx->NQK));
        rocke_value_t* st_qh_iter = rocke_b_add(b, st_qh_mul, st_qh_mod);
        rocke_value_t* st_ok_qp = rocke_b_cmp_lt(b, st_qp_iter, ctx->cur_batch_q_len);
        rocke_value_t* st_ok_qh = rocke_b_cmp_lt(b, st_qh_iter, ctx->num_qh_p);
        rocke_value_t* st_ok_inner = rocke_b_land(b, st_ok_qp, st_ok_qh);
        if(ctx->VALID_ROWS < ctx->BLOCK_M)
        {
            rocke_value_t* st_ok_vr
                = rocke_b_cmp_lt(b, st_q_row_iter, rocke_b_const_i32(b, ctx->VALID_ROWS));
            st_row_ok_iter = rocke_b_land(b, st_ok_inner, st_ok_vr);
        }
        else
        {
            st_row_ok_iter = st_ok_inner;
        }
        st_causal_lim_iter = rocke_b_add(b, ctx->context_len, st_qp_iter);
        if(ctx->ALIBI_MODE == ROCKE_GFX950_ATTN2D_ALIBI_POST_SCORE)
        {
            st_alibi_slope_iter
                = rocke_attn_alibi_slope(b, st_qh_iter, ctx->num_qh_p, ctx->alibi_slopes_ptr);
        }
    }

    /* safe_next_tile = select(next < tile_end, next, kv_tile_iv). */
    rocke_value_t* next_tile_iv_raw
        = rocke_b_add(b, ctx->kv_tile_iv, rocke_b_const_i32(b, ctx->GROUPED_KV2 ? 2 : 1));
    rocke_value_t* in_range_next = rocke_b_cmp_lt(b, next_tile_iv_raw, ctx->tile_end);
    rocke_value_t* safe_next_tile
        = rocke_b_select(b, in_range_next, next_tile_iv_raw, ctx->kv_tile_iv);
    if(rocke_gfx950_attn2d_page_prefetch(ctx))
        ctx->page_next_tile = safe_next_tile;
    if(ctx->RING3)
    {
        rocke_value_t* pf_raw = rocke_b_add(b, ctx->kv_tile_iv, rocke_b_const_i32(b, 2));
        rocke_value_t* pf_in_range = rocke_b_cmp_lt(b, pf_raw, ctx->tile_end);
        ctx->ring_pf_tile_v = rocke_b_select(b, pf_in_range, pf_raw, ctx->kv_tile_iv);
    }

    /* softmax-derived state forwarded to the PV bucket (alpha, new_l, and
     * m_carry = the raw running max). m_new_out is the MFMA-32 branch's
     * clamped exponent reference for P and alpha; it is not forwarded. */
    rocke_value_t* alpha_regs[ROCKE_GFX950_ATTN2D_MAX_REGS_PER_LANE];
    rocke_value_t* new_l_vals[ROCKE_GFX950_ATTN2D_MAX_REGS_PER_LANE];
    rocke_value_t* m_new_out[ROCKE_GFX950_ATTN2D_MAX_REGS_PER_LANE];
    rocke_value_t* m_carry_out[ROCKE_GFX950_ATTN2D_MAX_REGS_PER_LANE];
    for(int _i = 0; _i < ROCKE_GFX950_ATTN2D_MAX_REGS_PER_LANE; ++_i)
    {
        alpha_regs[_i] = NULL;
        new_l_vals[_i] = NULL;
        m_new_out[_i] = NULL;
        m_carry_out[_i] = NULL;
    }

    /* PT32 register groups for the transposed register-P PV. */
    rocke_value_t* pt32_g0[ROCKE_GFX950_ATTN2D_MAX_N_TILES * 16];
    rocke_value_t* pt32_g1[ROCKE_GFX950_ATTN2D_MAX_N_TILES * 16];
    for(int _i = 0; _i < ROCKE_GFX950_ATTN2D_MAX_N_TILES * 16; ++_i)
    {
        pt32_g0[_i] = NULL;
        pt32_g1[_i] = NULL;
    }
    bool transposed_path = (ctx->USE_MFMA_32X32 && ctx->TRANSPOSED_QK_32X32);

    /* ---- wait for current K + LDS barrier ---- *
     * Staggered: the previous iter issued K[i] then V[i] into cur_buf, so drain
     * only the older K[i] stream and leave V[i] in flight until the PV wait.
     * Depth-3 ring: only the K[i+1] and K[i+2] prefetches are pending; drain
     * the older one and leave the newest streaming. */
    if(ctx->RING3 || ctx->STAGGER_ITER_WAIT)
    {
        const int kv_calls_per_tile = (ctx->T * ctx->HD) / (ctx->THREADS * 8);
        rocke_b_s_waitcnt(b, kv_calls_per_tile, kv_calls_per_tile, /*expcnt=*/-1);
    }
    else
    {
        rocke_b_s_waitcnt(b, /*vmcnt=*/0, /*lgkmcnt=*/0, /*expcnt=*/-1);
    }
    rocke_b_sync(b);

    /* STEP 2 lever (modes 0/1): canned iglp interleave for the whole loop body,
     * placed once after the iter-start K drain (mirrors Python 3093-3094). Level
     * 0 = GEMM MFMA-interleave, level 1 = attention-style interleave. Mode 2
     * (sched_group_barrier grouping) is rejected in the glue. */
    if(ctx->USE_SOFTMAX_INTERLEAVE
       && (ctx->SOFTMAX_INTERLEAVE_MODE == 0 || ctx->SOFTMAX_INTERLEAVE_MODE == 1))
        rocke_b_iglp_opt(b, ctx->SOFTMAX_INTERLEAVE_MODE);

    /* Read the page ids of the tile after next now, right after the iter-start
     * drain, so they arrive long before next iteration's copies need them. That
     * tile is next iteration's safe_next_tile. */
    if(rocke_gfx950_attn2d_page_prefetch(ctx))
    {
        rocke_value_t* c_two = rocke_b_const_i32(b, 2);
        rocke_value_t* after_next_raw = rocke_b_add(b, ctx->kv_tile_iv, c_two);
        rocke_value_t* in_range_after = rocke_b_cmp_lt(b, after_next_raw, ctx->tile_end);
        rocke_value_t* after_next
            = rocke_b_select(b, in_range_after, after_next_raw, next_tile_iv_raw);
        rocke_gfx950_attn2d_tile_page_ids(ctx, after_next, ctx->page_after_next);
    }

    /* Early-V schedule. Double-buffered V: V[i] is already resident, so
     * prefetch V[i+1] into the alternate slot for the whole iter. Single-
     * buffered V: the iter-start full drain retired the previous PV's V reads,
     * so the current V copy is issued before QK to overlap QK + softmax. */
    if(ctx->EARLY_V_SCHEDULE)
    {
        if(ctx->V_DOUBLE_BUF)
            rocke_gfx950_attn2d_issue_v(ctx, safe_next_tile, ctx->nxt_buf_v);
        else
            rocke_gfx950_attn2d_issue_v(ctx, ctx->kv_tile_iv, ctx->cur_buf);
    }
    /* GROUPED_KV2: prefetch the second K tile into nxt_buf while QK0 reads
     * cur_buf (Python 2571-2575). */
    if(ctx->GROUPED_KV2)
        rocke_gfx950_attn2d_issue_k(ctx, safe_tile1, ctx->nxt_buf_v);

    /* ============================================================ *
     *  S = Q @ K^T
     * ============================================================ */
    if(ctx->USE_MFMA_32X32 && ctx->TRANSPOSED_QK_32X32)
    {
        /* Transposed-score QK: S^T = K @ Q^T. */
        rocke_value_t* lane_col32_qk = lane_col32;
        rocke_value_t* ST32_n[ROCKE_GFX950_ATTN2D_MAX_N_TILES];
        rocke_value_t* ST32_n_g1[ROCKE_GFX950_ATTN2D_MAX_N_TILES];
        /* ALiBi pre_qk modes: the QK accumulator starts at the term (raw units). */
        rocke_value_t* alibi_seed[ROCKE_GFX950_ATTN2D_MAX_N_TILES];
        bool have_alibi_seed = false;
        if(ctx->ALIBI_MODE == ROCKE_GFX950_ATTN2D_ALIBI_PRE_QK)
        {
            rocke_value_t* terms[ROCKE_GFX950_ATTN2D_MAX_N_TILES * 16];
            fh_alibi_tile_terms(ctx, ctx->alibi_raw_slope, tile_off, terms);
            for(int n = 0; n < QK_N_TILES; ++n)
                alibi_seed[n] = rocke_b_vec_pack(b, &terms[n * 16], 16, rocke_f32());
            have_alibi_seed = true;
        }
        else if(ctx->ALIBI_INVARIANT)
        {
            for(int n = 0; n < QK_N_TILES; ++n)
                alibi_seed[n] = ctx->alibi_seed_vec;
            have_alibi_seed = true;
        }
        for(int n = 0; n < QK_N_TILES; ++n)
        {
            rocke_value_t* acc32 = have_alibi_seed ? alibi_seed[n] : rocke_b_zero_vec_f32(b, 16);
            rocke_value_t* k_row_t = rocke_b_add(b, rocke_b_const_i32(b, n * 32), lane_col32_qk);
            for(int k = 0; k < QK_K_ITERS; ++k)
            {
                rocke_value_t* k_off_base = rocke_b_const_i32(b, k * 16);
                rocke_value_t* k_off_t = rocke_b_add(
                    b, k_off_base, rocke_b_mul(b, lane_half, rocke_b_const_i32(b, 8)));
                /* The shared K reader: when K_lds holds raw fp8 bytes it reads
                 * them as fp8 and dequantizes with k_scale. */
                rocke_value_t* A_k_t
                    = rocke_gfx950_attn2d_read_k8_mfma_operand(ctx, ctx->cur_buf, k_row_t, k_off_t);
                rocke_value_t* B_q_t = q32_operand(ctx, k);
                acc32 = fh_mfma_32x32x16(ctx, A_k_t, B_q_t, acc32);
            }
            ST32_n[n] = acc32;
        }
        /* Interleave mode 2: alternating (MFMA, VALU) sched_group_barrier
         * groups at the QK->softmax boundary, so the scheduler spreads the QK
         * and PV MFMAs across the softmax VALU window. */
        if(ctx->USE_SOFTMAX_INTERLEAVE && ctx->SOFTMAX_INTERLEAVE_MODE == 2)
        {
            const int groups
                = ctx->SOFTMAX_INTERLEAVE_GROUPS > 1 ? ctx->SOFTMAX_INTERLEAVE_GROUPS : 1;
            const int total_mfma = QK_N_TILES * QK_K_ITERS;
            const int mfma_per_group = total_mfma / groups > 1 ? total_mfma / groups : 1;
            for(int gi = 0; gi < groups; ++gi)
            {
                rocke_b_sched_group_barrier(b, 0x008, mfma_per_group, 0);
                rocke_b_sched_group_barrier(b, 0x002, 100, 0);
            }
        }
        if(ctx->GROUPED_KV2)
        {
            rocke_b_s_waitcnt(b, /*vmcnt=*/0, /*lgkmcnt=*/0, /*expcnt=*/-1);
            rocke_b_sync(b);
            if(ctx->ALIBI_MODE == ROCKE_GFX950_ATTN2D_ALIBI_PRE_QK)
            {
                rocke_value_t* terms[ROCKE_GFX950_ATTN2D_MAX_N_TILES * 16];
                fh_alibi_tile_terms(ctx, ctx->alibi_raw_slope, tile_off_g1, terms);
                for(int n = 0; n < QK_N_TILES; ++n)
                    alibi_seed[n] = rocke_b_vec_pack(b, &terms[n * 16], 16, rocke_f32());
            }
            for(int n = 0; n < QK_N_TILES; ++n)
            {
                rocke_value_t* acc32
                    = have_alibi_seed ? alibi_seed[n] : rocke_b_zero_vec_f32(b, 16);
                rocke_value_t* k_row_t = rocke_b_add(b, rocke_b_const_i32(b, n * 32), lane_col32);
                for(int k = 0; k < QK_K_ITERS; ++k)
                {
                    /* Python: b.add(const(k*16), b.mul(lane_half, 8)) creates the
                     * const(k*16) BEFORE the mul (left-to-right); bind it so C's
                     * arg eval order matches the SSA ids. */
                    rocke_value_t* k_off_base = rocke_b_const_i32(b, k * 16);
                    rocke_value_t* k_off_t = rocke_b_add(
                        b, k_off_base, rocke_b_mul(b, lane_half, rocke_b_const_i32(b, 8)));
                    rocke_value_t* A_k_t = rocke_gfx950_attn2d_read_k8_mfma_operand(
                        ctx, ctx->nxt_buf_v, k_row_t, k_off_t);
                    rocke_value_t* B_q_t = q32_operand(ctx, k);
                    acc32 = fh_mfma_32x32x16(ctx, A_k_t, B_q_t, acc32);
                }
                ST32_n_g1[n] = acc32;
            }
        }

        /* Transposed softmax (per-element mask via st_*_iter). */
        rocke_value_t* st_local_max = neg_inf;
        rocke_value_t* st_scores0[ROCKE_GFX950_ATTN2D_MAX_N_TILES][16];
        rocke_value_t* st_scores1[ROCKE_GFX950_ATTN2D_MAX_N_TILES][16];
        int n_groups = ctx->GROUPED_KV2 ? 2 : 1;

        /* ---- TRANSPOSED_MASK_LIMIT setup (Python 2791-2820), skipped in the
         * mask-free full-tile phase (skip_mask). Algebraically identical to the per-element
         * land(row_ok, col_abs <= valid_tail): fold row_ok into the threshold
         * (row invalid -> threshold = -BIG) and pre-subtract the compile-time
         * row_off so the per-element add folds away into a single cmp_le. ---- */
        rocke_value_t* st_mask_thresh[16];
        rocke_value_t* st_row_half_base = NULL;
        for(int _r = 0; _r < 16; ++_r)
            st_mask_thresh[_r] = NULL;
        const bool mask_limit_masked = ctx->TRANSPOSED_MASK_LIMIT && !ctx->skip_mask;
        if(mask_limit_masked)
        {
            rocke_value_t* mlim_row_ok
                = ctx->TRANSPOSED_INVARIANT_HOIST ? ctx->st_row_ok_hoist : st_row_ok_iter;
            rocke_value_t* mlim_causal_lim
                = ctx->TRANSPOSED_INVARIANT_HOIST ? ctx->st_causal_lim_hoist : st_causal_lim_iter;
            rocke_value_t* prefix_tail
                = rocke_b_sub(b, max_seq_prefix_len, rocke_b_const_i32(b, 1));
            rocke_value_t* valid_tail = prefix_tail;
            if(ctx->spec->right_bound >= 0)
            {
                rocke_value_t* upper_lim = fh_upper_lim(ctx, mlim_causal_lim);
                valid_tail = rocke_b_select(
                    b, rocke_b_cmp_lt(b, upper_lim, prefix_tail), upper_lim, prefix_tail);
            }
            st_row_half_base = rocke_b_mul(b, fh_lane_half32(ctx), rocke_b_const_i32(b, 4));
            rocke_value_t* neg_big = rocke_b_const_i32(b, -(1 << 30));
            rocke_value_t* valid_tail_eff = rocke_b_select(b, mlim_row_ok, valid_tail, neg_big);
            for(int reg = 0; reg < 16; ++reg)
                st_mask_thresh[reg] = rocke_b_sub(
                    b, valid_tail_eff, rocke_b_const_i32(b, (reg / 4) * 8 + (reg % 4)));
        }

        /* Per-lane ALiBi slope: hoisted, per-iter (mask-once), or loaded here. */
        rocke_value_t* slope_for_lane = NULL;
        if(ctx->ALIBI_MODE == ROCKE_GFX950_ATTN2D_ALIBI_POST_SCORE)
        {
            if(ctx->TRANSPOSED_INVARIANT_HOIST)
                slope_for_lane = ctx->st_alibi_slope_hoist;
            else if(ctx->TRANSPOSED_MASK_ONCE)
                slope_for_lane = st_alibi_slope_iter;
            else
            {
                rocke_value_t* q_row_t = rocke_b_add(b, ctx->wave_row_base, fh_c32_col(ctx, 0));
                rocke_value_t* qh_mul
                    = rocke_b_mul(b, ctx->kv_head_idx, rocke_b_const_i32(b, ctx->NQK));
                rocke_value_t* qh_mod = rocke_b_mod(b, q_row_t, rocke_b_const_i32(b, ctx->NQK));
                rocke_value_t* qh_t = rocke_b_add(b, qh_mul, qh_mod);
                slope_for_lane
                    = rocke_attn_alibi_slope(b, qh_t, ctx->num_qh_p, ctx->alibi_slopes_ptr);
            }
        }

        /* ALiBi modes: post_qk terms per group; pre_qk_invariant keeps a max per
         * (group, n) sub-block and its offset T, folded into the row max. */
        rocke_value_t* alibi_terms[ROCKE_GFX950_ATTN2D_MAX_N_TILES * 16];
        rocke_value_t* alibi_offsets[2][ROCKE_GFX950_ATTN2D_MAX_N_TILES];
        rocke_value_t* alibi_block_max[2][ROCKE_GFX950_ATTN2D_MAX_N_TILES];
        for(int group_idx = 0; group_idx < n_groups; ++group_idx)
        {
            rocke_value_t* const* st_regs = (group_idx == 0) ? ST32_n : ST32_n_g1;
            rocke_value_t* group_tile_off = (group_idx == 0) ? tile_off : tile_off_g1;
            if(ctx->ALIBI_MODE == ROCKE_GFX950_ATTN2D_ALIBI_POST_QK)
                fh_alibi_tile_terms(ctx, ctx->alibi_log2_slope, group_tile_off, alibi_terms);
            /* Unclamped offsets past a row's anchor meet only -inf scores
             * (masked keys). */
            if(ctx->ALIBI_INVARIANT)
                rocke_attn_alibi_invariant_tile_offsets(b,
                                                        ctx->alibi_log2_slope,
                                                        group_tile_off,
                                                        ctx->alibi_anchor0,
                                                        QK_N_TILES,
                                                        alibi_offsets[group_idx]);
            for(int n = 0; n < QK_N_TILES; ++n)
            {
                /* MASK_LIMIT per-(group,n) col_abs_base (Python 2862-2865). */
                rocke_value_t* col_abs_base = NULL;
                if(mask_limit_masked)
                    col_abs_base
                        = rocke_b_add(b,
                                      rocke_b_add(b, group_tile_off, rocke_b_const_i32(b, n * 32)),
                                      st_row_half_base);
                for(int reg = 0; reg < 16; ++reg)
                {
                    rocke_value_t* qp_r = NULL;
                    rocke_value_t* qh_r = NULL; /* plain transposed path only */
                    rocke_value_t* row_ok = NULL;
                    rocke_value_t* causal_lim = NULL;
                    rocke_value_t* col_abs = NULL;
                    rocke_value_t* m_ok = NULL;
                    if(ctx->TRANSPOSED_MASK_LIMIT && ctx->skip_mask)
                    {
                        /* Full-tile phase: every key of this tile is inside the
                         * causal + prefix bound for every row, so no mask. */
                        m_ok = NULL;
                    }
                    else if(ctx->TRANSPOSED_MASK_LIMIT)
                    {
                        /* col_abs_base + row_off <= valid_tail  <=>
                         * col_abs_base <= (valid_tail_eff - row_off), with row_ok
                         * folded into the threshold (Python 2875-2879). No
                         * per-element k_local / col_abs is computed on this path. */
                        m_ok = rocke_b_cmp_le(b, col_abs_base, st_mask_thresh[reg]);
                    }
                    else
                    {
                        rocke_value_t* causal_ok;
                        rocke_value_t* in_prefix;
                        rocke_value_t* k_local_base = rocke_b_const_i32(b, n * 32);
                        rocke_value_t* k_local = rocke_b_add(b, k_local_base, fh_c32_row(ctx, reg));
                        if(ctx->TRANSPOSED_INVARIANT_HOIST)
                        {
                            /* invariant-hoist: row_ok / causal_lim hoisted pre-loop
                             * (Python 2776-2779). */
                            qp_r = ctx->st_qp_hoist;
                            row_ok = ctx->st_row_ok_hoist;
                            causal_lim = ctx->st_causal_lim_hoist;
                            col_abs = rocke_b_add(b, group_tile_off, k_local);
                        }
                        else if(ctx->TRANSPOSED_MASK_ONCE)
                        {
                            /* mask-once: row_ok / causal_lim hoisted per-iter. */
                            qp_r = st_qp_iter;
                            row_ok = st_row_ok_iter;
                            causal_lim = st_causal_lim_iter;
                            col_abs = rocke_b_add(b, group_tile_off, k_local);
                        }
                        else
                        {
                            /* Plain transposed (Python 2784-2806): recompute the
                             * per-element row position / mask inline. */
                            rocke_value_t* q_row_t
                                = rocke_b_add(b, ctx->wave_row_base, fh_c32_col(ctx, 0));
                            rocke_value_t* qh_mul;
                            rocke_value_t* qh_mod;
                            rocke_value_t* row_ok_pos;
                            rocke_value_t* row_ok_qh;
                            qp_r = rocke_b_add(
                                b,
                                ctx->qb_start_pos,
                                rocke_b_div(b, q_row_t, rocke_b_const_i32(b, ctx->NQK)));
                            /* mul before mod; first cmp on qp_r (Python arg order). */
                            qh_mul
                                = rocke_b_mul(b, ctx->kv_head_idx, rocke_b_const_i32(b, ctx->NQK));
                            qh_mod = rocke_b_mod(b, q_row_t, rocke_b_const_i32(b, ctx->NQK));
                            qh_r = rocke_b_add(b, qh_mul, qh_mod);
                            row_ok_pos = rocke_b_cmp_lt(b, qp_r, ctx->cur_batch_q_len);
                            row_ok_qh = rocke_b_cmp_lt(b, qh_r, ctx->num_qh_p);
                            rocke_value_t* row_ok_inner = rocke_b_land(b, row_ok_pos, row_ok_qh);
                            if(ctx->VALID_ROWS < ctx->BLOCK_M)
                            {
                                rocke_value_t* row_ok_vr = rocke_b_cmp_lt(
                                    b, q_row_t, rocke_b_const_i32(b, ctx->VALID_ROWS));
                                row_ok = rocke_b_land(b, row_ok_inner, row_ok_vr);
                            }
                            else
                            {
                                row_ok = row_ok_inner;
                            }
                            col_abs = rocke_b_add(b, group_tile_off, k_local);
                            causal_lim = rocke_b_add(b, ctx->context_len, qp_r);
                        }
                        causal_ok = fh_upper_ok(ctx, col_abs, causal_lim);
                        in_prefix = rocke_b_cmp_lt(b, col_abs, max_seq_prefix_len);
                        m_ok = fh_band_row_mask(ctx, row_ok, causal_ok, in_prefix);
                        if(ctx->SLIDING_WINDOW > 0)
                        {
                            rocke_value_t* dist = rocke_b_sub(b, causal_lim, col_abs);
                            m_ok = rocke_b_land(b, m_ok, rocke_b_cmp_lt(b, dist, sw_const));
                        }
                    } /* end non-MASK_LIMIT mask path */
                    rocke_value_t* s_raw = rocke_b_vec_extract(b, st_regs[n], reg);
                    rocke_value_t* s_scaled;
                    if(ctx->ALIBI_MODE == ROCKE_GFX950_ATTN2D_ALIBI_POST_QK)
                        s_scaled = rocke_b_fma(b, s_raw, qk_scale, alibi_terms[n * 16 + reg]);
                    else
                        s_scaled = rocke_b_fmul(b, s_raw, qk_scale);
                    if(ctx->USE_SOFTCAP)
                    {
                        s_scaled = rocke_b_fmul(b, fh_apply_softcap(ctx, s_scaled), rcp_ln2);
                    }
                    rocke_value_t* score
                        = m_ok == NULL ? s_scaled : rocke_b_select(b, m_ok, s_scaled, neg_inf);
                    if(ctx->ALIBI_MODE == ROCKE_GFX950_ATTN2D_ALIBI_POST_SCORE)
                    {
                        rocke_value_t* pos_off = rocke_b_sub(b, col_abs, causal_lim);
                        rocke_value_t* pos_f = rocke_b_sitofp_f32(b, pos_off);
                        rocke_value_t* add_term
                            = rocke_b_fmul(b, rocke_b_fmul(b, slope_for_lane, pos_f), rcp_ln2);
                        score = rocke_b_fadd(b, score, add_term);
                    }
                    if(ctx->USE_QQ_BIAS)
                    {
                        rocke_value_t* krp = rocke_b_sub(b, col_abs, ctx->context_len);
                        /* Python: b.land(b.cmp_ge(...), b.cmp_lt(...)) emits the
                         * cmp_ge BEFORE the cmp_lt (left-to-right). Bind each in
                         * Python order so C's right-to-left arg eval does not swap
                         * the two compare SSA ids. */
                        rocke_value_t* krp_ge = rocke_b_cmp_ge(b, krp, rocke_b_const_i32(b, 0));
                        rocke_value_t* krp_lt = rocke_b_cmp_lt(b, krp, ctx->qq_bias_stride0_p);
                        rocke_value_t* krp_ok = rocke_b_land(b, krp_ge, krp_lt);
                        rocke_value_t* qq_ok = rocke_b_land(b, row_ok, krp_ok);
                        rocke_value_t* qp_safe
                            = rocke_b_select(b, row_ok, qp_r, rocke_b_const_i32(b, 0));
                        rocke_value_t* qq_idx
                            = rocke_b_add(b, rocke_b_mul(b, qp_safe, ctx->qq_bias_stride0_p), krp);
                        rocke_value_t* qq_v = rocke_b_masked_global_load(b,
                                                                         ctx->qq_bias_ptr,
                                                                         qq_idx,
                                                                         qq_ok,
                                                                         rocke_b_const_f32(b, 0.0),
                                                                         rocke_f32(),
                                                                         4);
                        score = rocke_b_fadd(b, score, rocke_b_fmul(b, qq_v, rcp_ln2));
                    }
                    if(ctx->USE_ADDITIVE_BIAS)
                    {
                        /* Per-row query head; the spec rejects bias with the hoist /
                         * mask-once variants, so qh_r is set here. */
                        score = rocke_add_additive_bias(b,
                                                        score,
                                                        &ctx->additive_bias,
                                                        ctx->seq_idx,
                                                        qh_r,
                                                        qp_r,
                                                        col_abs,
                                                        m_ok,
                                                        rcp_ln2);
                    }
                    if(group_idx == 0)
                        st_scores0[n][reg] = score;
                    else
                        st_scores1[n][reg] = score;
                    if(ctx->ALIBI_INVARIANT)
                        alibi_block_max[group_idx][n] = rocke_b_fmax(
                            b, reg == 0 ? neg_inf : alibi_block_max[group_idx][n], score);
                    else
                        st_local_max = rocke_b_fmax(b, st_local_max, score);
                }
            }
        }
        if(ctx->ALIBI_INVARIANT)
            for(int group_idx = 0; group_idx < n_groups; ++group_idx)
                for(int n = 0; n < QK_N_TILES; ++n)
                    st_local_max = rocke_b_fmax(b,
                                                st_local_max,
                                                rocke_b_fadd(b,
                                                             alibi_block_max[group_idx][n],
                                                             alibi_offsets[group_idx][n]));
        rocke_value_t* st_remote_max = rocke_b_warp_shuffle_xor(b, st_local_max, 32);
        rocke_value_t* st_tile_max = rocke_b_fmax(b, st_local_max, st_remote_max);
        rocke_value_t* st_m_raw = rocke_b_fmax(b, ctx->m_cur[0], st_tile_max);
        rocke_value_t* st_ok = rocke_b_fcmp(b, "ogt", st_m_raw, neg_inf);
        rocke_value_t* st_m_new = rocke_b_select(b, st_ok, st_m_raw, zero_f);
        /* pre_qk_invariant: the exp2 offset of sub-block n is m_new - T. */
        rocke_value_t* alibi_max_offset[2][ROCKE_GFX950_ATTN2D_MAX_N_TILES];
        if(ctx->ALIBI_INVARIANT)
            for(int group_idx = 0; group_idx < n_groups; ++group_idx)
                for(int n = 0; n < QK_N_TILES; ++n)
                    alibi_max_offset[group_idx][n]
                        = rocke_b_fsub(b, st_m_new, alibi_offsets[group_idx][n]);

        rocke_value_t* st_l_local = zero_f;
        for(int group_idx = 0; group_idx < n_groups; ++group_idx)
        {
            rocke_value_t** pt32 = (group_idx == 0) ? pt32_g0 : pt32_g1;
            for(int n = 0; n < QK_N_TILES; ++n)
            {
                for(int reg = 0; reg < 16; ++reg)
                {
                    rocke_value_t* score
                        = (group_idx == 0) ? st_scores0[n][reg] : st_scores1[n][reg];
                    rocke_value_t* p_off
                        = ctx->ALIBI_INVARIANT ? alibi_max_offset[group_idx][n] : st_m_new;
                    rocke_value_t* p_t = rocke_b_exp2(b, rocke_b_fsub(b, score, p_off));
                    pt32[n * 16 + reg] = p_t;
                    st_l_local = rocke_b_fadd(b, st_l_local, p_t);
                }
            }
        }
        rocke_value_t* st_l_remote = rocke_b_warp_shuffle_xor(b, st_l_local, 32);
        rocke_value_t* st_l_sum = rocke_b_fadd(b, st_l_local, st_l_remote);

        rocke_value_t* m_new[ROCKE_GFX950_ATTN2D_MAX_REGS_PER_LANE];
        rocke_value_t* l_local[ROCKE_GFX950_ATTN2D_MAX_REGS_PER_LANE];
        for(int r = 0; r < SOFTMAX_STATE_SLOTS; ++r)
        {
            m_new[r] = st_m_new;
            m_carry_out[r] = st_m_raw;
            l_local[r] = st_l_sum;
        }

        /* Lever 3 (CK-Tile-derived): fence the QK MFMA cluster from the post-QK prefetch
         * VMEM (mirrors Python attention_tiled_2d.py:3141). */
        if(ctx->USE_SCHED_BARRIER)
            rocke_b_sched_barrier(b, ctx->SCHED_BARRIER_MASK);

        /* post-QK V/K issue. */
        emit_post_qk_issue(ctx, safe_next_tile);

        for(int r = 0; r < SOFTMAX_STATE_SLOTS; ++r)
            alpha_regs[r] = rocke_b_exp2(b, rocke_b_fsub(b, ctx->m_cur[r], m_new[r]));
        for(int r = 0; r < SOFTMAX_STATE_SLOTS; ++r)
        {
            new_l_vals[r]
                = rocke_b_fadd(b, rocke_b_fmul(b, ctx->l_cur[r], alpha_regs[r]), l_local[r]);
        }
    }
    else if(ctx->USE_MFMA_32X32)
    {
        /* ---- non-transposed 32x32 QK + mask/softmax (Python 2902-2914,
         * 2997-3065) ---- one 32x32x16 C tile per warp per N-tile. */
        rocke_value_t* lane_half_qg
            = (ctx->lane_half_qg_v != NULL) ? ctx->lane_half_qg_v : lane_half;
        rocke_value_t* S32_n[ROCKE_GFX950_ATTN2D_MAX_N_TILES];
        rocke_value_t* masked32[ROCKE_GFX950_ATTN2D_MAX_N_TILES][16]; /* [n][reg] */

        /* QK: S32_n[n] = sum_k mfma_32x32x16(Q32_reg[k], K_lds[k_row32, kc_off32]). */
        for(int n = 0; n < QK_N_TILES; ++n)
        {
            rocke_value_t* acc32 = rocke_b_zero_vec_f32(b, 16);
            rocke_value_t* k_row32 = rocke_b_add(b, rocke_b_const_i32(b, n * 32), lane_col32);
            for(int k = 0; k < QK_K_ITERS; ++k)
            {
                rocke_value_t* kc_base = rocke_b_const_i32(b, k * 16);
                rocke_value_t* kc_off32 = rocke_b_add(
                    b, kc_base, rocke_b_mul(b, lane_half_qg, rocke_b_const_i32(b, 8)));
                /* The shared K reader: when K_lds holds raw fp8 bytes it reads
                 * them as fp8 and dequantizes with k_scale. */
                rocke_value_t* B32_v = rocke_gfx950_attn2d_read_k8_mfma_operand(
                    ctx, ctx->cur_buf, k_row32, kc_off32);
                acc32 = fh_mfma_32x32x16(ctx, q32_operand(ctx, k), B32_v, acc32);
            }
            S32_n[n] = acc32;
        }

        /* Lever 3 (CK-Tile-derived): sched_barrier fence before the post-QK prefetch. */
        if(ctx->USE_SCHED_BARRIER)
            rocke_b_sched_barrier(b, ctx->SCHED_BARRIER_MASK);

        /* post-QK V/K issue (Python 2966-2975). */
        emit_post_qk_issue(ctx, safe_next_tile);

        /* mask / scale / softcap / alibi / qq-bias (Python 2998-3041). */
        for(int reg = 0; reg < REGS_PER_LANE; ++reg)
        {
            rocke_value_t* qp_r = ctx->hoist_q_pos[reg];
            rocke_value_t* row_ok = ctx->hoist_row_mask[reg];
            rocke_value_t* causal_lim = ctx->hoist_state_row[reg];
            for(int n = 0; n < QK_N_TILES; ++n)
            {
                rocke_value_t* col_abs = rocke_b_add(b, tile_off, fh_c32_col(ctx, n));
                rocke_value_t* causal_ok = fh_upper_ok(ctx, col_abs, causal_lim);
                rocke_value_t* in_prefix = rocke_b_cmp_lt(b, col_abs, max_seq_prefix_len);
                rocke_value_t* m_ok = fh_band_row_mask(ctx, row_ok, causal_ok, in_prefix);
                rocke_value_t* s_raw;
                rocke_value_t* s_scaled;
                rocke_value_t* score;
                if(ctx->SLIDING_WINDOW > 0)
                {
                    rocke_value_t* dist = rocke_b_sub(b, causal_lim, col_abs);
                    m_ok = rocke_b_land(b, m_ok, rocke_b_cmp_lt(b, dist, sw_const));
                }
                s_raw = rocke_b_vec_extract(b, S32_n[n], reg);
                s_scaled = rocke_b_fmul(b, s_raw, qk_scale);
                if(ctx->USE_SOFTCAP)
                    s_scaled = rocke_b_fmul(b, fh_apply_softcap(ctx, s_scaled), rcp_ln2);
                score = rocke_b_select(b, m_ok, s_scaled, neg_inf);
                if(ctx->USE_ALIBI)
                {
                    rocke_value_t* pos_off = rocke_b_sub(b, col_abs, causal_lim);
                    rocke_value_t* pos_f = rocke_b_sitofp_f32(b, pos_off);
                    rocke_value_t* slope = ctx->hoist_q_head[reg];
                    rocke_value_t* add_term
                        = rocke_b_fmul(b, rocke_b_fmul(b, slope, pos_f), rcp_ln2);
                    score = rocke_b_fadd(b, score, add_term);
                }
                if(ctx->USE_QQ_BIAS)
                {
                    rocke_value_t* krp = rocke_b_sub(b, col_abs, ctx->context_len);
                    /* Python emits cmp_ge before cmp_lt (left-to-right); bind in
                     * order so C's arg eval does not swap the compare SSA ids. */
                    rocke_value_t* krp_ge = rocke_b_cmp_ge(b, krp, rocke_b_const_i32(b, 0));
                    rocke_value_t* krp_lt = rocke_b_cmp_lt(b, krp, ctx->qq_bias_stride0_p);
                    rocke_value_t* krp_ok = rocke_b_land(b, krp_ge, krp_lt);
                    rocke_value_t* qq_ok = rocke_b_land(b, row_ok, krp_ok);
                    rocke_value_t* qp_safe
                        = rocke_b_select(b, row_ok, qp_r, rocke_b_const_i32(b, 0));
                    rocke_value_t* qq_idx
                        = rocke_b_add(b, rocke_b_mul(b, qp_safe, ctx->qq_bias_stride0_p), krp);
                    rocke_value_t* qq_v = rocke_b_masked_global_load(b,
                                                                     ctx->qq_bias_ptr,
                                                                     qq_idx,
                                                                     qq_ok,
                                                                     rocke_b_const_f32(b, 0.0),
                                                                     rocke_f32(),
                                                                     4);
                    score = rocke_b_fadd(b, score, rocke_b_fmul(b, qq_v, rcp_ln2));
                }
                masked32[n][reg] = score;
            }
        }

        /* per-row max via 32-lane butterfly + online update (Python 3043-3054). */
        {
            rocke_value_t* s_local[16][ROCKE_GFX950_ATTN2D_MAX_N_TILES];
            for(int reg = 0; reg < REGS_PER_LANE; ++reg)
            {
                rocke_value_t* local_max = neg_inf;
                rocke_value_t* tile_max;
                rocke_value_t* full_max_raw;
                rocke_value_t* ok;
                for(int n = 0; n < QK_N_TILES; ++n)
                {
                    rocke_value_t* v = masked32[n][reg];
                    s_local[reg][n] = v;
                    local_max = rocke_b_fmax(b, local_max, v);
                }
                tile_max = fh_warp_xor_reduce_max_32lane(ctx, local_max);
                full_max_raw = rocke_b_fmax(b, ctx->m_cur[reg], tile_max);
                ok = rocke_b_fcmp(b, "ogt", full_max_raw, neg_inf);
                m_new_out[reg] = rocke_b_select(b, ok, full_max_raw, zero_f);
                m_carry_out[reg] = full_max_raw;
            }

            /* P = exp2(S - m_new); publish to P_lds; per-row L (Python 3056-3065). */
            for(int reg = 0; reg < REGS_PER_LANE; ++reg)
            {
                rocke_value_t* row = ctx->hoist_in_warp_row[reg];
                rocke_value_t* sum_p = zero_f;
                for(int n = 0; n < QK_N_TILES; ++n)
                {
                    rocke_value_t* p
                        = rocke_b_exp2(b, rocke_b_fsub(b, s_local[reg][n], m_new_out[reg]));
                    rocke_value_t* col = fh_c32_col(ctx, n);
                    rocke_value_t* sidx[2];
                    rocke_value_t* p_d = rocke_b_cast_f32_to(b, p, ctx->dtype);
                    sidx[0] = row;
                    sidx[1] = col;
                    rocke_b_smem_store_vN(b, ctx->P_lds, sidx, 2, p_d, 1);
                    sum_p = rocke_b_fadd(b, sum_p, p);
                }
                new_l_vals[reg] = fh_warp_xor_reduce_sum_32lane(ctx, sum_p);
            }
        }

        /* alpha + running-L update (Python shared block 3066-3172). */
        for(int r = 0; r < SOFTMAX_STATE_SLOTS; ++r)
            alpha_regs[r] = rocke_b_exp2(b, rocke_b_fsub(b, ctx->m_cur[r], m_new_out[r]));
        for(int r = 0; r < SOFTMAX_STATE_SLOTS; ++r)
            new_l_vals[r]
                = rocke_b_fadd(b, rocke_b_fmul(b, ctx->l_cur[r], alpha_regs[r]), new_l_vals[r]);
    }
    else
    {
        /* ---- wide 16x16x32 QK (Python lines 2916-2961) ----
         * Storage [atom][n] mirrors Python's S_n[atom][n]. */
        rocke_value_t* S_n[ROCKE_GFX950_ATTN2D_MAX_REGS_PER_LANE]
                          [ROCKE_GFX950_ATTN2D_MAX_N_TILES]; /* [atom][n] */
        /* ALiBi pre_qk: the term of key tile_off + lane_col per reg, raw units. */
        rocke_value_t* alibi_base16[ROCKE_GFX950_ATTN2D_MAX_REGS_PER_LANE];
        if(ctx->ALIBI_MODE == ROCKE_GFX950_ATTN2D_ALIBI_PRE_QK)
        {
            for(int r = 0; r < REGS_PER_LANE; ++r)
            {
                rocke_value_t* key = rocke_b_add(b, tile_off, lane_col);
                rocke_value_t* dist = rocke_b_sub(b, key, ctx->hoist_state_row[r]);
                alibi_base16[r]
                    = rocke_b_fmul(b, ctx->alibi_raw_slope_r[r], rocke_b_sitofp_f32(b, dist));
            }
        }
        for(int n = 0; n < QK_N_TILES; ++n)
        {
            rocke_value_t* acc_per_atom[ROCKE_GFX950_ATTN2D_MAX_REGS_PER_LANE];
            if(ctx->ALIBI_MODE == ROCKE_GFX950_ATTN2D_ALIBI_PRE_QK)
            {
                for(int atom = 0; atom < M_ATOMS_PER_WARP; ++atom)
                {
                    rocke_value_t* vals[4];
                    for(int i = 0; i < 4; ++i)
                    {
                        int r = atom * 4 + i;
                        if(n == 0)
                        {
                            vals[i] = alibi_base16[r];
                            continue;
                        }
                        rocke_value_t* step = rocke_b_const_f32(b, 16.0 * n);
                        vals[i] = rocke_b_fma(b, ctx->alibi_raw_slope_r[r], step, alibi_base16[r]);
                    }
                    acc_per_atom[atom] = rocke_b_vec_pack(b, vals, 4, rocke_f32());
                }
            }
            else if(ctx->ALIBI_INVARIANT)
            {
                for(int atom = 0; atom < M_ATOMS_PER_WARP; ++atom)
                {
                    rocke_value_t* vals[4];
                    for(int i = 0; i < 4; ++i)
                        vals[i] = ctx->alibi_lane_terms16[atom * 4 + i][n];
                    acc_per_atom[atom] = rocke_b_vec_pack(b, vals, 4, rocke_f32());
                }
            }
            else
            {
                for(int atom = 0; atom < M_ATOMS_PER_WARP; ++atom)
                    acc_per_atom[atom] = rocke_b_zero_vec_f32(b, 4);
            }
            for(int k = 0; k < QK_K_ITERS; ++k)
            {
                /* Match Python arg-eval order (left-to-right): const(k*32)
                 * is created BEFORE the mul(lane_rg, 8) sub-expression. C
                 * arg-eval order is unspecified, so sequence explicitly. */
                rocke_value_t* kc_base = rocke_b_const_i32(b, k * 32);
                rocke_value_t* kc_off
                    = rocke_b_add(b, kc_base, rocke_b_mul(b, lane_rg, rocke_b_const_i32(b, 8)));
                rocke_value_t* kr_base = rocke_b_const_i32(b, n * 16);
                rocke_value_t* k_row = rocke_b_add(b, kr_base, lane_col);
                /* The shared K reader, as on the 32x32 paths: fp8 K in K_lds is
                 * read as fp8 and dequantized with k_scale. */
                rocke_value_t* B_v
                    = rocke_gfx950_attn2d_read_k8_mfma_operand(ctx, ctx->cur_buf, k_row, kc_off);
                for(int atom = 0; atom < M_ATOMS_PER_WARP; ++atom)
                {
                    rocke_value_t* A_k = ctx->q_regs[atom * QK_K_ITERS + k];
                    acc_per_atom[atom] = fh_mfma_16x16x32(ctx, A_k, B_v, acc_per_atom[atom]);
                }
            }
            for(int atom = 0; atom < M_ATOMS_PER_WARP; ++atom)
                S_n[atom][n] = acc_per_atom[atom];
        }

        /* Lever 3 (CK-Tile-derived): sched_barrier fence before the post-QK prefetch. */
        if(ctx->USE_SCHED_BARRIER)
            rocke_b_sched_barrier(b, ctx->SCHED_BARRIER_MASK);

        /* post-QK V/K issue. */
        emit_post_qk_issue(ctx, safe_next_tile);

        /* mask / scale / softcap / alibi / qq-bias. */
        rocke_value_t* masked[ROCKE_GFX950_ATTN2D_MAX_N_TILES]
                             [ROCKE_GFX950_ATTN2D_MAX_REGS_PER_LANE]; /* [n][reg] */
        for(int reg = 0; reg < REGS_PER_LANE; ++reg)
        {
            int atom = reg / 4;
            int in_atom = reg % 4;
            rocke_value_t* qp_r = ctx->hoist_q_pos[reg];
            rocke_value_t* row_ok = ctx->hoist_row_mask[reg];
            rocke_value_t* causal_lim = ctx->hoist_state_row[reg];
            rocke_value_t* alibi_tile_base = NULL;
            if(ctx->ALIBI_MODE == ROCKE_GFX950_ATTN2D_ALIBI_POST_QK)
            {
                rocke_value_t* key = rocke_b_add(b, tile_off, lane_col);
                rocke_value_t* dist = rocke_b_sub(b, key, causal_lim);
                alibi_tile_base
                    = rocke_b_fmul(b, ctx->alibi_log2_slope_r[reg], rocke_b_sitofp_f32(b, dist));
            }
            for(int n = 0; n < QK_N_TILES; ++n)
            {
                rocke_value_t* ca_n = rocke_b_const_i32(b, n);
                rocke_value_t* ca_16 = rocke_b_const_i32(b, 16);
                rocke_value_t* col_abs = rocke_b_add(
                    b, rocke_b_add(b, tile_off, rocke_b_mul(b, ca_n, ca_16)), lane_col);
                rocke_value_t* causal_ok = fh_upper_ok(ctx, col_abs, causal_lim);
                rocke_value_t* in_prefix = rocke_b_cmp_lt(b, col_abs, max_seq_prefix_len);
                rocke_value_t* m_ok = fh_band_row_mask(ctx, row_ok, causal_ok, in_prefix);
                if(ctx->SLIDING_WINDOW > 0)
                {
                    rocke_value_t* dist = rocke_b_sub(b, causal_lim, col_abs);
                    m_ok = rocke_b_land(b, m_ok, rocke_b_cmp_lt(b, dist, sw_const));
                }
                rocke_value_t* s_raw = rocke_b_vec_extract(b, S_n[atom][n], in_atom);
                rocke_value_t* s_scaled;
                if(ctx->ALIBI_MODE == ROCKE_GFX950_ATTN2D_ALIBI_POST_QK)
                {
                    rocke_value_t* alibi_term = alibi_tile_base;
                    if(n != 0)
                    {
                        rocke_value_t* step = rocke_b_const_f32(b, 16.0 * n);
                        alibi_term
                            = rocke_b_fma(b, ctx->alibi_log2_slope_r[reg], step, alibi_tile_base);
                    }
                    s_scaled = rocke_b_fma(b, s_raw, qk_scale, alibi_term);
                }
                else
                    s_scaled = rocke_b_fmul(b, s_raw, qk_scale);
                if(ctx->USE_SOFTCAP)
                {
                    s_scaled = rocke_b_fmul(b, fh_apply_softcap(ctx, s_scaled), rcp_ln2);
                }
                rocke_value_t* score = rocke_b_select(b, m_ok, s_scaled, neg_inf);
                if(ctx->ALIBI_MODE == ROCKE_GFX950_ATTN2D_ALIBI_POST_SCORE)
                {
                    rocke_value_t* pos_off = rocke_b_sub(b, col_abs, causal_lim);
                    rocke_value_t* pos_f = rocke_b_sitofp_f32(b, pos_off);
                    rocke_value_t* slope = ctx->hoist_q_head[reg];
                    rocke_value_t* add_term
                        = rocke_b_fmul(b, rocke_b_fmul(b, slope, pos_f), rcp_ln2);
                    score = rocke_b_fadd(b, score, add_term);
                }
                if(ctx->USE_QQ_BIAS)
                {
                    rocke_value_t* krp = rocke_b_sub(b, col_abs, ctx->context_len);
                    /* Python emits cmp_ge before cmp_lt (left-to-right); bind in
                     * order so C's arg eval does not swap the compare SSA ids. */
                    rocke_value_t* krp_ge = rocke_b_cmp_ge(b, krp, rocke_b_const_i32(b, 0));
                    rocke_value_t* krp_lt = rocke_b_cmp_lt(b, krp, ctx->qq_bias_stride0_p);
                    rocke_value_t* krp_ok = rocke_b_land(b, krp_ge, krp_lt);
                    rocke_value_t* qq_ok = rocke_b_land(b, row_ok, krp_ok);
                    rocke_value_t* qp_safe
                        = rocke_b_select(b, row_ok, qp_r, rocke_b_const_i32(b, 0));
                    rocke_value_t* qq_idx
                        = rocke_b_add(b, rocke_b_mul(b, qp_safe, ctx->qq_bias_stride0_p), krp);
                    rocke_value_t* qq_v = rocke_b_masked_global_load(b,
                                                                     ctx->qq_bias_ptr,
                                                                     qq_idx,
                                                                     qq_ok,
                                                                     rocke_b_const_f32(b, 0.0),
                                                                     rocke_f32(),
                                                                     4);
                    score = rocke_b_fadd(b, score, rocke_b_fmul(b, qq_v, rcp_ln2));
                }
                if(ctx->USE_ADDITIVE_BIAS)
                {
                    score = rocke_add_additive_bias(b,
                                                    score,
                                                    &ctx->additive_bias,
                                                    ctx->seq_idx,
                                                    ctx->hoist_qh_r[reg],
                                                    qp_r,
                                                    col_abs,
                                                    m_ok,
                                                    rcp_ln2);
                }
                masked[n][reg] = score;
            }
        }

        /* per-row max via cross-lane butterfly + online update. */
        rocke_value_t* m_new[ROCKE_GFX950_ATTN2D_MAX_REGS_PER_LANE];
        rocke_value_t* alibi_offsets16[ROCKE_GFX950_ATTN2D_MAX_REGS_PER_LANE];
        rocke_value_t* s_local[ROCKE_GFX950_ATTN2D_MAX_REGS_PER_LANE]
                              [ROCKE_GFX950_ATTN2D_MAX_N_TILES];
        for(int reg = 0; reg < REGS_PER_LANE; ++reg)
        {
            rocke_value_t* local_max = neg_inf;
            for(int n = 0; n < QK_N_TILES; ++n)
            {
                rocke_value_t* v = masked[n][reg];
                s_local[reg][n] = v;
                local_max = rocke_b_fmax(b, local_max, v);
            }
            rocke_value_t* tile_max = fh_warp_xor_reduce_max(ctx, local_max);
            if(ctx->ALIBI_INVARIANT)
            {
                /* Same for every lane of the row, so added after the reduce. */
                rocke_attn_alibi_invariant_tile_offsets(b,
                                                        ctx->alibi_log2_slope_r[reg],
                                                        tile_off,
                                                        ctx->alibi_anchor0,
                                                        1,
                                                        &alibi_offsets16[reg]);
                tile_max = rocke_b_fadd(b, tile_max, alibi_offsets16[reg]);
            }
            rocke_value_t* full_max_raw = rocke_b_fmax(b, ctx->m_cur[reg], tile_max);
            rocke_value_t* ok = rocke_b_fcmp(b, "ogt", full_max_raw, neg_inf);
            m_new[reg] = rocke_b_select(b, ok, full_max_raw, zero_f);
            m_carry_out[reg] = full_max_raw;
        }

        /* P = exp2(S - m_new) + per-row L. */
        rocke_value_t* l_local[ROCKE_GFX950_ATTN2D_MAX_REGS_PER_LANE];
        for(int reg = 0; reg < REGS_PER_LANE; ++reg)
        {
            rocke_value_t* sum_p = zero_f;
            for(int n = 0; n < QK_N_TILES; ++n)
            {
                rocke_value_t* p_off = ctx->ALIBI_INVARIANT
                                           ? rocke_b_fsub(b, m_new[reg], alibi_offsets16[reg])
                                           : m_new[reg];
                rocke_value_t* p = rocke_b_exp2(b, rocke_b_fsub(b, s_local[reg][n], p_off));
                if(ctx->REGISTER_PV)
                    p_regs_f32_buf[reg * QK_N_TILES + n] = p;
                if(!ctx->REGISTER_PV)
                {
                    rocke_value_t* row = (ctx->hoist_in_warp_row[reg] != NULL)
                                             ? ctx->hoist_in_warp_row[reg]
                                             : fh_in_warp_row(ctx, lane_rg, reg);
                    rocke_value_t* pcol_n = rocke_b_const_i32(b, n);
                    rocke_value_t* pcol_16 = rocke_b_const_i32(b, 16);
                    rocke_value_t* col = rocke_b_add(b, rocke_b_mul(b, pcol_n, pcol_16), lane_col);
                    rocke_value_t* idx[2] = {row, col};
                    if(ctx->FP8_MFMA_PV)
                    {
                        rocke_value_t* p_q = rocke_b_cvt_f32_to_fp8(
                            b, rocke_b_fmul(b, p, rocke_b_const_f32(b, 240.0)));
                        rocke_b_smem_store_vN(b, ctx->P_lds, idx, 2, p_q, 1);
                    }
                    else
                    {
                        rocke_value_t* p_d = rocke_b_cast_f32_to(b, p, ctx->dtype);
                        rocke_b_smem_store_vN(b, ctx->P_lds, idx, 2, p_d, 1);
                    }
                }
                sum_p = rocke_b_fadd(b, sum_p, p);
            }
            l_local[reg] = fh_warp_xor_reduce_sum(ctx, sum_p);
        }

        /* alpha + running-L update (two-pass order). */
        for(int r = 0; r < SOFTMAX_STATE_SLOTS; ++r)
            alpha_regs[r] = rocke_b_exp2(b, rocke_b_fsub(b, ctx->m_cur[r], m_new[r]));
        for(int r = 0; r < SOFTMAX_STATE_SLOTS; ++r)
        {
            new_l_vals[r]
                = rocke_b_fadd(b, rocke_b_fmul(b, ctx->l_cur[r], alpha_regs[r]), l_local[r]);
        }
    }

    /* ============================================================ *
     *  partial wait before PV is emitted by emit_pv_bucket (Python lines
     *  3181-3199), which is the first thing the shared PV section does.
     *  Emitting it here too would duplicate the waitcnt/barrier.
     *  PV MFMA + carry yield -- hand off to the peer PV bucket.
     * ============================================================ */
    {
        rocke_gfx950_attn2d_pv_inputs_t pv_in;
        memset(&pv_in, 0, sizeof(pv_in));
        pv_in.alpha_regs = alpha_regs;
        pv_in.alpha_count = SOFTMAX_STATE_SLOTS;
        pv_in.new_l_vals = new_l_vals;
        pv_in.m_carry = m_carry_out;
        if(ctx->REGISTER_PV)
        {
            pv_in.p_regs_f32 = p_regs_f32_buf;
            pv_in.p_regs_f32_stride = QK_N_TILES;
        }
        if(transposed_path)
        {
            pv_in.pt32_g0 = pt32_g0;
            pv_in.pt32_g1 = pt32_g1;
            pv_in.pt32_count = QK_N_TILES * 16;
        }
        pv_in.cur_buf = ctx->cur_buf;
        pv_in.nxt_buf = ctx->nxt_buf_v;
        pv_in.safe_tile1 = safe_tile1;
        pv_in.safe_next_tile = safe_next_tile; /* deferred K prefetch */
        rocke_gfx950_attn2d_emit_pv_bucket(ctx, &pv_in);
    }

    (void)QK_K_STEP;
    return;
}
