// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * C port of the ALiBi helpers of library/kernels/common/_attention_alibi.py.
 *
 * See rocke/helper_rocke.instances.common._attention_alibi.h for the mapping.
 */
#include "rocke/helper_helper_rocke.helpers.attention.h" /* rocke_mfma_32x32_c_col */
#include "rocke/helper_rocke.instances.common._attention_alibi.h"

#include <stdio.h>
#include <string.h>

/* _alibi_builtin_slope_exponent(b, head, num_heads): log2(slope(head)) for a runtime num_heads
 * (num_heads_v, an i32 value) or a baked one (num_heads_v NULL). For the runtime form,
 * floor(log2(H)) is the exponent field of float(H) (exact below 2**24); -8 / n = -(2 ** (3 - e))
 * is rebuilt from the same field. Each op is its own statement so the emission order matches the
 * Python helper (C leaves argument evaluation order unspecified). */
static rocke_value_t* alibi_builtin_slope_exponent(rocke_ir_builder_t* b,
                                                   rocke_value_t* head,
                                                   rocke_value_t* num_heads_v,
                                                   int num_heads)
{
    rocke_value_t* n_v;
    rocke_value_t* step_v;
    rocke_value_t* tail_off;
    if(num_heads_v == NULL)
    {
        int log2_n = 0;
        while((num_heads >> (log2_n + 1)) != 0)
            ++log2_n;
        const int n = 1 << log2_n;
        /* A power of two, exact in f32. */
        const double step = -8.0 / n;
        n_v = rocke_b_const_i32(b, n);
        step_v = rocke_b_const_f32(b, step);
        tail_off = rocke_b_const_f32(b, step * (0.5 - n));
    }
    else
    {
        rocke_value_t* heads_f = rocke_b_sitofp_f32(b, num_heads_v);
        rocke_value_t* heads_bits = rocke_b_bitcast(b, heads_f, rocke_i32());
        rocke_value_t* c23 = rocke_b_const_i32(b, 23);
        rocke_value_t* biased_e = rocke_b_lshr(b, heads_bits, c23);
        rocke_value_t* c127 = rocke_b_const_i32(b, 127);
        rocke_value_t* e = rocke_b_sub(b, biased_e, c127);
        rocke_value_t* one = rocke_b_const_i32(b, 1);
        n_v = rocke_b_shl(b, one, e);
        rocke_value_t* c130 = rocke_b_const_i32(b, 127 + 3);
        rocke_value_t* inv8_e = rocke_b_sub(b, c130, e);
        rocke_value_t* c23b = rocke_b_const_i32(b, 23);
        rocke_value_t* inv8_bits = rocke_b_shl(b, inv8_e, c23b);
        rocke_value_t* inv8 = rocke_b_bitcast(b, inv8_bits, rocke_f32());
        step_v = rocke_b_fneg(b, inv8);
        /* step * (0.5 - n) = step / 2 + 8: n * step = -8 exactly. */
        rocke_value_t* half = rocke_b_const_f32(b, 0.5);
        rocke_value_t* eight = rocke_b_const_f32(b, 8.0);
        tail_off = rocke_b_fma(b, step_v, half, eight);
    }
    /* h < n: step * (h + 1); otherwise step * (h - n + 0.5). */
    rocke_value_t* below_n = rocke_b_cmp_lt(b, head, n_v);
    rocke_value_t* off = rocke_b_select(b, below_n, step_v, tail_off);
    rocke_value_t* head_f = rocke_b_sitofp_f32(b, head);
    return rocke_b_fma(b, head_f, step_v, off);
}

/* alibi_slope with the head count either an i32 value (num_heads_v) or baked. */
static rocke_value_t* alibi_slope(rocke_ir_builder_t* b,
                                  rocke_value_t* head,
                                  rocke_value_t* num_heads_v,
                                  int num_heads,
                                  rocke_value_t* slopes)
{
    rocke_value_t* addr = rocke_b_global_ptr_to_i64(b, slopes);
    rocke_value_t* has_slopes = rocke_b_cmp_ne(b, addr, rocke_b_const_i64(b, 0));
    const rocke_type_t* result_types[1] = {rocke_f32()};
    rocke_if_else_t branch = rocke_b_scf_if_else_results(b, has_slopes, result_types, 1);
    if(!rocke_ir_builder_ok(b))
        return NULL;
    rocke_b_region_enter(b, branch.then_region);
    {
        rocke_value_t* num_bytes = num_heads_v != NULL
                                       ? rocke_b_mul(b, num_heads_v, rocke_b_const_i32(b, 4))
                                       : rocke_b_const_i32(b, 4 * num_heads);
        rocke_value_t* rsrc = rocke_b_buffer_rsrc(b, slopes, num_bytes);
        rocke_value_t* voffset = rocke_b_mul(b, head, rocke_b_const_i32(b, 4));
        // A raw buffer load at or past num_records returns 0: the out-of-range
        // head of a padded row reads that instead of faulting.
        rocke_value_t* given
            = rocke_b_buffer_load(b, rsrc, voffset, rocke_b_const_i32(b, 0), rocke_f32());
        rocke_b_scf_yield(b, &given, 1);
    }
    rocke_b_region_leave(b);
    rocke_b_region_enter(b, branch.else_region);
    {
        rocke_value_t* exponent = alibi_builtin_slope_exponent(b, head, num_heads_v, num_heads);
        rocke_value_t* builtin = rocke_b_exp2(b, exponent);
        rocke_b_scf_yield(b, &builtin, 1);
    }
    rocke_b_region_leave(b);
    return branch.op->results[0];
}

rocke_value_t* rocke_attn_alibi_slope(rocke_ir_builder_t* b,
                                      rocke_value_t* head,
                                      rocke_value_t* num_heads,
                                      rocke_value_t* slopes)
{
    return alibi_slope(b, head, num_heads, 0, slopes);
}

const char* rocke_attn_alibi_mode_token(const char* mode)
{
    static const char* const modes[4][2] = {
        {"pre_qk", "pre"},
        {"post_qk", "post"},
        {"pre_qk_invariant", "prei"},
        {"post_score", "posts"},
    };
    if(mode == NULL)
        return NULL;
    for(int i = 0; i < 4; ++i)
        if(strcmp(mode, modes[i][0]) == 0)
            return modes[i][1];
    return NULL;
}

/* The unknown-mode and use_alibi steps of Python's check_alibi_mode; the dense kernels
 * implement every mode but post_score. Writes msg and returns true on a refusal. */
static bool mode_basic_check(
    const char* mode, bool use_alibi, bool allow_post_score, char* msg, size_t msg_cap)
{
    if(rocke_attn_alibi_mode_token(mode) == NULL
       || (!allow_post_score && strcmp(mode, "post_score") == 0))
    {
        const size_t n = rocke_py_str_repr(mode, NULL, 0);
        char repr[256];
        if(n < sizeof(repr))
            rocke_py_str_repr(mode, repr, sizeof(repr));
        snprintf(msg,
                 msg_cap,
                 allow_post_score ? "alibi_mode must be 'auto' or one of ['post_qk', "
                                    "'post_score', 'pre_qk', 'pre_qk_invariant'] (got %s)"
                                  : "alibi_mode must be 'auto' or one of ['post_qk', 'pre_qk', "
                                    "'pre_qk_invariant'] (got %s)",
                 n < sizeof(repr) ? repr : "<long string>");
        return true;
    }
    if(!use_alibi)
    {
        snprintf(msg, msg_cap, "alibi_mode requires use_alibi");
        return true;
    }
    return false;
}

const char* rocke_attn_alibi_check_mode(const char* mode,
                                        bool use_alibi,
                                        bool has_softcap,
                                        bool has_score_bias,
                                        const char* score_bias_kinds,
                                        bool non_transposed_32x32,
                                        bool transposed_mask_limit,
                                        char* msg,
                                        size_t msg_cap)
{
    /* NULL (a C caller that sets no mode) means "auto", as the Python default. */
    if(mode == NULL || strcmp(mode, "auto") == 0)
        return NULL;
    if(mode_basic_check(mode, use_alibi, true, msg, msg_cap))
        return msg;
    if(strcmp(mode, "post_score") == 0)
    {
        /* The mask-limit softmax folds the mask into per-register thresholds and has
         * no per-score key position to measure the term from. */
        if(!transposed_mask_limit)
            return NULL;
        snprintf(msg,
                 msg_cap,
                 "alibi_mode=post_score is not supported on the transposed mask-limit "
                 "softmax: only the fused modes run on it");
    }
    /* The other modes fold the term into the scale op or the QK accumulator, so nothing
     * may sit between the scale and the term. */
    else if(has_softcap)
        snprintf(msg,
                 msg_cap,
                 "alibi_mode=%s is not supported on softcap (use post_score): softcap applies "
                 "between the scale and the ALiBi term",
                 mode);
    else if(has_score_bias)
        snprintf(msg,
                 msg_cap,
                 "alibi_mode=%s is not supported with %s bias (use post_score): only the "
                 "per-score add combines ALiBi with a score bias",
                 mode,
                 score_bias_kinds);
    else if(non_transposed_32x32)
        snprintf(msg,
                 msg_cap,
                 "alibi_mode=%s is not supported on the non-transposed 32x32 path (use "
                 "post_score): no fast variant runs on it",
                 mode);
    else
        return NULL;
    return msg;
}

const char*
    rocke_attn_alibi_check_dense_mode(const char* mode, bool use_alibi, char* msg, size_t msg_cap)
{
    if(mode == NULL || strcmp(mode, "auto") == 0)
        return NULL;
    return mode_basic_check(mode, use_alibi, false, msg, msg_cap) ? msg : NULL;
}

const char* rocke_attn_alibi_mask_reason(bool use_alibi,
                                         bool use_sinks,
                                         bool emit_lse,
                                         bool causal_top_left)
{
    if(!use_alibi || causal_top_left)
        return NULL;
    if(use_sinks)
        return "ALiBi with sinks is only defined on the top-left diagonal";
    if(emit_lse)
        return "ALiBi with LSE output is only defined on the top-left diagonal";
    return NULL;
}

rocke_value_t* rocke_attn_alibi_slope_log2(rocke_ir_builder_t* b,
                                           rocke_value_t* head,
                                           rocke_value_t* num_heads_v,
                                           int num_heads,
                                           rocke_value_t* slopes)
{
    rocke_value_t* slope = alibi_slope(b, head, num_heads_v, num_heads, slopes);
    rocke_value_t* log2e = rocke_b_const_f32(b, 1.4426950408889634);
    return rocke_b_fmul(b, slope, log2e);
}

int rocke_attn_alibi_tile_key_offset(int i)
{
    return (i / 4) * 8 + i % 4;
}

rocke_value_t* rocke_attn_alibi_tile_base(rocke_ir_builder_t* b,
                                          rocke_value_t* slope,
                                          rocke_value_t* tile_key0,
                                          rocke_value_t* lane_key_off,
                                          rocke_value_t* anchor)
{
    rocke_value_t* key0 = rocke_b_add(b, tile_key0, lane_key_off);
    rocke_value_t* dist = rocke_b_sub(b, key0, anchor);
    return rocke_b_fmul(b, slope, rocke_b_sitofp_f32(b, dist));
}

rocke_value_t* rocke_attn_alibi_tile_term(rocke_ir_builder_t* b,
                                          rocke_value_t* slope,
                                          rocke_value_t* base,
                                          int c)
{
    if(c == 0)
        return base;
    rocke_value_t* c_f = rocke_b_const_f32(b, (double)c);
    return rocke_b_fma(b, slope, c_f, base);
}

void rocke_attn_alibi_tile_bias(rocke_ir_builder_t* b,
                                rocke_value_t* slope,
                                rocke_value_t* tile_key0,
                                rocke_value_t* lane_key_off,
                                rocke_value_t* anchor,
                                int n_sub,
                                rocke_value_t** out)
{
    rocke_value_t* base = rocke_attn_alibi_tile_base(b, slope, tile_key0, lane_key_off, anchor);
    for(int nsub = 0; nsub < n_sub; ++nsub)
        for(int i = 0; i < 16; ++i)
            out[nsub * 16 + i] = rocke_attn_alibi_tile_term(
                b, slope, base, nsub * 32 + rocke_attn_alibi_tile_key_offset(i));
}

void rocke_attn_alibi_invariant_lane_terms(rocke_ir_builder_t* b,
                                           rocke_value_t* slope,
                                           rocke_value_t* lane_key,
                                           rocke_value_t** out)
{
    rocke_value_t* base = rocke_b_fmul(b, slope, rocke_b_sitofp_f32(b, lane_key));
    for(int i = 0; i < 16; ++i)
        out[i] = rocke_attn_alibi_tile_term(b, slope, base, rocke_attn_alibi_tile_key_offset(i));
}

void rocke_attn_alibi_invariant_tile_offsets(rocke_ir_builder_t* b,
                                             rocke_value_t* slope,
                                             rocke_value_t* tile_key0,
                                             rocke_value_t* anchor0,
                                             int n_sub,
                                             rocke_value_t** out)
{
    rocke_value_t* d0 = rocke_b_sub(b, tile_key0, anchor0);
    rocke_value_t* base = rocke_b_fmul(b, slope, rocke_b_sitofp_f32(b, d0));
    for(int n = 0; n < n_sub; ++n)
        out[n] = rocke_attn_alibi_tile_term(b, slope, base, 32 * n);
}

void rocke_attn_alibi_tiled_state(rocke_ir_builder_t* b,
                                  const rocke_attn_alibi_tiled_in_t* in,
                                  rocke_attn_alibi_tiled_state_t* out)
{
    memset(out, 0, sizeof(*out));
    if(in->invariant)
    {
        /* The offsets take the wave's first anchor, the seed each query's
         * distance to it (packed GQA rows share a query position, so the
         * distance stays below the wave's row count). */
        rocke_value_t* row0 = rocke_b_div(b, in->wave_row_base, rocke_b_const_i32(b, in->nqk));
        rocke_value_t* q0 = rocke_b_add(b, in->qb_start_pos, row0);
        out->anchor0 = rocke_b_add(b, in->context_len, q0);
    }
    if(in->transposed)
    {
        rocke_value_t* head;
        if(in->lane_qh != NULL)
        {
            head = in->lane_qh;
            out->anchor[0] = in->lane_anchor;
        }
        else
        {
            rocke_value_t* row
                = rocke_b_add(b, in->wave_row_base, rocke_mfma_32x32_c_col(b, in->lane, 0));
            rocke_value_t* query = rocke_b_add(
                b, in->qb_start_pos, rocke_b_div(b, row, rocke_b_const_i32(b, in->nqk)));
            rocke_value_t* head_base
                = rocke_b_mul(b, in->kv_head_idx, rocke_b_const_i32(b, in->nqk));
            rocke_value_t* head_off = rocke_b_mod(b, row, rocke_b_const_i32(b, in->nqk));
            head = rocke_b_add(b, head_base, head_off);
            out->anchor[0] = rocke_b_add(b, in->context_len, query);
        }
        out->slope_log2[0] = rocke_attn_alibi_slope_log2(b, head, in->num_heads, 0, in->slopes);
        out->slope[0]
            = in->pre_qk ? rocke_b_fdiv(b, out->slope_log2[0], in->qk_scale) : out->slope_log2[0];
        out->key_off = rocke_b_mul(b, in->lane_half32, rocke_b_const_i32(b, 4));
        if(in->invariant)
        {
            rocke_value_t* dist = rocke_b_sub(b, out->anchor[0], out->anchor0);
            rocke_value_t* lane_key = rocke_b_sub(b, out->key_off, dist);
            rocke_value_t* terms[16];
            rocke_attn_alibi_invariant_lane_terms(b, out->slope[0], lane_key, terms);
            /* One accumulator init shared by every 32-key block. */
            out->seed[0][0] = rocke_b_vec_pack(b, terms, 16, rocke_f32());
        }
        return;
    }
    const int regs = in->regs_per_lane;
    for(int r = 0; r < regs; ++r)
        out->slope_log2[r] = rocke_b_fmul(b, in->row_slopes[r], in->rcp_ln2);
    for(int r = 0; r < regs; ++r)
    {
        out->slope[r]
            = in->pre_qk ? rocke_b_fdiv(b, out->slope_log2[r], in->qk_scale) : out->slope_log2[r];
        out->anchor[r] = in->row_anchors[r];
    }
    out->key_off = in->lane_col;
    if(!in->invariant)
        return;
    rocke_value_t* lane_key[ROCKE_ATTN_ALIBI_MAX_REGS];
    for(int r = 0; r < regs; ++r)
        lane_key[r] = rocke_b_sub(b, in->lane_col, rocke_b_sub(b, out->anchor[r], out->anchor0));
    rocke_value_t* terms[ROCKE_ATTN_ALIBI_MAX_REGS][ROCKE_ATTN_ALIBI_MAX_N_TILES];
    for(int r = 0; r < regs; ++r)
        for(int n = 0; n < in->n_tiles; ++n)
        {
            rocke_value_t* key = rocke_b_add(b, lane_key[r], rocke_b_const_i32(b, n * 16));
            terms[r][n] = rocke_b_fmul(b, out->slope[r], rocke_b_sitofp_f32(b, key));
        }
    for(int atom = 0; atom < in->m_atoms; ++atom)
        for(int n = 0; n < in->n_tiles; ++n)
        {
            rocke_value_t* vals[4];
            for(int i = 0; i < 4; ++i)
                vals[i] = terms[atom * 4 + i][n];
            out->seed[atom][n] = rocke_b_vec_pack(b, vals, 4, rocke_f32());
        }
}

rocke_value_t* rocke_attn_alibi_dense_anchor(rocke_ir_builder_t* b,
                                             rocke_value_t* query,
                                             bool causal,
                                             rocke_value_t* anchor_off_v,
                                             int anchor_off,
                                             rocke_value_t* seqlen_kv_v,
                                             int seqlen_kv)
{
    if(!causal)
    {
        rocke_value_t* kv = seqlen_kv_v != NULL ? seqlen_kv_v : rocke_b_const_i32(b, seqlen_kv);
        return rocke_b_sub(b, kv, rocke_b_const_i32(b, 1));
    }
    if(anchor_off_v != NULL)
        return rocke_b_add(b, query, anchor_off_v);
    if(anchor_off == 0)
        return query;
    return rocke_b_add(b, query, rocke_b_const_i32(b, anchor_off));
}

void rocke_attn_alibi_dense_prologue(rocke_ir_builder_t* b,
                                     const rocke_attn_alibi_dense_in_t* in,
                                     rocke_attn_alibi_dense_t* out)
{
    memset(out, 0, sizeof(*out));
    out->slope
        = rocke_attn_alibi_slope_log2(b, in->head, in->num_heads_v, in->num_heads, in->slopes);
    /* The pre_qk modes seed the QK accumulator, so in raw (unscaled) units. */
    out->slope_raw = rocke_b_fdiv(b, out->slope, in->qk_scale);
    rocke_value_t* col = rocke_mfma_32x32_c_col(b, in->lane, 0);
    out->query = rocke_b_add(b, in->q_tok0, col);
    out->anchor = rocke_attn_alibi_dense_anchor(b,
                                                out->query,
                                                in->causal,
                                                in->anchor_off_v,
                                                in->anchor_off,
                                                in->seqlen_kv_v,
                                                in->seqlen_kv);
    out->lane_key = rocke_b_mul(b, in->lane_h, rocke_b_const_i32(b, 4));
    if(!in->invariant)
        return;
    /* The seed takes the lane's query column, the offsets the wave's first anchor. */
    rocke_value_t* seed_key;
    if(!in->causal)
    {
        out->anchor0 = out->anchor;
        seed_key = out->lane_key;
    }
    else
    {
        out->anchor0 = rocke_attn_alibi_dense_anchor(b,
                                                     in->q_tok0,
                                                     in->causal,
                                                     in->anchor_off_v,
                                                     in->anchor_off,
                                                     in->seqlen_kv_v,
                                                     in->seqlen_kv);
        rocke_value_t* seed_col = rocke_mfma_32x32_c_col(b, in->lane, 0);
        seed_key = rocke_b_sub(b, out->lane_key, seed_col);
    }
    rocke_value_t* terms[16];
    rocke_attn_alibi_invariant_lane_terms(b, out->slope_raw, seed_key, terms);
    out->seed = rocke_b_vec_pack(b, terms, 16, rocke_f32());
}

rocke_value_t* rocke_attn_alibi_lse_shift(rocke_ir_builder_t* b,
                                          rocke_value_t* slope_log2,
                                          rocke_value_t* anchor,
                                          rocke_value_t* query)
{
    rocke_value_t* dist = rocke_b_sub(b, anchor, query);
    return rocke_b_fmul(b, slope_log2, rocke_b_sitofp_f32(b, dist));
}
