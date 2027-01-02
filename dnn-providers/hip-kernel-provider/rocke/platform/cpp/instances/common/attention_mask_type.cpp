// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * C port of the forward attention band helpers and the band range check in
 * library/kernels/common/attention_mask_type.py. See
 * rocke/helper_rocke.instances.common.attention_mask_type.h for the symbol map.
 */
#include "rocke/helper_rocke.instances.common.attention_mask_type.h"

#include <stdio.h>

#include "rocke/helper_rocke.helpers.attention_band.h" /* rocke_is_band_bound_below_i32_far, rocke_is_sliding_window_below_i32_far */

bool rocke_is_unified_band_below_i32_far(int sliding_window,
                                         int right_bound,
                                         char* reason,
                                         size_t cap)
{
    if(!rocke_is_band_bound_below_i32_far(
           "right_bound", right_bound, "-1 for unbounded", reason, cap))
        return false;
    return rocke_is_sliding_window_below_i32_far(sliding_window, reason, cap);
}

bool rocke_attn_check_right_bound(
    int right_bound, bool use_alibi, bool use_qq_bias, char* reason, size_t reason_cap)
{
    if(right_bound < -1)
    {
        if(reason != NULL && reason_cap > 0)
            snprintf(reason,
                     reason_cap,
                     "right_bound must be >= -1 (-1 = unbounded), got %d",
                     right_bound);
        return false;
    }
    if(right_bound != 0 && (use_alibi || use_qq_bias))
    {
        if(reason != NULL && reason_cap > 0)
            snprintf(reason,
                     reason_cap,
                     "right_bound != 0 is incompatible with use_alibi / use_qq_bias "
                     "(their offsets are defined on the causal diagonal)");
        return false;
    }
    return true;
}

bool rocke_attn_check_band(int right_bound,
                           int sliding_window,
                           bool use_alibi,
                           bool use_qq_bias,
                           char* reason,
                           size_t reason_cap)
{
    if(right_bound < -1)
        return rocke_attn_check_right_bound(
            right_bound, use_alibi, use_qq_bias, reason, reason_cap);
    if(!rocke_is_unified_band_below_i32_far(sliding_window, right_bound, reason, reason_cap))
        return false;
    return rocke_attn_check_right_bound(right_bound, use_alibi, use_qq_bias, reason, reason_cap);
}

const char* rocke_attn_right_bound_tag(int right_bound, char* buf, size_t cap)
{
    if(buf == NULL || cap == 0)
        return "";
    if(right_bound == 0)
        buf[0] = '\0';
    else if(right_bound < 0)
        snprintf(buf, cap, "rbu");
    else
        snprintf(buf, cap, "rb%d", right_bound);
    return buf;
}

rocke_attn_band_name_parts_t rocke_attn_tiled_band_name_parts(bool causal_top_left, int right_bound)
{
    rocke_attn_band_name_parts_t parts;
    parts.tl = causal_top_left ? "tl" : "";
    rocke_attn_right_bound_tag(right_bound, parts.rb, sizeof(parts.rb));
    return parts;
}

const char* rocke_attn_dense_band_name_part(int right_bound, char* buf, size_t cap)
{
    return rocke_attn_right_bound_tag(right_bound > 0 ? right_bound : 0, buf, cap);
}

#define ROCKE_ATTN_DENSE_RB_FAIL(...)                  \
    do                                                 \
    {                                                  \
        if(reason != NULL && reason_cap > 0)           \
            snprintf(reason, reason_cap, __VA_ARGS__); \
        return false;                                  \
    } while(0)

bool rocke_attn_check_dense_right_bound(int right_bound,
                                        bool causal,
                                        bool causal_bottom_right,
                                        bool paged,
                                        bool varlen,
                                        char* reason,
                                        size_t reason_cap)
{
    if(right_bound < 0)
        ROCKE_ATTN_DENSE_RB_FAIL(
            "right_bound must be >= 0 (causal=False is the unbounded side), got %d", right_bound);
    if(!rocke_is_band_bound_below_i32_far("right_bound",
                                          right_bound,
                                          "causal=False for an unbounded right side",
                                          reason,
                                          reason_cap))
        return false;
    if(right_bound > 0)
    {
        if(!causal)
            ROCKE_ATTN_DENSE_RB_FAIL("right_bound > 0 requires causal=True");
        if(causal_bottom_right)
            ROCKE_ATTN_DENSE_RB_FAIL("right_bound > 0 is not supported with causal_bottom_right");
        if(paged || varlen)
            ROCKE_ATTN_DENSE_RB_FAIL("right_bound > 0 is not supported with paged / varlen");
    }
    return true;
}
#undef ROCKE_ATTN_DENSE_RB_FAIL

rocke_value_t* rocke_attn_diagonal_offset(rocke_ir_builder_t* b,
                                          bool causal_top_left,
                                          rocke_value_t* kv_len,
                                          rocke_value_t* q_len)
{
    if(causal_top_left)
        return rocke_b_const_i32(b, 0);
    return rocke_b_sub(b, kv_len, q_len);
}

rocke_value_t*
    rocke_attn_band_upper_lim(rocke_ir_builder_t* b, rocke_value_t* causal_lim, int right_bound)
{
    if(right_bound <= 0)
        return causal_lim;
    return rocke_b_add(b, causal_lim, rocke_b_const_i32(b, right_bound));
}

rocke_attn_band_mask_t rocke_attn_band_mask_make(rocke_ir_builder_t* b, int right_bound)
{
    rocke_attn_band_mask_t m;
    m.b = b;
    m.right_bound = right_bound;
    return m;
}

rocke_value_t* rocke_attn_band_mask_upper_lim(const rocke_attn_band_mask_t* m,
                                              rocke_value_t* causal_lim)
{
    return rocke_attn_band_upper_lim(m->b, causal_lim, m->right_bound);
}

rocke_value_t* rocke_attn_band_mask_upper_ok(const rocke_attn_band_mask_t* m,
                                             rocke_value_t* col_abs,
                                             rocke_value_t* causal_lim)
{
    if(m->right_bound < 0)
        return NULL;
    rocke_value_t* lim = rocke_attn_band_mask_upper_lim(m, causal_lim);
    return rocke_b_cmp_le(m->b, col_abs, lim);
}

rocke_value_t* rocke_attn_band_mask_row_mask(const rocke_attn_band_mask_t* m,
                                             rocke_value_t* row_ok,
                                             rocke_value_t* upper_ok,
                                             rocke_value_t* in_prefix)
{
    if(upper_ok == NULL)
        return rocke_b_land(m->b, row_ok, in_prefix);
    rocke_value_t* inner = rocke_b_land(m->b, row_ok, upper_ok);
    return rocke_b_land(m->b, inner, in_prefix);
}

rocke_value_t* rocke_attn_band_mask_max_prefix_len(const rocke_attn_band_mask_t* m,
                                                   rocke_value_t* context_len,
                                                   rocke_value_t* qb_start_pos,
                                                   int last_row,
                                                   rocke_value_t* seq_len)
{
    if(m->right_bound < 0)
        return seq_len;
    rocke_ir_builder_t* b = m->b;
    rocke_value_t* inner = rocke_b_add(b, context_len, qb_start_pos);
    rocke_value_t* msp_raw
        = rocke_b_add(b, inner, rocke_b_const_i32(b, last_row + 1 + m->right_bound));
    rocke_value_t* lt = rocke_b_cmp_lt(b, msp_raw, seq_len);
    return rocke_b_select(b, lt, msp_raw, seq_len);
}

rocke_value_t* rocke_attn_band_mask_last_key(const rocke_attn_band_mask_t* m,
                                             rocke_value_t* context_len,
                                             rocke_value_t* qpos,
                                             rocke_value_t* seq_len)
{
    if(m->right_bound < 0)
        return rocke_b_sub(m->b, seq_len, rocke_b_const_i32(m->b, 1));
    rocke_value_t* causal_lim = rocke_b_add(m->b, context_len, qpos);
    return rocke_attn_band_mask_upper_lim(m, causal_lim);
}

rocke_value_t* rocke_attn_band_mask_valid_tail(const rocke_attn_band_mask_t* m,
                                               rocke_value_t* causal_lim,
                                               rocke_value_t* prefix_tail)
{
    if(m->right_bound < 0)
        return prefix_tail;
    rocke_value_t* lim = rocke_attn_band_mask_upper_lim(m, causal_lim);
    rocke_value_t* lt = rocke_b_cmp_lt(m->b, lim, prefix_tail);
    return rocke_b_select(m->b, lt, lim, prefix_tail);
}
