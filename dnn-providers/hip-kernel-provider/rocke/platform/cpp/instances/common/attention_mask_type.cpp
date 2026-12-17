// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * C port of the band's spec checks, kernel-name parts and range check in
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
