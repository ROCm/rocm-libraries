// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * C99 port of the band range check of kernels/common/attention_mask_type.py. See
 * rocke/helper_rocke.instances.common.attention_mask_type.h for the mapping.
 */
#include "rocke/helper_rocke.instances.common.attention_mask_type.h"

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
