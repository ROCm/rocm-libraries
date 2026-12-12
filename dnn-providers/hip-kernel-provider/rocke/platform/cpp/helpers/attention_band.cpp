// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * C port of the band-bound check of rocke/helpers/attention_band.py. See the
 * header for the contract; the reason text matches the Python byte for byte.
 */
#include "rocke/helper_rocke.helpers.attention_band.h"

#include "rocke/helper_rocke.helpers.spec.h" /* ROCKE_SPEC_FAIL */

bool rocke_is_band_bound_below_i32_far(
    const char* name, int value, const char* unbounded_hint, char* reason, size_t cap)
{
    if(value < ROCKE_ATTENTION_I32_FAR)
        return true;
    ROCKE_SPEC_FAIL(reason,
                    cap,
                    "%s must be < %d (2**30): a larger bound is past every key and would "
                    "overflow the i32 band arithmetic; use %s, got %d",
                    name,
                    ROCKE_ATTENTION_I32_FAR,
                    unbounded_hint,
                    value);
}

bool rocke_is_sliding_window_below_i32_far(int sliding_window, char* reason, size_t cap)
{
    return rocke_is_band_bound_below_i32_far(
        "sliding_window", sliding_window, "0 for no window", reason, cap);
}
