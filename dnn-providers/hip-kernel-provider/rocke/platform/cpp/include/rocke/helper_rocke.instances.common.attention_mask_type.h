/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/helper_rocke.instances.common.attention_mask_type.h -- C99 port of the
 * band range check of kernels/common/attention_mask_type.py:
 *
 *   Python                                   C99 (this header)
 *   --------------------------------------   ------------------------------------
 *   is_unified_band_below_i32_far(           rocke_is_unified_band_below_i32_far(
 *     *, sliding_window, right_bound)          sliding_window, right_bound,
 *                                              reason, cap)
 *
 * Validators of a band that has both bounds call it, so both engines refuse the
 * same band bounds with the same text. It never calls the IR builder.
 */
#ifndef ROCKE_HELPER_ROCKE_INSTANCES_COMMON_ATTENTION_MASK_TYPE_H
#define ROCKE_HELPER_ROCKE_INSTANCES_COMMON_ATTENTION_MASK_TYPE_H

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* is_unified_band_below_i32_far: true when right_bound and then sliding_window
 * are both below ROCKE_ATTENTION_I32_FAR (2**30). Otherwise writes the Python
 * reason of the first bound at or past it into reason (capacity cap; NULL or 0
 * writes nothing) and returns false. The window comes first and the right bound
 * second, in the order of the spec fields, not the order they are checked. */
bool rocke_is_unified_band_below_i32_far(int sliding_window,
                                         int right_bound,
                                         char* reason,
                                         size_t cap);

#ifdef __cplusplus
}
#endif

#endif /* ROCKE_HELPER_ROCKE_INSTANCES_COMMON_ATTENTION_MASK_TYPE_H */
