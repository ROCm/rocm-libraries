/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/helper_rocke.instances.common.attention_mask_type.h -- C port of the
 * band's spec checks, kernel-name parts and range check in
 * library/kernels/common/attention_mask_type.py, shared by the gfx942 / gfx950
 * tiled 2D / 3D spec validators and kernel names, and the scalar unified
 * kernels. The band's IR lives in rocke/helper_rocke.helpers.attention_band.h:
 *
 *   Python                                   C (this header)
 *   ---------------------------------------  ----------------------------------------
 *   is_unified_band_below_i32_far(           rocke_is_unified_band_below_i32_far(
 *     *, sliding_window, right_bound)          sliding_window, right_bound,
 *                                              reason, cap)
 *   check_right_bound(rb, use_alibi=,        rocke_attn_check_right_bound()
 *                     use_qq_bias=)
 *   check_right_bound(..., sliding_window=)  rocke_attn_check_band()
 *   right_bound_tag(rb)                      rocke_attn_right_bound_tag()
 *   tiled_band_name_parts(tl, rb)            rocke_attn_tiled_band_name_parts()
 *
 * Validators of a band that has both bounds call
 * rocke_is_unified_band_below_i32_far, so both engines refuse the same band
 * bounds with the same text.
 *
 * Key k is visible to the query at diagonal position d iff k <= d + right_bound
 * (and d - k < sliding_window when a window is set). right_bound 0 is causal,
 * R > 0 adds R keys of lookahead, -1 leaves the right side unbounded.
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

/* check_right_bound: true when right_bound is in range and compatible with
 * ALiBi / qq_bias; otherwise false with Python's ValueError text in `reason`
 * (may be NULL with reason_cap 0). */
bool rocke_attn_check_right_bound(
    int right_bound, bool use_alibi, bool use_qq_bias, char* reason, size_t reason_cap);

/* check_right_bound(..., sliding_window=): as rocke_attn_check_right_bound, with
 * rocke_is_unified_band_below_i32_far checked between the range and the
 * ALiBi / qq_bias checks, in Python's order. */
bool rocke_attn_check_band(int right_bound,
                           int sliding_window,
                           bool use_alibi,
                           bool use_qq_bias,
                           char* reason,
                           size_t reason_cap);

/* right_bound_tag: "" (causal), "rbu" (unbounded) or "rb<R>", written into buf
 * (NUL-terminated, truncated to cap). Returns buf. */
const char* rocke_attn_right_bound_tag(int right_bound, char* buf, size_t cap);

/* tiled_band_name_parts: the kernel-name parts (tl, rb); empty when unset. `rb`
 * lives in the struct, so it stays valid as long as the struct does. */
typedef struct rocke_attn_band_name_parts
{
    const char* tl;
    char rb[16];
} rocke_attn_band_name_parts_t;

rocke_attn_band_name_parts_t rocke_attn_tiled_band_name_parts(bool causal_top_left,
                                                              int right_bound);

#ifdef __cplusplus
}
#endif

#endif /* ROCKE_HELPER_ROCKE_INSTANCES_COMMON_ATTENTION_MASK_TYPE_H */
