/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/helper_rocke.helpers.attention_band.h -- C99 port of the band-bound
 * check of rocke/helpers/attention_band.py:
 *
 *   Python                                   C99 (this header)
 *   --------------------------------------   ------------------------------------
 *   I32_FAR                                  ROCKE_ATTENTION_I32_FAR
 *   is_band_bound_below_i32_far(name,        rocke_is_band_bound_below_i32_far(
 *     value, *, unbounded_hint)                name, value, unbounded_hint,
 *                                              reason, cap)
 *   is_sliding_window_below_i32_far(         rocke_is_sliding_window_below_i32_far(
 *     sliding_window)                          sliding_window, reason, cap)
 *   is_left_or_right_bound_in_range(         (none: Python only, no C++ validator
 *     name, value)                             reads a bound where -1 is unbounded)
 *
 * The band emitter of that module has no C port; spec validators use only this
 * check, so both engines refuse the same band bounds with the same text. It
 * never calls the IR builder.
 */
#ifndef ROCKE_HELPER_ROCKE_HELPERS_ATTENTION_BAND_H
#define ROCKE_HELPER_ROCKE_HELPERS_ATTENTION_BAND_H

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* I32_FAR: a limit past every row, key, length and band bound (all stay below
 * 2**30), with i32 headroom for one more addition of such a value. */
#define ROCKE_ATTENTION_I32_FAR (1 << 30)

/* is_band_bound_below_i32_far(name, value, *, unbounded_hint): true when
 * value < I32_FAR. Otherwise writes the Python reason into reason (capacity
 * cap; NULL or 0 writes nothing) and returns false. Only the upper side is
 * checked; `unbounded_hint` says how the caller spells "no bound", e.g.
 * "-1 for unbounded". */
bool rocke_is_band_bound_below_i32_far(
    const char* name, int value, const char* unbounded_hint, char* reason, size_t cap);

/* is_sliding_window_below_i32_far(sliding_window): the check above for an
 * attention spec's sliding_window (0 = no window). */
bool rocke_is_sliding_window_below_i32_far(int sliding_window, char* reason, size_t cap);

#ifdef __cplusplus
}
#endif

#endif /* ROCKE_HELPER_ROCKE_HELPERS_ATTENTION_BAND_H */
