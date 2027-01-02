/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/helper_rocke.instances.common.attention_mask_type.h -- C port of the
 * forward attention band helpers and the band range check in
 * library/kernels/common/attention_mask_type.py, shared by the gfx942 / gfx950
 * tiled 2D / 3D bodies, their spec validators and kernel names, and the scalar
 * unified kernels:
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
 *   dense_band_name_parts(rb)                rocke_attn_dense_band_name_part()
 *   check_dense_right_bound(spec)            rocke_attn_check_dense_right_bound()
 *   diagonal_offset(b, tl, kv_len, q_len)    rocke_attn_diagonal_offset()
 *   upper_lim(b, causal_lim, rb)             rocke_attn_band_upper_lim()
 *   BandMask(b, rb)                          rocke_attn_band_mask_t / _make()
 *     .upper_lim / .upper_ok / .row_mask     rocke_attn_band_mask_upper_lim() / ...
 *     .max_prefix_len / .last_key            rocke_attn_band_mask_max_prefix_len() / ...
 *     .valid_tail                            rocke_attn_band_mask_valid_tail()
 *
 * Validators of a band that has both bounds call
 * rocke_is_unified_band_below_i32_far, so both engines refuse the same band
 * bounds with the same text.
 *
 * Key k is visible to the query at diagonal position d iff k <= d + right_bound
 * (and d - k < sliding_window when a window is set). right_bound 0 is causal,
 * R > 0 adds R keys of lookahead, -1 leaves the right side unbounded.
 *
 * Every IR helper creates its ops at the call site in Python's builder-call
 * order (nested Python arguments are bound to locals left to right), and emits
 * the causal IR when right_bound == 0. upper_ok returns NULL where Python
 * returns None (an unbounded right side).
 */
#ifndef ROCKE_HELPER_ROCKE_INSTANCES_COMMON_ATTENTION_MASK_TYPE_H
#define ROCKE_HELPER_ROCKE_INSTANCES_COMMON_ATTENTION_MASK_TYPE_H

#include <stdbool.h>
#include <stddef.h>

#include "rocke/ir.h"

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

/* dense_band_name_parts: the dense kernel-name part "rb<R>" for a lookahead
 * (right_bound > 0), "" otherwise, written into buf as right_bound_tag does.
 * Returns buf. */
const char* rocke_attn_dense_band_name_part(int right_bound, char* buf, size_t cap);

/* check_dense_right_bound(spec): true when a dense spec's right_bound is one the
 * dense bodies compute (never negative: causal=False is the unbounded right
 * side); otherwise false with Python's ValueError text in `reason`. The spec
 * fields it reads are passed in, so the gfx942 and gfx950 dense validators
 * share it. */
bool rocke_attn_check_dense_right_bound(int right_bound,
                                        bool causal,
                                        bool causal_bottom_right,
                                        bool paged,
                                        bool varlen,
                                        char* reason,
                                        size_t reason_cap);

/* diagonal_offset: context_len, the diagonal position of query 0. Bottom-right
 * kv_len - q_len; top-left const 0. */
rocke_value_t* rocke_attn_diagonal_offset(rocke_ir_builder_t* b,
                                          bool causal_top_left,
                                          rocke_value_t* kv_len,
                                          rocke_value_t* q_len);

/* upper_lim: causal_lim + right_bound, the last visible key. Returns causal_lim
 * itself (no op) unless there is a lookahead. */
rocke_value_t*
    rocke_attn_band_upper_lim(rocke_ir_builder_t* b, rocke_value_t* causal_lim, int right_bound);

/* BandMask: the per-score right-bound compares of a tiled body. */
typedef struct rocke_attn_band_mask
{
    rocke_ir_builder_t* b;
    int right_bound;
} rocke_attn_band_mask_t;

rocke_attn_band_mask_t rocke_attn_band_mask_make(rocke_ir_builder_t* b, int right_bound);

rocke_value_t* rocke_attn_band_mask_upper_lim(const rocke_attn_band_mask_t* m,
                                              rocke_value_t* causal_lim);

/* col_abs <= causal_lim + right_bound, or NULL when the right side is unbounded. */
rocke_value_t* rocke_attn_band_mask_upper_ok(const rocke_attn_band_mask_t* m,
                                             rocke_value_t* col_abs,
                                             rocke_value_t* causal_lim);

/* Folds upper_ok (NULL: unbounded) into a score's row / prefix mask. */
rocke_value_t* rocke_attn_band_mask_row_mask(const rocke_attn_band_mask_t* m,
                                             rocke_value_t* row_ok,
                                             rocke_value_t* upper_ok,
                                             rocke_value_t* in_prefix);

/* Keys a query block reaches: min(context_len + qb_start_pos + last_row + 1 +
 * right_bound, seq_len), or seq_len when the right side is unbounded. */
rocke_value_t* rocke_attn_band_mask_max_prefix_len(const rocke_attn_band_mask_t* m,
                                                   rocke_value_t* context_len,
                                                   rocke_value_t* qb_start_pos,
                                                   int last_row,
                                                   rocke_value_t* seq_len);

/* The last key visible to query position qpos: seq_len - 1 when unbounded. */
rocke_value_t* rocke_attn_band_mask_last_key(const rocke_attn_band_mask_t* m,
                                             rocke_value_t* context_len,
                                             rocke_value_t* qpos,
                                             rocke_value_t* seq_len);

/* min(causal_lim + right_bound, prefix_tail), or prefix_tail when unbounded. */
rocke_value_t* rocke_attn_band_mask_valid_tail(const rocke_attn_band_mask_t* m,
                                               rocke_value_t* causal_lim,
                                               rocke_value_t* prefix_tail);

#ifdef __cplusplus
}
#endif

#endif /* ROCKE_HELPER_ROCKE_INSTANCES_COMMON_ATTENTION_MASK_TYPE_H */
