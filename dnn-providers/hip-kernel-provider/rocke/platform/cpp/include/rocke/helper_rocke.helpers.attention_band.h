/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/helper_rocke.helpers.attention_band.h -- C port of
 * rocke.helpers.attention_band (the runtime two-sided diagonal band of the
 * attention shells, the forward tiled and dense bands, and the band-bound check
 * of the spec validators).
 *
 * Band semantics (the keep rule):
 *
 *     keep(q, k) = k < seqlen_k
 *              and (right < 0 or k <= q + diag_offset + right)
 *              and (left  < 0 or k >= q + diag_offset - left)
 *
 *   * AttnRuntimeBounds -> rocke_attn_runtime_bounds_t (+ _make / _validate)
 *   * RowBand           -> rocke_row_band_t
 *   * BandEmitter       -> rocke_band_emitter_t and rocke_band_*
 *   * TiledBand         -> rocke_tiled_band_t and rocke_tiled_band_*
 *   * diagonal_offset   -> rocke_attn_diagonal_offset
 *   * window_to_left_bound -> rocke_attn_window_to_left_bound
 *   * DenseBand         -> rocke_dense_band_t and rocke_dense_band_*
 *   * I32_FAR           -> ROCKE_ATTENTION_I32_FAR
 *   * is_band_bound_below_i32_far(name, value, *, unbounded_hint)
 *                       -> rocke_is_band_bound_below_i32_far(name, value,
 *                          unbounded_hint, reason, cap)
 *   * is_sliding_window_below_i32_far(sliding_window)
 *                       -> rocke_is_sliding_window_below_i32_far(sliding_window,
 *                          reason, cap)
 *
 * Python takes "int or i32 Value" in several places; the C port spells that as
 * rocke_int_or_value_t. A field Python holds as None is an unset
 * rocke_band_limit_t (has == false) or a NULL Value pointer.
 *
 * Errors: the Python ValueError cases record ROCKE_ERR_VALUE and the Python
 * message on the builder (sticky error); Value-returning entries return NULL
 * and status-returning entries return the status code. The band-bound checks
 * never call the IR builder: spec validators use them so both engines refuse
 * the same band bounds with the same text.
 *
 * Every emitter reproduces the Python builder-call order exactly (the .ll must
 * match byte for byte); sub-emissions Python nests as call arguments are bound
 * to locals in Python's left-to-right order.
 */
#ifndef ROCKE_HELPER_ROCKE_HELPERS_ATTENTION_BAND_H
#define ROCKE_HELPER_ROCKE_HELPERS_ATTENTION_BAND_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "rocke/ir.h"

#ifdef __cplusplus
extern "C" {
#endif

/* I32_FAR: a limit past every row, key, length and band bound (all stay below
 * 2**30), with i32 headroom for one more addition of such a value. */
#define ROCKE_ATTENTION_I32_FAR (1 << 30)

/* IntOrValue: a build-time int or an i32 SSA value. */
typedef struct rocke_int_or_value
{
    bool is_value; /* true: `v` is set; false: `i` is set */
    int64_t i;
    rocke_value_t* v;
} rocke_int_or_value_t;

rocke_int_or_value_t rocke_iov_int(int64_t i);
rocke_int_or_value_t rocke_iov_value(rocke_value_t* v);

/* AttnRuntimeBounds (frozen dataclass). Defaults: diag_offset 0, left_bound -1,
 * right_bound -1, skip_tiles true. */
typedef struct rocke_attn_runtime_bounds
{
    rocke_int_or_value_t seqlen_q;
    rocke_int_or_value_t seqlen_k;
    rocke_int_or_value_t diag_offset;
    rocke_int_or_value_t left_bound;
    rocke_int_or_value_t right_bound;
    bool skip_tiles;
} rocke_attn_runtime_bounds_t;

/* The dataclass with the field defaults and the two required lengths. */
rocke_attn_runtime_bounds_t rocke_attn_runtime_bounds_make(rocke_int_or_value_t seqlen_q,
                                                           rocke_int_or_value_t seqlen_k);

/* __post_init__: an int left_bound / right_bound below -1 is a ValueError.
 * Returns 1 if valid, else 0 with the message in `reason` (may be NULL). */
int rocke_attn_runtime_bounds_validate(const rocke_attn_runtime_bounds_t* bounds,
                                       char* reason,
                                       size_t reason_cap);

/* RowBand: loop-invariant band facts of one query row. lo / hi are NULL when
 * the side has no limit (Python None). */
typedef struct rocke_row_band
{
    rocke_value_t* q_pos;
    rocke_value_t* row_in;
    rocke_value_t* valid;
    rocke_value_t* lo;
    rocke_value_t* hi;
} rocke_row_band_t;

/* One side of the band as BandEmitter stores it: has == false is Python None
 * (a static unbounded side). */
typedef struct rocke_band_limit
{
    bool has;
    rocke_int_or_value_t bound;
} rocke_band_limit_t;

/* BandEmitter: the shared limits (seqlen - 1, zero) and the cached FAR. */
typedef struct rocke_band_emitter
{
    rocke_ir_builder_t* b;
    rocke_attn_runtime_bounds_t bounds;
    rocke_value_t* sq;
    rocke_value_t* sk;
    rocke_value_t* zero;
    rocke_value_t* sk_minus1; /* -1 when the key sequence is empty */
    rocke_value_t* off; /* NULL: a static zero diagonal offset */
    rocke_band_limit_t left;
    rocke_band_limit_t right;
    rocke_value_t* far_value; /* const_i32(I32_FAR), created on first use */
} rocke_band_emitter_t;

/* BandEmitter.__init__: validates `bounds`, then emits (in Python's order) the
 * length constants, one, zero, sk - 1 and the offset. Returns ROCKE_OK or the
 * error status (also recorded on `b`). */
rocke_status_t rocke_band_emitter_init(rocke_band_emitter_t* self,
                                       rocke_ir_builder_t* b,
                                       const rocke_attn_runtime_bounds_t* bounds);

/* _i32: const_i32 of an int, the Value unchanged. */
rocke_value_t* rocke_band_i32(rocke_ir_builder_t* b, rocke_int_or_value_t x);

/* row_band(q_pos). */
rocke_status_t
    rocke_band_row_band(rocke_band_emitter_t* self, rocke_value_t* q_pos, rocke_row_band_t* out);
/* col_in(k_pos): i1 k_pos < sk. */
rocke_value_t* rocke_band_col_in(rocke_band_emitter_t* self, rocke_value_t* k_pos);
/* cell_keep(rb, k_pos, col_in). */
rocke_value_t* rocke_band_cell_keep(rocke_band_emitter_t* self,
                                    const rocke_row_band_t* rb,
                                    rocke_value_t* k_pos,
                                    rocke_value_t* col_in);
/* k_tile_range(q_pos_first, block_m, block_k) -> [start, stop). */
rocke_status_t rocke_band_k_tile_range(rocke_band_emitter_t* self,
                                       rocke_value_t* q_pos_first,
                                       int block_m,
                                       int block_k,
                                       rocke_value_t** out_start,
                                       rocke_value_t** out_stop);
/* k_tile_count_ceil(block_k). */
rocke_value_t* rocke_band_k_tile_count_ceil(rocke_band_emitter_t* self, int block_k);

/* ---- forward shells ----------------------------------------------------- */

/* window_to_left_bound(W): W keys (diagonal included) is left = W - 1; W <= 0
 * is -1 (unbounded). */
int rocke_attn_window_to_left_bound(int window);

/* diagonal_offset(b, causal_top_left, kv_len, q_len): const 0 (top-left) or
 * kv_len - q_len (bottom-right). */
rocke_value_t* rocke_attn_diagonal_offset(rocke_ir_builder_t* b,
                                          bool causal_top_left,
                                          rocke_value_t* kv_len,
                                          rocke_value_t* q_len);

/* TiledBand (frozen dataclass). window NULL: built without a window. Emits
 * nothing at construction. */
typedef struct rocke_tiled_band
{
    rocke_ir_builder_t* b;
    int right_bound; /* 0 causal, R > 0 lookahead, -1 unbounded */
    rocke_value_t* window; /* runtime sliding_window (W keys), or NULL */
} rocke_tiled_band_t;

/* __post_init__: right_bound below -1 is a ValueError (status, recorded on b). */
rocke_status_t rocke_tiled_band_init(rocke_tiled_band_t* self,
                                     rocke_ir_builder_t* b,
                                     int right_bound,
                                     rocke_value_t* window);

/* causal_limit: context_len + qpos (the row's diagonal key). */
rocke_value_t* rocke_tiled_band_causal_limit(const rocke_tiled_band_t* self,
                                             rocke_value_t* context_len,
                                             rocke_value_t* qpos);
rocke_value_t* rocke_tiled_band_upper_lim(const rocke_tiled_band_t* self,
                                          rocke_value_t* causal_lim);
rocke_value_t* rocke_tiled_band_last_key(const rocke_tiled_band_t* self,
                                         rocke_value_t* context_len,
                                         rocke_value_t* qpos,
                                         rocke_value_t* seq_len);
rocke_value_t* rocke_tiled_band_valid_tail(const rocke_tiled_band_t* self,
                                           rocke_value_t* causal_lim,
                                           rocke_value_t* prefix_tail);
/* NULL when the right side is unbounded. */
rocke_value_t* rocke_tiled_band_upper_ok(const rocke_tiled_band_t* self,
                                         rocke_value_t* col_abs,
                                         rocke_value_t* causal_lim);
/* upper_ok may be NULL. */
rocke_value_t* rocke_tiled_band_row_mask(const rocke_tiled_band_t* self,
                                         rocke_value_t* row_ok,
                                         rocke_value_t* upper_ok,
                                         rocke_value_t* in_prefix);
/* NULL without a window. */
rocke_value_t* rocke_tiled_band_window_ok(const rocke_tiled_band_t* self,
                                          rocke_value_t* causal_lim,
                                          rocke_value_t* col_abs);
rocke_value_t* rocke_tiled_band_cell_mask(const rocke_tiled_band_t* self,
                                          rocke_value_t* row_ok,
                                          rocke_value_t* col_abs,
                                          rocke_value_t* causal_lim,
                                          rocke_value_t* prefix_len);
rocke_value_t* rocke_tiled_band_max_prefix_len(const rocke_tiled_band_t* self,
                                               rocke_value_t* context_len,
                                               rocke_value_t* qb_start_pos,
                                               int last_row,
                                               rocke_value_t* seq_len);
/* prefix_tiles: ceil(prefix_len / block_k). */
rocke_value_t* rocke_tiled_band_prefix_tiles(const rocke_tiled_band_t* self,
                                             rocke_value_t* prefix_len,
                                             int block_k);
/* k_tile_range -> (prefix_len, num_tiles, tile_start, tile_end). */
void rocke_tiled_band_k_tile_range(const rocke_tiled_band_t* self,
                                   rocke_value_t* context_len,
                                   rocke_value_t* qb_start_pos,
                                   int last_row,
                                   rocke_value_t* q_len,
                                   rocke_value_t* seq_len,
                                   int block_k,
                                   rocke_value_t** out_prefix_len,
                                   rocke_value_t** out_num_tiles,
                                   rocke_value_t** out_tile_start,
                                   rocke_value_t** out_tile_end);
/* unmasked_tile_split: NULL (ValueError recorded on b) with a window. */
rocke_value_t* rocke_tiled_band_unmasked_tile_split(const rocke_tiled_band_t* self,
                                                    rocke_value_t* context_len,
                                                    rocke_value_t* qb_start_pos,
                                                    rocke_value_t* prefix_len,
                                                    int block_k,
                                                    rocke_value_t* tile_start,
                                                    rocke_value_t* tile_end);

/* diagonal_tile_split (conservative unmasked split): NULL (ValueError recorded
 * on b) with a window. */
rocke_value_t* rocke_tiled_band_diagonal_tile_split(const rocke_tiled_band_t* self,
                                                    rocke_value_t* context_len,
                                                    rocke_value_t* qb_start_pos,
                                                    rocke_value_t* prefix_len,
                                                    int block_k,
                                                    rocke_value_t* tile_start,
                                                    rocke_value_t* tile_end,
                                                    bool top_left);
/* Whole-block bodies (the gfx942 4-warp GQA kernels). */
/* cell_dropped: the negated keep of one score. */
rocke_value_t* rocke_tiled_band_cell_dropped(const rocke_tiled_band_t* self,
                                             rocke_value_t* key,
                                             rocke_value_t* diag,
                                             rocke_value_t* seq_len);
/* keyless_row: NULL (ValueError recorded on b) when right_bound < 0. */
rocke_value_t* rocke_tiled_band_keyless_row(const rocke_tiled_band_t* self,
                                            rocke_value_t* context_len,
                                            rocke_value_t* qpos,
                                            rocke_value_t* seq_len,
                                            bool top_left);
rocke_value_t* rocke_tiled_band_diagonal_tile_end(const rocke_tiled_band_t* self,
                                                  rocke_value_t* context_len,
                                                  rocke_value_t* qbase,
                                                  int rows,
                                                  rocke_value_t* seq_len,
                                                  int block_k);
rocke_value_t* rocke_tiled_band_window_tile_start(const rocke_tiled_band_t* self,
                                                  rocke_value_t* context_len,
                                                  rocke_value_t* qbase,
                                                  int block_k);
/* interior_tile_range -> (a, c); ROCKE_ERR_VALUE (recorded on b) when
 * right_bound < 0. */
rocke_status_t rocke_tiled_band_interior_tile_range(const rocke_tiled_band_t* self,
                                                    rocke_value_t* context_len,
                                                    rocke_value_t* qbase,
                                                    int rows,
                                                    rocke_value_t* seq_len,
                                                    int block_k,
                                                    rocke_value_t* tile_start,
                                                    rocke_value_t* tile_end,
                                                    rocke_value_t** out_a,
                                                    rocke_value_t** out_c);

/* DenseBand (frozen dataclass): the build-time band of a dense body. The C
 * callers are the dense LSE store (row_has_key) and the MFMA forward path
 * (keyless_rows, score_limits, mask_score); the rest of the class is Python-only, like the
 * dense bodies. */
typedef struct rocke_dense_band
{
    rocke_ir_builder_t* b;
    bool causal;
    int right_bound; /* >= 0, causal only */
    int window; /* W keys, 0 = none */
} rocke_dense_band_t;

/* __post_init__: right_bound < 0, right_bound > 0 without causal and window < 0
 * are ValueErrors (status, recorded on b). */
rocke_status_t rocke_dense_band_init(
    rocke_dense_band_t* self, rocke_ir_builder_t* b, bool causal, int right_bound, int window);

/* row_has_key(query_row, kv_length, *, diagonal): i1, the row's kept range
 * [max(0, q - (W - 1)), min(kv_length - 1, q + right_bound)] is non-empty;
 * diagonal / right_bound / window 0 skip their ops. The diagonal is the runtime
 * i32 diagonal_value when non-NULL (Python passes a Value), else the int. */
rocke_value_t* rocke_dense_band_row_has_key(const rocke_dense_band_t* self,
                                            rocke_value_t* query_row,
                                            rocke_value_t* kv_length,
                                            int diagonal,
                                            rocke_value_t* diagonal_value);

/* keyless_rows(Sq, Skv): some row of an Sq x Skv window band sees no key. */
bool rocke_dense_band_keyless_rows(const rocke_dense_band_t* self, int sq, int skv);

/* score_limits(qpos, *, lower) -> (floor, upper): *floor = qpos - W when lower,
 * else NULL; *upper = qpos + right_bound (qpos itself at right_bound 0). */
void rocke_dense_band_score_limits(const rocke_dense_band_t* self,
                                   rocke_value_t* qpos,
                                   bool lower,
                                   rocke_value_t** floor,
                                   rocke_value_t** upper);

/* lane_score_limits(qpos, row_offset, *, lower, upper) -> (floor, up): the
 * score_limits less row_offset, for keys addressed as a constant offset from
 * the lane's first key. *floor is NULL unless lower, *up NULL unless upper and
 * causal. */
void rocke_dense_band_lane_score_limits(const rocke_dense_band_t* self,
                                        rocke_value_t* qpos,
                                        rocke_value_t* row_offset,
                                        bool lower,
                                        bool upper,
                                        rocke_value_t** floor,
                                        rocke_value_t** up);

/* mask_score(score, key, upper, floor, fill, *, apply_upper): score where key
 * is kept, else fill; the upper bound (causal and apply_upper), then the
 * window floor (when non-NULL). */
rocke_value_t* rocke_dense_band_mask_score(const rocke_dense_band_t* self,
                                           rocke_value_t* score,
                                           rocke_value_t* key,
                                           rocke_value_t* upper,
                                           rocke_value_t* floor,
                                           rocke_value_t* fill,
                                           bool apply_upper);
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
