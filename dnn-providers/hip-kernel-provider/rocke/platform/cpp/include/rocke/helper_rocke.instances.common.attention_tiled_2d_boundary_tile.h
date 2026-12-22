/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/helper_rocke.instances.common.attention_tiled_2d_boundary_tile.h -- C99
 * port of kernels/common/attention_tiled_2d_boundary_tile.py, the uniform
 * interior-tile test of the tiled 2D softmax (use_boundary_tile_mask) that the
 * gfx942 and gfx950 builders share.
 *
 *   Python (attention_tiled_2d_boundary_tile.py) -> C99 (this header)
 *   boundary_tile_bounds       -> rocke_attention_tiled_2d_boundary_tile_bounds
 *   boundary_tile_is_interior  -> rocke_attention_tiled_2d_boundary_tile_is_interior
 *   boundary_tile_select       -> rocke_attention_tiled_2d_boundary_tile_select
 *
 * The emitted op order is the Python one: the two engines must print the same
 * IR for every spec both accept.
 */
#ifndef ROCKE_HELPER_ROCKE_INSTANCES_COMMON_ATTENTION_TILED_2D_BOUNDARY_TILE_H
#define ROCKE_HELPER_ROCKE_INSTANCES_COMMON_ATTENTION_TILED_2D_BOUNDARY_TILE_H

#include "rocke/ir.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Python: boundary_tile_bounds(b, tile_size=, max_seq_prefix_len=,
 * first_row_last_key=, last_row_diag=, window=). Writes the wave-uniform
 * interior range [*lo, *hi): tiles j with lo <= j < hi are interior.
 * `first_row_last_key` is NULL when the band has no upper bound (Python None).
 * `last_row_diag` and `window` are both NULL (no sliding window: *lo is set to
 * NULL, the range is (-inf, hi)) or both set (window is the runtime kernarg). */
void rocke_attention_tiled_2d_boundary_tile_bounds(rocke_ir_builder_t* b,
                                                   int tile_size,
                                                   rocke_value_t* max_seq_prefix_len,
                                                   rocke_value_t* first_row_last_key,
                                                   rocke_value_t* last_row_diag,
                                                   rocke_value_t* window,
                                                   rocke_value_t** lo,
                                                   rocke_value_t** hi);

/* Python: boundary_tile_is_interior(b, kv_tile, lo, hi); `lo` NULL = no lower
 * bound. */
rocke_value_t* rocke_attention_tiled_2d_boundary_tile_is_interior(rocke_ir_builder_t* b,
                                                                  rocke_value_t* kv_tile,
                                                                  rocke_value_t* lo,
                                                                  rocke_value_t* hi);

/* Called inside the boundary (else) region: writes one i1 per score, in the
 * order of the scores, into keep[0 .. num_scores). A slot left NULL sets
 * ROCKE_ERR_VALUE on the builder (Python's zip(strict=True) refuses a short
 * list the same way). */
typedef void (*rocke_attention_tiled_2d_boundary_keep_fn)(void* user, rocke_value_t** keep);

/* Python: boundary_tile_select(b, interior, scores, boundary_mask, neg_inf).
 * Writes the num_scores values of the tile after the branch into `out`. */
void rocke_attention_tiled_2d_boundary_tile_select(
    rocke_ir_builder_t* b,
    rocke_value_t* interior,
    rocke_value_t* const* scores,
    int num_scores,
    rocke_attention_tiled_2d_boundary_keep_fn keep_fn,
    void* keep_user,
    rocke_value_t* neg_inf,
    rocke_value_t** out);

#ifdef __cplusplus
}
#endif

#endif /* ROCKE_HELPER_ROCKE_INSTANCES_COMMON_ATTENTION_TILED_2D_BOUNDARY_TILE_H */
