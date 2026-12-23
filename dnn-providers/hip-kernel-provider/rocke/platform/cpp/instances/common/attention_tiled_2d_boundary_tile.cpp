// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * C99 port of kernels/common/attention_tiled_2d_boundary_tile.py. See
 * rocke/helper_rocke.instances.common.attention_tiled_2d_boundary_tile.h for the
 * mapping. The op order is the Python one.
 */
#include "rocke/helper_rocke.instances.common.attention_tiled_2d_boundary_tile.h"

#include <cstdio>
#include <vector>

void rocke_attention_tiled_2d_boundary_tile_bounds(rocke_ir_builder_t* b,
                                                   int tile_size,
                                                   rocke_value_t* max_seq_prefix_len,
                                                   rocke_value_t* first_row_last_key,
                                                   rocke_value_t* last_row_diag,
                                                   rocke_value_t* window,
                                                   rocke_value_t** lo,
                                                   rocke_value_t** hi)
{
    rocke_value_t* t = rocke_b_const_i32(b, tile_size);
    rocke_value_t* hi_v = rocke_b_div(b, max_seq_prefix_len, t);
    if(first_row_last_key != NULL)
    {
        /* (j + 1) * T - 1 <= last key  <=>  j < (last key + 1) // T */
        rocke_value_t* by_upper
            = rocke_b_div(b, rocke_b_add(b, first_row_last_key, rocke_b_const_i32(b, 1)), t);
        hi_v = rocke_b_select(b, rocke_b_cmp_lt(b, by_upper, hi_v), by_upper, hi_v);
    }
    if(window == NULL)
    {
        *lo = NULL;
        *hi = rocke_b_readfirstlane(b, hi_v);
        return;
    }
    /* Key k is visible to the last row iff k >= diag - window + 1; the tile
     * starts at or after that key: j * T >= first  <=>  j >= ceil(first / T). */
    /* Clamp the window to the prefix bound (see the Python twin): a window below
     * last_row_diag + 1 - max_seq_prefix_len hides every key below the prefix, and
     * the clamp keeps the i32 subtraction below from wrapping.
     * Python builds each inner op before the literal that follows it; C evaluates
     * call arguments in an unspecified order, so bind them in Python's order. */
    rocke_value_t* diag_plus_one = rocke_b_add(b, last_row_diag, rocke_b_const_i32(b, 1));
    rocke_value_t* window_floor = rocke_b_sub(b, diag_plus_one, max_seq_prefix_len);
    rocke_value_t* window_below = rocke_b_cmp_lt(b, window, window_floor);
    window = rocke_b_select(b, window_below, window_floor, window);
    rocke_value_t* diag_minus_window = rocke_b_sub(b, last_row_diag, window);
    rocke_value_t* first_visible = rocke_b_add(b, diag_minus_window, rocke_b_const_i32(b, 1));
    rocke_value_t* lo_v
        = rocke_b_div(b, rocke_b_add(b, first_visible, rocke_b_const_i32(b, tile_size - 1)), t);
    *lo = rocke_b_readfirstlane(b, lo_v);
    *hi = rocke_b_readfirstlane(b, hi_v);
}

rocke_value_t* rocke_attention_tiled_2d_boundary_tile_is_interior(rocke_ir_builder_t* b,
                                                                  rocke_value_t* kv_tile,
                                                                  rocke_value_t* lo,
                                                                  rocke_value_t* hi)
{
    rocke_value_t* below_hi = rocke_b_cmp_lt(b, kv_tile, hi);
    if(lo == NULL)
        return below_hi;
    return rocke_b_land(b, rocke_b_cmp_ge(b, kv_tile, lo), below_hi);
}

void rocke_attention_tiled_2d_boundary_tile_select(
    rocke_ir_builder_t* b,
    rocke_value_t* interior,
    rocke_value_t* const* scores,
    int num_scores,
    rocke_attention_tiled_2d_boundary_keep_fn keep_fn,
    void* keep_user,
    rocke_value_t* neg_inf,
    rocke_value_t** out)
{
    std::vector<const rocke_type_t*> types(static_cast<size_t>(num_scores));
    for(int i = 0; i < num_scores; ++i)
        types[static_cast<size_t>(i)] = scores[i]->type;
    rocke_if_else_t branch = rocke_b_scf_if_else_results(b, interior, types.data(), num_scores);
    rocke_b_region_enter(b, branch.then_region);
    rocke_b_scf_yield(b, scores, num_scores);
    rocke_b_region_leave(b);
    rocke_b_region_enter(b, branch.else_region);
    std::vector<rocke_value_t*> keep(static_cast<size_t>(num_scores));
    keep_fn(keep_user, keep.data());
    for(int i = 0; i < num_scores; ++i)
    {
        if(keep[static_cast<size_t>(i)] == nullptr)
        {
            /* A short callback: Python's zip(strict=True) refuses it. Leave the
             * region balanced and hand back the unmasked scores, which the sticky
             * error keeps from being used. */
            b->status = ROCKE_ERR_VALUE;
            snprintf(b->err,
                     ROCKE_ERR_MSG_CAP,
                     "boundary_tile_select: keep mask %d of %d was not produced",
                     i,
                     num_scores);
            rocke_b_region_leave(b);
            for(int k = 0; k < num_scores; ++k)
                out[k] = scores[k];
            return;
        }
    }
    std::vector<rocke_value_t*> masked(static_cast<size_t>(num_scores));
    for(int i = 0; i < num_scores; ++i)
        masked[static_cast<size_t>(i)]
            = rocke_b_select(b, keep[static_cast<size_t>(i)], scores[i], neg_inf);
    rocke_b_scf_yield(b, masked.data(), num_scores);
    rocke_b_region_leave(b);
    for(int i = 0; i < num_scores; ++i)
        out[i] = branch.op->results[i];
}
