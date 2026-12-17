// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * helper_rocke.helpers.attention_band.cpp -- C port of
 * rocke.helpers.attention_band: AttnRuntimeBounds, RowBand, BandEmitter, the
 * forward TiledBand and DenseBand, and the band-bound check of the spec
 * validators (its reason text matches the Python byte for byte).
 *
 * Each emitter reproduces the Python builder-call sequence in the same order so
 * the emitted IR (and its SSA numbering) stays byte-identical. Python evaluates
 * call arguments left to right; C++ does not, so every nested builder call is
 * bound to a local in Python's order.
 *
 * Internally a Python raise is a thrown ckc::Error; each public entry catches it
 * at the boundary and records it on the builder.
 */

#include "rocke/helper_rocke.helpers.attention_band.h"

#include <stdio.h>

#include "rocke/error_boundary.hpp"
#include "rocke/helper_rocke.helpers.spec.h" /* ROCKE_SPEC_FAIL */

rocke_int_or_value_t rocke_iov_int(int64_t i)
{
    rocke_int_or_value_t x = {};
    x.is_value = false;
    x.i = i;
    x.v = nullptr;
    return x;
}

rocke_int_or_value_t rocke_iov_value(rocke_value_t* v)
{
    rocke_int_or_value_t x = {};
    x.is_value = true;
    x.i = 0;
    x.v = v;
    return x;
}

rocke_attn_runtime_bounds_t rocke_attn_runtime_bounds_make(rocke_int_or_value_t seqlen_q,
                                                           rocke_int_or_value_t seqlen_k)
{
    rocke_attn_runtime_bounds_t bounds = {};
    bounds.seqlen_q = seqlen_q;
    bounds.seqlen_k = seqlen_k;
    bounds.diag_offset = rocke_iov_int(0);
    bounds.left_bound = rocke_iov_int(-1);
    bounds.right_bound = rocke_iov_int(-1);
    bounds.skip_tiles = true;
    return bounds;
}

/* __post_init__: writes the ValueError text of the first bad field into `msg`
 * (when non-null) and returns false. */
static bool bounds_valid(const rocke_attn_runtime_bounds_t& bounds, char* msg, size_t cap)
{
    const struct
    {
        const char* name;
        const rocke_int_or_value_t* v;
    } fields[2] = {{"left_bound", &bounds.left_bound}, {"right_bound", &bounds.right_bound}};
    for(const auto& f : fields)
    {
        if(!f.v->is_value && f.v->i < -1)
        {
            if(msg != nullptr && cap != 0)
            {
                snprintf(msg, cap, "%s must be >= -1 (got %lld)", f.name, (long long)f.v->i);
            }
            return false;
        }
    }
    if(msg != nullptr && cap != 0)
    {
        msg[0] = '\0';
    }
    return true;
}

int rocke_attn_runtime_bounds_validate(const rocke_attn_runtime_bounds_t* bounds,
                                       char* reason,
                                       size_t reason_cap)
{
    if(bounds == nullptr)
    {
        if(reason != nullptr && reason_cap != 0)
        {
            snprintf(reason, reason_cap, "AttnRuntimeBounds is NULL");
        }
        return 0;
    }
    return bounds_valid(*bounds, reason, reason_cap) ? 1 : 0;
}

static rocke_value_t* i32_of(rocke_ir_builder_t* b, const rocke_int_or_value_t& x)
{
    return x.is_value ? x.v : rocke_b_const_i32(b, x.i);
}

rocke_value_t* rocke_band_i32(rocke_ir_builder_t* b, rocke_int_or_value_t x)
{
    return ckc::guard_builder(b, [&]() -> rocke_value_t* { return i32_of(b, x); });
}

/* _is_static_unbounded: an int below zero. */
static bool static_unbounded(const rocke_int_or_value_t& x)
{
    return !x.is_value && x.i < 0;
}

static rocke_value_t* far_const(rocke_band_emitter_t* self)
{
    if(self->far_value == nullptr)
    {
        self->far_value = rocke_b_const_i32(self->b, ROCKE_ATTENTION_I32_FAR);
    }
    return self->far_value;
}

rocke_status_t rocke_band_emitter_init(rocke_band_emitter_t* self,
                                       rocke_ir_builder_t* b,
                                       const rocke_attn_runtime_bounds_t* bounds)
{
    return ckc::guard_status(b, [&]() -> rocke_status_t {
        char msg[ROCKE_ERR_MSG_CAP];
        if(!bounds_valid(*bounds, msg, sizeof(msg)))
        {
            ckc::raise_status(ROCKE_ERR_VALUE, msg);
        }
        *self = {};
        self->b = b;
        self->bounds = *bounds;
        self->sq = i32_of(b, bounds->seqlen_q);
        self->sk = i32_of(b, bounds->seqlen_k);
        rocke_value_t* one = rocke_b_const_i32(b, 1);
        self->zero = rocke_b_const_i32(b, 0);
        self->sk_minus1 = rocke_b_sub(b, self->sk, one);
        self->off = nullptr;
        if(!(!bounds->diag_offset.is_value && bounds->diag_offset.i == 0))
        {
            self->off = i32_of(b, bounds->diag_offset);
        }
        self->left.has = !static_unbounded(bounds->left_bound);
        self->left.bound = bounds->left_bound;
        self->right.has = !static_unbounded(bounds->right_bound);
        self->right.bound = bounds->right_bound;
        self->far_value = nullptr;
        return ROCKE_OK;
    });
}

rocke_status_t
    rocke_band_row_band(rocke_band_emitter_t* self, rocke_value_t* q_pos, rocke_row_band_t* out)
{
    rocke_ir_builder_t* b = self->b;
    return ckc::guard_status(b, [&]() -> rocke_status_t {
        rocke_value_t* row_in = rocke_b_cmp_lt(b, q_pos, self->sq);
        rocke_value_t* centre = q_pos;
        if(self->off != nullptr)
        {
            centre = rocke_b_add(b, q_pos, self->off);
        }
        rocke_value_t* lo = nullptr;
        rocke_value_t* hi = nullptr;
        if(self->right.has)
        {
            rocke_value_t* r = i32_of(b, self->right.bound);
            hi = rocke_b_add(b, centre, r);
            if(self->right.bound.is_value)
            {
                rocke_value_t* neg = rocke_b_cmp_lt(b, r, self->zero);
                rocke_value_t* far = far_const(self);
                hi = rocke_b_select(b, neg, far, hi);
            }
        }
        if(self->left.has)
        {
            rocke_value_t* lft = i32_of(b, self->left.bound);
            lo = rocke_b_sub(b, centre, lft);
            if(self->left.bound.is_value)
            {
                rocke_value_t* neg = rocke_b_cmp_lt(b, lft, self->zero);
                rocke_value_t* far = far_const(self);
                rocke_value_t* neg_far = rocke_b_sub(b, self->zero, far);
                lo = rocke_b_select(b, neg, neg_far, lo);
            }
        }
        rocke_value_t* lo_eff = self->zero;
        if(lo != nullptr)
        {
            lo_eff = rocke_b_smax(b, lo, self->zero);
        }
        rocke_value_t* hi_eff = self->sk_minus1;
        if(hi != nullptr)
        {
            hi_eff = rocke_b_smin(b, hi, self->sk_minus1);
        }
        rocke_value_t* nonempty = rocke_b_cmp_le(b, lo_eff, hi_eff);
        rocke_value_t* valid = rocke_b_land(b, row_in, nonempty);
        out->q_pos = q_pos;
        out->row_in = row_in;
        out->valid = valid;
        out->lo = lo;
        out->hi = hi;
        return ROCKE_OK;
    });
}

rocke_value_t* rocke_band_col_in(rocke_band_emitter_t* self, rocke_value_t* k_pos)
{
    return ckc::guard_builder(
        self->b, [&]() -> rocke_value_t* { return rocke_b_cmp_lt(self->b, k_pos, self->sk); });
}

rocke_value_t* rocke_band_cell_keep(rocke_band_emitter_t* self,
                                    const rocke_row_band_t* rb,
                                    rocke_value_t* k_pos,
                                    rocke_value_t* col_in)
{
    rocke_ir_builder_t* b = self->b;
    return ckc::guard_builder(b, [&]() -> rocke_value_t* {
        rocke_value_t* keep = col_in;
        if(rb->hi != nullptr)
        {
            rocke_value_t* le = rocke_b_cmp_le(b, k_pos, rb->hi);
            keep = rocke_b_land(b, keep, le);
        }
        if(rb->lo != nullptr)
        {
            rocke_value_t* ge = rocke_b_cmp_ge(b, k_pos, rb->lo);
            keep = rocke_b_land(b, keep, ge);
        }
        return keep;
    });
}

rocke_status_t rocke_band_k_tile_range(rocke_band_emitter_t* self,
                                       rocke_value_t* q_pos_first,
                                       int block_m,
                                       int block_k,
                                       rocke_value_t** out_start,
                                       rocke_value_t** out_stop)
{
    rocke_ir_builder_t* b = self->b;
    return ckc::guard_status(b, [&]() -> rocke_status_t {
        rocke_value_t* ck = rocke_b_const_i32(b, block_k);
        rocke_value_t* centre0 = q_pos_first;
        if(self->off != nullptr)
        {
            centre0 = rocke_b_add(b, q_pos_first, self->off);
        }
        rocke_value_t* start = nullptr;
        if(!self->left.has)
        {
            start = self->zero;
        }
        else
        {
            rocke_value_t* lft = i32_of(b, self->left.bound);
            rocke_value_t* lo0 = rocke_b_sub(b, centre0, lft);
            if(self->left.bound.is_value)
            {
                rocke_value_t* neg = rocke_b_cmp_lt(b, lft, self->zero);
                lo0 = rocke_b_select(b, neg, self->zero, lo0);
            }
            rocke_value_t* lo_pos = rocke_b_smax(b, lo0, self->zero);
            start = rocke_b_div(b, lo_pos, ck);
        }
        rocke_value_t* hi_last = nullptr;
        if(!self->right.has)
        {
            hi_last = self->sk_minus1;
        }
        else
        {
            rocke_value_t* r = i32_of(b, self->right.bound);
            rocke_value_t* tail = rocke_b_const_i32(b, (int64_t)block_m - 1);
            rocke_value_t* top = rocke_b_add(b, centre0, tail);
            rocke_value_t* hi_raw = rocke_b_add(b, top, r);
            if(self->right.bound.is_value)
            {
                rocke_value_t* neg = rocke_b_cmp_lt(b, r, self->zero);
                rocke_value_t* far = far_const(self);
                hi_raw = rocke_b_select(b, neg, far, hi_raw);
            }
            hi_last = rocke_b_smin(b, hi_raw, self->sk_minus1);
        }
        // (hi + block_k) // block_k == hi // block_k + 1 for hi >= 0 and 0 for an
        // empty range (hi == -1); clamp so very negative values stay empty.
        rocke_value_t* m1 = rocke_b_const_i32(b, -1);
        rocke_value_t* clamped = rocke_b_smax(b, hi_last, m1);
        rocke_value_t* shifted = rocke_b_add(b, clamped, ck);
        rocke_value_t* stop = rocke_b_div(b, shifted, ck);
        *out_start = start;
        *out_stop = stop;
        return ROCKE_OK;
    });
}

rocke_value_t* rocke_band_k_tile_count_ceil(rocke_band_emitter_t* self, int block_k)
{
    rocke_ir_builder_t* b = self->b;
    return ckc::guard_builder(b, [&]() -> rocke_value_t* {
        rocke_value_t* ck = rocke_b_const_i32(b, block_k);
        rocke_value_t* tail = rocke_b_const_i32(b, (int64_t)block_k - 1);
        rocke_value_t* sum = rocke_b_add(b, self->sk, tail);
        return rocke_b_div(b, sum, ck);
    });
}

/* ---- forward shells ----------------------------------------------------- */

int rocke_attn_window_to_left_bound(int window)
{
    return window > 0 ? window - 1 : -1;
}

rocke_value_t* rocke_attn_diagonal_offset(rocke_ir_builder_t* b,
                                          bool causal_top_left,
                                          rocke_value_t* kv_len,
                                          rocke_value_t* q_len)
{
    if(causal_top_left)
    {
        return rocke_b_const_i32(b, 0);
    }
    return rocke_b_sub(b, kv_len, q_len);
}

rocke_status_t rocke_tiled_band_init(rocke_tiled_band_t* self,
                                     rocke_ir_builder_t* b,
                                     int right_bound,
                                     rocke_value_t* window)
{
    return ckc::guard_status(b, [&]() -> rocke_status_t {
        if(right_bound < -1)
        {
            char msg[ROCKE_ERR_MSG_CAP];
            snprintf(msg, sizeof(msg), "right_bound must be >= -1 (got %d)", right_bound);
            ckc::raise_status(ROCKE_ERR_VALUE, msg);
        }
        self->b = b;
        self->right_bound = right_bound;
        self->window = window;
        return ROCKE_OK;
    });
}

rocke_value_t* rocke_tiled_band_causal_limit(const rocke_tiled_band_t* self,
                                             rocke_value_t* context_len,
                                             rocke_value_t* qpos)
{
    return rocke_b_add(self->b, context_len, qpos);
}

rocke_value_t* rocke_tiled_band_upper_lim(const rocke_tiled_band_t* self, rocke_value_t* causal_lim)
{
    if(self->right_bound <= 0)
    {
        return causal_lim;
    }
    rocke_value_t* r = rocke_b_const_i32(self->b, self->right_bound);
    return rocke_b_add(self->b, causal_lim, r);
}

rocke_value_t* rocke_tiled_band_last_key(const rocke_tiled_band_t* self,
                                         rocke_value_t* context_len,
                                         rocke_value_t* qpos,
                                         rocke_value_t* seq_len)
{
    rocke_ir_builder_t* b = self->b;
    if(self->right_bound < 0)
    {
        rocke_value_t* one = rocke_b_const_i32(b, 1);
        return rocke_b_sub(b, seq_len, one);
    }
    return rocke_tiled_band_upper_lim(self, rocke_tiled_band_causal_limit(self, context_len, qpos));
}

rocke_value_t* rocke_tiled_band_valid_tail(const rocke_tiled_band_t* self,
                                           rocke_value_t* causal_lim,
                                           rocke_value_t* prefix_tail)
{
    if(self->right_bound < 0)
    {
        return prefix_tail;
    }
    rocke_ir_builder_t* b = self->b;
    rocke_value_t* lim = rocke_tiled_band_upper_lim(self, causal_lim);
    rocke_value_t* lt = rocke_b_cmp_lt(b, lim, prefix_tail);
    return rocke_b_select(b, lt, lim, prefix_tail);
}

rocke_value_t* rocke_tiled_band_upper_ok(const rocke_tiled_band_t* self,
                                         rocke_value_t* col_abs,
                                         rocke_value_t* causal_lim)
{
    if(self->right_bound < 0)
    {
        return nullptr;
    }
    rocke_value_t* lim = rocke_tiled_band_upper_lim(self, causal_lim);
    return rocke_b_cmp_le(self->b, col_abs, lim);
}

rocke_value_t* rocke_tiled_band_row_mask(const rocke_tiled_band_t* self,
                                         rocke_value_t* row_ok,
                                         rocke_value_t* upper_ok,
                                         rocke_value_t* in_prefix)
{
    rocke_ir_builder_t* b = self->b;
    if(upper_ok == nullptr)
    {
        return rocke_b_land(b, row_ok, in_prefix);
    }
    rocke_value_t* ru = rocke_b_land(b, row_ok, upper_ok);
    return rocke_b_land(b, ru, in_prefix);
}

rocke_value_t* rocke_tiled_band_window_ok(const rocke_tiled_band_t* self,
                                          rocke_value_t* causal_lim,
                                          rocke_value_t* col_abs)
{
    if(self->window == nullptr)
    {
        return nullptr;
    }
    rocke_value_t* dist = rocke_b_sub(self->b, causal_lim, col_abs);
    return rocke_b_cmp_lt(self->b, dist, self->window);
}

rocke_value_t* rocke_tiled_band_cell_mask(const rocke_tiled_band_t* self,
                                          rocke_value_t* row_ok,
                                          rocke_value_t* col_abs,
                                          rocke_value_t* causal_lim,
                                          rocke_value_t* prefix_len)
{
    rocke_ir_builder_t* b = self->b;
    rocke_value_t* upper = rocke_tiled_band_upper_ok(self, col_abs, causal_lim);
    rocke_value_t* in_prefix = rocke_b_cmp_lt(b, col_abs, prefix_len);
    rocke_value_t* m_ok = rocke_tiled_band_row_mask(self, row_ok, upper, in_prefix);
    rocke_value_t* win = rocke_tiled_band_window_ok(self, causal_lim, col_abs);
    return win == nullptr ? m_ok : rocke_b_land(b, m_ok, win);
}

rocke_value_t* rocke_tiled_band_max_prefix_len(const rocke_tiled_band_t* self,
                                               rocke_value_t* context_len,
                                               rocke_value_t* qb_start_pos,
                                               int last_row,
                                               rocke_value_t* seq_len)
{
    if(self->right_bound < 0)
    {
        return seq_len;
    }
    rocke_ir_builder_t* b = self->b;
    rocke_value_t* base = rocke_b_add(b, context_len, qb_start_pos);
    rocke_value_t* extra = rocke_b_const_i32(b, last_row + 1 + self->right_bound);
    rocke_value_t* msp_raw = rocke_b_add(b, base, extra);
    rocke_value_t* lt = rocke_b_cmp_lt(b, msp_raw, seq_len);
    return rocke_b_select(b, lt, msp_raw, seq_len);
}

rocke_value_t* rocke_tiled_band_prefix_tiles(const rocke_tiled_band_t* self,
                                             rocke_value_t* prefix_len,
                                             int block_k)
{
    rocke_ir_builder_t* b = self->b;
    rocke_value_t* km1 = rocke_b_const_i32(b, block_k - 1);
    rocke_value_t* up = rocke_b_add(b, prefix_len, km1);
    rocke_value_t* kt = rocke_b_const_i32(b, block_k);
    return rocke_b_div(b, up, kt);
}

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
                                   rocke_value_t** out_tile_end)
{
    rocke_ir_builder_t* b = self->b;
    rocke_value_t* msp
        = rocke_tiled_band_max_prefix_len(self, context_len, qb_start_pos, last_row, seq_len);
    rocke_value_t* num_tiles = rocke_tiled_band_prefix_tiles(self, msp, block_k);
    *out_prefix_len = msp;
    *out_num_tiles = num_tiles;
    if(self->window == nullptr)
    {
        *out_tile_start = rocke_b_const_i32(b, 0);
        *out_tile_end = num_tiles;
        return;
    }
    rocke_value_t* lr = rocke_b_const_i32(b, last_row);
    rocke_value_t* qpos_hi_raw = rocke_b_add(b, qb_start_pos, lr);
    rocke_value_t* one = rocke_b_const_i32(b, 1);
    rocke_value_t* cur_q_minus1 = rocke_b_sub(b, q_len, one);
    rocke_value_t* hi_lt = rocke_b_cmp_lt(b, qpos_hi_raw, cur_q_minus1);
    rocke_value_t* qpos_hi = rocke_b_select(b, hi_lt, qpos_hi_raw, cur_q_minus1);
    rocke_value_t* cq = rocke_b_add(b, context_len, qb_start_pos);
    rocke_value_t* cq_w = rocke_b_sub(b, cq, self->window);
    rocke_value_t* one2 = rocke_b_const_i32(b, 1);
    rocke_value_t* first_allowed_key = rocke_b_add(b, cq_w, one2);
    rocke_value_t* last_allowed_key
        = rocke_tiled_band_last_key(self, context_len, qpos_hi, seq_len);
    rocke_value_t* kt_s = rocke_b_const_i32(b, block_k);
    rocke_value_t* tile_start_raw = rocke_b_div(b, first_allowed_key, kt_s);
    rocke_value_t* zero_c = rocke_b_const_i32(b, 0);
    rocke_value_t* neg = rocke_b_cmp_lt(b, tile_start_raw, zero_c);
    rocke_value_t* zero_v = rocke_b_const_i32(b, 0);
    *out_tile_start = rocke_b_select(b, neg, zero_v, tile_start_raw);
    rocke_value_t* kt_e = rocke_b_const_i32(b, block_k);
    rocke_value_t* last_t = rocke_b_div(b, last_allowed_key, kt_e);
    rocke_value_t* one3 = rocke_b_const_i32(b, 1);
    rocke_value_t* tile_end_raw = rocke_b_add(b, last_t, one3);
    rocke_value_t* end_lt = rocke_b_cmp_lt(b, tile_end_raw, num_tiles);
    *out_tile_end = rocke_b_select(b, end_lt, tile_end_raw, num_tiles);
}

rocke_value_t* rocke_tiled_band_unmasked_tile_split(const rocke_tiled_band_t* self,
                                                    rocke_value_t* context_len,
                                                    rocke_value_t* qb_start_pos,
                                                    rocke_value_t* prefix_len,
                                                    int block_k,
                                                    rocke_value_t* tile_start,
                                                    rocke_value_t* tile_end)
{
    rocke_ir_builder_t* b = self->b;
    return ckc::guard_builder(b, [&]() -> rocke_value_t* {
        if(self->window != nullptr)
        {
            ckc::raise_status(ROCKE_ERR_VALUE, "unmasked_tile_split needs a band without a window");
        }
        rocke_value_t* split_raw = nullptr;
        if(self->right_bound < 0)
        {
            rocke_value_t* kt = rocke_b_const_i32(b, block_k);
            split_raw = rocke_b_div(b, prefix_len, kt);
        }
        else
        {
            rocke_value_t* cq = rocke_tiled_band_causal_limit(self, context_len, qb_start_pos);
            rocke_value_t* min_causal_lim = rocke_tiled_band_upper_lim(self, cq);
            rocke_value_t* one = rocke_b_const_i32(b, 1);
            rocke_value_t* lim1 = rocke_b_add(b, min_causal_lim, one);
            rocke_value_t* kt_c = rocke_b_const_i32(b, block_k);
            rocke_value_t* full_by_causal = rocke_b_div(b, lim1, kt_c);
            rocke_value_t* kt_p = rocke_b_const_i32(b, block_k);
            rocke_value_t* full_by_prefix = rocke_b_div(b, prefix_len, kt_p);
            rocke_value_t* lt = rocke_b_cmp_lt(b, full_by_causal, full_by_prefix);
            split_raw = rocke_b_select(b, lt, full_by_causal, full_by_prefix);
        }
        rocke_value_t* lo_lt = rocke_b_cmp_lt(b, split_raw, tile_start);
        rocke_value_t* split_lo = rocke_b_select(b, lo_lt, tile_start, split_raw);
        rocke_value_t* hi_lt = rocke_b_cmp_lt(b, split_lo, tile_end);
        return rocke_b_select(b, hi_lt, split_lo, tile_end);
    });
}

rocke_value_t* rocke_tiled_band_diagonal_tile_split(const rocke_tiled_band_t* self,
                                                    rocke_value_t* context_len,
                                                    rocke_value_t* qb_start_pos,
                                                    rocke_value_t* prefix_len,
                                                    int block_k,
                                                    rocke_value_t* tile_start,
                                                    rocke_value_t* tile_end,
                                                    bool top_left)
{
    rocke_ir_builder_t* b = self->b;
    return ckc::guard_builder(b, [&]() -> rocke_value_t* {
        if(self->window != nullptr)
        {
            ckc::raise_status(ROCKE_ERR_VALUE, "diagonal_tile_split needs a band without a window");
        }
        rocke_value_t* split_raw = nullptr;
        if(top_left || self->right_bound != 0)
        {
            rocke_value_t* kt_p = rocke_b_const_i32(b, block_k);
            rocke_value_t* full_by_prefix = rocke_b_div(b, prefix_len, kt_p);
            if(self->right_bound < 0)
            {
                split_raw = full_by_prefix;
            }
            else
            {
                rocke_value_t* cq = rocke_tiled_band_causal_limit(self, context_len, qb_start_pos);
                rocke_value_t* lim = rocke_tiled_band_upper_lim(self, cq);
                rocke_value_t* kt_b = rocke_b_const_i32(b, block_k);
                rocke_value_t* full_by_band = rocke_b_div(b, lim, kt_b);
                rocke_value_t* lt = rocke_b_cmp_lt(b, full_by_band, full_by_prefix);
                split_raw = rocke_b_select(b, lt, full_by_band, full_by_prefix);
            }
        }
        else
        {
            rocke_value_t* cq = rocke_tiled_band_causal_limit(self, context_len, qb_start_pos);
            rocke_value_t* kt = rocke_b_const_i32(b, block_k);
            split_raw = rocke_b_div(b, cq, kt);
        }
        rocke_value_t* lo_lt = rocke_b_cmp_lt(b, split_raw, tile_start);
        rocke_value_t* split = rocke_b_select(b, lo_lt, tile_start, split_raw);
        rocke_value_t* hi_lt = rocke_b_cmp_lt(b, tile_end, split);
        return rocke_b_select(b, hi_lt, tile_end, split);
    });
}

rocke_value_t* rocke_tiled_band_cell_dropped(const rocke_tiled_band_t* self,
                                             rocke_value_t* key,
                                             rocke_value_t* diag,
                                             rocke_value_t* seq_len)
{
    rocke_ir_builder_t* b = self->b;
    rocke_value_t* dropped = nullptr;
    if(self->right_bound < 0)
    {
        dropped = rocke_b_cmp_ge(b, key, seq_len);
    }
    else
    {
        rocke_value_t* lim = rocke_tiled_band_upper_lim(self, diag);
        rocke_value_t* past_diag = rocke_b_cmp_gt(b, key, lim);
        rocke_value_t* past_end = rocke_b_cmp_ge(b, key, seq_len);
        dropped = rocke_b_lor(b, past_diag, past_end);
    }
    if(self->window != nullptr)
    {
        rocke_value_t* dist = rocke_b_sub(b, diag, key);
        rocke_value_t* out = rocke_b_cmp_ge(b, dist, self->window);
        dropped = rocke_b_lor(b, dropped, out);
    }
    return dropped;
}

rocke_value_t* rocke_tiled_band_keyless_row(const rocke_tiled_band_t* self,
                                            rocke_value_t* context_len,
                                            rocke_value_t* qpos,
                                            rocke_value_t* seq_len,
                                            bool top_left)
{
    rocke_ir_builder_t* b = self->b;
    return ckc::guard_builder(b, [&]() -> rocke_value_t* {
        if(self->right_bound < 0)
        {
            ckc::raise_status(ROCKE_ERR_VALUE,
                              "keyless_row needs a right bound (right_bound >= 0)");
        }
        if(top_left && self->window != nullptr)
        {
            rocke_value_t* diag = rocke_tiled_band_causal_limit(self, context_len, qpos);
            rocke_value_t* first = rocke_b_sub(b, diag, self->window);
            rocke_value_t* one = rocke_b_const_i32(b, 1);
            rocke_value_t* last_key = rocke_b_sub(b, seq_len, one);
            return rocke_b_cmp_ge(b, first, last_key);
        }
        rocke_value_t* diag = rocke_tiled_band_causal_limit(self, context_len, qpos);
        rocke_value_t* last = rocke_tiled_band_upper_lim(self, diag);
        rocke_value_t* zero = rocke_b_const_i32(b, 0);
        return rocke_b_cmp_lt(b, last, zero);
    });
}

rocke_value_t* rocke_tiled_band_diagonal_tile_end(const rocke_tiled_band_t* self,
                                                  rocke_value_t* context_len,
                                                  rocke_value_t* qbase,
                                                  int rows,
                                                  rocke_value_t* seq_len,
                                                  int block_k)
{
    rocke_ir_builder_t* b = self->b;
    rocke_value_t* diag_t = nullptr;
    if(self->right_bound >= 0)
    {
        rocke_value_t* cq = rocke_b_add(b, context_len, qbase);
        rocke_value_t* extra = rocke_b_const_i32(b, rows + self->right_bound + block_k - 1);
        rocke_value_t* up = rocke_b_add(b, cq, extra);
        rocke_value_t* kt = rocke_b_const_i32(b, block_k);
        diag_t = rocke_b_div(b, up, kt);
    }
    rocke_value_t* km1 = rocke_b_const_i32(b, block_k - 1);
    rocke_value_t* seq_up = rocke_b_add(b, seq_len, km1);
    rocke_value_t* kt_s = rocke_b_const_i32(b, block_k);
    rocke_value_t* seq_t = rocke_b_div(b, seq_up, kt_s);
    if(self->right_bound < 0)
    {
        return seq_t;
    }
    rocke_value_t* lt = rocke_b_cmp_lt(b, diag_t, seq_t);
    return rocke_b_select(b, lt, diag_t, seq_t);
}

rocke_value_t* rocke_tiled_band_window_tile_start(const rocke_tiled_band_t* self,
                                                  rocke_value_t* context_len,
                                                  rocke_value_t* qbase,
                                                  int block_k)
{
    rocke_ir_builder_t* b = self->b;
    if(self->window == nullptr)
    {
        return rocke_b_const_i32(b, 0);
    }
    rocke_value_t* cq = rocke_b_add(b, context_len, qbase);
    rocke_value_t* ks = rocke_b_sub(b, cq, self->window);
    rocke_value_t* zero_c = rocke_b_const_i32(b, 0);
    rocke_value_t* pos = rocke_b_cmp_gt(b, ks, zero_c);
    rocke_value_t* zero_v = rocke_b_const_i32(b, 0);
    rocke_value_t* ks_c = rocke_b_select(b, pos, ks, zero_v);
    rocke_value_t* kt = rocke_b_const_i32(b, block_k);
    return rocke_b_div(b, ks_c, kt);
}

static rocke_value_t*
    band_clamp(rocke_ir_builder_t* b, rocke_value_t* x, rocke_value_t* lo, rocke_value_t* hi)
{
    rocke_value_t* below = rocke_b_cmp_lt(b, x, lo);
    rocke_value_t* x_lo = rocke_b_select(b, below, lo, x);
    rocke_value_t* above = rocke_b_cmp_lt(b, hi, x_lo);
    return rocke_b_select(b, above, hi, x_lo);
}

rocke_status_t rocke_tiled_band_interior_tile_range(const rocke_tiled_band_t* self,
                                                    rocke_value_t* context_len,
                                                    rocke_value_t* qbase,
                                                    int rows,
                                                    rocke_value_t* seq_len,
                                                    int block_k,
                                                    rocke_value_t* tile_start,
                                                    rocke_value_t* tile_end,
                                                    rocke_value_t** out_a,
                                                    rocke_value_t** out_c)
{
    rocke_ir_builder_t* b = self->b;
    return ckc::guard_status(b, [&]() -> rocke_status_t {
        if(self->right_bound < 0)
        {
            ckc::raise_status(ROCKE_ERR_VALUE,
                              "interior_tile_range needs a right bound (right_bound >= 0)");
        }
        rocke_value_t* q_blk_lo = rocke_tiled_band_causal_limit(self, context_len, qbase);
        rocke_value_t* hi_base = rocke_tiled_band_causal_limit(self, context_len, qbase);
        rocke_value_t* rows_m1 = rocke_b_const_i32(b, rows - 1);
        rocke_value_t* q_blk_hi = rocke_b_add(b, hi_base, rows_m1);
        rocke_value_t* lim = rocke_tiled_band_upper_lim(self, q_blk_lo);
        rocke_value_t* km1 = rocke_b_const_i32(b, block_k - 1);
        rocke_value_t* cn = rocke_b_sub(b, lim, km1);
        rocke_value_t* zero_c = rocke_b_const_i32(b, 0);
        rocke_value_t* neg = rocke_b_cmp_lt(b, cn, zero_c);
        rocke_value_t* zero_v = rocke_b_const_i32(b, 0);
        rocke_value_t* kt = rocke_b_const_i32(b, block_k);
        rocke_value_t* cn_t = rocke_b_div(b, cn, kt);
        rocke_value_t* one = rocke_b_const_i32(b, 1);
        rocke_value_t* cn_t1 = rocke_b_add(b, cn_t, one);
        rocke_value_t* end_by_diag = rocke_b_select(b, neg, zero_v, cn_t1);
        rocke_value_t* kt_s = rocke_b_const_i32(b, block_k);
        rocke_value_t* end_by_seq = rocke_b_div(b, seq_len, kt_s);
        rocke_value_t* e_lt = rocke_b_cmp_lt(b, end_by_diag, end_by_seq);
        rocke_value_t* int_end = rocke_b_select(b, e_lt, end_by_diag, end_by_seq);
        rocke_value_t* int_start = tile_start;
        if(self->window != nullptr)
        {
            rocke_value_t* one_w = rocke_b_const_i32(b, 1);
            rocke_value_t* hi1 = rocke_b_add(b, q_blk_hi, one_w);
            rocke_value_t* sn = rocke_b_sub(b, hi1, self->window);
            rocke_value_t* km1_w = rocke_b_const_i32(b, block_k - 1);
            rocke_value_t* sn_up = rocke_b_add(b, sn, km1_w);
            rocke_value_t* kt_w = rocke_b_const_i32(b, block_k);
            rocke_value_t* cs = rocke_b_div(b, sn_up, kt_w);
            rocke_value_t* zero_w = rocke_b_const_i32(b, 0);
            rocke_value_t* sn_neg = rocke_b_cmp_lt(b, sn, zero_w);
            int_start = rocke_b_select(b, sn_neg, tile_start, cs);
        }
        rocke_value_t* a = band_clamp(b, int_start, tile_start, tile_end);
        *out_a = a;
        *out_c = band_clamp(b, int_end, a, tile_end);
        return ROCKE_OK;
    });
}

rocke_status_t rocke_dense_band_init(
    rocke_dense_band_t* self, rocke_ir_builder_t* b, bool causal, int right_bound, int window)
{
    return ckc::guard_status(b, [&]() -> rocke_status_t {
        char msg[ROCKE_ERR_MSG_CAP];
        if(right_bound < 0)
        {
            snprintf(msg, sizeof(msg), "right_bound must be >= 0 (got %d)", right_bound);
            ckc::raise_status(ROCKE_ERR_VALUE, msg);
        }
        if(right_bound > 0 && !causal)
        {
            ckc::raise_status(ROCKE_ERR_VALUE, "right_bound > 0 requires causal=True");
        }
        if(window < 0)
        {
            snprintf(msg, sizeof(msg), "window must be >= 0 (got %d)", window);
            ckc::raise_status(ROCKE_ERR_VALUE, msg);
        }
        self->b = b;
        self->causal = causal;
        self->right_bound = right_bound;
        self->window = window;
        return ROCKE_OK;
    });
}

rocke_value_t* rocke_dense_band_row_has_key(const rocke_dense_band_t* self,
                                            rocke_value_t* query_row,
                                            rocke_value_t* kv_length,
                                            int diagonal,
                                            rocke_value_t* diagonal_value)
{
    rocke_ir_builder_t* b = self->b;
    rocke_value_t* one = rocke_b_const_i32(b, 1);
    rocke_value_t* last_key = rocke_b_sub(b, kv_length, one);
    rocke_value_t* shifted_q = query_row;
    if(diagonal_value)
    {
        shifted_q = rocke_b_add(b, query_row, diagonal_value);
    }
    else if(diagonal)
    {
        rocke_value_t* diag = rocke_b_const_i32(b, diagonal);
        shifted_q = rocke_b_add(b, query_row, diag);
    }
    rocke_value_t* upper_q = shifted_q;
    if(self->right_bound)
    {
        rocke_value_t* rb = rocke_b_const_i32(b, self->right_bound);
        upper_q = rocke_b_add(b, shifted_q, rb);
    }
    rocke_value_t* upper = self->causal ? rocke_b_smin(b, last_key, upper_q) : last_key;
    rocke_value_t* lower;
    if(self->window)
    {
        rocke_value_t* zero = rocke_b_const_i32(b, 0);
        rocke_value_t* span = rocke_b_const_i32(b, self->window - 1);
        rocke_value_t* start = rocke_b_sub(b, shifted_q, span);
        lower = rocke_b_smax(b, zero, start);
    }
    else
    {
        lower = rocke_b_const_i32(b, 0);
    }
    return rocke_b_cmp_le(b, lower, upper);
}

bool rocke_dense_band_keyless_rows(const rocke_dense_band_t* self, int sq, int skv)
{
    return self->window > 0 && sq > skv + self->window - 1;
}

void rocke_dense_band_score_limits(const rocke_dense_band_t* self,
                                   rocke_value_t* qpos,
                                   bool lower,
                                   rocke_value_t** floor,
                                   rocke_value_t** upper)
{
    rocke_ir_builder_t* b = self->b;
    *floor = lower ? rocke_b_sub(b, qpos, rocke_b_const_i32(b, self->window)) : NULL;
    *upper = qpos;
    if(self->right_bound > 0)
    {
        *upper = rocke_b_add(b, qpos, rocke_b_const_i32(b, self->right_bound));
    }
}

void rocke_dense_band_lane_score_limits(const rocke_dense_band_t* self,
                                        rocke_value_t* qpos,
                                        rocke_value_t* row_offset,
                                        bool lower,
                                        bool upper,
                                        rocke_value_t** floor,
                                        rocke_value_t** up)
{
    rocke_ir_builder_t* b = self->b;
    *floor = NULL;
    *up = NULL;
    if(lower)
    {
        rocke_value_t* w = rocke_b_const_i32(b, self->window);
        rocke_value_t* lo = rocke_b_sub(b, qpos, w);
        *floor = rocke_b_sub(b, lo, row_offset);
    }
    if(upper && self->causal)
    {
        rocke_value_t* hi = qpos;
        if(self->right_bound)
        {
            rocke_value_t* rb = rocke_b_const_i32(b, self->right_bound);
            hi = rocke_b_add(b, qpos, rb);
        }
        *up = rocke_b_sub(b, hi, row_offset);
    }
}

rocke_value_t* rocke_dense_band_mask_score(const rocke_dense_band_t* self,
                                           rocke_value_t* score,
                                           rocke_value_t* key,
                                           rocke_value_t* upper,
                                           rocke_value_t* floor,
                                           rocke_value_t* fill,
                                           bool apply_upper)
{
    rocke_ir_builder_t* b = self->b;
    if(apply_upper && self->causal)
    {
        score = rocke_b_select(b, rocke_b_cmp_le(b, key, upper), score, fill);
    }
    if(floor != NULL)
    {
        score = rocke_b_select(b, rocke_b_cmp_gt(b, key, floor), score, fill);
    }
    return score;
}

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
