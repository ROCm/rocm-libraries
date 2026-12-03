// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/* Attention dropout internals. Mirrors library/kernels/common/_attention_dropout.py
 * (dropout on P) op for op and in the same order, so the
 * two engines emit byte-identical IR. Every builder call is its own statement:
 * C leaves the evaluation order of call arguments unspecified, and the order
 * the ops are created in decides their SSA names. Not a public ABI.
 *
 * Symbol map:
 *   DROPOUT_ROUND_FORMS / dropout_round_forms -> rocke_dropout_round_forms
 *   DropoutState            -> rocke_dropout_state_t
 *   _value_or_load          -> rocke_dropout_value_or_load
 *   declare_dropout_params  -> rocke_declare_dropout_params
 *   fold_dropout_scale      -> rocke_fold_dropout_scale (NULL state = form off)
 *   dropout_row_coords      -> rocke_dropout_row_coords
 *   dropout_query_counter   -> rocke_dropout_query_counter
 *   dropout_tile_counter    -> rocke_dropout_tile_counter
 *   _run_counter            -> rocke_dropout_run_counter
 *   dropout_keep_run        -> rocke_dropout_keep_run
 *   apply_dropout_tile      -> rocke_apply_dropout_tile (in place)
 *   DROPOUT_MASK_DTYPE      -> ROCKE_DROPOUT_MASK_DTYPE
 *   DropoutMaskState        -> rocke_dropout_mask_state_t
 *   declare_dropout_mask_params -> rocke_declare_dropout_mask_params
 *   dropout_mask_row_offset / dropout_mask_row -> rocke_dropout_mask_row
 *   load_dropout_mask_tile  -> rocke_load_dropout_mask_tile
 *   load_dropout_mask_slots -> rocke_load_dropout_mask_slots
 *   dropout_mask_mul        -> rocke_dropout_mask_mul
 *   apply_dropout_mask_tile -> rocke_apply_dropout_mask_tile (in place)
 *   tiled_dropout_counters  -> rocke_tiled_dropout_counters
 *   tiled_dropout_mask_rows -> rocke_tiled_dropout_mask_rows
 *   apply_tiled_dropout     -> rocke_apply_tiled_dropout (in place; NULL state = form off)
 *   dropout_select_vec      -> rocke_dropout_select_vec
 * The tiled 2D twins keep pv_a_operand_row / pv_a_operand_key and the keep
 * flags (pv_a_keep_flags) inline: their arrays differ per arch.
 * dense_dropout_hook is not ported (the gfx950 dense builders inline it).
 * A Python slot_key callable is a rocke_dropout_slot_key_t (function + user
 * pointer); it emits IR on every call, as the Python closures do.
 * Not ported: _seed_or_offset, dropout_launch_args and its mask form
 * (host-side launch packing, no C caller), dropout_signature and
 * dropout_mask_signature (the gfx950 dense host spec mirror,
 * instances/gfx950/attention_dense_spec.cpp, restates both param lists by hand
 * and must change with DROPOUT_PARAMS / DROPOUT_MASK_PARAMS). */
#ifndef ROCKE_INSTANCE_ATTENTION_DROPOUT_INTERNAL_H
#define ROCKE_INSTANCE_ATTENTION_DROPOUT_INTERNAL_H

#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#include "rocke/helper_rocke.helpers.attention_dropout.h"
#include "rocke/helper_rocke.helpers.rng.h"
#include "rocke/ir.h"
#include "rocke/ir_internal.h"

/* KEYS_PER_CALL: the four words of one Philox call serve four consecutive keys. */
#define ROCKE_DROPOUT_KEYS_PER_CALL 4

/* DROPOUT_ROUND_FORMS: the Philox round forms (xor3, mad64) of the dropout
 * kernels per arch; false for an arch without dropout kernels. */
static inline bool rocke_dropout_round_forms(const char* arch, bool* xor3, bool* mad64)
{
    if(arch == NULL)
        return false;
    if(strcmp(arch, "gfx942") == 0)
    {
        *xor3 = false;
        *mad64 = false;
        return true;
    }
    if(strcmp(arch, "gfx950") == 0)
    {
        *xor3 = true;
        *mad64 = true;
        return true;
    }
    return false;
}

/* DropoutState: what a body reads once per CTA. */
typedef struct rocke_dropout_state
{
    rocke_value_t* seed_lo;
    rocke_value_t* seed_hi;
    rocke_value_t* offset_lo;
    rocke_value_t* offset_hi;
    rocke_value_t* threshold;
    rocke_value_t* scale;
    bool xor3;
    bool mad64;
    rocke_value_t* max_seqlen_q;
    rocke_value_t* max_seqlen_k;
} rocke_dropout_state_t;

/* slot_key(slot): the key a slot holds within its sub-tile. */
typedef struct rocke_dropout_slot_key
{
    rocke_value_t* (*fn)(void* user, int slot);
    void* user;
} rocke_dropout_slot_key_t;

/* _value_or_load: the load sits behind the null check. */
static inline rocke_value_t* rocke_dropout_value_or_load_typed(rocke_ir_builder_t* b,
                                                               rocke_value_t* ptr,
                                                               rocke_value_t* value,
                                                               const rocke_type_t* ty,
                                                               int align)
{
    rocke_value_t* addr = rocke_b_global_ptr_to_i64(b, ptr);
    rocke_value_t* null64 = rocke_b_const_i64(b, 0);
    rocke_value_t* from_memory = rocke_b_cmp_ne(b, addr, null64);
    const rocke_type_t* result_types[1] = {ty};
    rocke_if_else_t branch = rocke_b_scf_if_else_results(b, from_memory, result_types, 1);
    if(branch.op == NULL || branch.then_region == NULL || branch.else_region == NULL)
        return NULL;
    rocke_b_region_enter(b, branch.then_region);
    rocke_value_t* idx0 = rocke_b_const_i32(b, 0);
    rocke_value_t* loaded = rocke_b_global_load(b, ptr, idx0, ty, align);
    rocke_b_scf_yield(b, &loaded, 1);
    rocke_b_region_leave(b);
    rocke_b_region_enter(b, branch.else_region);
    rocke_b_scf_yield(b, &value, 1);
    rocke_b_region_leave(b);
    return branch.op->results[0];
}

static inline rocke_value_t*
    rocke_dropout_value_or_load(rocke_ir_builder_t* b, rocke_value_t* ptr, rocke_value_t* value)
{
    return rocke_dropout_value_or_load_typed(b, ptr, value, rocke_i64(), 8);
}

/* declare_dropout_params: the params of DROPOUT_PARAMS in ABI order, then seed
 * and offset resolved and split into SGPR words, then (extents) the params of
 * DROPOUT_EXTENT_PARAMS; arch picks the Philox round forms (a builder error for
 * an arch without them). */
static inline void rocke_declare_dropout_params(rocke_ir_builder_t* b,
                                                const char* arch,
                                                bool extents,
                                                rocke_dropout_state_t* st)
{
    bool xor3 = false;
    bool mad64 = false;
    if(!rocke_dropout_round_forms(arch, &xor3, &mad64))
    {
        char reason[128];
        snprintf(reason,
                 sizeof(reason),
                 "attention dropout: arch must be one of gfx942, gfx950, got '%s'",
                 arch ? arch : "None");
        rocke_i_set_err_msg(b, ROCKE_ERR_VALUE, reason);
        memset(st, 0, sizeof(*st));
        return;
    }
    rocke_param_opts_t o;
    memset(&o, 0, sizeof(o));
    o.noalias = true;
    o.noalias_set = true;
    o.readonly = true;
    o.readonly_set = true;
    o.align = 8;
    o.align_set = true;
    const rocke_type_t* ptr_i64 = rocke_ptr_type(b, rocke_i64(), "global");
    rocke_value_t* seed_ptr = rocke_b_param(b, "dropout_seed_ptr", ptr_i64, &o);
    rocke_value_t* offset_ptr = rocke_b_param(b, "dropout_offset_ptr", ptr_i64, &o);
    rocke_value_t* seed_val = rocke_b_param(b, "dropout_seed", rocke_i64(), NULL);
    rocke_value_t* offset_val = rocke_b_param(b, "dropout_offset", rocke_i64(), NULL);
    rocke_value_t* threshold = rocke_b_param(b, "dropout_threshold", rocke_i32(), NULL);
    rocke_value_t* scale = rocke_b_param(b, "dropout_scale", rocke_f32(), NULL);
    rocke_value_t* seed = rocke_dropout_value_or_load(b, seed_ptr, seed_val);
    rocke_value_t* offset = rocke_dropout_value_or_load(b, offset_ptr, offset_val);
    rocke_value_t* shift = rocke_b_const_i64(b, 32);
    rocke_value_t* t;
    t = rocke_b_trunc(b, seed, rocke_i32());
    st->seed_lo = rocke_b_to_sgpr_u32(b, t);
    t = rocke_b_lshr(b, seed, shift);
    t = rocke_b_trunc(b, t, rocke_i32());
    st->seed_hi = rocke_b_to_sgpr_u32(b, t);
    t = rocke_b_trunc(b, offset, rocke_i32());
    st->offset_lo = rocke_b_to_sgpr_u32(b, t);
    t = rocke_b_lshr(b, offset, shift);
    t = rocke_b_trunc(b, t, rocke_i32());
    st->offset_hi = rocke_b_to_sgpr_u32(b, t);
    st->max_seqlen_q = NULL;
    st->max_seqlen_k = NULL;
    if(extents)
    {
        st->max_seqlen_q = rocke_b_param(b, "dropout_max_seqlen_q", rocke_i32(), NULL);
        st->max_seqlen_k = rocke_b_param(b, "dropout_max_seqlen_k", rocke_i32(), NULL);
    }
    st->threshold = threshold;
    st->scale = scale;
    st->xor3 = xor3;
    st->mad64 = mad64;
}

/* dropout_row_coords: head and query of a tiled 2D row (rows pack the nqk
 * query heads of one KV head per query position). */
static inline void rocke_dropout_row_coords(rocke_ir_builder_t* b,
                                            rocke_value_t* row,
                                            int nqk,
                                            rocke_value_t* kv_head_idx,
                                            rocke_value_t* qb_start_pos,
                                            rocke_value_t** head,
                                            rocke_value_t** query)
{
    rocke_value_t* n = rocke_b_const_i32(b, nqk);
    rocke_value_t* head_base = rocke_b_mul(b, kv_head_idx, n);
    n = rocke_b_const_i32(b, nqk);
    rocke_value_t* head_in = rocke_b_mod(b, row, n);
    *head = rocke_b_add(b, head_base, head_in);
    n = rocke_b_const_i32(b, nqk);
    rocke_value_t* q_in = rocke_b_div(b, row, n);
    *query = rocke_b_add(b, qb_start_pos, q_in);
}

/* dropout_query_counter: counter words of key 0 of row (batch, head, query),
 * row = (batch * num_heads + head) * seqlen_q + query, widened to i64 for the
 * multiply by seqlen_q (varlen batches outgrow i32 there). */
static inline void rocke_dropout_query_counter(rocke_ir_builder_t* b,
                                               const rocke_dropout_state_t* st,
                                               rocke_value_t* batch,
                                               rocke_value_t* head,
                                               rocke_value_t* query,
                                               rocke_value_t* num_heads,
                                               rocke_value_t* seqlen_q,
                                               rocke_value_t* seqlen_kv,
                                               rocke_value_t* ctr[2])
{
    rocke_value_t* bh = rocke_b_mul(b, batch, num_heads);
    bh = rocke_b_add(b, bh, head);
    rocke_value_t* bh64 = rocke_b_zext(b, bh, rocke_i64());
    rocke_value_t* sq64 = rocke_b_zext(b, seqlen_q, rocke_i64());
    rocke_value_t* r = rocke_b_mul(b, bh64, sq64);
    rocke_value_t* query64 = rocke_b_zext(b, query, rocke_i64());
    r = rocke_b_add(b, r, query64);
    rocke_b_dropout_row_counter(b, st->offset_lo, st->offset_hi, r, seqlen_kv, &ctr[0], &ctr[1]);
}

/* dropout_tile_counter: counter of this lane's slot 0 in the KV tile starting
 * at key tile_key0. */
static inline void rocke_dropout_tile_counter(rocke_ir_builder_t* b,
                                              rocke_value_t* const row_ctr[2],
                                              rocke_value_t* tile_key0,
                                              rocke_dropout_slot_key_t slot_key,
                                              rocke_value_t* out[2])
{
    rocke_value_t* key0 = slot_key.fn(slot_key.user, 0);
    rocke_value_t* key = rocke_b_add(b, tile_key0, key0);
    rocke_value_t* two = rocke_b_const_i32(b, 2);
    rocke_value_t* k4 = rocke_b_lshr(b, key, two);
    rocke_b_philox_counter_add(b, row_ctr[0], row_ctr[1], k4, &out[0], &out[1]);
}

/* _run_counter: counter of the call of run (nsub, g). */
static inline void rocke_dropout_run_counter(rocke_ir_builder_t* b,
                                             rocke_value_t* const tile_ctr[2],
                                             int nsub,
                                             int g,
                                             rocke_dropout_slot_key_t slot_key,
                                             int sub_keys,
                                             rocke_value_t* out[2])
{
    if(nsub == 0 && g == 0)
    {
        out[0] = tile_ctr[0];
        out[1] = tile_ctr[1];
        return;
    }
    rocke_value_t* sub0 = rocke_b_const_i32(b, (int64_t)nsub * sub_keys);
    rocke_value_t* key_g = slot_key.fn(slot_key.user, ROCKE_DROPOUT_KEYS_PER_CALL * g);
    rocke_value_t* key_0 = slot_key.fn(slot_key.user, 0);
    rocke_value_t* in_sub = rocke_b_sub(b, key_g, key_0);
    rocke_value_t* dist = rocke_b_add(b, sub0, in_sub);
    rocke_value_t* two = rocke_b_const_i32(b, 2);
    rocke_value_t* k4 = rocke_b_lshr(b, dist, two);
    rocke_b_philox_counter_add(b, tile_ctr[0], tile_ctr[1], k4, &out[0], &out[1]);
}

/* dropout_keep_run: keep predicates of slots 4g .. 4g + 3 of sub-tile nsub. */
static inline void rocke_dropout_keep_run(rocke_ir_builder_t* b,
                                          const rocke_dropout_state_t* st,
                                          rocke_value_t* const tile_ctr[2],
                                          int nsub,
                                          int g,
                                          rocke_dropout_slot_key_t slot_key,
                                          int sub_keys,
                                          rocke_value_t* keep[4])
{
    rocke_value_t* ctr[2];
    rocke_value_t* words[4];
    rocke_dropout_run_counter(b, tile_ctr, nsub, g, slot_key, sub_keys, ctr);
    rocke_b_dropout_words(b, st->seed_lo, st->seed_hi, ctr[0], ctr[1], st->xor3, st->mad64, words);
    for(int w = 0; w < 4; ++w)
        keep[w] = rocke_b_dropout_keep(b, words[w], st->threshold);
}

/* apply_dropout_tile: zero the dropped entries of one KV tile's P, in place.
 * p is flat [nsub * slots_per_sub + slot]; the scale stays out (folded into
 * 1 / l). */
static inline void rocke_apply_dropout_tile(rocke_ir_builder_t* b,
                                            const rocke_dropout_state_t* st,
                                            rocke_value_t* const row_ctr[2],
                                            rocke_value_t** p,
                                            int nsubs,
                                            int slots_per_sub,
                                            rocke_value_t* tile_key0,
                                            rocke_dropout_slot_key_t slot_key,
                                            int sub_keys)
{
    rocke_value_t* zero = rocke_b_const_f32(b, 0.0);
    rocke_value_t* tile_ctr[2];
    rocke_dropout_tile_counter(b, row_ctr, tile_key0, slot_key, tile_ctr);
    for(int nsub = 0; nsub < nsubs; ++nsub)
    {
        rocke_value_t** sub = p + nsub * slots_per_sub;
        for(int g = 0; g < slots_per_sub / ROCKE_DROPOUT_KEYS_PER_CALL; ++g)
        {
            rocke_value_t* keep[4];
            rocke_dropout_keep_run(b, st, tile_ctr, nsub, g, slot_key, sub_keys, keep);
            for(int w = 0; w < 4; ++w)
            {
                int slot = g * ROCKE_DROPOUT_KEYS_PER_CALL + w;
                sub[slot] = rocke_b_select(b, keep[w], sub[slot], zero);
            }
        }
    }
}

/* ----- Explicit mask ------------------------------------------------------ */

/* DROPOUT_MASK_DTYPE: the mask's element type; loads, alignment and byte
 * offsets derive from it. The scale stays f32. */
#define ROCKE_DROPOUT_MASK_DTYPE "fp32"
/* Most values one tile helper yields (nsub * slots). */
#define ROCKE_DROPOUT_MASK_MAX_VALS 256

static inline const rocke_type_t* rocke_dropout_mask_type(void)
{
    return rocke_dtype_to_ir_type(ROCKE_DROPOUT_MASK_DTYPE);
}

static inline int rocke_dropout_mask_bytes(void)
{
    return rocke_i_type_bytes(rocke_dropout_mask_type());
}

/* DropoutMaskState: the explicit-mask state a body reads once per CTA. */
typedef struct rocke_dropout_mask_state
{
    rocke_value_t* mask;
    rocke_value_t* stride_b;
    rocke_value_t* stride_h;
    rocke_value_t* stride_q;
    rocke_value_t* scale;
} rocke_dropout_mask_state_t;

/* fold_dropout_scale: x times the scale of the active form (at most one state
 * not NULL); the epilogue folds it into 1 / l, so the LSE keeps the pre-dropout l. */
static inline rocke_value_t* rocke_fold_dropout_scale(rocke_ir_builder_t* b,
                                                      rocke_value_t* x,
                                                      const rocke_dropout_state_t* drop,
                                                      const rocke_dropout_mask_state_t* dmask)
{
    rocke_value_t* scale = drop != NULL ? drop->scale : (dmask != NULL ? dmask->scale : NULL);
    return scale != NULL ? rocke_b_fmul(b, x, scale) : x;
}

/* declare_dropout_mask_params: the params of DROPOUT_MASK_PARAMS in ABI order,
 * then the scale resolved (by value or from device memory). */
static inline void rocke_declare_dropout_mask_params(rocke_ir_builder_t* b,
                                                     rocke_dropout_mask_state_t* st)
{
    const rocke_type_t* mask_ty = rocke_dropout_mask_type();
    rocke_param_opts_t o;
    memset(&o, 0, sizeof(o));
    o.noalias = true;
    o.noalias_set = true;
    o.readonly = true;
    o.readonly_set = true;
    o.align = rocke_dropout_mask_bytes();
    o.align_set = true;
    st->mask = rocke_b_param(b, "dropout_mask", rocke_ptr_type(b, mask_ty, "global"), &o);
    st->stride_b = rocke_b_param(b, "dropout_mask_stride_b", rocke_i64(), NULL);
    st->stride_h = rocke_b_param(b, "dropout_mask_stride_h", rocke_i64(), NULL);
    st->stride_q = rocke_b_param(b, "dropout_mask_stride_q", rocke_i64(), NULL);
    o.align = 4;
    rocke_value_t* scale_ptr
        = rocke_b_param(b, "dropout_scale_ptr", rocke_ptr_type(b, rocke_f32(), "global"), &o);
    rocke_value_t* scale_val = rocke_b_param(b, "dropout_scale", rocke_f32(), NULL);
    st->scale = rocke_dropout_value_or_load_typed(b, scale_ptr, scale_val, rocke_f32(), 4);
}

/* dropout_mask_row_offset + dropout_mask_row: pointer to key 0 of mask row
 * (batch, head, query), the query clamped to seqlen_q - 1. */
static inline rocke_value_t* rocke_dropout_mask_row(rocke_ir_builder_t* b,
                                                    const rocke_dropout_mask_state_t* st,
                                                    rocke_value_t* batch,
                                                    rocke_value_t* head,
                                                    rocke_value_t* query,
                                                    rocke_value_t* seqlen_q)
{
    rocke_value_t* one = rocke_b_const_i32(b, 1);
    rocke_value_t* last = rocke_b_sub(b, seqlen_q, one);
    query = rocke_b_smin(b, query, last);
    rocke_value_t* t = rocke_b_zext(b, batch, rocke_i64());
    rocke_value_t* off = rocke_b_mul(b, t, st->stride_b);
    t = rocke_b_zext(b, head, rocke_i64());
    t = rocke_b_mul(b, t, st->stride_h);
    off = rocke_b_add(b, off, t);
    t = rocke_b_zext(b, query, rocke_i64());
    t = rocke_b_mul(b, t, st->stride_q);
    off = rocke_b_add(b, off, t);
    rocke_value_t* bytes = rocke_b_const_i64(b, rocke_dropout_mask_bytes());
    rocke_value_t* byte_off = rocke_b_mul(b, off, bytes);
    return rocke_b_global_ptr_add(b, st->mask, byte_off);
}

/* load_dropout_mask_tile: one KV tile's mask values as f32, out[nsub * slots +
 * slot]: a tile inside seqlen_kv takes one vector load per four-key run, the
 * tile crossing it loads key by key, past it 0. False (and the builder's
 * sticky error) when the tile has more values than the helper holds. */
static inline bool rocke_load_dropout_mask_tile(rocke_ir_builder_t* b,
                                                rocke_value_t* row,
                                                int nsub,
                                                int slots,
                                                rocke_value_t* tile_key0,
                                                rocke_dropout_slot_key_t slot_key,
                                                int sub_keys,
                                                rocke_value_t* seqlen_kv,
                                                rocke_value_t** out)
{
    const int runs = slots / ROCKE_DROPOUT_KEYS_PER_CALL;
    const int count = nsub * slots;
    if(count > ROCKE_DROPOUT_MASK_MAX_VALS)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "dropout mask tile of %d values is too large", count);
        return false;
    }
    const rocke_type_t* mask_ty = rocke_dropout_mask_type();
    const int mask_bytes = rocke_dropout_mask_bytes();
    rocke_value_t* run_keys[ROCKE_DROPOUT_MASK_MAX_VALS / ROCKE_DROPOUT_KEYS_PER_CALL];
    for(int n = 0; n < nsub; ++n)
        for(int g = 0; g < runs; ++g)
        {
            rocke_value_t* c = rocke_b_const_i32(b, (int64_t)n * sub_keys);
            rocke_value_t* sub0 = rocke_b_add(b, tile_key0, c);
            rocke_value_t* k = slot_key.fn(slot_key.user, ROCKE_DROPOUT_KEYS_PER_CALL * g);
            run_keys[n * runs + g] = rocke_b_add(b, sub0, k);
        }
    rocke_value_t* tile_keys = rocke_b_const_i32(b, (int64_t)nsub * sub_keys);
    rocke_value_t* tile_end = rocke_b_add(b, tile_key0, tile_keys);
    rocke_value_t* inside = rocke_b_cmp_le(b, tile_end, seqlen_kv);
    const rocke_type_t* types[ROCKE_DROPOUT_MASK_MAX_VALS];
    for(int i = 0; i < count; ++i)
        types[i] = rocke_f32();
    rocke_if_else_t branch = rocke_b_scf_if_else_results(b, inside, types, count);
    if(branch.op == NULL || branch.then_region == NULL || branch.else_region == NULL)
        return false;
    rocke_value_t* vals[ROCKE_DROPOUT_MASK_MAX_VALS];
    rocke_b_region_enter(b, branch.then_region);
    for(int r = 0; r < nsub * runs; ++r)
    {
        rocke_value_t* run = rocke_b_global_load_vN(
            b, row, run_keys[r], mask_ty, ROCKE_DROPOUT_KEYS_PER_CALL, mask_bytes);
        for(int w = 0; w < ROCKE_DROPOUT_KEYS_PER_CALL; ++w)
        {
            rocke_value_t* e = rocke_b_vec_extract(b, run, w);
            vals[r * ROCKE_DROPOUT_KEYS_PER_CALL + w] = rocke_b_cast_to_f32(b, e);
        }
    }
    rocke_b_scf_yield(b, vals, count);
    rocke_b_region_leave(b);
    rocke_b_region_enter(b, branch.else_region);
    rocke_value_t* zero = rocke_b_const_f32(b, 0.0);
    rocke_value_t* key_zero = rocke_b_const_i32(b, 0);
    for(int r = 0; r < nsub * runs; ++r)
        for(int w = 0; w < ROCKE_DROPOUT_KEYS_PER_CALL; ++w)
        {
            rocke_value_t* cw = rocke_b_const_i32(b, w);
            rocke_value_t* key = rocke_b_add(b, run_keys[r], cw);
            rocke_value_t* inside_key = rocke_b_cmp_lt(b, key, seqlen_kv);
            rocke_value_t* safe = rocke_b_select(b, inside_key, key, key_zero);
            rocke_value_t* m = rocke_b_global_load(b, row, safe, mask_ty, mask_bytes);
            rocke_value_t* mf = rocke_b_cast_to_f32(b, m);
            vals[r * ROCKE_DROPOUT_KEYS_PER_CALL + w] = rocke_b_select(b, inside_key, mf, zero);
        }
    rocke_b_scf_yield(b, vals, count);
    rocke_b_region_leave(b);
    for(int i = 0; i < count; ++i)
        out[i] = branch.op->results[i];
    return true;
}

/* load_dropout_mask_slots: one KV tile's mask values as f32 for a layout whose
 * slots hold one key of different rows, out[n * num_rows + s]: slot s of
 * sub-tile n is key tile_key0 + n * sub_keys + lane_key of rows[s]. Each slot
 * is one load; the tile guard is rocke_load_dropout_mask_tile's. */
static inline bool rocke_load_dropout_mask_slots(rocke_ir_builder_t* b,
                                                 rocke_value_t* const* rows,
                                                 int num_rows,
                                                 int nsub,
                                                 rocke_value_t* tile_key0,
                                                 rocke_value_t* lane_key,
                                                 int sub_keys,
                                                 rocke_value_t* seqlen_kv,
                                                 rocke_value_t** out)
{
    const int count = nsub * num_rows;
    if(count > ROCKE_DROPOUT_MASK_MAX_VALS)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "dropout mask tile of %d values is too large", count);
        return false;
    }
    const rocke_type_t* mask_ty = rocke_dropout_mask_type();
    const int mask_bytes = rocke_dropout_mask_bytes();
    rocke_value_t* keys[ROCKE_DROPOUT_MASK_MAX_VALS];
    for(int n = 0; n < nsub; ++n)
    {
        rocke_value_t* c = rocke_b_const_i32(b, (int64_t)n * sub_keys);
        rocke_value_t* sub0 = rocke_b_add(b, tile_key0, c);
        keys[n] = rocke_b_add(b, sub0, lane_key);
    }
    rocke_value_t* tile_keys = rocke_b_const_i32(b, (int64_t)nsub * sub_keys);
    rocke_value_t* tile_end = rocke_b_add(b, tile_key0, tile_keys);
    rocke_value_t* inside = rocke_b_cmp_le(b, tile_end, seqlen_kv);
    const rocke_type_t* types[ROCKE_DROPOUT_MASK_MAX_VALS];
    for(int i = 0; i < count; ++i)
        types[i] = rocke_f32();
    rocke_if_else_t branch = rocke_b_scf_if_else_results(b, inside, types, count);
    if(branch.op == NULL || branch.then_region == NULL || branch.else_region == NULL)
        return false;
    rocke_value_t* vals[ROCKE_DROPOUT_MASK_MAX_VALS];
    rocke_b_region_enter(b, branch.then_region);
    for(int n = 0; n < nsub; ++n)
        for(int s = 0; s < num_rows; ++s)
        {
            rocke_value_t* m = rocke_b_global_load(b, rows[s], keys[n], mask_ty, mask_bytes);
            vals[n * num_rows + s] = rocke_b_cast_to_f32(b, m);
        }
    rocke_b_scf_yield(b, vals, count);
    rocke_b_region_leave(b);
    rocke_b_region_enter(b, branch.else_region);
    rocke_value_t* zero = rocke_b_const_f32(b, 0.0);
    rocke_value_t* key_zero = rocke_b_const_i32(b, 0);
    for(int n = 0; n < nsub; ++n)
    {
        rocke_value_t* inside_key = rocke_b_cmp_lt(b, keys[n], seqlen_kv);
        rocke_value_t* safe = rocke_b_select(b, inside_key, keys[n], key_zero);
        for(int s = 0; s < num_rows; ++s)
        {
            rocke_value_t* m = rocke_b_global_load(b, rows[s], safe, mask_ty, mask_bytes);
            rocke_value_t* mf = rocke_b_cast_to_f32(b, m);
            vals[n * num_rows + s] = rocke_b_select(b, inside_key, mf, zero);
        }
    }
    rocke_b_scf_yield(b, vals, count);
    rocke_b_region_leave(b);
    for(int i = 0; i < count; ++i)
        out[i] = branch.op->results[i];
    return true;
}

/* dropout_mask_mul: every kernel's one product of P and its mask value. */
static inline rocke_value_t*
    rocke_dropout_mask_mul(rocke_ir_builder_t* b, rocke_value_t* p, rocke_value_t* m)
{
    return rocke_b_fmul(b, p, m);
}

/* apply_dropout_mask_tile: multiply one KV tile's P by the mask, in place. p
 * is flat [nsub * slots_per_sub + slot]; the scale stays out (folded into
 * 1 / l). */
static inline void rocke_apply_dropout_mask_tile(rocke_ir_builder_t* b,
                                                 rocke_value_t* row,
                                                 rocke_value_t** p,
                                                 int nsubs,
                                                 int slots_per_sub,
                                                 rocke_value_t* tile_key0,
                                                 rocke_dropout_slot_key_t slot_key,
                                                 int sub_keys,
                                                 rocke_value_t* seqlen_kv)
{
    rocke_value_t* m[ROCKE_DROPOUT_MASK_MAX_VALS];
    if(!rocke_load_dropout_mask_tile(
           b, row, nsubs, slots_per_sub, tile_key0, slot_key, sub_keys, seqlen_kv, m))
        return;
    for(int i = 0; i < nsubs * slots_per_sub; ++i)
        p[i] = rocke_dropout_mask_mul(b, p[i], m[i]);
}

/* ----- Body blocks shared by several kernels ------------------------------ */

/* tiled_dropout_counters: row counters of a tiled 2D body, once per CTA, one
 * per in-warp row (the arch's lane map), against the declared extents. */
static inline void rocke_tiled_dropout_counters(rocke_ir_builder_t* b,
                                                const rocke_dropout_state_t* st,
                                                rocke_value_t* const* in_warp_rows,
                                                int n_rows,
                                                rocke_value_t* wave_row_base,
                                                int nqk,
                                                rocke_value_t* kv_head_idx,
                                                rocke_value_t* qb_start_pos,
                                                rocke_value_t* batch,
                                                rocke_value_t* num_heads,
                                                rocke_value_t* (*rows)[2])
{
    for(int i = 0; i < n_rows; ++i)
    {
        rocke_value_t* row = rocke_b_add(b, wave_row_base, in_warp_rows[i]);
        rocke_value_t* head;
        rocke_value_t* query;
        rocke_dropout_row_coords(b, row, nqk, kv_head_idx, qb_start_pos, &head, &query);
        rocke_dropout_query_counter(
            b, st, batch, head, query, num_heads, st->max_seqlen_q, st->max_seqlen_k, rows[i]);
    }
}

/* tiled_dropout_mask_rows: mask row pointers of a tiled 2D body, as
 * rocke_tiled_dropout_counters; the sequence's query length bounds the query. */
static inline void rocke_tiled_dropout_mask_rows(rocke_ir_builder_t* b,
                                                 const rocke_dropout_mask_state_t* st,
                                                 rocke_value_t* const* in_warp_rows,
                                                 int n_rows,
                                                 rocke_value_t* wave_row_base,
                                                 int nqk,
                                                 rocke_value_t* kv_head_idx,
                                                 rocke_value_t* qb_start_pos,
                                                 rocke_value_t* batch,
                                                 rocke_value_t* seqlen_q,
                                                 rocke_value_t** rows)
{
    for(int i = 0; i < n_rows; ++i)
    {
        rocke_value_t* row = rocke_b_add(b, wave_row_base, in_warp_rows[i]);
        rocke_value_t* head;
        rocke_value_t* query;
        rocke_dropout_row_coords(b, row, nqk, kv_head_idx, qb_start_pos, &head, &query);
        rows[i] = rocke_dropout_mask_row(b, st, batch, head, query, seqlen_q);
    }
}

/* apply_tiled_dropout: the active form on the P tiles of a body with one row
 * per lane, in place; tile i starts at key tile_keys[i]. */
static inline void rocke_apply_tiled_dropout(rocke_ir_builder_t* b,
                                             const rocke_dropout_state_t* drop,
                                             const rocke_dropout_mask_state_t* dmask,
                                             rocke_value_t* const drop_row[2],
                                             rocke_value_t* dmask_row,
                                             rocke_value_t** const* tiles,
                                             rocke_value_t* const* tile_keys,
                                             int n_tiles,
                                             int nsubs,
                                             int slots_per_sub,
                                             rocke_dropout_slot_key_t slot_key,
                                             int sub_keys,
                                             rocke_value_t* seqlen_kv)
{
    if(drop != NULL)
        for(int t = 0; t < n_tiles; ++t)
            rocke_apply_dropout_tile(b,
                                     drop,
                                     drop_row,
                                     tiles[t],
                                     nsubs,
                                     slots_per_sub,
                                     tile_keys[t],
                                     slot_key,
                                     sub_keys);
    if(dmask != NULL)
        for(int t = 0; t < n_tiles; ++t)
            rocke_apply_dropout_mask_tile(b,
                                          dmask_row,
                                          tiles[t],
                                          nsubs,
                                          slots_per_sub,
                                          tile_keys[t],
                                          slot_key,
                                          sub_keys,
                                          seqlen_kv);
}

/* dropout_select_vec: vec with the elements whose keep flag is false zeroed. */
static inline rocke_value_t* rocke_dropout_select_vec(rocke_ir_builder_t* b,
                                                      rocke_value_t* vec,
                                                      rocke_value_t* const* keep,
                                                      int n,
                                                      const rocke_type_t* dtype)
{
    rocke_value_t* zero_f32 = rocke_b_const_f32(b, 0.0);
    rocke_value_t* zero = rocke_b_cast_f32_to(b, zero_f32, dtype);
    rocke_value_t* comps[8];
    if(n > 8)
        return NULL;
    for(int e = 0; e < n; ++e)
    {
        rocke_value_t* elem = rocke_b_vec_extract(b, vec, e);
        comps[e] = rocke_b_select(b, keep[e], elem, zero);
    }
    return rocke_b_vec_pack(b, comps, n, dtype);
}

#endif /* ROCKE_INSTANCE_ATTENTION_DROPOUT_INTERNAL_H */
