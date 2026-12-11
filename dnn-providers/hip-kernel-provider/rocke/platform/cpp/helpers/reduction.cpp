// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * helper_rocke.helpers.reduction.c -- C99 port of selected symbols from
 * rocke/helpers/reduction.py.
 *
 * Each helper reproduces its Python counterpart's rocke_b_* builder-call sequence
 * byte-faithfully (same ops, same order, same operands). The host-side control
 * structure (the halving while-loops, the tree fold, the scf_if scoping) is
 * reproduced exactly so the emitted op stream is identical to the Python.
 *
 * scf_if scoping: Python's ``with b.scf_if(cond):`` maps to
 *   rocke_if_t iff = rocke_b_scf_if(b, cond);
 *   rocke_b_region_enter(b, iff.then_region);
 *   ... body ...
 *   rocke_b_region_leave(b);
 *
 * Lifetime: every node is arena-owned (rocke_ir_builder_t.arena). Nothing is freed
 * individually; the arena bulk-frees the whole graph.
 */

#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "rocke/arena.h"
#include "rocke/error.hpp"
#include "rocke/helper_rocke.helpers.reduction.h"
#include "rocke/ir.h"

/* ----------------------------------------------------------------- helpers */

/* Raise the failure as a ckc::Error (mirroring the Python `raise`). The thrown
 * exception unwinds to the public entry boundary (rocke_build_*_new), which
 * catches it and records the status + message on the builder, so the C ABI is
 * unchanged. The `[[noreturn]]` lets the existing `return (T*)rocke_red_set_err()`
 * call sites stay as-is -- the cast/return is simply never reached. */
[[noreturn]] static void*
    rocke_red_set_err(rocke_ir_builder_t* b, rocke_status_t st, const char* fmt, ...)
{
    (void)b;
    char msg[ROCKE_ERR_MSG_CAP];
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);
    msg[sizeof(msg) - 1] = '\0';
    ckc::raise_status(st, msg);
}

static bool rocke_red_is_f32(const rocke_value_t* v)
{
    return v != NULL && v->type != NULL && v->type->name != NULL
           && strcmp(v->type->name, "f32") == 0;
}

static bool rocke_red_is_f64(const rocke_value_t* v)
{
    return v != NULL && v->type != NULL && v->type->name != NULL
           && strcmp(v->type->name, "f64") == 0;
}

static bool rocke_red_is_i32(const rocke_value_t* v)
{
    return v != NULL && v->type != NULL && v->type->name != NULL
           && strcmp(v->type->name, "i32") == 0;
}

/* bit_length()-1 of a positive int (== floor(log2(n)) for n a power of two). */
static int rocke_red_bit_length(int n)
{
    int bits = 0;
    while(n > 0)
    {
        bits += 1;
        n >>= 1;
    }
    return bits;
}

/* _emit_combine(b, combine, a, c): apply the reduction combiner to two f32
 * partials. Mirrors reduction.py::_emit_combine. */
static rocke_value_t* rocke_red_emit_combine(rocke_ir_builder_t* b,
                                             rocke_reduce_combine_t combine,
                                             rocke_value_t* a,
                                             rocke_value_t* c)
{
    switch(combine)
    {
    case ROCKE_REDUCE_SUM:
        return rocke_b_fadd(b, a, c);
    case ROCKE_REDUCE_MAX:
        return rocke_b_fmax(b, a, c);
    case ROCKE_REDUCE_MIN:
        return rocke_b_fmin(b, a, c);
    case ROCKE_REDUCE_PROD:
        return rocke_b_fmul(b, a, c);
    default:
        return (rocke_value_t*)rocke_red_set_err(
            b, ROCKE_ERR_VALUE, "unknown combine %d", (int)combine);
    }
}

/* ----------------------------------------------------- host-side selectors */

bool rocke_row_norm_needs_two_pass(int elems_per_thread, int max_cached)
{
    return elems_per_thread > max_cached;
}

/* ------------------------------------------------------------ tree_reduce */

rocke_value_t* rocke_tree_reduce(
    rocke_ir_builder_t* b, rocke_combine_fn combine, void* user, rocke_value_t* const* xs, int n)
{
    rocke_value_t** cur;
    rocke_value_t** nxt;
    int cur_len;
    int i;

    if(n < 1)
    {
        return (rocke_value_t*)rocke_red_set_err(
            b, ROCKE_ERR_VALUE, "tree_reduce requires at least one value");
    }

    /* cur = list(xs) -- arena-owned scratch we can overwrite each round. The two
     * buffers ping-pong; each round's output length <= input length, so n slots
     * each is sufficient. */
    cur = (rocke_value_t**)rocke_arena_alloc(&b->arena, (size_t)n * sizeof(*cur));
    nxt = (rocke_value_t**)rocke_arena_alloc(&b->arena, (size_t)n * sizeof(*nxt));
    if(cur == NULL || nxt == NULL)
    {
        return (rocke_value_t*)rocke_red_set_err(
            b, ROCKE_ERR_OOM, "tree_reduce arena alloc failed");
    }
    for(i = 0; i < n; ++i)
    {
        cur[i] = xs[i];
    }
    cur_len = n;

    while(cur_len > 1)
    {
        int nxt_len = 0;
        for(i = 0; i + 1 < cur_len; i += 2)
        {
            nxt[nxt_len++] = combine(b, cur[i], cur[i + 1], user);
        }
        if(cur_len % 2 == 1)
        {
            nxt[nxt_len++] = cur[cur_len - 1];
        }
        /* swap cur <-> nxt */
        {
            rocke_value_t** tmp = cur;
            cur = nxt;
            nxt = tmp;
        }
        cur_len = nxt_len;
    }
    return cur[0];
}

/* _emit_combine wrapped as a rocke_combine_fn so _tree_reduce_scalars can use the
 * generic tree_reduce machinery. ``user`` carries the rocke_reduce_combine_t. */
static rocke_value_t*
    rocke_red_combine_cb(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c, void* user)
{
    rocke_reduce_combine_t combine = (rocke_reduce_combine_t)(intptr_t)user;
    return rocke_red_emit_combine(b, combine, a, c);
}

/* _tree_reduce_scalars(b, combine, parts): balanced tree fold of N f32 scalars
 * using the reduction combiner. Mirrors reduction.py::_tree_reduce_scalars. */
static rocke_value_t* rocke_red_tree_reduce_scalars(rocke_ir_builder_t* b,
                                                    rocke_reduce_combine_t combine,
                                                    rocke_value_t* const* parts,
                                                    int n)
{
    return rocke_tree_reduce(b, rocke_red_combine_cb, (void*)(intptr_t)combine, parts, n);
}

/* ---------------------------------------------------- butterfly_allreduce */

/* reduction.py: _BUTTERFLY_MAX_STAGES -- masks 1 .. 32 of a 64-lane wave. */
static const int ROCKE_BUTTERFLY_MAX_STAGES = 6;

static bool rocke_red_is_i64(const rocke_value_t* v)
{
    return v != NULL && v->type != NULL && v->type->name != NULL
           && strcmp(v->type->name, "i64") == 0;
}

/* reduction.py: _butterfly_exchange(b, value, lane_xor) -- what lane
 * l ^ lane_xor holds, once the stages below lane_xor ran. */
static rocke_value_t*
    rocke_red_butterfly_exchange(rocke_ir_builder_t* b, rocke_value_t* value, int lane_xor)
{
    if(rocke_red_is_i64(value))
    {
        rocke_value_t* halves = rocke_b_bitcast(b, value, rocke_vector_type(b, rocke_i32(), 2));
        rocke_value_t* remote_halves[2];
        int half;
        for(half = 0; half < 2; ++half)
        {
            rocke_value_t* own_half = rocke_b_vec_extract(b, halves, half);
            remote_halves[half] = rocke_red_butterfly_exchange(b, own_half, lane_xor);
        }
        return rocke_b_bitcast(b, rocke_b_vec_pack(b, remote_halves, 2, rocke_i32()), rocke_i64());
    }
    if(lane_xor <= 8 && (rocke_red_is_f32(value) || rocke_red_is_i32(value)))
    {
        return rocke_b_warp_shuffle_xor_dpp(b, value, lane_xor <= 2 ? lane_xor : 2 * lane_xor - 1);
    }
    return rocke_b_warp_shuffle_xor(b, value, lane_xor);
}

rocke_value_t* rocke_butterfly_allreduce(
    rocke_ir_builder_t* b, rocke_value_t* value, rocke_combine_fn combine, void* user, int stages)
{
    int stage;
    if(stages < 0 || stages > ROCKE_BUTTERFLY_MAX_STAGES)
    {
        return (rocke_value_t*)rocke_red_set_err(
            b,
            ROCKE_ERR_VALUE,
            "butterfly_allreduce failed - stages=%d, expected 0 .. %d",
            stages,
            ROCKE_BUTTERFLY_MAX_STAGES);
    }
    for(stage = 0; stage < stages; ++stage)
    {
        rocke_value_t* remote = rocke_red_butterfly_exchange(b, value, 1 << stage);
        value = combine(b, value, remote, user);
    }
    return value;
}

/* _warp_xor_reduce(b, val, combine, wave_size): wave-internal XOR butterfly
 * reduce -- no LDS round-trip. Mirrors reduction.py::_warp_xor_reduce. */
static rocke_value_t* rocke_red_warp_xor_reduce(rocke_ir_builder_t* b,
                                                rocke_value_t* val,
                                                rocke_reduce_combine_t combine,
                                                int wave_size)
{
    if(wave_size <= 0)
    {
        /* 0 & -1 == 0 passes the power-of-two test below, would run no stage
         * and hand an unreduced value to a caller that then divides by 0. */
        return (rocke_value_t*)rocke_red_set_err(
            b, ROCKE_ERR_VALUE, "wave_size %d must be positive", wave_size);
    }
    if(wave_size & (wave_size - 1))
    {
        return (rocke_value_t*)rocke_red_set_err(
            b, ROCKE_ERR_VALUE, "wave_size %d is not a power of two", wave_size);
    }
    /* Mirrors reduction.py::_warp_xor_reduce. */
    return rocke_butterfly_allreduce(b,
                                     val,
                                     rocke_red_combine_cb,
                                     (void*)(intptr_t)combine,
                                     rocke_red_bit_length(wave_size) - 1);
}

/* --------------------------------------------------------- block_lds_reduce */

rocke_value_t* rocke_block_lds_reduce(rocke_ir_builder_t* b,
                                      rocke_value_t* val,
                                      rocke_value_t* lds_buf,
                                      rocke_value_t* tid,
                                      int block_size,
                                      rocke_reduce_combine_t combine)
{
    int n;
    rocke_value_t* zero_idx;
    rocke_value_t* out;

    if(combine != ROCKE_REDUCE_SUM && combine != ROCKE_REDUCE_MAX && combine != ROCKE_REDUCE_MIN
       && combine != ROCKE_REDUCE_PROD)
    {
        return (rocke_value_t*)rocke_red_set_err(
            b, ROCKE_ERR_VALUE, "unknown combine %d; expected sum/max/min/prod", (int)combine);
    }
    if(!rocke_red_is_f32(val))
    {
        return (rocke_value_t*)rocke_red_set_err(b,
                                                 ROCKE_ERR_VALUE,
                                                 "block_lds_reduce expects f32 input, got %s",
                                                 (val && val->type) ? val->type->name : "<null>");
    }

    /* b.smem_store_vN_f32(lds_buf, [tid], val, 1) */
    {
        rocke_value_t* idx[1];
        idx[0] = tid;
        rocke_b_smem_store_vN_f32(b, lds_buf, idx, 1, val, 1);
    }
    rocke_b_sync(b);

    n = block_size;
    while(n > 1)
    {
        int half = n / 2;
        rocke_value_t* c_half = rocke_b_const_i32(b, half);
        rocke_value_t* in_first = rocke_b_cmp_lt(b, tid, c_half);
        rocke_if_t iff = rocke_b_scf_if(b, in_first);
        rocke_b_region_enter(b, iff.then_region);
        {
            rocke_value_t* j = rocke_b_add(b, tid, c_half);
            rocke_value_t* tid_idx[1];
            rocke_value_t* j_idx[1];
            rocke_value_t* a_vec;
            rocke_value_t* c_vec;
            rocke_value_t* a;
            rocke_value_t* c;
            rocke_value_t* combined;
            rocke_value_t* store_idx[1];

            tid_idx[0] = tid;
            j_idx[0] = j;
            a_vec = rocke_b_smem_load_vN_f32(b, lds_buf, tid_idx, 1, 1);
            c_vec = rocke_b_smem_load_vN_f32(b, lds_buf, j_idx, 1, 1);
            a = rocke_b_vec_extract(b, a_vec, 0);
            c = rocke_b_vec_extract(b, c_vec, 0);
            combined = rocke_red_emit_combine(b, combine, a, c);
            store_idx[0] = tid;
            rocke_b_smem_store_vN_f32(b, lds_buf, store_idx, 1, combined, 1);
        }
        rocke_b_region_leave(b);
        rocke_b_sync(b);
        n = half;
    }

    zero_idx = rocke_b_const_i32(b, 0);
    {
        rocke_value_t* idx[1];
        idx[0] = zero_idx;
        out = rocke_b_smem_load_vN_f32(b, lds_buf, idx, 1, 1);
    }
    return rocke_b_vec_extract(b, out, 0);
}

/* ---------------------------------------------------- block_lds_reduce_pair */

int rocke_block_lds_reduce_pair(rocke_ir_builder_t* b,
                                rocke_value_t* val_a,
                                rocke_value_t* val_c,
                                rocke_value_t* lds_a,
                                rocke_value_t* lds_c,
                                rocke_value_t* tid,
                                int block_size,
                                rocke_reduce_combine_t combine_a,
                                rocke_reduce_combine_t combine_c,
                                rocke_value_t** out_a,
                                rocke_value_t** out_c)
{
    int n;

    if(!rocke_red_is_f32(val_a) || !rocke_red_is_f32(val_c))
    {
        rocke_red_set_err(b, ROCKE_ERR_VALUE, "block_lds_reduce_pair expects f32 inputs");
        return 0;
    }

    /* b.smem_store_vN_f32(lds_a, [tid], val_a, 1)
     * b.smem_store_vN_f32(lds_c, [tid], val_c, 1) */
    {
        rocke_value_t* idx[1];
        idx[0] = tid;
        rocke_b_smem_store_vN_f32(b, lds_a, idx, 1, val_a, 1);
        rocke_b_smem_store_vN_f32(b, lds_c, idx, 1, val_c, 1);
    }
    rocke_b_sync(b);

    n = block_size;
    while(n > 1)
    {
        int half = n / 2;
        rocke_value_t* c_half = rocke_b_const_i32(b, half);
        rocke_value_t* in_first = rocke_b_cmp_lt(b, tid, c_half);
        rocke_if_t iff = rocke_b_scf_if(b, in_first);
        rocke_b_region_enter(b, iff.then_region);
        {
            rocke_value_t* j = rocke_b_add(b, tid, c_half);
            rocke_value_t* tid_idx[1];
            rocke_value_t* j_idx[1];
            rocke_value_t* a_a;
            rocke_value_t* c_a;
            rocke_value_t* a_c;
            rocke_value_t* c_c;
            rocke_value_t* store_idx[1];

            tid_idx[0] = tid;
            j_idx[0] = j;
            a_a = rocke_b_vec_extract(b, rocke_b_smem_load_vN_f32(b, lds_a, tid_idx, 1, 1), 0);
            c_a = rocke_b_vec_extract(b, rocke_b_smem_load_vN_f32(b, lds_a, j_idx, 1, 1), 0);
            a_c = rocke_b_vec_extract(b, rocke_b_smem_load_vN_f32(b, lds_c, tid_idx, 1, 1), 0);
            c_c = rocke_b_vec_extract(b, rocke_b_smem_load_vN_f32(b, lds_c, j_idx, 1, 1), 0);
            store_idx[0] = tid;
            rocke_b_smem_store_vN_f32(
                b, lds_a, store_idx, 1, rocke_red_emit_combine(b, combine_a, a_a, c_a), 1);
            rocke_b_smem_store_vN_f32(
                b, lds_c, store_idx, 1, rocke_red_emit_combine(b, combine_c, a_c, c_c), 1);
        }
        rocke_b_region_leave(b);
        rocke_b_sync(b);
        n = half;
    }

    /* Python:
     *   out_a = b.vec_extract(b.smem_load_vN_f32(lds_a, b.const_i32(0), n=1), 0)
     *   out_c = b.vec_extract(b.smem_load_vN_f32(lds_c, b.const_i32(0), n=1), 0)
     * Each call spells a FRESH b.const_i32(0); the builder has no const cache,
     * so reusing one const here would drop an SSA id and shift every later id.
     * Emit a separate const per load to keep the id stream byte-identical. */
    {
        rocke_value_t* idx_a[1];
        rocke_value_t* idx_c[1];
        idx_a[0] = rocke_b_const_i32(b, 0);
        *out_a = rocke_b_vec_extract(b, rocke_b_smem_load_vN_f32(b, lds_a, idx_a, 1, 1), 0);
        idx_c[0] = rocke_b_const_i32(b, 0);
        *out_c = rocke_b_vec_extract(b, rocke_b_smem_load_vN_f32(b, lds_c, idx_c, 1, 1), 0);
    }
    return 1;
}

/* -------------------------------- block_lds_reduce_with_wave_prologue */

rocke_value_t* rocke_block_lds_reduce_with_wave_prologue(rocke_ir_builder_t* b,
                                                         rocke_value_t* val,
                                                         rocke_value_t* lds_buf,
                                                         rocke_value_t* tid,
                                                         int block_size,
                                                         rocke_reduce_combine_t combine,
                                                         int wave_size)
{
    rocke_value_t* warp_partial;
    int num_warps;
    rocke_value_t* c_wave;
    rocke_value_t* lane;
    rocke_value_t* warp;
    rocke_value_t** parts;
    int w;
    bool is_f64;

    if(!rocke_red_is_f32(val) && !rocke_red_is_f64(val))
    {
        return (rocke_value_t*)rocke_red_set_err(
            b,
            ROCKE_ERR_VALUE,
            "block_lds_reduce_with_wave_prologue expects f32 or f64 input, got %s",
            (val && val->type) ? val->type->name : "<null>");
    }

    warp_partial = rocke_red_warp_xor_reduce(b, val, combine, wave_size);

    num_warps = block_size / wave_size;
    if(num_warps == 1)
    {
        return warp_partial;
    }

    c_wave = rocke_b_const_i32(b, wave_size);
    lane = rocke_b_mod(b, tid, c_wave);
    warp = rocke_b_div(b, tid, c_wave);
    is_f64 = rocke_red_is_f64(val);
    {
        rocke_if_t iff = rocke_b_scf_if(b, rocke_b_cmp_eq(b, lane, rocke_b_const_i32(b, 0)));
        rocke_b_region_enter(b, iff.then_region);
        {
            rocke_value_t* idx[1];
            idx[0] = warp;
            if(is_f64)
                rocke_b_smem_store_vN(b, lds_buf, idx, 1, warp_partial, 1);
            else
                rocke_b_smem_store_vN_f32(b, lds_buf, idx, 1, warp_partial, 1);
        }
        rocke_b_region_leave(b);
    }
    rocke_b_sync(b);

    parts = (rocke_value_t**)rocke_arena_alloc(&b->arena, (size_t)num_warps * sizeof(*parts));
    if(parts == NULL)
    {
        return (rocke_value_t*)rocke_red_set_err(
            b, ROCKE_ERR_OOM, "wave prologue parts alloc failed");
    }
    for(w = 0; w < num_warps; ++w)
    {
        rocke_value_t* idx[1];
        rocke_value_t* v_vec;
        idx[0] = rocke_b_const_i32(b, w);
        if(is_f64)
            v_vec = rocke_b_smem_load_vN(b, lds_buf, idx, 1, rocke_f64(), 1);
        else
            v_vec = rocke_b_smem_load_vN_f32(b, lds_buf, idx, 1, 1);
        parts[w] = rocke_b_vec_extract(b, v_vec, 0);
    }
    return rocke_red_tree_reduce_scalars(b, combine, parts, num_warps);
}

/* --------------------------- block_lds_reduce_pair_with_wave_prologue */

int rocke_block_lds_reduce_pair_with_wave_prologue(rocke_ir_builder_t* b,
                                                   rocke_value_t* val_a,
                                                   rocke_value_t* val_c,
                                                   rocke_value_t* lds_a,
                                                   rocke_value_t* lds_c,
                                                   rocke_value_t* tid,
                                                   int block_size,
                                                   rocke_reduce_combine_t combine_a,
                                                   rocke_reduce_combine_t combine_c,
                                                   int wave_size,
                                                   rocke_value_t** out_a,
                                                   rocke_value_t** out_c)
{
    rocke_value_t* warp_a;
    rocke_value_t* warp_c;
    int num_warps;
    rocke_value_t* c_wave;
    rocke_value_t* lane;
    rocke_value_t* warp;
    rocke_value_t** parts_a;
    rocke_value_t** parts_c;
    int w;

    if(!rocke_red_is_f32(val_a) || !rocke_red_is_f32(val_c))
    {
        rocke_red_set_err(
            b, ROCKE_ERR_VALUE, "block_lds_reduce_pair_with_wave_prologue expects f32 inputs");
        return 0;
    }

    warp_a = rocke_red_warp_xor_reduce(b, val_a, combine_a, wave_size);
    warp_c = rocke_red_warp_xor_reduce(b, val_c, combine_c, wave_size);

    num_warps = block_size / wave_size;
    if(num_warps == 1)
    {
        *out_a = warp_a;
        *out_c = warp_c;
        return 1;
    }

    c_wave = rocke_b_const_i32(b, wave_size);
    lane = rocke_b_mod(b, tid, c_wave);
    warp = rocke_b_div(b, tid, c_wave);
    {
        rocke_if_t iff = rocke_b_scf_if(b, rocke_b_cmp_eq(b, lane, rocke_b_const_i32(b, 0)));
        rocke_b_region_enter(b, iff.then_region);
        {
            rocke_value_t* idx[1];
            idx[0] = warp;
            rocke_b_smem_store_vN_f32(b, lds_a, idx, 1, warp_a, 1);
            rocke_b_smem_store_vN_f32(b, lds_c, idx, 1, warp_c, 1);
        }
        rocke_b_region_leave(b);
    }
    rocke_b_sync(b);

    parts_a = (rocke_value_t**)rocke_arena_alloc(&b->arena, (size_t)num_warps * sizeof(*parts_a));
    parts_c = (rocke_value_t**)rocke_arena_alloc(&b->arena, (size_t)num_warps * sizeof(*parts_c));
    if(parts_a == NULL || parts_c == NULL)
    {
        rocke_red_set_err(b, ROCKE_ERR_OOM, "pair wave prologue parts alloc failed");
        return 0;
    }
    /* Python interleaves the two channels' loads per warp:
     *   parts_a.append(... smem_load(lds_a, const_i32(w)) ...)
     *   parts_c.append(... smem_load(lds_c, const_i32(w)) ...)
     * each with a FRESH const_i32(w). */
    for(w = 0; w < num_warps; ++w)
    {
        rocke_value_t* idx_a[1];
        rocke_value_t* idx_c[1];
        idx_a[0] = rocke_b_const_i32(b, w);
        parts_a[w] = rocke_b_vec_extract(b, rocke_b_smem_load_vN_f32(b, lds_a, idx_a, 1, 1), 0);
        idx_c[0] = rocke_b_const_i32(b, w);
        parts_c[w] = rocke_b_vec_extract(b, rocke_b_smem_load_vN_f32(b, lds_c, idx_c, 1, 1), 0);
    }
    *out_a = rocke_red_tree_reduce_scalars(b, combine_a, parts_a, num_warps);
    *out_c = rocke_red_tree_reduce_scalars(b, combine_c, parts_c, num_warps);
    return 1;
}

/* ----------------------------------------------------- welford_block_reduce */

/* naive_mean_var_clamped(b, total_sum, total_sumsq, inv_n): (mean, var) of the
 * naive (sum, sum_sq) form, with var = E[X^2] - E[X]^2 clamped at 0 (rounding
 * can push it negative, and rsqrt of a negative is NaN). Every cheap-reduction
 * path takes its variance here. */
int rocke_naive_mean_var_clamped(rocke_ir_builder_t* b,
                                 rocke_value_t* total_sum,
                                 rocke_value_t* total_sumsq,
                                 rocke_value_t* inv_n,
                                 rocke_value_t** out_mean,
                                 rocke_value_t** out_var)
{
    rocke_value_t* mean = rocke_b_fmul(b, total_sum, inv_n);
    rocke_value_t* sq_mean = rocke_b_fmul(b, total_sumsq, inv_n);
    /* Sequential statements: C++ leaves the evaluation order of a call's
     * arguments unspecified, unlike Python's left-to-right order, and an
     * unlucky order here would assign SSA ids in a different sequence than the
     * Python engine. */
    rocke_value_t* var_raw = rocke_b_fsub(b, sq_mean, rocke_b_fmul(b, mean, mean));
    rocke_value_t* var_zero = rocke_b_const_f32(b, 0.0);
    *out_mean = mean;
    *out_var = rocke_b_fmax(b, var_raw, var_zero);
    return 1;
}

int rocke_welford_block_reduce(rocke_ir_builder_t* b,
                               rocke_value_t* sum_val,
                               rocke_value_t* sum_sq_val,
                               int count_val,
                               rocke_value_t* lds_sum,
                               rocke_value_t* lds_sumsq,
                               rocke_value_t* tid,
                               int block_size,
                               rocke_value_t** out_mean,
                               rocke_value_t** out_var)
{
    rocke_value_t* total_sum = NULL;
    rocke_value_t* total_sumsq = NULL;
    double n_total;
    rocke_value_t* inv_n;
    rocke_value_t* mean;
    rocke_value_t* var;

    if(!rocke_block_lds_reduce_pair(b,
                                    sum_val,
                                    sum_sq_val,
                                    lds_sum,
                                    lds_sumsq,
                                    tid,
                                    block_size,
                                    ROCKE_REDUCE_SUM,
                                    ROCKE_REDUCE_SUM,
                                    &total_sum,
                                    &total_sumsq))
    {
        return 0;
    }

    n_total = (double)((double)count_val * (double)block_size);
    inv_n = rocke_b_const_f32(b, 1.0 / n_total);
    rocke_naive_mean_var_clamped(b, total_sum, total_sumsq, inv_n, &mean, &var);
    *out_mean = mean;
    *out_var = var;
    return 1;
}

/* --------------------------------------- welford_block_reduce_wave_prologue */

int rocke_welford_block_reduce_wave_prologue(rocke_ir_builder_t* b,
                                             rocke_value_t* sum_val,
                                             rocke_value_t* sum_sq_val,
                                             int count_val,
                                             rocke_value_t* lds_sum,
                                             rocke_value_t* lds_sumsq,
                                             rocke_value_t* tid,
                                             int block_size,
                                             int wave_size,
                                             rocke_value_t** out_mean,
                                             rocke_value_t** out_var)
{
    rocke_value_t* total_sum = NULL;
    rocke_value_t* total_sumsq = NULL;
    double n_total;
    rocke_value_t* inv_n;
    rocke_value_t* mean;
    rocke_value_t* var;

    if(!rocke_block_lds_reduce_pair_with_wave_prologue(b,
                                                       sum_val,
                                                       sum_sq_val,
                                                       lds_sum,
                                                       lds_sumsq,
                                                       tid,
                                                       block_size,
                                                       ROCKE_REDUCE_SUM,
                                                       ROCKE_REDUCE_SUM,
                                                       wave_size,
                                                       &total_sum,
                                                       &total_sumsq))
    {
        return 0;
    }

    n_total = (double)((double)count_val * (double)block_size);
    inv_n = rocke_b_const_f32(b, 1.0 / n_total);
    rocke_naive_mean_var_clamped(b, total_sum, total_sumsq, inv_n, &mean, &var);
    *out_mean = mean;
    *out_var = var;
    return 1;
}

/* -------------------------------------------- welford_block_reduce_stable */

static void rocke_red_welford_merge_pair(rocke_ir_builder_t* b,
                                         rocke_value_t* mean_a,
                                         rocke_value_t* m2_a,
                                         rocke_value_t* cnt_a,
                                         rocke_value_t* mean_b,
                                         rocke_value_t* m2_b,
                                         rocke_value_t* cnt_b,
                                         rocke_value_t** out_mean,
                                         rocke_value_t** out_m2,
                                         rocke_value_t** out_count);

int rocke_welford_block_reduce_stable(rocke_ir_builder_t* b,
                                      rocke_value_t* mean_val,
                                      rocke_value_t* m2_val,
                                      rocke_value_t* count_val,
                                      rocke_value_t* lds_mean,
                                      rocke_value_t* lds_m2,
                                      rocke_value_t* lds_count,
                                      rocke_value_t* tid,
                                      int block_size,
                                      rocke_value_t** out_mean,
                                      rocke_value_t** out_var)
{
    int n;
    rocke_value_t* mean_out;
    rocke_value_t* m2_out;
    rocke_value_t* count_out;
    rocke_value_t* var_out;

    if(!rocke_red_is_f32(mean_val))
    {
        rocke_red_set_err(b, ROCKE_ERR_VALUE, "welford_block_reduce_stable expects f32 mean_val");
        return 0;
    }
    if(!rocke_red_is_f32(m2_val))
    {
        rocke_red_set_err(b, ROCKE_ERR_VALUE, "welford_block_reduce_stable expects f32 m2_val");
        return 0;
    }
    if(!rocke_red_is_f32(count_val))
    {
        rocke_red_set_err(b, ROCKE_ERR_VALUE, "welford_block_reduce_stable expects f32 count_val");
        return 0;
    }

    {
        rocke_value_t* idx[1];
        idx[0] = tid;
        rocke_b_smem_store_vN_f32(b, lds_mean, idx, 1, mean_val, 1);
        rocke_b_smem_store_vN_f32(b, lds_m2, idx, 1, m2_val, 1);
        rocke_b_smem_store_vN_f32(b, lds_count, idx, 1, count_val, 1);
    }
    rocke_b_sync(b);

    n = block_size;
    while(n > 1)
    {
        int half = n / 2;
        rocke_value_t* c_half = rocke_b_const_i32(b, half);
        rocke_value_t* in_first = rocke_b_cmp_lt(b, tid, c_half);
        rocke_if_t iff = rocke_b_scf_if(b, in_first);
        rocke_b_region_enter(b, iff.then_region);
        {
            rocke_value_t* j = rocke_b_add(b, tid, c_half);
            rocke_value_t* tid_idx[1];
            rocke_value_t* j_idx[1];
            rocke_value_t* mean_a;
            rocke_value_t* m2_a;
            rocke_value_t* cnt_a;
            rocke_value_t* mean_b;
            rocke_value_t* m2_b;
            rocke_value_t* cnt_b;
            rocke_value_t* count;
            rocke_value_t* new_mean;
            rocke_value_t* new_m2;
            rocke_value_t* store_idx[1];

            tid_idx[0] = tid;
            j_idx[0] = j;
            mean_a
                = rocke_b_vec_extract(b, rocke_b_smem_load_vN_f32(b, lds_mean, tid_idx, 1, 1), 0);
            m2_a = rocke_b_vec_extract(b, rocke_b_smem_load_vN_f32(b, lds_m2, tid_idx, 1, 1), 0);
            cnt_a
                = rocke_b_vec_extract(b, rocke_b_smem_load_vN_f32(b, lds_count, tid_idx, 1, 1), 0);
            mean_b = rocke_b_vec_extract(b, rocke_b_smem_load_vN_f32(b, lds_mean, j_idx, 1, 1), 0);
            m2_b = rocke_b_vec_extract(b, rocke_b_smem_load_vN_f32(b, lds_m2, j_idx, 1, 1), 0);
            cnt_b = rocke_b_vec_extract(b, rocke_b_smem_load_vN_f32(b, lds_count, j_idx, 1, 1), 0);

            rocke_red_welford_merge_pair(
                b, mean_a, m2_a, cnt_a, mean_b, m2_b, cnt_b, &new_mean, &new_m2, &count);

            store_idx[0] = tid;
            rocke_b_smem_store_vN_f32(b, lds_mean, store_idx, 1, new_mean, 1);
            rocke_b_smem_store_vN_f32(b, lds_m2, store_idx, 1, new_m2, 1);
            rocke_b_smem_store_vN_f32(b, lds_count, store_idx, 1, count, 1);
        }
        rocke_b_region_leave(b);
        rocke_b_sync(b);
        n = half;
    }

    /* Python:
     *   mean_out  = vec_extract(smem_load_vN_f32(lds_mean,  b.const_i32(0), 1), 0)
     *   m2_out    = vec_extract(smem_load_vN_f32(lds_m2,    b.const_i32(0), 1), 0)
     *   count_out = vec_extract(smem_load_vN_f32(lds_count, b.const_i32(0), 1), 0)
     * Each read allocates a FRESH b.const_i32(0); the literal-0 index is
     * folded inline by lowering but still advances the SSA-id counter, so a
     * single hoisted zero would shift every later id by 2. Allocate one per
     * read to keep SSA numbering byte-identical with Python. */
    {
        rocke_value_t* idx[1];
        idx[0] = rocke_b_const_i32(b, 0);
        mean_out = rocke_b_vec_extract(b, rocke_b_smem_load_vN_f32(b, lds_mean, idx, 1, 1), 0);
        idx[0] = rocke_b_const_i32(b, 0);
        m2_out = rocke_b_vec_extract(b, rocke_b_smem_load_vN_f32(b, lds_m2, idx, 1, 1), 0);
        idx[0] = rocke_b_const_i32(b, 0);
        count_out = rocke_b_vec_extract(b, rocke_b_smem_load_vN_f32(b, lds_count, idx, 1, 1), 0);
    }
    var_out = rocke_b_fmul(b, m2_out, rocke_b_rcp(b, count_out));
    *out_mean = mean_out;
    *out_var = var_out;
    return 1;
}

/* ----------------------------- welford_block_reduce_stable_wave_prologue */

/* _welford_merge_pair(b, mean_a, m2_a, cnt_a, mean_b, m2_b, cnt_b): one Welford
 * pairwise merge of two (mean, M2, count) triples. Mirrors
 * reduction.py::_welford_merge_pair -- the scalar form of the merge step
 * inside rocke_welford_block_reduce_stable's halving loop, factored out so the
 * wave-butterfly prologue can call it once per shuffle stage. */
static void rocke_red_welford_merge_pair(rocke_ir_builder_t* b,
                                         rocke_value_t* mean_a,
                                         rocke_value_t* m2_a,
                                         rocke_value_t* cnt_a,
                                         rocke_value_t* mean_b,
                                         rocke_value_t* m2_b,
                                         rocke_value_t* cnt_b,
                                         rocke_value_t** out_mean,
                                         rocke_value_t** out_m2,
                                         rocke_value_t** out_count)
{
    rocke_value_t* zero = rocke_b_const_f32(b, 0.0);
    rocke_value_t* count = rocke_b_fadd(b, cnt_a, cnt_b);
    rocke_value_t* is_empty = rocke_b_fcmp(b, "oeq", count, zero);
    rocke_value_t* ratio = rocke_b_fmul(b, cnt_b, rocke_b_rcp(b, count));
    rocke_value_t* count_b_over_count = rocke_b_select(b, is_empty, zero, ratio);
    rocke_value_t* delta = rocke_b_fsub(b, mean_b, mean_a);
    rocke_value_t* new_mean = rocke_b_fadd(b, mean_a, rocke_b_fmul(b, delta, count_b_over_count));
    rocke_value_t* dd = rocke_b_fmul(b, delta, delta);
    rocke_value_t* cross = rocke_b_fmul(b, rocke_b_fmul(b, dd, cnt_a), count_b_over_count);
    rocke_value_t* new_m2 = rocke_b_fadd(b, m2_a, rocke_b_fadd(b, m2_b, cross));
    *out_mean = new_mean;
    *out_m2 = new_m2;
    *out_count = count;
}

int rocke_welford_block_reduce_stable_wave_prologue(rocke_ir_builder_t* b,
                                                    rocke_value_t* mean_val,
                                                    rocke_value_t* m2_val,
                                                    rocke_value_t* count_val,
                                                    rocke_value_t* lds_mean,
                                                    rocke_value_t* lds_m2,
                                                    rocke_value_t* lds_count,
                                                    rocke_value_t* tid,
                                                    int block_size,
                                                    int wave_size,
                                                    rocke_value_t** out_mean,
                                                    rocke_value_t** out_var)
{
    rocke_value_t* mean_w;
    rocke_value_t* m2_w;
    rocke_value_t* cnt_w;
    int stages;
    int k;
    int num_warps;
    rocke_value_t* mean_out;
    rocke_value_t* m2_out;
    rocke_value_t* cnt_out;
    int w;

    if(!rocke_red_is_f32(mean_val))
    {
        rocke_red_set_err(
            b, ROCKE_ERR_VALUE, "welford_block_reduce_stable_wave_prologue expects f32 mean_val");
        return 0;
    }
    if(!rocke_red_is_f32(m2_val))
    {
        rocke_red_set_err(
            b, ROCKE_ERR_VALUE, "welford_block_reduce_stable_wave_prologue expects f32 m2_val");
        return 0;
    }
    if(!rocke_red_is_f32(count_val))
    {
        rocke_red_set_err(
            b, ROCKE_ERR_VALUE, "welford_block_reduce_stable_wave_prologue expects f32 count_val");
        return 0;
    }
    /* Same geometry refusals, with the same texts, as Python's
     * _check_wave_prologue_geometry: a non-positive wave_size passes the
     * power-of-two test (0 & -1 == 0) and then divides by zero below; a
     * block_size that is not a whole number (at least one) of waves gives a
     * num_warps that drops the partial wave's lanes or is 0. */
    if(wave_size <= 0)
    {
        rocke_red_set_err(b, ROCKE_ERR_VALUE, "wave_size %d must be positive", wave_size);
        return 0;
    }
    if(wave_size & (wave_size - 1))
    {
        rocke_red_set_err(b, ROCKE_ERR_VALUE, "wave_size %d is not a power of two", wave_size);
        return 0;
    }
    if(block_size < wave_size)
    {
        rocke_red_set_err(b,
                          ROCKE_ERR_VALUE,
                          "block_size %d is smaller than wave_size %d",
                          block_size,
                          wave_size);
        return 0;
    }
    if(block_size % wave_size != 0)
    {
        rocke_red_set_err(b,
                          ROCKE_ERR_VALUE,
                          "block_size %d is not a multiple of wave_size %d",
                          block_size,
                          wave_size);
        return 0;
    }

    mean_w = mean_val;
    m2_w = m2_val;
    cnt_w = count_val;
    stages = rocke_red_bit_length(wave_size) - 1;
    for(k = 0; k < stages; ++k)
    {
        int mask = 1 << k;
        int dpp_mask = mask <= 2 ? mask : 2 * mask - 1;
        rocke_value_t* mean_r;
        rocke_value_t* m2_r;
        rocke_value_t* cnt_r;
        if(mask <= 8)
        {
            mean_r = rocke_b_warp_shuffle_xor_dpp(b, mean_w, dpp_mask);
            m2_r = rocke_b_warp_shuffle_xor_dpp(b, m2_w, dpp_mask);
            cnt_r = rocke_b_warp_shuffle_xor_dpp(b, cnt_w, dpp_mask);
        }
        else
        {
            mean_r = rocke_b_warp_shuffle_xor(b, mean_w, mask);
            m2_r = rocke_b_warp_shuffle_xor(b, m2_w, mask);
            cnt_r = rocke_b_warp_shuffle_xor(b, cnt_w, mask);
        }
        rocke_red_welford_merge_pair(
            b, mean_w, m2_w, cnt_w, mean_r, m2_r, cnt_r, &mean_w, &m2_w, &cnt_w);
    }

    num_warps = block_size / wave_size;
    if(num_warps == 1)
    {
        *out_mean = mean_w;
        *out_var = rocke_b_fmul(b, m2_w, rocke_b_rcp(b, cnt_w));
        return 1;
    }

    {
        rocke_value_t* c_wave = rocke_b_const_i32(b, wave_size);
        rocke_value_t* lane = rocke_b_mod(b, tid, c_wave);
        rocke_value_t* warp = rocke_b_div(b, tid, c_wave);
        rocke_if_t iff = rocke_b_scf_if(b, rocke_b_cmp_eq(b, lane, rocke_b_const_i32(b, 0)));
        rocke_b_region_enter(b, iff.then_region);
        {
            rocke_value_t* idx[1];
            idx[0] = warp;
            rocke_b_smem_store_vN_f32(b, lds_mean, idx, 1, mean_w, 1);
            rocke_b_smem_store_vN_f32(b, lds_m2, idx, 1, m2_w, 1);
            rocke_b_smem_store_vN_f32(b, lds_count, idx, 1, cnt_w, 1);
        }
        rocke_b_region_leave(b);
    }
    rocke_b_sync(b);

    mean_out = NULL;
    m2_out = NULL;
    cnt_out = NULL;
    for(w = 0; w < num_warps; ++w)
    {
        rocke_value_t* idx[1];
        rocke_value_t* mean_p;
        rocke_value_t* m2_p;
        rocke_value_t* cnt_p;
        idx[0] = rocke_b_const_i32(b, w);
        mean_p = rocke_b_vec_extract(b, rocke_b_smem_load_vN_f32(b, lds_mean, idx, 1, 1), 0);
        m2_p = rocke_b_vec_extract(b, rocke_b_smem_load_vN_f32(b, lds_m2, idx, 1, 1), 0);
        cnt_p = rocke_b_vec_extract(b, rocke_b_smem_load_vN_f32(b, lds_count, idx, 1, 1), 0);
        if(w == 0)
        {
            mean_out = mean_p;
            m2_out = m2_p;
            cnt_out = cnt_p;
        }
        else
        {
            rocke_red_welford_merge_pair(
                b, mean_out, m2_out, cnt_out, mean_p, m2_p, cnt_p, &mean_out, &m2_out, &cnt_out);
        }
    }

    *out_mean = mean_out;
    *out_var = rocke_b_fmul(b, m2_out, rocke_b_rcp(b, cnt_out));
    return 1;
}

/* ---------------------------------------------- block_lds_reduce_with_index */

int rocke_block_lds_reduce_with_index(rocke_ir_builder_t* b,
                                      rocke_value_t* val,
                                      rocke_value_t* idx,
                                      rocke_value_t* lds_val,
                                      rocke_value_t* lds_idx,
                                      rocke_value_t* tid,
                                      int block_size,
                                      rocke_index_combine_t combine,
                                      rocke_value_t** out_val,
                                      rocke_value_t** out_idx)
{
    int cluster_len_shift;
    int shift;
    rocke_value_t* zero_idx;
    rocke_value_t* out_val_v;
    rocke_value_t* out_idx_v;

    if(combine != ROCKE_INDEX_ARGMAX && combine != ROCKE_INDEX_ARGMIN)
    {
        rocke_red_set_err(b,
                          ROCKE_ERR_VALUE,
                          "unknown index combine %d; expected argmax or argmin",
                          (int)combine);
        return 0;
    }
    if(!rocke_red_is_f32(val))
    {
        rocke_red_set_err(b, ROCKE_ERR_VALUE, "block_lds_reduce_with_index expects f32 val");
        return 0;
    }
    if(!rocke_red_is_i32(idx))
    {
        rocke_red_set_err(b, ROCKE_ERR_VALUE, "block_lds_reduce_with_index expects i32 idx");
        return 0;
    }
    if(block_size & (block_size - 1))
    {
        rocke_red_set_err(b,
                          ROCKE_ERR_VALUE,
                          "block_lds_reduce_with_index needs power-of-two block_size, got %d",
                          block_size);
        return 0;
    }

    /* b.smem_store_vN_f32(lds_val, [tid], val, 1)
     * b.smem_store_vN_f32(lds_idx, [tid], b.bitcast(idx, F32), 1) */
    {
        rocke_value_t* sidx[1];
        sidx[0] = tid;
        rocke_b_smem_store_vN_f32(b, lds_val, sidx, 1, val, 1);
        rocke_b_smem_store_vN_f32(b, lds_idx, sidx, 1, rocke_b_bitcast(b, idx, rocke_f32()), 1);
    }
    rocke_b_sync(b);

    /* CK doubling tree: indOffset = 1 << I; only lanes with
     * tid % (indOffset*2) == 0 merge slot tid with slot tid + indOffset. */
    cluster_len_shift = rocke_red_bit_length(block_size) - 1;
    for(shift = 0; shift < cluster_len_shift; ++shift)
    {
        int ind_offset = 1 << shift;
        rocke_value_t* c_off = rocke_b_const_i32(b, ind_offset);
        rocke_value_t* c_mod = rocke_b_const_i32(b, ind_offset * 2);
        rocke_value_t* participates
            = rocke_b_cmp_eq(b, rocke_b_mod(b, tid, c_mod), rocke_b_const_i32(b, 0));
        rocke_if_t iff = rocke_b_scf_if(b, participates);
        rocke_b_region_enter(b, iff.then_region);
        {
            rocke_value_t* j = rocke_b_add(b, tid, c_off);
            rocke_value_t* tid_idx[1];
            rocke_value_t* j_idx[1];
            rocke_value_t* v_a;
            rocke_value_t* v_b;
            rocke_value_t* i_a;
            rocke_value_t* i_b;
            rocke_value_t* changed;
            rocke_value_t* new_val;
            rocke_value_t* new_idx;
            rocke_value_t* store_idx[1];

            tid_idx[0] = tid;
            j_idx[0] = j;
            v_a = rocke_b_vec_extract(b, rocke_b_smem_load_vN_f32(b, lds_val, tid_idx, 1, 1), 0);
            v_b = rocke_b_vec_extract(b, rocke_b_smem_load_vN_f32(b, lds_val, j_idx, 1, 1), 0);
            i_a = rocke_b_bitcast(
                b,
                rocke_b_vec_extract(b, rocke_b_smem_load_vN_f32(b, lds_idx, tid_idx, 1, 1), 0),
                rocke_i32());
            i_b = rocke_b_bitcast(
                b,
                rocke_b_vec_extract(b, rocke_b_smem_load_vN_f32(b, lds_idx, j_idx, 1, 1), 0),
                rocke_i32());

            /* strict-improvement test (the `changed` flag): argmax changed when
             * a < b; argmin changed when a > b. Ties never change. */
            if(combine == ROCKE_INDEX_ARGMAX)
            {
                changed = rocke_b_fcmp(b, "olt", v_a, v_b);
            }
            else
            {
                changed = rocke_b_fcmp(b, "ogt", v_a, v_b);
            }

            new_val = rocke_b_select(b, changed, v_b, v_a);
            new_idx = rocke_b_select(b, changed, i_b, i_a);

            store_idx[0] = tid;
            rocke_b_smem_store_vN_f32(b, lds_val, store_idx, 1, new_val, 1);
            rocke_b_smem_store_vN_f32(
                b, lds_idx, store_idx, 1, rocke_b_bitcast(b, new_idx, rocke_f32()), 1);
        }
        rocke_b_region_leave(b);
        rocke_b_sync(b);
    }

    zero_idx = rocke_b_const_i32(b, 0);
    {
        rocke_value_t* sidx[1];
        sidx[0] = zero_idx;
        out_val_v = rocke_b_vec_extract(b, rocke_b_smem_load_vN_f32(b, lds_val, sidx, 1, 1), 0);
        out_idx_v = rocke_b_bitcast(
            b,
            rocke_b_vec_extract(b, rocke_b_smem_load_vN_f32(b, lds_idx, sidx, 1, 1), 0),
            rocke_i32());
    }
    *out_val = out_val_v;
    *out_idx = out_idx_v;
    return 1;
}
