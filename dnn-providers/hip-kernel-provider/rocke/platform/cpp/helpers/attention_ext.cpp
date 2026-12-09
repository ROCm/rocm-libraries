// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * helper_helper_rocke.helpers.attention.c -- C99 port of a second selection of
 * symbols from rocke/helpers/attention.py (companion to
 * helper_rocke.helpers.attention.c).
 *
 * Each helper reproduces its Python counterpart's rocke_b_* builder-call sequence
 * byte-faithfully (same ops, same order, same operands). Host-side control
 * structure (the fixed-count XOR butterfly, the dtype-name dispatch, the
 * binary-search scf.for loop) is reproduced exactly so the emitted op stream is
 * identical to the Python.
 *
 * Lifetime: every node is arena-owned (rocke_ir_builder_t.arena). Nothing is freed
 * individually; the arena bulk-frees the whole graph.
 */

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include "rocke/error.hpp"
#include "rocke/helper_helper_rocke.helpers.attention.h"
#include "rocke/helper_rocke.helpers.atoms.h"
#include "rocke/helper_rocke.helpers.distribution.h"
#include "rocke/ir.h"

/* ----------------------------------------------------------------- helpers */

/* Raise the failure as a ckc::Error (mirroring the Python `raise`); the public
 * entry boundary catches it and records status + message on the builder, so the
 * C ABI is unchanged. [[noreturn]] keeps the existing
 * `return (T*)rocke_attn2_set_err(...)` call sites valid -- the cast/return is
 * simply never reached. */
[[noreturn]] static void*
    rocke_attn2_set_err(rocke_ir_builder_t* b, rocke_status_t st, const char* fmt, ...)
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

/* ------------------------------------------------------- softcap (log2-domain) */

rocke_value_t* rocke_apply_softcap_log2(rocke_ir_builder_t* b,
                                        rocke_value_t* score_log2,
                                        rocke_value_t* softcap)
{
    /* sdiv = b.fdiv(score_log2, softcap)
     * p1 = b.exp2(sdiv)
     * p2 = b.exp2(b.fneg(sdiv))
     * return b.fmul(softcap, b.fmul(b.fsub(p1, p2), b.rcp(b.fadd(p1, p2)))) */
    rocke_value_t* sdiv = rocke_b_fdiv(b, score_log2, softcap);
    rocke_value_t* p1 = rocke_b_exp2(b, sdiv);
    rocke_value_t* p2 = rocke_b_exp2(b, rocke_b_fneg(b, sdiv));
    /* Sequence the inner sub/rcp so the C argument-evaluation order matches the
     * Python: b.fsub(p1, p2) is emitted before b.rcp(b.fadd(p1, p2)). */
    rocke_value_t* diff = rocke_b_fsub(b, p1, p2);
    rocke_value_t* den = rocke_b_rcp(b, rocke_b_fadd(b, p1, p2));
    return rocke_b_fmul(b, softcap, rocke_b_fmul(b, diff, den));
}

/* ------------------------------------------------------- MFMA dtype dispatch */

rocke_value_t* rocke_mfma_16x16x16_for_dtype(rocke_ir_builder_t* b,
                                             const rocke_type_t* dtype,
                                             rocke_value_t* a,
                                             rocke_value_t* bv,
                                             rocke_value_t* c)
{
    /* if dtype.name == "f16": return b.mfma_f32_16x16x16_f16(a, bv, c)
     * if dtype.name == "bf16": return b.mfma_f32_16x16x16_bf16(a, bv, c)
     * raise ValueError(f"unsupported MFMA 16x16x16 dtype {dtype.name}") */
    if(dtype == NULL || dtype->name == NULL)
    {
        return (rocke_value_t*)rocke_attn2_set_err(
            b, ROCKE_ERR_VALUE, "unsupported MFMA 16x16x16 dtype (null)");
    }
    if(strcmp(dtype->name, "f16") == 0)
    {
        return rocke_b_mfma_f32_16x16x16_f16(b, a, bv, c);
    }
    if(strcmp(dtype->name, "bf16") == 0)
    {
        return rocke_b_mfma_f32_16x16x16_bf16(b, a, bv, c);
    }
    return (rocke_value_t*)rocke_attn2_set_err(
        b, ROCKE_ERR_VALUE, "unsupported MFMA 16x16x16 dtype %s", dtype->name);
}

rocke_value_t* rocke_mfma_32x32x8_for_dtype(rocke_ir_builder_t* b,
                                            const rocke_type_t* dtype,
                                            rocke_value_t* a,
                                            rocke_value_t* bv,
                                            rocke_value_t* c)
{
    if(dtype == NULL || dtype->name == NULL)
    {
        return (rocke_value_t*)rocke_attn2_set_err(
            b, ROCKE_ERR_VALUE, "unsupported MFMA 32x32x8 dtype (null) (fp16/bf16 only)");
    }
    if(strcmp(dtype->name, "f16") == 0)
    {
        return rocke_b_mfma_f32_32x32x8_f16(b, a, bv, c);
    }
    if(strcmp(dtype->name, "bf16") == 0)
    {
        return rocke_b_mfma_f32_32x32x8_bf16(b, a, bv, c);
    }
    return (rocke_value_t*)rocke_attn2_set_err(
        b, ROCKE_ERR_VALUE, "unsupported MFMA 32x32x8 dtype %s (fp16/bf16 only)", dtype->name);
}

/* ------------------------------------------------ 32x32 MFMA C-warp mapping */
/* make_static_tile_distribution(make_c_warp_dstr_encoding(MfmaAtom.f16_32x32x16()))
 * -- a host-side distribution cached lazily on the first 32x32-C-helper call of a
 * build. Re-entrancy: the cached rocke_tile_distribution_t (and all its inner
 * nodes) is arena-allocated off the *current build's* rocke_ir_builder; when that
 * builder is freed at the end of a build, this pointer dangles. Each build entry
 * must call rocke_mfma_32x32_c_dist_reset() before issuing calls, and thread_local
 * storage keeps concurrent native builders from sharing arena pointers. */
static thread_local const rocke_tile_distribution_t* g_mfma_c32_dist = NULL;

void rocke_mfma_32x32_c_dist_reset(void)
{
    g_mfma_c32_dist = NULL;
}

static const rocke_tile_distribution_t* rocke_mfma_c32_dist(rocke_ir_builder_t* b)
{
    const rocke_mfma_atom_t* atom;
    const rocke_tile_distribution_encoding_t* enc;
    const rocke_tile_distribution_t* dist;

    if(g_mfma_c32_dist != NULL)
    {
        return g_mfma_c32_dist;
    }
    if(b == NULL)
    {
        return NULL;
    }

    atom = rocke_mfma_atom("f16", 32, 32, 16);
    if(atom == NULL)
    {
        rocke_attn2_set_err(b, ROCKE_ERR_VALUE, "_C32_DIST: no f16 32x32x16 MFMA atom");
        return NULL;
    }
    enc = rocke_make_c_warp_dstr_encoding(b, atom);
    if(enc == NULL)
    {
        return NULL;
    }
    dist = rocke_make_static_tile_distribution(b, enc);
    if(dist == NULL)
    {
        return NULL;
    }
    g_mfma_c32_dist = dist;
    return g_mfma_c32_dist;
}

rocke_value_t* rocke_mfma_32x32_c_row(rocke_ir_builder_t* b, rocke_value_t* lane, int elem_idx)
{
    const rocke_tile_distribution_t* dist;
    rocke_value_t* m_blk;
    rocke_value_t* n;
    rocke_value_t* ys[2];
    rocke_value_t* ps0[2];
    rocke_value_t* const* ps[1];
    int ps_counts[1];
    rocke_value_t* out_x[2];

    if(b == NULL)
    {
        return NULL;
    }
    if(!(elem_idx >= 0 && elem_idx < 16))
    {
        return (rocke_value_t*)rocke_attn2_set_err(
            b, ROCKE_ERR_VALUE, "mfma_32x32x16 elem_idx must be 0..15, got %d", elem_idx);
    }

    dist = rocke_mfma_c32_dist(b);
    if(dist == NULL)
    {
        return NULL;
    }

    m_blk = rocke_b_div(b, lane, rocke_b_const_i32(b, 32));
    n = rocke_b_mod(b, lane, rocke_b_const_i32(b, 32));

    ys[0] = rocke_b_const_i32(b, (int64_t)(elem_idx / 4));
    ys[1] = rocke_b_const_i32(b, (int64_t)(elem_idx % 4));

    ps0[0] = m_blk;
    ps0[1] = n;
    ps[0] = ps0;
    ps_counts[0] = 2;

    if(!rocke_tile_distribution_calculate_x(b, dist, ys, 2, ps, ps_counts, 1, out_x, 2))
    {
        return NULL;
    }
    return out_x[0];
}

rocke_value_t* rocke_mfma_32x32_c_col(rocke_ir_builder_t* b, rocke_value_t* lane, int n_tile32)
{
    const rocke_tile_distribution_t* dist;
    rocke_value_t* m_blk;
    rocke_value_t* n;
    rocke_value_t* ys[2];
    rocke_value_t* ps0[2];
    rocke_value_t* const* ps[1];
    int ps_counts[1];
    rocke_value_t* out_x[2];
    rocke_value_t* col;

    if(b == NULL)
    {
        return NULL;
    }

    dist = rocke_mfma_c32_dist(b);
    if(dist == NULL)
    {
        return NULL;
    }

    m_blk = rocke_b_div(b, lane, rocke_b_const_i32(b, 32));
    n = rocke_b_mod(b, lane, rocke_b_const_i32(b, 32));

    ys[0] = rocke_b_const_i32(b, 0);
    ys[1] = rocke_b_const_i32(b, 0);

    ps0[0] = m_blk;
    ps0[1] = n;
    ps[0] = ps0;
    ps_counts[0] = 2;

    if(!rocke_tile_distribution_calculate_x(b, dist, ys, 2, ps, ps_counts, 1, out_x, 2))
    {
        return NULL;
    }
    col = out_x[1];

    if(n_tile32 == 0)
    {
        return col;
    }
    return rocke_b_add(b, rocke_b_const_i32(b, (int64_t)(n_tile32 * 32)), col);
}

/* ------------------------------------------------- wave64 cross-lane reduction */

rocke_value_t* rocke_wave64_reduce_max(rocke_ir_builder_t* b, rocke_value_t* v)
{
    /* cur = v
     * for k in range(6):
     *     remote = b.warp_shuffle_xor(cur, 1 << k)
     *     cur = b.fmax(cur, remote)
     * return cur */
    rocke_value_t* cur = v;
    int k;
    for(k = 0; k < 6; ++k)
    {
        rocke_value_t* remote = rocke_b_warp_shuffle_xor(b, cur, 1 << k);
        cur = rocke_b_fmax(b, cur, remote);
    }
    return cur;
}

rocke_value_t* rocke_wave64_reduce_sum(rocke_ir_builder_t* b, rocke_value_t* v)
{
    /* cur = v
     * for k in range(6):
     *     remote = b.warp_shuffle_xor(cur, 1 << k)
     *     cur = b.fadd(cur, remote)
     * return cur */
    rocke_value_t* cur = v;
    int k;
    for(k = 0; k < 6; ++k)
    {
        rocke_value_t* remote = rocke_b_warp_shuffle_xor(b, cur, 1 << k);
        cur = rocke_b_fadd(b, cur, remote);
    }
    return cur;
}

/* ----------------------------------------------- binary search on cu_q */

rocke_value_t* rocke_binary_search_seq_idx_trip_count(rocke_ir_builder_t* b,
                                                      rocke_value_t* num_seqs)
{
    /* bits = b.bitcast(b.sitofp_f32(num_seqs), I32)
     * exponent = b.lshr(bits, b.const_i32(23))
     * return b.smax(b.sub(exponent, b.const_i32(126)), b.const_i32(1)) */
    rocke_value_t* as_f32 = rocke_b_sitofp_f32(b, num_seqs);
    rocke_value_t* bits = rocke_b_bitcast(b, as_f32, rocke_i32());
    rocke_value_t* exponent = rocke_b_lshr(b, bits, rocke_b_const_i32(b, 23));
    rocke_value_t* unbiased = rocke_b_sub(b, exponent, rocke_b_const_i32(b, 126));
    return rocke_b_smax(b, unbiased, rocke_b_const_i32(b, 1));
}

/* The search with a constant trip count (`upper == NULL`) or a runtime one. */
static rocke_value_t* binary_search_seq_idx_impl(rocke_ir_builder_t* b,
                                                 rocke_value_t* cu_q,
                                                 rocke_value_t* q_block_global_idx,
                                                 rocke_value_t* num_seqs,
                                                 int block_q,
                                                 int iterations,
                                                 rocke_value_t* upper,
                                                 bool per_token)
{
    rocke_value_t* bq;
    rocke_iter_arg_t iter_args[2];
    rocke_for_t loop;
    rocke_value_t* left;
    rocke_value_t* right;
    rocke_value_t* done;
    rocke_value_t* mid;
    rocke_value_t* val;
    rocke_value_t* mid_val;
    rocke_value_t* le;
    rocke_value_t* nl;
    rocke_value_t* nr;
    rocke_value_t* yields[2];
    rocke_value_t* res0;

    /* bq = b.const_i32(block_q) */
    bq = rocke_b_const_i32(b, (int64_t)block_q);

    /* loop = b.scf_for_iter(0, iterations, 1,
     *     [("left", 0), ("right", num_seqs)], iv_name="bs_i")
     * Python evaluates args left-to-right: lb, ub, step consts are emitted
     * before the iter_arg init consts. C arg-eval order is unspecified, so
     * hoist lb/ub/step first, then build the iter inits, to pin IR order. */
    {
        rocke_value_t* lb = rocke_b_const_i32(b, 0);
        rocke_value_t* ub = upper != NULL ? upper : rocke_b_const_i32(b, (int64_t)iterations);
        rocke_value_t* step = rocke_b_const_i32(b, 1);
        iter_args[0].name = "left";
        iter_args[0].init = rocke_b_const_i32(b, 0);
        iter_args[1].name = "right";
        iter_args[1].init = num_seqs;
        loop = rocke_b_scf_for_iter(b, lb, ub, step, iter_args, 2, "bs_i", false, true);
    }

    /* with loop as (_iv, (left, right)): */
    rocke_b_region_enter(b, loop.body);
    left = loop.iter_vars[0];
    right = loop.iter_vars[1];

    /* done = b.cmp_ge(left, right)
     * mid = b.div(b.add(left, right), b.const_i32(2)) */
    done = rocke_b_cmp_ge(b, left, right);
    {
        /* Sequence the add before the const so the SSA id order matches Python. */
        rocke_value_t* lr_sum = rocke_b_add(b, left, right);
        mid = rocke_b_div(b, lr_sum, rocke_b_const_i32(b, 2));
    }

    /* val = b.global_load_i32(cu_q, mid) */
    val = rocke_b_global_load_i32(b, cu_q, mid, 4);

    /* if per_token: mid_val = val
     * else: mid_val = b.add(b.div(val, bq), mid) */
    if(per_token)
    {
        mid_val = val;
    }
    else
    {
        mid_val = rocke_b_add(b, rocke_b_div(b, val, bq), mid);
    }

    /* le = b.cmp_le(mid_val, q_block_global_idx)
     * nl = b.select(le, b.add(mid, 1), left)
     * nr = b.select(le, right, mid) */
    le = rocke_b_cmp_le(b, mid_val, q_block_global_idx);
    nl = rocke_b_select(b, le, rocke_b_add(b, mid, rocke_b_const_i32(b, 1)), left);
    nr = rocke_b_select(b, le, right, mid);

    /* b.scf_yield(b.select(done, left, nl), b.select(done, right, nr)) */
    yields[0] = rocke_b_select(b, done, left, nl);
    yields[1] = rocke_b_select(b, done, right, nr);
    rocke_b_scf_yield(b, yields, 2);
    rocke_b_region_leave(b);

    /* return b.sub(loop.results[0], b.const_i32(1)) */
    res0 = (loop.op != NULL) ? loop.op->results[0] : NULL;
    return rocke_b_sub(b, res0, rocke_b_const_i32(b, 1));
}

rocke_value_t* rocke_binary_search_seq_idx(rocke_ir_builder_t* b,
                                           rocke_value_t* cu_q,
                                           rocke_value_t* q_block_global_idx,
                                           rocke_value_t* num_seqs,
                                           int block_q,
                                           int iterations,
                                           bool per_token)
{
    return binary_search_seq_idx_impl(
        b, cu_q, q_block_global_idx, num_seqs, block_q, iterations, NULL, per_token);
}

rocke_value_t* rocke_binary_search_seq_idx_dyn(rocke_ir_builder_t* b,
                                               rocke_value_t* cu_q,
                                               rocke_value_t* q_block_global_idx,
                                               rocke_value_t* num_seqs,
                                               int block_q,
                                               rocke_value_t* iterations,
                                               bool per_token)
{
    return binary_search_seq_idx_impl(
        b, cu_q, q_block_global_idx, num_seqs, block_q, 0, iterations, per_token);
}
