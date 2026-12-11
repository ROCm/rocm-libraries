// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * batchnorm2d_bwd.cpp -- C99 port of the dynamic NCHW BatchNorm2D backward
 * kernels of rocke/instances/common/batchnorm2d.py: the single-launch
 * build_batchnorm2d_bwd_dynamic and the split pair
 * build_batchnorm2d_bwd_split_reduce / build_batchnorm2d_bwd_split_apply.
 *
 * Byte-faithful reproduction of the Python builder-call sequence: every
 * builder call that emits IR is issued in Python's left-to-right evaluation
 * order (no two emitting calls share one C argument list).
 */

#include "rocke/instance_batchnorm2d_bwd.h"

#include <stdio.h>
#include <string.h>

#include "rocke/arena.h"
#include "rocke/error_boundary.hpp" /* ckc::guard_builder boundary shim */
#include "rocke/helper_rocke.core.arch.h"
#include "rocke/helper_rocke.helpers.io.h"
#include "rocke/helper_rocke.helpers.reduction.h"
#include "rocke/helper_rocke.helpers.spec.h"
#include "rocke/helper_rocke.helpers.sweep.h"
#include "rocke/helper_rocke.helpers.tensor_view.h"
#include "rocke/instance_batchnorm2d.h"
#include "rocke/instance_batchnorm2d_bwd_internal.h"
#include "rocke/ir.h"
#include "rocke/ir_internal.h" /* rocke_i_set_err */

/* ------------------------------------------------------------------ *
 * small shared pieces
 * ------------------------------------------------------------------ */

static void bwd_set_reason(char* reason, size_t reason_cap, const char* msg)
{
    rocke_spec_set_reason(reason, reason_cap, msg);
}

rocke_value_t*
    rocke_bn_fadd_combine(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c, void* user)
{
    (void)user;
    return rocke_b_fadd(b, a, c);
}

/* b.param(name, PtrType(t, "global"), noalias=True, [readonly|writeonly]=True, [align=16]). */
rocke_value_t* rocke_bn_ptr_param(
    rocke_ir_builder_t* b, const char* name, const rocke_type_t* elem, int access, int align)
{
    rocke_param_opts_t opts;
    memset(&opts, 0, sizeof opts);
    opts.noalias = true;
    opts.noalias_set = true;
    if(access == ROCKE_BN_PARAM_READONLY || access == ROCKE_BN_PARAM_NOT_READONLY)
    {
        opts.readonly = (access == ROCKE_BN_PARAM_READONLY);
        opts.readonly_set = true;
    }
    else if(access == ROCKE_BN_PARAM_WRITEONLY)
    {
        opts.writeonly = true;
        opts.writeonly_set = true;
    }
    if(align > 0)
    {
        opts.align = align;
        opts.align_set = true;
    }
    return rocke_b_param(b, name, rocke_ptr_type(b, elem, "global"), &opts);
}

/* _bwd_coefs(b, s1, s2, scale, mean, invstd, m_f) -> (a, k2, k3). */
void rocke_bn_bwd_coefs(rocke_ir_builder_t* b,
                        rocke_value_t* s1,
                        rocke_value_t* s2,
                        rocke_value_t* scale,
                        rocke_value_t* mean,
                        rocke_value_t* invstd,
                        rocke_value_t* m_f,
                        rocke_value_t* out[3])
{
    rocke_value_t *one, *inv_m, *a, *t0, *t1, *k2, *k3;
    (void)mean;
    one = rocke_b_const_f32(b, 1.0);
    inv_m = rocke_b_fdiv(b, one, m_f);
    a = rocke_b_fmul(b, scale, invstd);
    t0 = rocke_b_fmul(b, a, invstd);
    t1 = rocke_b_fmul(b, s2, inv_m);
    k2 = rocke_b_fmul(b, t0, t1);
    t1 = rocke_b_fmul(b, s1, inv_m);
    k3 = rocke_b_fmul(b, a, t1);
    out[0] = a;
    out[1] = k2;
    out[2] = k3;
}

/* _bwd_block_sums: block-wide sums of two per-thread f32 partials. */
static void bwd_block_sums(rocke_ir_builder_t* b,
                           int block_size,
                           bool fast_reduce,
                           int wave_size,
                           rocke_value_t* s1,
                           rocke_value_t* s2,
                           rocke_value_t* lds_a,
                           rocke_value_t* lds_c,
                           rocke_value_t* tid,
                           rocke_value_t** t1,
                           rocke_value_t** t2)
{
    if(fast_reduce)
    {
        *t1 = rocke_block_lds_reduce_with_wave_prologue(
            b, s1, lds_a, tid, block_size, ROCKE_REDUCE_SUM, wave_size);
        *t2 = rocke_block_lds_reduce_with_wave_prologue(
            b, s2, lds_c, tid, block_size, ROCKE_REDUCE_SUM, wave_size);
        return;
    }
    (void)rocke_block_lds_reduce_pair(
        b, s1, s2, lds_a, lds_c, tid, block_size, ROCKE_REDUCE_SUM, ROCKE_REDUCE_SUM, t1, t2);
}

/* row_of(og): NG == 1 -> og; else og * NG + lidihw; row = n * C + channel. */
typedef struct bwd_rows
{
    int ng;
    rocke_value_t* lidihw;
    rocke_value_t* p_c;
    rocke_value_t* channel;
} bwd_rows_t;

static rocke_value_t* bwd_row_of(rocke_ir_builder_t* b, const bwd_rows_t* r, rocke_value_t* og)
{
    rocke_value_t* n_rt = og;
    if(r->ng != 1)
    {
        rocke_value_t* c = rocke_b_const_i32(b, r->ng);
        n_rt = rocke_b_add(b, rocke_b_mul(b, og, c), r->lidihw);
    }
    return rocke_b_add(b, rocke_b_mul(b, n_rt, r->p_c), r->channel);
}

/* Shared inputs of _bwd_accumulate / _bwd_apply_rows. */
typedef struct bwd_sweep
{
    int vec;
    const char* dtype;
    const char* dy_dtype; /* bn_out_dtype(spec): the dY stream dtype */
    rocke_value_t *X, *dY, *dX;
    const rocke_tensor_view_t *x_view, *dy_view, *dx_view;
    rocke_value_t* HW;
    rocke_value_t* mean_c;
    rocke_value_t* invstd_c;
    rocke_value_t* tid_row;
    int threads;
    rocke_value_t *n_begin, *n_end;
    const bwd_rows_t* rows;
    rocke_value_t* hw_lo;
    rocke_value_t* length;
    rocke_value_t* seg_last;
    const char* iv_prefix;
} bwd_sweep_t;

typedef struct bwd_acc_ctx
{
    const bwd_sweep_t* s;
    const rocke_tile_window_t* dy_tile;
} bwd_acc_ctx_t;

static void bwd_acc_body(rocke_ir_builder_t* b,
                         rocke_value_t* n_off,
                         rocke_value_t* const* x_scalars,
                         int vec,
                         rocke_value_t* const* iter_vars,
                         int num_iter_vars,
                         rocke_value_t** new_iter_vals,
                         void* user)
{
    bwd_acc_ctx_t* ctx = (bwd_acc_ctx_t*)user;
    rocke_value_t* dys[8];
    rocke_value_t* prods[8];
    rocke_value_t* li[2];
    rocke_value_t* part;
    int i;
    (void)num_iter_vars;

    li[0] = rocke_b_const_i32(b, 0);
    li[1] = n_off;
    rocke_tile_window_load_vec_as_f32(b, ctx->dy_tile, li, 2, vec, dys);
    for(i = 0; i < vec; ++i)
    {
        rocke_value_t* d = rocke_b_fsub(b, x_scalars[i], ctx->s->mean_c);
        rocke_value_t* xh = rocke_b_fmul(b, d, ctx->s->invstd_c);
        prods[i] = rocke_b_fmul(b, dys[i], xh);
    }
    part = rocke_tree_reduce(b, rocke_bn_fadd_combine, NULL, dys, vec);
    new_iter_vals[0] = rocke_b_fadd(b, iter_vars[0], part);
    part = rocke_tree_reduce(b, rocke_bn_fadd_combine, NULL, prods, vec);
    new_iter_vals[1] = rocke_b_fadd(b, iter_vars[1], part);
}

/* _bwd_accumulate: per-thread (sum(dy), sum(dy * xhat)) over rows
 * n_begin .. n_end, each swept over [hw_lo, hw_lo + length). */
static void bwd_accumulate(rocke_ir_builder_t* b, const bwd_sweep_t* s, rocke_value_t* out[2])
{
    rocke_iter_arg_t outer_args[2];
    rocke_for_t for_op;
    rocke_value_t* step;
    char iv_n[64];
    char iv_hw[64];
    int VEC = s->vec;
    int tc;

    snprintf(iv_n, sizeof iv_n, "%s_n", s->iv_prefix);
    snprintf(iv_hw, sizeof iv_hw, "%s_hw", s->iv_prefix);

    step = rocke_b_const_i32(b, 1);
    outer_args[0].name = "s_dy";
    outer_args[0].init = rocke_b_const_f32(b, 0.0);
    outer_args[1].name = "s_dyx";
    outer_args[1].init = rocke_b_const_f32(b, 0.0);
    for_op = rocke_b_scf_for_iter(b, s->n_begin, s->n_end, step, outer_args, 2, iv_n, false, true);
    rocke_b_region_enter(b, for_op.body);
    {
        rocke_value_t* row_n = bwd_row_of(b, s->rows, for_op.iv);
        rocke_tile_window_t x_tile, dy_tile;
        rocke_iter_arg_t inner_args[2];
        rocke_sweep_dynamic_result_t res;
        rocke_value_t *s1, *s2;
        rocke_value_t* new_vals[2];
        bwd_acc_ctx_t actx;
        int lengths2[2] = {1, 1};
        rocke_value_t* origin[2];

        origin[0] = row_n;
        origin[1] = s->hw_lo;
        rocke_make_tile_window(&x_tile, s->x_view, lengths2, origin, 2);
        rocke_make_tile_window(&dy_tile, s->dy_view, lengths2, origin, 2);

        inner_args[0].name = "s_dy_in";
        inner_args[0].init = for_op.iter_vars[0];
        inner_args[1].name = "s_dyx_in";
        inner_args[1].init = for_op.iter_vars[1];
        actx.s = s;
        actx.dy_tile = &dy_tile;
        res = rocke_sweep_row_chunks_dynamic(b,
                                             &x_tile,
                                             s->tid_row,
                                             s->threads,
                                             VEC,
                                             s->length,
                                             inner_args,
                                             2,
                                             NULL,
                                             bwd_acc_body,
                                             &actx,
                                             iv_hw);
        s1 = res.final_iter_vals[0];
        s2 = res.final_iter_vals[1];

        for(tc = 0; tc < VEC; ++tc)
        {
            rocke_value_t* c_off = rocke_b_const_i32(b, tc * s->threads);
            rocke_value_t* idx_col
                = rocke_b_add(b, rocke_b_add(b, res.main_elems_per_row, c_off), s->tid_row);
            rocke_value_t* valid = rocke_b_cmp_lt(b, idx_col, s->length);
            rocke_value_t* idx_safe = rocke_b_smin(b, idx_col, s->seg_last);
            rocke_value_t* base = rocke_b_mul(b, row_n, s->HW);
            rocke_value_t* flat = rocke_b_add(b, rocke_b_add(b, base, s->hw_lo), idx_safe);
            rocke_value_t* x_raw = rocke_b_load_scalar_as_f32(b, s->X, flat, s->dtype);
            rocke_value_t* dy_raw = rocke_b_load_scalar_as_f32(b, s->dY, flat, s->dy_dtype);
            rocke_value_t* zero = rocke_b_const_f32(b, 0.0);
            rocke_value_t* dy_m = rocke_b_select(b, valid, dy_raw, zero);
            rocke_value_t *d, *xh;
            s1 = rocke_b_fadd(b, s1, dy_m);
            d = rocke_b_fsub(b, x_raw, s->mean_c);
            xh = rocke_b_fmul(b, d, s->invstd_c);
            s2 = rocke_b_fadd(b, s2, rocke_b_fmul(b, dy_m, xh));
        }
        new_vals[0] = s1;
        new_vals[1] = s2;
        rocke_b_scf_yield(b, new_vals, 2);
    }
    rocke_b_region_leave(b);
    out[0] = for_op.op->results[0];
    out[1] = for_op.op->results[1];
}

/* dx_of(x, dy) = (a * dy - k2 * (x - mean)) - k3. */
static rocke_value_t* bwd_dx_of(rocke_ir_builder_t* b,
                                rocke_value_t* const coefs[3],
                                rocke_value_t* mean_c,
                                rocke_value_t* x,
                                rocke_value_t* dy)
{
    rocke_value_t* t_a = rocke_b_fmul(b, coefs[0], dy);
    rocke_value_t* d = rocke_b_fsub(b, x, mean_c);
    rocke_value_t* t_k2 = rocke_b_fmul(b, coefs[1], d);
    return rocke_b_fsub(b, rocke_b_fsub(b, t_a, t_k2), coefs[2]);
}

typedef struct bwd_apply_ctx
{
    const bwd_sweep_t* s;
    rocke_value_t* const* coefs;
    const rocke_tile_window_t* x_tile;
    const rocke_tile_window_t* dy_tile;
} bwd_apply_ctx_t;

static void bwd_apply_body(
    rocke_ir_builder_t* b, rocke_value_t* n_off, rocke_value_t** out, int vec, void* user)
{
    bwd_apply_ctx_t* ctx = (bwd_apply_ctx_t*)user;
    rocke_value_t* xs[8];
    rocke_value_t* dys[8];
    rocke_value_t* li[2];
    int i;

    li[0] = rocke_b_const_i32(b, 0);
    li[1] = n_off;
    rocke_tile_window_load_vec_as_f32(b, ctx->x_tile, li, 2, vec, xs);
    li[0] = rocke_b_const_i32(b, 0);
    li[1] = n_off;
    rocke_tile_window_load_vec_as_f32(b, ctx->dy_tile, li, 2, vec, dys);
    for(i = 0; i < vec; ++i)
    {
        out[i] = bwd_dx_of(b, ctx->coefs, ctx->s->mean_c, xs[i], dys[i]);
    }
}

/* _bwd_apply_rows: write dx for rows n_begin .. n_end of one channel. */
static void
    bwd_apply_rows(rocke_ir_builder_t* b, const bwd_sweep_t* s, rocke_value_t* const coefs[3])
{
    int VEC = s->vec;
    int chunk = s->threads * VEC;
    rocke_value_t *c_chunk, *trip_count, *main_elems, *step;
    rocke_for_t outer;
    char iv_n[64];
    char iv_hw[64];
    int tc;

    snprintf(iv_n, sizeof iv_n, "%s_n2", s->iv_prefix);
    snprintf(iv_hw, sizeof iv_hw, "%s_hw2", s->iv_prefix);

    c_chunk = rocke_b_const_i32(b, chunk);
    trip_count = rocke_b_div(b, s->length, c_chunk);
    c_chunk = rocke_b_const_i32(b, chunk);
    main_elems = rocke_b_mul(b, trip_count, c_chunk);

    step = rocke_b_const_i32(b, 1);
    outer = rocke_b_scf_for(b, s->n_begin, s->n_end, step, iv_n);
    rocke_b_region_enter(b, outer.body);
    {
        rocke_value_t* row_n = bwd_row_of(b, s->rows, outer.iv);
        rocke_tile_window_t x_tile, dy_tile, dx_tile;
        bwd_apply_ctx_t actx;
        int lengths2[2] = {1, 1};
        rocke_value_t* origin[2];

        origin[0] = row_n;
        origin[1] = s->hw_lo;
        rocke_make_tile_window(&x_tile, s->x_view, lengths2, origin, 2);
        rocke_make_tile_window(&dy_tile, s->dy_view, lengths2, origin, 2);
        rocke_make_tile_window(&dx_tile, s->dx_view, lengths2, origin, 2);

        actx.s = s;
        actx.coefs = coefs;
        actx.x_tile = &x_tile;
        actx.dy_tile = &dy_tile;
        rocke_pass2_row_chunks_dynamic(b,
                                       &dx_tile,
                                       s->tid_row,
                                       s->threads,
                                       VEC,
                                       main_elems,
                                       trip_count,
                                       NULL,
                                       bwd_apply_body,
                                       &actx,
                                       iv_hw);
        for(tc = 0; tc < VEC; ++tc)
        {
            rocke_value_t* c_off = rocke_b_const_i32(b, tc * s->threads);
            rocke_value_t* idx_col = rocke_b_add(b, rocke_b_add(b, main_elems, c_off), s->tid_row);
            rocke_if_t iff = rocke_b_scf_if(b, rocke_b_cmp_lt(b, idx_col, s->length));
            rocke_b_region_enter(b, iff.then_region);
            {
                rocke_value_t* base = rocke_b_mul(b, row_n, s->HW);
                rocke_value_t* flat = rocke_b_add(b, rocke_b_add(b, base, s->hw_lo), idx_col);
                rocke_value_t* x_raw = rocke_b_load_scalar_as_f32(b, s->X, flat, s->dtype);
                rocke_value_t* dy_raw = rocke_b_load_scalar_as_f32(b, s->dY, flat, s->dy_dtype);
                rocke_value_t* dx = bwd_dx_of(b, coefs, s->mean_c, x_raw, dy_raw);
                rocke_b_store_scalar_from_f32(b, s->dX, flat, dx, s->dtype);
            }
            rocke_b_region_leave(b);
        }
    }
    rocke_b_region_leave(b);
}

/* ------------------------------------------------------------------ *
 * B1: single-launch backward
 * ------------------------------------------------------------------ */

rocke_batchnorm2d_bwd_spec_t rocke_batchnorm2d_bwd_spec_default(void)
{
    rocke_batchnorm2d_bwd_spec_t s;
    s.block_size = 256;
    s.vec = 4;
    s.dtype = "f16";
    s.out_dtype = "";
    s.channels_per_block = 1;
    s.n_groups = 1;
    s.fast_reduce = false;
    s.wave_size = 64;
    s.dynamic = true;
    s.name = "rocke_batchnorm2d_bwd";
    s.reg_chunks = 0;
    s.ragged = false;
    s.recompute_stats = false;
    return s;
}

rocke_status_t rocke_batchnorm2d_bwd_kernel_name(const rocke_batchnorm2d_bwd_spec_t* spec,
                                                 char* out,
                                                 size_t out_cap)
{
    char part_b[32], part_v[32], part_cpb[32], part_ng[32], part_k[32];
    const char* parts[6];
    char out_flag[16];
    const char* flag_names[5] = {"rg", "fr", "rs", "dyn", out_flag};
    int flag_on[5];

    if(spec == NULL || out == NULL)
    {
        return ROCKE_ERR_VALUE;
    }
    snprintf(part_b, sizeof part_b, "b%d", spec->block_size);
    snprintf(part_v, sizeof part_v, "v%d", spec->vec);
    part_cpb[0] = '\0';
    part_ng[0] = '\0';
    part_k[0] = '\0';
    if(spec->channels_per_block != 1)
    {
        snprintf(part_cpb, sizeof part_cpb, "cpb%d", spec->channels_per_block);
    }
    if(spec->n_groups != 1)
    {
        snprintf(part_ng, sizeof part_ng, "ng%d", spec->n_groups);
    }
    parts[0] = spec->dtype;
    parts[1] = part_b;
    parts[2] = part_v;
    parts[3] = part_cpb;
    parts[4] = part_ng;
    if(spec->reg_chunks)
    {
        snprintf(part_k, sizeof part_k, "k%d", spec->reg_chunks);
    }
    parts[5] = part_k;
    flag_on[0] = spec->ragged ? 1 : 0;
    flag_on[1] = spec->fast_reduce ? 1 : 0;
    flag_on[2] = spec->recompute_stats ? 1 : 0;
    flag_on[3] = spec->dynamic ? 1 : 0;
    flag_on[4]
        = rocke_bn_out_name_flag(spec->dtype, spec->out_dtype, true, out_flag, sizeof out_flag);
    return rocke_kernel_name_join(spec->name, parts, 6, flag_names, flag_on, 5, out, out_cap, NULL);
}

/* validate_io(IOSpecRule(dtype, block_size, vec, allowed_dtypes=(f16, bf16, f32),
 * allowed_vecs=vecs)) with an arena-owned reject reason copied out. */
static bool bwd_validate_io(const char* dtype,
                            int block_size,
                            int vec,
                            const int* vecs,
                            size_t num_vecs,
                            char* reason,
                            size_t reason_cap)
{
    static const char* const kDtypes[3] = {"f16", "bf16", "f32"};
    rocke_io_spec_rule_t rule;
    rocke_arena_t arena;
    const char* why = NULL;
    int ok;

    rocke_io_spec_rule_init(&rule, dtype, block_size, vec);
    rule.allowed_dtypes = kDtypes;
    rule.num_allowed_dtypes = 3;
    rule.allowed_vecs = vecs;
    rule.num_allowed_vecs = num_vecs;
    if(rocke_arena_init(&arena, 4096) != ROCKE_OK)
    {
        bwd_set_reason(reason, reason_cap, "arena init failed");
        return false;
    }
    ok = rocke_validate_io(&arena, &rule, &why);
    if(!ok)
    {
        bwd_set_reason(reason, reason_cap, why != NULL ? why : "validate_io failed");
    }
    rocke_arena_destroy(&arena);
    return ok != 0;
}

bool rocke_batchnorm2d_is_valid_bwd_spec(const rocke_batchnorm2d_bwd_spec_t* spec,
                                         const char* arch,
                                         char* reason,
                                         size_t reason_cap)
{
    static const int kVecsF32[2] = {2, 4};
    static const int kVecs16[3] = {2, 4, 8};
    /* register-cached form: vec 1 admitted too */
    static const int kVecsF32Cached[3] = {1, 2, 4};
    static const int kVecs16Cached[4] = {1, 2, 4, 8};
    const rocke_archtarget_t* target;
    const char* why;
    const int* vecs;
    size_t num_vecs;
    bool f32;

    if(reason != NULL && reason_cap > 0)
    {
        reason[0] = '\0';
    }
    if(spec == NULL)
    {
        bwd_set_reason(reason, reason_cap, "null spec");
        return false;
    }
    if(!rocke_bn_wave_size_ok(spec->wave_size))
    {
        bwd_set_reason(reason, reason_cap, "wave_size must be a positive power of two");
        return false;
    }
    why = rocke_bn_out_dtype_error(spec->dtype, spec->out_dtype);
    if(why != NULL)
    {
        bwd_set_reason(reason, reason_cap, why);
        return false;
    }
    target = rocke_archtarget_from_gfx(arch != NULL ? arch : "gfx950");
    if(target == NULL)
    {
        bwd_set_reason(reason, reason_cap, "unknown arch");
        return false;
    }
    if(spec->channels_per_block <= 0 || spec->n_groups <= 0)
    {
        bwd_set_reason(reason, reason_cap, "channels_per_block / n_groups must be positive");
        return false;
    }
    if(spec->block_size % spec->n_groups != 0)
    {
        bwd_set_reason(reason, reason_cap, "block_size not divisible by n_groups");
        return false;
    }
    if(spec->fast_reduce && spec->block_size % spec->wave_size != 0)
    {
        bwd_set_reason(
            reason, reason_cap, "fast_reduce requires block_size divisible by wave_size");
        return false;
    }
    f32 = spec->dtype != NULL && strcmp(spec->dtype, "f32") == 0;
    vecs = f32 ? kVecsF32 : kVecs16;
    num_vecs = f32 ? 2 : 3;
    if(spec->reg_chunks)
    {
        vecs = f32 ? kVecsF32Cached : kVecs16Cached;
        num_vecs = f32 ? 3 : 4;
        if(!rocke_bn_reg_chunks_ok(spec->reg_chunks))
        {
            bwd_set_reason(reason, reason_cap, ROCKE_BN_REG_CHUNKS_REASON);
            return false;
        }
        if(spec->channels_per_block != 1 || spec->n_groups != 1)
        {
            bwd_set_reason(
                reason, reason_cap, "register-cached backward is one channel per CTA, one group");
            return false;
        }
        if(spec->block_size % spec->wave_size != 0)
        {
            bwd_set_reason(reason, reason_cap, "block_size must be a wave multiple");
            return false;
        }
    }
    else if(spec->ragged)
    {
        bwd_set_reason(reason, reason_cap, "ragged applies to the register-cached backward only");
        return false;
    }
    if(!bwd_validate_io(
           spec->dtype, spec->block_size, spec->vec, vecs, num_vecs, reason, reason_cap))
    {
        return false;
    }
    if(spec->block_size > rocke_archtarget_max_threads_per_block(target))
    {
        bwd_set_reason(reason, reason_cap, "block_size exceeds max_threads_per_block");
        return false;
    }
    if(!rocke_archtarget_fits_lds(target,
                                  (long)(spec->recompute_stats ? 5 : 2) * spec->block_size * 4))
    {
        bwd_set_reason(reason, reason_cap, "LDS budget exceeded");
        return false;
    }
    return true;
}

bool rocke_batchnorm2d_bwd_cached_admits(const rocke_batchnorm2d_bwd_spec_t* spec,
                                         long long n,
                                         long long c,
                                         long long h,
                                         long long w,
                                         char* reason,
                                         size_t reason_cap)
{
    if(spec == NULL)
    {
        bwd_set_reason(reason, reason_cap, "null spec");
        return false;
    }
    return rocke_bn_cached_admits(spec->ragged,
                                  spec->vec,
                                  spec->reg_chunks,
                                  spec->block_size,
                                  n,
                                  c,
                                  h,
                                  w,
                                  reason,
                                  reason_cap);
}

rocke_status_t
    rocke_batchnorm2d_bwd_grid(int c, const rocke_batchnorm2d_bwd_spec_t* spec, int out[3])
{
    if(spec == NULL || out == NULL || spec->channels_per_block <= 0)
    {
        return ROCKE_ERR_VALUE;
    }
    out[0] = c / spec->channels_per_block;
    out[1] = 1;
    out[2] = 1;
    return ROCKE_OK;
}

/* Two LDS f32[BS] buffers named lds_s1 / lds_s2. */
static void bwd_lds_pair(rocke_ir_builder_t* b, int bs, rocke_value_t** a, rocke_value_t** c)
{
    rocke_tensor_view_t va, vc;
    int shape[1] = {bs};
    rocke_make_lds_view(b, &va, rocke_f32(), shape, 1, "lds_s1", NULL);
    rocke_make_lds_view(b, &vc, rocke_f32(), shape, 1, "lds_s2", NULL);
    *a = va.base;
    *c = vc.base;
}

/* _bwd_block_sums4: block-wide sums of four per-thread f32 partials in ONE
 * reduction round (result on every lane). fast_reduce: the four wave
 * butterflies, one barrier, then every thread adds the per-wave partials;
 * otherwise two paired LDS trees. */
static void bwd_block_sums4(rocke_ir_builder_t* b,
                            int block_size,
                            bool fast_reduce,
                            int wave_size,
                            rocke_value_t* const vals[4],
                            rocke_value_t* const lds[4],
                            rocke_value_t* tid,
                            rocke_value_t* out[4])
{
    if(fast_reduce)
    {
        rocke_bn_wave_block_sums(b, block_size, wave_size, 4, vals, lds, tid, out);
        return;
    }
    (void)rocke_block_lds_reduce_pair(b,
                                      vals[0],
                                      vals[1],
                                      lds[0],
                                      lds[1],
                                      tid,
                                      block_size,
                                      ROCKE_REDUCE_SUM,
                                      ROCKE_REDUCE_SUM,
                                      &out[0],
                                      &out[1]);
    (void)rocke_block_lds_reduce_pair(b,
                                      vals[2],
                                      vals[3],
                                      lds[2],
                                      lds[3],
                                      tid,
                                      block_size,
                                      ROCKE_REDUCE_SUM,
                                      ROCKE_REDUCE_SUM,
                                      &out[2],
                                      &out[3]);
}

/* Per-chunk body of the fused-statistics sweep: shifted sum / sum of squares
 * (same op sequence as the dynamic training pass 1). `user` is the shift. */
static void bwd_rs_pass1_body(rocke_ir_builder_t* b,
                              rocke_value_t* n_off,
                              rocke_value_t* const* x_scalars,
                              int vec,
                              rocke_value_t* const* iter_vars,
                              int num_iter_vars,
                              rocke_value_t** new_iter_vals,
                              void* user)
{
    rocke_value_t* shift = (rocke_value_t*)user;
    rocke_value_t* ds[8];
    rocke_value_t* sq[8];
    rocke_value_t* part;
    int i;
    (void)n_off;
    (void)num_iter_vars;

    if(vec > 8)
    {
        return;
    }
    for(i = 0; i < vec; ++i)
    {
        ds[i] = rocke_b_fsub(b, x_scalars[i], shift);
    }
    for(i = 0; i < vec; ++i)
    {
        sq[i] = rocke_b_fmul(b, ds[i], ds[i]);
    }
    part = rocke_tree_reduce(b, rocke_bn_fadd_combine, NULL, ds, vec);
    new_iter_vals[0] = rocke_b_fadd(b, iter_vars[0], part);
    part = rocke_tree_reduce(b, rocke_bn_fadd_combine, NULL, sq, vec);
    new_iter_vals[1] = rocke_b_fadd(b, iter_vars[1], part);
}

/* _bwd_recompute_stats: statistics of one channel computed inside the
 * backward CTA, (mean, inv_std) on every lane. The same shifted-sum /
 * Welford-merge reduction as the dynamic training kernel. */
static void bwd_recompute_stats(rocke_ir_builder_t* b,
                                const rocke_batchnorm2d_bwd_spec_t* spec,
                                rocke_value_t* X,
                                const rocke_tensor_view_t* x_view,
                                rocke_value_t* channel,
                                rocke_value_t* HW,
                                rocke_value_t* tid,
                                rocke_value_t* tid_row,
                                int hw_threads,
                                rocke_value_t* n_trip,
                                const bwd_rows_t* rows,
                                rocke_value_t* const lds3[3],
                                rocke_value_t* eps,
                                rocke_value_t** out_mean,
                                rocke_value_t** out_inv_std)
{
    int VEC = spec->vec;
    int tc;
    rocke_value_t *shift, *lo, *step, *c;
    rocke_iter_arg_t outer_args[3];
    rocke_for_t for_op;
    rocke_value_t *sum_p, *sumsq_p, *tail_count_p;
    rocke_value_t *trip_count, *main_total, *count_val, *count_safe, *mean_p, *m2_p, *t;
    rocke_value_t *mean = NULL, *var = NULL;

    shift = rocke_bn_channel_shift(b, spec->dtype, X, channel, HW);

    lo = rocke_b_const_i32(b, 0);
    step = rocke_b_const_i32(b, 1);
    outer_args[0].name = "sum_p";
    outer_args[0].init = rocke_b_const_f32(b, 0.0);
    outer_args[1].name = "sumsq_p";
    outer_args[1].init = rocke_b_const_f32(b, 0.0);
    outer_args[2].name = "tail_count_p";
    outer_args[2].init = rocke_b_const_f32(b, 0.0);
    for_op = rocke_b_scf_for_iter(b, lo, n_trip, step, outer_args, 3, "rs_n", false, true);
    rocke_b_region_enter(b, for_op.body);
    {
        rocke_value_t* row_n = bwd_row_of(b, rows, for_op.iv);
        rocke_tile_window_t x_tile_n;
        rocke_iter_arg_t inner_args[2];
        rocke_sweep_dynamic_result_t res;
        rocke_value_t *sp, *sqp, *tcp;
        rocke_value_t* new_vals[3];
        int lengths2[2] = {1, 1};
        rocke_value_t* origin[2];

        origin[0] = row_n;
        origin[1] = rocke_b_const_i32(b, 0);
        rocke_make_tile_window(&x_tile_n, x_view, lengths2, origin, 2);

        inner_args[0].name = "sum_p_rs";
        inner_args[0].init = for_op.iter_vars[0];
        inner_args[1].name = "sumsq_p_rs";
        inner_args[1].init = for_op.iter_vars[1];
        res = rocke_sweep_row_chunks_dynamic(b,
                                             &x_tile_n,
                                             tid_row,
                                             hw_threads,
                                             VEC,
                                             HW,
                                             inner_args,
                                             2,
                                             NULL,
                                             bwd_rs_pass1_body,
                                             shift,
                                             "rs_hw");
        sp = res.final_iter_vals[0];
        sqp = res.final_iter_vals[1];
        tcp = for_op.iter_vars[2];
        for(tc = 0; tc < VEC; ++tc)
        {
            rocke_value_t *c_off, *idx_col, *valid, *idx_safe, *flat, *x_raw, *d, *zero_f,
                *x_masked;
            rocke_value_t *one_f, *valid_f;
            c_off = rocke_b_const_i32(b, tc * hw_threads);
            idx_col = rocke_b_add(b, res.main_elems_per_row, c_off);
            idx_col = rocke_b_add(b, idx_col, tid_row);
            valid = rocke_b_cmp_lt(b, idx_col, HW);
            c = rocke_b_const_i32(b, 1);
            idx_safe = rocke_b_smin(b, idx_col, rocke_b_sub(b, HW, c));
            flat = rocke_b_add(b, rocke_b_mul(b, row_n, HW), idx_safe);
            x_raw = rocke_b_load_scalar_as_f32(b, X, flat, spec->dtype);
            d = rocke_b_fsub(b, x_raw, shift);
            zero_f = rocke_b_const_f32(b, 0.0);
            x_masked = rocke_b_select(b, valid, d, zero_f);
            one_f = rocke_b_const_f32(b, 1.0);
            zero_f = rocke_b_const_f32(b, 0.0);
            valid_f = rocke_b_select(b, valid, one_f, zero_f);
            sp = rocke_b_fadd(b, sp, x_masked);
            sqp = rocke_b_fadd(b, sqp, rocke_b_fmul(b, x_masked, x_masked));
            tcp = rocke_b_fadd(b, tcp, valid_f);
        }
        new_vals[0] = sp;
        new_vals[1] = sqp;
        new_vals[2] = tcp;
        rocke_b_scf_yield(b, new_vals, 3);
    }
    rocke_b_region_leave(b);
    sum_p = for_op.op->results[0];
    sumsq_p = for_op.op->results[1];
    tail_count_p = for_op.op->results[2];

    c = rocke_b_const_i32(b, hw_threads * VEC);
    trip_count = rocke_b_div(b, HW, c);
    c = rocke_b_const_i32(b, VEC);
    t = rocke_b_mul(b, trip_count, c);
    main_total = rocke_b_mul(b, n_trip, t);
    count_val = rocke_b_fadd(b, rocke_b_sitofp_f32(b, main_total), tail_count_p);
    count_safe = rocke_b_fmax(b, count_val, rocke_b_const_f32(b, 1.0));
    mean_p = rocke_b_fdiv(b, sum_p, count_safe);
    m2_p = rocke_b_fsub(b, sumsq_p, rocke_b_fmul(b, mean_p, sum_p));
    if(spec->fast_reduce)
    {
        rocke_welford_block_reduce_stable_wave_prologue(b,
                                                        mean_p,
                                                        m2_p,
                                                        count_val,
                                                        lds3[0],
                                                        lds3[1],
                                                        lds3[2],
                                                        tid,
                                                        spec->block_size,
                                                        spec->wave_size,
                                                        &mean,
                                                        &var);
    }
    else
    {
        rocke_welford_block_reduce_stable(b,
                                          mean_p,
                                          m2_p,
                                          count_val,
                                          lds3[0],
                                          lds3[1],
                                          lds3[2],
                                          tid,
                                          spec->block_size,
                                          &mean,
                                          &var);
    }
    *out_mean = rocke_b_fadd(b, mean, shift);
    *out_inv_std = rocke_b_rsqrt(b, rocke_b_fadd(b, var, eps));
}

/* Three LDS f32[BS] buffers lds_mean / lds_m2 / lds_count. */
static void bwd_lds_named(
    rocke_ir_builder_t* b, int bs, const char* const* names, int count, rocke_value_t** out)
{
    int shape[1] = {bs};
    int i;
    for(i = 0; i < count; ++i)
    {
        rocke_tensor_view_t v;
        rocke_make_lds_view(b, &v, rocke_f32(), shape, 1, names[i], NULL);
        out[i] = v.base;
    }
}

/* ------------------------------------------------------------------ *
 * register-cached kernels (shared with batchnorm2d.cpp's
 * build_batchnorm2d_train_cached mirror)
 * ------------------------------------------------------------------ */

void rocke_bn_wave_block_sums(rocke_ir_builder_t* b,
                              int block_size,
                              int wave_size,
                              int count,
                              rocke_value_t* const* vals,
                              rocke_value_t* const* lds,
                              rocke_value_t* tid,
                              rocke_value_t** out)
{
    int warps = block_size / wave_size;
    int q, w;
    rocke_value_t *warp, *lane, *c;
    rocke_value_t* parts[4];
    if(count < 1 || count > 4)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "rocke_bn_wave_block_sums: count %d", count);
        return;
    }
    for(q = 0; q < count; ++q)
    {
        parts[q] = rocke_warp_xor_reduce(b, vals[q], ROCKE_REDUCE_SUM, wave_size);
    }
    if(warps == 1)
    {
        for(q = 0; q < count; ++q)
        {
            out[q] = parts[q];
        }
        return;
    }
    c = rocke_b_const_i32(b, wave_size);
    warp = rocke_b_div(b, tid, c);
    c = rocke_b_const_i32(b, wave_size);
    lane = rocke_b_mod(b, tid, c);
    {
        rocke_value_t* z = rocke_b_const_i32(b, 0);
        rocke_value_t* cond = rocke_b_cmp_eq(b, lane, z);
        rocke_if_t iff = rocke_b_scf_if(b, cond);
        rocke_b_region_enter(b, iff.then_region);
        for(q = 0; q < count; ++q)
        {
            rocke_b_smem_store_vN_f32(b, lds[q], &warp, 1, parts[q], 1);
        }
        rocke_b_region_leave(b);
    }
    rocke_b_sync(b);
    for(q = 0; q < count; ++q)
    {
        rocke_value_t* slots[64];
        for(w = 0; w < warps && w < 64; ++w)
        {
            rocke_value_t* at = rocke_b_const_i32(b, w);
            rocke_value_t* v = rocke_b_smem_load_vN_f32(b, lds[q], &at, 1, 1);
            slots[w] = rocke_b_vec_extract(b, v, 0);
        }
        out[q] = rocke_tree_reduce(b, rocke_bn_fadd_combine, NULL, slots, warps);
    }
}

bool rocke_bn_cached_admits(bool ragged,
                            int vec,
                            int reg_chunks,
                            int block_size,
                            long long n,
                            long long c,
                            long long h,
                            long long w,
                            char* reason,
                            size_t reason_cap)
{
    long long hw = h * w;
    long long chunks;
    if(reason != NULL && reason_cap > 0)
    {
        reason[0] = '\0';
    }
    if(vec <= 0)
    {
        bwd_set_reason(reason, reason_cap, "vec must be positive");
        return false;
    }
    if(ragged)
    {
        if(vec == 1)
        {
            bwd_set_reason(reason, reason_cap, "ragged needs vec > 1");
            return false;
        }
        if(hw < vec)
        {
            bwd_set_reason(reason, reason_cap, "H*W below vec");
            return false;
        }
        chunks = n * ((hw + vec - 1) / vec);
    }
    else
    {
        if(hw % vec != 0)
        {
            bwd_set_reason(reason, reason_cap, "H*W not a multiple of vec");
            return false;
        }
        chunks = n * hw / vec;
    }
    if(chunks > (long long)reg_chunks * block_size)
    {
        bwd_set_reason(reason, reason_cap, "channel does not fit the register cache");
        return false;
    }
    if(!rocke_bn_i32_index_fits(n * c * hw, (long long)block_size * vec))
    {
        bwd_set_reason(reason, reason_cap, "element count out of i32 range");
        return false;
    }
    return true;
}

void rocke_bn_cached_geom_init(rocke_ir_builder_t* b,
                               rocke_bn_cached_geom_t* g,
                               bool ragged,
                               int vec,
                               int block_size,
                               rocke_value_t* HW,
                               rocke_value_t* total,
                               rocke_value_t* tid,
                               rocke_value_t* channel,
                               rocke_value_t* p_n,
                               rocke_value_t* p_c)
{
    rocke_value_t* c;
    memset(g, 0, sizeof *g);
    g->ragged = ragged;
    g->vec = vec;
    g->block_size = block_size;
    g->HW = HW;
    g->total = total;
    g->tid = tid;
    g->channel = channel;
    g->p_c = p_c;
    c = rocke_b_const_i32(b, vec);
    g->last_start = rocke_b_sub(b, total, c); /* >= 0: HW % VEC == 0 and HW > 0 */
    if(ragged)
    {
        rocke_value_t* t;
        c = rocke_b_const_i32(b, vec - 1);
        t = rocke_b_add(b, HW, c);
        c = rocke_b_const_i32(b, vec);
        g->chunks_per_row = rocke_b_div(b, t, c);
        g->total_chunks = rocke_b_mul(b, p_n, g->chunks_per_row);
        c = rocke_b_const_i32(b, 1);
        g->last_chunk = rocke_b_sub(b, g->total_chunks, c);
        c = rocke_b_const_i32(b, vec);
        g->last_col = rocke_b_sub(b, HW, c); /* >= 0: H*W >= vec */
    }
}

void rocke_bn_cached_chunk(rocke_ir_builder_t* b,
                           const rocke_bn_cached_geom_t* g,
                           int j,
                           rocke_value_t** valid,
                           rocke_value_t** flat,
                           rocke_value_t* lane_ok[8])
{
    rocke_value_t *c, *n_idx, *col, *f;
    int i;
    for(i = 0; i < 8; ++i)
    {
        lane_ok[i] = NULL;
    }
    if(g->ragged)
    {
        rocke_value_t *q, *qc, *col0, *t, *lead;
        c = rocke_b_const_i32(b, j * g->block_size);
        q = rocke_b_add(b, g->tid, c);
        *valid = rocke_b_cmp_lt(b, q, g->total_chunks);
        qc = rocke_b_smin(b, q, g->last_chunk);
        n_idx = rocke_b_div(b, qc, g->chunks_per_row);
        t = rocke_b_mul(b, n_idx, g->chunks_per_row);
        t = rocke_b_sub(b, qc, t);
        c = rocke_b_const_i32(b, g->vec);
        col0 = rocke_b_mul(b, t, c);
        col = rocke_b_smin(b, col0, g->last_col);
        lead = rocke_b_sub(b, col0, col); /* lanes the previous chunk covered */
        /* lane vec - 1 is always new (lead <= vec - 1) */
        for(i = 0; i < g->vec - 1 && i < 8; ++i)
        {
            c = rocke_b_const_i32(b, i);
            lane_ok[i] = rocke_b_cmp_ge(b, c, lead);
        }
    }
    else
    {
        rocke_value_t *e0, *e;
        c = rocke_b_const_i32(b, j * g->block_size);
        e0 = rocke_b_add(b, g->tid, c);
        c = rocke_b_const_i32(b, g->vec);
        e0 = rocke_b_mul(b, e0, c);
        *valid = rocke_b_cmp_lt(b, e0, g->total);
        e = rocke_b_smin(b, e0, g->last_start);
        n_idx = rocke_b_div(b, e, g->HW);
        col = rocke_b_sub(b, e, rocke_b_mul(b, n_idx, g->HW));
    }
    f = rocke_b_mul(b, n_idx, g->p_c);
    f = rocke_b_add(b, f, g->channel);
    f = rocke_b_mul(b, f, g->HW);
    *flat = rocke_b_add(b, f, col);
}

/* Element width in bytes of a batchnorm I/O dtype (Python's in_bytes /
 * out_bytes / dy_bytes tables). */
static int bn_io_bytes(const char* dtype)
{
    return (dtype != NULL && strcmp(dtype, "f32") == 0) ? 4 : 2;
}

void rocke_bn_cached_load(rocke_ir_builder_t* b,
                          const rocke_bn_cached_geom_t* g,
                          rocke_value_t* ptr,
                          rocke_value_t* flat,
                          const char* dtype,
                          rocke_value_t** out)
{
    int i;
    if(g->vec == 1)
    {
        out[0] = rocke_b_load_scalar_as_f32(b, ptr, flat, dtype);
        return;
    }
    if(g->ragged)
    {
        /* an end-aligned chunk starts anywhere in the row: element alignment only */
        const rocke_type_t* ty = rocke_b_io_ir_type(b, dtype);
        rocke_value_t* v;
        if(ty == NULL)
        {
            return;
        }
        v = rocke_b_global_load_vN(b, ptr, flat, ty, g->vec, bn_io_bytes(dtype));
        for(i = 0; i < g->vec; ++i)
        {
            out[i] = rocke_b_cast_to_f32(b, rocke_b_vec_extract(b, v, i));
        }
        return;
    }
    (void)rocke_b_load_vec_as_f32(b, ptr, flat, dtype, g->vec, out);
}

void rocke_bn_cached_store(rocke_ir_builder_t* b,
                           const rocke_bn_cached_geom_t* g,
                           rocke_value_t* ptr,
                           rocke_value_t* flat,
                           const char* dtype,
                           rocke_value_t* const* vals)
{
    rocke_value_t* packed;
    if(g->vec == 1)
    {
        rocke_b_store_scalar_from_f32(b, ptr, flat, vals[0], dtype);
        return;
    }
    packed = rocke_b_pack_f32_to(b, vals, g->vec, dtype);
    if(g->ragged)
    {
        /* overlapped lanes rewrite the previous chunk's values */
        rocke_b_global_store_vN(b, ptr, flat, packed, g->vec, bn_io_bytes(dtype));
        return;
    }
    rocke_b_store_vec(b, ptr, flat, packed, g->vec);
}

rocke_value_t* rocke_bn_lane_valid(rocke_ir_builder_t* b,
                                   rocke_value_t* valid,
                                   rocke_value_t* const* lane_ok,
                                   int i)
{
    if(lane_ok == NULL || lane_ok[i] == NULL)
    {
        return valid;
    }
    return rocke_b_land(b, valid, lane_ok[i]);
}

/* select(ok_i, v, zero) over `n` values, ok_i = valid and lane i's mask
 * (Python masked()). */
static void bwd_masked(rocke_ir_builder_t* b,
                       rocke_value_t* valid,
                       rocke_value_t* const* lane_ok,
                       rocke_value_t* const* vals,
                       int n,
                       rocke_value_t* zero,
                       rocke_value_t** out)
{
    int i;
    for(i = 0; i < n; ++i)
    {
        rocke_value_t* ok = rocke_bn_lane_valid(b, valid, lane_ok, i);
        out[i] = rocke_b_select(b, ok, vals[i], zero);
    }
}

#define BWD_MAX_CHUNKS ROCKE_BN_MAX_REG_CHUNKS

/* build_batchnorm2d_bwd_cached: register-cached single-pass backward, one CTA
 * per channel; every thread loads its reg_chunks chunks of X and dY up front,
 * everything after is register / LDS work. With recompute_stats the
 * statistics come from the registers too, in the same single reduction round
 * (four shifted sums); otherwise the saved mean / inverse std are loaded. */
static rocke_kernel_def_t* bwd_build_cached(rocke_ir_builder_t* b,
                                            const rocke_batchnorm2d_bwd_spec_t* spec)
{
    static const char* const kLdsA[2] = {"lds_a1", "lds_a2"};
    static const char* const kLdsB[2] = {"lds_b1", "lds_b2"};
    char why[256];
    const rocke_type_t* io_ty;
    const rocke_type_t* out_ty;
    const char* out_dt;
    int BS, VEC, K, j, i;
    bool RS;
    rocke_value_t *X, *dY, *Scale, *Mean = NULL, *InvStd = NULL, *dX, *dScale, *dBias;
    rocke_value_t *p_n, *p_c, *p_h, *p_w, *eps = NULL;
    rocke_value_t *HW, *total, *tid, *channel, *zero;
    rocke_bn_cached_geom_t geom;
    rocke_value_t* lds4[4];
    rocke_value_t* valid[BWD_MAX_CHUNKS];
    rocke_value_t* flats[BWD_MAX_CHUNKS];
    rocke_value_t* lane_ok[BWD_MAX_CHUNKS][8];
    rocke_value_t* xs[BWD_MAX_CHUNKS][8];
    rocke_value_t* dys[BWD_MAX_CHUNKS][8];
    rocke_value_t *mean_c = NULL, *invstd_c = NULL, *scale_c, *m_f, *t1 = NULL, *t2 = NULL;
    rocke_value_t* tmp[8];
    rocke_value_t* msk[8];
    rocke_value_t* coefs[3];

    if(!rocke_batchnorm2d_is_valid_bwd_spec(spec, NULL, why, sizeof why) || !spec->reg_chunks)
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "invalid batchnorm2d cached backward spec: %s",
                        why[0] != '\0' ? why : "reg_chunks == 0");
        return NULL;
    }
    if(spec->reg_chunks > BWD_MAX_CHUNKS || spec->vec > 8)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "invalid batchnorm2d cached backward spec");
        return NULL;
    }
    io_ty = rocke_b_io_ir_type(b, spec->dtype);
    out_dt = rocke_bn_out_dtype(spec->dtype, spec->out_dtype);
    out_ty = rocke_b_io_ir_type(b, out_dt);
    if(io_ty == NULL || out_ty == NULL)
    {
        return NULL;
    }
    BS = spec->block_size;
    VEC = spec->vec;
    K = spec->reg_chunks;
    RS = spec->recompute_stats;

    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", BS);
    X = rocke_bn_ptr_param(b, "X", io_ty, ROCKE_BN_PARAM_READONLY, 16);
    dY = rocke_bn_ptr_param(b, "dY", out_ty, ROCKE_BN_PARAM_READONLY, 16);
    Scale = rocke_bn_ptr_param(b, "Scale", rocke_f32(), ROCKE_BN_PARAM_READONLY, 0);
    if(!RS)
    {
        Mean = rocke_bn_ptr_param(b, "Mean", rocke_f32(), ROCKE_BN_PARAM_READONLY, 0);
        InvStd = rocke_bn_ptr_param(b, "InvStd", rocke_f32(), ROCKE_BN_PARAM_READONLY, 0);
    }
    dX = rocke_bn_ptr_param(b, "dX", io_ty, ROCKE_BN_PARAM_WRITEONLY, 16);
    dScale = rocke_bn_ptr_param(b, "dScale", rocke_f32(), ROCKE_BN_PARAM_WRITEONLY, 0);
    dBias = rocke_bn_ptr_param(b, "dBias", rocke_f32(), ROCKE_BN_PARAM_WRITEONLY, 0);
    p_n = rocke_b_param(b, "N", rocke_i32(), NULL);
    p_c = rocke_b_param(b, "C", rocke_i32(), NULL);
    p_h = rocke_b_param(b, "H", rocke_i32(), NULL);
    p_w = rocke_b_param(b, "W", rocke_i32(), NULL);
    if(RS)
    {
        eps = rocke_b_param(b, "eps", rocke_f32(), NULL);
    }

    HW = rocke_b_mul(b, p_h, p_w);
    total = rocke_b_mul(b, p_n, HW);
    tid = rocke_b_thread_id_x(b);
    channel = rocke_b_block_id_x(b);
    rocke_bn_cached_geom_init(b, &geom, spec->ragged, VEC, BS, HW, total, tid, channel, p_n, p_c);
    bwd_lds_named(b, BS, kLdsA, 2, &lds4[0]);
    bwd_lds_named(b, BS, kLdsB, 2, &lds4[2]);
    zero = rocke_b_const_f32(b, 0.0);

    /* Phase 1: every chunk's address math and loads (clamped, in bounds). */
    for(j = 0; j < K; ++j)
    {
        rocke_bn_cached_chunk(b, &geom, j, &valid[j], &flats[j], lane_ok[j]);
        rocke_bn_cached_load(b, &geom, X, flats[j], spec->dtype, xs[j]);
        rocke_bn_cached_load(b, &geom, dY, flats[j], out_dt, dys[j]);
    }
    if(!RS)
    {
        mean_c = rocke_b_global_load_f32(b, Mean, channel, 4);
        invstd_c = rocke_b_global_load_f32(b, InvStd, channel, 4);
    }
    scale_c = rocke_b_global_load_f32(b, Scale, channel, 4);

    m_f = rocke_b_sitofp_f32(b, total);
    if(RS)
    {
        /* One reduction round over sum(d), sum(d^2), sum(dy), sum(dy * d) of
         * the shifted values d = x - s (s = the channel's first sample). */
        rocke_value_t *shift, *sd, *sq, *sdy, *sdyd, *inv_m, *mean_d, *var;
        rocke_value_t* ds[8];
        rocke_value_t* sums[4];
        rocke_value_t* red[4];
        shift = rocke_bn_channel_shift(b, spec->dtype, X, channel, HW);
        sd = zero;
        sq = zero;
        sdy = zero;
        sdyd = zero;
        for(j = 0; j < K; ++j)
        {
            for(i = 0; i < VEC; ++i)
            {
                ds[i] = rocke_b_fsub(b, xs[j][i], shift);
            }
            bwd_masked(b, valid[j], lane_ok[j], ds, VEC, zero, msk);
            sd = rocke_b_fadd(b, sd, rocke_tree_reduce(b, rocke_bn_fadd_combine, NULL, msk, VEC));
            for(i = 0; i < VEC; ++i)
            {
                tmp[i] = rocke_b_fmul(b, ds[i], ds[i]);
            }
            bwd_masked(b, valid[j], lane_ok[j], tmp, VEC, zero, msk);
            sq = rocke_b_fadd(b, sq, rocke_tree_reduce(b, rocke_bn_fadd_combine, NULL, msk, VEC));
            bwd_masked(b, valid[j], lane_ok[j], dys[j], VEC, zero, msk);
            sdy = rocke_b_fadd(b, sdy, rocke_tree_reduce(b, rocke_bn_fadd_combine, NULL, msk, VEC));
            for(i = 0; i < VEC; ++i)
            {
                tmp[i] = rocke_b_fmul(b, dys[j][i], ds[i]);
            }
            bwd_masked(b, valid[j], lane_ok[j], tmp, VEC, zero, msk);
            sdyd = rocke_b_fadd(
                b, sdyd, rocke_tree_reduce(b, rocke_bn_fadd_combine, NULL, msk, VEC));
        }
        sums[0] = sd;
        sums[1] = sq;
        sums[2] = sdy;
        sums[3] = sdyd;
        bwd_block_sums4(b, BS, spec->fast_reduce, spec->wave_size, sums, lds4, tid, red);
        sd = red[0];
        sq = red[1];
        t1 = red[2];
        sdyd = red[3];
        inv_m = rocke_b_fdiv(b, rocke_b_const_f32(b, 1.0), m_f);
        mean_d = rocke_b_fmul(b, sd, inv_m);
        mean_c = rocke_b_fadd(b, mean_d, shift);
        {
            rocke_value_t* a = rocke_b_fmul(b, sq, inv_m);
            rocke_value_t* m2 = rocke_b_fmul(b, mean_d, mean_d);
            var = rocke_b_fmax(b, rocke_b_fsub(b, a, m2), zero);
        }
        invstd_c = rocke_b_rsqrt(b, rocke_b_fadd(b, var, eps));
        t2 = rocke_b_fmul(b, rocke_b_fsub(b, sdyd, rocke_b_fmul(b, mean_d, t1)), invstd_c);
    }
    else
    {
        rocke_value_t *s1 = zero, *s2 = zero;
        for(j = 0; j < K; ++j)
        {
            bwd_masked(b, valid[j], lane_ok[j], dys[j], VEC, zero, msk);
            s1 = rocke_b_fadd(b, s1, rocke_tree_reduce(b, rocke_bn_fadd_combine, NULL, msk, VEC));
            for(i = 0; i < VEC; ++i)
            {
                rocke_value_t* d = rocke_b_fsub(b, xs[j][i], mean_c);
                rocke_value_t* xh = rocke_b_fmul(b, d, invstd_c);
                tmp[i] = rocke_b_fmul(b, dys[j][i], xh);
            }
            bwd_masked(b, valid[j], lane_ok[j], tmp, VEC, zero, msk);
            s2 = rocke_b_fadd(b, s2, rocke_tree_reduce(b, rocke_bn_fadd_combine, NULL, msk, VEC));
        }
        bwd_block_sums(
            b, BS, spec->fast_reduce, spec->wave_size, s1, s2, lds4[0], lds4[1], tid, &t1, &t2);
    }
    {
        rocke_if_t iff = rocke_b_scf_if(b, rocke_b_cmp_eq(b, tid, rocke_b_const_i32(b, 0)));
        rocke_b_region_enter(b, iff.then_region);
        rocke_b_global_store(b, dScale, channel, t2, 1);
        rocke_b_global_store(b, dBias, channel, t1, 1);
        rocke_b_region_leave(b);
    }
    rocke_bn_bwd_coefs(b, t1, t2, scale_c, mean_c, invstd_c, m_f, coefs);
    for(j = 0; j < K; ++j)
    {
        rocke_if_t iff;
        for(i = 0; i < VEC; ++i)
        {
            tmp[i] = bwd_dx_of(b, coefs, mean_c, xs[j][i], dys[j][i]);
        }
        iff = rocke_b_scf_if(b, valid[j]);
        rocke_b_region_enter(b, iff.then_region);
        rocke_bn_cached_store(b, &geom, dX, flats[j], spec->dtype, tmp);
        rocke_b_region_leave(b);
    }

    if(!rocke_ir_builder_ok(b))
    {
        return NULL;
    }
    return b->kernel;
}

rocke_kernel_def_t* rocke_build_batchnorm2d_bwd_dynamic(rocke_ir_builder_t* b,
                                                        const rocke_batchnorm2d_bwd_spec_t* spec)
{
    char why[256];
    const rocke_type_t* io_ty;
    const rocke_type_t* out_ty;
    const char* out_dt;
    int BS, CPB, NG, hw_threads, cb;
    static const char* const kLds3[3] = {"lds_mean", "lds_m2", "lds_count"};
    rocke_value_t *X, *dY, *Scale, *Mean = NULL, *InvStd = NULL, *dX, *dScale, *dBias;
    rocke_value_t *p_n, *p_c, *p_h, *p_w, *HW, *tid, *base_channel, *eps = NULL;
    rocke_value_t *lds_a, *lds_c, *m_f, *hw_lo, *seg_last, *c1;
    rocke_value_t* lds3[3] = {NULL, NULL, NULL};
    bool RS;
    rocke_value_t *tid_row, *lidihw, *n_trip;
    rocke_tensor_view_t x_view, dy_view, dx_view;
    rocke_stride_t row_stride[2];
    int shape2[2] = {1, 1};

    if(b == NULL || spec == NULL)
    {
        return NULL;
    }
    if(spec->reg_chunks)
    {
        return bwd_build_cached(b, spec);
    }
    if(!rocke_batchnorm2d_is_valid_bwd_spec(spec, NULL, why, sizeof why))
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "invalid batchnorm2d backward spec: %s", why);
        return NULL;
    }
    out_dt = rocke_bn_out_dtype(spec->dtype, spec->out_dtype);
    out_ty = rocke_b_io_ir_type(b, out_dt);
    io_ty = rocke_b_io_ir_type(b, spec->dtype);
    if(io_ty == NULL || out_ty == NULL)
    {
        return NULL;
    }
    BS = spec->block_size;
    CPB = spec->channels_per_block;
    NG = spec->n_groups;
    RS = spec->recompute_stats;

    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", BS);
    X = rocke_bn_ptr_param(b, "X", io_ty, ROCKE_BN_PARAM_READONLY, 16);
    dY = rocke_bn_ptr_param(b, "dY", out_ty, ROCKE_BN_PARAM_READONLY, 16);
    Scale = rocke_bn_ptr_param(b, "Scale", rocke_f32(), ROCKE_BN_PARAM_READONLY, 0);
    if(!RS)
    {
        Mean = rocke_bn_ptr_param(b, "Mean", rocke_f32(), ROCKE_BN_PARAM_READONLY, 0);
        InvStd = rocke_bn_ptr_param(b, "InvStd", rocke_f32(), ROCKE_BN_PARAM_READONLY, 0);
    }
    dX = rocke_bn_ptr_param(b, "dX", io_ty, ROCKE_BN_PARAM_WRITEONLY, 16);
    dScale = rocke_bn_ptr_param(b, "dScale", rocke_f32(), ROCKE_BN_PARAM_WRITEONLY, 0);
    dBias = rocke_bn_ptr_param(b, "dBias", rocke_f32(), ROCKE_BN_PARAM_WRITEONLY, 0);
    p_n = rocke_b_param(b, "N", rocke_i32(), NULL);
    p_c = rocke_b_param(b, "C", rocke_i32(), NULL);
    p_h = rocke_b_param(b, "H", rocke_i32(), NULL);
    p_w = rocke_b_param(b, "W", rocke_i32(), NULL);
    if(RS)
    {
        eps = rocke_b_param(b, "eps", rocke_f32(), NULL);
    }

    HW = rocke_b_mul(b, p_h, p_w);
    tid = rocke_b_thread_id_x(b);
    base_channel = rocke_b_block_id_x(b);
    row_stride[0] = rocke_stride_value(HW);
    row_stride[1] = rocke_stride_imm(1);
    rocke_make_global_view(&x_view, X, shape2, 2, io_ty, row_stride);
    rocke_make_global_view(&dy_view, dY, shape2, 2, out_ty, row_stride);
    rocke_make_global_view(&dx_view, dX, shape2, 2, io_ty, row_stride);
    bwd_lds_pair(b, BS, &lds_a, &lds_c);
    if(RS)
    {
        bwd_lds_named(b, BS, kLds3, 3, lds3);
    }
    m_f = rocke_b_sitofp_f32(b, rocke_b_mul(b, p_n, HW));
    hw_lo = rocke_b_const_i32(b, 0);
    c1 = rocke_b_const_i32(b, 1);
    seg_last = rocke_b_sub(b, HW, c1);

    hw_threads = BS / NG;
    if(NG == 1)
    {
        tid_row = tid;
        lidihw = rocke_b_const_i32(b, 0);
        n_trip = p_n;
    }
    else
    {
        tid_row = rocke_b_mod(b, tid, rocke_b_const_i32(b, hw_threads));
        lidihw = rocke_b_div(b, tid, rocke_b_const_i32(b, hw_threads));
        n_trip = rocke_b_div(b, p_n, rocke_b_const_i32(b, NG));
    }

    for(cb = 0; cb < CPB; ++cb)
    {
        rocke_value_t *channel, *mean_c = NULL, *invstd_c = NULL, *scale_c, *t1 = NULL, *t2 = NULL;
        rocke_value_t* sums[2];
        rocke_value_t* coefs[3];
        bwd_rows_t rows;
        bwd_sweep_t sw;

        if(CPB == 1)
        {
            channel = base_channel;
        }
        else
        {
            rocke_value_t* m = rocke_b_mul(b, base_channel, rocke_b_const_i32(b, CPB));
            channel = rocke_b_add(b, m, rocke_b_const_i32(b, cb));
            if(cb > 0)
            {
                rocke_b_sync(b);
            }
        }
        if(!RS)
        {
            mean_c = rocke_b_global_load_f32(b, Mean, channel, 4);
            invstd_c = rocke_b_global_load_f32(b, InvStd, channel, 4);
        }
        scale_c = rocke_b_global_load_f32(b, Scale, channel, 4);

        rows.ng = NG;
        rows.lidihw = lidihw;
        rows.p_c = p_c;
        rows.channel = channel;
        if(RS)
        {
            bwd_recompute_stats(b,
                                spec,
                                X,
                                &x_view,
                                channel,
                                HW,
                                tid,
                                tid_row,
                                hw_threads,
                                n_trip,
                                &rows,
                                lds3,
                                eps,
                                &mean_c,
                                &invstd_c);
        }

        memset(&sw, 0, sizeof sw);
        sw.vec = spec->vec;
        sw.dtype = spec->dtype;
        sw.dy_dtype = out_dt;
        sw.X = X;
        sw.dY = dY;
        sw.dX = dX;
        sw.x_view = &x_view;
        sw.dy_view = &dy_view;
        sw.dx_view = &dx_view;
        sw.HW = HW;
        sw.mean_c = mean_c;
        sw.invstd_c = invstd_c;
        sw.tid_row = tid_row;
        sw.threads = hw_threads;
        sw.n_begin = rocke_b_const_i32(b, 0);
        sw.n_end = n_trip;
        sw.rows = &rows;
        sw.hw_lo = hw_lo;
        sw.length = HW;
        sw.seg_last = seg_last;
        sw.iv_prefix = "b1";
        bwd_accumulate(b, &sw, sums);

        bwd_block_sums(b,
                       BS,
                       spec->fast_reduce,
                       spec->wave_size,
                       sums[0],
                       sums[1],
                       lds_a,
                       lds_c,
                       tid,
                       &t1,
                       &t2);
        {
            rocke_if_t iff = rocke_b_scf_if(b, rocke_b_cmp_eq(b, tid, rocke_b_const_i32(b, 0)));
            rocke_b_region_enter(b, iff.then_region);
            rocke_b_global_store(b, dScale, channel, t2, 1);
            rocke_b_global_store(b, dBias, channel, t1, 1);
            rocke_b_region_leave(b);
        }
        rocke_bn_bwd_coefs(b, t1, t2, scale_c, mean_c, invstd_c, m_f, coefs);
        sw.n_begin = rocke_b_const_i32(b, 0);
        bwd_apply_rows(b, &sw, coefs);
    }

    if(!rocke_ir_builder_ok(b))
    {
        return NULL;
    }
    return b->kernel;
}

rocke_kernel_def_t*
    rocke_build_batchnorm2d_bwd_dynamic_new(rocke_ir_builder_t* b,
                                            const rocke_batchnorm2d_bwd_spec_t* spec)
{
    return ckc::guard_builder(b, [&]() -> rocke_kernel_def_t* {
        char name[256];
        if(b == NULL || spec == NULL)
        {
            return NULL;
        }
        if(rocke_batchnorm2d_bwd_kernel_name(spec, name, sizeof name) != ROCKE_OK)
        {
            return NULL;
        }
        if(rocke_ir_builder_init(b, name) != ROCKE_OK)
        {
            return NULL;
        }
        return rocke_build_batchnorm2d_bwd_dynamic(b, spec);
    });
}

/* ------------------------------------------------------------------ *
 * B2: split backward pair
 * ------------------------------------------------------------------ */

rocke_batchnorm2d_bwd_split_spec_t rocke_batchnorm2d_bwd_split_spec_default(void)
{
    rocke_batchnorm2d_bwd_split_spec_t s;
    s.block_size = 256;
    s.vec = 8;
    s.dtype = "f16";
    s.out_dtype = "";
    s.fast_reduce = false;
    s.wave_size = 64;
    s.dynamic = true;
    s.name = "rocke_batchnorm2d_bwd_splitdyn";
    return s;
}

rocke_status_t rocke_batchnorm2d_bwd_split_kernel_name(
    const rocke_batchnorm2d_bwd_split_spec_t* spec, const char* kind, char* out, size_t out_cap)
{
    char part_b[32], part_v[32];
    const char* parts[5];
    char out_flag[16];
    const char* flag_names[2] = {"fr", out_flag};
    int flag_on[2];

    if(spec == NULL || out == NULL || kind == NULL)
    {
        return ROCKE_ERR_VALUE;
    }
    snprintf(part_b, sizeof part_b, "b%d", spec->block_size);
    snprintf(part_v, sizeof part_v, "v%d", spec->vec);
    parts[0] = spec->dtype;
    parts[1] = part_b;
    parts[2] = part_v;
    parts[3] = kind;
    parts[4] = "dyn";
    flag_on[0] = spec->fast_reduce ? 1 : 0;
    /* Both backward split kinds read dY (Python reduce_uses_out = True). */
    flag_on[1]
        = rocke_bn_out_name_flag(spec->dtype, spec->out_dtype, true, out_flag, sizeof out_flag);
    return rocke_kernel_name_join(spec->name, parts, 5, flag_names, flag_on, 2, out, out_cap, NULL);
}

bool rocke_batchnorm2d_is_valid_bwd_split_spec(const rocke_batchnorm2d_bwd_split_spec_t* spec,
                                               const char* arch,
                                               char* reason,
                                               size_t reason_cap)
{
    /* Python applies is_valid_split_dyn_spec to the backward split spec. */
    rocke_batchnorm2d_split_dyn_spec_t fwd;
    if(spec == NULL)
    {
        bwd_set_reason(reason, reason_cap, "null spec");
        return false;
    }
    fwd = rocke_batchnorm2d_split_dyn_spec_default();
    fwd.block_size = spec->block_size;
    fwd.vec = spec->vec;
    fwd.dtype = spec->dtype;
    fwd.out_dtype = spec->out_dtype;
    fwd.fast_reduce = spec->fast_reduce;
    fwd.wave_size = spec->wave_size;
    return rocke_batchnorm2d_is_valid_split_dyn_spec(&fwd, arch, reason, reason_cap);
}

int rocke_batchnorm2d_bwd_split_workspace_floats(int c, int splits)
{
    return c * splits * 2;
}

/* Common prologue of both split kernels after the params. */
typedef struct bwd_split_common
{
    rocke_value_t *HW, *tid, *channel;
    rocke_bn_split_geom_t g;
    rocke_tensor_view_t x_view, dy_view, dx_view;
    rocke_value_t *lds_a, *lds_c;
} bwd_split_common_t;

static void bwd_split_prologue(rocke_ir_builder_t* b,
                               const rocke_type_t* io_ty,
                               const rocke_type_t* out_ty,
                               int bs,
                               rocke_value_t* X,
                               rocke_value_t* dY,
                               rocke_value_t* dX,
                               rocke_value_t* p_n,
                               rocke_value_t* p_h,
                               rocke_value_t* p_w,
                               rocke_value_t* p_nch,
                               rocke_value_t* p_hwch,
                               bwd_split_common_t* cm)
{
    rocke_stride_t row_stride[2];
    int shape2[2] = {1, 1};
    cm->HW = rocke_b_mul(b, p_h, p_w);
    cm->tid = rocke_b_thread_id_x(b);
    cm->channel = rocke_b_block_id_x(b);
    rocke_bn_split_dyn_geometry(b, p_n, p_nch, p_hwch, cm->HW, &cm->g);
    row_stride[0] = rocke_stride_value(cm->HW);
    row_stride[1] = rocke_stride_imm(1);
    rocke_make_global_view(&cm->x_view, X, shape2, 2, io_ty, row_stride);
    rocke_make_global_view(&cm->dy_view, dY, shape2, 2, out_ty, row_stride);
    if(dX != NULL)
    {
        rocke_make_global_view(&cm->dx_view, dX, shape2, 2, io_ty, row_stride);
    }
    bwd_lds_pair(b, bs, &cm->lds_a, &cm->lds_c);
}

rocke_kernel_def_t*
    rocke_build_batchnorm2d_bwd_split_reduce(rocke_ir_builder_t* b,
                                             const rocke_batchnorm2d_bwd_split_spec_t* spec)
{
    char why[256];
    const rocke_type_t* io_ty;
    const rocke_type_t* out_ty;
    const char* out_dt;
    int BS;
    rocke_value_t *X, *dY, *Mean, *InvStd, *Workspace;
    rocke_value_t *p_n, *p_c, *p_h, *p_w, *p_nch, *p_hwch, *p_sh, *p_sn;
    rocke_value_t *seg_last, *t, *c, *mean_c, *invstd_c, *t1 = NULL, *t2 = NULL;
    rocke_value_t* sums[2];
    bwd_split_common_t cm;
    bwd_rows_t rows;
    bwd_sweep_t sw;

    if(b == NULL || spec == NULL)
    {
        return NULL;
    }
    if(!rocke_batchnorm2d_is_valid_bwd_split_spec(spec, NULL, why, sizeof why))
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "invalid batchnorm2d backward split spec: %s", why);
        return NULL;
    }
    out_dt = rocke_bn_out_dtype(spec->dtype, spec->out_dtype);
    out_ty = rocke_b_io_ir_type(b, out_dt);
    io_ty = rocke_b_io_ir_type(b, spec->dtype);
    if(io_ty == NULL || out_ty == NULL)
    {
        return NULL;
    }
    BS = spec->block_size;

    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", BS);
    X = rocke_bn_ptr_param(b, "X", io_ty, ROCKE_BN_PARAM_READONLY, 16);
    dY = rocke_bn_ptr_param(b, "dY", out_ty, ROCKE_BN_PARAM_READONLY, 16);
    Mean = rocke_bn_ptr_param(b, "Mean", rocke_f32(), ROCKE_BN_PARAM_READONLY, 0);
    InvStd = rocke_bn_ptr_param(b, "InvStd", rocke_f32(), ROCKE_BN_PARAM_READONLY, 0);
    Workspace = rocke_bn_ptr_param(b, "Workspace", rocke_f32(), ROCKE_BN_PARAM_PLAIN, 0);
    p_n = rocke_b_param(b, "N", rocke_i32(), NULL);
    p_c = rocke_b_param(b, "C", rocke_i32(), NULL);
    p_h = rocke_b_param(b, "H", rocke_i32(), NULL);
    p_w = rocke_b_param(b, "W", rocke_i32(), NULL);
    p_nch = rocke_b_param(b, "NChunk", rocke_i32(), NULL);
    p_hwch = rocke_b_param(b, "HwChunk", rocke_i32(), NULL);
    p_sh = rocke_b_param(b, "SplitHw", rocke_i32(), NULL);
    p_sn = rocke_b_param(b, "SplitN", rocke_i32(), NULL);

    bwd_split_prologue(b, io_ty, out_ty, BS, X, dY, NULL, p_n, p_h, p_w, p_nch, p_hwch, &cm);
    c = rocke_b_const_i32(b, 1);
    t = rocke_b_sub(b, cm.g.seg_len, c);
    c = rocke_b_const_i32(b, 0);
    seg_last = rocke_b_smax(b, t, c);
    mean_c = rocke_b_global_load_f32(b, Mean, cm.channel, 4);
    invstd_c = rocke_b_global_load_f32(b, InvStd, cm.channel, 4);

    rows.ng = 1;
    rows.lidihw = NULL;
    rows.p_c = p_c;
    rows.channel = cm.channel;
    memset(&sw, 0, sizeof sw);
    sw.vec = spec->vec;
    sw.dtype = spec->dtype;
    sw.dy_dtype = out_dt;
    sw.X = X;
    sw.dY = dY;
    sw.x_view = &cm.x_view;
    sw.dy_view = &cm.dy_view;
    sw.HW = cm.HW;
    sw.mean_c = mean_c;
    sw.invstd_c = invstd_c;
    sw.tid_row = cm.tid;
    sw.threads = BS;
    sw.n_begin = cm.g.n_lo;
    sw.n_end = cm.g.n_hi;
    sw.rows = &rows;
    sw.hw_lo = cm.g.hw_lo;
    sw.length = cm.g.seg_len;
    sw.seg_last = seg_last;
    sw.iv_prefix = "r";
    bwd_accumulate(b, &sw, sums);
    bwd_block_sums(b,
                   BS,
                   spec->fast_reduce,
                   spec->wave_size,
                   sums[0],
                   sums[1],
                   cm.lds_a,
                   cm.lds_c,
                   cm.tid,
                   &t1,
                   &t2);
    {
        rocke_if_t iff = rocke_b_scf_if(b, rocke_b_cmp_eq(b, cm.tid, rocke_b_const_i32(b, 0)));
        rocke_b_region_enter(b, iff.then_region);
        {
            rocke_value_t* split_idx = rocke_b_add(b, rocke_b_mul(b, cm.g.sn_id, p_sh), cm.g.sh_id);
            rocke_value_t* splits = rocke_b_mul(b, p_sh, p_sn);
            rocke_value_t* base = rocke_b_add(b, rocke_b_mul(b, cm.channel, splits), split_idx);
            rocke_value_t* slot = rocke_b_mul(b, base, rocke_b_const_i32(b, 2));
            rocke_b_global_store(b, Workspace, slot, t1, 1);
            rocke_b_global_store(
                b, Workspace, rocke_b_add(b, slot, rocke_b_const_i32(b, 1)), t2, 1);
        }
        rocke_b_region_leave(b);
    }
    if(!rocke_ir_builder_ok(b))
    {
        return NULL;
    }
    return b->kernel;
}

rocke_kernel_def_t*
    rocke_build_batchnorm2d_bwd_split_apply(rocke_ir_builder_t* b,
                                            const rocke_batchnorm2d_bwd_split_spec_t* spec)
{
    char why[256];
    const rocke_type_t* io_ty;
    const rocke_type_t* out_ty;
    const char* out_dt;
    int BS;
    rocke_value_t *X, *dY, *Scale, *Mean, *InvStd, *Workspace, *dX, *dScale, *dBias;
    rocke_value_t *p_n, *p_c, *p_h, *p_w, *p_nch, *p_hwch, *p_sh, *p_sn;
    rocke_value_t *splits, *has_slot, *slot_tid, *slot, *ld, *p1, *p2, *t1 = NULL, *t2 = NULL;
    rocke_value_t *mean_c, *invstd_c, *scale_c, *owner, *e0, *e1, *m_f;
    rocke_value_t* coefs[3];
    bwd_split_common_t cm;
    bwd_rows_t rows;
    bwd_sweep_t sw;

    if(b == NULL || spec == NULL)
    {
        return NULL;
    }
    if(!rocke_batchnorm2d_is_valid_bwd_split_spec(spec, NULL, why, sizeof why))
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "invalid batchnorm2d backward split spec: %s", why);
        return NULL;
    }
    out_dt = rocke_bn_out_dtype(spec->dtype, spec->out_dtype);
    out_ty = rocke_b_io_ir_type(b, out_dt);
    io_ty = rocke_b_io_ir_type(b, spec->dtype);
    if(io_ty == NULL || out_ty == NULL)
    {
        return NULL;
    }
    BS = spec->block_size;

    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", BS);
    X = rocke_bn_ptr_param(b, "X", io_ty, ROCKE_BN_PARAM_READONLY, 16);
    dY = rocke_bn_ptr_param(b, "dY", out_ty, ROCKE_BN_PARAM_READONLY, 16);
    Scale = rocke_bn_ptr_param(b, "Scale", rocke_f32(), ROCKE_BN_PARAM_READONLY, 0);
    Mean = rocke_bn_ptr_param(b, "Mean", rocke_f32(), ROCKE_BN_PARAM_READONLY, 0);
    InvStd = rocke_bn_ptr_param(b, "InvStd", rocke_f32(), ROCKE_BN_PARAM_READONLY, 0);
    Workspace = rocke_bn_ptr_param(b, "Workspace", rocke_f32(), ROCKE_BN_PARAM_READONLY, 0);
    dX = rocke_bn_ptr_param(b, "dX", io_ty, ROCKE_BN_PARAM_WRITEONLY, 16);
    dScale = rocke_bn_ptr_param(b, "dScale", rocke_f32(), ROCKE_BN_PARAM_WRITEONLY, 0);
    dBias = rocke_bn_ptr_param(b, "dBias", rocke_f32(), ROCKE_BN_PARAM_WRITEONLY, 0);
    p_n = rocke_b_param(b, "N", rocke_i32(), NULL);
    p_c = rocke_b_param(b, "C", rocke_i32(), NULL);
    p_h = rocke_b_param(b, "H", rocke_i32(), NULL);
    p_w = rocke_b_param(b, "W", rocke_i32(), NULL);
    p_nch = rocke_b_param(b, "NChunk", rocke_i32(), NULL);
    p_hwch = rocke_b_param(b, "HwChunk", rocke_i32(), NULL);
    p_sh = rocke_b_param(b, "SplitHw", rocke_i32(), NULL);
    p_sn = rocke_b_param(b, "SplitN", rocke_i32(), NULL);

    bwd_split_prologue(b, io_ty, out_ty, BS, X, dY, dX, p_n, p_h, p_w, p_nch, p_hwch, &cm);

    splits = rocke_b_mul(b, p_sh, p_sn);
    has_slot = rocke_b_cmp_lt(b, cm.tid, splits);
    slot_tid = rocke_b_select(b, has_slot, cm.tid, rocke_b_const_i32(b, 0));
    slot = rocke_b_add(b, rocke_b_mul(b, cm.channel, splits), slot_tid);
    slot = rocke_b_mul(b, slot, rocke_b_const_i32(b, 2));
    ld = rocke_b_global_load_f32(b, Workspace, slot, 4);
    p1 = rocke_b_select(b, has_slot, ld, rocke_b_const_f32(b, 0.0));
    ld = rocke_b_global_load_f32(b, Workspace, rocke_b_add(b, slot, rocke_b_const_i32(b, 1)), 4);
    p2 = rocke_b_select(b, has_slot, ld, rocke_b_const_f32(b, 0.0));
    bwd_block_sums(
        b, BS, spec->fast_reduce, spec->wave_size, p1, p2, cm.lds_a, cm.lds_c, cm.tid, &t1, &t2);

    mean_c = rocke_b_global_load_f32(b, Mean, cm.channel, 4);
    invstd_c = rocke_b_global_load_f32(b, InvStd, cm.channel, 4);
    scale_c = rocke_b_global_load_f32(b, Scale, cm.channel, 4);
    e0 = rocke_b_cmp_eq(b, cm.g.sh_id, rocke_b_const_i32(b, 0));
    e1 = rocke_b_cmp_eq(b, cm.g.sn_id, rocke_b_const_i32(b, 0));
    owner = rocke_b_land(b, e0, e1);
    e0 = rocke_b_cmp_eq(b, cm.tid, rocke_b_const_i32(b, 0));
    owner = rocke_b_land(b, owner, e0);
    {
        rocke_if_t iff = rocke_b_scf_if(b, owner);
        rocke_b_region_enter(b, iff.then_region);
        rocke_b_global_store(b, dScale, cm.channel, t2, 1);
        rocke_b_global_store(b, dBias, cm.channel, t1, 1);
        rocke_b_region_leave(b);
    }
    m_f = rocke_b_sitofp_f32(b, rocke_b_mul(b, p_n, cm.HW));
    rocke_bn_bwd_coefs(b, t1, t2, scale_c, mean_c, invstd_c, m_f, coefs);

    rows.ng = 1;
    rows.lidihw = NULL;
    rows.p_c = p_c;
    rows.channel = cm.channel;
    memset(&sw, 0, sizeof sw);
    sw.vec = spec->vec;
    sw.dtype = spec->dtype;
    sw.dy_dtype = out_dt;
    sw.X = X;
    sw.dY = dY;
    sw.dX = dX;
    sw.x_view = &cm.x_view;
    sw.dy_view = &cm.dy_view;
    sw.dx_view = &cm.dx_view;
    sw.HW = cm.HW;
    sw.mean_c = mean_c;
    sw.tid_row = cm.tid;
    sw.threads = BS;
    sw.n_begin = cm.g.n_lo;
    sw.n_end = cm.g.n_hi;
    sw.rows = &rows;
    sw.hw_lo = cm.g.hw_lo;
    sw.length = cm.g.seg_len;
    sw.iv_prefix = "a";
    bwd_apply_rows(b, &sw, coefs);

    if(!rocke_ir_builder_ok(b))
    {
        return NULL;
    }
    return b->kernel;
}

static rocke_kernel_def_t* bwd_split_new(rocke_ir_builder_t* b,
                                         const rocke_batchnorm2d_bwd_split_spec_t* spec,
                                         bool reduce)
{
    return ckc::guard_builder(b, [&]() -> rocke_kernel_def_t* {
        char name[256];
        if(b == NULL || spec == NULL)
        {
            return NULL;
        }
        if(rocke_batchnorm2d_bwd_split_kernel_name(
               spec, reduce ? "reduce" : "apply", name, sizeof name)
           != ROCKE_OK)
        {
            return NULL;
        }
        if(rocke_ir_builder_init(b, name) != ROCKE_OK)
        {
            return NULL;
        }
        return reduce ? rocke_build_batchnorm2d_bwd_split_reduce(b, spec)
                      : rocke_build_batchnorm2d_bwd_split_apply(b, spec);
    });
}

rocke_kernel_def_t*
    rocke_build_batchnorm2d_bwd_split_reduce_new(rocke_ir_builder_t* b,
                                                 const rocke_batchnorm2d_bwd_split_spec_t* spec)
{
    return bwd_split_new(b, spec, true);
}

rocke_kernel_def_t*
    rocke_build_batchnorm2d_bwd_split_apply_new(rocke_ir_builder_t* b,
                                                const rocke_batchnorm2d_bwd_split_spec_t* spec)
{
    return bwd_split_new(b, spec, false);
}
