/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * C99 port of library/kernels/common/conv_dgrad_depth_fold.py
 *
 * Depth-fold helpers of a single-channel 3x3x3 dgrad: the weight transpose
 * and the depth overlap-add around the 2-D stem dgrad. Every SSA value is
 * bound in the Python builder's evaluation order.
 */

#include <stdio.h>
#include <string.h>

#include "rocke/instance_conv_dgrad_depth_fold.h"

#include "rocke/error_boundary.hpp" /* ckc::guard_builder */
#include "rocke/helper_rocke.helpers.spec.h" /* rocke_kernel_name_join, SignatureBuilder */
#include "rocke/ir.h"
#include "rocke/ir_internal.h" /* rocke_i_set_err */
#include "rocke/lower_llvm.h"

static const char* depth_fold_kind_str(rocke_dgrad_depth_fold_kind_t k)
{
    if(k == ROCKE_DEPTH_FOLD_WEIGHTS)
        return "weights";
    return k == ROCKE_DEPTH_FOLD_GATHER ? "gather" : "overlap_add";
}

rocke_dgrad_depth_fold_spec_t rocke_dgrad_depth_fold_spec_default(void)
{
    rocke_dgrad_depth_fold_spec_t s;
    memset(&s, 0, sizeof(s));
    s.kind = ROCKE_DEPTH_FOLD_OVERLAP_ADD;
    s.block_size = 256;
    s.name = "conv_dgrad_depth_fold";
    return s;
}

rocke_status_t rocke_dgrad_depth_fold_kernel_name(const rocke_dgrad_depth_fold_spec_t* spec,
                                                  char* out,
                                                  size_t out_cap)
{
    /* Python: kernel_name_join(name, kind, f"b{block_size}", "fp32") */
    char b_buf[24];
    const char* parts[3];
    if(spec == NULL || out == NULL)
        return ROCKE_ERR_VALUE;
    snprintf(b_buf, sizeof(b_buf), "b%d", spec->block_size);
    parts[0] = depth_fold_kind_str(spec->kind);
    parts[1] = b_buf;
    parts[2] = "fp32";
    return rocke_kernel_name_join(spec->name ? spec->name : "conv_dgrad_depth_fold",
                                  parts,
                                  3,
                                  NULL,
                                  NULL,
                                  0,
                                  out,
                                  out_cap,
                                  NULL);
}

bool rocke_dgrad_depth_fold_is_valid_spec(const rocke_dgrad_depth_fold_spec_t* spec,
                                          char* reason,
                                          size_t reason_cap)
{
    if(spec == NULL)
    {
        if(reason && reason_cap > 0)
            snprintf(reason, reason_cap, "spec is NULL");
        return false;
    }
    if(spec->kind != ROCKE_DEPTH_FOLD_WEIGHTS && spec->kind != ROCKE_DEPTH_FOLD_OVERLAP_ADD
       && spec->kind != ROCKE_DEPTH_FOLD_GATHER)
    {
        if(reason && reason_cap > 0)
            snprintf(reason, reason_cap, "kind must be weights, overlap_add or gather");
        return false;
    }
    if(spec->block_size != 64 && spec->block_size != 128 && spec->block_size != 256
       && spec->block_size != 512 && spec->block_size != 1024)
    {
        if(reason && reason_cap > 0)
            snprintf(reason,
                     reason_cap,
                     "block_size must be one of (64, 128, 256, 512, 1024) (got %d)",
                     spec->block_size);
        return false;
    }
    return true;
}

const char* rocke_dgrad_depth_fold_reason(
    long long c, long long groups, long long z, long long sd, long long dd, long long pd)
{
    if(groups != 1 || c != 1)
        return "needs one input channel and one group";
    if(z != ROCKE_DEPTH_FOLD_TAPS)
        return "needs a 3-deep filter";
    if(sd != 1 || dd != 1 || pd != 1)
        return "needs depth stride 1, dilation 1, padding 1";
    return NULL;
}

static rocke_param_opts_t depth_fold_opts(bool read_only)
{
    rocke_param_opts_t o;
    memset(&o, 0, sizeof(o));
    o.noalias = o.noalias_set = true;
    if(read_only)
        o.readonly = o.readonly_set = true;
    else
        o.writeonly = o.writeonly_set = true;
    o.align = 4;
    o.align_set = true;
    return o;
}

static void build_weights(rocke_ir_builder_t* b, const rocke_dgrad_depth_fold_spec_t* spec)
{
    rocke_param_opts_t ro = depth_fold_opts(true);
    rocke_param_opts_t wo = depth_fold_opts(false);
    rocke_value_t* w_ptr = rocke_b_param(b, "w_ptr", rocke_ptr_type(b, rocke_f32(), "global"), &ro);
    rocke_value_t* wt_ptr
        = rocke_b_param(b, "wt_ptr", rocke_ptr_type(b, rocke_f32(), "global"), &wo);
    rocke_value_t* elems = rocke_b_param(b, "elems", rocke_i32(), NULL);
    rocke_value_t* taps = rocke_b_param(b, "taps", rocke_i32(), NULL);
    rocke_value_t* yx = rocke_b_param(b, "yx", rocke_i32(), NULL);
    rocke_b_param(b, "w_bytes", rocke_i32(), NULL); /* ABI boundary */
    rocke_b_param(b, "wt_bytes", rocke_i32(), NULL); /* ABI boundary */

    rocke_value_t* bid = rocke_b_block_id_x(b);
    rocke_value_t* c_bs = rocke_b_const_i32(b, spec->block_size);
    rocke_value_t* base = rocke_b_mul(b, bid, c_bs);
    rocke_value_t* tid = rocke_b_thread_id_x(b);
    rocke_value_t* o = rocke_b_add(b, base, tid);
    rocke_if_t guard = rocke_b_scf_if(b, rocke_b_cmp_lt(b, o, elems));
    rocke_b_region_enter(b, guard.then_region);
    {
        rocke_value_t* d = rocke_b_mod(b, o, taps);
        rocke_value_t* t = rocke_b_div(b, o, taps);
        rocke_value_t* yx_i = rocke_b_mod(b, t, yx);
        rocke_value_t* k = rocke_b_div(b, t, yx);
        rocke_value_t* k_taps = rocke_b_mul(b, k, taps);
        rocke_value_t* kd = rocke_b_add(b, k_taps, d);
        rocke_value_t* row = rocke_b_mul(b, kd, yx);
        rocke_value_t* src = rocke_b_add(b, row, yx_i);
        rocke_value_t* v = rocke_b_global_load_f32(b, w_ptr, src, 4);
        rocke_b_global_store(b, wt_ptr, o, v, 4);
    }
    rocke_b_region_leave(b);
}

static void build_overlap_add(rocke_ir_builder_t* b, const rocke_dgrad_depth_fold_spec_t* spec)
{
    rocke_param_opts_t ro = depth_fold_opts(true);
    rocke_param_opts_t wo = depth_fold_opts(false);
    rocke_value_t* z_ptr = rocke_b_param(b, "z_ptr", rocke_ptr_type(b, rocke_f32(), "global"), &ro);
    rocke_value_t* dx_ptr
        = rocke_b_param(b, "dx_ptr", rocke_ptr_type(b, rocke_f32(), "global"), &wo);
    rocke_value_t* pix = rocke_b_param(b, "pix", rocke_i32(), NULL);
    rocke_value_t* depth = rocke_b_param(b, "depth", rocke_i32(), NULL);
    rocke_b_param(b, "z_bytes", rocke_i32(), NULL); /* ABI boundary */
    rocke_b_param(b, "dx_bytes", rocke_i32(), NULL); /* ABI boundary */

    rocke_value_t* bid = rocke_b_block_id_x(b);
    rocke_value_t* c_bs = rocke_b_const_i32(b, spec->block_size);
    rocke_value_t* base = rocke_b_mul(b, bid, c_bs);
    rocke_value_t* tid = rocke_b_thread_id_x(b);
    rocke_value_t* p = rocke_b_add(b, base, tid);
    rocke_value_t* d = rocke_b_block_id_y(b);
    rocke_value_t* n = rocke_b_block_id_z(b);
    rocke_if_t guard = rocke_b_scf_if(b, rocke_b_cmp_lt(b, p, pix));
    rocke_b_region_enter(b, guard.then_region);
    {
        rocke_value_t* n_depth = rocke_b_mul(b, n, depth);
        rocke_value_t* plane = rocke_b_add(b, n_depth, d);
        rocke_value_t* zero = rocke_b_const_i32(b, 0);
        rocke_value_t* acc = NULL;
        for(int tap = 0; tap < ROCKE_DEPTH_FOLD_TAPS; ++tap)
        {
            /* Output plane e = d + 1 - tap feeds input plane d through tap. */
            rocke_value_t* c_one = rocke_b_const_i32(b, 1);
            rocke_value_t* d_one = rocke_b_add(b, d, c_one);
            rocke_value_t* c_tap = rocke_b_const_i32(b, tap);
            rocke_value_t* e = rocke_b_sub(b, d_one, c_tap);
            rocke_value_t* ge = rocke_b_cmp_ge(b, e, zero);
            rocke_value_t* lt = rocke_b_cmp_lt(b, e, depth);
            rocke_value_t* valid = rocke_b_land(b, ge, lt);
            /* Past the volume the load is clamped onto plane d and masked. */
            rocke_value_t* e_ok = rocke_b_select(b, valid, e, d);
            rocke_value_t* n_depth2 = rocke_b_mul(b, n, depth);
            rocke_value_t* plane_e = rocke_b_add(b, n_depth2, e_ok);
            rocke_value_t* c_taps_a = rocke_b_const_i32(b, ROCKE_DEPTH_FOLD_TAPS);
            rocke_value_t* pix3 = rocke_b_mul(b, pix, c_taps_a);
            rocke_value_t* plane_off = rocke_b_mul(b, plane_e, pix3);
            rocke_value_t* c_taps_b = rocke_b_const_i32(b, ROCKE_DEPTH_FOLD_TAPS);
            rocke_value_t* p3 = rocke_b_mul(b, p, c_taps_b);
            rocke_value_t* c_tap2 = rocke_b_const_i32(b, tap);
            rocke_value_t* col = rocke_b_add(b, p3, c_tap2);
            rocke_value_t* z_idx = rocke_b_add(b, plane_off, col);
            rocke_value_t* zv = rocke_b_global_load_f32(b, z_ptr, z_idx, 4);
            rocke_value_t* c_zero = rocke_b_const_f32(b, 0.0);
            rocke_value_t* v = rocke_b_select(b, valid, zv, c_zero);
            acc = (acc == NULL) ? v : rocke_b_fadd(b, acc, v);
        }
        rocke_value_t* row = rocke_b_mul(b, plane, pix);
        rocke_value_t* dx_idx = rocke_b_add(b, row, p);
        rocke_b_global_store(b, dx_ptr, dx_idx, acc, 4);
    }
    rocke_b_region_leave(b);
}

static void build_gather(rocke_ir_builder_t* b, const rocke_dgrad_depth_fold_spec_t* spec)
{
    rocke_param_opts_t ro = depth_fold_opts(true);
    rocke_param_opts_t wo = depth_fold_opts(false);
    rocke_value_t* x_ptr = rocke_b_param(b, "x_ptr", rocke_ptr_type(b, rocke_f32(), "global"), &ro);
    rocke_value_t* xs_ptr
        = rocke_b_param(b, "xs_ptr", rocke_ptr_type(b, rocke_f32(), "global"), &wo);
    rocke_value_t* pix = rocke_b_param(b, "pix", rocke_i32(), NULL);
    rocke_value_t* depth = rocke_b_param(b, "depth", rocke_i32(), NULL);
    rocke_b_param(b, "x_bytes", rocke_i32(), NULL); /* ABI boundary */
    rocke_b_param(b, "xs_bytes", rocke_i32(), NULL); /* ABI boundary */

    rocke_value_t* bid = rocke_b_block_id_x(b);
    rocke_value_t* c_bs = rocke_b_const_i32(b, spec->block_size);
    rocke_value_t* base = rocke_b_mul(b, bid, c_bs);
    rocke_value_t* tid = rocke_b_thread_id_x(b);
    rocke_value_t* p = rocke_b_add(b, base, tid);
    rocke_value_t* d = rocke_b_block_id_y(b);
    rocke_value_t* n = rocke_b_block_id_z(b);
    rocke_if_t guard = rocke_b_scf_if(b, rocke_b_cmp_lt(b, p, pix));
    rocke_b_region_enter(b, guard.then_region);
    {
        rocke_value_t* n_depth = rocke_b_mul(b, n, depth);
        rocke_value_t* plane = rocke_b_add(b, n_depth, d);
        rocke_value_t* zero = rocke_b_const_i32(b, 0);
        rocke_value_t* row = rocke_b_mul(b, plane, pix);
        rocke_value_t* col = rocke_b_add(b, row, p);
        rocke_value_t* c_taps = rocke_b_const_i32(b, ROCKE_DEPTH_FOLD_TAPS);
        rocke_value_t* out_base = rocke_b_mul(b, col, c_taps);
        for(int tap = 0; tap < ROCKE_DEPTH_FOLD_TAPS; ++tap)
        {
            /* Tap `tap` of output plane d reads input plane e = d + tap - 1. */
            rocke_value_t* c_tap = rocke_b_const_i32(b, tap);
            rocke_value_t* d_tap = rocke_b_add(b, d, c_tap);
            rocke_value_t* c_one = rocke_b_const_i32(b, 1);
            rocke_value_t* e = rocke_b_sub(b, d_tap, c_one);
            rocke_value_t* ge = rocke_b_cmp_ge(b, e, zero);
            rocke_value_t* lt = rocke_b_cmp_lt(b, e, depth);
            rocke_value_t* valid = rocke_b_land(b, ge, lt);
            /* Past the volume the load is clamped onto plane d and masked. */
            rocke_value_t* e_ok = rocke_b_select(b, valid, e, d);
            rocke_value_t* n_depth2 = rocke_b_mul(b, n, depth);
            rocke_value_t* plane_e = rocke_b_add(b, n_depth2, e_ok);
            rocke_value_t* plane_off = rocke_b_mul(b, plane_e, pix);
            rocke_value_t* src = rocke_b_add(b, plane_off, p);
            rocke_value_t* xv = rocke_b_global_load_f32(b, x_ptr, src, 4);
            rocke_value_t* c_zero = rocke_b_const_f32(b, 0.0);
            rocke_value_t* v = rocke_b_select(b, valid, xv, c_zero);
            rocke_value_t* c_tap2 = rocke_b_const_i32(b, tap);
            rocke_value_t* dst = rocke_b_add(b, out_base, c_tap2);
            rocke_b_global_store(b, xs_ptr, dst, v, 4);
        }
    }
    rocke_b_region_leave(b);
}

rocke_kernel_def_t* rocke_build_conv_dgrad_depth_fold(rocke_ir_builder_t* b,
                                                      const rocke_dgrad_depth_fold_spec_t* spec,
                                                      const char* arch)
{
    char reason[256];
    (void)arch;
    if(b == NULL || spec == NULL)
        return NULL;
    if(!rocke_dgrad_depth_fold_is_valid_spec(spec, reason, sizeof(reason)))
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "dgrad_depth_fold: %s", reason);
        return NULL;
    }
    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", spec->block_size);
    if(spec->kind == ROCKE_DEPTH_FOLD_WEIGHTS)
        build_weights(b, spec);
    else if(spec->kind == ROCKE_DEPTH_FOLD_GATHER)
        build_gather(b, spec);
    else
        build_overlap_add(b, spec);
    if(!rocke_ir_builder_ok(b))
        return NULL;
    return b->kernel;
}

rocke_kernel_def_t* rocke_build_conv_dgrad_depth_fold_new(rocke_ir_builder_t* b,
                                                          const rocke_dgrad_depth_fold_spec_t* spec,
                                                          const char* arch)
{
    if(b != NULL)
    {
        /* Zero first, so every early return below leaves a builder the caller
         * can safely query and rocke_ir_builder_free(). */
        memset(b, 0, sizeof(*b));
    }
    return ckc::guard_builder(b, [&]() -> rocke_kernel_def_t* {
        char name[256];
        char reason[256];
        if(b == NULL)
            return NULL;
        if(spec == NULL)
        {
            rocke_i_set_err_msg(b, ROCKE_ERR_VALUE, "build_conv_dgrad_depth_fold: null spec");
            return NULL;
        }
        /* Python: spec.validate() runs before IRBuilder(spec.kernel_name()). */
        if(!rocke_dgrad_depth_fold_is_valid_spec(spec, reason, sizeof(reason)))
        {
            rocke_i_set_err(b, ROCKE_ERR_VALUE, "dgrad_depth_fold: %s", reason);
            return NULL;
        }
        if(rocke_dgrad_depth_fold_kernel_name(spec, name, sizeof(name)) != ROCKE_OK)
        {
            rocke_i_set_err_msg(
                b, ROCKE_ERR_VALUE, "build_conv_dgrad_depth_fold: kernel name does not fit");
            return NULL;
        }
        if(rocke_ir_builder_init(b, name) != ROCKE_OK)
            return NULL;
        return rocke_build_conv_dgrad_depth_fold(b, spec, arch);
    });
}

void rocke_depth_fold_weights_grid(const rocke_dgrad_depth_fold_spec_t* spec,
                                   long long elems,
                                   int* out_gx,
                                   int* out_gy,
                                   int* out_gz)
{
    const long long bs = spec->block_size;
    long long gx = bs > 0 ? (elems + bs - 1) / bs : 1;
    *out_gx = (int)(gx < 1 ? 1 : gx);
    *out_gy = 1;
    *out_gz = 1;
}

void rocke_depth_fold_overlap_add_grid(const rocke_dgrad_depth_fold_spec_t* spec,
                                       long long n,
                                       long long depth,
                                       long long pixels,
                                       int* out_gx,
                                       int* out_gy,
                                       int* out_gz)
{
    const long long bs = spec->block_size;
    long long gx = bs > 0 ? (pixels + bs - 1) / bs : 1;
    *out_gx = (int)(gx < 1 ? 1 : gx);
    *out_gy = (int)depth;
    *out_gz = (int)n;
}

rocke_status_t rocke_depth_fold_signature(rocke_arena_t* arena,
                                          const rocke_dgrad_depth_fold_spec_t* spec,
                                          const rocke_sig_entry_t** out_items,
                                          size_t* out_count)
{
    rocke_signature_builder_t sb;
    rocke_status_t st;
    if(arena == NULL || spec == NULL || out_items == NULL || out_count == NULL)
        return ROCKE_ERR_VALUE;
    st = rocke_signature_builder_init(&sb, arena);
    if(st != ROCKE_OK)
        return st;
    if(spec->kind == ROCKE_DEPTH_FOLD_WEIGHTS)
    {
        rocke_signature_builder_ptr(&sb, "w_ptr", "fp32", NULL);
        rocke_signature_builder_ptr(&sb, "wt_ptr", "fp32", NULL);
        rocke_signature_builder_scalar(&sb, "elems", "i32");
        rocke_signature_builder_scalar(&sb, "taps", "i32");
        rocke_signature_builder_scalar(&sb, "yx", "i32");
        rocke_signature_builder_scalar(&sb, "w_bytes", "i32");
        rocke_signature_builder_scalar(&sb, "wt_bytes", "i32");
    }
    else if(spec->kind == ROCKE_DEPTH_FOLD_GATHER)
    {
        rocke_signature_builder_ptr(&sb, "x_ptr", "fp32", NULL);
        rocke_signature_builder_ptr(&sb, "xs_ptr", "fp32", NULL);
        rocke_signature_builder_scalar(&sb, "pix", "i32");
        rocke_signature_builder_scalar(&sb, "depth", "i32");
        rocke_signature_builder_scalar(&sb, "x_bytes", "i32");
        rocke_signature_builder_scalar(&sb, "xs_bytes", "i32");
    }
    else
    {
        rocke_signature_builder_ptr(&sb, "z_ptr", "fp32", NULL);
        rocke_signature_builder_ptr(&sb, "dx_ptr", "fp32", NULL);
        rocke_signature_builder_scalar(&sb, "pix", "i32");
        rocke_signature_builder_scalar(&sb, "depth", "i32");
        rocke_signature_builder_scalar(&sb, "z_bytes", "i32");
        rocke_signature_builder_scalar(&sb, "dx_bytes", "i32");
    }
    return rocke_signature_builder_build(&sb, out_items, out_count);
}

rocke_status_t rocke_dgrad_depth_fold_lower_to_llvm(const rocke_dgrad_depth_fold_spec_t* spec,
                                                    const char* arch,
                                                    rocke_llvm_flavor_t flavor,
                                                    char** out_ll,
                                                    char* err,
                                                    size_t err_cap)
{
    rocke_ir_builder_t b;
    rocke_kernel_def_t* k;
    rocke_status_t st;

    if(out_ll != NULL)
        *out_ll = NULL;
    if(spec == NULL || out_ll == NULL)
        return ROCKE_ERR_VALUE;
    if(arch == NULL)
        arch = "gfx950";

    k = rocke_build_conv_dgrad_depth_fold_new(&b, spec, arch);
    if(k == NULL)
    {
        /* Capture status BEFORE free (free memsets struct to zero). */
        st = rocke_ir_builder_status(&b);
        if(err != NULL && err_cap > 0)
        {
            const char* m = rocke_ir_builder_error(&b);
            size_t n;
            if(m == NULL)
                m = "build_conv_dgrad_depth_fold failed";
            n = strlen(m);
            if(n >= err_cap)
                n = err_cap - 1;
            memcpy(err, m, n);
            err[n] = '\0';
        }
        rocke_ir_builder_free(&b);
        return (st == ROCKE_OK) ? ROCKE_ERR_VALUE : st;
    }
    st = rocke_lower_kernel_to_llvm_ex(k, flavor, arch, out_ll, err, err_cap);
    rocke_ir_builder_free(&b);
    return st;
}
