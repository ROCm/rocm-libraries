/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * C99 port of library/kernels/common/conv_dgrad_weight_flip.py
 *
 * W [G][kpg][T][cpg] -> W' [G][cpg][T][kpg] with the taps reversed, so a
 * stride-1 dgrad runs as a forward convolution of dY with W'. Each thread
 * moves an 8 x 8 block of 16-bit elements: eight 16-byte loads, a register
 * transpose, eight 16-byte stores. Every SSA value is bound in the Python
 * builder's evaluation order.
 */

#include <stdio.h>
#include <string.h>

#include "rocke/instance_conv_dgrad_weight_flip.h"

#include "rocke/error_boundary.hpp" /* ckc::guard_builder */
#include "rocke/helper_rocke.helpers.spec.h" /* rocke_kernel_name_join, SignatureBuilder */
#include "rocke/ir.h"
#include "rocke/ir_internal.h" /* rocke_i_set_err */
#include "rocke/lower_llvm.h"

/* 8 x 8 16-bit elements per thread (16-byte rows). Python: _BLK. */
#define ROCKE_DGRAD_WFLIP_BLK 8

/* ---- spec helpers -------------------------------------------------------- */

rocke_dgrad_weight_flip_spec_t rocke_dgrad_weight_flip_spec_default(void)
{
    rocke_dgrad_weight_flip_spec_t s;
    memset(&s, 0, sizeof(s));
    s.block_size = 64;
    s.name = "conv_dgrad_wflip";
    return s;
}

rocke_status_t rocke_dgrad_weight_flip_kernel_name(const rocke_dgrad_weight_flip_spec_t* spec,
                                                   char* out,
                                                   size_t out_cap)
{
    /* Python: kernel_name_join(name, f"b{block_size}", "b16") */
    char b_buf[24];
    const char* parts[2];
    if(spec == NULL || out == NULL)
        return ROCKE_ERR_VALUE;
    snprintf(b_buf, sizeof(b_buf), "b%d", spec->block_size);
    parts[0] = b_buf;
    parts[1] = "b16";
    return rocke_kernel_name_join(
        spec->name ? spec->name : "conv_dgrad_wflip", parts, 2, NULL, NULL, 0, out, out_cap, NULL);
}

bool rocke_dgrad_weight_flip_is_valid_spec(const rocke_dgrad_weight_flip_spec_t* spec,
                                           char* reason,
                                           size_t reason_cap)
{
    if(spec == NULL)
    {
        if(reason && reason_cap > 0)
            snprintf(reason, reason_cap, "spec is NULL");
        return false;
    }
    if(spec->block_size != 32 && spec->block_size != 64 && spec->block_size != 128
       && spec->block_size != 256)
    {
        if(reason && reason_cap > 0)
            snprintf(reason,
                     reason_cap,
                     "block_size must be 32, 64, 128 or 256 (got %d)",
                     spec->block_size);
        return false;
    }
    return true;
}

bool rocke_dgrad_weight_flip_supported(long long kpg, long long cpg)
{
    return kpg % ROCKE_DGRAD_WFLIP_BLK == 0 && cpg % ROCKE_DGRAD_WFLIP_BLK == 0;
}

/* ---- main builder -------------------------------------------------------- */

rocke_kernel_def_t* rocke_build_conv_dgrad_weight_flip(rocke_ir_builder_t* b,
                                                       const rocke_dgrad_weight_flip_spec_t* spec,
                                                       const char* arch)
{
    char reason[256];
    (void)arch;
    if(b == NULL || spec == NULL)
        return NULL;
    if(!rocke_dgrad_weight_flip_is_valid_spec(spec, reason, sizeof(reason)))
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "dgrad_weight_flip: %s", reason);
        return NULL;
    }
    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", spec->block_size);

    /* ---- params ---------------------------------------------------------- */
    rocke_param_opts_t ro;
    memset(&ro, 0, sizeof(ro));
    ro.noalias = ro.noalias_set = true;
    ro.readonly = ro.readonly_set = true;
    ro.align = 16;
    ro.align_set = true;

    rocke_param_opts_t wo;
    memset(&wo, 0, sizeof(wo));
    wo.noalias = wo.noalias_set = true;
    wo.writeonly = wo.writeonly_set = true;
    wo.align = 16;
    wo.align_set = true;

    rocke_value_t* w_ptr = rocke_b_param(b, "w_ptr", rocke_ptr_type(b, rocke_i16(), "global"), &ro);
    rocke_value_t* wt_ptr
        = rocke_b_param(b, "wt_ptr", rocke_ptr_type(b, rocke_i16(), "global"), &wo);
    rocke_value_t* kpg = rocke_b_param(b, "kpg", rocke_i32(), NULL);
    rocke_value_t* cpg = rocke_b_param(b, "cpg", rocke_i32(), NULL);
    rocke_value_t* taps = rocke_b_param(b, "taps", rocke_i32(), NULL);
    rocke_b_param(b, "w_bytes", rocke_i32(), NULL); /* ABI boundary */
    rocke_b_param(b, "wt_bytes", rocke_i32(), NULL); /* ABI boundary */

    /* k0 = (block_id_x * block_size + thread_id_x) * 8 */
    rocke_value_t* bid_x = rocke_b_block_id_x(b);
    rocke_value_t* c_bs = rocke_b_const_i32(b, spec->block_size);
    rocke_value_t* blk_base = rocke_b_mul(b, bid_x, c_bs);
    rocke_value_t* tid = rocke_b_thread_id_x(b);
    rocke_value_t* gid = rocke_b_add(b, blk_base, tid);
    rocke_value_t* k0 = rocke_b_mul(b, gid, rocke_b_const_i32(b, ROCKE_DGRAD_WFLIP_BLK));
    /* c0 = block_id_y * 8 */
    rocke_value_t* bid_y = rocke_b_block_id_y(b);
    rocke_value_t* c0 = rocke_b_mul(b, bid_y, rocke_b_const_i32(b, ROCKE_DGRAD_WFLIP_BLK));
    /* gz = block_id_z = g * taps + t; t_flip = taps - 1 - t */
    rocke_value_t* gz = rocke_b_block_id_z(b);
    rocke_value_t* g = rocke_b_div(b, gz, taps);
    rocke_value_t* g_taps = rocke_b_mul(b, g, taps);
    rocke_value_t* t = rocke_b_sub(b, gz, g_taps);
    rocke_value_t* taps_m1 = rocke_b_sub(b, taps, rocke_b_const_i32(b, 1));
    rocke_value_t* t_flip = rocke_b_sub(b, taps_m1, t);
    /* Group bases (elements): both tensors hold kpg * taps * cpg per group. */
    rocke_value_t* kt = rocke_b_mul(b, kpg, taps);
    rocke_value_t* ktc = rocke_b_mul(b, kt, cpg);
    rocke_value_t* gbase = rocke_b_mul(b, g, ktc);
    rocke_value_t* row_w = rocke_b_mul(b, taps, cpg); /* W  stride between k rows */
    rocke_value_t* row_wt = rocke_b_mul(b, taps, kpg); /* W' stride between c rows */

    rocke_if_t guard = rocke_b_scf_if(b, rocke_b_cmp_lt(b, k0, kpg));
    rocke_b_region_enter(b, guard.then_region);
    {
        /* src0 = gbase + (k0 * row_w + (t * cpg + c0)) */
        rocke_value_t* k_off = rocke_b_mul(b, k0, row_w);
        rocke_value_t* t_off = rocke_b_mul(b, t, cpg);
        rocke_value_t* tc = rocke_b_add(b, t_off, c0);
        rocke_value_t* in_g = rocke_b_add(b, k_off, tc);
        rocke_value_t* src0 = rocke_b_add(b, gbase, in_g);
        rocke_value_t* rows[ROCKE_DGRAD_WFLIP_BLK][ROCKE_DGRAD_WFLIP_BLK];
        for(int j = 0; j < ROCKE_DGRAD_WFLIP_BLK; ++j)
        {
            rocke_value_t* c_j = rocke_b_const_i32(b, j);
            rocke_value_t* j_off = rocke_b_mul(b, c_j, row_w);
            rocke_value_t* src = rocke_b_add(b, src0, j_off);
            rocke_value_t* v
                = rocke_b_global_load_vN(b, w_ptr, src, rocke_i16(), ROCKE_DGRAD_WFLIP_BLK, 0);
            for(int i = 0; i < ROCKE_DGRAD_WFLIP_BLK; ++i)
                rows[j][i] = rocke_b_vec_extract(b, v, i);
        }
        /* dst0 = gbase + (c0 * row_wt + (t_flip * kpg + k0)) */
        rocke_value_t* c_off = rocke_b_mul(b, c0, row_wt);
        rocke_value_t* tf_off = rocke_b_mul(b, t_flip, kpg);
        rocke_value_t* tk = rocke_b_add(b, tf_off, k0);
        rocke_value_t* out_g = rocke_b_add(b, c_off, tk);
        rocke_value_t* dst0 = rocke_b_add(b, gbase, out_g);
        for(int i = 0; i < ROCKE_DGRAD_WFLIP_BLK; ++i)
        {
            rocke_value_t* comps[ROCKE_DGRAD_WFLIP_BLK];
            for(int j = 0; j < ROCKE_DGRAD_WFLIP_BLK; ++j)
                comps[j] = rows[j][i];
            rocke_value_t* col = rocke_b_vec_pack(b, comps, ROCKE_DGRAD_WFLIP_BLK, rocke_i16());
            rocke_value_t* c_i = rocke_b_const_i32(b, i);
            rocke_value_t* i_off = rocke_b_mul(b, c_i, row_wt);
            rocke_value_t* dst = rocke_b_add(b, dst0, i_off);
            rocke_b_global_store_vN(b, wt_ptr, dst, col, ROCKE_DGRAD_WFLIP_BLK, 0);
        }
    }
    rocke_b_region_leave(b);

    if(!rocke_ir_builder_ok(b))
        return NULL;
    return b->kernel;
}

rocke_kernel_def_t* rocke_build_conv_dgrad_weight_flip_new(
    rocke_ir_builder_t* b, const rocke_dgrad_weight_flip_spec_t* spec, const char* arch)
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
            rocke_i_set_err_msg(b, ROCKE_ERR_VALUE, "build_conv_dgrad_weight_flip: null spec");
            return NULL;
        }
        /* Python: spec.validate() runs before IRBuilder(spec.kernel_name()). */
        if(!rocke_dgrad_weight_flip_is_valid_spec(spec, reason, sizeof(reason)))
        {
            rocke_i_set_err(b, ROCKE_ERR_VALUE, "dgrad_weight_flip: %s", reason);
            return NULL;
        }
        if(rocke_dgrad_weight_flip_kernel_name(spec, name, sizeof(name)) != ROCKE_OK)
        {
            rocke_i_set_err_msg(
                b, ROCKE_ERR_VALUE, "build_conv_dgrad_weight_flip: kernel name does not fit");
            return NULL;
        }
        if(rocke_ir_builder_init(b, name) != ROCKE_OK)
            return NULL;
        return rocke_build_conv_dgrad_weight_flip(b, spec, arch);
    });
}

void rocke_dgrad_weight_flip_grid(const rocke_dgrad_weight_flip_spec_t* spec,
                                  long long groups,
                                  long long kpg,
                                  long long cpg,
                                  long long taps,
                                  int* out_gx,
                                  int* out_gy,
                                  int* out_gz)
{
    const long long per_block = (long long)ROCKE_DGRAD_WFLIP_BLK * (long long)spec->block_size;
    long long gx = per_block > 0 ? (kpg + per_block - 1) / per_block : 1;
    *out_gx = (int)(gx < 1 ? 1 : gx);
    *out_gy = (int)(cpg / ROCKE_DGRAD_WFLIP_BLK);
    *out_gz = (int)(groups * taps);
}

rocke_status_t rocke_dgrad_weight_flip_signature(rocke_arena_t* arena,
                                                 const rocke_dgrad_weight_flip_spec_t* spec,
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
    rocke_signature_builder_ptr(&sb, "w_ptr", "i16", NULL);
    rocke_signature_builder_ptr(&sb, "wt_ptr", "i16", NULL);
    rocke_signature_builder_scalar(&sb, "kpg", "i32");
    rocke_signature_builder_scalar(&sb, "cpg", "i32");
    rocke_signature_builder_scalar(&sb, "taps", "i32");
    rocke_signature_builder_scalar(&sb, "w_bytes", "i32");
    rocke_signature_builder_scalar(&sb, "wt_bytes", "i32");
    return rocke_signature_builder_build(&sb, out_items, out_count);
}

rocke_status_t rocke_dgrad_weight_flip_lower_to_llvm(const rocke_dgrad_weight_flip_spec_t* spec,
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

    k = rocke_build_conv_dgrad_weight_flip_new(&b, spec, arch);
    if(k == NULL)
    {
        /* Capture status BEFORE free (free memsets struct to zero). */
        st = rocke_ir_builder_status(&b);
        if(err != NULL && err_cap > 0)
        {
            const char* m = rocke_ir_builder_error(&b);
            size_t n;
            if(m == NULL)
                m = "build_conv_dgrad_weight_flip failed";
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
