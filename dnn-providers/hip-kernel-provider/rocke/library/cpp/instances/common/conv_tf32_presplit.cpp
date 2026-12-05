/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * C99 port of library/kernels/common/conv_tf32_presplit.py
 *
 * TF32 global pre-split: each thread loads `vec` consecutive fp32 elements,
 * splits them with the pre-split tile's own BF16x3 split
 * (rocke_conv_tf32_presplit_elem / _vec) and stores the 2 * vec bf16 halves,
 * per chunk of `group` lanes the big halves then the small ones. Every SSA
 * value is bound in the Python builder's evaluation order.
 */

#include <stdio.h>
#include <string.h>

#include "rocke/instance_conv_tf32_presplit.h"

#include "rocke/error_boundary.hpp" /* ckc::guard_builder */
#include "rocke/helper_rocke.helpers.spec.h" /* rocke_kernel_name_join, SignatureBuilder */
#include "rocke/instance_conv_implicit_gemm_internal.h" /* rocke_conv_tf32_presplit_* */
#include "rocke/ir.h"
#include "rocke/ir_internal.h" /* rocke_i_set_err */
#include "rocke/lower_llvm.h"

/* The widest per-thread vector: vec <= 4. */
#define ROCKE_TF32_PRESPLIT_MAX_VEC 4

/* ---- spec helpers -------------------------------------------------------- */

rocke_tf32_presplit_spec_t rocke_tf32_presplit_spec_default(void)
{
    rocke_tf32_presplit_spec_t s;
    memset(&s, 0, sizeof(s));
    s.group = 4;
    s.vec = 4;
    s.block_size = 256;
    s.name = "conv_tf32_presplit";
    return s;
}

rocke_status_t rocke_tf32_presplit_kernel_name(const rocke_tf32_presplit_spec_t* spec,
                                               char* out,
                                               size_t out_cap)
{
    /* Python: kernel_name_join(name, f"g{group}", f"v{vec}", f"b{block_size}") */
    char g_buf[24];
    char v_buf[24];
    char b_buf[24];
    const char* parts[3];
    if(spec == NULL || out == NULL)
        return ROCKE_ERR_VALUE;
    snprintf(g_buf, sizeof(g_buf), "g%d", spec->group);
    snprintf(v_buf, sizeof(v_buf), "v%d", spec->vec);
    snprintf(b_buf, sizeof(b_buf), "b%d", spec->block_size);
    parts[0] = g_buf;
    parts[1] = v_buf;
    parts[2] = b_buf;
    return rocke_kernel_name_join(spec->name ? spec->name : "conv_tf32_presplit",
                                  parts,
                                  3,
                                  NULL,
                                  NULL,
                                  0,
                                  out,
                                  out_cap,
                                  NULL);
}

bool rocke_tf32_presplit_is_valid_spec(const rocke_tf32_presplit_spec_t* spec,
                                       char* reason,
                                       size_t reason_cap)
{
    if(spec == NULL)
    {
        if(reason && reason_cap > 0)
            snprintf(reason, reason_cap, "spec is NULL");
        return false;
    }
    if(spec->group != 1 && spec->group != 2 && spec->group != 4)
    {
        if(reason && reason_cap > 0)
            snprintf(reason, reason_cap, "group must be 1, 2 or 4 (got %d)", spec->group);
        return false;
    }
    if(spec->vec != 1 && spec->vec != 2 && spec->vec != 4)
    {
        if(reason && reason_cap > 0)
            snprintf(reason, reason_cap, "vec must be 1, 2 or 4 (got %d)", spec->vec);
        return false;
    }
    if(spec->vec % spec->group)
    {
        if(reason && reason_cap > 0)
            snprintf(reason,
                     reason_cap,
                     "vec must be a multiple of group (got vec %d, group %d)",
                     spec->vec,
                     spec->group);
        return false;
    }
    if(spec->block_size != 64 && spec->block_size != 128 && spec->block_size != 256
       && spec->block_size != 512 && spec->block_size != 1024)
    {
        if(reason && reason_cap > 0)
            snprintf(reason,
                     reason_cap,
                     "block_size must be 64, 128, 256, 512 or 1024 (got %d)",
                     spec->block_size);
        return false;
    }
    return true;
}

/* ---- main builder -------------------------------------------------------- */

rocke_kernel_def_t* rocke_build_conv_tf32_presplit(rocke_ir_builder_t* b,
                                                   const rocke_tf32_presplit_spec_t* spec,
                                                   const char* arch)
{
    char reason[256];
    (void)arch;
    if(b == NULL || spec == NULL)
        return NULL;
    if(!rocke_tf32_presplit_is_valid_spec(spec, reason, sizeof(reason)))
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "tf32_presplit: %s", reason);
        return NULL;
    }

    const int vec = spec->vec;
    const int group = spec->group;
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

    rocke_value_t* x_ptr = rocke_b_param(b, "x_ptr", rocke_ptr_type(b, rocke_f32(), "global"), &ro);
    rocke_value_t* ws_ptr
        = rocke_b_param(b, "ws_ptr", rocke_ptr_type(b, rocke_bf16(), "global"), &wo);
    rocke_value_t* elems = rocke_b_param(b, "elems", rocke_i32(), NULL);
    rocke_b_param(b, "x_bytes", rocke_i32(), NULL); /* ABI boundary */
    rocke_b_param(b, "ws_bytes", rocke_i32(), NULL); /* ABI boundary */

    /* gid = block_id_x * block_size + thread_id_x; idx = gid * vec */
    rocke_value_t* bid = rocke_b_block_id_x(b);
    rocke_value_t* c_bs = rocke_b_const_i32(b, spec->block_size);
    rocke_value_t* base = rocke_b_mul(b, bid, c_bs);
    rocke_value_t* tid = rocke_b_thread_id_x(b);
    rocke_value_t* gid = rocke_b_add(b, base, tid);
    rocke_value_t* idx = rocke_b_mul(b, gid, rocke_b_const_i32(b, vec));

    rocke_if_t guard = rocke_b_scf_if(b, rocke_b_cmp_lt(b, idx, elems));
    rocke_b_region_enter(b, guard.then_region);
    {
        rocke_value_t* big_l[ROCKE_TF32_PRESPLIT_MAX_VEC];
        rocke_value_t* small_l[ROCKE_TF32_PRESPLIT_MAX_VEC];
        rocke_value_t* lanes[2 * ROCKE_TF32_PRESPLIT_MAX_VEC];
        if(vec == 1)
        {
            rocke_value_t* x = rocke_b_global_load_f32(b, x_ptr, idx, 4);
            rocke_conv_tf32_presplit_elem(b, x, &big_l[0], &small_l[0]);
        }
        else
        {
            rocke_value_t* big = NULL;
            rocke_value_t* small = NULL;
            rocke_value_t* v = rocke_b_global_load_vN(b, x_ptr, idx, rocke_f32(), vec, 0);
            rocke_conv_tf32_presplit_vec(b, v, vec, &big, &small);
            if(big == NULL || small == NULL)
            {
                rocke_b_region_leave(b);
                return NULL;
            }
            for(int i = 0; i < vec; ++i)
                big_l[i] = rocke_b_vec_extract(b, big, i);
            for(int i = 0; i < vec; ++i)
                small_l[i] = rocke_b_vec_extract(b, small, i);
        }
        /* Python tf32_presplit_interleave: per chunk of `group` lanes, its
         * big halves then its small halves. */
        int n_lanes = 0;
        for(int j = 0; j < vec; j += group)
        {
            for(int i = 0; i < group; ++i)
                lanes[n_lanes++] = big_l[j + i];
            for(int i = 0; i < group; ++i)
                lanes[n_lanes++] = small_l[j + i];
        }
        rocke_value_t* off = rocke_b_add(b, idx, idx);
        rocke_value_t* packed = rocke_b_vec_pack(b, lanes, n_lanes, rocke_bf16());
        rocke_b_global_store_vN(b, ws_ptr, off, packed, 2 * vec, 0);
    }
    rocke_b_region_leave(b);

    if(!rocke_ir_builder_ok(b))
        return NULL;
    return b->kernel;
}

rocke_kernel_def_t* rocke_build_conv_tf32_presplit_new(rocke_ir_builder_t* b,
                                                       const rocke_tf32_presplit_spec_t* spec,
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
            rocke_i_set_err_msg(b, ROCKE_ERR_VALUE, "build_conv_tf32_presplit: null spec");
            return NULL;
        }
        /* Python: spec.validate() runs before IRBuilder(spec.kernel_name()). */
        if(!rocke_tf32_presplit_is_valid_spec(spec, reason, sizeof(reason)))
        {
            rocke_i_set_err(b, ROCKE_ERR_VALUE, "tf32_presplit: %s", reason);
            return NULL;
        }
        if(rocke_tf32_presplit_kernel_name(spec, name, sizeof(name)) != ROCKE_OK)
        {
            rocke_i_set_err_msg(
                b, ROCKE_ERR_VALUE, "build_conv_tf32_presplit: kernel name does not fit");
            return NULL;
        }
        if(rocke_ir_builder_init(b, name) != ROCKE_OK)
            return NULL;
        return rocke_build_conv_tf32_presplit(b, spec, arch);
    });
}

void rocke_tf32_presplit_grid(
    const rocke_tf32_presplit_spec_t* spec, long long elems, int* out_gx, int* out_gy, int* out_gz)
{
    const long long per_block = (long long)spec->vec * (long long)spec->block_size;
    long long gx = per_block > 0 ? (elems + per_block - 1) / per_block : 1;
    *out_gx = (int)(gx < 1 ? 1 : gx);
    *out_gy = 1;
    *out_gz = 1;
}

long long rocke_tf32_presplit_image_nbytes(long long elems)
{
    const long long a = ROCKE_TF32_PRESPLIT_ALIGN;
    return (4 * elems + a - 1) / a * a;
}

rocke_status_t rocke_tf32_presplit_signature(rocke_arena_t* arena,
                                             const rocke_tf32_presplit_spec_t* spec,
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
    rocke_signature_builder_ptr(&sb, "x_ptr", "fp32", NULL);
    rocke_signature_builder_ptr(&sb, "ws_ptr", "bf16", NULL);
    rocke_signature_builder_scalar(&sb, "elems", "i32");
    rocke_signature_builder_scalar(&sb, "x_bytes", "i32");
    rocke_signature_builder_scalar(&sb, "ws_bytes", "i32");
    return rocke_signature_builder_build(&sb, out_items, out_count);
}

rocke_status_t rocke_tf32_presplit_lower_to_llvm(const rocke_tf32_presplit_spec_t* spec,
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

    k = rocke_build_conv_tf32_presplit_new(&b, spec, arch);
    if(k == NULL)
    {
        /* Capture status BEFORE free (free memsets struct to zero). */
        st = rocke_ir_builder_status(&b);
        if(err != NULL && err_cap > 0)
        {
            const char* m = rocke_ir_builder_error(&b);
            size_t n;
            if(m == NULL)
                m = "build_conv_tf32_presplit failed";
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

/* ======================= HaloPadSpec / build_conv_halo_pad ================== */

rocke_halo_pad_spec_t rocke_halo_pad_spec_default(void)
{
    rocke_halo_pad_spec_t s;
    memset(&s, 0, sizeof(s));
    s.group = 0;
    s.vec = 4;
    s.block_size = 256;
    s.name = "conv_halo_pad";
    return s;
}

rocke_status_t
    rocke_halo_pad_kernel_name(const rocke_halo_pad_spec_t* spec, char* out, size_t out_cap)
{
    /* Python: kernel_name_join(name, "f32" | f"g{group}", f"v{vec}", f"b{block_size}") */
    char g_buf[24];
    char v_buf[24];
    char b_buf[24];
    const char* parts[3];
    if(spec == NULL || out == NULL)
        return ROCKE_ERR_VALUE;
    if(spec->group)
        snprintf(g_buf, sizeof(g_buf), "g%d", spec->group);
    else
        snprintf(g_buf, sizeof(g_buf), "f32");
    snprintf(v_buf, sizeof(v_buf), "v%d", spec->vec);
    snprintf(b_buf, sizeof(b_buf), "b%d", spec->block_size);
    parts[0] = g_buf;
    parts[1] = v_buf;
    parts[2] = b_buf;
    return rocke_kernel_name_join(
        spec->name ? spec->name : "conv_halo_pad", parts, 3, NULL, NULL, 0, out, out_cap, NULL);
}

bool rocke_halo_pad_is_valid_spec(const rocke_halo_pad_spec_t* spec,
                                  char* reason,
                                  size_t reason_cap)
{
    if(spec == NULL)
    {
        if(reason && reason_cap > 0)
            snprintf(reason, reason_cap, "spec is NULL");
        return false;
    }
    if(spec->group != 0 && spec->group != 1 && spec->group != 2 && spec->group != 4)
    {
        if(reason && reason_cap > 0)
            snprintf(reason, reason_cap, "group must be 0, 1, 2 or 4 (got %d)", spec->group);
        return false;
    }
    if(spec->vec != 1 && spec->vec != 2 && spec->vec != 4)
    {
        if(reason && reason_cap > 0)
            snprintf(reason, reason_cap, "vec must be 1, 2 or 4 (got %d)", spec->vec);
        return false;
    }
    if(spec->group && spec->vec % spec->group)
    {
        if(reason && reason_cap > 0)
            snprintf(reason,
                     reason_cap,
                     "vec must be a multiple of group (got vec %d, group %d)",
                     spec->vec,
                     spec->group);
        return false;
    }
    if(spec->block_size != 64 && spec->block_size != 128 && spec->block_size != 256
       && spec->block_size != 512 && spec->block_size != 1024)
    {
        if(reason && reason_cap > 0)
            snprintf(reason,
                     reason_cap,
                     "block_size must be 64, 128, 256, 512 or 1024 (got %d)",
                     spec->block_size);
        return false;
    }
    return true;
}

rocke_kernel_def_t* rocke_build_conv_halo_pad(rocke_ir_builder_t* b,
                                              const rocke_halo_pad_spec_t* spec,
                                              const char* arch)
{
    char reason[256];
    (void)arch;
    if(b == NULL || spec == NULL)
        return NULL;
    if(!rocke_halo_pad_is_valid_spec(spec, reason, sizeof(reason)))
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "halo_pad: %s", reason);
        return NULL;
    }

    const int vec = spec->vec;
    const int group = spec->group;
    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", spec->block_size);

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

    rocke_value_t* x_ptr = rocke_b_param(b, "x_ptr", rocke_ptr_type(b, rocke_f32(), "global"), &ro);
    rocke_value_t* ws_ptr = rocke_b_param(
        b, "ws_ptr", rocke_ptr_type(b, group ? rocke_bf16() : rocke_f32(), "global"), &wo);
    rocke_value_t* dims = rocke_b_param(b, "dims", rocke_i32(), NULL);
    rocke_value_t* hgt = rocke_b_param(b, "hgt", rocke_i32(), NULL);
    rocke_value_t* wc = rocke_b_param(b, "wc", rocke_i32(), NULL);
    rocke_value_t* pd = rocke_b_param(b, "pd", rocke_i32(), NULL);
    rocke_value_t* ph = rocke_b_param(b, "ph", rocke_i32(), NULL);
    rocke_value_t* lead = rocke_b_param(b, "lead", rocke_i32(), NULL);
    rocke_value_t* wpc = rocke_b_param(b, "wpc", rocke_i32(), NULL);
    rocke_value_t* dpn = rocke_b_param(b, "dpn", rocke_i32(), NULL);
    rocke_value_t* hpn = rocke_b_param(b, "hpn", rocke_i32(), NULL);
    rocke_b_param(b, "x_bytes", rocke_i32(), NULL); /* ABI boundary */
    rocke_b_param(b, "ws_bytes", rocke_i32(), NULL); /* ABI boundary */

    rocke_value_t* hp = rocke_b_block_id_x(b);
    rocke_value_t* dp = rocke_b_block_id_y(b);
    rocke_value_t* n = rocke_b_block_id_z(b);
    rocke_value_t* h_ge = rocke_b_cmp_ge(b, hp, ph);
    rocke_value_t* h_hi = rocke_b_add(b, ph, hgt);
    rocke_value_t* h_lt = rocke_b_cmp_lt(b, hp, h_hi);
    rocke_value_t* h_ok = rocke_b_land(b, h_ge, h_lt);
    rocke_value_t* d_ge = rocke_b_cmp_ge(b, dp, pd);
    rocke_value_t* d_hi = rocke_b_add(b, pd, dims);
    rocke_value_t* d_lt = rocke_b_cmp_lt(b, dp, d_hi);
    rocke_value_t* d_ok = rocke_b_land(b, d_ge, d_lt);
    rocke_value_t* row_ok = rocke_b_land(b, h_ok, d_ok);
    rocke_value_t* dst_row = rocke_b_mul(b, rocke_b_add(b, rocke_b_mul(b, n, dpn), dp), hpn);
    dst_row = rocke_b_mul(b, rocke_b_add(b, dst_row, hp), wpc);
    rocke_value_t* s_nd = rocke_b_mul(b, n, dims);
    rocke_value_t* s_dd = rocke_b_sub(b, dp, pd);
    rocke_value_t* s_a = rocke_b_add(b, s_nd, s_dd);
    rocke_value_t* s_m = rocke_b_mul(b, s_a, hgt);
    rocke_value_t* s_hh = rocke_b_sub(b, hp, ph);
    rocke_value_t* s_b = rocke_b_add(b, s_m, s_hh);
    rocke_value_t* src_row = rocke_b_mul(b, s_b, wc);
    rocke_value_t* lead_end = rocke_b_add(b, lead, wc);
    const int zeros_n = group ? 2 * vec : vec;
    rocke_value_t* zero_v = NULL;
    {
        rocke_value_t* z0 = rocke_b_const_f32(b, 0.0);
        if(vec > 1)
        {
            rocke_value_t* zl[ROCKE_TF32_PRESPLIT_MAX_VEC];
            for(int i = 0; i < vec; ++i)
                zl[i] = z0;
            zero_v = rocke_b_vec_pack(b, zl, vec, rocke_f32());
        }
        else
            zero_v = z0;
    }
    rocke_value_t* step = rocke_b_const_i32(b, spec->block_size * vec);
    rocke_value_t* t_x = rocke_b_thread_id_x(b);
    rocke_value_t* c_vec = rocke_b_const_i32(b, vec);
    rocke_value_t* e_lo = rocke_b_mul(b, t_x, c_vec);
    rocke_for_t loop = rocke_b_scf_for(b, e_lo, wpc, step, "e");
    rocke_b_region_enter(b, loop.body);
    {
        rocke_value_t* e = loop.iv;
        rocke_value_t* e_ge = rocke_b_cmp_ge(b, e, lead);
        rocke_value_t* e_lt = rocke_b_cmp_lt(b, e, lead_end);
        rocke_value_t* e_ok = rocke_b_land(b, e_ge, e_lt);
        rocke_value_t* inside = rocke_b_land(b, row_ok, e_ok);
        rocke_value_t* dst = rocke_b_add(b, dst_row, e);
        rocke_value_t* dst_idx = group ? rocke_b_add(b, dst, dst) : dst;
        rocke_if_t g_in = rocke_b_scf_if(b, inside);
        rocke_b_region_enter(b, g_in.then_region);
        {
            rocke_value_t* e_off = rocke_b_sub(b, e, lead);
            rocke_value_t* src = rocke_b_add(b, src_row, e_off);
            if(!group)
            {
                if(vec == 1)
                {
                    rocke_value_t* x = rocke_b_global_load_f32(b, x_ptr, src, 4);
                    rocke_b_global_store_vN(b, ws_ptr, dst_idx, x, 1, 0);
                }
                else
                {
                    rocke_value_t* v = rocke_b_global_load_vN(b, x_ptr, src, rocke_f32(), vec, 0);
                    rocke_b_global_store_vN(b, ws_ptr, dst_idx, v, vec, 0);
                }
            }
            else
            {
                rocke_value_t* big_l[ROCKE_TF32_PRESPLIT_MAX_VEC];
                rocke_value_t* small_l[ROCKE_TF32_PRESPLIT_MAX_VEC];
                rocke_value_t* lanes[2 * ROCKE_TF32_PRESPLIT_MAX_VEC];
                if(vec == 1)
                {
                    rocke_value_t* x = rocke_b_global_load_f32(b, x_ptr, src, 4);
                    rocke_conv_tf32_presplit_elem(b, x, &big_l[0], &small_l[0]);
                }
                else
                {
                    rocke_value_t* big = NULL;
                    rocke_value_t* small = NULL;
                    rocke_value_t* v = rocke_b_global_load_vN(b, x_ptr, src, rocke_f32(), vec, 0);
                    rocke_conv_tf32_presplit_vec(b, v, vec, &big, &small);
                    if(big == NULL || small == NULL)
                    {
                        rocke_b_region_leave(b);
                        rocke_b_region_leave(b);
                        return NULL;
                    }
                    for(int i = 0; i < vec; ++i)
                        big_l[i] = rocke_b_vec_extract(b, big, i);
                    for(int i = 0; i < vec; ++i)
                        small_l[i] = rocke_b_vec_extract(b, small, i);
                }
                int n_lanes = 0;
                for(int j = 0; j < vec; j += group)
                {
                    for(int i = 0; i < group; ++i)
                        lanes[n_lanes++] = big_l[j + i];
                    for(int i = 0; i < group; ++i)
                        lanes[n_lanes++] = small_l[j + i];
                }
                rocke_value_t* packed = rocke_b_vec_pack(b, lanes, n_lanes, rocke_bf16());
                rocke_b_global_store_vN(b, ws_ptr, dst_idx, packed, 2 * vec, 0);
            }
        }
        rocke_b_region_leave(b);
        rocke_value_t* outside = rocke_b_lnot(b, inside);
        rocke_if_t g_out = rocke_b_scf_if(b, outside);
        rocke_b_region_enter(b, g_out.then_region);
        {
            if(group)
            {
                rocke_value_t* zb = rocke_b_trunc_f32_to_bf16(b, rocke_b_const_f32(b, 0.0));
                rocke_value_t* zl[2 * ROCKE_TF32_PRESPLIT_MAX_VEC];
                for(int i = 0; i < zeros_n; ++i)
                    zl[i] = zb;
                rocke_value_t* z = rocke_b_vec_pack(b, zl, zeros_n, rocke_bf16());
                rocke_b_global_store_vN(b, ws_ptr, dst_idx, z, zeros_n, 0);
            }
            else
                rocke_b_global_store_vN(b, ws_ptr, dst_idx, zero_v, vec, 0);
        }
        rocke_b_region_leave(b);
    }
    rocke_b_region_leave(b);

    if(!rocke_ir_builder_ok(b))
        return NULL;
    return b->kernel;
}

rocke_kernel_def_t* rocke_build_conv_halo_pad_new(rocke_ir_builder_t* b,
                                                  const rocke_halo_pad_spec_t* spec,
                                                  const char* arch)
{
    if(b != NULL)
        memset(b, 0, sizeof(*b));
    return ckc::guard_builder(b, [&]() -> rocke_kernel_def_t* {
        char name[256];
        char reason[256];
        if(b == NULL)
            return NULL;
        if(spec == NULL)
        {
            rocke_i_set_err_msg(b, ROCKE_ERR_VALUE, "build_conv_halo_pad: null spec");
            return NULL;
        }
        if(!rocke_halo_pad_is_valid_spec(spec, reason, sizeof(reason)))
        {
            rocke_i_set_err(b, ROCKE_ERR_VALUE, "halo_pad: %s", reason);
            return NULL;
        }
        if(rocke_halo_pad_kernel_name(spec, name, sizeof(name)) != ROCKE_OK)
        {
            rocke_i_set_err_msg(
                b, ROCKE_ERR_VALUE, "build_conv_halo_pad: kernel name does not fit");
            return NULL;
        }
        if(rocke_ir_builder_init(b, name) != ROCKE_OK)
            return NULL;
        return rocke_build_conv_halo_pad(b, spec, arch);
    });
}
