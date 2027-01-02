// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * conv_nchw_phase.cpp -- C++ engine port of build_subsample / build_scatter in
 * library/kernels/common/conv_direct_nchw_phase.py: the helper kernels of the
 * phase-split native-NCHW plans for 1x1 stride-2 rows.
 *
 * Every IR op (including each arith.constant) is emitted in the order the
 * Python builder emits it; see the byte-identity contract at the top of
 * rocke/instance_conv_direct_wgrad_internal.hpp (the `Em` helpers: at most
 * one emitting argument per call).
 */
#include "rocke/instance_conv_nchw_phase.h"

#include <string.h>

#include <string>
#include <vector>

#include "rocke/helper_rocke.helpers.spec.h" /* rocke_kernel_name_join */
#include "rocke/instance_conv_direct_wgrad_internal.hpp" /* Em, V, build_new */
#include "rocke/ir_internal.h" /* rocke_i_set_err_msg */

using rocke_dwg::Em;
using rocke_dwg::V;

namespace
{

constexpr int kBlock = 256;
constexpr int kElems = 8; /* _SS_E: elements (pairs) per thread */

bool dtype_ok(const char* d)
{
    return d != NULL && (strcmp(d, "fp16") == 0 || strcmp(d, "bf16") == 0);
}

bool is_bf16(const char* d)
{
    return d != NULL && strcmp(d, "bf16") == 0;
}

rocke_status_t name_of(const char* name, const char* dtype, char* out, size_t out_cap)
{
    const char* parts[] = {is_bf16(dtype) ? "bf16" : ""};
    return rocke_kernel_name_join(name, parts, 1, NULL, NULL, 0, out, out_cap, NULL);
}

/* `raise ValueError(f"dtype {spec.dtype!r}")`. */
bool refuse_dtype(rocke_ir_builder_t* b, const char* dtype)
{
    if(dtype_ok(dtype))
    {
        return false;
    }
    if(b->status == ROCKE_OK)
    {
        std::string msg = dtype ? std::string("dtype '") + dtype + "'" : std::string("dtype None");
        rocke_i_set_err_msg(b, ROCKE_ERR_VALUE, msg.c_str());
    }
    return true;
}

/* b.param(name, PtrType(et, "global"), noalias=True, readonly / writeonly,
 * align=align). */
V ptr_param(rocke_ir_builder_t* b, const char* name, const rocke_type_t* et, bool ro, int align)
{
    rocke_param_opts_t o;
    memset(&o, 0, sizeof o);
    o.noalias = o.noalias_set = true;
    if(ro)
    {
        o.readonly = o.readonly_set = true;
    }
    else
    {
        o.writeonly = o.writeonly_set = true;
    }
    o.align = align;
    o.align_set = true;
    return rocke_b_param(b, name, rocke_ptr_type(b, et, "global"), &o);
}

V i32_param(rocke_ir_builder_t* b, const char* name)
{
    return rocke_b_param(b, name, rocke_i32(), NULL);
}

/* do_magic_division_dynamic: umul_hi + add nuw + lshr. */
V magic_div(rocke_ir_builder_t* b, V t, V mul_v, V shift_v)
{
    V tmp = rocke_b_umul_hi_i32(b, t, mul_v);
    V summed = rocke_b_add_nuw(b, tmp, t);
    return rocke_b_lshr(b, summed, shift_v);
}

/* g0 = block * (BLOCK * E) + tid; gs[q] = g0 + q * BLOCK. */
std::vector<V> slots(Em& e)
{
    V bid = rocke_b_block_id_x(e.b);
    V g_1 = e.muli(bid, kBlock * kElems);
    V tid = rocke_b_thread_id_x(e.b);
    V g0 = e.add(g_1, tid);
    std::vector<V> gs;
    for(int q = 0; q < kElems; ++q)
    {
        gs.push_back(q ? e.addi(g0, q * kBlock) : g0);
    }
    return gs;
}

rocke_kernel_def_t* build_subsample(rocke_ir_builder_t* b, const rocke_nchw_subsample_spec_t* spec)
{
    if(refuse_dtype(b, spec->dtype))
    {
        return NULL;
    }
    Em e{b};
    const rocke_type_t* et = is_bf16(spec->dtype) ? rocke_bf16() : rocke_f16();
    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", kBlock);
    V x = ptr_param(b, "X", et, true, 2);
    V xs = ptr_param(b, "Xs", et, false, 2);
    V z = ptr_param(b, "Z", et, false, 16);
    V n = i32_param(b, "n");
    V H = i32_param(b, "H");
    V W = i32_param(b, "W");
    V Ho = i32_param(b, "Ho");
    V Wo = i32_param(b, "Wo");
    V z8 = i32_param(b, "z8");
    V mWo = i32_param(b, "mWo");
    V sWo = i32_param(b, "sWo");
    V mHo = i32_param(b, "mHo");
    V sHo = i32_param(b, "sHo");

    std::vector<V> gs = slots(e);
    V last = e.subi(n, 1);
    std::vector<V> vals;
    for(V g : gs)
    {
        /* all loads first (clamped in range), then the guarded stores */
        V gc = e.smin(g, last);
        V row = magic_div(b, gc, mWo, sWo);
        V j_1 = e.mul(row, Wo);
        V j = e.sub(gc, j_1);
        V nc = magic_div(b, row, mHo, sHo);
        V i_1 = e.mul(nc, Ho);
        V i = e.sub(row, i_1);
        V s_1 = e.mul(nc, H);
        V s_2 = e.muli(i, 2);
        V s_3 = e.add(s_1, s_2);
        V s_4 = e.mul(s_3, W);
        V s_5 = e.muli(j, 2);
        V src = e.add(s_4, s_5);
        vals.push_back(rocke_b_global_load(b, x, src, et, 2));
    }
    for(size_t q = 0; q < gs.size(); ++q)
    {
        V g = gs[q];
        V in_n = e.lt(g, n);
        e.if_(in_n, [&]() { rocke_b_global_store(b, xs, g, vals[q], 2); });
        V in_z = e.lt(g, z8);
        e.if_(in_z, [&]() {
            V zi = e.muli(g, 8);
            V zv = rocke_b_zero_vec(b, et, 8);
            rocke_b_global_store_vN(b, z, zi, zv, 8, 16);
        });
    }
    return rocke_ir_builder_ok(b) ? b->kernel : NULL;
}

rocke_kernel_def_t* build_scatter(rocke_ir_builder_t* b, const rocke_nchw_scatter_spec_t* spec)
{
    if(refuse_dtype(b, spec->dtype))
    {
        return NULL;
    }
    Em e{b};
    const rocke_type_t* et = is_bf16(spec->dtype) ? rocke_bf16() : rocke_f16();
    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", kBlock);
    V xs = ptr_param(b, "Xs", et, true, 2);
    V dx = ptr_param(b, "dX", et, false, 4);
    V n = i32_param(b, "n");
    V H = i32_param(b, "H");
    V W2 = i32_param(b, "W2");
    V Ho = i32_param(b, "Ho");
    V Wo = i32_param(b, "Wo");
    V mW2 = i32_param(b, "mW2");
    V sW2 = i32_param(b, "sW2");
    V mH = i32_param(b, "mH");
    V sH = i32_param(b, "sH");

    V zero2 = rocke_b_zero_vec(b, et, 2);
    V zero = rocke_b_vec_extract(b, zero2, 0);
    std::vector<V> gs = slots(e);
    V last = e.subi(n, 1);
    std::vector<V> vals;
    for(V g : gs)
    {
        V gc = e.smin(g, last);
        V row = magic_div(b, gc, mW2, sW2);
        V j_1 = e.mul(row, W2);
        V j = e.sub(gc, j_1);
        V nc = magic_div(b, row, mH, sH);
        V h_1 = e.mul(nc, H);
        V h = e.sub(row, h_1);
        V ev_1 = e.land(h, e.ci(1));
        V even = e.eqi(ev_1, 0);
        V s_1 = e.mul(nc, Ho);
        V s_2 = e.lshri(h, 1);
        V s_3 = e.add(s_1, s_2);
        V s_4 = e.mul(s_3, Wo);
        V src = e.add(s_4, j);
        src = e.select(even, src, e.ci(0));
        V v = rocke_b_global_load(b, xs, src, et, 2);
        vals.push_back(e.select(even, v, zero));
    }
    for(size_t q = 0; q < gs.size(); ++q)
    {
        V g = gs[q];
        V in_n = e.lt(g, n);
        e.if_(in_n, [&]() {
            V di = e.muli(g, 2);
            V pair[2] = {vals[q], zero};
            V pk = rocke_b_vec_pack(b, pair, 2, et);
            rocke_b_global_store_vN(b, dx, di, pk, 2, 4);
        });
    }
    return rocke_ir_builder_ok(b) ? b->kernel : NULL;
}

} // namespace

extern "C" rocke_nchw_subsample_spec_t rocke_nchw_subsample_spec_default(void)
{
    rocke_nchw_subsample_spec_t s;
    s.dtype = "fp16";
    s.name = "conv_nchw_subsample2";
    return s;
}

extern "C" rocke_nchw_scatter_spec_t rocke_nchw_scatter_spec_default(void)
{
    rocke_nchw_scatter_spec_t s;
    s.dtype = "fp16";
    s.name = "conv_nchw_scatter2";
    return s;
}

extern "C" rocke_status_t rocke_nchw_subsample_kernel_name(const rocke_nchw_subsample_spec_t* s,
                                                           char* out,
                                                           size_t out_cap)
{
    return s == NULL ? ROCKE_ERR_VALUE : name_of(s->name, s->dtype, out, out_cap);
}

extern "C" rocke_status_t
    rocke_nchw_scatter_kernel_name(const rocke_nchw_scatter_spec_t* s, char* out, size_t out_cap)
{
    return s == NULL ? ROCKE_ERR_VALUE : name_of(s->name, s->dtype, out, out_cap);
}

extern "C" rocke_kernel_def_t* rocke_build_nchw_subsample(rocke_ir_builder_t* b,
                                                          const rocke_nchw_subsample_spec_t* spec,
                                                          const char* arch)
{
    (void)arch;
    if(b == NULL || spec == NULL)
    {
        return NULL;
    }
    return build_subsample(b, spec);
}

extern "C" rocke_kernel_def_t* rocke_build_nchw_scatter(rocke_ir_builder_t* b,
                                                        const rocke_nchw_scatter_spec_t* spec,
                                                        const char* arch)
{
    (void)arch;
    if(b == NULL || spec == NULL)
    {
        return NULL;
    }
    return build_scatter(b, spec);
}

extern "C" rocke_kernel_def_t* rocke_build_nchw_subsample_new(
    rocke_ir_builder_t* b, const rocke_nchw_subsample_spec_t* spec, const char* arch)
{
    return rocke_dwg::build_new(
        b,
        spec != NULL,
        "build_subsample",
        [&](char* out, size_t cap) { return rocke_nchw_subsample_kernel_name(spec, out, cap); },
        [&]() { return rocke_build_nchw_subsample(b, spec, arch); });
}

extern "C" rocke_kernel_def_t* rocke_build_nchw_scatter_new(rocke_ir_builder_t* b,
                                                            const rocke_nchw_scatter_spec_t* spec,
                                                            const char* arch)
{
    return rocke_dwg::build_new(
        b,
        spec != NULL,
        "build_scatter",
        [&](char* out, size_t cap) { return rocke_nchw_scatter_kernel_name(spec, out, cap); },
        [&]() { return rocke_build_nchw_scatter(b, spec, arch); });
}
