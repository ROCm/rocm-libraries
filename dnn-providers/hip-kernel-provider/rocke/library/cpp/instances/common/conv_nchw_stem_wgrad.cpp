// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * conv_nchw_stem_wgrad.cpp -- C++ engine port of build_stem_phase_split /
 * build_stem_gather in library/kernels/common/conv_direct_nchw_stem_wgrad.py:
 * the helper kernels of the polyphase native-NCHW stem wgrad plan (the phase
 * split's factors 4 / 8 / 16, a patch wgrad's space-to-depth, are kernel-only).
 *
 * Every IR op (including each arith.constant) is emitted in the order the
 * Python builder emits it; see the byte-identity contract at the top of
 * rocke/instance_conv_direct_wgrad_internal.hpp (the `Em` helpers: at most
 * one emitting argument per call).
 */
#include "rocke/instance_conv_nchw_stem_wgrad.h"

#include <stdio.h>
#include <string.h>

#include <string>
#include <vector>

#include "rocke/helper_rocke.helpers.spec.h" /* rocke_kernel_name_join */
#include "rocke/instance_conv_direct_wgrad_internal.hpp" /* Em, V, build_new, pyfloordiv */
#include "rocke/ir_internal.h" /* rocke_i_set_err_msg */

using rocke_dwg::Em;
using rocke_dwg::V;

namespace
{

constexpr int kBlock = 256;
constexpr int kVec = 16; /* input elements per phase-split thread */

bool dtype_ok(const char* d)
{
    return d != NULL && (strcmp(d, "fp16") == 0 || strcmp(d, "bf16") == 0);
}

bool is_bf16(const char* d)
{
    return d != NULL && strcmp(d, "bf16") == 0;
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

/* b.add(b.mul(b.block_id_x(), ci(BLOCK)), b.thread_id_x()). */
V global_thread(const Em& e)
{
    V bid = rocke_b_block_id_x(e.b);
    V g_1 = e.muli(bid, kBlock);
    V tid = rocke_b_thread_id_x(e.b);
    return e.add(g_1, tid);
}

rocke_kernel_def_t* build_phase_split(rocke_ir_builder_t* b,
                                      const rocke_nchw_stem_phase_split_spec_t* spec)
{
    if(refuse_dtype(b, spec->dtype))
    {
        return NULL;
    }
    const int F = spec->factor;
    if(F != 2 && F != 4 && F != 8 && F != 16)
    {
        if(b->status == ROCKE_OK)
        {
            char msg[96];
            snprintf(msg, sizeof msg, "factor %d must be 2, 4, 8 or 16", F);
            rocke_i_set_err_msg(b, ROCKE_ERR_VALUE, msg);
        }
        return NULL;
    }
    const int nv = kVec / F;
    Em e{b};
    const rocke_type_t* et = is_bf16(spec->dtype) ? rocke_bf16() : rocke_f16();
    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", kBlock);
    V x = ptr_param(b, "X", et, true, 16);
    V xp = ptr_param(b, "Xp", et, false, 16);
    V z = ptr_param(b, "Z", et, false, 16);
    V n16 = i32_param(b, "n16");
    V H = i32_param(b, "H");
    V W = i32_param(b, "W");
    V z8 = i32_param(b, "z8");

    V g = global_thread(e);
    V in_z = e.lt(g, z8);
    e.if_(in_z, [&]() {
        V zi = e.muli(g, 8);
        V zv = rocke_b_zero_vec(b, et, 8);
        rocke_b_global_store_vN(b, z, zi, zv, 8, 16);
    });
    V in_n = e.lt(g, n16);
    e.if_(in_n, [&]() {
        V e0 = e.muli(g, kVec);
        V row = e.div(e0, W);
        V w0_1 = e.mul(row, W);
        V w0 = e.sub(e0, w0_1);
        V nc = e.div(row, H);
        V h_1 = e.mul(nc, H);
        V h = e.sub(row, h_1);
        V a = e.modi(h, F);
        V i2 = e.divi(h, F);
        V H2 = e.divi(H, F);
        V W2 = e.divi(W, F);
        V plane = e.mul(H2, W2);
        V v = rocke_b_global_load_vN(b, x, e0, et, kVec, 32);
        V ch_1 = e.muli(nc, F);
        V ch_2 = e.add(ch_1, a);
        V ch = e.muli(ch_2, F);
        V o_1 = e.mul(ch, plane);
        V o_2 = e.mul(i2, W2);
        V o_3 = e.add(o_1, o_2);
        V o_4 = e.divi(w0, F);
        V o = e.add(o_3, o_4);
        for(int q = 0; q < F; ++q)
        {
            V oq = o;
            if(q)
            {
                V kq = e.ci(q);
                V oq_1 = e.mul(kq, plane);
                oq = e.add(o, oq_1);
            }
            if(nv == 1)
            {
                V el = rocke_b_vec_extract(b, v, q);
                rocke_b_global_store(b, xp, oq, el, 2);
            }
            else
            {
                std::vector<V> parts;
                for(int j = 0; j < nv; ++j)
                {
                    parts.push_back(rocke_b_vec_extract(b, v, q + F * j));
                }
                V run = rocke_b_vec_pack(b, parts.data(), nv, et);
                rocke_b_global_store_vN(b, xp, oq, run, nv, 2 * nv);
            }
        }
    });
    return rocke_ir_builder_ok(b) ? b->kernel : NULL;
}

rocke_kernel_def_t* build_gather(rocke_ir_builder_t* b, const rocke_nchw_stem_gather_spec_t* spec)
{
    if(refuse_dtype(b, spec->dtype))
    {
        return NULL;
    }
    Em e{b};
    const rocke_type_t* et = is_bf16(spec->dtype) ? rocke_bf16() : rocke_f16();
    const int R = spec->R, P = spec->P;
    /* stem_phase_geometry(R, P): (T, pad). */
    const int pad = rocke_dwg::pyfloordiv(P + 1, 2);
    const int T = rocke_dwg::pyfloordiv(R - 1 - P, 2) + pad + 1;
    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", kBlock);
    V wp = ptr_param(b, "Wp", et, true, 2);
    V dw = ptr_param(b, "dW", et, false, 2);
    V n = i32_param(b, "n");
    V C = i32_param(b, "C");

    V o = global_thread(e);
    V in_n = e.lt(o, n);
    e.if_(in_n, [&]() {
        V t = e.modi(o, R * R);
        V kc = e.divi(o, R * R);
        V y = e.divi(t, R);
        V xx = e.modi(t, R);
        V uy = e.addi(y, 2 * pad - P);
        V ux = e.addi(xx, 2 * pad - P);
        V c = e.mod(kc, C);
        V k = e.div(kc, C);
        V ch_1 = e.muli(C, 4);
        V ch_2 = e.mul(k, ch_1);
        V ch_3 = e.muli(c, 4);
        V ch_4 = e.add(ch_2, ch_3);
        V ch_5 = e.modi(uy, 2);
        V ch_6 = e.muli(ch_5, 2);
        V ch_7 = e.modi(ux, 2);
        V ch_8 = e.add(ch_6, ch_7);
        V ch = e.add(ch_4, ch_8);
        V s_1 = e.muli(ch, T);
        V s_2 = e.divi(uy, 2);
        V s_3 = e.add(s_1, s_2);
        V s_4 = e.muli(s_3, T);
        V s_5 = e.divi(ux, 2);
        V src = e.add(s_4, s_5);
        V val = rocke_b_global_load(b, wp, src, et, 2);
        rocke_b_global_store(b, dw, o, val, 2);
    });
    return rocke_ir_builder_ok(b) ? b->kernel : NULL;
}

} // namespace

extern "C" rocke_nchw_stem_phase_split_spec_t rocke_nchw_stem_phase_split_spec_default(void)
{
    rocke_nchw_stem_phase_split_spec_t s;
    s.dtype = "fp16";
    s.factor = 2;
    s.name = "conv_nchw_stem_phase_split";
    return s;
}

extern "C" rocke_nchw_stem_gather_spec_t rocke_nchw_stem_gather_spec_default(void)
{
    rocke_nchw_stem_gather_spec_t s;
    s.R = 7;
    s.P = 3;
    s.dtype = "fp16";
    s.name = "conv_nchw_stem_wgrad_gather";
    return s;
}

extern "C" rocke_status_t rocke_nchw_stem_phase_split_kernel_name(
    const rocke_nchw_stem_phase_split_spec_t* s, char* out, size_t out_cap)
{
    if(s == NULL)
    {
        return ROCKE_ERR_VALUE;
    }
    char f[32];
    f[0] = '\0';
    if(s->factor != 2)
    {
        snprintf(f, sizeof f, "f%d", s->factor);
    }
    const char* parts[] = {f, is_bf16(s->dtype) ? "bf16" : ""};
    return rocke_kernel_name_join(s->name, parts, 2, NULL, NULL, 0, out, out_cap, NULL);
}

extern "C" rocke_status_t rocke_nchw_stem_gather_kernel_name(const rocke_nchw_stem_gather_spec_t* s,
                                                             char* out,
                                                             size_t out_cap)
{
    if(s == NULL)
    {
        return ROCKE_ERR_VALUE;
    }
    char rp[48];
    snprintf(rp, sizeof rp, "r%dp%d", s->R, s->P);
    const char* parts[] = {rp, is_bf16(s->dtype) ? "bf16" : ""};
    return rocke_kernel_name_join(s->name, parts, 2, NULL, NULL, 0, out, out_cap, NULL);
}

extern "C" rocke_kernel_def_t* rocke_build_nchw_stem_phase_split(
    rocke_ir_builder_t* b, const rocke_nchw_stem_phase_split_spec_t* spec, const char* arch)
{
    (void)arch;
    if(b == NULL || spec == NULL)
    {
        return NULL;
    }
    return build_phase_split(b, spec);
}

extern "C" rocke_kernel_def_t* rocke_build_nchw_stem_gather(
    rocke_ir_builder_t* b, const rocke_nchw_stem_gather_spec_t* spec, const char* arch)
{
    (void)arch;
    if(b == NULL || spec == NULL)
    {
        return NULL;
    }
    return build_gather(b, spec);
}

extern "C" rocke_kernel_def_t* rocke_build_nchw_stem_phase_split_new(
    rocke_ir_builder_t* b, const rocke_nchw_stem_phase_split_spec_t* spec, const char* arch)
{
    return rocke_dwg::build_new(
        b,
        spec != NULL,
        "build_stem_phase_split",
        [&](char* out, size_t cap) {
            return rocke_nchw_stem_phase_split_kernel_name(spec, out, cap);
        },
        [&]() { return rocke_build_nchw_stem_phase_split(b, spec, arch); });
}

extern "C" rocke_kernel_def_t* rocke_build_nchw_stem_gather_new(
    rocke_ir_builder_t* b, const rocke_nchw_stem_gather_spec_t* spec, const char* arch)
{
    return rocke_dwg::build_new(
        b,
        spec != NULL,
        "build_stem_gather",
        [&](char* out, size_t cap) { return rocke_nchw_stem_gather_kernel_name(spec, out, cap); },
        [&]() { return rocke_build_nchw_stem_gather(b, spec, arch); });
}
