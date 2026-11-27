// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * conv_dgrad_smallc_mfma.cpp -- C++ port of build_dgrad_smallc_mfma
 * (library/kernels/common/conv_dgrad_smallc_mfma.py): the wave64 MFMA small-C
 * stem dgrad (fp32 / TF32 storage) for gfx950. See the header and the Python
 * module for the algorithm.
 *
 * Every helper emits in PYTHON EVALUATION ORDER (arguments left-to-right,
 * innermost call first) so the SSA sequence -- and therefore the .ll bytes --
 * match exactly. Nested builder calls are hoisted into ordered locals: C++
 * leaves the evaluation order of call arguments unspecified.
 */
#include "rocke/instance_conv_dgrad_smallc_mfma.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>
#include <vector>

#include "rocke/arch_target.h" /* rocke_set_unknown_arch_reason */
#include "rocke/error_boundary.hpp" /* ckc::guard_builder boundary shim */
#include "rocke/helper_rocke.core.arch.h" /* rocke_archtarget_fits_lds, max_threads_per_block */
#include "rocke/helper_rocke.helpers.spec.h" /* rocke_kernel_name_join, rocke_ceil_div, ... */
#include "rocke/instance_conv_direct_grouped_internal.h" /* rocke_dconv_emit_params, f32 MMA */
#include "rocke/ir_internal.h" /* rocke_i_set_err_msg */
#include "rocke/lower_llvm.h"

/* conv_dgrad_smallc_mfma.DGRAD_SMALLC_MFMA_MAX_C / _VGPR_BUDGET / _FRAG /
 * _DEPTH / _OOB_OFFSET / _I32_MAX. */
#define DSM_MAX_C 4
#define DSM_VGPR_BUDGET 448
#define DSM_FRAG 8
#define DSM_DEPTH (4 * DSM_FRAG)
#define DSM_OOB_OFFSET (-2147483647LL - 1)
#define DSM_I32_MAX 2147483647LL

/* ===================================================================== *
 *  Spec defaults / derived geometry
 * ===================================================================== */

rocke_dgrad_smallc_mfma_spec_t rocke_dgrad_smallc_mfma_spec_default(void)
{
    rocke_dgrad_smallc_mfma_spec_t s;
    memset(&s, 0, sizeof(s));
    s.problem = rocke_direct_conv_problem_default();
    s.name = "dgrad_smallc_mfma";
    s.waves_c = 2;
    s.waves_p = 4;
    s.tiles_c = 1;
    s.tiles_p = 3;
    s.out_h = 32;
    s.out_w = 32;
    s.wave_size = 64;
    return s;
}

int rocke_dgrad_smallc_mfma_ncols(const rocke_dgrad_smallc_mfma_spec_t* spec)
{
    const rocke_direct_conv_problem_t* p = &spec->problem;
    return p->KH * p->KW * p->cpg;
}

int rocke_dgrad_smallc_mfma_col_tiles(const rocke_dgrad_smallc_mfma_spec_t* spec)
{
    return (int)rocke_ceil_div(rocke_dgrad_smallc_mfma_ncols(spec), 16);
}

int rocke_dgrad_smallc_mfma_group_tiles(const rocke_dgrad_smallc_mfma_spec_t* spec)
{
    return spec->waves_c * spec->tiles_c;
}

int rocke_dgrad_smallc_mfma_passes(const rocke_dgrad_smallc_mfma_spec_t* spec)
{
    const int gt = rocke_dgrad_smallc_mfma_group_tiles(spec);
    return (int)rocke_ceil_div(rocke_dgrad_smallc_mfma_col_tiles(spec), gt > 1 ? gt : 1);
}

namespace
{

/* Python floor division (the operands are non-negative where it is used, but
 * keep the semantics). */
int floordiv(int a, int b)
{
    int q = a / b;
    if((a % b != 0) && ((a < 0) != (b < 0)))
        --q;
    return q;
}

int dsm_off_h(const rocke_dgrad_smallc_mfma_spec_t* s)
{
    const rocke_direct_conv_problem_t* p = &s->problem;
    return floordiv(p->KH - 1 - p->PAD, p->stride);
}

int dsm_off_w(const rocke_dgrad_smallc_mfma_spec_t* s)
{
    const rocke_direct_conv_problem_t* p = &s->problem;
    return floordiv(p->KW - 1 - p->PAD, p->stride);
}

int dsm_z_pitch(const rocke_dgrad_smallc_mfma_spec_t* s)
{
    return rocke_dgrad_smallc_mfma_group_tiles(s) * 16 + 4;
}

} // namespace

int rocke_dgrad_smallc_mfma_dy_h(const rocke_dgrad_smallc_mfma_spec_t* spec)
{
    const rocke_direct_conv_problem_t* p = &spec->problem;
    return floordiv(spec->out_h - 1 + p->PAD, p->stride) + dsm_off_h(spec) + 1;
}

int rocke_dgrad_smallc_mfma_dy_w(const rocke_dgrad_smallc_mfma_spec_t* spec)
{
    const rocke_direct_conv_problem_t* p = &spec->problem;
    return floordiv(spec->out_w - 1 + p->PAD, p->stride) + dsm_off_w(spec) + 1;
}

int rocke_dgrad_smallc_mfma_block_p(const rocke_dgrad_smallc_mfma_spec_t* spec)
{
    return spec->waves_p * spec->tiles_p * 16;
}

int rocke_dgrad_smallc_mfma_threads_per_block(const rocke_dgrad_smallc_mfma_spec_t* spec)
{
    return spec->waves_c * spec->waves_p * spec->wave_size;
}

long rocke_dgrad_smallc_mfma_lds_bytes(const rocke_dgrad_smallc_mfma_spec_t* spec)
{
    return 4L * rocke_dgrad_smallc_mfma_block_p(spec) * dsm_z_pitch(spec);
}

void rocke_dgrad_smallc_mfma_grid(const rocke_dgrad_smallc_mfma_spec_t* spec, int grid[3])
{
    const rocke_direct_conv_problem_t* p = &spec->problem;
    grid[0] = (int)((long long)p->N * rocke_ceil_div(p->H, spec->out_h)
                    * rocke_ceil_div(p->W, spec->out_w));
    grid[1] = 1;
    grid[2] = 1;
}

rocke_status_t rocke_dgrad_smallc_mfma_kernel_name(const rocke_dgrad_smallc_mfma_spec_t* spec,
                                                   char* out,
                                                   size_t out_cap)
{
    char f[32], st[32], pad[32], cc[32], wc[32], wp[32], tc[32], tp[32], oh[32], ow[32];
    const rocke_direct_conv_problem_t* p = &spec->problem;
    snprintf(f, sizeof f, "f%dx%d", p->KH, p->KW);
    snprintf(st, sizeof st, "s%d", p->stride);
    snprintf(pad, sizeof pad, "p%d", p->PAD);
    snprintf(cc, sizeof cc, "c%d", p->cpg);
    snprintf(wc, sizeof wc, "wc%d", spec->waves_c);
    snprintf(wp, sizeof wp, "wp%d", spec->waves_p);
    snprintf(tc, sizeof tc, "tc%d", spec->tiles_c);
    snprintf(tp, sizeof tp, "tp%d", spec->tiles_p);
    snprintf(oh, sizeof oh, "oh%d", spec->out_h);
    snprintf(ow, sizeof ow, "ow%d", spec->out_w);
    const char* parts[] = {f, st, pad, cc, wc, wp, tc, tp, oh, ow};
    int f32 = 0, tf32 = 0;
    rocke_dconv_mfma_dtype_flags(rocke_direct_conv_problem_dtype(p), &f32, &tf32);
    const char* flag_names[] = {"f32", "tf32"};
    int flag_on[] = {f32, tf32};
    return rocke_kernel_name_join(spec->name ? spec->name : "dgrad_smallc_mfma",
                                  parts,
                                  sizeof(parts) / sizeof(parts[0]),
                                  flag_names,
                                  flag_on,
                                  2,
                                  out,
                                  out_cap,
                                  NULL);
}

/* ===================================================================== *
 *  dgrad_smallc_mfma_reason / is_valid_dgrad_smallc_mfma_spec
 * ===================================================================== */

bool rocke_dgrad_smallc_mfma_is_valid_spec(const rocke_dgrad_smallc_mfma_spec_t* spec,
                                           const char* arch,
                                           char* reason,
                                           size_t reason_cap)
{
    char msg[512];
    if(spec == NULL)
    {
        rocke_spec_set_reason(reason, reason_cap, "null spec");
        return false;
    }
    if(arch == NULL)
        arch = "gfx950";
    const rocke_archtarget_t* target = rocke_archtarget_from_gfx(arch);
    if(target == NULL)
    {
        rocke_set_unknown_arch_reason(reason, reason_cap, arch);
        return false;
    }
    const rocke_direct_conv_problem_t* p = &spec->problem;
    if(target->wave_size != 64 || spec->wave_size != 64)
    {
        rocke_spec_set_reason(reason, reason_cap, "dgrad_smallc_mfma is a wave64 MFMA kernel");
        return false;
    }
    const char* dtype = rocke_direct_conv_problem_dtype(p);
    if(strcmp(dtype, "fp32") != 0 && strcmp(dtype, "tf32") != 0)
    {
        snprintf(msg, sizeof msg, "unsupported dtype '%s' (fp32 / tf32 storage only)", dtype);
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    if(rocke_dconv_f32_mma_reason(arch, dtype, 16, DSM_FRAG, reason, reason_cap))
        return false;
    if(rocke_direct_problem_dims_reason(p, reason, reason_cap))
        return false;
    if(p->groups != 1 || p->dil_h != 1 || p->dil_w != 1)
    {
        rocke_spec_set_reason(reason, reason_cap, "ungrouped, undilated convolutions only");
        return false;
    }
    if(rocke_direct_conv_one_padding_reason(p, "", reason, reason_cap))
        return false;
    if(p->KH != p->KW)
    {
        snprintf(msg, sizeof msg, "square filters only (got %dx%d)", p->KH, p->KW);
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    if(p->cpg > DSM_MAX_C)
    {
        snprintf(msg, sizeof msg, "C %d > %d", p->cpg, DSM_MAX_C);
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    if(!(0 <= p->PAD && p->PAD <= p->KH - 1))
    {
        snprintf(msg, sizeof msg, "PAD %d outside 0..K-1", p->PAD);
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    if(p->stride < 1)
    {
        snprintf(msg, sizeof msg, "stride %d must be >= 1", p->stride);
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    if(p->KH < p->stride)
    {
        snprintf(msg,
                 sizeof msg,
                 "filter %d < stride %d (dX phases without a tap)",
                 p->KH,
                 p->stride);
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    if(p->kpg % DSM_FRAG != 0)
    {
        snprintf(msg,
                 sizeof msg,
                 "K %d must be a multiple of %d (two 16-byte dY loads)",
                 p->kpg,
                 DSM_FRAG);
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    if(spec->waves_c < 1 || spec->waves_p < 1 || spec->tiles_c < 1 || spec->tiles_p < 1)
    {
        rocke_spec_set_reason(reason, reason_cap, "waves and tiles must be >= 1");
        return false;
    }
    const int S = p->stride;
    if(spec->out_h < 1 || spec->out_w < 1 || spec->out_h % S != 0 || spec->out_w % S != 0)
    {
        snprintf(msg,
                 sizeof msg,
                 "out tile %dx%d must be multiples of S %d",
                 spec->out_h,
                 spec->out_w,
                 S);
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    const int gt = rocke_dgrad_smallc_mfma_group_tiles(spec);
    const int nct = rocke_dgrad_smallc_mfma_col_tiles(spec);
    if(gt > nct)
    {
        snprintf(msg,
                 sizeof msg,
                 "waves_c * tiles_c = %d > the %d column tiles of R*S*C = %d",
                 gt,
                 nct,
                 rocke_dgrad_smallc_mfma_ncols(spec));
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    const int passes = rocke_dgrad_smallc_mfma_passes(spec);
    if(passes * gt - nct >= spec->tiles_c)
    {
        snprintf(msg,
                 sizeof msg,
                 "%d passes of %d column tiles leave a wave's last pass empty",
                 passes,
                 gt);
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    const int dyh = rocke_dgrad_smallc_mfma_dy_h(spec);
    const int dyw = rocke_dgrad_smallc_mfma_dy_w(spec);
    const int bp = rocke_dgrad_smallc_mfma_block_p(spec);
    if(dyh * dyw > bp)
    {
        snprintf(msg, sizeof msg, "dY window %dx%d > %d GEMM pixels", dyh, dyw, bp);
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    if(bp - dyh * dyw >= 16 * spec->waves_p)
    {
        rocke_spec_set_reason(reason, reason_cap, "a whole row of pixel tiles past the dY window");
        return false;
    }
    const int threads = rocke_dgrad_smallc_mfma_threads_per_block(spec);
    if(threads > rocke_archtarget_max_threads_per_block(target))
    {
        snprintf(msg, sizeof msg, "%d threads per block", threads);
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    if(!rocke_archtarget_fits_lds(target, rocke_dgrad_smallc_mfma_lds_bytes(spec)))
    {
        snprintf(msg,
                 sizeof msg,
                 "LDS %ld B > %d",
                 rocke_dgrad_smallc_mfma_lds_bytes(spec),
                 target->lds_capacity_bytes);
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    const int vgprs
        = 4 * spec->tiles_c * spec->tiles_p + DSM_FRAG * (spec->tiles_c + spec->tiles_p);
    if(vgprs > DSM_VGPR_BUDGET)
    {
        snprintf(msg, sizeof msg, "~%d VGPRs of accumulators and fragments", vgprs);
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    const long long tk = rocke_direct_conv_problem_total_k(p);
    const long long tcc = rocke_direct_conv_problem_total_c(p);
    long long tb[3];
    tb[0] = 4LL * p->N * rocke_direct_conv_problem_Ho(p) * rocke_direct_conv_problem_Wo(p) * tk;
    tb[1] = 4LL * tk * p->KH * p->KW * p->cpg;
    tb[2] = 4LL * p->N * p->H * p->W * tcc;
    long long mx = tb[0];
    for(int i = 1; i < 3; ++i)
        if(tb[i] > mx)
            mx = tb[i];
    if(mx > DSM_I32_MAX)
    {
        snprintf(msg, sizeof msg, "tensors of %lld B exceed the i32 byte offsets", mx);
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    rocke_spec_set_reason(reason, reason_cap, "ok");
    return true;
}

/* ===================================================================== *
 *  build_dgrad_smallc_mfma
 * ===================================================================== */
namespace
{

rocke_value_t* ci(rocke_ir_builder_t* b, int64_t v)
{
    return rocke_b_const_i32(b, v);
}

/* add(mul(add(mul(wave, T), t), 16), extra), in Python order. */
rocke_value_t* tile_lane(rocke_ir_builder_t* b,
                         rocke_value_t* wave,
                         int T,
                         int t,
                         rocke_value_t* c16,
                         rocke_value_t* extra)
{
    rocke_value_t* x = ci(b, T);
    rocke_value_t* y = rocke_b_mul(b, wave, x);
    rocke_value_t* z = ci(b, t);
    rocke_value_t* u = rocke_b_add(b, y, z);
    rocke_value_t* v = rocke_b_mul(b, u, c16);
    return rocke_b_add(b, v, extra);
}

/* div(add(x, T - 1), T). */
rocke_value_t* n_tiles_of(rocke_ir_builder_t* b, rocke_value_t* x, int T)
{
    rocke_value_t* m = ci(b, T - 1);
    rocke_value_t* a = rocke_b_add(b, x, m);
    rocke_value_t* t = ci(b, T);
    return rocke_b_div(b, a, t);
}

struct dsm_tap
{
    int dh, dw, col0;
};

/* _phase_taps(spec, ph, pw). */
std::vector<dsm_tap> phase_taps(const rocke_dgrad_smallc_mfma_spec_t* spec, int ph, int pw)
{
    const rocke_direct_conv_problem_t* p = &spec->problem;
    const int S = p->stride, PAD = p->PAD, KW = p->KW, C = p->cpg;
    std::vector<dsm_tap> taps;
    for(int r = 0; r < p->KH; ++r)
    {
        if((ph + PAD - r) % S != 0)
            continue;
        for(int s = 0; s < KW; ++s)
        {
            if((pw + PAD - s) % S != 0)
                continue;
            dsm_tap t;
            t.dh = floordiv(ph + PAD - r, S) + dsm_off_h(spec);
            t.dw = floordiv(pw + PAD - s, S) + dsm_off_w(spec);
            t.col0 = (r * KW + s) * C;
            taps.push_back(t);
        }
    }
    return taps;
}

struct dsm_out
{
    int ph, pw;
    rocke_value_t *arow, *bcol, *in_range;
};

rocke_kernel_def_t* build_dsm(rocke_ir_builder_t* b,
                              const rocke_dgrad_smallc_mfma_spec_t* spec,
                              const char* arch)
{
    char reason[512];
    if(!rocke_dgrad_smallc_mfma_is_valid_spec(spec, arch, reason, sizeof reason))
    {
        std::string msg = std::string("invalid DgradSmallcMfmaSpec for ") + arch + ": " + reason;
        rocke_i_set_err_msg(b, ROCKE_ERR_VALUE, msg.c_str());
        return NULL;
    }
    const rocke_direct_conv_problem_t* p = &spec->problem;
    const char* dtype = rocke_direct_conv_problem_dtype(p);
    const int S = p->stride, C = p->cpg;
    const int NCOL = rocke_dgrad_smallc_mfma_ncols(spec);
    const int WAVE = spec->wave_size;
    const int WC = spec->waves_c;
    const int TC = spec->tiles_c, TP = spec->tiles_p;
    const int THREADS = rocke_dgrad_smallc_mfma_threads_per_block(spec);
    const int OH = spec->out_h, OW = spec->out_w;
    const int DW = rocke_dgrad_smallc_mfma_dy_w(spec);
    const int NPIX = rocke_dgrad_smallc_mfma_dy_h(spec) * DW;
    const int OFFH = dsm_off_h(spec), OFFW = dsm_off_w(spec);
    const int GT = rocke_dgrad_smallc_mfma_group_tiles(spec);
    const int ZP = dsm_z_pitch(spec);
    const int PASSES = rocke_dgrad_smallc_mfma_passes(spec);

    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", THREADS);
    rocke_dconv_params_t pr;
    rocke_dconv_emit_params(b, &pr, "dgrad", rocke_f32());
    const rocke_dconv_params_t* params = &pr;

    rocke_value_t* c0 = ci(b, 0);
    rocke_value_t* c4 = ci(b, 4);
    rocke_value_t* c16 = ci(b, 16);
    rocke_value_t* c_K = params->p_total_k;
    rocke_value_t* c_H = params->p_Hi;
    rocke_value_t* c_W = params->p_Wi;
    rocke_value_t* c_Ho = params->p_Ho;
    rocke_value_t* c_Wo = params->p_Wo;
    rocke_value_t* c_sent = ci(b, DSM_OOB_OFFSET);

    rocke_value_t* tid = rocke_b_thread_id_x(b);
    rocke_value_t *wave_id, *lane;
    {
        rocke_value_t* c_wave = ci(b, WAVE);
        wave_id = rocke_b_div(b, tid, c_wave);
        lane = rocke_b_mod(b, tid, c_wave);
    }
    rocke_value_t* l16 = rocke_b_mod(b, lane, c16);
    rocke_value_t* lgrp = rocke_b_div(b, lane, c16);
    rocke_value_t* k_lane;
    {
        rocke_value_t* x = ci(b, DSM_FRAG);
        k_lane = rocke_b_mul(b, lgrp, x);
    }
    rocke_value_t *wave_c, *wave_p;
    {
        rocke_value_t* x = ci(b, WC);
        wave_c = rocke_b_mod(b, wave_id, x);
        rocke_value_t* y = ci(b, WC);
        wave_p = rocke_b_div(b, wave_id, y);
    }

    rocke_value_t* n_ht = n_tiles_of(b, c_H, OH);
    rocke_value_t* n_wt = n_tiles_of(b, c_W, OW);
    rocke_value_t* tile = rocke_b_block_id_x(b);
    rocke_value_t* wt = rocke_b_mod(b, tile, n_wt);
    rocke_value_t* rest = rocke_b_div(b, tile, n_wt);
    rocke_value_t* ht = rocke_b_mod(b, rest, n_ht);
    rocke_value_t* n_img = rocke_b_div(b, rest, n_ht);
    rocke_value_t *h0, *w0, *i_lo, *j_lo;
    {
        rocke_value_t* x = ci(b, OH);
        h0 = rocke_b_mul(b, ht, x);
        rocke_value_t* y = ci(b, OW);
        w0 = rocke_b_mul(b, wt, y);
    }
    {
        rocke_value_t* x = ci(b, S);
        rocke_value_t* y = rocke_b_div(b, h0, x);
        rocke_value_t* z = ci(b, OFFH);
        i_lo = rocke_b_sub(b, y, z);
    }
    {
        rocke_value_t* x = ci(b, S);
        rocke_value_t* y = rocke_b_div(b, w0, x);
        rocke_value_t* z = ci(b, OFFW);
        j_lo = rocke_b_sub(b, y, z);
    }
    rocke_value_t* a_rsrc = rocke_b_buffer_rsrc(b, params->A, params->A_bytes);
    rocke_value_t* b_rsrc = rocke_b_buffer_rsrc(b, params->Bp, params->B_bytes);

    /* ---- A rows: per pixel tile, whether the lane's window pixel lies in
     * dY, and the element offset of its lane's first channel. */
    rocke_value_t* img_off = rocke_b_mul(b, n_img, params->p_A_stride_n);
    std::vector<rocke_value_t*> a_ok(TP), a_base(TP);
    for(int mt = 0; mt < TP; ++mt)
    {
        rocke_value_t* q = tile_lane(b, wave_p, TP, mt, c16, l16);
        rocke_value_t *i, *j;
        {
            rocke_value_t* x = ci(b, DW);
            rocke_value_t* y = rocke_b_div(b, q, x);
            i = rocke_b_add(b, i_lo, y);
        }
        {
            rocke_value_t* x = ci(b, DW);
            rocke_value_t* y = rocke_b_mod(b, q, x);
            j = rocke_b_add(b, j_lo, y);
        }
        {
            rocke_value_t* x = ci(b, NPIX);
            rocke_value_t* y = rocke_b_cmp_lt(b, q, x);
            rocke_value_t* z = rocke_b_cmp_ge(b, i, c0);
            rocke_value_t* u = rocke_b_cmp_lt(b, i, c_Ho);
            rocke_value_t* v = rocke_b_land(b, z, u);
            rocke_value_t* w = rocke_b_cmp_ge(b, j, c0);
            rocke_value_t* s = rocke_b_cmp_lt(b, j, c_Wo);
            rocke_value_t* t = rocke_b_land(b, w, s);
            rocke_value_t* r = rocke_b_land(b, v, t);
            a_ok[mt] = rocke_b_land(b, y, r);
        }
        {
            rocke_value_t* x = rocke_b_mul(b, i, params->p_A_stride_hi);
            rocke_value_t* y = rocke_b_mul(b, j, params->p_A_stride_wi);
            rocke_value_t* z = rocke_b_add(b, x, y);
            rocke_value_t* off = rocke_b_add(b, img_off, z);
            a_base[mt] = rocke_b_add(b, off, k_lane);
        }
    }

    /* ---- B columns of every pass. */
    std::vector<std::vector<rocke_value_t*>> b_ok(PASSES), b_base(PASSES);
    for(int g = 0; g < PASSES; ++g)
    {
        b_ok[g].resize(TC);
        b_base[g].resize(TC);
        for(int ct = 0; ct < TC; ++ct)
        {
            rocke_value_t* n;
            {
                rocke_value_t* x = ci(b, (int64_t)g * GT);
                rocke_value_t* y = ci(b, TC);
                rocke_value_t* z = rocke_b_mul(b, wave_c, y);
                rocke_value_t* u = ci(b, ct);
                rocke_value_t* v = rocke_b_add(b, z, u);
                rocke_value_t* w = rocke_b_add(b, x, v);
                rocke_value_t* s = rocke_b_mul(b, w, c16);
                n = rocke_b_add(b, s, l16);
            }
            {
                rocke_value_t* x = ci(b, NCOL);
                b_ok[g][ct] = rocke_b_cmp_lt(b, n, x);
                rocke_value_t* y = ci(b, NCOL);
                rocke_value_t* z = rocke_b_mul(b, k_lane, y);
                b_base[g][ct] = rocke_b_add(b, z, n);
            }
        }
    }

    auto load_a = [&](rocke_value_t* ok, rocke_value_t* base, rocke_value_t* k0) {
        rocke_value_t* valid;
        {
            rocke_value_t* x = rocke_b_add(b, k0, k_lane);
            rocke_value_t* y = rocke_b_cmp_lt(b, x, c_K);
            valid = rocke_b_land(b, ok, y);
        }
        rocke_value_t* voff;
        {
            rocke_value_t* x = rocke_b_add(b, base, k0);
            rocke_value_t* y = rocke_b_mul(b, x, c4);
            voff = rocke_b_select(b, valid, y, c_sent);
        }
        return rocke_dconv_load_elems(b, "fp32", a_rsrc, voff, c0, DSM_FRAG);
    };

    auto load_b = [&](rocke_value_t* ok, rocke_value_t* base, rocke_value_t* k0) {
        rocke_value_t* valid;
        {
            rocke_value_t* x = rocke_b_add(b, k0, k_lane);
            rocke_value_t* y = rocke_b_cmp_lt(b, x, c_K);
            valid = rocke_b_land(b, ok, y);
        }
        rocke_value_t* at;
        {
            rocke_value_t* x = ci(b, NCOL);
            rocke_value_t* y = rocke_b_mul(b, k0, x);
            at = rocke_b_add(b, base, y);
        }
        rocke_value_t* elems[DSM_FRAG];
        for(int e = 0; e < DSM_FRAG; ++e)
        {
            rocke_value_t* x = ci(b, (int64_t)e * NCOL);
            rocke_value_t* y = rocke_b_add(b, at, x);
            rocke_value_t* z = rocke_b_mul(b, y, c4);
            rocke_value_t* voff = rocke_b_select(b, valid, z, c_sent);
            rocke_value_t* ld = rocke_b_buffer_load_vN(b, b_rsrc, voff, c0, rocke_f32(), 1);
            elems[e] = rocke_b_vec_extract(b, ld, 0);
        }
        return rocke_b_vec_pack(b, elems, DSM_FRAG, rocke_f32());
    };

    /* ---- the dX outputs each thread owns: phase-major, C channels each. */
    std::vector<dsm_out> outs;
    for(int ph = 0; ph < S; ++ph)
        for(int pw = 0; pw < S; ++pw)
        {
            const int nb = OW / S;
            const int E = (OH / S) * nb;
            const int n_it = (int)rocke_ceil_div(E, THREADS);
            for(int it = 0; it < n_it; ++it)
            {
                rocke_value_t* e;
                {
                    rocke_value_t* x = ci(b, (int64_t)it * THREADS);
                    e = rocke_b_add(b, tid, x);
                }
                rocke_value_t* in_range;
                {
                    rocke_value_t* x = ci(b, E);
                    in_range = rocke_b_cmp_lt(b, e, x);
                }
                rocke_value_t* er = e;
                if((long long)(it + 1) * THREADS > E)
                {
                    rocke_value_t* x = ci(b, E - 1);
                    er = rocke_b_smin(b, e, x);
                }
                dsm_out o;
                o.ph = ph;
                o.pw = pw;
                rocke_value_t* x = ci(b, nb);
                o.arow = rocke_b_div(b, er, x);
                rocke_value_t* y = ci(b, nb);
                o.bcol = rocke_b_mod(b, er, y);
                o.in_range = in_range;
                outs.push_back(o);
            }
        }

    rocke_value_t* zl;
    {
        int shape[2] = {1, (int)(rocke_dgrad_smallc_mfma_lds_bytes(spec) / 4)};
        zl = rocke_b_smem_alloc(b, rocke_f32(), shape, 2, "z_lds");
    }
    std::vector<std::vector<rocke_value_t*>> sums(outs.size(),
                                                  std::vector<rocke_value_t*>(C, NULL));
    const int n_acc = TP * TC;
    for(int g = 0; g < PASSES; ++g)
    {
        const int g_lo = g * GT * 16;
        const int g_hi = (g + 1) * GT * 16 < NCOL ? (g + 1) * GT * 16 : NCOL;
        /* ---- this pass's Z columns = dY x W over K, 32 channels per step. */
        std::vector<rocke_value_t*> init(n_acc);
        for(int i = 0; i < n_acc; ++i)
            init[i] = rocke_b_zero_vec_f32(b, 4);
        std::vector<std::string> names(n_acc);
        std::vector<rocke_iter_arg_t> iargs(n_acc);
        for(int i = 0; i < n_acc; ++i)
        {
            names[i] = "zacc" + std::to_string(i);
            iargs[i].name = names[i].c_str();
            iargs[i].init = init[i];
        }
        rocke_value_t* c_step = ci(b, DSM_DEPTH);
        rocke_for_t loop
            = rocke_b_scf_for_iter(b, c0, c_K, c_step, iargs.data(), n_acc, "ks", false, true);
        if(!rocke_ir_builder_ok(b))
            return NULL;
        rocke_b_region_enter(b, loop.body);
        {
            std::vector<rocke_value_t*> bf(TC), af(TP);
            for(int ct = 0; ct < TC; ++ct)
                bf[ct] = load_b(b_ok[g][ct], b_base[g][ct], loop.iv);
            for(int mt = 0; mt < TP; ++mt)
                af[mt] = load_a(a_ok[mt], a_base[mt], loop.iv);
            std::vector<rocke_value_t*> nw(loop.iter_vars, loop.iter_vars + n_acc);
            for(int mt = 0; mt < TP; ++mt)
                for(int ct = 0; ct < TC; ++ct)
                {
                    const int i = mt * TC + ct;
                    nw[i] = rocke_dconv_mma_f32_logical(b, arch, dtype, 16, af[mt], bf[ct], nw[i]);
                }
            rocke_b_scf_yield(b, nw.data(), n_acc);
        }
        rocke_b_region_leave(b);
        rocke_value_t* const* accs = loop.op->results;
        if(g)
            rocke_b_sync_lds_only(b); /* the previous pass's reads before the restage */
        /* ---- Z to LDS: lane holds column l16 and pixel rows lgrp*4 .. +3. */
        for(int ct = 0; ct < TC; ++ct)
        {
            rocke_value_t* col = tile_lane(b, wave_c, TC, ct, c16, l16);
            for(int mt = 0; mt < TP; ++mt)
            {
                rocke_value_t* q0;
                {
                    rocke_value_t* x = ci(b, TP);
                    rocke_value_t* y = rocke_b_mul(b, wave_p, x);
                    rocke_value_t* z = ci(b, mt);
                    rocke_value_t* u = rocke_b_add(b, y, z);
                    rocke_value_t* v = rocke_b_mul(b, u, c16);
                    rocke_value_t* w = rocke_b_mul(b, lgrp, c4);
                    q0 = rocke_b_add(b, v, w);
                }
                rocke_value_t* acc = accs[mt * TC + ct];
                for(int i = 0; i < 4; ++i)
                {
                    rocke_value_t* zi;
                    {
                        rocke_value_t* x = ci(b, i);
                        rocke_value_t* y = rocke_b_add(b, q0, x);
                        rocke_value_t* z = ci(b, ZP);
                        rocke_value_t* u = rocke_b_mul(b, y, z);
                        zi = rocke_b_add(b, u, col);
                    }
                    rocke_value_t* idx[2] = {c0, zi};
                    rocke_value_t* v = rocke_b_vec_extract(b, acc, i);
                    rocke_b_smem_store_vN(b, zl, idx, 2, v, 1);
                }
            }
        }
        rocke_b_sync_lds_only(b);
        /* ---- overlap-add this pass's taps. */
        for(size_t oi = 0; oi < outs.size(); ++oi)
        {
            const dsm_out& o = outs[oi];
            rocke_value_t* base;
            {
                rocke_value_t* x = ci(b, DW);
                rocke_value_t* y = rocke_b_mul(b, o.arow, x);
                base = rocke_b_add(b, y, o.bcol);
            }
            const std::vector<dsm_tap> taps = phase_taps(spec, o.ph, o.pw);
            for(const dsm_tap& tp : taps)
                for(int c = 0; c < C; ++c)
                {
                    const int col = tp.col0 + c;
                    if(!(g_lo <= col && col < g_hi))
                        continue;
                    rocke_value_t* zi;
                    {
                        rocke_value_t* x = ci(b, (int64_t)tp.dh * DW + tp.dw);
                        rocke_value_t* y = rocke_b_add(b, base, x);
                        rocke_value_t* z = ci(b, ZP);
                        rocke_value_t* u = rocke_b_mul(b, y, z);
                        rocke_value_t* w = ci(b, col - g_lo);
                        zi = rocke_b_add(b, u, w);
                    }
                    rocke_value_t* idx[2] = {c0, zi};
                    rocke_value_t* lv = rocke_b_smem_load_vN(b, zl, idx, 2, rocke_f32(), 1);
                    rocke_value_t* v = rocke_b_vec_extract(b, lv, 0);
                    sums[oi][c] = (sums[oi][c] == NULL) ? v : rocke_b_fadd(b, sums[oi][c], v);
                }
        }
    }

    /* ---- dX stores: C consecutive channels per output. */
    for(size_t oi = 0; oi < outs.size(); ++oi)
    {
        const dsm_out& o = outs[oi];
        rocke_value_t *h, *w;
        {
            rocke_value_t* x = ci(b, S);
            rocke_value_t* y = rocke_b_mul(b, o.arow, x);
            rocke_value_t* z = ci(b, o.ph);
            rocke_value_t* u = rocke_b_add(b, y, z);
            h = rocke_b_add(b, h0, u);
        }
        {
            rocke_value_t* x = ci(b, S);
            rocke_value_t* y = rocke_b_mul(b, o.bcol, x);
            rocke_value_t* z = ci(b, o.pw);
            rocke_value_t* u = rocke_b_add(b, y, z);
            w = rocke_b_add(b, w0, u);
        }
        rocke_value_t* ok;
        {
            rocke_value_t* x = rocke_b_cmp_lt(b, h, c_H);
            rocke_value_t* y = rocke_b_cmp_lt(b, w, c_W);
            rocke_value_t* z = rocke_b_land(b, x, y);
            ok = rocke_b_land(b, o.in_range, z);
        }
        rocke_value_t* off;
        {
            rocke_value_t* x = rocke_b_mul(b, n_img, params->p_D_stride_n);
            rocke_value_t* y = rocke_b_mul(b, h, params->p_D_stride_ho);
            rocke_value_t* z = rocke_b_add(b, x, y);
            rocke_value_t* u = rocke_b_mul(b, w, params->p_D_stride_wo);
            off = rocke_b_add(b, z, u);
        }
        rocke_if_t gate = rocke_b_scf_if(b, ok);
        rocke_b_region_enter(b, gate.then_region);
        for(int c = 0; c < C; ++c)
        {
            rocke_value_t* x = ci(b, c);
            rocke_value_t* at = rocke_b_add(b, off, x);
            rocke_b_global_store(b, params->D, at, sums[oi][c], 4);
        }
        rocke_b_region_leave(b);
    }
    if(!rocke_ir_builder_ok(b))
        return NULL;
    return b->kernel;
}

} // namespace

/* ===================================================================== *
 *  Public build / lower entry points
 * ===================================================================== */

rocke_kernel_def_t* rocke_build_dgrad_smallc_mfma(rocke_ir_builder_t* b,
                                                  const rocke_dgrad_smallc_mfma_spec_t* spec,
                                                  const char* arch)
{
    if(b == NULL || spec == NULL)
        return NULL;
    return build_dsm(b, spec, arch ? arch : "gfx950");
}

rocke_kernel_def_t* rocke_build_dgrad_smallc_mfma_new(rocke_ir_builder_t* b,
                                                      const rocke_dgrad_smallc_mfma_spec_t* spec,
                                                      const char* arch)
{
    if(b != NULL)
    {
        memset(b, 0, sizeof(*b));
    }
    return ckc::guard_builder(b, [&]() -> rocke_kernel_def_t* {
        char name[512];
        if(b == NULL)
            return NULL;
        if(spec == NULL)
        {
            rocke_i_set_err_msg(b, ROCKE_ERR_VALUE, "build_dgrad_smallc_mfma: null spec");
            return NULL;
        }
        if(rocke_dgrad_smallc_mfma_kernel_name(spec, name, sizeof(name)) != ROCKE_OK)
        {
            rocke_i_set_err_msg(
                b, ROCKE_ERR_VALUE, "build_dgrad_smallc_mfma: kernel name does not fit");
            return NULL;
        }
        if(rocke_ir_builder_init(b, name) != ROCKE_OK)
            return NULL;
        return rocke_build_dgrad_smallc_mfma(b, spec, arch);
    });
}

rocke_status_t rocke_dgrad_smallc_mfma_lower_to_llvm(const rocke_dgrad_smallc_mfma_spec_t* spec,
                                                     const char* arch,
                                                     rocke_llvm_flavor_t flavor,
                                                     char** out_ll,
                                                     char* err,
                                                     size_t err_cap)
{
    rocke_ir_builder_t b = {};
    rocke_kernel_def_t* kernel;
    rocke_status_t st;

    if(out_ll != NULL)
        *out_ll = NULL;
    if(spec == NULL || out_ll == NULL)
    {
        rocke_spec_set_reason(err, err_cap, "lower_to_llvm: null spec/out");
        return ROCKE_ERR_VALUE;
    }
    if(arch == NULL)
        arch = "gfx950";
    kernel = rocke_build_dgrad_smallc_mfma_new(&b, spec, arch);
    if(kernel == NULL)
    {
        const char* m = rocke_ir_builder_error(&b);
        st = rocke_ir_builder_status(&b);
        rocke_spec_set_reason(
            err, err_cap, (m != NULL && m[0] != '\0') ? m : "build_dgrad_smallc_mfma failed");
        rocke_ir_builder_free(&b);
        return (st == ROCKE_OK) ? ROCKE_ERR_VALUE : st;
    }
    st = rocke_lower_kernel_to_llvm_ex(kernel, flavor, arch, out_ll, err, err_cap);
    rocke_ir_builder_free(&b);
    return st;
}
