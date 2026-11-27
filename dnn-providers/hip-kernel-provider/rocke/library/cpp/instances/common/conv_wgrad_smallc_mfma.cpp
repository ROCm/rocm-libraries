// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * conv_wgrad_smallc_mfma.cpp -- C++ port of build_wgrad_smallc_mfma
 * (library/kernels/common/conv_wgrad_smallc_mfma.py): the wave64 MFMA small-C
 * stem wgrad (fp32 / TF32 storage) for gfx950. See the header and the Python
 * module for the algorithm.
 *
 * Every helper emits in PYTHON EVALUATION ORDER (arguments left-to-right,
 * innermost call first) so the SSA sequence -- and therefore the .ll bytes --
 * match exactly. Nested builder calls are hoisted into ordered locals: C++
 * leaves the evaluation order of call arguments unspecified.
 */
#include "rocke/instance_conv_wgrad_smallc_mfma.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>
#include <utility>
#include <vector>

#include "rocke/arch_target.h" /* rocke_set_unknown_arch_reason */
#include "rocke/error_boundary.hpp" /* ckc::guard_builder boundary shim */
#include "rocke/helper_rocke.core.arch.h" /* rocke_archtarget_fits_lds, max_threads_per_block */
#include "rocke/helper_rocke.helpers.spec.h" /* rocke_kernel_name_join, rocke_ceil_div, ... */
#include "rocke/instance_conv_direct_grouped_internal.h" /* rocke_dconv_emit_params, f32 MMA */
#include "rocke/instance_conv_implicit_gemm_internal.h" /* rocke_conv_tf32_presplit_* */
#include "rocke/ir_internal.h" /* rocke_i_set_err_msg */
#include "rocke/lower_llvm.h"

/* conv_wgrad_smallc_mfma.WGRAD_SMALLC_MFMA_MAX_C / _VGPR_BUDGET / _FRAG /
 * _TILE_W / _OOB_OFFSET / _I32_MAX. */
#define WSM_MAX_C 4
#define WSM_VGPR_BUDGET 448
#define WSM_FRAG 8
#define WSM_TILE_W (4 * WSM_FRAG)
#define WSM_OOB_OFFSET (-2147483647LL - 1)
#define WSM_I32_MAX 2147483647LL

namespace
{

int wsm_ncols(const rocke_wgrad_smallc_mfma_spec_t* s)
{
    const rocke_direct_conv_problem_t* p = &s->problem;
    return p->KH * p->KW * p->cpg;
}

int wsm_col_tiles(const rocke_wgrad_smallc_mfma_spec_t* s)
{
    return (int)rocke_ceil_div(wsm_ncols(s), 16);
}

int wsm_win_h(const rocke_wgrad_smallc_mfma_spec_t* s)
{
    return (s->tile_h - 1) * s->problem.stride + s->problem.KH;
}

int wsm_win_w(const rocke_wgrad_smallc_mfma_spec_t* s)
{
    return (WSM_TILE_W - 1) * s->problem.stride + s->problem.KW;
}

int wsm_row_pitch(const rocke_wgrad_smallc_mfma_spec_t* s)
{
    return wsm_win_w(s) * s->problem.cpg;
}

long long wsm_n_tiles(const rocke_wgrad_smallc_mfma_spec_t* s)
{
    const rocke_direct_conv_problem_t* p = &s->problem;
    return (long long)p->N * rocke_ceil_div(rocke_direct_conv_problem_Ho(p), s->tile_h)
           * rocke_ceil_div(rocke_direct_conv_problem_Wo(p), WSM_TILE_W);
}

} // namespace

rocke_wgrad_smallc_mfma_spec_t rocke_wgrad_smallc_mfma_spec_default(void)
{
    rocke_wgrad_smallc_mfma_spec_t s;
    memset(&s, 0, sizeof(s));
    s.problem = rocke_direct_conv_problem_default();
    s.name = "wgrad_smallc_mfma";
    s.waves = 4;
    s.tiles_m = 1;
    s.tile_h = 4;
    s.tiles_per_block = 8;
    s.wave_size = 64;
    return s;
}

int rocke_wgrad_smallc_mfma_block_k(const rocke_wgrad_smallc_mfma_spec_t* spec)
{
    return spec->waves * spec->tiles_m * 16;
}

int rocke_wgrad_smallc_mfma_threads_per_block(const rocke_wgrad_smallc_mfma_spec_t* spec)
{
    return spec->waves * spec->wave_size;
}

long rocke_wgrad_smallc_mfma_lds_bytes(const rocke_wgrad_smallc_mfma_spec_t* spec)
{
    return 4L * wsm_win_h(spec) * wsm_row_pitch(spec);
}

void rocke_wgrad_smallc_mfma_grid(const rocke_wgrad_smallc_mfma_spec_t* spec, int grid[3])
{
    grid[0] = (int)rocke_ceil_div(wsm_n_tiles(spec), spec->tiles_per_block);
    grid[1] = (int)rocke_ceil_div(rocke_direct_conv_problem_total_k(&spec->problem),
                                  rocke_wgrad_smallc_mfma_block_k(spec));
    grid[2] = 1;
}

rocke_status_t rocke_wgrad_smallc_mfma_kernel_name(const rocke_wgrad_smallc_mfma_spec_t* spec,
                                                   char* out,
                                                   size_t out_cap)
{
    char f[32], st[32], pad[32], cc[32], w[32], tm[32], th[32], tb[32];
    const rocke_direct_conv_problem_t* p = &spec->problem;
    snprintf(f, sizeof f, "f%dx%d", p->KH, p->KW);
    snprintf(st, sizeof st, "s%d", p->stride);
    snprintf(pad, sizeof pad, "p%d", p->PAD);
    snprintf(cc, sizeof cc, "c%d", p->cpg);
    snprintf(w, sizeof w, "w%d", spec->waves);
    snprintf(tm, sizeof tm, "tm%d", spec->tiles_m);
    snprintf(th, sizeof th, "th%d", spec->tile_h);
    snprintf(tb, sizeof tb, "tb%d", spec->tiles_per_block);
    const char* parts[] = {f, st, pad, cc, w, tm, th, tb};
    int f32 = 0, tf32 = 0;
    rocke_dconv_mfma_dtype_flags(rocke_direct_conv_problem_dtype(p), &f32, &tf32);
    const char* flag_names[] = {"f32", "tf32"};
    int flag_on[] = {f32, tf32};
    return rocke_kernel_name_join(spec->name ? spec->name : "wgrad_smallc_mfma",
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
 *  wgrad_smallc_mfma_reason / is_valid_wgrad_smallc_mfma_spec
 * ===================================================================== */

bool rocke_wgrad_smallc_mfma_is_valid_spec(const rocke_wgrad_smallc_mfma_spec_t* spec,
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
        rocke_spec_set_reason(reason, reason_cap, "wgrad_smallc_mfma is a wave64 MFMA kernel");
        return false;
    }
    const char* dtype = rocke_direct_conv_problem_dtype(p);
    if(strcmp(dtype, "fp32") != 0 && strcmp(dtype, "tf32") != 0)
    {
        snprintf(msg, sizeof msg, "unsupported dtype '%s' (fp32 / tf32 storage only)", dtype);
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    if(rocke_dconv_f32_mma_reason(arch, dtype, 16, WSM_FRAG, reason, reason_cap))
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
    if(p->cpg > WSM_MAX_C)
    {
        snprintf(msg, sizeof msg, "C %d > %d", p->cpg, WSM_MAX_C);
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
    const long long Ho = rocke_direct_conv_problem_Ho(p);
    const long long Wo = rocke_direct_conv_problem_Wo(p);
    if(Ho < 1 || Wo < 1)
    {
        snprintf(msg, sizeof msg, "output %lldx%lld is empty", Ho, Wo);
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    if(spec->waves < 1 || spec->tiles_m < 1 || spec->tile_h < 1 || spec->tiles_per_block < 1)
    {
        rocke_spec_set_reason(
            reason, reason_cap, "waves, tiles_m, tile_h and tiles_per_block must be >= 1");
        return false;
    }
    const int threads = rocke_wgrad_smallc_mfma_threads_per_block(spec);
    if(threads > rocke_archtarget_max_threads_per_block(target))
    {
        snprintf(msg, sizeof msg, "%d threads per block", threads);
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    if(!rocke_archtarget_fits_lds(target, rocke_wgrad_smallc_mfma_lds_bytes(spec)))
    {
        snprintf(msg,
                 sizeof msg,
                 "LDS %ld B > %d",
                 rocke_wgrad_smallc_mfma_lds_bytes(spec),
                 target->lds_capacity_bytes);
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    const int nct = wsm_col_tiles(spec);
    const int vgprs = 4 * spec->tiles_m * nct + WSM_FRAG * (spec->tiles_m + nct);
    if(vgprs > WSM_VGPR_BUDGET)
    {
        snprintf(msg, sizeof msg, "~%d VGPRs of accumulators and fragments", vgprs);
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    const long long tk = rocke_direct_conv_problem_total_k(p);
    const long long tcc = rocke_direct_conv_problem_total_c(p);
    long long tb[3];
    tb[0] = 4LL * p->N * Ho * Wo * tk;
    tb[1] = 4LL * tk * p->KH * p->KW * p->cpg;
    tb[2] = 4LL * p->N * p->H * p->W * tcc;
    long long mx = tb[0];
    for(int i = 1; i < 3; ++i)
        if(tb[i] > mx)
            mx = tb[i];
    if(mx > WSM_I32_MAX)
    {
        snprintf(msg, sizeof msg, "tensors of %lld B exceed the i32 byte offsets", mx);
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    rocke_spec_set_reason(reason, reason_cap, "ok");
    return true;
}

/* ===================================================================== *
 *  build_wgrad_smallc_mfma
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

struct frag_t
{
    rocke_value_t* f32; /* fp32 fragment (plain path) */
    rocke_value_t* big; /* pre-split halves */
    rocke_value_t* small;
};

rocke_kernel_def_t* build_wsm(rocke_ir_builder_t* b,
                              const rocke_wgrad_smallc_mfma_spec_t* spec,
                              const char* arch)
{
    char reason[512];
    if(!rocke_wgrad_smallc_mfma_is_valid_spec(spec, arch, reason, sizeof reason))
    {
        std::string msg = std::string("invalid WgradSmallcMfmaSpec for ") + arch + ": " + reason;
        rocke_i_set_err_msg(b, ROCKE_ERR_VALUE, msg.c_str());
        return NULL;
    }
    const rocke_direct_conv_problem_t* p = &spec->problem;
    const char* dtype = rocke_direct_conv_problem_dtype(p);
    const int KW = p->KW, S = p->stride, PAD = p->PAD, C = p->cpg;
    const int NCOL = wsm_ncols(spec);
    const int NT = wsm_col_tiles(spec);
    const int TM = spec->tiles_m;
    const int TH = spec->tile_h;
    const int T = spec->tiles_per_block;
    const int WAVE = spec->wave_size;
    const int THREADS = rocke_wgrad_smallc_mfma_threads_per_block(spec);
    const int WIN_H = wsm_win_h(spec);
    const int RP = wsm_row_pitch(spec);
    const int WIN = WIN_H * RP;

    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", THREADS);
    rocke_dconv_params_t pr;
    rocke_dconv_emit_params(b, &pr, "wgrad", rocke_f32());
    const rocke_dconv_params_t* params = &pr;

    rocke_value_t* c0 = ci(b, 0);
    rocke_value_t* c4 = ci(b, 4);
    rocke_value_t* c16 = ci(b, 16);
    rocke_value_t* c_K = params->p_total_k;
    rocke_value_t* c_H = params->p_Hi;
    rocke_value_t* c_W = params->p_Wi;
    rocke_value_t* c_Ho = params->p_Ho;
    rocke_value_t* c_Wo = params->p_Wo;
    rocke_value_t* c_sent = ci(b, WSM_OOB_OFFSET);

    rocke_value_t* tid = rocke_b_thread_id_x(b);
    rocke_value_t *wave_id, *lane;
    {
        rocke_value_t* c_wave = ci(b, WAVE);
        wave_id = rocke_b_div(b, tid, c_wave);
        lane = rocke_b_mod(b, tid, c_wave);
    }
    rocke_value_t* l16 = rocke_b_mod(b, lane, c16);
    rocke_value_t* lgrp = rocke_b_div(b, lane, c16);
    rocke_value_t* px_lane;
    {
        rocke_value_t* x = ci(b, WSM_FRAG);
        px_lane = rocke_b_mul(b, lgrp, x);
    }

    rocke_value_t* n_ht = n_tiles_of(b, c_Ho, TH);
    rocke_value_t* n_wt = n_tiles_of(b, c_Wo, WSM_TILE_W);
    rocke_value_t* n_tiles;
    {
        rocke_value_t* x = rocke_b_mul(b, params->p_N, n_ht);
        n_tiles = rocke_b_mul(b, x, n_wt);
    }
    rocke_value_t *t_lo, *t_hi, *k_blk;
    {
        rocke_value_t* x = rocke_b_block_id_x(b);
        rocke_value_t* y = ci(b, T);
        t_lo = rocke_b_mul(b, x, y);
        rocke_value_t* z = ci(b, T);
        rocke_value_t* u = rocke_b_add(b, t_lo, z);
        t_hi = rocke_b_smin(b, u, n_tiles);
        rocke_value_t* v = rocke_b_block_id_y(b);
        rocke_value_t* w = ci(b, rocke_wgrad_smallc_mfma_block_k(spec));
        k_blk = rocke_b_mul(b, v, w);
    }

    rocke_value_t* a_rsrc = rocke_b_buffer_rsrc(b, params->A, params->A_bytes);
    rocke_value_t* x_rsrc = rocke_b_buffer_rsrc(b, params->Bp, params->B_bytes);
    rocke_dconv_f32_mma_plan_t plan;
    if(!rocke_dconv_f32_mma_plan(arch, dtype, 16, WSM_FRAG, &plan))
    {
        rocke_i_set_err_msg(b, ROCKE_ERR_VALUE, "build_wgrad_smallc_mfma: no MMA plan");
        return NULL;
    }
    const bool presplit = plan.op->emulation_recipe != ROCKE_MMA_EMULATION_NONE;
    rocke_value_t* lds;
    if(presplit)
    {
        int shape[2] = {1, 2 * WIN};
        lds = rocke_b_smem_alloc(b, rocke_bf16(), shape, 2, "x_win");
    }
    else
    {
        int shape[2] = {1, WIN};
        lds = rocke_b_smem_alloc(b, rocke_f32(), shape, 2, "x_win");
    }

    /* ---- per lane: the dY channel of each row tile, and the LDS window
     * offset of each column tile's (r, s, c) at the lane's first pixel. */
    std::vector<rocke_value_t*> k_ok(TM), k_val(TM);
    for(int mt = 0; mt < TM; ++mt)
    {
        rocke_value_t* x = tile_lane(b, wave_id, TM, mt, c16, l16);
        k_val[mt] = rocke_b_add(b, k_blk, x);
        k_ok[mt] = rocke_b_cmp_lt(b, k_val[mt], c_K);
    }
    rocke_value_t* c_kwc = ci(b, KW * C);
    rocke_value_t* c_C = ci(b, C);
    std::vector<rocke_value_t*> win_base(NT);
    for(int nt = 0; nt < NT; ++nt)
    {
        rocke_value_t* j;
        {
            rocke_value_t* x = ci(b, (int64_t)nt * 16);
            rocke_value_t* y = rocke_b_add(b, x, l16);
            rocke_value_t* z = ci(b, NCOL - 1);
            j = rocke_b_smin(b, y, z);
        }
        rocke_value_t* r = rocke_b_div(b, j, c_kwc);
        rocke_value_t* sc = rocke_b_mod(b, j, c_kwc);
        rocke_value_t* x = ci(b, RP);
        rocke_value_t* y = rocke_b_mul(b, r, x);
        rocke_value_t* z = rocke_b_add(b, y, sc);
        rocke_value_t* u = ci(b, (int64_t)S * C);
        rocke_value_t* v = rocke_b_mul(b, px_lane, u);
        win_base[nt] = rocke_b_add(b, z, v);
    }

    auto stage_window = [&](rocke_value_t* n_img, rocke_value_t* oh0, rocke_value_t* ow0) {
        rocke_value_t *h_start, *w_start, *img;
        {
            rocke_value_t* x = ci(b, S);
            rocke_value_t* y = rocke_b_mul(b, oh0, x);
            rocke_value_t* z = ci(b, PAD);
            h_start = rocke_b_sub(b, y, z);
        }
        {
            rocke_value_t* x = ci(b, S);
            rocke_value_t* y = rocke_b_mul(b, ow0, x);
            rocke_value_t* z = ci(b, PAD);
            w_start = rocke_b_sub(b, y, z);
        }
        img = rocke_b_mul(b, n_img, params->p_B_stride_n);
        const int n_it = (int)rocke_ceil_div(WIN, THREADS);
        for(int it = 0; it < n_it; ++it)
        {
            rocke_value_t* e;
            {
                rocke_value_t* x = ci(b, (int64_t)it * THREADS);
                e = rocke_b_add(b, tid, x);
            }
            rocke_value_t* in_win;
            {
                rocke_value_t* x = ci(b, WIN);
                in_win = rocke_b_cmp_lt(b, e, x);
            }
            rocke_value_t *row, *rem;
            {
                rocke_value_t* x = ci(b, RP);
                row = rocke_b_div(b, e, x);
                rocke_value_t* y = ci(b, RP);
                rem = rocke_b_mod(b, e, y);
            }
            rocke_value_t* h = rocke_b_add(b, h_start, row);
            rocke_value_t* w;
            {
                rocke_value_t* x = rocke_b_div(b, rem, c_C);
                w = rocke_b_add(b, w_start, x);
            }
            rocke_value_t* ok;
            {
                rocke_value_t* x = rocke_b_cmp_ge(b, h, c0);
                rocke_value_t* y = rocke_b_cmp_lt(b, h, c_H);
                rocke_value_t* z = rocke_b_land(b, x, y);
                rocke_value_t* u = rocke_b_cmp_ge(b, w, c0);
                rocke_value_t* v = rocke_b_cmp_lt(b, w, c_W);
                rocke_value_t* s = rocke_b_land(b, u, v);
                rocke_value_t* t = rocke_b_land(b, z, s);
                ok = rocke_b_land(b, in_win, t);
            }
            rocke_value_t* off;
            {
                rocke_value_t* x = rocke_b_mul(b, h, params->p_B_stride_hi);
                rocke_value_t* y = rocke_b_add(b, img, x);
                rocke_value_t* z = rocke_b_mul(b, w, params->p_B_stride_wi);
                rocke_value_t* u = rocke_b_mod(b, rem, c_C);
                rocke_value_t* v = rocke_b_add(b, z, u);
                off = rocke_b_add(b, y, v);
            }
            rocke_value_t* voff;
            {
                rocke_value_t* x = rocke_b_mul(b, off, c4);
                voff = rocke_b_select(b, ok, x, c_sent);
            }
            rocke_value_t* v;
            {
                rocke_value_t* x = rocke_b_buffer_load_vN(b, x_rsrc, voff, c0, rocke_f32(), 1);
                v = rocke_b_vec_extract(b, x, 0);
            }
            rocke_if_t gate = rocke_b_scf_if(b, in_win);
            rocke_b_region_enter(b, gate.then_region);
            if(presplit)
            {
                rocke_value_t* x = ci(b, 2);
                rocke_value_t* col = rocke_b_mul(b, e, x);
                rocke_conv_tf32_presplit_store(b, lds, c0, col, v, 1, 1);
            }
            else
            {
                rocke_value_t* idx[2] = {c0, e};
                rocke_b_smem_store_vN(b, lds, idx, 2, v, 1);
            }
            rocke_b_region_leave(b);
        }
    };

    auto a_frag = [&](rocke_value_t* n_img, rocke_value_t* oh, rocke_value_t* ow0, int mt) {
        rocke_value_t* ow = rocke_b_add(b, ow0, px_lane);
        rocke_value_t* row_ok;
        {
            rocke_value_t* x = rocke_b_cmp_lt(b, oh, c_Ho);
            row_ok = rocke_b_land(b, k_ok[mt], x);
        }
        rocke_value_t* base;
        {
            rocke_value_t* x = rocke_b_mul(b, n_img, params->p_A_stride_n);
            rocke_value_t* y = rocke_b_mul(b, oh, params->p_A_stride_hi);
            rocke_value_t* z = rocke_b_add(b, x, y);
            rocke_value_t* u = rocke_b_mul(b, ow, params->p_A_stride_wi);
            rocke_value_t* v = rocke_b_add(b, u, k_val[mt]);
            base = rocke_b_add(b, z, v);
        }
        rocke_value_t* elems[WSM_FRAG];
        for(int e = 0; e < WSM_FRAG; ++e)
        {
            rocke_value_t* ok;
            {
                rocke_value_t* x = ci(b, e);
                rocke_value_t* y = rocke_b_add(b, ow, x);
                rocke_value_t* z = rocke_b_cmp_lt(b, y, c_Wo);
                ok = rocke_b_land(b, row_ok, z);
            }
            rocke_value_t* at;
            {
                rocke_value_t* x = ci(b, e);
                rocke_value_t* y = rocke_b_mul(b, x, params->p_A_stride_wi);
                at = rocke_b_add(b, base, y);
            }
            rocke_value_t* voff;
            {
                rocke_value_t* x = rocke_b_mul(b, at, c4);
                voff = rocke_b_select(b, ok, x, c_sent);
            }
            rocke_value_t* x = rocke_b_buffer_load_vN(b, a_rsrc, voff, c0, rocke_f32(), 1);
            elems[e] = rocke_b_vec_extract(b, x, 0);
        }
        return rocke_b_vec_pack(b, elems, WSM_FRAG, rocke_f32());
    };

    auto b_frag = [&](int nt, int row_off) {
        frag_t f = {NULL, NULL, NULL};
        if(presplit)
        {
            rocke_value_t* bigs[WSM_FRAG];
            rocke_value_t* smalls[WSM_FRAG];
            for(int e = 0; e < WSM_FRAG; ++e)
            {
                rocke_value_t* x = ci(b, (int64_t)row_off + (int64_t)e * S * C);
                rocke_value_t* idx = rocke_b_add(b, win_base[nt], x);
                rocke_value_t* y = ci(b, 2);
                rocke_value_t* z = rocke_b_mul(b, idx, y);
                rocke_value_t* ix[2] = {c0, z};
                rocke_value_t* pair = rocke_b_smem_load_vN(b, lds, ix, 2, rocke_bf16(), 2);
                bigs[e] = rocke_b_vec_extract(b, pair, 0);
                smalls[e] = rocke_b_vec_extract(b, pair, 1);
            }
            f.big = rocke_b_vec_pack(b, bigs, WSM_FRAG, rocke_bf16());
            f.small = rocke_b_vec_pack(b, smalls, WSM_FRAG, rocke_bf16());
            return f;
        }
        rocke_value_t* elems[WSM_FRAG];
        for(int e = 0; e < WSM_FRAG; ++e)
        {
            rocke_value_t* x = ci(b, (int64_t)row_off + (int64_t)e * S * C);
            rocke_value_t* idx = rocke_b_add(b, win_base[nt], x);
            rocke_value_t* ix[2] = {c0, idx};
            rocke_value_t* lv = rocke_b_smem_load_vN(b, lds, ix, 2, rocke_f32(), 1);
            elems[e] = rocke_b_vec_extract(b, lv, 0);
        }
        f.f32 = rocke_b_vec_pack(b, elems, WSM_FRAG, rocke_f32());
        return f;
    };

    auto split = [&](rocke_value_t* v) {
        frag_t f = {NULL, NULL, NULL};
        rocke_value_t* bigs[WSM_FRAG];
        rocke_value_t* smalls[WSM_FRAG];
        for(int e = 0; e < WSM_FRAG; ++e)
        {
            rocke_value_t* x = rocke_b_vec_extract(b, v, e);
            rocke_conv_tf32_presplit_elem(b, x, &bigs[e], &smalls[e]);
        }
        f.big = rocke_b_vec_pack(b, bigs, WSM_FRAG, rocke_bf16());
        f.small = rocke_b_vec_pack(b, smalls, WSM_FRAG, rocke_bf16());
        return f;
    };

    /* ---- walk the block's output tiles; accumulators stay in registers. */
    const int n_acc = TM * NT;
    std::vector<rocke_value_t*> init(n_acc);
    for(int i = 0; i < n_acc; ++i)
        init[i] = rocke_b_zero_vec_f32(b, 4);
    std::vector<std::string> names(n_acc);
    std::vector<rocke_iter_arg_t> iargs(n_acc);
    for(int i = 0; i < n_acc; ++i)
    {
        names[i] = "wacc" + std::to_string(i);
        iargs[i].name = names[i].c_str();
        iargs[i].init = init[i];
    }
    rocke_value_t* c1 = ci(b, 1);
    rocke_for_t loop
        = rocke_b_scf_for_iter(b, t_lo, t_hi, c1, iargs.data(), n_acc, "tile", false, true);
    if(!rocke_ir_builder_ok(b))
        return NULL;
    rocke_b_region_enter(b, loop.body);
    {
        rocke_value_t* tile = loop.iv;
        rocke_value_t* wt = rocke_b_mod(b, tile, n_wt);
        rocke_value_t* rest = rocke_b_div(b, tile, n_wt);
        rocke_value_t* ht = rocke_b_mod(b, rest, n_ht);
        rocke_value_t* n_img = rocke_b_div(b, rest, n_ht);
        rocke_value_t *oh0, *ow0;
        {
            rocke_value_t* x = ci(b, TH);
            oh0 = rocke_b_mul(b, ht, x);
            rocke_value_t* y = ci(b, WSM_TILE_W);
            ow0 = rocke_b_mul(b, wt, y);
        }
        rocke_b_sync_lds_only(b);
        stage_window(n_img, oh0, ow0);
        rocke_b_sync_lds_only(b);
        std::vector<rocke_value_t*> nw(loop.iter_vars, loop.iter_vars + n_acc);
        for(int oh_l = 0; oh_l < TH; ++oh_l)
        {
            rocke_value_t* oh;
            {
                rocke_value_t* x = ci(b, oh_l);
                oh = rocke_b_add(b, oh0, x);
            }
            std::vector<rocke_value_t*> af32(TM);
            for(int mt = 0; mt < TM; ++mt)
                af32[mt] = a_frag(n_img, oh, ow0, mt);
            std::vector<frag_t> af(TM);
            for(int mt = 0; mt < TM; ++mt)
            {
                if(presplit)
                    af[mt] = split(af32[mt]);
                else
                    af[mt].f32 = af32[mt];
            }
            std::vector<frag_t> bf(NT);
            for(int nt = 0; nt < NT; ++nt)
                bf[nt] = b_frag(nt, oh_l * S * RP);
            for(int mt = 0; mt < TM; ++mt)
                for(int nt = 0; nt < NT; ++nt)
                {
                    const int i = mt * NT + nt;
                    if(presplit)
                        nw[i] = rocke_conv_emit_tf32_presplit_mma(b,
                                                                  plan.op,
                                                                  af[mt].big,
                                                                  af[mt].small,
                                                                  bf[nt].big,
                                                                  bf[nt].small,
                                                                  nw[i]);
                    else
                        nw[i] = rocke_dconv_mma_f32_logical(
                            b, arch, dtype, 16, af[mt].f32, bf[nt].f32, nw[i]);
                }
        }
        rocke_b_scf_yield(b, nw.data(), n_acc);
    }
    rocke_b_region_leave(b);
    rocke_value_t* const* accs = loop.op->results;

    /* ---- one atomic add per dW element. */
    for(int mt = 0; mt < TM; ++mt)
    {
        rocke_value_t* k0;
        {
            rocke_value_t* x = ci(b, TM);
            rocke_value_t* y = rocke_b_mul(b, wave_id, x);
            rocke_value_t* z = ci(b, mt);
            rocke_value_t* u = rocke_b_add(b, y, z);
            rocke_value_t* v = rocke_b_mul(b, u, c16);
            rocke_value_t* w = rocke_b_mul(b, lgrp, c4);
            rocke_value_t* s = rocke_b_add(b, v, w);
            k0 = rocke_b_add(b, k_blk, s);
        }
        for(int nt = 0; nt < NT; ++nt)
        {
            rocke_value_t* j;
            {
                rocke_value_t* x = ci(b, (int64_t)nt * 16);
                j = rocke_b_add(b, x, l16);
            }
            rocke_value_t* j_ok;
            {
                rocke_value_t* x = ci(b, NCOL);
                j_ok = rocke_b_cmp_lt(b, j, x);
            }
            rocke_value_t* acc = accs[mt * NT + nt];
            for(int i = 0; i < 4; ++i)
            {
                rocke_value_t* k;
                {
                    rocke_value_t* x = ci(b, i);
                    k = rocke_b_add(b, k0, x);
                }
                rocke_value_t* ok;
                {
                    rocke_value_t* x = rocke_b_cmp_lt(b, k, c_K);
                    ok = rocke_b_land(b, j_ok, x);
                }
                rocke_if_t gate = rocke_b_scf_if(b, ok);
                rocke_b_region_enter(b, gate.then_region);
                {
                    rocke_value_t* x = ci(b, NCOL);
                    rocke_value_t* y = rocke_b_mul(b, k, x);
                    rocke_value_t* z = rocke_b_add(b, y, j);
                    rocke_value_t* v = rocke_b_vec_extract(b, acc, i);
                    rocke_b_global_atomic_add(b, params->D, z, v, NULL);
                }
                rocke_b_region_leave(b);
            }
        }
    }
    if(!rocke_ir_builder_ok(b))
        return NULL;
    return b->kernel;
}

} // namespace

/* ===================================================================== *
 *  Public build / lower entry points
 * ===================================================================== */

rocke_kernel_def_t* rocke_build_wgrad_smallc_mfma(rocke_ir_builder_t* b,
                                                  const rocke_wgrad_smallc_mfma_spec_t* spec,
                                                  const char* arch)
{
    if(b == NULL || spec == NULL)
        return NULL;
    return build_wsm(b, spec, arch ? arch : "gfx950");
}

rocke_kernel_def_t* rocke_build_wgrad_smallc_mfma_new(rocke_ir_builder_t* b,
                                                      const rocke_wgrad_smallc_mfma_spec_t* spec,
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
            rocke_i_set_err_msg(b, ROCKE_ERR_VALUE, "build_wgrad_smallc_mfma: null spec");
            return NULL;
        }
        if(rocke_wgrad_smallc_mfma_kernel_name(spec, name, sizeof(name)) != ROCKE_OK)
        {
            rocke_i_set_err_msg(
                b, ROCKE_ERR_VALUE, "build_wgrad_smallc_mfma: kernel name does not fit");
            return NULL;
        }
        if(rocke_ir_builder_init(b, name) != ROCKE_OK)
            return NULL;
        return rocke_build_wgrad_smallc_mfma(b, spec, arch);
    });
}

rocke_status_t rocke_wgrad_smallc_mfma_lower_to_llvm(const rocke_wgrad_smallc_mfma_spec_t* spec,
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
    kernel = rocke_build_wgrad_smallc_mfma_new(&b, spec, arch);
    if(kernel == NULL)
    {
        const char* m = rocke_ir_builder_error(&b);
        st = rocke_ir_builder_status(&b);
        rocke_spec_set_reason(
            err, err_cap, (m != NULL && m[0] != '\0') ? m : "build_wgrad_smallc_mfma failed");
        rocke_ir_builder_free(&b);
        return (st == ROCKE_OK) ? ROCKE_ERR_VALUE : st;
    }
    st = rocke_lower_kernel_to_llvm_ex(kernel, flavor, arch, out_ll, err, err_cap);
    rocke_ir_builder_free(&b);
    return st;
}
