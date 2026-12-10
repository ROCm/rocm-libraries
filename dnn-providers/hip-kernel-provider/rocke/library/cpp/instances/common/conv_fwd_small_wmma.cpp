// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * conv_fwd_small_wmma.cpp -- C++ port of build_fwd_smallc_wmma and
 * build_fwd_smallk_wmma (library/kernels/common/conv_fwd_small_wmma.py): the
 * wave32 WMMA forward convolutions of tiny channel counts for gfx1250. See
 * the header and the Python module for the algorithms.
 *
 * Every helper emits in PYTHON EVALUATION ORDER (arguments left-to-right,
 * innermost call first) so the SSA sequence -- and therefore the .ll bytes --
 * match exactly. Nested builder calls are hoisted into ordered locals: C++
 * leaves the evaluation order of call arguments unspecified.
 */
#include "rocke/instance_conv_fwd_small_wmma.h"
#include "rocke/instance_conv_fwd_small_wmma_internal.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <array>
#include <functional>
#include <string>
#include <vector>

#include "rocke/error_boundary.hpp" /* ckc::guard_builder boundary shim */
#include "rocke/helper_rocke.core.arch.h" /* rocke_archtarget_fits_lds, max_threads_per_block */
#include "rocke/helper_rocke.helpers.io.h" /* rocke_b_io_ir_type */
#include "rocke/helper_rocke.helpers.spec.h" /* rocke_kernel_name_join, rocke_ceil_div, ... */
#include "rocke/instance_conv_direct_grouped_internal.h" /* rocke_dconv_emit_params */
#include "rocke/instance_conv_fwd_wmma_gate_internal.h" /* rocke_wmma_fwd_gate */
#include "rocke/instance_conv_fwd_wmma_tdm_internal.h" /* rocke_fwd_tdm_descriptor_3d */
#include "rocke/instance_conv_wmma_rdna_internal.h" /* rocke_rdna_*, ROCKE_RDNA_* */
#include "rocke/ir_internal.h" /* rocke_i_set_err_msg */
#include "rocke/lower_llvm.h"

/* conv_fwd_small_wmma.SMALL_WMMA_VGPR_BUDGET / SMALLC_MAX_C / SMALLK_MAX_K. */
#define FSW_VGPR_BUDGET 448
/* SMALL_WMMA_RDNA_VGPR_BUDGET / SMALLC_RDNA_LOAD_BATCH: the register-staged
 * (gfx12 RDNA, no TDM) paths. */
#define FSW_RDNA_VGPR_BUDGET 224
#define FSW_SMALLC_RDNA_LOAD_BATCH 16
#define FSW_SMALLC_MAX_C 4
/* SMALLC_RDNA_VEC_MAX_C / SMALLC_RDNA_VEC_LOAD_BATCH: the tap-major small C
 * path of RDNA (C a multiple of 8). */
#define FSW_SMALLC_RDNA_VEC_MAX_C 32
#define FSW_SMALLC_RDNA_VEC_LOAD_BATCH 4
#define FSW_SMALLK_MAX_K 8

/* _common_shape_reason(p, square): the problem shapes small C and small K
 * both serve (square=false: small K, rectangular filters too). On failure
 * writes reason and returns false. Shared with the wave64 MFMA forms
 * (conv_fwd_small_mfma.cpp). */
bool rocke_fwd_small_common_shape_ok(const rocke_direct_conv_problem_t* p,
                                     bool square,
                                     char* reason,
                                     size_t reason_cap)
{
    char msg[512];
    if(p->groups != 1 || p->dil_h != 1 || p->dil_w != 1)
    {
        rocke_spec_set_reason(reason, reason_cap, "ungrouped, undilated convolutions only");
        return false;
    }
    if(square && p->KH != p->KW)
    {
        rocke_spec_set_reason(reason, reason_cap, "square filters only");
        return false;
    }
    if(!(0 <= p->PAD && p->PAD <= p->KH - 1))
    {
        snprintf(msg, sizeof msg, "PAD %d outside 0..K-1", p->PAD);
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    {
        const int pad_w = rocke_direct_conv_problem_pad_w(p);
        if(!(0 <= pad_w && pad_w <= p->KW - 1))
        {
            snprintf(msg, sizeof msg, "column PAD %d outside 0..KW-1", pad_w);
            rocke_spec_set_reason(reason, reason_cap, msg);
            return false;
        }
    }
    if(p->stride < 1) /* before rocke_direct_conv_problem_Ho / _Wo divide by it */
    {
        snprintf(msg, sizeof msg, "stride %d < 1", p->stride);
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    return rocke_wmma_fwd_tensor_bytes_ok(p, reason, reason_cap);
}

namespace
{

/* _common_reason(p, arch, name, wave_size, square): the WMMA forward gate
 * (any column padding unless square), then the shared problem shapes. On success stores the resolved target in
 * `*target_out` and returns true; otherwise writes reason and returns false. */
bool fsw_common_reason(const rocke_direct_conv_problem_t* p,
                       const char* arch,
                       const char* name,
                       int wave_size,
                       bool square,
                       const rocke_archtarget_t** target_out,
                       char* reason,
                       size_t reason_cap)
{
    /* register_staged=True: both small families have an RDNA path. */
    if(!rocke_wmma_fwd_gate_staged(
           p, arch, name, wave_size, !square, target_out, reason, reason_cap))
        return false;
    return rocke_fwd_small_common_shape_ok(p, square, reason, reason_cap);
}

/* ---- FwdSmallcWmmaSpec @property helpers the builder shares. */
int sc_run(const rocke_fwd_smallc_wmma_spec_t* s)
{
    return (int)rocke_ceil_div((long long)s->problem.KW * s->problem.cpg, 2);
}
/* FwdSmallcWmmaSpec.tap_major: C a multiple of 8 (RDNA only). */
bool sc_tap_major(const rocke_fwd_smallc_wmma_spec_t* s)
{
    return s->problem.cpg % 8 == 0;
}
int sc_steps(const rocke_fwd_smallc_wmma_spec_t* s)
{
    if(sc_tap_major(s))
        return (int)rocke_ceil_div((long long)s->problem.KH * s->problem.KW * s->problem.cpg, 16);
    return (int)rocke_ceil_div((long long)s->problem.KH * sc_run(s), 16);
}
int sc_win_h(const rocke_fwd_smallc_wmma_spec_t* s)
{
    return (s->out_h - 1) * s->problem.stride + s->problem.KH;
}
int sc_win_w(const rocke_fwd_smallc_wmma_spec_t* s)
{
    return (s->out_w - 1) * s->problem.stride + s->problem.KW + 1;
}
int sc_row_pitch(const rocke_fwd_smallc_wmma_spec_t* s)
{
    return (int)rocke_align_up((long long)sc_win_w(s) * s->problem.cpg, 8) + 8;
}
long sc_buf_elems(const rocke_fwd_smallc_wmma_spec_t* s)
{
    return (long)(sc_win_h(s) + s->problem.PAD + 1) * sc_row_pitch(s);
}
int sc_nbuf(const rocke_fwd_smallc_wmma_spec_t* s)
{
    return s->tiles_per_block > 1 ? 2 : 1;
}
long sc_out_elems(const rocke_fwd_smallc_wmma_spec_t* s)
{
    return s->tdm_store ? (long)rocke_fwd_smallc_wmma_block_p(s) * rocke_fwd_smallc_wmma_block_k(s)
                        : 0;
}

/* ---- FwdSmallkWmmaSpec @property helpers. */
int sk_ncols(const rocke_fwd_smallk_wmma_spec_t* s)
{
    return s->problem.KH * s->problem.KW * s->problem.kpg;
}
int sk_win_h(const rocke_fwd_smallk_wmma_spec_t* s)
{
    return (s->out_h - 1) * s->problem.stride + s->problem.KH;
}
int sk_win_w(const rocke_fwd_smallk_wmma_spec_t* s)
{
    return (s->out_w - 1) * s->problem.stride + s->problem.KW;
}
int sk_x_pitch(const rocke_fwd_smallk_wmma_spec_t* s)
{
    return s->ck + ROCKE_FWD_WMMA_CH_PAD;
}
int sk_w_pitch(const rocke_fwd_smallk_wmma_spec_t* s)
{
    return s->ck + ROCKE_FWD_WMMA_CH_PAD;
}
int sk_z_pitch(const rocke_fwd_smallk_wmma_spec_t* s)
{
    return rocke_fwd_smallk_wmma_block_c(s) + 8;
}
long sk_x_elems(const rocke_fwd_smallk_wmma_spec_t* s)
{
    return (long)(rocke_fwd_smallk_wmma_block_p(s) + rocke_direct_conv_problem_pad_w(&s->problem)
                  + 1)
           * sk_x_pitch(s);
}
long sk_wei_elems(const rocke_fwd_smallk_wmma_spec_t* s)
{
    return (long)rocke_fwd_smallk_wmma_block_c(s) * sk_w_pitch(s);
}

} // namespace

/* ===================================================================== *
 *  FwdSmallcWmmaSpec: defaults + derived geometry
 * ===================================================================== */

rocke_fwd_smallc_wmma_spec_t rocke_fwd_smallc_wmma_spec_default(void)
{
    rocke_fwd_smallc_wmma_spec_t s;
    memset(&s, 0, sizeof(s));
    s.problem = rocke_direct_conv_problem_default();
    s.name = "fwd_smallc_wmma";
    s.waves_k = 1;
    s.waves_p = 4;
    s.tiles_k = 2;
    s.tiles_p = 4;
    s.out_h = 8;
    s.out_w = 32;
    s.tiles_per_block = 1;
    s.tdm_store = false;
    s.k_fast = false;
    s.sched = NULL;
    s.wave_size = 32;
    return s;
}

int rocke_fwd_smallc_wmma_block_k(const rocke_fwd_smallc_wmma_spec_t* spec)
{
    return spec->waves_k * spec->tiles_k * 16;
}

int rocke_fwd_smallc_wmma_block_p(const rocke_fwd_smallc_wmma_spec_t* spec)
{
    return spec->waves_p * spec->tiles_p * 16;
}

int rocke_fwd_smallc_wmma_threads_per_block(const rocke_fwd_smallc_wmma_spec_t* spec)
{
    return spec->waves_k * spec->waves_p * spec->wave_size;
}

long rocke_fwd_smallc_wmma_lds_bytes(const rocke_fwd_smallc_wmma_spec_t* spec)
{
    return 2 * ((long)sc_nbuf(spec) * sc_buf_elems(spec) + sc_out_elems(spec));
}

void rocke_fwd_smallc_wmma_grid(const rocke_fwd_smallc_wmma_spec_t* spec, int grid[3])
{
    const rocke_direct_conv_problem_t* p = &spec->problem;
    long long n_tiles = (long long)p->N
                        * rocke_ceil_div(rocke_direct_conv_problem_Ho(p), spec->out_h)
                        * rocke_ceil_div(rocke_direct_conv_problem_Wo(p), spec->out_w);
    grid[0] = (int)rocke_ceil_div(n_tiles, spec->tiles_per_block);
    grid[1] = (int)rocke_ceil_div(rocke_direct_conv_problem_total_k(p),
                                  rocke_fwd_smallc_wmma_block_k(spec));
    grid[2] = 1;
    if(spec->k_fast)
    {
        int t = grid[0];
        grid[0] = grid[1];
        grid[1] = t;
    }
}

rocke_status_t rocke_fwd_smallc_wmma_kernel_name(const rocke_fwd_smallc_wmma_spec_t* spec,
                                                 char* out,
                                                 size_t out_cap)
{
    char f[32], st[32], pad[32], cc[32], wk[32], wp[32], tk[32], tp[32], oh[32], ow[32], tb[32];
    std::string sched;
    const rocke_direct_conv_problem_t* p = &spec->problem;
    snprintf(f, sizeof f, "f%dx%d", p->KH, p->KW);
    snprintf(st, sizeof st, "s%d", p->stride);
    snprintf(pad, sizeof pad, "p%d", p->PAD);
    snprintf(cc, sizeof cc, "c%d", p->cpg);
    snprintf(wk, sizeof wk, "wk%d", spec->waves_k);
    snprintf(wp, sizeof wp, "wp%d", spec->waves_p);
    snprintf(tk, sizeof tk, "tk%d", spec->tiles_k);
    snprintf(tp, sizeof tp, "tp%d", spec->tiles_p);
    snprintf(oh, sizeof oh, "oh%d", spec->out_h);
    snprintf(ow, sizeof ow, "ow%d", spec->out_w);
    snprintf(tb, sizeof tb, "tb%d", spec->tiles_per_block);
    if(spec->sched != NULL && spec->sched[0] != '\0')
        sched = std::string("s") + spec->sched;
    const char* parts[] = {f,
                           st,
                           pad,
                           cc,
                           wk,
                           wp,
                           tk,
                           tp,
                           oh,
                           ow,
                           tb,
                           spec->tdm_store ? "ts" : "",
                           spec->k_fast ? "kf" : "",
                           sched.c_str()};
    const char* flag_names[] = {"bf16"};
    int flag_on[] = {rocke_direct_conv_problem_is_bf16(p) ? 1 : 0};
    return rocke_kernel_name_join(spec->name ? spec->name : "fwd_smallc_wmma",
                                  parts,
                                  sizeof(parts) / sizeof(parts[0]),
                                  flag_names,
                                  flag_on,
                                  1,
                                  out,
                                  out_cap,
                                  NULL);
}

/* ===================================================================== *
 *  fwd_smallc_reason / is_valid_fwd_smallc_spec
 * ===================================================================== */

bool rocke_fwd_smallc_wmma_is_valid_spec(const rocke_fwd_smallc_wmma_spec_t* spec,
                                         const char* arch,
                                         char* reason,
                                         size_t reason_cap)
{
    char msg[512];
    const rocke_archtarget_t* target;
    const rocke_direct_conv_problem_t* p;
    int vgprs;

    if(spec == NULL)
    {
        rocke_spec_set_reason(reason, reason_cap, "null spec");
        return false;
    }
    if(arch == NULL)
        arch = "gfx1250";
    p = &spec->problem;
    if(!fsw_common_reason(
           p, arch, "fwd_smallc_wmma", spec->wave_size, true, &target, reason, reason_cap))
        return false;
    if(!target->memory.has_tdm && spec->tdm_store)
    {
        /* RDNA: every lane stores its own output runs. */
        rocke_spec_set_reason(reason, reason_cap, "tdm_store needs TDM");
        return false;
    }
    if(target->memory.has_tdm && spec->k_fast)
    {
        rocke_spec_set_reason(reason, reason_cap, "k_fast is the RDNA raster");
        return false;
    }
    if(p->cpg > FSW_SMALLC_MAX_C
       && (target->memory.has_tdm || p->cpg % 8 != 0 || p->cpg > FSW_SMALLC_RDNA_VEC_MAX_C))
    {
        if(target->memory.has_tdm)
            snprintf(msg, sizeof msg, "C %d > %d", p->cpg, FSW_SMALLC_MAX_C);
        else
            snprintf(msg,
                     sizeof msg,
                     "C %d: neither <= %d nor a multiple of 8 <= %d",
                     p->cpg,
                     FSW_SMALLC_MAX_C,
                     FSW_SMALLC_RDNA_VEC_MAX_C);
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    if(p->kpg % 8 != 0)
    {
        snprintf(msg, sizeof msg, "K %d must be a multiple of 8 (16-byte output rows)", p->kpg);
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    if(spec->waves_k < 1 || spec->waves_p < 1 || spec->tiles_k < 1 || spec->tiles_p < 1)
    {
        rocke_spec_set_reason(reason, reason_cap, "waves and tiles must be >= 1");
        return false;
    }
    if(spec->tiles_per_block < 1)
    {
        rocke_spec_set_reason(reason, reason_cap, "tiles_per_block must be >= 1");
        return false;
    }
    if(spec->out_h * spec->out_w != rocke_fwd_smallc_wmma_block_p(spec))
    {
        snprintf(msg,
                 sizeof msg,
                 "out tile %dx%d must hold exactly the %d GEMM pixels",
                 spec->out_h,
                 spec->out_w,
                 rocke_fwd_smallc_wmma_block_p(spec));
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    const bool tdm = target->memory.has_tdm;
    if(tdm && (sc_row_pitch(spec) > 0xFFFF || sc_win_h(spec) > 0xFFFF))
    {
        rocke_spec_set_reason(reason, reason_cap, "window too large for one TDM tile");
        return false;
    }
    if(rocke_fwd_smallc_wmma_threads_per_block(spec)
       > rocke_archtarget_max_threads_per_block(target))
    {
        snprintf(
            msg, sizeof msg, "%d threads per block", rocke_fwd_smallc_wmma_threads_per_block(spec));
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    if(spec->k_fast)
    {
        int grid[3];
        rocke_fwd_smallc_wmma_grid(spec, grid);
        if(grid[1] > 65535)
        {
            snprintf(msg, sizeof msg, "%d tile groups > 65535 (grid y)", grid[1]);
            rocke_spec_set_reason(reason, reason_cap, msg);
            return false;
        }
    }
    if(!rocke_archtarget_fits_lds(target, rocke_fwd_smallc_wmma_lds_bytes(spec)))
    {
        snprintf(msg,
                 sizeof msg,
                 "LDS %ld B > %d",
                 rocke_fwd_smallc_wmma_lds_bytes(spec),
                 target->lds_capacity_bytes);
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    if(!tdm)
    {
        /* fwd_smallc_rdna_vgprs */
        int frag = rocke_rdna_wmma_frag(target);
        long long win = (long long)sc_win_h(spec) * sc_win_w(spec) * p->cpg;
        if(sc_tap_major(spec))
        {
            /* One WMMA (frag halves) per step; 16-byte window loads. */
            long long loads
                = rocke_ceil_div(win, 8LL * rocke_fwd_smallc_wmma_threads_per_block(spec));
            if(loads > FSW_SMALLC_RDNA_VEC_LOAD_BATCH)
                loads = FSW_SMALLC_RDNA_VEC_LOAD_BATCH;
            vgprs = 8 * spec->tiles_k * spec->tiles_p + frag / 2 * spec->tiles_k * sc_steps(spec)
                    + frag / 2 * spec->tiles_p + 4 * (int)loads;
        }
        else
        {
            long long loads = rocke_ceil_div(win, rocke_fwd_smallc_wmma_threads_per_block(spec));
            if(loads > FSW_SMALLC_RDNA_LOAD_BATCH)
                loads = FSW_SMALLC_RDNA_LOAD_BATCH;
            vgprs = 8 * spec->tiles_k * spec->tiles_p + frag * spec->tiles_k * sc_steps(spec)
                    + frag * spec->tiles_p + (int)loads;
        }
        if(vgprs > FSW_RDNA_VGPR_BUDGET)
        {
            snprintf(
                msg, sizeof msg, "~%d VGPRs of accumulators, fragments and staged loads", vgprs);
            rocke_spec_set_reason(reason, reason_cap, msg);
            return false;
        }
    }
    vgprs = 8 * spec->tiles_k * (spec->tiles_p + sc_steps(spec)) + 8 * spec->tiles_p;
    if(tdm && vgprs > FSW_VGPR_BUDGET)
    {
        snprintf(msg, sizeof msg, "~%d VGPRs of accumulators and fragments", vgprs);
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    if(rocke_scheduler_strategy_reason(spec->sched, reason, reason_cap))
        return false;
    rocke_spec_set_reason(reason, reason_cap, "ok");
    return true;
}

/* ===================================================================== *
 *  FwdSmallkWmmaSpec: defaults + derived geometry
 * ===================================================================== */

rocke_fwd_smallk_wmma_spec_t rocke_fwd_smallk_wmma_spec_default(void)
{
    rocke_fwd_smallk_wmma_spec_t s;
    memset(&s, 0, sizeof(s));
    s.problem = rocke_direct_conv_problem_default();
    s.name = "fwd_smallk_wmma";
    s.waves_c = 1;
    s.waves_p = 4;
    s.tiles_c = 3;
    s.tiles_p = 6;
    s.out_h = 16;
    s.out_w = 16;
    s.ck = 32;
    s.stages = 2;
    s.prefetch = false;
    s.sched = NULL;
    s.wave_size = 32;
    return s;
}

int rocke_fwd_smallk_wmma_block_c(const rocke_fwd_smallk_wmma_spec_t* spec)
{
    return spec->waves_c * spec->tiles_c * 16;
}

int rocke_fwd_smallk_wmma_block_p(const rocke_fwd_smallk_wmma_spec_t* spec)
{
    return spec->waves_p * spec->tiles_p * 16;
}

int rocke_fwd_smallk_wmma_threads_per_block(const rocke_fwd_smallk_wmma_spec_t* spec)
{
    return spec->waves_c * spec->waves_p * spec->wave_size;
}

long rocke_fwd_smallk_wmma_lds_bytes(const rocke_fwd_smallk_wmma_spec_t* spec)
{
    long ring = 2L * spec->stages * (sk_x_elems(spec) + sk_wei_elems(spec));
    long z = 4L * rocke_fwd_smallk_wmma_block_p(spec) * sk_z_pitch(spec);
    return ring > z ? ring : z;
}

void rocke_fwd_smallk_wmma_grid(const rocke_fwd_smallk_wmma_spec_t* spec, int grid[3])
{
    const rocke_direct_conv_problem_t* p = &spec->problem;
    grid[0] = (int)((long long)p->N * rocke_ceil_div(rocke_direct_conv_problem_Ho(p), spec->out_h)
                    * rocke_ceil_div(rocke_direct_conv_problem_Wo(p), spec->out_w));
    grid[1] = 1;
    grid[2] = 1;
}

rocke_status_t rocke_fwd_smallk_wmma_kernel_name(const rocke_fwd_smallk_wmma_spec_t* spec,
                                                 char* out,
                                                 size_t out_cap)
{
    char f[32], st[32], pad[32], padw[32], kk[32], wc[32], wp[32], tc[32], tp[32], oh[32], ow[32],
        ck[32], sg[32];
    std::string sched;
    const rocke_direct_conv_problem_t* p = &spec->problem;
    const int pad_w = rocke_direct_conv_problem_pad_w(p);
    snprintf(f, sizeof f, "f%dx%d", p->KH, p->KW);
    snprintf(st, sizeof st, "s%d", p->stride);
    snprintf(pad, sizeof pad, "p%d", p->PAD);
    if(pad_w != p->PAD)
        snprintf(padw, sizeof padw, "pw%d", pad_w);
    else
        padw[0] = '\0';
    snprintf(kk, sizeof kk, "k%d", p->kpg);
    snprintf(wc, sizeof wc, "wc%d", spec->waves_c);
    snprintf(wp, sizeof wp, "wp%d", spec->waves_p);
    snprintf(tc, sizeof tc, "tc%d", spec->tiles_c);
    snprintf(tp, sizeof tp, "tp%d", spec->tiles_p);
    snprintf(oh, sizeof oh, "oh%d", spec->out_h);
    snprintf(ow, sizeof ow, "ow%d", spec->out_w);
    snprintf(ck, sizeof ck, "ck%d", spec->ck);
    snprintf(sg, sizeof sg, "st%d", spec->stages);
    if(spec->sched != NULL && spec->sched[0] != '\0')
        sched = std::string("s") + spec->sched;
    const char* parts[] = {f,
                           st,
                           pad,
                           padw,
                           kk,
                           wc,
                           wp,
                           tc,
                           tp,
                           oh,
                           ow,
                           ck,
                           sg,
                           spec->prefetch ? "pf" : "",
                           sched.c_str()};
    const char* flag_names[] = {"bf16"};
    int flag_on[] = {rocke_direct_conv_problem_is_bf16(p) ? 1 : 0};
    return rocke_kernel_name_join(spec->name ? spec->name : "fwd_smallk_wmma",
                                  parts,
                                  sizeof(parts) / sizeof(parts[0]),
                                  flag_names,
                                  flag_on,
                                  1,
                                  out,
                                  out_cap,
                                  NULL);
}

/* ===================================================================== *
 *  fwd_smallk_reason / is_valid_fwd_smallk_spec
 * ===================================================================== */

bool rocke_fwd_smallk_wmma_is_valid_spec(const rocke_fwd_smallk_wmma_spec_t* spec,
                                         const char* arch,
                                         char* reason,
                                         size_t reason_cap)
{
    char msg[512];
    const rocke_archtarget_t* target;
    const rocke_direct_conv_problem_t* p;
    int vgprs, block_c, ncols;

    if(spec == NULL)
    {
        rocke_spec_set_reason(reason, reason_cap, "null spec");
        return false;
    }
    if(arch == NULL)
        arch = "gfx1250";
    p = &spec->problem;
    if(!fsw_common_reason(
           p, arch, "fwd_smallk_wmma", spec->wave_size, false, &target, reason, reason_cap))
        return false;
    if(p->kpg > FSW_SMALLK_MAX_K)
    {
        snprintf(msg, sizeof msg, "K %d > %d", p->kpg, FSW_SMALLK_MAX_K);
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    if(p->cpg % 8 != 0)
    {
        snprintf(msg, sizeof msg, "C %d must be a multiple of 8 (16-byte input rows)", p->cpg);
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    const bool tdm = target->memory.has_tdm;
    const int k_step = tdm ? ROCKE_FWD_WMMA_K : ROCKE_RDNA_WMMA_K;
    if(spec->ck % k_step != 0 || spec->ck <= 0)
    {
        snprintf(msg, sizeof msg, "ck %d must be a positive multiple of %d", spec->ck, k_step);
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    if(spec->waves_c < 1 || spec->waves_p < 1 || spec->tiles_c < 1 || spec->tiles_p < 1)
    {
        rocke_spec_set_reason(reason, reason_cap, "waves and tiles must be >= 1");
        return false;
    }
    block_c = rocke_fwd_smallk_wmma_block_c(spec);
    ncols = sk_ncols(spec);
    if(block_c < ncols || block_c - ncols >= 16)
    {
        snprintf(msg, sizeof msg, "block_c %d must be R*S*K = %d rounded up to 16", block_c, ncols);
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    if((long long)sk_win_h(spec) * sk_win_w(spec) > rocke_fwd_smallk_wmma_block_p(spec))
    {
        snprintf(msg,
                 sizeof msg,
                 "input window %dx%d > %d GEMM pixels",
                 sk_win_h(spec),
                 sk_win_w(spec),
                 rocke_fwd_smallk_wmma_block_p(spec));
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    if(!tdm)
    {
        if(spec->stages != 1 && spec->stages != 2)
        {
            rocke_spec_set_reason(
                reason, reason_cap, "stages must be 1 or 2 without TDM (register-staged chunks)");
            return false;
        }
    }
    else if(spec->stages < 2)
    {
        rocke_spec_set_reason(reason, reason_cap, "stages must be >= 2");
        return false;
    }
    if(tdm && spec->waves_c * spec->waves_p < 2)
    {
        rocke_spec_set_reason(reason, reason_cap, "needs at least two waves");
        return false;
    }
    if(rocke_fwd_smallk_wmma_threads_per_block(spec)
       > rocke_archtarget_max_threads_per_block(target))
    {
        snprintf(
            msg, sizeof msg, "%d threads per block", rocke_fwd_smallk_wmma_threads_per_block(spec));
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    if(!rocke_archtarget_fits_lds(target, rocke_fwd_smallk_wmma_lds_bytes(spec)))
    {
        snprintf(msg,
                 sizeof msg,
                 "LDS %ld B > %d",
                 rocke_fwd_smallk_wmma_lds_bytes(spec),
                 target->lds_capacity_bytes);
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    if(!tdm)
    {
        /* fwd_smallk_rdna_vgprs */
        int frag = rocke_rdna_wmma_frag(target);
        long long vecs = ((long long)sk_win_h(spec) * sk_win_w(spec) + block_c) * (spec->ck / 8);
        vgprs = 8 * spec->tiles_c * spec->tiles_p
                + (frag / 2) * (spec->tiles_c + spec->tiles_p) * (spec->prefetch ? 2 : 1)
                + 4 * (int)rocke_ceil_div(vecs, rocke_fwd_smallk_wmma_threads_per_block(spec));
        if(vgprs > FSW_RDNA_VGPR_BUDGET)
        {
            snprintf(
                msg, sizeof msg, "~%d VGPRs of accumulators, fragments and staged loads", vgprs);
            rocke_spec_set_reason(reason, reason_cap, msg);
            return false;
        }
    }
    vgprs = 8 * spec->tiles_c * spec->tiles_p
            + 8 * (spec->tiles_c + spec->tiles_p) * (spec->prefetch ? 2 : 1);
    if(tdm && vgprs > FSW_VGPR_BUDGET)
    {
        snprintf(msg, sizeof msg, "~%d VGPRs of accumulators and fragments", vgprs);
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    if(rocke_scheduler_strategy_reason(spec->sched, reason, reason_cap))
        return false;
    rocke_spec_set_reason(reason, reason_cap, "ok");
    return true;
}

/* ===================================================================== *
 *  Shared builder pieces
 * ===================================================================== */
namespace
{

rocke_value_t* ci(rocke_ir_builder_t* b, int64_t v)
{
    return rocke_b_const_i32(b, v);
}

/* (wave * T + t) * 16 + extra, in Python order: mul(add(mul(wave, T), t), 16) +
 * extra. */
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

/* div(add(x, T - 1), T): the ceil-div tile count of a runtime extent. */
rocke_value_t* n_tiles_of(rocke_ir_builder_t* b, rocke_value_t* x, int T)
{
    rocke_value_t* m = ci(b, T - 1);
    rocke_value_t* a = rocke_b_add(b, x, m);
    rocke_value_t* t = ci(b, T);
    return rocke_b_div(b, a, t);
}

/* add(add(mul(n, sn), mul(h, sh)), mul(w, sw)). */
rocke_value_t* nhw_off(rocke_ir_builder_t* b,
                       rocke_value_t* n,
                       rocke_value_t* sn,
                       rocke_value_t* h,
                       rocke_value_t* shh,
                       rocke_value_t* w,
                       rocke_value_t* sw)
{
    rocke_value_t* x = rocke_b_mul(b, n, sn);
    rocke_value_t* y = rocke_b_mul(b, h, shh);
    rocke_value_t* z = rocke_b_add(b, x, y);
    rocke_value_t* u = rocke_b_mul(b, w, sw);
    return rocke_b_add(b, z, u);
}

void scf_if_enter(rocke_ir_builder_t* b, rocke_value_t* cond)
{
    rocke_if_t gate = rocke_b_scf_if(b, cond);
    rocke_b_region_enter(b, gate.then_region);
}

/* ===================================================================== *
 *  build_fwd_smallc_wmma
 * ===================================================================== */

struct sc_ctx
{
    rocke_ir_builder_t* b;
    const rocke_fwd_smallc_wmma_spec_t* spec;
    rocke_dconv_params_t params;
    const rocke_type_t* io_type;
    const char* wmma_op;
    bool bf16;

    int KH, KW, S, PAD, C, RUN, E0, STEPS;
    int WK, TM, TN, THREADS, BK, TOH, TOW, WIN_H, WP, NB, T;
    long BUF, OUT0;

    rocke_value_t *c0, *c1, *c2, *c8, *c16;
    rocke_value_t *c_N, *c_K, *c_H, *c_W, *c_Ho, *c_Wo, *c_C;
    rocke_value_t *tid, *wave_id, *lane, *l16, *lhalf, *wave_k, *wave_p;
    rocke_value_t *n_ht, *n_wt, *n_tiles, *k_blk, *lds, *lds_addr, *zero_e;

    std::vector<std::vector<rocke_value_t*>> a_frags;
    std::vector<rocke_value_t*> lane_ty, lane_tx, lane_off;
};

struct sc_geom
{
    rocke_value_t *n, *oh0, *ow0, *h_start, *w_start, *hs, *sw, *land, *o0;
};

sc_geom sc_tile_geom(sc_ctx& c, rocke_value_t* tile)
{
    rocke_ir_builder_t* b = c.b;
    sc_geom g;
    rocke_value_t* tw = rocke_b_mod(b, tile, c.n_wt);
    rocke_value_t* rest = rocke_b_div(b, tile, c.n_wt);
    rocke_value_t* th = rocke_b_mod(b, rest, c.n_ht);
    g.n = rocke_b_div(b, rest, c.n_ht);
    {
        rocke_value_t* x = ci(b, c.TOH);
        g.oh0 = rocke_b_mul(b, th, x);
    }
    {
        rocke_value_t* x = ci(b, c.TOW);
        g.ow0 = rocke_b_mul(b, tw, x);
    }
    {
        rocke_value_t* x = ci(b, c.S);
        rocke_value_t* y = rocke_b_mul(b, g.oh0, x);
        rocke_value_t* z = ci(b, c.PAD);
        g.h_start = rocke_b_sub(b, y, z);
    }
    {
        rocke_value_t* x = ci(b, c.S);
        rocke_value_t* y = rocke_b_mul(b, g.ow0, x);
        rocke_value_t* z = ci(b, c.PAD);
        g.w_start = rocke_b_sub(b, y, z);
    }
    {
        rocke_value_t* x = rocke_b_sub(b, c.c0, g.h_start);
        g.hs = rocke_b_smax(b, x, c.c0);
    }
    {
        rocke_value_t* x = rocke_b_sub(b, c.c0, g.w_start);
        g.sw = rocke_b_smax(b, x, c.c0);
    }
    rocke_value_t* swc = rocke_b_mul(b, g.sw, c.c_C);
    {
        rocke_value_t* x = ci(b, 7);
        rocke_value_t* y = rocke_b_add(b, swc, x);
        rocke_value_t* z = rocke_b_div(b, y, c.c8);
        g.land = rocke_b_mul(b, z, c.c8);
    }
    g.o0 = rocke_b_sub(b, g.land, swc);
    return g;
}

/* _stage(tile, buf): zero the padding prefix, then TDM the window into buf. */
void sc_stage(sc_ctx& c, rocke_value_t* tile, int buf)
{
    rocke_ir_builder_t* b = c.b;
    const rocke_dconv_params_t* params = &c.params;
    sc_geom g = sc_tile_geom(c, tile);
    long base = (long)buf * c.BUF;
    rocke_value_t* prefix;
    {
        rocke_value_t* x = ci(b, c.WP);
        rocke_value_t* y = rocke_b_mul(b, g.hs, x);
        prefix = rocke_b_add(b, y, g.land);
    }
    rocke_value_t* zero_v = rocke_b_zero_vec(b, c.io_type, 8);
    int max_prefix = c.PAD * c.WP + (int)rocke_align_up((long long)c.PAD * c.C, 8);
    if(max_prefix)
    {
        rocke_value_t* nvec = rocke_b_div(b, prefix, c.c8);
        for(int j = 0; j < (int)rocke_ceil_div(max_prefix, 8); j += c.THREADS)
        {
            rocke_value_t* cj = ci(b, j);
            rocke_value_t* v = rocke_b_add(b, c.tid, cj);
            rocke_value_t* cond = rocke_b_cmp_lt(b, v, nvec);
            scf_if_enter(b, cond);
            {
                rocke_value_t* x = rocke_b_mul(b, v, c.c8);
                rocke_value_t* y = ci(b, base);
                rocke_value_t* z = rocke_b_add(b, x, y);
                rocke_value_t* idx[2] = {c.c0, z};
                rocke_b_smem_store_vN(b, c.lds, idx, 2, zero_v, 8);
            }
            rocke_b_region_leave(b);
        }
    }
    rocke_value_t* hr0 = rocke_b_add(b, g.h_start, g.hs);
    rocke_value_t* wc0 = rocke_b_add(b, g.w_start, g.sw);
    {
        rocke_value_t* cond = rocke_b_cmp_eq(b, c.wave_id, c.c0);
        scf_if_enter(b, cond);
        rocke_value_t* off = nhw_off(
            b, g.n, params->p_A_stride_n, hr0, params->p_A_stride_hi, wc0, params->p_A_stride_wi);
        rocke_value_t* src;
        {
            rocke_value_t* x = rocke_b_mul(b, off, c.c2);
            src = rocke_b_global_ptr_add(b, params->A, x);
        }
        rocke_value_t* dst;
        {
            rocke_value_t* x = ci(b, base);
            rocke_value_t* y = rocke_b_add(b, prefix, x);
            rocke_value_t* z = rocke_b_mul(b, y, c.c2);
            dst = rocke_b_add(b, c.lds_addr, z);
        }
        rocke_value_t* d0;
        {
            rocke_value_t* x = rocke_b_sub(b, c.c_W, wc0);
            rocke_value_t* y = rocke_b_mul(b, x, c.c_C);
            rocke_value_t* z = ci(b, c.WP);
            rocke_value_t* u = rocke_b_sub(b, z, g.land);
            rocke_value_t* v = rocke_b_smin(b, y, u);
            d0 = rocke_b_smax(b, v, c.c0);
        }
        rocke_value_t* d1;
        {
            rocke_value_t* x = rocke_b_sub(b, c.c_H, hr0);
            rocke_value_t* y = ci(b, c.WIN_H);
            rocke_value_t* z = rocke_b_sub(b, y, g.hs);
            rocke_value_t* u = rocke_b_smin(b, x, z);
            d1 = rocke_b_smax(b, u, c.c0);
        }
        rocke_value_t* d[5];
        rocke_fwd_tdm_descriptor_3d(b,
                                    src,
                                    dst,
                                    d0,
                                    d1,
                                    c.c1,
                                    params->p_A_stride_hi,
                                    params->p_A_stride_n,
                                    c.WP,
                                    c.WIN_H,
                                    c.c1,
                                    d);
        rocke_b_tensor_load_to_lds(b, d[0], d[1], d[2], d[3], d[4], 0);
        rocke_b_region_leave(b);
    }
}

void sc_compute(sc_ctx& c, rocke_value_t* tile, int buf)
{
    rocke_ir_builder_t* b = c.b;
    const rocke_dconv_params_t* params = &c.params;
    sc_geom g = sc_tile_geom(c, tile);
    rocke_value_t* base;
    {
        rocke_value_t* x = ci(b, (int64_t)buf * c.BUF);
        base = rocke_b_add(b, g.o0, x);
    }
    std::vector<rocke_value_t*> accs(c.TM * c.TN);
    for(int i = 0; i < c.TM * c.TN; ++i)
        accs[i] = rocke_b_zero_vec_f32(b, 8);
    for(int tn = 0; tn < c.TN; ++tn)
    {
        rocke_value_t* lb = rocke_b_add(b, base, c.lane_off[tn]);
        for(int t = 0; t < c.STEPS; ++t)
        {
            rocke_value_t* elems[16];
            for(int i = 0; i < 16; ++i)
            {
                int gs = t * 16 + i;
                if(gs >= c.KH * c.E0)
                {
                    elems[i] = c.zero_e;
                    continue;
                }
                int r = gs / c.E0;
                int e = gs % c.E0;
                if(e >= c.RUN)
                {
                    elems[i] = c.zero_e;
                    continue;
                }
                rocke_value_t* x = ci(b, (int64_t)r * c.WP + e);
                rocke_value_t* y = rocke_b_add(b, lb, x);
                rocke_value_t* idx[2] = {c.c0, y};
                rocke_value_t* v = rocke_b_smem_load_vN(b, c.lds, idx, 2, c.io_type, 1);
                elems[i] = rocke_b_vec_extract(b, v, 0);
            }
            rocke_value_t* bf = rocke_b_vec_pack(b, elems, 16, c.io_type);
            for(int m = 0; m < c.TM; ++m)
            {
                int i = m * c.TN + tn;
                accs[i] = rocke_b_mma(b, c.wmma_op, c.a_frags[m][t], bf, accs[i], NULL, 0);
            }
        }
    }
    if(c.spec->tdm_store)
    {
        for(int tn = 0; tn < c.TN; ++tn)
        {
            rocke_value_t* q = tile_lane(b, c.wave_p, c.TN, tn, c.c16, c.l16);
            for(int m = 0; m < c.TM; ++m)
            {
                rocke_value_t* kl;
                {
                    rocke_value_t* x = ci(b, c.TM);
                    rocke_value_t* y = rocke_b_mul(b, c.wave_k, x);
                    rocke_value_t* z = ci(b, m);
                    rocke_value_t* u = rocke_b_add(b, y, z);
                    rocke_value_t* v = rocke_b_mul(b, u, c.c16);
                    rocke_value_t* w = rocke_b_mul(b, c.lhalf, c.c8);
                    kl = rocke_b_add(b, v, w);
                }
                rocke_value_t* oi;
                {
                    rocke_value_t* x = ci(b, c.BK);
                    rocke_value_t* y = rocke_b_mul(b, q, x);
                    rocke_value_t* z = rocke_b_add(b, y, kl);
                    rocke_value_t* u = ci(b, c.OUT0);
                    oi = rocke_b_add(b, z, u);
                }
                rocke_value_t* idx[2] = {c.c0, oi};
                rocke_value_t* val = rocke_dconv_trunc_f32(b, c.bf16, accs[m * c.TN + tn]);
                rocke_b_smem_store_vN(b, c.lds, idx, 2, val, 8);
            }
        }
        rocke_b_sync_lds_only(b);
        {
            rocke_value_t* cond = rocke_b_cmp_eq(b, c.wave_id, c.c0);
            scf_if_enter(b, cond);
            rocke_value_t* off;
            {
                rocke_value_t* x = nhw_off(b,
                                           g.n,
                                           params->p_D_stride_n,
                                           g.oh0,
                                           params->p_D_stride_ho,
                                           g.ow0,
                                           params->p_D_stride_wo);
                off = rocke_b_add(b, x, c.k_blk);
            }
            rocke_value_t* gptr;
            {
                rocke_value_t* x = rocke_b_mul(b, off, c.c2);
                gptr = rocke_b_global_ptr_add(b, params->D, x);
            }
            rocke_value_t* laddr;
            {
                rocke_value_t* x = ci(b, c.OUT0 * 2);
                laddr = rocke_b_add(b, c.lds_addr, x);
            }
            rocke_value_t *d0, *d1, *d2;
            {
                rocke_value_t* x = rocke_b_sub(b, c.c_K, c.k_blk);
                rocke_value_t* y = ci(b, c.BK);
                rocke_value_t* z = rocke_b_smin(b, x, y);
                d0 = rocke_b_smax(b, z, c.c0);
            }
            {
                rocke_value_t* x = rocke_b_sub(b, c.c_Wo, g.ow0);
                d1 = rocke_b_smax(b, x, c.c0);
            }
            {
                rocke_value_t* x = rocke_b_sub(b, c.c_Ho, g.oh0);
                d2 = rocke_b_smax(b, x, c.c0);
            }
            rocke_value_t* tile2 = ci(b, c.TOH);
            rocke_value_t* d[5];
            rocke_fwd_tdm_descriptor_3d(b,
                                        gptr,
                                        laddr,
                                        d0,
                                        d1,
                                        d2,
                                        params->p_D_stride_wo,
                                        params->p_D_stride_ho,
                                        c.BK,
                                        c.TOW,
                                        tile2,
                                        d);
            rocke_b_tensor_store_from_lds(b, d[0], d[1], d[2], d[3], d[4], 0);
            rocke_b_region_leave(b);
        }
        return;
    }
    /* 8 consecutive output channels per lane, 16 B stores. */
    for(int tn = 0; tn < c.TN; ++tn)
    {
        rocke_value_t* oh = rocke_b_add(b, g.oh0, c.lane_ty[tn]);
        rocke_value_t* ow = rocke_b_add(b, g.ow0, c.lane_tx[tn]);
        rocke_value_t* px_ok;
        {
            rocke_value_t* x = rocke_b_cmp_lt(b, oh, c.c_Ho);
            rocke_value_t* y = rocke_b_cmp_lt(b, ow, c.c_Wo);
            px_ok = rocke_b_land(b, x, y);
        }
        rocke_value_t* px_off = nhw_off(
            b, g.n, params->p_D_stride_n, oh, params->p_D_stride_ho, ow, params->p_D_stride_wo);
        for(int m = 0; m < c.TM; ++m)
        {
            rocke_value_t* k;
            {
                rocke_value_t* x = ci(b, c.TM);
                rocke_value_t* y = rocke_b_mul(b, c.wave_k, x);
                rocke_value_t* z = ci(b, m);
                rocke_value_t* u = rocke_b_add(b, y, z);
                rocke_value_t* v = rocke_b_mul(b, u, c.c16);
                rocke_value_t* w = rocke_b_mul(b, c.lhalf, c.c8);
                rocke_value_t* s = rocke_b_add(b, v, w);
                k = rocke_b_add(b, c.k_blk, s);
            }
            rocke_value_t* cond;
            {
                rocke_value_t* x = rocke_b_cmp_lt(b, k, c.c_K);
                cond = rocke_b_land(b, px_ok, x);
            }
            scf_if_enter(b, cond);
            {
                rocke_value_t* idx = rocke_b_add(b, px_off, k);
                rocke_value_t* val = rocke_dconv_trunc_f32(b, c.bf16, accs[m * c.TN + tn]);
                rocke_b_global_store_vN(b, params->D, idx, val, 8, 16);
            }
            rocke_b_region_leave(b);
        }
    }
}

/* ===================================================================== *
 *  build_fwd_smallc_wmma without TDM (gfx12 RDNA): _build_fwd_smallc_rdna
 *  and _smallc_rdna_tap_major
 * ===================================================================== */

/* The values both register-staged small C bodies share. */
struct scr_ctx
{
    rocke_ir_builder_t* b;
    const rocke_fwd_smallc_wmma_spec_t* spec;
    const rocke_dconv_params_t* params;
    const rocke_type_t* io_type;
    const char* wmma_op;
    /* rdna_wmma_atom(...).frag: 8 (gfx12, atom.split_k) or 16 (gfx11). */
    int frag;
    rocke_value_t *lds, *x_rsrc, *y_rsrc, *tid, *lhalf, *l16, *wave_k, *wave_p;
    rocke_value_t *n_ht, *n_wt, *n_tiles, *k_blk;
};

struct scr_geom
{
    rocke_value_t *n, *oh0, *ow0, *h_start, *w_start;
};

/* _tile_geom(tile) of both register-staged bodies. */
scr_geom scr_tile_geom(rocke_ir_builder_t* b,
                       rocke_value_t* tile,
                       rocke_value_t* n_ht,
                       rocke_value_t* n_wt,
                       int TOH,
                       int TOW,
                       int S,
                       int PAD)
{
    scr_geom g;
    rocke_value_t* tw = rocke_b_mod(b, tile, n_wt);
    rocke_value_t* rest = rocke_b_div(b, tile, n_wt);
    rocke_value_t* th = rocke_b_mod(b, rest, n_ht);
    g.oh0 = rocke_b_mul(b, th, ci(b, TOH));
    g.ow0 = rocke_b_mul(b, tw, ci(b, TOW));
    g.n = rocke_b_div(b, rest, n_ht);
    {
        rocke_value_t* x = rocke_b_mul(b, g.oh0, ci(b, S));
        g.h_start = rocke_b_sub(b, x, ci(b, PAD));
    }
    {
        rocke_value_t* x = rocke_b_mul(b, g.ow0, ci(b, S));
        g.w_start = rocke_b_sub(b, x, ci(b, PAD));
    }
    return g;
}

/* The lane pixels (ty, tx) of each pixel tile and the LDS element offset of
 * tap (0, 0) of each. */
void scr_lane_px(rocke_ir_builder_t* b,
                 rocke_value_t* wave_p,
                 rocke_value_t* l16,
                 rocke_value_t* c16,
                 int TN,
                 int TOW,
                 int S,
                 int WP,
                 int C,
                 std::vector<rocke_value_t*>& lane_ty,
                 std::vector<rocke_value_t*>& lane_tx,
                 std::vector<rocke_value_t*>& lane_off)
{
    for(int tn = 0; tn < TN; ++tn)
    {
        rocke_value_t* q = tile_lane(b, wave_p, TN, tn, c16, l16);
        lane_ty.push_back(rocke_b_div(b, q, ci(b, TOW)));
        lane_tx.push_back(rocke_b_mod(b, q, ci(b, TOW)));
    }
    for(int tn = 0; tn < TN; ++tn)
    {
        rocke_value_t* x = rocke_b_mul(b, lane_ty[tn], ci(b, S));
        rocke_value_t* y = rocke_b_mul(b, x, ci(b, WP));
        rocke_value_t* z = rocke_b_mul(b, lane_tx[tn], ci(b, (int64_t)S * C));
        lane_off.push_back(rocke_b_add(b, y, z));
    }
}

/* The epilogue of both bodies: each lane stores its 8 output channels. */
void scr_epilogue(scr_ctx& r,
                  const scr_geom& g,
                  const std::vector<rocke_value_t*>& lane_ty,
                  const std::vector<rocke_value_t*>& lane_tx,
                  const std::vector<rocke_value_t*>& accs,
                  rocke_value_t* c0,
                  rocke_value_t* c2,
                  rocke_value_t* c8,
                  rocke_value_t* c16,
                  rocke_value_t* oob)
{
    rocke_ir_builder_t* b = r.b;
    const rocke_dconv_params_t* params = r.params;
    const int TM = r.spec->tiles_k, TN = r.spec->tiles_p;
    for(int tn = 0; tn < TN; ++tn)
    {
        rocke_value_t* oh = rocke_b_add(b, g.oh0, lane_ty[tn]);
        rocke_value_t* ow = rocke_b_add(b, g.ow0, lane_tx[tn]);
        rocke_value_t* px_ok;
        {
            rocke_value_t* x = rocke_b_cmp_lt(b, oh, params->p_Ho);
            rocke_value_t* y = rocke_b_cmp_lt(b, ow, params->p_Wo);
            px_ok = rocke_b_land(b, x, y);
        }
        rocke_value_t* px_off = nhw_off(
            b, g.n, params->p_D_stride_n, oh, params->p_D_stride_ho, ow, params->p_D_stride_wo);
        for(int m = 0; m < TM; ++m)
        {
            rocke_value_t* k0;
            {
                rocke_value_t* x = rocke_b_mul(b, r.wave_k, ci(b, TM));
                rocke_value_t* y = rocke_b_add(b, x, ci(b, m));
                rocke_value_t* z = rocke_b_mul(b, y, c16);
                k0 = rocke_b_add(b, r.k_blk, z);
            }
            rocke_value_t* val = rocke_b_vec_cast_f32_to(b, accs[m * TN + tn], r.io_type);
            if(r.frag == 8)
            {
                /* Lane half h holds output channels 8h .. 8h + 7. */
                rocke_value_t* k;
                {
                    rocke_value_t* x = rocke_b_mul(b, r.lhalf, c8);
                    k = rocke_b_add(b, k0, x);
                }
                rocke_value_t* ok;
                {
                    rocke_value_t* x = rocke_b_cmp_lt(b, k, params->p_total_k);
                    ok = rocke_b_land(b, px_ok, x);
                }
                rocke_value_t* voff;
                {
                    rocke_value_t* x = rocke_b_add(b, px_off, k);
                    rocke_value_t* y = rocke_b_mul(b, x, c2);
                    voff = rocke_b_select(b, ok, y, oob);
                }
                rocke_b_buffer_store_vN(b, r.y_rsrc, voff, c0, val);
                continue;
            }
            for(int e = 0; e < 8; ++e) /* gfx11: channel 2 * e + lane half */
            {
                rocke_value_t* k;
                {
                    rocke_value_t* x = ci(b, 2 * e);
                    rocke_value_t* y = rocke_b_add(b, x, r.lhalf);
                    k = rocke_b_add(b, k0, y);
                }
                rocke_value_t* ok;
                {
                    rocke_value_t* x = rocke_b_cmp_lt(b, k, params->p_total_k);
                    ok = rocke_b_land(b, px_ok, x);
                }
                rocke_value_t* voff;
                {
                    rocke_value_t* x = rocke_b_add(b, px_off, k);
                    rocke_value_t* y = rocke_b_mul(b, x, c2);
                    voff = rocke_b_select(b, ok, y, oob);
                }
                rocke_value_t* one;
                {
                    rocke_value_t* x = rocke_b_vec_extract(b, val, e);
                    one = rocke_b_vec_pack(b, &x, 1, r.io_type);
                }
                rocke_b_buffer_store_vN(b, r.y_rsrc, voff, c0, one);
            }
        }
    }
}

/* The block's tile walk of both bodies: stage(tile, buf) / compute(tile,
 * buf), the window buffer alternating over an unrolled walk. */
void scr_walk(rocke_ir_builder_t* b,
              const rocke_fwd_smallc_wmma_spec_t* spec,
              rocke_value_t* n_tiles,
              rocke_value_t* c1,
              const std::function<void(rocke_value_t*, int)>& stage,
              const std::function<void(rocke_value_t*, int)>& compute)
{
    const int T = spec->tiles_per_block;
    const int NB = sc_nbuf(spec);
    rocke_value_t* first;
    {
        rocke_value_t* x = spec->k_fast ? rocke_b_block_id_y(b) : rocke_b_block_id_x(b);
        first = rocke_b_mul(b, x, ci(b, T));
    }
    if(T == 1)
    {
        stage(first, 0);
        rocke_b_sync_lds_only(b);
        compute(first, 0);
        return;
    }
    {
        rocke_value_t* cond = rocke_b_cmp_lt(b, first, n_tiles);
        scf_if_enter(b, cond);
        stage(first, 0);
        rocke_b_region_leave(b);
    }
    for(int t = 0; t < T; ++t)
    {
        rocke_value_t* tile = rocke_b_add(b, first, ci(b, t));
        rocke_b_sync_lds_only(b);
        if(t + 1 < T)
        {
            rocke_value_t* nxt = rocke_b_add(b, tile, c1);
            rocke_value_t* cond = rocke_b_cmp_lt(b, nxt, n_tiles);
            scf_if_enter(b, cond);
            stage(nxt, (t + 1) % NB);
            rocke_b_region_leave(b);
        }
        rocke_value_t* cond = rocke_b_cmp_lt(b, tile, n_tiles);
        scf_if_enter(b, cond);
        compute(tile, t % NB);
        rocke_b_region_leave(b);
    }
}

/* _smallc_rdna_tap_major: the C % 8 == 0 body (tap-major reduction, 16-byte
 * weight / window / LDS accesses). */
rocke_kernel_def_t* smallc_rdna_tap_major(scr_ctx& r)
{
    rocke_ir_builder_t* b = r.b;
    const rocke_fwd_smallc_wmma_spec_t* spec = r.spec;
    const rocke_dconv_params_t* params = r.params;
    const rocke_direct_conv_problem_t* p = &spec->problem;
    const int KW = p->KW, S = p->stride, PAD = p->PAD, C = p->cpg;
    const int NC = p->KH * KW * C;
    const int STEPS = sc_steps(spec);
    const int TM = spec->tiles_k, TN = spec->tiles_p;
    const int THREADS = rocke_fwd_smallc_wmma_threads_per_block(spec);
    const int TOH = spec->out_h, TOW = spec->out_w;
    const int WIN_H = sc_win_h(spec);
    const int RV = sc_win_w(spec) * C / 8; /* 8-element runs of one window row */
    const int WP = sc_row_pitch(spec);
    const long BUF = sc_buf_elems(spec);
    /* 8-slot runs a lane reads per step: gfx12 one (its lane half's), gfx11
     * both (the lane halves repeat each other). */
    const bool split_k = r.frag == 8;
    const int RUNS = split_k ? 1 : 2;

    rocke_value_t* c0 = ci(b, 0);
    rocke_value_t* c1 = ci(b, 1);
    rocke_value_t* c2 = ci(b, 2);
    rocke_value_t* c8 = ci(b, 8);
    rocke_value_t* c16 = ci(b, 16);
    rocke_value_t* c_K = params->p_total_k;
    rocke_value_t* c_H = params->p_Hi;
    rocke_value_t* c_C = ci(b, C);
    rocke_value_t* oob = ci(b, ROCKE_RDNA_OOB_VOFF);
    rocke_value_t* w_rsrc = rocke_b_buffer_rsrc(b, params->Bp, params->B_bytes);
    rocke_value_t* hi_half = rocke_b_cmp_eq(b, r.lhalf, c1);

    /* _j(t, q, half): first reduction slot of run q of step t (gfx12: of lane
     * half `half`, one run each), or -1 past the reduction. */
    auto jslot = [&](int t, int q, int half) -> int {
        const int j = t * 16 + (split_k ? half * 8 : q * 8);
        return j < NC ? j : -1;
    };

    /* ---- weights: one fragment per (m tile, step), resident. */
    std::vector<std::vector<rocke_value_t*>> a_frags;
    for(int m = 0; m < TM; ++m)
    {
        rocke_value_t* k;
        {
            rocke_value_t* x = tile_lane(b, r.wave_k, TM, m, c16, r.l16);
            k = rocke_b_add(b, r.k_blk, x);
        }
        rocke_value_t* k_ok = rocke_b_cmp_lt(b, k, c_K);
        rocke_value_t* k_row = rocke_b_mul(b, k, ci(b, NC));
        std::vector<rocke_value_t*> per_step;
        for(int t = 0; t < STEPS; ++t)
        {
            std::vector<rocke_value_t*> parts;
            for(int q = 0; q < RUNS; ++q)
            {
                rocke_value_t* j;
                rocke_value_t* ok = k_ok;
                if(split_k)
                {
                    rocke_value_t* x = ci(b, t * 16);
                    rocke_value_t* y = rocke_b_mul(b, r.lhalf, c8);
                    j = rocke_b_add(b, x, y);
                    if(jslot(t, q, 1) < 0) /* the upper half is past the reduction */
                    {
                        rocke_value_t* z = rocke_b_cmp_eq(b, r.lhalf, c0);
                        ok = rocke_b_land(b, k_ok, z);
                    }
                }
                else
                {
                    if(jslot(t, q, 0) < 0) /* past the reduction: zero weights */
                    {
                        parts.push_back(rocke_b_zero_vec(b, r.io_type, 8));
                        continue;
                    }
                    j = ci(b, jslot(t, q, 0));
                }
                rocke_value_t* voff;
                {
                    rocke_value_t* x = rocke_b_add(b, k_row, j);
                    rocke_value_t* y = rocke_b_mul(b, x, c2);
                    voff = rocke_b_select(b, ok, y, oob);
                }
                parts.push_back(rocke_b_buffer_load_vN(b, w_rsrc, voff, c0, r.io_type, 8));
            }
            per_step.push_back(RUNS == 1 ? parts[0] : rocke_b_vec_concat(b, parts[0], parts[1]));
        }
        a_frags.push_back(per_step);
    }

    /* _tap_off(j): window element offset of reduction slot j from the lane's
     * pixel base. */
    auto tap_off = [&](int j) -> int {
        const int tap = j / C, c = j % C;
        const int rr = tap / KW, s = tap % KW;
        return rr * WP + s * C + c;
    };
    /* Per-step window offsets of a lane's runs (gfx12: picked by its lane
     * half; gfx11: both runs, a run past the reduction reading run 0's
     * cells). */
    std::vector<std::vector<rocke_value_t*>> run_off;
    for(int t = 0; t < STEPS; ++t)
    {
        std::vector<rocke_value_t*> offs;
        for(int q = 0; q < RUNS; ++q)
        {
            if(split_k)
            {
                const int lo = tap_off(jslot(t, q, 0));
                const int hi = jslot(t, q, 1) >= 0 ? tap_off(jslot(t, q, 1)) : lo;
                rocke_value_t* x = ci(b, hi);
                rocke_value_t* y = ci(b, lo);
                offs.push_back(rocke_b_select(b, hi_half, x, y));
            }
            else
            {
                const int j = jslot(t, q, 0);
                offs.push_back(ci(b, tap_off(j >= 0 ? j : jslot(t, 0, 0))));
            }
        }
        run_off.push_back(offs);
    }

    /* ---- per-lane pixel geometry (tile independent). */
    std::vector<rocke_value_t*> lane_ty, lane_tx, lane_off;
    scr_lane_px(b, r.wave_p, r.l16, c16, TN, TOW, S, WP, C, lane_ty, lane_tx, lane_off);

    const int total = WIN_H * RV;
    rocke_value_t* row_elems = rocke_b_mul(b, params->p_Wi, c_C);

    auto stage = [&](rocke_value_t* tile, int buf) {
        scr_geom g = scr_tile_geom(b, tile, r.n_ht, r.n_wt, TOH, TOW, S, PAD);
        rocke_value_t* img = rocke_b_mul(b, g.n, params->p_A_stride_n);
        rocke_value_t* e0 = rocke_b_mul(b, g.w_start, c_C);
        std::vector<std::pair<rocke_value_t*, rocke_value_t*>> vals;
        auto flush = [&]() {
            for(const auto& lv : vals)
            {
                rocke_value_t* idx[2] = {c0, lv.first};
                rocke_b_smem_store_vN(b, r.lds, idx, 2, lv.second, 8);
            }
            vals.clear();
        };
        for(int j = 0; j < total; j += THREADS)
        {
            rocke_value_t* v = rocke_b_add(b, r.tid, ci(b, j));
            if(j + THREADS > total)
                v = rocke_b_smin(b, v, ci(b, total - 1)); /* repeats the last run */
            rocke_value_t* row = rocke_b_div(b, v, ci(b, RV));
            rocke_value_t* e;
            {
                rocke_value_t* x = rocke_b_mod(b, v, ci(b, RV));
                e = rocke_b_mul(b, x, c8);
            }
            rocke_value_t* h = rocke_b_add(b, g.h_start, row);
            rocke_value_t* we = rocke_b_add(b, e0, e);
            rocke_value_t* ok;
            {
                rocke_value_t* p1 = rocke_b_cmp_ge(b, h, c0);
                rocke_value_t* p2 = rocke_b_cmp_lt(b, h, c_H);
                rocke_value_t* x = rocke_b_land(b, p1, p2);
                rocke_value_t* p3 = rocke_b_cmp_ge(b, we, c0);
                rocke_value_t* p4 = rocke_b_cmp_lt(b, we, row_elems);
                rocke_value_t* y = rocke_b_land(b, p3, p4);
                ok = rocke_b_land(b, x, y);
            }
            rocke_value_t* off;
            {
                rocke_value_t* x = rocke_b_mul(b, h, params->p_A_stride_hi);
                rocke_value_t* y = rocke_b_add(b, x, we);
                off = rocke_b_add(b, img, y);
            }
            rocke_value_t* xv;
            {
                rocke_value_t* x = rocke_b_mul(b, off, c2);
                rocke_value_t* vo = rocke_b_select(b, ok, x, oob);
                xv = rocke_b_buffer_load_vN(b, r.x_rsrc, vo, c0, r.io_type, 8);
            }
            rocke_value_t* loff;
            {
                rocke_value_t* x = rocke_b_mul(b, row, ci(b, WP));
                rocke_value_t* y = rocke_b_add(b, e, ci(b, buf * BUF));
                loff = rocke_b_add(b, x, y);
            }
            vals.push_back({loff, xv});
            if((int)vals.size() == FSW_SMALLC_RDNA_VEC_LOAD_BATCH)
                flush();
        }
        flush();
    };

    auto compute = [&](rocke_value_t* tile, int buf) {
        scr_geom g = scr_tile_geom(b, tile, r.n_ht, r.n_wt, TOH, TOW, S, PAD);
        std::vector<rocke_value_t*> accs;
        for(int i = 0; i < TM * TN; ++i)
            accs.push_back(rocke_b_zero_vec_f32(b, 8));
        for(int tn = 0; tn < TN; ++tn)
        {
            rocke_value_t* lb = rocke_b_add(b, lane_off[tn], ci(b, buf * BUF));
            for(int t = 0; t < STEPS; ++t)
            {
                std::vector<rocke_value_t*> parts;
                for(rocke_value_t* o : run_off[t])
                {
                    rocke_value_t* a = rocke_b_add(b, lb, o);
                    rocke_value_t* idx[2] = {c0, a};
                    parts.push_back(rocke_b_smem_load_vN(b, r.lds, idx, 2, r.io_type, 8));
                }
                rocke_value_t* bf
                    = RUNS == 1 ? parts[0] : rocke_b_vec_concat(b, parts[0], parts[1]);
                for(int m = 0; m < TM; ++m)
                {
                    const int i = m * TN + tn;
                    accs[i] = rocke_b_mma(b, r.wmma_op, a_frags[m][t], bf, accs[i], NULL, 0);
                }
            }
        }
        scr_epilogue(r, g, lane_ty, lane_tx, accs, c0, c2, c8, c16, oob);
    };

    scr_walk(b, spec, r.n_tiles, c1, stage, compute);
    if(!rocke_ir_builder_ok(b))
        return NULL;
    return b->kernel;
}

/* _build_fwd_smallc_rdna: build_fwd_smallc_wmma without TDM (gfx12 RDNA).
 * The reduction layout is gfx1250's, issued as two 16x16x16 WMMAs per step
 * over slots 0..7 and 8..15; the window is staged element by element with
 * buffer loads (a masked lane reads past the tensor and gets 0) and each lane
 * stores its own output runs. C a multiple of 8 takes the tap-major body. */
rocke_kernel_def_t* build_smallc_rdna(rocke_ir_builder_t* b,
                                      const rocke_fwd_smallc_wmma_spec_t* spec,
                                      const char* arch)
{
    const rocke_direct_conv_problem_t* p = &spec->problem;
    const int KH = p->KH, KW = p->KW, S = p->stride, PAD = p->PAD, C = p->cpg;
    const int NC = KH * KW * C;
    const int RUN = KW * C; /* window elements of one filter row */
    const int E0 = sc_run(spec);
    const int STEPS = sc_steps(spec);
    rocke_dconv_params_t params;
    scr_ctx r;
    r.b = b;
    r.spec = spec;
    r.params = &params;
    r.io_type = rocke_b_io_ir_type(b, rocke_direct_conv_problem_dtype(p));
    if(r.io_type == NULL)
        return NULL;
    r.wmma_op = rocke_rdna_wmma_op_id(
        b, rocke_direct_conv_problem_dtype(p), arch, "build_fwd_smallc_wmma");
    if(r.wmma_op == NULL)
        return NULL;
    r.frag = rocke_rdna_wmma_frag(rocke_archtarget_from_gfx(arch));
    const bool split_k = r.frag == 8;

    const int WAVE = spec->wave_size;
    const int WK = spec->waves_k;
    const int TM = spec->tiles_k, TN = spec->tiles_p;
    const int THREADS = rocke_fwd_smallc_wmma_threads_per_block(spec);
    const int BK = rocke_fwd_smallc_wmma_block_k(spec);
    const int TOH = spec->out_h, TOW = spec->out_w;
    const int WIN_H = sc_win_h(spec);
    const int RUNW = sc_win_w(spec) * C; /* window elements of one input row */
    const int WP = sc_row_pitch(spec);
    const long BUF = sc_buf_elems(spec);

    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", THREADS);
    if(spec->sched != NULL && spec->sched[0] != '\0')
        rocke_attr_set_str(b, &b->kernel->attrs, "scheduler_strategy", spec->sched);
    rocke_dconv_emit_params(b, &params, "fwd", r.io_type);
    if(!rocke_ir_builder_ok(b))
        return NULL;

    rocke_value_t* c0 = ci(b, 0);
    rocke_value_t* c1 = ci(b, 1);
    rocke_value_t* c2 = ci(b, 2);
    rocke_value_t* c8 = ci(b, 8);
    rocke_value_t* c16 = ci(b, 16);
    rocke_value_t* c_N = params.p_N;
    rocke_value_t* c_K = params.p_total_k;
    rocke_value_t* c_H = params.p_Hi;
    rocke_value_t* c_W = params.p_Wi;
    rocke_value_t* c_C = ci(b, C);
    rocke_value_t* oob = ci(b, ROCKE_RDNA_OOB_VOFF);
    r.x_rsrc = rocke_b_buffer_rsrc(b, params.A, params.A_bytes);
    r.y_rsrc = rocke_b_buffer_rsrc(b, params.D, params.D_bytes);

    r.tid = rocke_b_thread_id_x(b);
    rocke_value_t *wave_id, *lane;
    {
        rocke_value_t* c_wave = ci(b, WAVE);
        wave_id = rocke_b_div(b, r.tid, c_wave);
        lane = rocke_b_mod(b, r.tid, c_wave);
    }
    r.l16 = rocke_b_mod(b, lane, c16);
    r.lhalf = rocke_b_div(b, lane, c16);
    r.wave_k = rocke_b_mod(b, wave_id, ci(b, WK));
    r.wave_p = rocke_b_div(b, wave_id, ci(b, WK));

    r.n_ht = n_tiles_of(b, params.p_Ho, TOH);
    r.n_wt = n_tiles_of(b, params.p_Wo, TOW);
    {
        rocke_value_t* x = rocke_b_mul(b, c_N, r.n_ht);
        r.n_tiles = rocke_b_mul(b, x, r.n_wt);
    }
    {
        rocke_value_t* x = spec->k_fast ? rocke_b_block_id_x(b) : rocke_b_block_id_y(b);
        r.k_blk = rocke_b_mul(b, x, ci(b, BK));
    }

    {
        int shape[2] = {1, (int)(rocke_fwd_smallc_wmma_lds_bytes(spec) / 2)};
        r.lds = rocke_b_smem_alloc(b, r.io_type, shape, 2, "sc_lds");
    }

    if(sc_tap_major(spec))
        return smallc_rdna_tap_major(r);

    /* The two WMMAs of a step (pieces): gfx12 takes reduction slots 0..7 and
     * 8..15, each lane half shifted by its own h * E0 window elements; gfx11
     * takes all 16 slots twice, every lane at shift 0 then E0 (a fixed h).
     * _slot(t, i): (filter row, window element) of reduction slot i of step t,
     * or none when no lane half holds a real tap there. */
    auto piece_lo = [&](int pi) { return split_k ? pi * 8 : 0; };
    auto piece_hi = [&](int pi) { return split_k ? pi * 8 + 8 : 16; };
    auto slot = [&](int t, int i, int* rr, int* e) -> bool {
        const int g = t * 16 + i;
        if(g >= KH * E0)
            return false;
        *rr = g / E0;
        *e = g % E0;
        return *e < RUN;
    };

    /* ---- weights: A fragments of every (m tile, step, piece), resident. */
    rocke_value_t* zero_e;
    {
        rocke_value_t* z = rocke_b_zero_vec(b, r.io_type, 2);
        zero_e = rocke_b_vec_extract(b, z, 0);
    }
    std::vector<std::vector<std::vector<rocke_value_t*>>> a_frags;
    for(int m = 0; m < TM; ++m)
    {
        rocke_value_t* k;
        {
            rocke_value_t* x = tile_lane(b, r.wave_k, TM, m, c16, r.l16);
            k = rocke_b_add(b, r.k_blk, x);
        }
        rocke_value_t* k_ok = rocke_b_cmp_lt(b, k, c_K);
        rocke_value_t* k_row = rocke_b_mul(b, k, ci(b, NC));
        std::vector<std::vector<rocke_value_t*>> per_step;
        for(int t = 0; t < STEPS; ++t)
        {
            std::vector<rocke_value_t*> frags;
            for(int pi = 0; pi < 2; ++pi)
            {
                std::vector<rocke_value_t*> elems;
                for(int i = piece_lo(pi); i < piece_hi(pi); ++i)
                {
                    int rr, e;
                    if(!slot(t, i, &rr, &e))
                    {
                        elems.push_back(zero_e);
                        continue;
                    }
                    const bool ok1 = e + E0 < RUN; /* half 1 is a real tap too */
                    rocke_value_t* j;
                    rocke_value_t* ok = k_ok;
                    if(!split_k) /* gfx11: a fixed shift pi * E0 */
                    {
                        if(pi && !ok1)
                        {
                            elems.push_back(zero_e);
                            continue;
                        }
                        j = ci(b, rr * RUN + e + pi * E0);
                    }
                    else
                    {
                        rocke_value_t* x = ci(b, rr * RUN + e);
                        rocke_value_t* y = rocke_b_mul(b, r.lhalf, ci(b, E0));
                        j = rocke_b_add(b, x, y);
                        if(!ok1)
                        {
                            rocke_value_t* z = rocke_b_cmp_eq(b, r.lhalf, c0);
                            ok = rocke_b_land(b, k_ok, z);
                        }
                    }
                    rocke_value_t* idx = rocke_b_add(b, k_row, j);
                    elems.push_back(
                        rocke_b_masked_global_load(b, params.Bp, idx, ok, zero_e, r.io_type, 2));
                }
                frags.push_back(rocke_b_vec_pack(b, elems.data(), (int)elems.size(), r.io_type));
            }
            per_step.push_back(frags);
        }
        a_frags.push_back(per_step);
    }

    /* ---- per-lane pixel geometry (tile independent). */
    std::vector<rocke_value_t*> lane_ty, lane_tx, lane_off;
    scr_lane_px(b, r.wave_p, r.l16, c16, TN, TOW, S, WP, C, lane_ty, lane_tx, lane_off);

    const int total = WIN_H * RUNW;
    rocke_value_t* row_elems = rocke_b_mul(b, c_W, c_C);

    auto stage = [&](rocke_value_t* tile, int buf) {
        scr_geom g = scr_tile_geom(b, tile, r.n_ht, r.n_wt, TOH, TOW, S, PAD);
        rocke_value_t* img = rocke_b_mul(b, g.n, params.p_A_stride_n);
        rocke_value_t* e0 = rocke_b_mul(b, g.w_start, c_C);
        std::vector<std::pair<rocke_value_t*, rocke_value_t*>> vals;
        auto flush = [&]() {
            for(const auto& lv : vals)
            {
                rocke_value_t* idx[2] = {c0, lv.first};
                rocke_b_smem_store_vN(b, r.lds, idx, 2, lv.second, 1);
            }
            vals.clear();
        };
        for(int j = 0; j < total; j += THREADS)
        {
            rocke_value_t* v = rocke_b_add(b, r.tid, ci(b, j));
            if(j + THREADS > total)
                v = rocke_b_smin(b, v, ci(b, total - 1)); /* repeats the last element */
            rocke_value_t* row = rocke_b_div(b, v, ci(b, RUNW));
            rocke_value_t* e = rocke_b_mod(b, v, ci(b, RUNW));
            rocke_value_t* h = rocke_b_add(b, g.h_start, row);
            rocke_value_t* we = rocke_b_add(b, e0, e);
            rocke_value_t* ok;
            {
                rocke_value_t* p1 = rocke_b_cmp_ge(b, h, c0);
                rocke_value_t* p2 = rocke_b_cmp_lt(b, h, c_H);
                rocke_value_t* x = rocke_b_land(b, p1, p2);
                rocke_value_t* p3 = rocke_b_cmp_ge(b, we, c0);
                rocke_value_t* p4 = rocke_b_cmp_lt(b, we, row_elems);
                rocke_value_t* y = rocke_b_land(b, p3, p4);
                ok = rocke_b_land(b, x, y);
            }
            rocke_value_t* off;
            {
                rocke_value_t* x = rocke_b_mul(b, h, params.p_A_stride_hi);
                rocke_value_t* y = rocke_b_add(b, x, we);
                off = rocke_b_add(b, img, y);
            }
            rocke_value_t* xv;
            {
                rocke_value_t* x = rocke_b_mul(b, off, c2);
                rocke_value_t* vo = rocke_b_select(b, ok, x, oob);
                xv = rocke_b_buffer_load(b, r.x_rsrc, vo, c0, r.io_type);
            }
            rocke_value_t* loff;
            {
                rocke_value_t* x = rocke_b_mul(b, row, ci(b, WP));
                rocke_value_t* y = rocke_b_add(b, e, ci(b, buf * BUF));
                loff = rocke_b_add(b, x, y);
            }
            vals.push_back({loff, xv});
            if((int)vals.size() == FSW_SMALLC_RDNA_LOAD_BATCH)
                flush();
        }
        flush();
    };

    auto compute = [&](rocke_value_t* tile, int buf) {
        scr_geom g = scr_tile_geom(b, tile, r.n_ht, r.n_wt, TOH, TOW, S, PAD);
        std::vector<rocke_value_t*> accs;
        for(int i = 0; i < TM * TN; ++i)
            accs.push_back(rocke_b_zero_vec_f32(b, 8));
        for(int tn = 0; tn < TN; ++tn)
        {
            rocke_value_t* lb = rocke_b_add(b, lane_off[tn], ci(b, buf * BUF));
            for(int t = 0; t < STEPS; ++t)
                for(int pi = 0; pi < 2; ++pi)
                {
                    rocke_value_t* lbh;
                    if(split_k)
                    {
                        rocke_value_t* x = rocke_b_mul(b, r.lhalf, ci(b, E0));
                        lbh = rocke_b_add(b, lb, x);
                    }
                    else
                    {
                        lbh = rocke_b_add(b, lb, ci(b, (int64_t)pi * E0));
                    }
                    std::vector<rocke_value_t*> elems;
                    for(int i = piece_lo(pi); i < piece_hi(pi); ++i)
                    {
                        int rr, e;
                        if(!slot(t, i, &rr, &e))
                        {
                            elems.push_back(zero_e);
                            continue;
                        }
                        rocke_value_t* a = rocke_b_add(b, lbh, ci(b, (int64_t)rr * WP + e));
                        rocke_value_t* idx[2] = {c0, a};
                        rocke_value_t* v = rocke_b_smem_load_vN(b, r.lds, idx, 2, r.io_type, 1);
                        elems.push_back(rocke_b_vec_extract(b, v, 0));
                    }
                    rocke_value_t* bf
                        = rocke_b_vec_pack(b, elems.data(), (int)elems.size(), r.io_type);
                    for(int m = 0; m < TM; ++m)
                    {
                        const int i = m * TN + tn;
                        accs[i]
                            = rocke_b_mma(b, r.wmma_op, a_frags[m][t][pi], bf, accs[i], NULL, 0);
                    }
                }
        }
        scr_epilogue(r, g, lane_ty, lane_tx, accs, c0, c2, c8, c16, oob);
    };

    scr_walk(b, spec, r.n_tiles, c1, stage, compute);
    if(!rocke_ir_builder_ok(b))
        return NULL;
    return b->kernel;
}

rocke_kernel_def_t*
    build_smallc(rocke_ir_builder_t* b, const rocke_fwd_smallc_wmma_spec_t* spec, const char* arch)
{
    char reason[512];
    sc_ctx c;
    if(!rocke_fwd_smallc_wmma_is_valid_spec(spec, arch, reason, sizeof reason))
    {
        std::string msg = std::string("invalid FwdSmallcWmmaSpec for ") + arch + ": " + reason;
        rocke_i_set_err_msg(b, ROCKE_ERR_VALUE, msg.c_str());
        return NULL;
    }
    if(!rocke_archtarget_from_gfx(arch)->memory.has_tdm)
        return build_smallc_rdna(b, spec, arch);
    const rocke_direct_conv_problem_t* p = &spec->problem;
    c.b = b;
    c.spec = spec;
    c.KH = p->KH;
    c.KW = p->KW;
    c.S = p->stride;
    c.PAD = p->PAD;
    c.C = p->cpg;
    int NC = c.KH * c.KW * c.C;
    c.RUN = c.KW * c.C;
    c.E0 = sc_run(spec);
    c.STEPS = sc_steps(spec);
    c.bf16 = rocke_direct_conv_problem_is_bf16(p);
    c.io_type = rocke_b_io_ir_type(b, rocke_direct_conv_problem_dtype(p));
    if(c.io_type == NULL)
        return NULL;
    c.wmma_op = rocke_wmma_fwd_op_id(
        b, rocke_direct_conv_problem_dtype(p), arch, "build_fwd_smallc_wmma");
    if(c.wmma_op == NULL)
        return NULL;
    int WAVE = spec->wave_size;
    c.WK = spec->waves_k;
    c.TM = spec->tiles_k;
    c.TN = spec->tiles_p;
    c.THREADS = rocke_fwd_smallc_wmma_threads_per_block(spec);
    c.BK = rocke_fwd_smallc_wmma_block_k(spec);
    c.TOH = spec->out_h;
    c.TOW = spec->out_w;
    c.WIN_H = sc_win_h(spec);
    c.WP = sc_row_pitch(spec);
    c.BUF = sc_buf_elems(spec);
    c.NB = sc_nbuf(spec);
    c.T = spec->tiles_per_block;
    c.OUT0 = (long)c.NB * c.BUF;

    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", c.THREADS);
    if(spec->sched != NULL)
        rocke_attr_set_str(b, &b->kernel->attrs, "scheduler_strategy", spec->sched);
    rocke_dconv_emit_params(b, &c.params, "fwd", c.io_type);
    const rocke_dconv_params_t* params = &c.params;

    c.c0 = ci(b, 0);
    c.c1 = ci(b, 1);
    c.c2 = ci(b, 2);
    c.c8 = ci(b, 8);
    c.c16 = ci(b, 16);
    c.c_N = params->p_N;
    c.c_K = params->p_total_k;
    c.c_H = params->p_Hi;
    c.c_W = params->p_Wi;
    c.c_Ho = params->p_Ho;
    c.c_Wo = params->p_Wo;
    c.c_C = ci(b, c.C);

    c.tid = rocke_b_thread_id_x(b);
    {
        rocke_value_t* c_wave = ci(b, WAVE);
        c.wave_id = rocke_b_div(b, c.tid, c_wave);
        c.lane = rocke_b_mod(b, c.tid, c_wave);
    }
    c.l16 = rocke_b_mod(b, c.lane, c.c16);
    c.lhalf = rocke_b_div(b, c.lane, c.c16);
    {
        rocke_value_t* x = ci(b, c.WK);
        c.wave_k = rocke_b_mod(b, c.wave_id, x);
        rocke_value_t* y = ci(b, c.WK);
        c.wave_p = rocke_b_div(b, c.wave_id, y);
    }

    c.n_ht = n_tiles_of(b, c.c_Ho, c.TOH);
    c.n_wt = n_tiles_of(b, c.c_Wo, c.TOW);
    {
        rocke_value_t* x = rocke_b_mul(b, c.c_N, c.n_ht);
        c.n_tiles = rocke_b_mul(b, x, c.n_wt);
    }
    {
        rocke_value_t* by = rocke_b_block_id_y(b);
        rocke_value_t* x = ci(b, c.BK);
        c.k_blk = rocke_b_mul(b, by, x);
    }

    {
        int shape[2] = {1, (int)(rocke_fwd_smallc_wmma_lds_bytes(spec) / 2)};
        c.lds = rocke_b_smem_alloc(b, c.io_type, shape, 2, "sc_lds");
    }
    {
        rocke_value_t* a = rocke_b_smem_addr_of(b, c.lds);
        c.lds_addr = rocke_b_trunc(b, a, rocke_i32());
    }

    /* ---- weights: A fragments of every (m tile, step), resident. */
    {
        rocke_value_t* z2 = rocke_b_zero_vec(b, c.io_type, 2);
        c.zero_e = rocke_b_vec_extract(b, z2, 0);
    }
    c.a_frags.assign(c.TM, std::vector<rocke_value_t*>());
    for(int m = 0; m < c.TM; ++m)
    {
        rocke_value_t* k;
        {
            rocke_value_t* inner = tile_lane(b, c.wave_k, c.TM, m, c.c16, c.l16);
            k = rocke_b_add(b, c.k_blk, inner);
        }
        rocke_value_t* k_ok = rocke_b_cmp_lt(b, k, c.c_K);
        rocke_value_t* k_row;
        {
            rocke_value_t* x = ci(b, NC);
            k_row = rocke_b_mul(b, k, x);
        }
        for(int t = 0; t < c.STEPS; ++t)
        {
            rocke_value_t* elems[16];
            for(int i = 0; i < 16; ++i)
            {
                int gg = t * 16 + i;
                if(gg >= c.KH * c.E0)
                {
                    elems[i] = c.zero_e;
                    continue;
                }
                int r = gg / c.E0;
                int e = gg % c.E0;
                bool ok0 = e < c.RUN;
                bool ok1 = e + c.E0 < c.RUN;
                if(!ok0 && !ok1)
                {
                    elems[i] = c.zero_e;
                    continue;
                }
                rocke_value_t* j;
                {
                    rocke_value_t* x = ci(b, (int64_t)r * c.RUN + e);
                    rocke_value_t* y = ci(b, c.E0);
                    rocke_value_t* z = rocke_b_mul(b, c.lhalf, y);
                    j = rocke_b_add(b, x, z);
                }
                rocke_value_t* ok = k_ok;
                if(!ok1)
                {
                    rocke_value_t* x = rocke_b_cmp_eq(b, c.lhalf, c.c0);
                    ok = rocke_b_land(b, ok, x);
                }
                rocke_value_t* idx = rocke_b_add(b, k_row, j);
                elems[i]
                    = rocke_b_masked_global_load(b, params->Bp, idx, ok, c.zero_e, c.io_type, 2);
            }
            c.a_frags[m].push_back(rocke_b_vec_pack(b, elems, 16, c.io_type));
        }
    }

    /* ---- per-lane pixel geometry (tile independent). */
    c.lane_ty.assign(c.TN, NULL);
    c.lane_tx.assign(c.TN, NULL);
    for(int tn = 0; tn < c.TN; ++tn)
    {
        rocke_value_t* q = tile_lane(b, c.wave_p, c.TN, tn, c.c16, c.l16);
        rocke_value_t* x = ci(b, c.TOW);
        c.lane_ty[tn] = rocke_b_div(b, q, x);
        rocke_value_t* y = ci(b, c.TOW);
        c.lane_tx[tn] = rocke_b_mod(b, q, y);
    }
    c.lane_off.assign(c.TN, NULL);
    for(int tn = 0; tn < c.TN; ++tn)
    {
        rocke_value_t* x = ci(b, c.S);
        rocke_value_t* y = rocke_b_mul(b, c.lane_ty[tn], x);
        rocke_value_t* z = ci(b, c.WP);
        rocke_value_t* u = rocke_b_mul(b, y, z);
        rocke_value_t* v = ci(b, (int64_t)c.S * c.C);
        rocke_value_t* w = rocke_b_mul(b, c.lane_tx[tn], v);
        rocke_value_t* s = rocke_b_add(b, u, w);
        rocke_value_t* e0 = ci(b, c.E0);
        rocke_value_t* h = rocke_b_mul(b, c.lhalf, e0);
        c.lane_off[tn] = rocke_b_add(b, s, h);
    }

    rocke_value_t* first;
    {
        rocke_value_t* bx = rocke_b_block_id_x(b);
        rocke_value_t* x = ci(b, c.T);
        first = rocke_b_mul(b, bx, x);
    }
    if(c.T == 1)
    {
        sc_stage(c, first, 0);
        rocke_b_s_wait_tensorcnt(b, 0);
        rocke_b_sync_lds_only(b);
        sc_compute(c, first, 0);
        if(spec->tdm_store)
        {
            rocke_value_t* cond = rocke_b_cmp_eq(b, c.wave_id, c.c0);
            scf_if_enter(b, cond);
            rocke_b_s_wait_tensorcnt(b, 0);
            rocke_b_region_leave(b);
        }
        if(!rocke_ir_builder_ok(b))
            return NULL;
        return b->kernel;
    }

    {
        rocke_value_t* cond = rocke_b_cmp_lt(b, first, c.n_tiles);
        scf_if_enter(b, cond);
        sc_stage(c, first, 0);
        rocke_b_region_leave(b);
    }
    for(int t = 0; t < c.T; ++t)
    {
        rocke_value_t* tile;
        {
            rocke_value_t* x = ci(b, t);
            tile = rocke_b_add(b, first, x);
        }
        rocke_b_s_wait_tensorcnt(b, 0);
        rocke_b_sync_lds_only(b);
        if(t + 1 < c.T)
        {
            rocke_value_t* nxt = rocke_b_add(b, tile, c.c1);
            rocke_value_t* cond = rocke_b_cmp_lt(b, nxt, c.n_tiles);
            scf_if_enter(b, cond);
            sc_stage(c, nxt, (t + 1) % c.NB);
            rocke_b_region_leave(b);
        }
        {
            rocke_value_t* cond = rocke_b_cmp_lt(b, tile, c.n_tiles);
            scf_if_enter(b, cond);
            sc_compute(c, tile, t % c.NB);
            rocke_b_region_leave(b);
        }
    }
    if(spec->tdm_store)
    {
        rocke_value_t* cond = rocke_b_cmp_eq(b, c.wave_id, c.c0);
        scf_if_enter(b, cond);
        rocke_b_s_wait_tensorcnt(b, 0);
        rocke_b_region_leave(b);
    }
    if(!rocke_ir_builder_ok(b))
        return NULL;
    return b->kernel;
}

/* ===================================================================== *
 *  build_fwd_smallk_wmma
 * ===================================================================== */

struct sk_ctx
{
    rocke_ir_builder_t* b;
    const rocke_fwd_smallk_wmma_spec_t* spec;
    rocke_dconv_params_t params;
    const rocke_type_t* io_type;
    const char* wmma_op;

    int K, RS, TM, TN, DW, CK, NS, XP, WPITCH;
    long XE, WEI;

    rocke_value_t *c0, *c1, *c2, *c8, *c16, *c_C, *c_CK, *n_chunks;
    rocke_value_t *wave_id, *lds, *lds_addr, *wei_addr;
    rocke_value_t *x_base, *z_elems, *x_w_ext, *x_h_ext, *x_tile2, *c_RSC;
    std::vector<rocke_value_t*> px_off, wei_off;
};

void sk_issue(sk_ctx& c, rocke_value_t* chunk)
{
    rocke_ir_builder_t* b = c.b;
    const rocke_dconv_params_t* params = &c.params;
    rocke_value_t* stage;
    {
        rocke_value_t* x = ci(b, c.NS);
        stage = rocke_b_mod(b, chunk, x);
    }
    rocke_value_t* cc0 = rocke_b_mul(b, chunk, c.c_CK);
    rocke_value_t* c_ext;
    {
        rocke_value_t* x = rocke_b_sub(b, c.c_C, cc0);
        rocke_value_t* y = rocke_b_smin(b, x, c.c_CK);
        c_ext = rocke_b_smax(b, y, c.c0);
    }
    {
        rocke_value_t* cond = rocke_b_cmp_eq(b, c.wave_id, c.c0);
        scf_if_enter(b, cond);
        rocke_value_t* src;
        {
            rocke_value_t* x = rocke_b_add(b, c.x_base, cc0);
            rocke_value_t* y = rocke_b_mul(b, x, c.c2);
            src = rocke_b_global_ptr_add(b, params->A, y);
        }
        rocke_value_t* dst;
        {
            rocke_value_t* x = ci(b, c.XE);
            rocke_value_t* y = rocke_b_mul(b, stage, x);
            rocke_value_t* z = rocke_b_add(b, y, c.z_elems);
            rocke_value_t* u = rocke_b_mul(b, z, c.c2);
            dst = rocke_b_add(b, c.lds_addr, u);
        }
        rocke_value_t* d[5];
        rocke_fwd_tdm_descriptor_3d(b,
                                    src,
                                    dst,
                                    c_ext,
                                    c.x_w_ext,
                                    c.x_h_ext,
                                    params->p_A_stride_wi,
                                    params->p_A_stride_hi,
                                    c.XP,
                                    c.DW,
                                    c.x_tile2,
                                    d);
        rocke_b_tensor_load_to_lds(b, d[0], d[1], d[2], d[3], d[4], 0);
        rocke_b_region_leave(b);
    }
    {
        rocke_value_t* cond = rocke_b_cmp_eq(b, c.wave_id, c.c1);
        scf_if_enter(b, cond);
        rocke_value_t* src;
        {
            rocke_value_t* x = rocke_b_mul(b, cc0, c.c2);
            src = rocke_b_global_ptr_add(b, params->Bp, x);
        }
        rocke_value_t* dst;
        {
            rocke_value_t* x = ci(b, c.WEI * 2);
            rocke_value_t* y = rocke_b_mul(b, stage, x);
            dst = rocke_b_add(b, c.wei_addr, y);
        }
        rocke_value_t* dk = ci(b, c.K);
        rocke_value_t* drs = ci(b, c.RS);
        rocke_value_t* t2 = ci(b, c.RS);
        rocke_value_t* d[5];
        rocke_fwd_tdm_descriptor_3d(
            b, src, dst, c_ext, dk, drs, c.c_RSC, c.c_C, c.WPITCH, c.K, t2, d);
        rocke_b_tensor_load_to_lds(b, d[0], d[1], d[2], d[3], d[4], 0);
        rocke_b_region_leave(b);
    }
}

rocke_value_t* sk_read(sk_ctx& c, rocke_value_t* base, rocke_value_t* off, int k_off)
{
    return rocke_fwd_lds_frag16(c.b, c.lds, base, off, k_off, c.c0, c.c8, c.io_type);
}

void sk_frags(sk_ctx& c,
              rocke_value_t* xb,
              rocke_value_t* wb,
              int ks,
              std::vector<rocke_value_t*>& af,
              std::vector<rocke_value_t*>& bf)
{
    bf.assign(c.TN, NULL);
    af.assign(c.TM, NULL);
    for(int tn = 0; tn < c.TN; ++tn)
        bf[tn] = sk_read(c, xb, c.px_off[tn], ks * ROCKE_FWD_WMMA_K);
    for(int m = 0; m < c.TM; ++m)
        af[m] = sk_read(c, wb, c.wei_off[m], ks * ROCKE_FWD_WMMA_K);
}

void sk_chunk(sk_ctx& c, rocke_value_t* kc, std::vector<rocke_value_t*>& accs)
{
    rocke_ir_builder_t* b = c.b;
    rocke_fwd_tdm_ring_wait(b, kc, c.NS, c.n_chunks);
    rocke_b_sync_lds_only(b);
    {
        rocke_value_t* x = ci(b, c.NS - 1);
        rocke_value_t* nxt = rocke_b_add(b, kc, x);
        rocke_value_t* cond = rocke_b_cmp_lt(b, nxt, c.n_chunks);
        scf_if_enter(b, cond);
        sk_issue(c, nxt);
        rocke_b_region_leave(b);
    }
    rocke_value_t *stage, *xb, *wb;
    {
        rocke_value_t* x = ci(b, c.NS);
        stage = rocke_b_mod(b, kc, x);
    }
    {
        rocke_value_t* x = ci(b, c.XE);
        xb = rocke_b_mul(b, stage, x);
    }
    {
        rocke_value_t* x = ci(b, c.WEI);
        wb = rocke_b_mul(b, stage, x);
    }
    int nsteps = c.CK / ROCKE_FWD_WMMA_K;
    rocke_b_s_setprio(b, 1);
    std::vector<rocke_value_t*> af, bf, naf, nbf;
    if(c.spec->prefetch)
        sk_frags(c, xb, wb, 0, naf, nbf);
    for(int j = 0; j < nsteps; ++j)
    {
        if(c.spec->prefetch)
        {
            af = naf;
            bf = nbf;
            if(j + 1 < nsteps)
                sk_frags(c, xb, wb, j + 1, naf, nbf);
        }
        else
        {
            sk_frags(c, xb, wb, j, af, bf);
        }
        for(int m = 0; m < c.TM; ++m)
            for(int tn = 0; tn < c.TN; ++tn)
            {
                int i = m * c.TN + tn;
                accs[i] = rocke_b_mma(b, c.wmma_op, af[m], bf[tn], accs[i], NULL, 0);
            }
    }
    rocke_b_s_setprio(b, 0);
}

/* Epilogue 2 of small K (both paths): overlap-add of the staged Z, one
 * output pixel (all K) per thread. */
void sk_overlap_add(sk_ctx& c,
                    rocke_value_t* tid,
                    int THREADS,
                    int OH,
                    int OW,
                    int S,
                    int KH,
                    int KW,
                    int ZP,
                    rocke_value_t* oh0,
                    rocke_value_t* ow0,
                    rocke_value_t* n_img,
                    rocke_value_t* c_Ho,
                    rocke_value_t* c_Wo,
                    bool bf16)
{
    rocke_ir_builder_t* b = c.b;
    const rocke_dconv_params_t* params = &c.params;
    int E = OH * OW;
    for(int it = 0; it < (int)rocke_ceil_div(E, THREADS); ++it)
    {
        rocke_value_t* e;
        {
            rocke_value_t* x = ci(b, (int64_t)it * THREADS);
            e = rocke_b_add(b, tid, x);
        }
        rocke_value_t *ox, *oy, *oh, *ow, *ok;
        {
            rocke_value_t* x = ci(b, OW);
            ox = rocke_b_mod(b, e, x);
            rocke_value_t* y = ci(b, OW);
            oy = rocke_b_div(b, e, y);
        }
        oh = rocke_b_add(b, oh0, oy);
        ow = rocke_b_add(b, ow0, ox);
        {
            rocke_value_t* x = ci(b, E);
            rocke_value_t* y = rocke_b_cmp_lt(b, e, x);
            rocke_value_t* z = rocke_b_cmp_lt(b, oh, c_Ho);
            rocke_value_t* u = rocke_b_cmp_lt(b, ow, c_Wo);
            rocke_value_t* v = rocke_b_land(b, z, u);
            ok = rocke_b_land(b, y, v);
        }
        scf_if_enter(b, ok);
        {
            rocke_value_t* base;
            {
                rocke_value_t* x = ci(b, S);
                rocke_value_t* y = rocke_b_mul(b, oy, x);
                rocke_value_t* z = ci(b, c.DW);
                rocke_value_t* u = rocke_b_mul(b, y, z);
                rocke_value_t* v = ci(b, S);
                rocke_value_t* w = rocke_b_mul(b, ox, v);
                rocke_value_t* s = rocke_b_add(b, u, w);
                rocke_value_t* zp = ci(b, ZP);
                base = rocke_b_mul(b, s, zp);
            }
            /* Z is read as one vector per tap (K = 3: a 96-bit read) where
             * LDS has the width, else channel by channel; a power-of-two K
             * is written as one vector per pixel, any other K per channel. */
            const bool vec_k = (c.K & (c.K - 1)) == 0;
            const bool one_part = vec_k || c.K == 3;
            const int n_parts = one_part ? 1 : c.K;
            rocke_value_t* out = NULL;
            for(int part = 0; part < n_parts; ++part)
            {
                const int k0 = one_part ? 0 : part;
                const int nk = one_part ? c.K : 1;
                rocke_value_t* acc = NULL;
                for(int r = 0; r < KH; ++r)
                    for(int s = 0; s < KW; ++s)
                    {
                        int64_t off
                            = (int64_t)(r * c.DW + s) * ZP + (int64_t)(r * KW + s) * c.K + k0;
                        rocke_value_t* x = ci(b, off);
                        rocke_value_t* y = rocke_b_add(b, base, x);
                        rocke_value_t* z = rocke_b_mul(b, y, c.c2);
                        rocke_value_t* idx[2] = {c.c0, z};
                        rocke_value_t* zv = rocke_b_smem_load_vN(b, c.lds, idx, 2, rocke_f32(), nk);
                        acc = (acc == NULL) ? zv : rocke_b_vector_add(b, acc, zv);
                    }
                if(out == NULL)
                    out = nhw_off(b,
                                  n_img,
                                  params->p_D_stride_n,
                                  oh,
                                  params->p_D_stride_ho,
                                  ow,
                                  params->p_D_stride_wo);
                if(vec_k || nk == 1)
                {
                    rocke_value_t* o = (k0 == 0) ? out : rocke_b_add(b, out, ci(b, k0));
                    rocke_value_t* val = rocke_dconv_trunc_f32(b, bf16, acc);
                    rocke_b_global_store_vN(b, params->D, o, val, nk, 2 * nk);
                }
                else
                {
                    rocke_value_t* y = rocke_dconv_trunc_f32(b, bf16, acc);
                    for(int k = 0; k < nk; ++k)
                    {
                        rocke_value_t* o = (k0 + k == 0) ? out : rocke_b_add(b, out, ci(b, k0 + k));
                        rocke_b_global_store(b, params->D, o, rocke_b_vec_extract(b, y, k), 2);
                    }
                }
            }
        }
        rocke_b_region_leave(b);
    }
}

/* _build_fwd_smallk_rdna: build_fwd_smallk_wmma without TDM (gfx12 RDNA).
 * The window cells and the weight rows of a channel chunk are staged through
 * registers (16-byte buffer loads, zeros past the image, the channels and the
 * R*S*K rows; chunk kc + 1 is loaded before chunk kc is multiplied and stored
 * after it), and each K step is one 16x16x16 WMMA. The Z staging and the
 * overlap-add epilogue are gfx1250's. */
rocke_kernel_def_t* build_smallk_rdna(rocke_ir_builder_t* b,
                                      const rocke_fwd_smallk_wmma_spec_t* spec,
                                      const char* arch)
{
    sk_ctx c;
    const rocke_direct_conv_problem_t* p = &spec->problem;
    const int KH = p->KH, KW = p->KW, S = p->stride, PAD = p->PAD;
    const int PAD_W = rocke_direct_conv_problem_pad_w(p);
    c.b = b;
    c.spec = spec;
    c.K = p->kpg;
    c.RS = KH * KW;
    const int K = c.K, RS = c.RS;
    const bool bf16 = rocke_direct_conv_problem_is_bf16(p);
    c.io_type = rocke_b_io_ir_type(b, rocke_direct_conv_problem_dtype(p));
    if(c.io_type == NULL)
        return NULL;
    c.wmma_op = rocke_rdna_wmma_op_id(
        b, rocke_direct_conv_problem_dtype(p), arch, "build_fwd_smallk_wmma");
    if(c.wmma_op == NULL)
        return NULL;
    /* rdna_wmma_atom(...).frag: 8 (gfx12, atom.split_k) or 16 (gfx11). */
    const int FRAG = rocke_rdna_wmma_frag(rocke_archtarget_from_gfx(arch));
    const int WAVE = spec->wave_size;
    const int WC = spec->waves_c;
    c.TM = spec->tiles_c;
    c.TN = spec->tiles_p;
    const int TM = c.TM, TN = c.TN;
    const int THREADS = rocke_fwd_smallk_wmma_threads_per_block(spec);
    const int OH = spec->out_h, OW = spec->out_w;
    const int DH = sk_win_h(spec);
    c.DW = sk_win_w(spec);
    const int DW = c.DW;
    c.CK = spec->ck;
    c.NS = spec->stages;
    const int CK = c.CK, NS = c.NS;
    c.XP = sk_x_pitch(spec);
    c.WPITCH = sk_w_pitch(spec);
    const int XP = c.XP, WPITCH = c.WPITCH;
    const int ZP = sk_z_pitch(spec);
    c.XE = sk_x_elems(spec);
    c.WEI = sk_wei_elems(spec);
    const long XE = c.XE, WEI = c.WEI;
    const int BC = rocke_fwd_smallk_wmma_block_c(spec);

    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", THREADS);
    if(spec->sched != NULL && spec->sched[0] != '\0')
        rocke_attr_set_str(b, &b->kernel->attrs, "scheduler_strategy", spec->sched);
    rocke_dconv_emit_params(b, &c.params, "fwd", c.io_type);
    if(!rocke_ir_builder_ok(b))
        return NULL;
    const rocke_dconv_params_t* params = &c.params;

    c.c0 = ci(b, 0);
    c.c1 = ci(b, 1);
    c.c2 = ci(b, 2);
    c.c8 = ci(b, 8);
    c.c16 = ci(b, 16);
    rocke_value_t *c0 = c.c0, *c1 = c.c1, *c2 = c.c2, *c8 = c.c8, *c16 = c.c16;
    c.c_C = params->p_total_c;
    rocke_value_t* c_C = c.c_C;
    rocke_value_t* c_H = params->p_Hi;
    rocke_value_t* c_W = params->p_Wi;
    rocke_value_t* c_Ho = params->p_Ho;
    rocke_value_t* c_Wo = params->p_Wo;
    rocke_value_t* oob = ci(b, ROCKE_RDNA_OOB_VOFF);
    rocke_value_t* x_rsrc = rocke_b_buffer_rsrc(b, params->A, params->A_bytes);
    rocke_value_t* w_rsrc = rocke_b_buffer_rsrc(b, params->Bp, params->B_bytes);

    rocke_value_t* tid = rocke_b_thread_id_x(b);
    rocke_value_t *lane, *l16, *lhalf, *wave_c, *wave_p;
    {
        rocke_value_t* c_wave = ci(b, WAVE);
        c.wave_id = rocke_b_div(b, tid, c_wave);
        lane = rocke_b_mod(b, tid, c_wave);
    }
    l16 = rocke_b_mod(b, lane, c16);
    lhalf = rocke_b_div(b, lane, c16);
    wave_c = rocke_b_mod(b, c.wave_id, ci(b, WC));
    wave_p = rocke_b_div(b, c.wave_id, ci(b, WC));

    rocke_value_t* n_ht = n_tiles_of(b, c_Ho, OH);
    rocke_value_t* n_wt = n_tiles_of(b, c_Wo, OW);
    rocke_value_t* t = rocke_b_block_id_x(b);
    rocke_value_t* wt = rocke_b_mod(b, t, n_wt);
    t = rocke_b_div(b, t, n_wt);
    rocke_value_t* ht = rocke_b_mod(b, t, n_ht);
    rocke_value_t* n_img = rocke_b_div(b, t, n_ht);
    rocke_value_t* oh0 = rocke_b_mul(b, ht, ci(b, OH));
    rocke_value_t* ow0 = rocke_b_mul(b, wt, ci(b, OW));
    c.c_CK = ci(b, CK);
    {
        rocke_value_t* x = rocke_b_add(b, c_C, ci(b, CK - 1));
        c.n_chunks = rocke_b_div(b, x, c.c_CK);
    }
    rocke_value_t* i_lo;
    {
        rocke_value_t* x = rocke_b_mul(b, oh0, ci(b, S));
        i_lo = rocke_b_sub(b, x, ci(b, PAD));
    }
    rocke_value_t* j_lo;
    {
        rocke_value_t* x = rocke_b_mul(b, ow0, ci(b, S));
        j_lo = rocke_b_sub(b, x, ci(b, PAD_W));
    }
    {
        rocke_value_t* x = ci(b, RS);
        c.c_RSC = rocke_b_mul(b, x, c_C);
    }

    {
        int shape[2] = {1, (int)(rocke_fwd_smallk_wmma_lds_bytes(spec) / 2)};
        c.lds = rocke_b_smem_alloc(b, c.io_type, shape, 2, "sk_lds");
    }
    const long WEI0 = (long)NS * XE;

    /* ---- register-staged loads: per lane, fixed cells / rows of 8 channels.
     * Each task: (byte offset or OOB, chunk channel, LDS offset). */
    const int C8 = CK / 8;
    const int n_x = DH * DW * C8;
    std::vector<std::array<rocke_value_t*, 3>> x_tasks, w_tasks;
    for(int j = 0; j < n_x; j += THREADS)
    {
        rocke_value_t* v = rocke_b_add(b, tid, ci(b, j));
        if(j + THREADS > n_x)
            v = rocke_b_smin(b, v, ci(b, n_x - 1)); /* repeats the last task */
        rocke_value_t* c8i;
        {
            rocke_value_t* x = rocke_b_mod(b, v, ci(b, C8));
            c8i = rocke_b_mul(b, x, c8);
        }
        rocke_value_t* cell = rocke_b_div(b, v, ci(b, C8));
        rocke_value_t* hy;
        {
            rocke_value_t* x = rocke_b_div(b, cell, ci(b, DW));
            hy = rocke_b_add(b, i_lo, x);
        }
        rocke_value_t* wy;
        {
            rocke_value_t* x = rocke_b_mod(b, cell, ci(b, DW));
            wy = rocke_b_add(b, j_lo, x);
        }
        rocke_value_t* ok;
        {
            rocke_value_t* p1 = rocke_b_cmp_ge(b, hy, c0);
            rocke_value_t* p2 = rocke_b_cmp_lt(b, hy, c_H);
            rocke_value_t* x = rocke_b_land(b, p1, p2);
            rocke_value_t* p3 = rocke_b_cmp_ge(b, wy, c0);
            rocke_value_t* p4 = rocke_b_cmp_lt(b, wy, c_W);
            rocke_value_t* y = rocke_b_land(b, p3, p4);
            ok = rocke_b_land(b, x, y);
        }
        rocke_value_t* g;
        {
            rocke_value_t* x = rocke_b_mul(b, n_img, params->p_A_stride_n);
            rocke_value_t* y = rocke_b_mul(b, hy, params->p_A_stride_hi);
            rocke_value_t* z = rocke_b_add(b, x, y);
            rocke_value_t* u = rocke_b_mul(b, wy, params->p_A_stride_wi);
            rocke_value_t* w = rocke_b_add(b, u, c8i);
            g = rocke_b_add(b, z, w);
        }
        rocke_value_t* voff;
        {
            rocke_value_t* x = rocke_b_mul(b, g, c2);
            voff = rocke_b_select(b, ok, x, oob);
        }
        rocke_value_t* loff;
        {
            rocke_value_t* x = rocke_b_mul(b, cell, ci(b, XP));
            loff = rocke_b_add(b, x, c8i);
        }
        x_tasks.push_back({voff, c8i, loff});
    }
    const int n_w = BC * C8;
    for(int j = 0; j < n_w; j += THREADS)
    {
        rocke_value_t* v = rocke_b_add(b, tid, ci(b, j));
        if(j + THREADS > n_w)
            v = rocke_b_smin(b, v, ci(b, n_w - 1));
        rocke_value_t* c8i;
        {
            rocke_value_t* x = rocke_b_mod(b, v, ci(b, C8));
            c8i = rocke_b_mul(b, x, c8);
        }
        rocke_value_t* row = rocke_b_div(b, v, ci(b, C8)); /* (r, s, k), k fastest */
        rocke_value_t* rs = rocke_b_div(b, row, ci(b, K));
        rocke_value_t* kk = rocke_b_mod(b, row, ci(b, K));
        rocke_value_t* g;
        {
            rocke_value_t* x = rocke_b_mul(b, kk, c.c_RSC);
            rocke_value_t* y = rocke_b_mul(b, rs, c_C);
            rocke_value_t* z = rocke_b_add(b, x, y);
            g = rocke_b_add(b, z, c8i);
        }
        rocke_value_t* ok = rocke_b_cmp_lt(b, row, ci(b, (int64_t)RS * K));
        rocke_value_t* voff;
        {
            rocke_value_t* x = rocke_b_mul(b, g, c2);
            voff = rocke_b_select(b, ok, x, oob);
        }
        rocke_value_t* loff;
        {
            rocke_value_t* x = rocke_b_mul(b, row, ci(b, WPITCH));
            rocke_value_t* y = rocke_b_add(b, c8i, ci(b, WEI0));
            loff = rocke_b_add(b, x, y);
        }
        w_tasks.push_back({voff, c8i, loff});
    }

    auto load_chunk = [&](rocke_value_t* chunk) -> std::vector<rocke_value_t*> {
        rocke_value_t* cc0 = rocke_b_mul(b, chunk, c.c_CK);
        rocke_value_t* c_left = rocke_b_sub(b, c_C, cc0);
        rocke_value_t* cc0_b = rocke_b_mul(b, cc0, c2);
        std::vector<rocke_value_t*> vals;
        for(size_t i = 0; i < x_tasks.size() + w_tasks.size(); ++i)
        {
            const auto& tk = i < x_tasks.size() ? x_tasks[i] : w_tasks[i - x_tasks.size()];
            rocke_value_t* lt = rocke_b_cmp_lt(b, tk[1], c_left);
            rocke_value_t* vo = rocke_b_select(b, lt, tk[0], oob);
            rocke_value_t* rsrc = i < x_tasks.size() ? x_rsrc : w_rsrc;
            vals.push_back(rocke_b_buffer_load_vN(b, rsrc, vo, cc0_b, c.io_type, 8));
        }
        return vals;
    };
    auto store_chunk = [&](const std::vector<rocke_value_t*>& vals, rocke_value_t* stage) {
        rocke_value_t* x_off = rocke_b_mul(b, stage, ci(b, XE));
        rocke_value_t* w_off = rocke_b_mul(b, stage, ci(b, WEI));
        for(size_t i = 0; i < vals.size(); ++i)
        {
            const auto& tk = i < x_tasks.size() ? x_tasks[i] : w_tasks[i - x_tasks.size()];
            rocke_value_t* a = rocke_b_add(b, i < x_tasks.size() ? x_off : w_off, tk[2]);
            rocke_value_t* idx[2] = {c0, a};
            rocke_b_smem_store_vN(b, c.lds, idx, 2, vals[i], 8);
        }
    };

    /* gfx12: the lane halves hold channels 0..7 / 8..15; gfx11: both all 16. */
    rocke_value_t* lane_k = FRAG == 8 ? rocke_b_mul(b, lhalf, c8) : c0;
    c.px_off.assign(TN, NULL);
    for(int tn = 0; tn < TN; ++tn)
    {
        rocke_value_t* flat = tile_lane(b, wave_p, TN, tn, c16, l16);
        rocke_value_t* x = rocke_b_mul(b, flat, ci(b, XP));
        c.px_off[tn] = rocke_b_add(b, x, lane_k);
    }
    c.wei_off.assign(TM, NULL);
    for(int m = 0; m < TM; ++m)
    {
        rocke_value_t* row = tile_lane(b, wave_c, TM, m, c16, l16);
        rocke_value_t* x = rocke_b_mul(b, row, ci(b, WPITCH));
        rocke_value_t* y = rocke_b_add(b, x, lane_k);
        c.wei_off[m] = rocke_b_add(b, y, ci(b, WEI0));
    }

    auto read = [&](rocke_value_t* base, rocke_value_t* off, int k_off) -> rocke_value_t* {
        rocke_value_t* x = rocke_b_add(b, off, ci(b, k_off));
        rocke_value_t* addr = rocke_b_add(b, base, x);
        return rocke_rdna_read_frag(b, c.lds, c0, addr, c.io_type, FRAG);
    };
    const int KSTEPS = CK / ROCKE_RDNA_WMMA_K;
    auto multiply = [&](rocke_value_t* xb, rocke_value_t* wb, std::vector<rocke_value_t*>& accs) {
        auto frags = [&](int ks, std::vector<rocke_value_t*>& af, std::vector<rocke_value_t*>& bf) {
            bf.assign(TN, NULL);
            af.assign(TM, NULL);
            for(int tn = 0; tn < TN; ++tn)
                bf[tn] = read(xb, c.px_off[tn], ks * ROCKE_RDNA_WMMA_K);
            for(int m = 0; m < TM; ++m)
                af[m] = read(wb, c.wei_off[m], ks * ROCKE_RDNA_WMMA_K);
        };
        rocke_b_s_setprio(b, 1);
        std::vector<rocke_value_t*> af, bf, naf, nbf;
        if(spec->prefetch)
            frags(0, naf, nbf);
        for(int j = 0; j < KSTEPS; ++j)
        {
            if(spec->prefetch)
            {
                af = naf;
                bf = nbf;
                if(j + 1 < KSTEPS)
                    frags(j + 1, naf, nbf);
            }
            else
                frags(j, af, bf);
            for(int m = 0; m < TM; ++m)
                for(int tn = 0; tn < TN; ++tn)
                {
                    const int i = m * TN + tn;
                    accs[i] = rocke_b_mma(b, c.wmma_op, af[m], bf[tn], accs[i], NULL, 0);
                }
        }
        rocke_b_s_setprio(b, 0);
    };
    auto chunk = [&](rocke_value_t* kc, std::vector<rocke_value_t*>& accs) {
        std::vector<rocke_value_t*> vals;
        {
            rocke_value_t* x = rocke_b_add(b, kc, c1);
            vals = load_chunk(x);
        }
        rocke_value_t* stage = NS > 1 ? rocke_b_mod(b, kc, ci(b, NS)) : c0;
        {
            rocke_value_t* xb = rocke_b_mul(b, stage, ci(b, XE));
            rocke_value_t* wb = rocke_b_mul(b, stage, ci(b, WEI));
            multiply(xb, wb, accs);
        }
        if(NS > 1)
        {
            rocke_value_t* other = rocke_b_sub(b, c1, stage);
            store_chunk(vals, other);
        }
        else
        {
            rocke_b_sync_lds_only(b);
            store_chunk(vals, c0);
        }
        rocke_b_sync_lds_only(b);
    };

    {
        std::vector<rocke_value_t*> vals = load_chunk(c0);
        store_chunk(vals, c0);
    }
    rocke_b_sync_lds_only(b);
    const int n_acc = TM * TN;
    rocke_value_t* zero_acc = rocke_b_zero_vec_f32(b, 8);
    std::vector<std::string> names(n_acc);
    std::vector<rocke_iter_arg_t> iargs(n_acc);
    for(int i = 0; i < n_acc; ++i)
    {
        names[i] = "acc" + std::to_string(i);
        iargs[i].name = names[i].c_str();
        iargs[i].init = zero_acc;
    }
    rocke_for_t loop
        = rocke_b_scf_for_iter(b, c0, c.n_chunks, c1, iargs.data(), n_acc, "kc", false, true);
    if(!rocke_ir_builder_ok(b))
        return NULL;
    rocke_b_region_enter(b, loop.body);
    {
        std::vector<rocke_value_t*> accs(loop.iter_vars, loop.iter_vars + n_acc);
        chunk(loop.iv, accs);
        rocke_b_scf_yield(b, accs.data(), n_acc);
    }
    rocke_b_region_leave(b);
    rocke_value_t* const* accs = loop.op->results;

    /* ---- epilogue 1: Z (fp32) to LDS as [window pixel][(r, s, k)]. */
    rocke_b_sync_lds_only(b);
    for(int m = 0; m < TM; ++m)
    {
        rocke_value_t* col0;
        {
            rocke_value_t* x = rocke_b_mul(b, wave_c, ci(b, TM));
            rocke_value_t* y = rocke_b_add(b, x, ci(b, m));
            col0 = rocke_b_mul(b, y, c16);
        }
        for(int tn = 0; tn < TN; ++tn)
        {
            rocke_value_t* px = tile_lane(b, wave_p, TN, tn, c16, l16);
            /* f32 element i of the shared 2-byte allocation sits at index 2*i. */
            rocke_value_t* acc = accs[m * TN + tn];
            if(FRAG == 8)
            {
                rocke_value_t* zi;
                {
                    rocke_value_t* x = rocke_b_mul(b, px, ci(b, ZP));
                    rocke_value_t* y = rocke_b_mul(b, lhalf, c8);
                    rocke_value_t* z = rocke_b_add(b, col0, y);
                    zi = rocke_b_add(b, x, z);
                }
                rocke_value_t* z2 = rocke_b_mul(b, zi, c2);
                rocke_value_t* idx[2] = {c0, z2};
                rocke_b_smem_store_vN(b, c.lds, idx, 2, acc, 8);
                continue;
            }
            rocke_value_t* zb;
            {
                rocke_value_t* x = rocke_b_mul(b, px, ci(b, ZP));
                rocke_value_t* y = rocke_b_add(b, col0, lhalf);
                zb = rocke_b_add(b, x, y);
            }
            for(int e = 0; e < 8; ++e) /* gfx11: row 2 * e + lane half */
            {
                rocke_value_t* zi = rocke_b_add(b, zb, ci(b, 2 * e));
                rocke_value_t* z2 = rocke_b_mul(b, zi, c2);
                rocke_value_t* idx[2] = {c0, z2};
                rocke_b_smem_store_vN(b, c.lds, idx, 2, rocke_b_vec_extract(b, acc, e), 1);
            }
        }
    }
    rocke_b_sync_lds_only(b);

    /* ---- epilogue 2: overlap-add, one output pixel (all K) per thread. */
    sk_overlap_add(c, tid, THREADS, OH, OW, S, KH, KW, ZP, oh0, ow0, n_img, c_Ho, c_Wo, bf16);
    if(!rocke_ir_builder_ok(b))
        return NULL;
    return b->kernel;
}

rocke_kernel_def_t*
    build_smallk(rocke_ir_builder_t* b, const rocke_fwd_smallk_wmma_spec_t* spec, const char* arch)
{
    char reason[512];
    sk_ctx c;
    if(!rocke_fwd_smallk_wmma_is_valid_spec(spec, arch, reason, sizeof reason))
    {
        std::string msg = std::string("invalid FwdSmallkWmmaSpec for ") + arch + ": " + reason;
        rocke_i_set_err_msg(b, ROCKE_ERR_VALUE, msg.c_str());
        return NULL;
    }
    if(!rocke_archtarget_from_gfx(arch)->memory.has_tdm)
        return build_smallk_rdna(b, spec, arch);
    const rocke_direct_conv_problem_t* p = &spec->problem;
    int KH = p->KH, KW = p->KW, S = p->stride, PAD = p->PAD;
    int PAD_W = rocke_direct_conv_problem_pad_w(p);
    c.b = b;
    c.spec = spec;
    c.K = p->kpg;
    c.RS = KH * KW;
    bool bf16 = rocke_direct_conv_problem_is_bf16(p);
    c.io_type = rocke_b_io_ir_type(b, rocke_direct_conv_problem_dtype(p));
    if(c.io_type == NULL)
        return NULL;
    c.wmma_op = rocke_wmma_fwd_op_id(
        b, rocke_direct_conv_problem_dtype(p), arch, "build_fwd_smallk_wmma");
    if(c.wmma_op == NULL)
        return NULL;
    int WAVE = spec->wave_size;
    int WC = spec->waves_c;
    c.TM = spec->tiles_c;
    c.TN = spec->tiles_p;
    int THREADS = rocke_fwd_smallk_wmma_threads_per_block(spec);
    int OH = spec->out_h, OW = spec->out_w;
    int DH = sk_win_h(spec);
    c.DW = sk_win_w(spec);
    c.CK = spec->ck;
    c.NS = spec->stages;
    c.XP = sk_x_pitch(spec);
    c.WPITCH = sk_w_pitch(spec);
    int ZP = sk_z_pitch(spec);
    c.XE = sk_x_elems(spec);
    c.WEI = sk_wei_elems(spec);

    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", THREADS);
    if(spec->sched != NULL)
        rocke_attr_set_str(b, &b->kernel->attrs, "scheduler_strategy", spec->sched);
    rocke_dconv_emit_params(b, &c.params, "fwd", c.io_type);
    const rocke_dconv_params_t* params = &c.params;

    c.c0 = ci(b, 0);
    c.c1 = ci(b, 1);
    c.c2 = ci(b, 2);
    c.c8 = ci(b, 8);
    c.c16 = ci(b, 16);
    c.c_C = params->p_total_c;
    rocke_value_t* c_H = params->p_Hi;
    rocke_value_t* c_W = params->p_Wi;
    rocke_value_t* c_Ho = params->p_Ho;
    rocke_value_t* c_Wo = params->p_Wo;

    rocke_value_t* tid = rocke_b_thread_id_x(b);
    rocke_value_t *lane, *l16, *lhalf, *wave_c, *wave_p;
    {
        rocke_value_t* c_wave = ci(b, WAVE);
        c.wave_id = rocke_b_div(b, tid, c_wave);
        lane = rocke_b_mod(b, tid, c_wave);
    }
    l16 = rocke_b_mod(b, lane, c.c16);
    lhalf = rocke_b_div(b, lane, c.c16);
    {
        rocke_value_t* x = ci(b, WC);
        wave_c = rocke_b_mod(b, c.wave_id, x);
        rocke_value_t* y = ci(b, WC);
        wave_p = rocke_b_div(b, c.wave_id, y);
    }

    rocke_value_t* n_ht = n_tiles_of(b, c_Ho, OH);
    rocke_value_t* n_wt = n_tiles_of(b, c_Wo, OW);
    rocke_value_t* t = rocke_b_block_id_x(b);
    rocke_value_t* wt = rocke_b_mod(b, t, n_wt);
    t = rocke_b_div(b, t, n_wt);
    rocke_value_t* ht = rocke_b_mod(b, t, n_ht);
    rocke_value_t* n_img = rocke_b_div(b, t, n_ht);
    rocke_value_t *oh0, *ow0;
    {
        rocke_value_t* x = ci(b, OH);
        oh0 = rocke_b_mul(b, ht, x);
    }
    {
        rocke_value_t* x = ci(b, OW);
        ow0 = rocke_b_mul(b, wt, x);
    }
    c.c_CK = ci(b, c.CK);
    {
        rocke_value_t* x = ci(b, c.CK - 1);
        rocke_value_t* y = rocke_b_add(b, c.c_C, x);
        c.n_chunks = rocke_b_div(b, y, c.c_CK);
    }

    rocke_value_t *i_lo, *j_lo, *hs, *sw, *i_start, *j_start;
    {
        rocke_value_t* x = ci(b, S);
        rocke_value_t* y = rocke_b_mul(b, oh0, x);
        rocke_value_t* z = ci(b, PAD);
        i_lo = rocke_b_sub(b, y, z);
    }
    {
        rocke_value_t* x = ci(b, S);
        rocke_value_t* y = rocke_b_mul(b, ow0, x);
        rocke_value_t* z = ci(b, PAD_W);
        j_lo = rocke_b_sub(b, y, z);
    }
    {
        rocke_value_t* x = rocke_b_sub(b, c.c0, i_lo);
        hs = rocke_b_smax(b, x, c.c0);
    }
    {
        rocke_value_t* x = rocke_b_sub(b, c.c0, j_lo);
        sw = rocke_b_smax(b, x, c.c0);
    }
    i_start = rocke_b_add(b, i_lo, hs);
    j_start = rocke_b_add(b, j_lo, sw);
    {
        rocke_value_t* x = ci(b, c.DW);
        rocke_value_t* y = rocke_b_mul(b, hs, x);
        rocke_value_t* z = rocke_b_add(b, y, sw);
        rocke_value_t* u = ci(b, c.XP);
        c.z_elems = rocke_b_mul(b, z, u);
    }
    {
        rocke_value_t* x = rocke_b_sub(b, c_W, j_start);
        rocke_value_t* y = ci(b, c.DW);
        rocke_value_t* z = rocke_b_sub(b, y, sw);
        rocke_value_t* u = rocke_b_smin(b, x, z);
        c.x_w_ext = rocke_b_smax(b, u, c.c0);
    }
    {
        rocke_value_t* x = rocke_b_sub(b, c_H, i_start);
        c.x_h_ext = rocke_b_smax(b, x, c.c0);
    }
    {
        rocke_value_t* x = ci(b, DH);
        c.x_tile2 = rocke_b_sub(b, x, hs);
    }
    c.x_base = nhw_off(b,
                       n_img,
                       params->p_A_stride_n,
                       i_start,
                       params->p_A_stride_hi,
                       j_start,
                       params->p_A_stride_wi);
    {
        rocke_value_t* x = ci(b, c.RS);
        c.c_RSC = rocke_b_mul(b, x, c.c_C);
    }

    {
        int shape[2] = {1, (int)(rocke_fwd_smallk_wmma_lds_bytes(spec) / 2)};
        c.lds = rocke_b_smem_alloc(b, c.io_type, shape, 2, "sk_lds");
    }
    {
        rocke_value_t* a = rocke_b_smem_addr_of(b, c.lds);
        c.lds_addr = rocke_b_trunc(b, a, rocke_i32());
    }
    long WEI0 = (long)c.NS * c.XE;
    {
        rocke_value_t* x = ci(b, WEI0 * 2);
        c.wei_addr = rocke_b_add(b, c.lds_addr, x);
    }

    {
        int max_z = (PAD * c.DW + PAD_W) * c.XP;
        if(max_z)
        {
            rocke_value_t* zero_v = rocke_b_zero_vec(b, c.io_type, 8);
            rocke_value_t* z_vecs = rocke_b_div(b, c.z_elems, c.c8);
            for(int j = 0; j < (int)rocke_ceil_div(max_z, 8); j += THREADS)
            {
                rocke_value_t* cj = ci(b, j);
                rocke_value_t* v = rocke_b_add(b, tid, cj);
                rocke_value_t* cond = rocke_b_cmp_lt(b, v, z_vecs);
                scf_if_enter(b, cond);
                {
                    rocke_value_t* flat = rocke_b_mul(b, v, c.c8);
                    for(int st = 0; st < c.NS; ++st)
                    {
                        rocke_value_t* o = ci(b, (int64_t)st * c.XE);
                        rocke_value_t* a = rocke_b_add(b, flat, o);
                        rocke_value_t* idx[2] = {c.c0, a};
                        rocke_b_smem_store_vN(b, c.lds, idx, 2, zero_v, 8);
                    }
                }
                rocke_b_region_leave(b);
            }
        }
    }

    c.px_off.assign(c.TN, NULL);
    for(int tn = 0; tn < c.TN; ++tn)
    {
        rocke_value_t* flat = tile_lane(b, wave_p, c.TN, tn, c.c16, l16);
        rocke_value_t* x = ci(b, c.XP);
        rocke_value_t* y = rocke_b_mul(b, flat, x);
        rocke_value_t* z = rocke_b_mul(b, lhalf, c.c16);
        c.px_off[tn] = rocke_b_add(b, y, z);
    }
    c.wei_off.assign(c.TM, NULL);
    for(int m = 0; m < c.TM; ++m)
    {
        rocke_value_t* row = tile_lane(b, wave_c, c.TM, m, c.c16, l16);
        rocke_value_t* x = ci(b, c.WPITCH);
        rocke_value_t* y = rocke_b_mul(b, row, x);
        rocke_value_t* z = rocke_b_mul(b, lhalf, c.c16);
        rocke_value_t* u = rocke_b_add(b, y, z);
        rocke_value_t* v = ci(b, WEI0);
        c.wei_off[m] = rocke_b_add(b, u, v);
    }

    for(int st = 0; st < c.NS - 1; ++st)
    {
        rocke_value_t* x = ci(b, st);
        rocke_value_t* cond = rocke_b_cmp_lt(b, x, c.n_chunks);
        scf_if_enter(b, cond);
        sk_issue(c, ci(b, st));
        rocke_b_region_leave(b);
    }
    int n_acc = c.TM * c.TN;
    rocke_value_t* zero_acc = rocke_b_zero_vec_f32(b, 8);
    std::vector<std::string> names(n_acc);
    std::vector<rocke_iter_arg_t> iargs(n_acc);
    for(int i = 0; i < n_acc; ++i)
    {
        names[i] = "acc" + std::to_string(i);
        iargs[i].name = names[i].c_str();
        iargs[i].init = zero_acc;
    }
    rocke_for_t loop
        = rocke_b_scf_for_iter(b, c.c0, c.n_chunks, c.c1, iargs.data(), n_acc, "kc", false, true);
    if(!rocke_ir_builder_ok(b))
        return NULL;
    rocke_b_region_enter(b, loop.body);
    {
        std::vector<rocke_value_t*> accs(loop.iter_vars, loop.iter_vars + n_acc);
        sk_chunk(c, loop.iv, accs);
        rocke_b_scf_yield(b, accs.data(), n_acc);
    }
    rocke_b_region_leave(b);
    rocke_value_t* const* accs = loop.op->results;

    /* ---- epilogue 1: Z (fp32) to LDS as [window pixel][(r, s, k)]. */
    rocke_b_sync_lds_only(b);
    for(int m = 0; m < c.TM; ++m)
    {
        rocke_value_t* col;
        {
            rocke_value_t* x = ci(b, c.TM);
            rocke_value_t* y = rocke_b_mul(b, wave_c, x);
            rocke_value_t* z = ci(b, m);
            rocke_value_t* u = rocke_b_add(b, y, z);
            rocke_value_t* v = rocke_b_mul(b, u, c.c16);
            rocke_value_t* w = rocke_b_mul(b, lhalf, c.c8);
            col = rocke_b_add(b, v, w);
        }
        for(int tn = 0; tn < c.TN; ++tn)
        {
            rocke_value_t* px = tile_lane(b, wave_p, c.TN, tn, c.c16, l16);
            rocke_value_t* x = ci(b, ZP);
            rocke_value_t* y = rocke_b_mul(b, px, x);
            rocke_value_t* zi = rocke_b_add(b, y, col);
            rocke_value_t* z2 = rocke_b_mul(b, zi, c.c2);
            rocke_value_t* idx[2] = {c.c0, z2};
            rocke_b_smem_store_vN(b, c.lds, idx, 2, accs[m * c.TN + tn], 8);
        }
    }
    rocke_b_sync_lds_only(b);

    /* ---- epilogue 2: overlap-add, one output pixel (all K) per thread. */
    sk_overlap_add(c, tid, THREADS, OH, OW, S, KH, KW, ZP, oh0, ow0, n_img, c_Ho, c_Wo, bf16);
    if(!rocke_ir_builder_ok(b))
        return NULL;
    return b->kernel;
}

} // namespace

/* ===================================================================== *
 *  Public build / lower entry points
 * ===================================================================== */

rocke_kernel_def_t* rocke_build_fwd_smallc_wmma(rocke_ir_builder_t* b,
                                                const rocke_fwd_smallc_wmma_spec_t* spec,
                                                const char* arch)
{
    if(b == NULL || spec == NULL)
        return NULL;
    return build_smallc(b, spec, arch ? arch : "gfx1250");
}

rocke_kernel_def_t* rocke_build_fwd_smallk_wmma(rocke_ir_builder_t* b,
                                                const rocke_fwd_smallk_wmma_spec_t* spec,
                                                const char* arch)
{
    if(b == NULL || spec == NULL)
        return NULL;
    return build_smallk(b, spec, arch ? arch : "gfx1250");
}

rocke_kernel_def_t* rocke_build_fwd_smallc_wmma_new(rocke_ir_builder_t* b,
                                                    const rocke_fwd_smallc_wmma_spec_t* spec,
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
            rocke_i_set_err_msg(b, ROCKE_ERR_VALUE, "build_fwd_smallc_wmma: null spec");
            return NULL;
        }
        if(rocke_fwd_smallc_wmma_kernel_name(spec, name, sizeof(name)) != ROCKE_OK)
        {
            rocke_i_set_err_msg(
                b, ROCKE_ERR_VALUE, "build_fwd_smallc_wmma: kernel name does not fit");
            return NULL;
        }
        if(rocke_ir_builder_init(b, name) != ROCKE_OK)
            return NULL;
        return rocke_build_fwd_smallc_wmma(b, spec, arch);
    });
}

rocke_kernel_def_t* rocke_build_fwd_smallk_wmma_new(rocke_ir_builder_t* b,
                                                    const rocke_fwd_smallk_wmma_spec_t* spec,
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
            rocke_i_set_err_msg(b, ROCKE_ERR_VALUE, "build_fwd_smallk_wmma: null spec");
            return NULL;
        }
        if(rocke_fwd_smallk_wmma_kernel_name(spec, name, sizeof(name)) != ROCKE_OK)
        {
            rocke_i_set_err_msg(
                b, ROCKE_ERR_VALUE, "build_fwd_smallk_wmma: kernel name does not fit");
            return NULL;
        }
        if(rocke_ir_builder_init(b, name) != ROCKE_OK)
            return NULL;
        return rocke_build_fwd_smallk_wmma(b, spec, arch);
    });
}

namespace
{

template <typename Spec, typename BuildNew>
rocke_status_t lower_common(const Spec* spec,
                            const char* arch,
                            rocke_llvm_flavor_t flavor,
                            char** out_ll,
                            char* err,
                            size_t err_cap,
                            BuildNew build_new,
                            const char* who)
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
        arch = "gfx1250";
    kernel = build_new(&b, spec, arch);
    if(kernel == NULL)
    {
        const char* m = rocke_ir_builder_error(&b);
        st = rocke_ir_builder_status(&b);
        rocke_spec_set_reason(err, err_cap, (m != NULL && m[0] != '\0') ? m : who);
        rocke_ir_builder_free(&b);
        return (st == ROCKE_OK) ? ROCKE_ERR_VALUE : st;
    }
    st = rocke_lower_kernel_to_llvm_ex(kernel, flavor, arch, out_ll, err, err_cap);
    rocke_ir_builder_free(&b);
    return st;
}

} // namespace

rocke_status_t rocke_fwd_smallc_wmma_lower_to_llvm(const rocke_fwd_smallc_wmma_spec_t* spec,
                                                   const char* arch,
                                                   rocke_llvm_flavor_t flavor,
                                                   char** out_ll,
                                                   char* err,
                                                   size_t err_cap)
{
    return lower_common(spec,
                        arch,
                        flavor,
                        out_ll,
                        err,
                        err_cap,
                        rocke_build_fwd_smallc_wmma_new,
                        "build_fwd_smallc_wmma failed");
}

rocke_status_t rocke_fwd_smallk_wmma_lower_to_llvm(const rocke_fwd_smallk_wmma_spec_t* spec,
                                                   const char* arch,
                                                   rocke_llvm_flavor_t flavor,
                                                   char** out_ll,
                                                   char* err,
                                                   size_t err_cap)
{
    return lower_common(spec,
                        arch,
                        flavor,
                        out_ll,
                        err,
                        err_cap,
                        rocke_build_fwd_smallk_wmma_new,
                        "build_fwd_smallk_wmma failed");
}
