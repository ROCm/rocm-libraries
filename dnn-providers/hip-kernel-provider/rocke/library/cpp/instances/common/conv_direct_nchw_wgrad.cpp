// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * conv_direct_nchw_wgrad.cpp -- C++ engine port of
 * library/kernels/common/conv_direct_nchw_wgrad.py: the native-NCHW direct
 * wgrad (backward-weight) convolution (build_direct_conv_nchw_wgrad). X is
 * consumed in NCHW, dY in NKHW, and dW produced in KCYX, directly -- no host
 * transpose of either activation.
 *
 * Every IR op (including each arith.constant) is emitted in the order the
 * Python builder emits it; see the byte-identity contract at the top of
 * rocke/instance_conv_direct_wgrad_internal.hpp, which this port reuses (the
 * `Em` helpers: at most one emitting argument per call). The Python module's
 * test/profiling-only `_MUTATIONS` fault injection is always empty in a real
 * build (and in the byte-identity gate), so this port only emits the
 * unmutated path.
 *
 * gfx942 (no 16x16x32 16-bit MFMA, no ds_read_b64_tr_b16) runs the same kernel
 * as the Python one does: each MFMA is two 16x16x16 over the fragment halves
 * (rocke_dnchw::K32Mfma) and each X fragment is eight 16-bit LDS reads.
 */
#include "rocke/instance_conv_direct_nchw_wgrad.h"

#include <string.h>

#include <algorithm>
#include <map>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "rocke/arch_target.h"
#include "rocke/helper_helper_rocke.helpers.spec.h" /* rocke_kernel_name_join */
#include "rocke/instance_conv_direct_grouped_internal.h" /* rocke_dconv_* */
#include "rocke/instance_conv_direct_nchw_common_internal.hpp" /* rocke_dnchw:: */
#include "rocke/instance_conv_direct_nchw_wgrad_pp_internal.hpp" /* rocke_dnwpp:: (pp mode) */
#include "rocke/instance_conv_direct_wgrad_internal.hpp" /* Em, V, cdiv, fail_invalid, build_new */

using rocke_dnchw::halo_vec;
using rocke_dnchw::kOobBase;
using rocke_dwg::cdiv;
using rocke_dwg::Em;
using rocke_dwg::fail_invalid;
using rocke_dwg::problem_is_bf16;
using rocke_dwg::V;

namespace
{

constexpr int kAtom = 16; /* mfma 16x16x32 */
constexpr int kAk = 32; /* reduction depth of one MFMA */
constexpr int kRun = 8; /* 16-bit elements in one dwordx4 */
constexpr int kWave = 64;
constexpr int kDyPad = 8; /* dY row stride pad: conflict-free ds_read_b128 */
/* Widest halo (columns per side) the multi-run halo staging takes. */
constexpr int kMaxHalo = 64;

/* Every host-computed (compile-time) geometry constant of the spec: the C++
 * twin of DirectNchwWgradSpec's @property methods. */
struct Derived
{
    int S;
    int rows_per_group;
    int wg_taps;
    int taps_per_wave;
    int mt_w, ct_w;
    long long threads; /* saturating product of unvalidated knobs */
    int halo_l, halo_r;
    /* A halo past 8 columns: whole 8-column halo runs. */
    bool wide_halo;
    int halo_runs_l, halo_runs_r;
    int col_lead;
    /* (C, K) one workgroup's channel tiles span: per group if grouped. */
    long long cc, kk;
    int lds_h, lds_w;
    long long lds_w_stride; /* pads are unbounded until validated */
    long long c_stride;
    int dy_stride;
    long long lds_x_elems;
    long long lds_dy_elems;
    long long epi_elems;
    long long x_buf_stride;
    long long dy_buf_stride;
    long long lds_bytes;
    int k_steps;
    long long acc_vgprs;
};

Derived derive(const rocke_direct_nchw_wgrad_spec_t* s)
{
    Derived d{};
    const rocke_direct_conv_problem_t* p = &s->problem;
    d.S = p->stride;
    d.rows_per_group = p->KH / s->y_groups;
    d.wg_taps = d.rows_per_group * p->KW;
    d.taps_per_wave = d.wg_taps / s->waves_t;
    d.mt_w = s->tile_m / (s->waves_m * kAtom);
    d.ct_w = s->tile_c / (s->waves_c * kAtom);
    d.threads
        = rocke_dnchw::geom_mul(rocke_dnchw::geom_mul(s->waves_m, s->waves_c, s->waves_t), kWave);
    int pad_w = rocke_direct_conv_problem_pad_w(p);
    d.halo_l = pad_w;
    int halo_r = (p->KW - 1) * p->dil_w + 1 - pad_w - d.S;
    d.halo_r = halo_r > 0 ? halo_r : 0;
    {
        rocke_dnchw::WideHalo wh = rocke_dnchw::wide_halo_of(d.halo_l, d.halo_r);
        d.wide_halo = wh.wide;
        d.halo_runs_l = wh.runs_l;
        d.halo_runs_r = wh.runs_r;
        d.col_lead = wh.col_lead;
    }
    if(s->grouped)
    {
        d.cc = p->cpg;
        d.kk = p->kpg;
    }
    else
    {
        d.cc = rocke_direct_conv_problem_total_c(p);
        d.kk = rocke_direct_conv_problem_total_k(p);
    }
    /* The workgroup's filter rows at their dilated offsets. */
    d.lds_h = (s->tile_h - 1) * d.S + (d.rows_per_group - 1) * p->dil_h + 1;
    d.lds_w = d.wide_halo ? d.S * s->tile_w + kRun * (d.halo_runs_l + d.halo_runs_r)
                          : d.halo_l + d.S * s->tile_w + d.halo_r;
    d.lds_w_stride = (long long)d.lds_w + s->lds_wpad;
    d.c_stride = (long long)s->tile_c + s->lds_pad;
    d.dy_stride = s->tile_h * s->tile_w + kDyPad;
    d.lds_x_elems = rocke_dnchw::geom_mul(d.lds_h, d.lds_w_stride, d.c_stride);
    d.lds_dy_elems = (long long)s->tile_m * d.dy_stride;
    d.epi_elems = strcmp(s->epilogue, "lds") == 0
                      ? (long long)s->waves_m * kAtom * s->waves_c * kAtom * d.wg_taps
                      : 0;
    if(s->two_stage)
    {
        d.epi_elems *= 2; /* a two-stage slab holds f32 values, two elements each */
    }
    d.x_buf_stride = (d.lds_x_elems + kRun + kRun - 1) / kRun * kRun;
    d.dy_buf_stride = d.lds_dy_elems + kRun;
    int nb = s->lds_buffers;
    long long buf0 = rocke_dnchw::geom_mul(nb, d.x_buf_stride);
    long long x_part = buf0 > d.epi_elems ? buf0 : d.epi_elems;
    d.lds_bytes = 2 * (x_part + rocke_dnchw::geom_mul(nb, d.dy_buf_stride));
    d.k_steps = s->tile_h * s->tile_w / kAk;
    d.acc_vgprs = (long long)d.mt_w * d.ct_w * d.taps_per_wave * 4;
    return d;
}

/* spec.validate(): host-only checks (raises ValueError in Python); returns
 * false + reason on the first that fails, in Python's order. On success fills
 * *derived. */
bool validate_host(const rocke_direct_nchw_wgrad_spec_t* s,
                   Derived* derived,
                   char* reason,
                   size_t reason_cap)
{
    const rocke_direct_conv_problem_t* p = &s->problem;
    if(s->pp)
    {
        /* validate(): the pp mode checks its own geometry only (pp_validate). */
        if(!rocke_dnwpp::validate(s, reason, reason_cap))
        {
            return false;
        }
        Derived d{};
        d.threads = rocke_dnchw::geom_mul(rocke_dnchw::geom_mul(s->waves_m, s->waves_c, s->waves_t),
                                          kWave);
        d.lds_bytes = rocke_dnwpp::lds_bytes(s);
        *derived = d;
        return true;
    }
    if(!rocke_dnchw::check_nchw_problem(p, reason, reason_cap, s->grouped))
    {
        return false;
    }
    int pad_w = rocke_direct_conv_problem_pad_w(p);
    if(pad_w < 0)
    {
        rocke_spec_set_reason(reason, reason_cap, "negative column padding");
        return false;
    }
    long long Wo = rocke_direct_conv_problem_Wo(p);
    if(s->w_tail)
    {
        if(p->W % kRun == 0 && Wo % kRun == 0)
        {
            rocke_spec_set_reasonf(reason,
                                   reason_cap,
                                   "w_tail binaries serve W or Wo %% %d != 0 only (W %d, Wo %lld)",
                                   kRun,
                                   p->W,
                                   Wo);
            return false;
        }
    }
    else if(p->W % kRun != 0 || Wo % kRun != 0)
    {
        rocke_spec_set_reasonf(
            reason, reason_cap, "W %d and Wo %lld must be multiples of %d", p->W, Wo, kRun);
        return false;
    }
    /* Every one of these divides somewhere in derive(). */
    const rocke_dnchw::PositiveKnob knobs[] = {
        {"tile_m", s->tile_m},
        {"tile_c", s->tile_c},
        {"tile_h", s->tile_h},
        {"tile_w", s->tile_w},
        {"waves_m", s->waves_m},
        {"waves_c", s->waves_c},
        {"waves_t", s->waves_t},
        {"y_groups", s->y_groups},
    };
    if(!rocke_dnchw::check_positive(knobs, reason, reason_cap))
    {
        return false;
    }
    Derived d = derive(s);
    *derived = d;
    if(d.halo_l > kMaxHalo || d.halo_r > kMaxHalo)
    {
        rocke_spec_set_reasonf(reason, reason_cap, "halo wider than %d columns", kMaxHalo);
        return false;
    }
    int tw = s->tile_w;
    if(tw < kRun || (tw & (tw - 1)) != 0)
    {
        rocke_spec_set_reasonf(reason, reason_cap, "tile_w %d must be a power of two >= 8", tw);
        return false;
    }
    if(s->tile_h < 1 || (s->tile_h * tw) % kAk != 0)
    {
        rocke_spec_set_reason(
            reason, reason_cap, "tile_h * tile_w must be a positive multiple of 32");
        return false;
    }
    if(s->y_groups < 1 || p->KH % s->y_groups != 0)
    {
        rocke_spec_set_reasonf(
            reason, reason_cap, "y_groups %d must divide KH = %d", s->y_groups, p->KH);
        return false;
    }
    if(s->waves_t < 1 || d.wg_taps % s->waves_t != 0)
    {
        rocke_spec_set_reasonf(
            reason, reason_cap, "waves_t %d must divide the %d taps", s->waves_t, d.wg_taps);
        return false;
    }
    int tpw = d.taps_per_wave, kw = p->KW;
    if((tpw % kw != 0) && (kw % tpw != 0))
    {
        rocke_spec_set_reason(
            reason, reason_cap, "taps per wave must be a multiple or a divisor of KW");
        return false;
    }
    long long total_k = rocke_direct_conv_problem_total_k(p);
    long long cc = d.cc, kk = d.kk;
    long long k_rem = kk % s->tile_m, c_rem = cc % s->tile_c;
    bool ct = s->c_tail || s->c_mask;
    bool epi_lds_ = s->epilogue != NULL && strcmp(s->epilogue, "lds") == 0;
    if(s->tile_m % (s->waves_m * kAtom) != 0 || (k_rem && !ct))
    {
        rocke_spec_set_reason(
            reason, reason_cap, "tile_m must divide K and be a multiple of waves_m*16");
        return false;
    }
    if(s->tile_c % (s->waves_c * kAtom) != 0 || (c_rem && !ct))
    {
        rocke_spec_set_reason(
            reason, reason_cap, "tile_c must divide C and be a multiple of waves_c*16");
        return false;
    }
    if(s->c_mask)
    {
        long long n_t = (long long)p->KH * p->KW;
        if(s->c_tail)
        {
            rocke_spec_set_reason(reason, reason_cap, "c_mask and c_tail are exclusive");
            return false;
        }
        if(cc % kRun == 0 && kk % kRun == 0)
        {
            rocke_spec_set_reasonf(reason,
                                   reason_cap,
                                   "c_mask binaries serve C or K %% %d != 0 only (K %lld, C %lld)",
                                   kRun,
                                   kk,
                                   cc);
            return false;
        }
        if(!s->atomic)
        {
            rocke_spec_set_reason(reason, reason_cap, "c_mask needs the atomic epilogue");
            return false;
        }
        if(epi_lds_ && (cc * n_t) % 2 != 0)
        {
            rocke_spec_set_reason(
                reason, reason_cap, "c_mask: the lds epilogue needs C * KH * KW even");
            return false;
        }
        if((total_k * cc * n_t) % 2 != 0)
        {
            /* The last packed atomic would reach past dW. */
            rocke_spec_set_reason(reason, reason_cap, "c_mask: K * C * KH * KW must be even");
            return false;
        }
    }
    if(s->c_tail)
    {
        if(!k_rem && !c_rem)
        {
            rocke_spec_set_reasonf(
                reason,
                reason_cap,
                "c_tail binaries serve K %% tile_m or C %% tile_c != 0 only (K %lld, C %lld)",
                kk,
                cc);
            return false;
        }
        if(cc % kRun != 0 || kk % kRun != 0)
        {
            /* Whole staging groups per channel tail. */
            rocke_spec_set_reasonf(
                reason, reason_cap, "c_tail: C and K must be multiples of %d", kRun);
            return false;
        }
        if(!epi_lds_)
        {
            rocke_spec_set_reason(reason, reason_cap, "c_tail needs the lds epilogue");
            return false;
        }
    }
    int g = s->stage_group;
    if((g != 4 && g != 8) || s->tile_c % g != 0)
    {
        rocke_spec_set_reason(reason, reason_cap, "stage_group must be 4 or 8 and divide tile_c");
        return false;
    }
    if(s->lds_pad < 0 || s->lds_pad % g != 0)
    {
        rocke_spec_set_reason(
            reason, reason_cap, "lds_pad must be a non-negative multiple of stage_group");
        return false;
    }
    if(cc % 2 != 0 && !s->c_mask)
    {
        rocke_spec_set_reason(reason, reason_cap, "C must be even (packed 16-bit dW atomics)");
        return false;
    }
    if(d.acc_vgprs > 256)
    {
        rocke_spec_set_reasonf(
            reason, reason_cap, "%lld accumulator registers per lane (max 256)", d.acc_vgprs);
        return false;
    }
    if(d.threads > 1024)
    {
        rocke_spec_set_reason(reason, reason_cap, "too many threads");
        return false;
    }
    if(s->waves_per_eu < 0)
    {
        rocke_spec_set_reason(reason, reason_cap, "waves_per_eu must be >= 0");
        return false;
    }
    bool epi_lds = strcmp(s->epilogue, "lds") == 0;
    bool epi_direct = strcmp(s->epilogue, "direct") == 0;
    if(!epi_lds && !epi_direct)
    {
        rocke_spec_set_reasonf(
            reason, reason_cap, "epilogue '%s' must be 'lds' or 'direct'", s->epilogue);
        return false;
    }
    if(epi_lds && s->y_groups != 1)
    {
        rocke_spec_set_reason(reason, reason_cap, "the lds epilogue needs y_groups == 1");
        return false;
    }
    bool kmap_row = strcmp(s->kmap, "row") == 0;
    bool kmap_2row = strcmp(s->kmap, "2row") == 0;
    if(!kmap_row && !kmap_2row)
    {
        rocke_spec_set_reasonf(reason, reason_cap, "kmap '%s' must be 'row' or '2row'", s->kmap);
        return false;
    }
    if(kmap_2row && (s->tile_w % 16 != 0 || s->tile_h % 2 != 0))
    {
        rocke_spec_set_reason(
            reason, reason_cap, "kmap '2row' needs tile_w % 16 == 0 and an even tile_h");
        return false;
    }
    if((s->lds_buffers != 1 && s->lds_buffers != 2) || (s->lds_buffers == 2 && !s->prefetch))
    {
        rocke_spec_set_reason(reason, reason_cap, "lds_buffers must be 1, or 2 with prefetch");
        return false;
    }
    if(!s->atomic && !epi_lds)
    {
        rocke_spec_set_reason(reason, reason_cap, "atomic=False needs the lds epilogue");
        return false;
    }
    if(s->two_stage && !s->atomic)
    {
        rocke_spec_set_reason(
            reason, reason_cap, "two_stage adds into the fp32 workspace: needs atomic");
        return false;
    }
    if(s->lds_wpad < 0)
    {
        rocke_spec_set_reason(reason, reason_cap, "lds_wpad must be >= 0");
        return false;
    }
    bool order_row = strcmp(s->mfma_order, "row") == 0;
    bool order_ks = strcmp(s->mfma_order, "ks") == 0;
    if(!order_row && !order_ks)
    {
        rocke_spec_set_reasonf(
            reason, reason_cap, "mfma_order '%s' must be 'row' or 'ks'", s->mfma_order);
        return false;
    }
    const long long eb = 2;
    /* Masked loads add a per-channel soffset to the OOB base. */
    if(rocke_dnchw::max_operand_bytes(p, eb) + eb * s->stage_group * p->H * p->W + 64 > kOobBase)
    {
        rocke_spec_set_reason(
            reason, reason_cap, "tensors must fit below the masked-access offset");
        return false;
    }
    return true;
}

} // namespace

extern "C" rocke_direct_nchw_wgrad_spec_t rocke_direct_nchw_wgrad_spec_default(void)
{
    rocke_direct_nchw_wgrad_spec_t s;
    memset(&s, 0, sizeof(s));
    s.problem = rocke_direct_conv_problem_default();
    s.name = "conv_direct_nchw_wgrad";
    s.tile_m = 64;
    s.tile_c = 64;
    s.tile_h = 4;
    s.tile_w = 32;
    s.waves_m = 2;
    s.waves_c = 2;
    s.waves_t = 1;
    s.y_groups = 1;
    s.stage_group = 4;
    s.lds_pad = 8;
    s.waves_per_eu = 0;
    s.mfma_order = "row";
    s.prefetch = true;
    s.xcd_remap = true;
    s.epilogue = "lds";
    s.kmap = "row";
    s.lds_wpad = 0;
    s.lds_buffers = 1;
    s.atomic = true;
    s.w_tail = false;
    s.c_tail = false;
    s.c_mask = false;
    s.grouped = false;
    s.two_stage = false;
    s.pp = false;
    s.pp_depth = 2;
    s.pp_pong = true;
    return s;
}

extern "C" rocke_status_t rocke_direct_nchw_wgrad_kernel_name(
    const rocke_direct_nchw_wgrad_spec_t* s, char* out, size_t out_cap)
{
    if(s == NULL)
    {
        return ROCKE_ERR_VALUE;
    }
    const rocke_direct_conv_problem_t* p = &s->problem;
    /* The problem extents are kernargs: only the baked geometry is named. */
    char f[64], dil[32], t[64], sz[32], w[32], g[32], pad[32], yg[32], wpe[32], wp[32], pp[32];
    snprintf(f, sizeof f, "f%dx%ds%dp%d", p->KH, p->KW, p->stride, p->PAD);
    dil[0] = '\0';
    if(p->dil_h != 1 || p->dil_w != 1)
    {
        snprintf(dil, sizeof dil, "d%dx%d", p->dil_h, p->dil_w);
    }
    snprintf(t, sizeof t, "t%dx%d", s->tile_m, s->tile_c);
    snprintf(sz, sizeof sz, "s%dx%d", s->tile_h, s->tile_w);
    snprintf(w, sizeof w, "w%dx%dx%d", s->waves_m, s->waves_c, s->waves_t);
    snprintf(g, sizeof g, "g%d", s->stage_group);
    snprintf(pad, sizeof pad, "p%d", s->lds_pad);
    yg[0] = '\0';
    if(s->y_groups > 1)
    {
        snprintf(yg, sizeof yg, "yg%d", s->y_groups);
    }
    wpe[0] = '\0';
    if(s->waves_per_eu)
    {
        snprintf(wpe, sizeof wpe, "wpe%d", s->waves_per_eu);
    }
    wp[0] = '\0';
    if(s->lds_wpad)
    {
        snprintf(wp, sizeof wp, "wp%d", s->lds_wpad);
    }
    pp[0] = '\0';
    if(s->pp)
    {
        snprintf(pp, sizeof pp, "pp%d%s", s->pp_depth, s->pp_pong ? "h" : "");
    }
    const char* parts[] = {
        f,
        dil,
        t,
        sz,
        w,
        g,
        pad,
        yg,
        wpe,
        strcmp(s->mfma_order, "ks") == 0 ? "oks" : "",
        s->prefetch ? "" : "nopf",
        s->xcd_remap ? "" : "noxcd",
        strcmp(s->epilogue, "lds") == 0 ? "" : "edir",
        strcmp(s->kmap, "2row") == 0 ? "k2r" : "",
        wp,
        s->lds_buffers == 2 ? "db" : "",
        s->atomic ? "" : "st",
        s->two_stage ? "ts" : "",
        s->w_tail ? "wt" : "",
        s->c_tail ? "ct" : "",
        s->c_mask ? "cm" : "",
        s->grouped ? "gr" : "",
        pp,
        problem_is_bf16(p) ? "bf16" : "",
    };
    return rocke_kernel_name_join(
        s->name, parts, sizeof(parts) / sizeof(parts[0]), NULL, NULL, 0, out, out_cap, NULL);
}

extern "C" bool rocke_direct_nchw_wgrad_is_valid_spec(const rocke_direct_nchw_wgrad_spec_t* s,
                                                      const char* arch,
                                                      char* reason,
                                                      size_t reason_cap)
{
    if(s == NULL)
    {
        rocke_spec_set_reason(reason, reason_cap, "null spec");
        return false;
    }
    if(arch == NULL)
    {
        arch = "gfx950";
    }
    const rocke_arch_target_t* target = rocke_arch_target_from_gfx(arch);
    if(target == NULL)
    {
        rocke_spec_set_reasonf(reason, reason_cap, "unknown arch %s", arch);
        return false;
    }
    Derived d{};
    if(!validate_host(s, &d, reason, reason_cap))
    {
        return false;
    }
    /* The 16x16x32 MFMA, or (gfx942) two 16x16x16 per K=32 step. */
    if(!rocke_dnchw::k32_mfma_check(target, arch, problem_is_bf16(&s->problem), reason, reason_cap))
    {
        return false;
    }
    if(target->wave_size != kWave)
    {
        rocke_spec_set_reasonf(reason, reason_cap, "needs wave64 (absent on %s)", arch);
        return false;
    }
    if(!rocke_dnchw::nchw_wgrad_arch_check(arch, reason, reason_cap))
    {
        return false;
    }
    if(s->pp && !rocke_dnchw::async_lds_has_dwords(target, 1))
    {
        rocke_spec_set_reasonf(
            reason, reason_cap, "pp needs buffer_load ... lds (absent on %s)", arch);
        return false;
    }
    if(d.threads > rocke_arch_max_threads_per_block(target))
    {
        rocke_spec_set_reasonf(reason, reason_cap, "%lld threads exceed the arch limit", d.threads);
        return false;
    }
    if(!rocke_dnchw::lds_fits(target, d.lds_bytes))
    {
        rocke_spec_set_reasonf(
            reason, reason_cap, "LDS %lld B exceeds %d B", d.lds_bytes, target->lds_capacity_bytes);
        return false;
    }
    return true;
}

namespace
{

/* kstep_origin(spec, ks): build-time (row, col) of k step ks (lane group 0's
 * first position). */
std::pair<int, int> kstep_origin(const rocke_direct_nchw_wgrad_spec_t* s, int ks)
{
    int tw = s->tile_w;
    if(strcmp(s->kmap, "2row") == 0)
    {
        int halves = tw / 16;
        return {ks / halves, 16 * (ks % halves)};
    }
    if(tw >= kAk)
    {
        return {(ks * kAk) / tw, (ks * kAk) % tw};
    }
    return {ks * (kAk / tw), 0};
}

/* One dY staging unit: (src, row, v, dst, in_tile). */
struct DyUnit
{
    V src, row, v, dst, in_tile;
};

/* One X staging unit (body or halo): see the Python tuple
 * (src, wr, kind, elems, dsts, width, in_tile); `kind` is `v` (a Value) for a
 * body unit, `(side, wofs)` (host-only) for a halo unit. */
struct XUnit
{
    V src, wr;
    bool is_halo;
    V v; /* body only */
    char side; /* halo only */
    int wofs; /* halo only */
    std::vector<int> elems;
    std::vector<V> dsts;
    int width;
    V in_tile;
};

rocke_kernel_def_t* build_kernel(rocke_ir_builder_t* b,
                                 const rocke_direct_nchw_wgrad_spec_t* spec,
                                 const Derived& d,
                                 const rocke_arch_target_t* target)
{
    Em e{b};
    const rocke_direct_conv_problem_t* p = &spec->problem;
    const char* dtype = p->dtype;
    bool bf16 = problem_is_bf16(p);
    const rocke_type_t* io = rocke_dconv_io_type(b, dtype);
    const int EB = 2;
    const int S = p->stride, Pd = p->PAD;
    const int PW = rocke_direct_conv_problem_pad_w(p);
    const int KW = p->KW;
    /* Dilation: tap (y, x) at window offset (y*DH, x*DW). */
    const int DH = p->dil_h, DW = p->dil_w;
    const int T = p->KH * KW;
    const int YG = d.rows_per_group;
    const int TM = spec->tile_m, TC = spec->tile_c, TH = spec->tile_h, TW = spec->tile_w;
    const int G = spec->stage_group;
    const int THREADS = static_cast<int>(d.threads); /* validated */
    const int MT_W = d.mt_w, CT_W = d.ct_w, TPW = d.taps_per_wave;
    /* LDS_W is the window's row stride in positions (lds_w + lds_wpad).
     * Validated: both fit the LDS, so they fit an int. */
    const int LDS_H = d.lds_h, LDS_W = static_cast<int>(d.lds_w_stride),
              CS = static_cast<int>(d.c_stride);
    const int DYS = d.dy_stride;
    const int HALO_L = d.halo_l, HALO_R = d.halo_r;
    const int KSTEPS = d.k_steps;
    const bool WT = spec->w_tail;
    /* c_mask runs the c_tail grid and masks, plus per-channel X masks. */
    const bool CM = spec->c_mask;
    const bool CT = spec->c_tail || CM;
    const bool GR = spec->grouped;

    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", THREADS);
    if(spec->waves_per_eu)
    {
        const int64_t wpe[2] = {spec->waves_per_eu, 8};
        rocke_attr_set_int_list(b, &b->kernel->attrs, "waves_per_eu", wpe, 2);
    }

    rocke_param_opts_t ro;
    memset(&ro, 0, sizeof(ro));
    ro.noalias = ro.noalias_set = true;
    ro.readonly = ro.readonly_set = true;
    ro.align = 16;
    ro.align_set = true;
    rocke_param_opts_t wo_opts;
    memset(&wo_opts, 0, sizeof(wo_opts));
    wo_opts.noalias = wo_opts.noalias_set = true;
    wo_opts.align = 4;
    wo_opts.align_set = true;
    V dY = rocke_b_param(b, "dY", rocke_ptr_type(b, io, "global"), &ro);
    V X = rocke_b_param(b, "X", rocke_ptr_type(b, io, "global"), &ro);
    const bool TS = spec->two_stage;
    /* two_stage: dW is the fp32 KCYX workspace (Stage 1 of a two-stage launch). */
    V dW = rocke_b_param(b, "dW", rocke_ptr_type(b, TS ? rocke_f32() : io, "global"), &wo_opts);
    V dY_bytes = rocke_b_param(b, "dY_bytes", rocke_i32(), NULL);
    V X_bytes = rocke_b_param(b, "X_bytes", rocke_i32(), NULL);
    V split = rocke_b_param(b, "split", rocke_i32(), NULL);
    /* Runtime extents (wave-uniform kernargs, so all the shape math is scalar). */
    V N = rocke_b_param(b, "N", rocke_i32(), NULL);
    V C = rocke_b_param(b, "C", rocke_i32(), NULL);
    V K = rocke_b_param(b, "K", rocke_i32(), NULL);
    V H = rocke_b_param(b, "H", rocke_i32(), NULL);
    V W = rocke_b_param(b, "W", rocke_i32(), NULL);
    V Ho = rocke_b_param(b, "Ho", rocke_i32(), NULL);
    V Wo = rocke_b_param(b, "Wo", rocke_i32(), NULL);
    /* Magic-division pairs of the tile counts along Wo / Ho (host-computed). */
    V nwt_m = rocke_b_param(b, "nwt_magic", rocke_i32(), NULL);
    V nwt_s = rocke_b_param(b, "nwt_shift", rocke_i32(), NULL);
    V nht_m = rocke_b_param(b, "nht_magic", rocke_i32(), NULL);
    V nht_s = rocke_b_param(b, "nht_shift", rocke_i32(), NULL);
    /* The device's XCD count, for the block remap. */
    V num_xcds = rocke_b_param(b, "num_xcds", rocke_i32(), NULL);
    /* Image strides span every group; C / K below are per group (grouped). */
    V C_img = C, K_img = K;
    V n_groups = NULL;
    if(GR)
    {
        n_groups = rocke_b_param(b, "groups", rocke_i32(), NULL);
        C = e.div(C_img, n_groups);
        K = e.div(K_img, n_groups);
    }

    V c0 = e.ci(0), c1 = e.ci(1);
    V HW = e.mul(H, W);
    V HoWo = e.mul(Ho, Wo);
    V NHT = e.cdivi(Ho, TH);
    V NWT = e.cdivi(Wo, TW);
    V nt1 = e.mul(NHT, NWT);
    V N_TILES = e.mul(N, nt1);
    /* The (c x y-group, k) tile grid of DirectNchwWgradSpec.grid. */
    V GX, GY;
    if(CT)
    {
        V gx1 = e.cdivi(C, TC);
        GX = e.muli(gx1, spec->y_groups);
        GY = e.cdivi(K, TM);
    }
    else
    {
        V gx1 = e.divi(C, TC);
        GX = e.muli(gx1, spec->y_groups);
        GY = e.divi(K, TM);
    }
    V GYG = NULL;
    if(GR)
    {
        /* Group-major k tiles: tile by of group by / (k tiles of one). */
        GYG = GY;
        GY = e.mul(GYG, n_groups);
    }
    V oob = e.ci(kOobBase);
    V dy_rsrc = rocke_b_buffer_rsrc(b, dY, dY_bytes);
    V x_rsrc = rocke_b_buffer_rsrc(b, X, X_bytes);

    int NBUF = spec->lds_buffers;
    long long XB = d.x_buf_stride, DB = d.dy_buf_stride;
    long long x_alloc = (long long)NBUF * XB;
    if(d.epi_elems > x_alloc)
    {
        x_alloc = d.epi_elems;
    }
    int x_shape[2] = {1, (int)x_alloc};
    int dy_shape[2] = {1, (int)(NBUF * DB)};
    V x_lds = rocke_b_smem_alloc(b, io, x_shape, 2, "lds_x");
    V dy_lds = rocke_b_smem_alloc(b, io, dy_shape, 2, "lds_dy");
    V x_dump = e.ci(d.lds_x_elems);
    V dy_dump = e.ci(d.lds_dy_elems);

    V tid = rocke_b_thread_id_x(b);
    V lane = e.mod(tid, e.ci(kWave));
    V wave_id = rocke_b_readfirstlane(b, e.div(tid, e.ci(kWave)));
    V wave_m = e.mod(wave_id, e.ci(spec->waves_m));
    V rest_w = e.div(wave_id, e.ci(spec->waves_m));
    V wave_c = e.mod(rest_w, e.ci(spec->waves_c));
    V wave_t = e.div(rest_w, e.ci(spec->waves_c));

    V bx, by, z;
    if(spec->xcd_remap)
    {
        /* 1-D grid: each XCD gets a contiguous run of logical block ids. */
        V n_xy = e.mul(GX, GY);
        V lin = rocke_b_block_id_x(b);
        V n_blocks = e.mul(split, n_xy);
        V xcd = e.mod(lin, num_xcds);
        V pos = e.div(lin, num_xcds);
        V per_x = e.div(n_blocks, num_xcds);
        V rem = e.mod(n_blocks, num_xcds);
        V lin1 = e.mul(xcd, per_x);
        V lin2 = e.smin(xcd, rem);
        V lin3 = e.add(lin1, lin2);
        lin = e.add(lin3, pos);
        bx = e.mod(lin, GX);
        V rest = e.div(lin, GX);
        by = e.mod(rest, GY);
        z = e.div(rest, GY);
    }
    else
    {
        bx = rocke_b_block_id_x(b);
        by = rocke_b_block_id_y(b);
        z = rocke_b_block_id_z(b);
    }
    V c_tile, y0;
    if(spec->y_groups > 1)
    {
        V y_grp = e.mod(bx, e.ci(spec->y_groups));
        c_tile = e.div(bx, e.ci(spec->y_groups));
        y0 = e.muli(y_grp, YG);
    }
    else
    {
        c_tile = bx;
        y0 = c0;
    }
    V grp = NULL, g_k0 = NULL, dy_g = NULL, x_g = NULL;
    if(GR)
    {
        grp = e.div(by, GYG);
        by = e.mod(by, GYG);
        g_k0 = e.mul(grp, K); /* the group's first output channel */
        /* The group's dY / X channel planes. */
        dy_g = e.mul(g_k0, HoWo);
        V xg1 = e.mul(grp, C);
        x_g = e.mul(xg1, HW);
    }
    V m_base = e.muli(by, TM);
    V c_base = e.mul(c_tile, e.ci(TC));

    /* ---- spatial-tile slice of this split ---------------------------- */
    V tsub = e.sub(split, c1);
    V tadd = e.add(N_TILES, tsub);
    V per = e.div(tadd, split);
    V t_lo = e.mul(z, per);
    V tadd2 = e.add(t_lo, per);
    V t_hi = e.smin(tadd2, N_TILES);

    /* ---- staging units ------------------------------------------------ */
    auto passes = [&](int n_units) {
        std::vector<std::pair<V, V>> out;
        int npass = cdiv(n_units, THREADS);
        for(int j = 0; j < npass; ++j)
        {
            V u = j ? e.add(tid, e.ci(j * THREADS)) : tid;
            V in_tile = NULL;
            if(n_units % THREADS)
            {
                in_tile = e.lt(u, e.ci(n_units));
            }
            out.push_back({u, in_tile});
        }
        return out;
    };

    /* dY units (k, row, v), v fastest. c_tail: per dY unit "channel < K",
     * per X unit "staging group < C"; c_mask: first channel of each X unit. */
    int NVY = TW / kRun;
    std::vector<DyUnit> dy_units;
    std::vector<V> dy_kok, x_cok, x_c0;
    for(const auto& up : passes(TM * TH * NVY))
    {
        V u = up.first, in_tile = up.second;
        V v = e.mod(u, e.ci(NVY));
        V r2 = e.div(u, e.ci(NVY));
        V row = e.mod(r2, e.ci(TH));
        V k = e.div(r2, e.ci(TH));
        /* Loop-invariant part of the element offset: channel, row and run. */
        V s1 = e.add(m_base, k);
        V s2 = e.mul(s1, HoWo);
        V s3 = e.mul(row, Wo);
        V s4 = e.add(s2, s3);
        V s5 = e.muli(v, kRun);
        V src = e.add(s4, s5);
        V dstX = e.muli(k, DYS);
        V dstY = e.muli(row, TW);
        V dstZ = e.muli(v, kRun);
        V dstW = e.add(dstY, dstZ);
        V dst = e.add(dstX, dstW);
        if(in_tile != NULL)
        {
            dst = e.select(in_tile, dst, dy_dump);
        }
        if(CT)
        {
            V kc = e.add(m_base, k);
            dy_kok.push_back(e.lt(kc, K));
        }
        dy_units.push_back({src, row, v, dst, in_tile});
    }

    /* X body units (cg, wr, v), v fastest. Wide halos: runs v in
     * [0, NL + NVX + NR) from column S*wo0 - 8*NL at LDS column 8*v; the
     * unit's run index is then v - NL. */
    int NVX = S * TW / kRun;
    int NCG = TC / G;
    const bool WIDE = d.wide_halo;
    const int NL = d.halo_runs_l, NR = d.halo_runs_r;
    const int NVW = WIDE ? NVX + NL + NR : NVX;
    std::vector<XUnit> x_body;
    for(const auto& up : passes(NCG * LDS_H * NVW))
    {
        V u = up.first, in_tile = up.second;
        V v = e.mod(u, e.ci(NVW));
        V r2 = e.div(u, e.ci(NVW));
        V cg = e.mod(r2, e.ci(NCG));
        V wr = e.div(r2, e.ci(NCG));
        V vv = WIDE ? e.subi(v, NL) : v;
        V p1 = e.muli(cg, G);
        V p2 = e.add(c_base, p1);
        V p3 = e.mul(p2, HW);
        V p4 = e.mul(wr, W);
        V p5 = e.add(p3, p4);
        V p6 = e.muli(vv, kRun);
        V src = e.add(p5, p6);
        V q1 = e.muli(wr, LDS_W);
        V q4;
        if(WIDE)
        {
            q4 = e.muli(v, kRun);
        }
        else
        {
            V q2 = e.muli(v, kRun);
            V q3 = e.ci(HALO_L);
            q4 = e.add(q2, q3);
        }
        V q5 = e.add(q1, q4);
        V q7 = e.muli(q5, CS);
        V q8 = e.muli(cg, G);
        V dst0 = e.add(q7, q8);
        V step = NULL;
        if(in_tile != NULL)
        {
            dst0 = e.select(in_tile, dst0, x_dump);
            step = e.select(in_tile, e.ci(CS), c0);
        }
        std::vector<int> elems;
        std::vector<V> dsts;
        for(int ee = 0; ee < kRun; ++ee)
        {
            V dd;
            if(ee == 0)
            {
                dd = dst0;
            }
            else if(step == NULL)
            {
                dd = e.addi(dst0, ee * CS);
            }
            else
            {
                dd = e.add(dst0, e.muli(step, ee));
            }
            elems.push_back(ee);
            dsts.push_back(dd);
        }
        if(CT)
        {
            V cf1 = e.muli(cg, G);
            V c_first = e.add(c_base, cf1);
            x_cok.push_back(e.lt(c_first, C));
            if(CM)
            {
                x_c0.push_back(c_first);
            }
        }
        x_body.push_back({src, wr, false, vv, 0, 0, elems, dsts, kRun, in_tile});
    }

    /* X halo units (cg, wr) per side: aligned loads, only the |d| columns
     * next to the body are written. */
    std::vector<XUnit> x_halo;
    std::vector<V> x_halo_cok, x_halo_c0;
    struct Side
    {
        char ch;
        int h;
    };
    for(const Side& side : {Side{'l', HALO_L}, Side{'r', HALO_R}})
    {
        if(!side.h || WIDE)
        {
            continue;
        }
        int hv = halo_vec(side.h);
        for(const auto& up : passes(NCG * LDS_H))
        {
            V u = up.first, in_tile = up.second;
            V cg = e.mod(u, e.ci(NCG));
            V wr = e.div(u, e.ci(NCG));
            V r1 = e.muli(cg, G);
            V r2 = e.add(c_base, r1);
            V r3 = e.mul(r2, HW);
            V r4 = e.mul(wr, W);
            V src = e.add(r3, r4);
            std::vector<int> elems;
            int col0, wofs;
            if(side.ch == 'l')
            {
                for(int i = hv - side.h; i < hv; ++i)
                {
                    elems.push_back(i);
                }
                col0 = 0;
                wofs = -hv;
            }
            else
            {
                for(int i = 0; i < side.h; ++i)
                {
                    elems.push_back(i);
                }
                col0 = HALO_L + S * TW;
                wofs = S * TW;
            }
            V s1 = e.muli(wr, LDS_W);
            V s2 = e.ci(col0);
            V s3 = e.add(s1, s2);
            V s5 = e.muli(s3, CS);
            V s6 = e.muli(cg, G);
            V base = e.add(s5, s6);
            std::vector<V> dsts;
            for(size_t i = 0; i < elems.size(); ++i)
            {
                V dd = i ? e.addi(base, (int)i * CS) : base;
                if(in_tile != NULL)
                {
                    dd = e.select(in_tile, dd, x_dump);
                }
                dsts.push_back(dd);
            }
            if(CT)
            {
                V cf1 = e.muli(cg, G);
                V c_first = e.add(c_base, cf1);
                x_halo_cok.push_back(e.lt(c_first, C));
                if(CM)
                {
                    x_halo_c0.push_back(c_first);
                }
            }
            x_halo.push_back({src, wr, true, NULL, side.ch, wofs, elems, dsts, hv, in_tile});
        }
    }
    x_cok.insert(x_cok.end(), x_halo_cok.begin(), x_halo_cok.end());
    x_c0.insert(x_c0.end(), x_halo_c0.begin(), x_halo_c0.end());
    /* Per-channel soffsets of the G staging loads of one unit. */
    std::vector<V> x_soff;
    for(int g = 0; g < G; ++g)
    {
        x_soff.push_back(g ? e.mul(HW, e.ci((int64_t)g * EB)) : c0);
    }

    std::vector<XUnit> x_units;
    x_units.reserve(x_body.size() + x_halo.size());
    x_units.insert(x_units.end(), x_body.begin(), x_body.end());
    x_units.insert(x_units.end(), x_halo.begin(), x_halo.end());

    /* do_magic_division_dynamic: umul_hi + add nuw + lshr. */
    auto magic_div = [&](V t, V mul_v, V shift_v) -> V {
        V tmp = rocke_b_umul_hi_i32(b, t, mul_v);
        V summed = rocke_b_add_nuw(b, tmp, t);
        return rocke_b_lshr(b, summed, shift_v);
    };
    auto tile_origin = [&](V t, V* n, V* ho0, V* wo0) {
        V r2 = magic_div(t, nwt_m, nwt_s);
        V tw1 = e.mul(r2, NWT);
        V tw_i = e.sub(t, tw1);
        *n = magic_div(r2, nht_m, nht_s);
        V th1 = e.mul(*n, NHT);
        V th_i = e.sub(r2, th1);
        *ho0 = e.muli(th_i, TH);
        *wo0 = e.muli(tw_i, TW);
    };

    auto issue_loads = [&](V t, std::vector<V>* dys_out, std::vector<V>* xs_out) {
        V n, ho0, wo0;
        tile_origin(t, &n, &ho0, &wo0);
        V live = e.lt(t, t_hi);
        /* dY */
        V dyn1 = e.mul(K_img, HoWo);
        V dy_n = e.mul(n, dyn1);
        if(GR)
        {
            dy_n = e.add(dy_n, dy_g);
        }
        V dyi1 = e.mul(ho0, Wo);
        V dyi2 = e.add(dyi1, wo0);
        V dy_img = e.add(dy_n, dyi2);
        std::vector<V> dys;
        for(size_t ui = 0; ui < dy_units.size(); ++ui)
        {
            const DyUnit& u = dy_units[ui];
            V ho = e.add(ho0, u.row);
            V wo = e.add(wo0, e.muli(u.v, kRun));
            V okv1 = e.lt(ho, Ho);
            V okv2 = e.lt(wo, Wo);
            V okv3 = e.land(okv1, okv2);
            V ok = e.land(live, okv3);
            if(u.in_tile != NULL)
            {
                ok = e.land(ok, u.in_tile);
            }
            if(CT)
            {
                ok = e.land(ok, dy_kok[ui]);
            }
            V ev = e.add(dy_img, u.src);
            V off = e.select(ok, e.muli(ev, EB), oob);
            dys.push_back(rocke_b_buffer_load_vN(b, dy_rsrc, off, c0, io, kRun));
        }
        /* X window: rows h = S*ho0 - P + y0*DH + wr, body columns from S*wo0. */
        V hh1 = e.muli(ho0, S);
        V hh2 = e.subi(hh1, Pd);
        V hy = DH > 1 ? e.muli(y0, DH) : y0;
        V h0 = e.add(hh2, hy);
        V w0 = e.muli(wo0, S);
        /* Image, first window row and first body column (wave-uniform). */
        V xn1 = e.mul(C_img, HW);
        V x_n = e.mul(n, xn1);
        if(GR)
        {
            x_n = e.add(x_n, x_g);
        }
        V xi1 = e.mul(h0, W);
        V xi2 = e.add(x_n, xi1);
        V x_img = e.add(xi2, w0);
        std::vector<V> xs;
        for(size_t ui = 0; ui < x_units.size(); ++ui)
        {
            const XUnit& u = x_units[ui];
            V h = e.add(h0, u.wr);
            V ok = live;
            V okx1 = e.ge(h, c0);
            V okx2 = e.lt(h, H);
            V okx3 = e.land(okx1, okx2);
            ok = e.land(ok, okx3);
            V ev;
            if(!u.is_halo)
            {
                V col = e.muli(u.v, kRun);
                V w = e.add(w0, col);
                ok = e.land(ok, e.lt(w, W));
                if(WIDE)
                {
                    /* the left halo runs */
                    ok = e.land(ok, e.ge(w, c0));
                }
                ev = e.add(x_img, u.src);
            }
            else
            {
                V w = e.addi(w0, u.wofs);
                V wok = u.side == 'l' ? e.ge(w, c0) : e.lt(w, W);
                ok = e.land(ok, wok);
                V evh1 = e.add(x_img, u.src);
                ev = e.addi(evh1, u.wofs);
            }
            if(u.in_tile != NULL)
            {
                ok = e.land(ok, u.in_tile);
            }
            if(CT)
            {
                ok = e.land(ok, x_cok[ui]);
            }
            V off = e.select(ok, e.muli(ev, EB), oob);
            for(int g = 0; g < G; ++g)
            {
                V o = off;
                if(CM && g)
                {
                    /* Channel g of the unit (channel 0: x_cok). */
                    V cg1 = e.addi(x_c0[ui], g);
                    V cg2 = e.lt(cg1, C);
                    o = e.select(cg2, off, oob);
                }
                xs.push_back(rocke_b_buffer_load_vN(b, x_rsrc, o, x_soff[(size_t)g], io, u.width));
            }
        }
        *dys_out = dys;
        *xs_out = xs;
    };

    /* Stage one tile's loads; yo / xo: runtime buffer offsets; t: the tile
     * the loads belong to (w_tail masks). */
    auto commit = [&](const std::vector<V>& dys, const std::vector<V>& xs, V yo, V xo, V t) {
        V w0 = NULL, wo0 = NULL, zero = NULL;
        if(WT)
        {
            /* Columns left in the row from each unit's first load column of
             * tile t; element e is kept only when e < that. */
            V n_, h_;
            tile_origin(t, &n_, &h_, &wo0);
            w0 = e.muli(wo0, S);
            V zv = rocke_b_zero_vec(b, io, 2);
            zero = rocke_b_vec_extract(b, zv, 0);
        }
        for(size_t i = 0; i < dy_units.size(); ++i)
        {
            V dst = dy_units[i].dst;
            V d2 = yo == NULL ? dst : e.add(dst, yo);
            V val = dys[i];
            if(WT)
            {
                V r1 = e.muli(dy_units[i].v, kRun);
                V r2 = e.add(wo0, r1);
                V rem = e.sub(Wo, r2);
                std::vector<V> vals;
                for(int ee = 0; ee < kRun; ++ee)
                {
                    vals.push_back(rocke_b_vec_extract(b, val, ee));
                }
                for(int ee = 0; ee < kRun; ++ee)
                {
                    V ec = e.ci(ee);
                    V keep = e.lt(ec, rem);
                    vals[(size_t)ee] = e.select(keep, vals[(size_t)ee], zero);
                }
                val = rocke_b_vec_pack(b, vals.data(), kRun, io);
            }
            e.smem_store(dy_lds, c0, d2, val, kRun);
        }
        size_t i = 0;
        for(const XUnit& u : x_units)
        {
            std::vector<V> runs(xs.begin() + i, xs.begin() + i + G);
            i += G;
            V rem = NULL;
            if(WT)
            {
                V col;
                if(u.is_halo)
                {
                    col = e.addi(w0, u.wofs);
                }
                else
                {
                    V c1v = e.muli(u.v, kRun);
                    col = e.add(w0, c1v);
                }
                rem = e.sub(W, col);
            }
            for(size_t k = 0; k < u.elems.size(); ++k)
            {
                int elem = u.elems[k];
                std::vector<V> vals;
                for(V r : runs)
                {
                    vals.push_back(rocke_b_vec_extract(b, r, elem));
                }
                if(WT)
                {
                    V ec = e.ci(elem);
                    V keep = e.lt(ec, rem);
                    for(V& v : vals)
                    {
                        v = e.select(keep, v, zero);
                    }
                }
                V vec = rocke_b_vec_pack(b, vals.data(), (int)vals.size(), io);
                V d2 = u.dsts[k];
                if(xo != NULL)
                {
                    d2 = e.add(d2, xo);
                }
                e.smem_store(x_lds, c0, d2, vec, G);
            }
        }
    };

    /* ---- MFMA fragment addresses --------------------------------------- */
    V lane_lo = e.mod(lane, e.ci(kAtom));
    V lane_g = e.div(lane, e.ci(kAtom));
    V lq1 = e.div(lane, e.ci(4));
    V lane_q = e.modi(lq1, 4);
    V lane_c4 = e.mod(lane, e.ci(4));
    V rowg, colg;
    if(strcmp(spec->kmap, "2row") == 0)
    {
        rowg = e.muli(e.mod(lane_g, e.ci(2)), TH / 2);
        colg = e.muli(e.div(lane_g, e.ci(2)), kRun);
    }
    else if(TW >= kAk)
    {
        rowg = c0;
        colg = e.muli(lane_g, kRun);
    }
    else
    {
        V rg1 = e.muli(lane_g, kRun);
        rowg = e.divi(rg1, TW);
        V cg1 = e.muli(lane_g, kRun);
        colg = e.modi(cg1, TW);
    }
    V aA1 = e.muli(wave_m, MT_W * kAtom);
    V aA2 = e.add(aA1, lane_lo);
    V aA3 = e.muli(aA2, DYS);
    V aB1 = e.muli(rowg, TW);
    V aB2 = e.add(aB1, colg);
    V a_base = e.add(aA3, aB2);
    V tap0 = e.muli(wave_t, TPW);
    V y_w = e.div(tap0, e.ci(KW));
    V x_w = e.mod(tap0, e.ci(KW));
    /* The wave's first tap at its dilated window offset. */
    V y_wo = DH > 1 ? e.muli(y_w, DH) : y_w;
    V x_wo = DW > 1 ? e.muli(x_w, DW) : x_w;
    if(d.col_lead)
    {
        x_wo = e.addi(x_wo, d.col_lead);
    }
    /* B (X), transpose reads: lane reads position (group start + rd*4 + q),
     * channels c4*4 .. +3. Without them (gfx942): position group start + j
     * (j in the read's build-time offset), channel lane % 16. */
    const bool TR = target->memory.has_ds_read_tr;
    V bC1 = e.muli(rowg, S);
    V bC2 = e.add(bC1, y_wo);
    V bC3 = e.muli(bC2, LDS_W);
    V bC4 = TR ? e.add(colg, lane_q) : colg;
    V bC5 = e.muli(bC4, S);
    V bC6 = e.add(bC5, x_wo);
    V bC7 = e.add(bC3, bC6);
    V bC8 = e.muli(bC7, CS);
    V bC9 = TR ? e.muli(lane_c4, 4) : lane_lo;
    V bC10 = e.add(bC8, bC9);
    V bC11 = e.muli(wave_c, CT_W * kAtom);
    V b_base = e.add(bC10, bC11);

    /* 16x16x32, or (gfx942) two 16x16x16 over the fragment halves. */
    const rocke_dnchw::K32Mfma mfma(b, target, bf16, io);
    using Frag = rocke_dnchw::K32Mfma::Frag;
    auto acc_i = [&](int mt, int t, int ct) { return (mt * TPW + t) * CT_W + ct; };
    auto trunc = [&](V v) -> V {
        return bf16 ? rocke_b_trunc_f32_to_bf16(b, v) : rocke_b_trunc_f32_to_f16(b, v);
    };

    /* Fragment-read bases of the buffer the MFMAs of this tile read. */
    V cur_a = a_base;
    V cur_b = NULL; /* set to b_base below */

    auto read_a = [&](int ks, int mt) -> Frag {
        auto rc = kstep_origin(spec, ks);
        int off = mt * kAtom * DYS + rc.first * TW + rc.second;
        return mfma.operand(e.smem_load(dy_lds, c0, e.addi(cur_a, off), io, kRun));
    };
    auto read_b = [&](int wrow, int ck, int xx, int ct) -> Frag {
        if(!TR)
        {
            /* Eight 16-bit reads: element j at position group start + j. */
            V elems[kRun];
            for(int j = 0; j < kRun; ++j)
            {
                int off = (wrow * LDS_W + (ck + j) * S + xx) * CS + ct * kAtom;
                V v = e.smem_load(x_lds, c0, e.addi(cur_b, off), io, 1);
                elems[j] = rocke_b_vec_extract(b, v, 0);
            }
            return mfma.pack(elems);
        }
        V frs[2];
        for(int rd = 0; rd < 2; ++rd)
        {
            int off = (wrow * LDS_W + (ck + rd * 4) * S + xx) * CS + ct * kAtom;
            frs[rd] = e.ds_read_tr(x_lds, c0, e.addi(cur_b, off), io);
        }
        return mfma.operand(rocke_b_vec_concat(b, frs[0], frs[1]));
    };

    auto emit_mfmas = [&](std::vector<V>& accs) {
        if(strcmp(spec->mfma_order, "ks") == 0)
        {
            for(int ks = 0; ks < KSTEPS; ++ks)
            {
                std::vector<Frag> a_fr;
                for(int mt = 0; mt < MT_W; ++mt)
                {
                    a_fr.push_back(read_a(ks, mt));
                }
                auto rc = kstep_origin(spec, ks);
                int rk = rc.first, ck = rc.second;
                for(int t = 0; t < TPW; ++t)
                {
                    for(int ct = 0; ct < CT_W; ++ct)
                    {
                        Frag b_fr = read_b(rk * S + t / KW * DH, ck, t % KW * DW, ct);
                        for(int mt = 0; mt < MT_W; ++mt)
                        {
                            int i = acc_i(mt, t, ct);
                            accs[i] = mfma(a_fr[mt], b_fr, accs[i]);
                        }
                    }
                }
            }
            return;
        }
        /* "row": one X fragment per (window row, column phase, tap column, c
         * atom), shared by every (k step, filter row) pair that lands on it. */
        std::map<std::pair<int, int>, Frag> a_fr;
        std::map<std::tuple<int, int, int>, std::vector<std::pair<int, int>>> uses;
        for(int ks = 0; ks < KSTEPS; ++ks)
        {
            auto rc = kstep_origin(spec, ks);
            int rk = rc.first, ck = rc.second;
            for(int t = 0; t < TPW; ++t)
            {
                uses[{rk * S + t / KW * DH, ck, t % KW * DW}].push_back({ks, t});
            }
        }
        for(const auto& kv : uses)
        {
            int wrow = std::get<0>(kv.first), ck = std::get<1>(kv.first),
                xx = std::get<2>(kv.first);
            for(int ct = 0; ct < CT_W; ++ct)
            {
                Frag b_fr = read_b(wrow, ck, xx, ct);
                for(const auto& kst : kv.second)
                {
                    int ks = kst.first, t = kst.second;
                    for(int mt = 0; mt < MT_W; ++mt)
                    {
                        auto key = std::make_pair(ks, mt);
                        if(a_fr.find(key) == a_fr.end())
                        {
                            a_fr[key] = read_a(ks, mt);
                        }
                        int i = acc_i(mt, t, ct);
                        accs[i] = mfma(a_fr[key], b_fr, accs[i]);
                    }
                }
            }
        }
    };

    int n_acc = MT_W * TPW * CT_W;
    std::vector<std::string> names;
    std::vector<V> inits;
    for(int i = 0; i < n_acc; ++i)
    {
        names.push_back("acc" + std::to_string(i));
        inits.push_back(rocke_b_zero_vec_f32(b, 4));
    }
    std::vector<V> dy0, xs0, dy1, xs1;
    size_t n_dy = 0;
    if(spec->prefetch)
    {
        issue_loads(t_lo, &dy0, &xs0);
        n_dy = dy0.size();
        for(size_t i = 0; i < dy0.size(); ++i)
        {
            names.push_back("y" + std::to_string(i));
            inits.push_back(dy0[i]);
        }
        for(size_t i = 0; i < xs0.size(); ++i)
        {
            names.push_back("x" + std::to_string(i));
            inits.push_back(xs0[i]);
        }
    }
    cur_b = b_base;
    if(NBUF == 2)
    {
        /* Prologue: stage tile t_lo into buffer 0, loads of t_lo + 1 in flight. */
        commit(dy0, xs0, NULL, NULL, t_lo);
        issue_loads(e.add(t_lo, c1), &dy1, &xs1);
        names.resize((size_t)n_acc);
        inits.resize((size_t)n_acc);
        for(size_t i = 0; i < dy1.size(); ++i)
        {
            names.push_back("y" + std::to_string(i));
            inits.push_back(dy1[i]);
        }
        for(size_t i = 0; i < xs1.size(); ++i)
        {
            names.push_back("x" + std::to_string(i));
            inits.push_back(xs1[i]);
        }
        n_dy = dy1.size();
        rocke_b_sync_fence(b, "workgroup");
    }

    std::vector<V> accs_out;
    auto body_fn = [&](V tv, const std::vector<V>& carried) -> std::vector<V> {
        std::vector<V> accs(carried.begin(), carried.begin() + n_acc);
        if(NBUF == 2)
        {
            std::vector<V> dys(carried.begin() + n_acc, carried.begin() + n_acc + (int)n_dy);
            std::vector<V> xs(carried.begin() + n_acc + (int)n_dy, carried.end());
            V par = e.land(e.sub(tv, t_lo), c1);
            V nxt = e.sub(c1, par);
            /* Tile tv + 1 into the buffer the previous tile's MFMAs read. */
            V dbv = e.ci(DB);
            V yo_mul = e.mul(nxt, dbv);
            V xbv = e.ci(XB);
            V xo_mul = e.mul(nxt, xbv);
            V t_next = WT ? e.add(tv, c1) : NULL;
            commit(dys, xs, yo_mul, xo_mul, t_next);
            std::vector<V> dyn, xsn;
            issue_loads(e.addi(tv, 2), &dyn, &xsn);
            rocke_b_sched_barrier(b, 0);
            cur_a = e.add(a_base, e.mul(par, e.ci(DB)));
            cur_b = e.add(b_base, e.mul(par, e.ci(XB)));
            emit_mfmas(accs);
            rocke_b_s_waitcnt(b, -1, 0, -1);
            rocke_b_s_barrier_bare(b);
            std::vector<V> out = accs;
            out.insert(out.end(), dyn.begin(), dyn.end());
            out.insert(out.end(), xsn.begin(), xsn.end());
            return out;
        }
        std::vector<V> dys, xs;
        if(spec->prefetch)
        {
            dys.assign(carried.begin() + n_acc, carried.begin() + n_acc + (int)n_dy);
            xs.assign(carried.begin() + n_acc + (int)n_dy, carried.end());
        }
        else
        {
            issue_loads(tv, &dys, &xs);
        }
        rocke_b_sync_fence(b, "workgroup");
        commit(dys, xs, NULL, NULL, tv);
        rocke_b_sync_fence(b, "workgroup");
        if(spec->prefetch)
        {
            std::vector<V> dyn, xsn;
            issue_loads(e.add(tv, c1), &dyn, &xsn);
            rocke_b_sched_barrier(b, 0);
            emit_mfmas(accs);
            std::vector<V> out = accs;
            out.insert(out.end(), dyn.begin(), dyn.end());
            out.insert(out.end(), xsn.begin(), xsn.end());
            return out;
        }
        emit_mfmas(accs);
        return accs;
    };
    std::vector<V> loop_results = e.for_iter(t_lo, t_hi, c1, names, inits, "tile", body_fn);
    if(loop_results.size() < (size_t)n_acc)
    {
        return NULL;
    }
    accs_out.assign(loop_results.begin(), loop_results.begin() + n_acc);

    /* ---- epilogue: packed 16-bit atomics into KCYX dW --------------------- */
    V t0 = e.add(e.muli(y0, KW), tap0);

    auto pairs_for = [&](int par) {
        std::vector<int> out;
        for(int s = -1; s < TPW; ++s)
        {
            if((par + s) % 2 == 0)
            {
                out.push_back(s);
            }
        }
        return out;
    };
    std::vector<int> p0v = pairs_for(0), p1v = pairs_for(1);
    size_t n_pairs = std::max(p0v.size(), p1v.size());
    std::vector<bool> pad0(n_pairs, false), pad1(n_pairs, false);
    for(size_t i = p0v.size(); i < n_pairs; ++i)
    {
        pad0[i] = true;
    }
    for(size_t i = p1v.size(); i < n_pairs; ++i)
    {
        pad1[i] = true;
    }
    int p0_first = p0v.empty() ? 0 : p0v[0];
    int p1_first = p1v.empty() ? 0 : p1v[0];
    while(p0v.size() < n_pairs)
    {
        p0v.push_back(p0_first);
    }
    while(p1v.size() < n_pairs)
    {
        p1v.push_back(p1_first);
    }

    V zero16 = rocke_b_vec_extract(b, rocke_b_zero_vec(b, io, 2), 0);
    V has_work = e.lt(t_lo, t_hi);
    V dw_rsrc = NULL;
    if(!spec->atomic)
    {
        V dwb1 = e.mul(K_img, C);
        V dwb2 = e.muli(dwb1, (int64_t)EB * T);
        dw_rsrc = rocke_b_buffer_rsrc(b, dW, dwb2);
    }
    V ct_lim = NULL;
    if(CT)
    {
        ct_lim = e.muli(C, T); /* KCYX elements of one k */
    }

    auto atomic_add = [&](V idx, V pk) {
        if(!spec->atomic)
        {
            rocke_b_buffer_store_vN(b, dw_rsrc, e.mul(idx, e.ci(EB)), c0, pk);
            return;
        }
        if(bf16)
        {
            rocke_b_global_atomic_add_pk_bf16(b, dW, idx, pk, "monotonic");
        }
        else
        {
            rocke_b_global_atomic_add_pk_f16(b, dW, idx, pk, "monotonic");
        }
    };

    /* The packed atomics of one lane's (k, c) tap run ("direct" epilogue):
     * dword-aligned pairs, the pairing picked by the parity `odd`. */
    auto direct_pairs = [&](const std::vector<V>& vals, V odd, V flat0) {
        auto vv = [&](int t) -> V { return (t >= 0 && t < TPW) ? vals[(size_t)t] : zero16; };
        for(size_t q = 0; q < n_pairs; ++q)
        {
            int s0 = p0v[q], s1 = p1v[q];
            V lo = e.select(odd, pad1[q] ? zero16 : vv(s1), pad0[q] ? zero16 : vv(s0));
            V hi = e.select(odd, pad1[q] ? zero16 : vv(s1 + 1), pad0[q] ? zero16 : vv(s0 + 1));
            V idxHi = e.addi(flat0, s1);
            V idxLo = e.addi(flat0, s0);
            V idx = e.select(odd, idxHi, idxLo);
            V pk[2] = {lo, hi};
            atomic_add(idx, rocke_b_vec_pack(b, pk, 2, io));
        }
    };

    e.if_(has_work, [&]() {
        V m_wave = e.add(m_base, e.muli(wave_m, MT_W * kAtom));
        if(strcmp(spec->epilogue, "lds") == 0)
        {
            int WG_T = d.wg_taps;
            int WC16 = spec->waves_c * kAtom;
            int RUN_D = kAtom * WG_T / 2;
            int n_dw = spec->waves_m * kAtom * spec->waves_c * RUN_D;
            V row0a = e.muli(wave_m, kAtom);
            V row0b = e.muli(lane_g, 4);
            V row0 = e.add(row0a, row0b);
            V col = e.add(e.muli(wave_c, kAtom), lane_lo);
            for(int mt = 0; mt < MT_W; ++mt)
            {
                for(int ct = 0; ct < CT_W; ++ct)
                {
                    rocke_b_sync_fence(b, "workgroup");
                    for(int i = 0; i < 4; ++i)
                    {
                        V bi1 = e.addi(row0, i);
                        V bi2 = e.muli(bi1, WC16);
                        V bi3 = e.add(bi2, col);
                        V bi4 = e.muli(bi3, WG_T);
                        V base_i = e.add(bi4, tap0);
                        for(int t = 0; t < TPW; ++t)
                        {
                            if(TS)
                            {
                                /* f32 slab: element j at 16-bit index 2j. */
                                V v = rocke_b_vec_extract(b, accs_out[acc_i(mt, t, ct)], i);
                                V si = e.muli(e.addi(base_i, t), 2);
                                e.smem_store_f32(x_lds, c0, si, v, 1);
                                continue;
                            }
                            V v = trunc(rocke_b_vec_extract(b, accs_out[acc_i(mt, t, ct)], i));
                            e.smem_store(x_lds, c0, e.addi(base_i, t), v, 1);
                        }
                    }
                    rocke_b_sync_fence(b, "workgroup");
                    int n_passes = cdiv(n_dw, THREADS);
                    for(int j = 0; j < n_passes; ++j)
                    {
                        V dd = j ? e.add(tid, e.ci(j * THREADS)) : tid;
                        V seg = e.div(dd, e.ci(RUN_D));
                        V off = e.mod(dd, e.ci(RUN_D));
                        V row = e.div(seg, e.ci(spec->waves_c));
                        V wcb = e.mod(seg, e.ci(spec->waves_c));
                        V l1 = e.muli(row, WC16);
                        V l2 = e.muli(wcb, kAtom);
                        V l3 = e.add(l1, l2);
                        V l4 = e.muli(l3, WG_T);
                        V l5 = e.muli(off, 2);
                        V lds_i = e.add(l4, l5);
                        V k1 = e.addi(m_base, mt * kAtom);
                        V k2 = e.divi(row, kAtom);
                        V k3 = e.muli(k2, MT_W * kAtom);
                        V k4 = e.modi(row, kAtom);
                        V k5 = e.add(k3, k4);
                        V k = e.add(k1, k5);
                        V cg1 = e.addi(c_base, ct * kAtom);
                        V cg2 = e.muli(wcb, CT_W * kAtom);
                        V cg = e.add(cg1, cg2);
                        V k_row = GR ? e.add(g_k0, k) : k;
                        V i0 = e.muli(C, T);
                        V i1 = e.mul(k_row, i0);
                        V i2 = e.muli(cg, T);
                        V i3 = e.add(i1, i2);
                        V i4 = e.muli(off, 2);
                        V idx = e.add(i3, i4);
                        V ok = NULL;
                        if(n_dw % THREADS)
                        {
                            ok = e.lt(dd, e.ci(n_dw));
                        }
                        if(CT)
                        {
                            /* Skip k >= K and the channels at or past C (the run
                             * is c-major: element cg*T + 2*off; C even). */
                            V ck1 = e.lt(k, K);
                            V ck2 = e.muli(cg, T);
                            V ck3 = e.muli(off, 2);
                            V ck4 = e.add(ck2, ck3);
                            V ck5 = e.lt(ck4, ct_lim);
                            V ct_ok = e.land(ck1, ck5);
                            ok = ok == NULL ? ct_ok : e.land(ok, ct_ok);
                        }
                        auto emit_run = [&]() {
                            if(TS)
                            {
                                V pr = e.smem_load_f32(x_lds, c0, e.muli(lds_i, 2), 2);
                                rocke_b_global_atomic_add(
                                    b, dW, idx, rocke_b_vec_extract(b, pr, 0), "monotonic");
                                V idx1 = e.add(idx, c1);
                                rocke_b_global_atomic_add(
                                    b, dW, idx1, rocke_b_vec_extract(b, pr, 1), "monotonic");
                                return;
                            }
                            atomic_add(idx, e.smem_load(x_lds, c0, lds_i, io, 2));
                        };
                        if(ok != NULL)
                        {
                            e.if_(ok, emit_run);
                        }
                        else
                        {
                            emit_run();
                        }
                    }
                }
            }
        }
        else
        {
            for(int ct = 0; ct < CT_W; ++ct)
            {
                V cc1 = e.muli(wave_c, CT_W * kAtom);
                V cc2 = e.add(c_base, cc1);
                V cc3 = e.ci(ct * kAtom);
                V cc4 = e.add(cc3, lane_lo);
                V c = e.add(cc2, cc4);
                V ctap = e.add(e.muli(c, T), t0);
                V odd = NULL;
                if(!CM)
                {
                    odd = rocke_b_cmp_ne(b, e.modi(ctap, 2), c0);
                }
                for(int mt = 0; mt < MT_W; ++mt)
                {
                    for(int i = 0; i < 4; ++i)
                    {
                        V kk1 = e.addi(m_wave, mt * kAtom + i);
                        V kk2 = e.muli(lane_g, 4);
                        V k = e.add(kk1, kk2);
                        V k_row = GR ? e.add(g_k0, k) : k;
                        V f1 = e.muli(C, T);
                        V f2 = e.mul(k_row, f1);
                        V flat0 = e.add(f2, ctap);
                        if(TS)
                        {
                            /* One f32 atomic per tap (no pairing). */
                            auto taps_add = [&]() {
                                for(int t = 0; t < TPW; ++t)
                                {
                                    V at = t ? e.addi(flat0, t) : flat0;
                                    V v = rocke_b_vec_extract(b, accs_out[acc_i(mt, t, ct)], i);
                                    rocke_b_global_atomic_add(b, dW, at, v, "monotonic");
                                }
                            };
                            if(CM)
                            {
                                V lk1 = e.lt(k, K);
                                V lk2 = e.lt(c, C);
                                e.if_(e.land(lk1, lk2), taps_add);
                            }
                            else
                            {
                                taps_add();
                            }
                            continue;
                        }
                        std::vector<V> vals;
                        for(int t = 0; t < TPW; ++t)
                        {
                            vals.push_back(
                                trunc(rocke_b_vec_extract(b, accs_out[acc_i(mt, t, ct)], i)));
                        }
                        if(CM)
                        {
                            /* C * T may be odd: the pairing follows the parity of
                             * the whole flat index; lanes past K / C skip. */
                            V odd_k = rocke_b_cmp_ne(b, e.modi(flat0, 2), c0);
                            V lk1 = e.lt(k, K);
                            V lk2 = e.lt(c, C);
                            V live_kc = e.land(lk1, lk2);
                            e.if_(live_kc, [&]() { direct_pairs(vals, odd_k, flat0); });
                        }
                        else
                        {
                            direct_pairs(vals, odd, flat0);
                        }
                    }
                }
            }
        }
    });

    if(WT)
    {
        /* w_tail: with W (Wo) odd the last element of X (dY) was staged as
         * zero (tail_end_load). The workgroups whose tiles read it add its
         * lost products to their dW slice after their epilogue: wave 0, the
         * items by lane, the loads issued together; atomics (each lane's
         * under its own condition), or a read-add-store of the workgroup's
         * own stores (atomic false: one writer per element). */
        V n1 = e.sub(N, c1);
        V ti = rocke_b_lane_id(b);
        V wave0 = e.eq(wave_id, c0);
        V last_g = NULL;
        if(GR)
        {
            V lg1 = e.sub(n_groups, c1);
            last_g = e.eq(grp, lg1);
        }
        auto u_ = [&](V cond) { return GR ? e.land(cond, last_g) : cond; };
        auto tile_of = [&](V ho, V wo) {
            V a1 = e.mul(n1, NHT);
            V a2 = e.divi(ho, TH);
            V a3 = e.add(a1, a2);
            V a4 = e.mul(a3, NWT);
            V a5 = e.divi(wo, TW);
            return e.add(a4, a5);
        };
        auto in_wg = [&](V ho, V wo) {
            V t = tile_of(ho, wo);
            V g1 = e.ge(t, t_lo);
            V g2 = e.lt(t, t_hi);
            return e.land(g1, g2);
        };
        auto tail_has = [&](V base, int size, V count) {
            return rocke_dnchw::tail_has(e, base, size, count);
        };
        auto tail_end_load
            = [&](V rsrc, V nbytes) { return rocke_dnchw::tail_end_load(e, bf16, rsrc, nbytes); };
        struct Item
        {
            V ok, k_row, c, tap, rs, o;
        };
        /* items: adds val * (loaded value) to dW[k_row, c, tap] where ok. */
        auto apply = [&](const std::vector<Item>& items, V val_x) {
            std::vector<V> vals;
            for(const Item& it : items)
            {
                V sel = e.select(it.ok, it.o, oob);
                V ld = rocke_b_buffer_load(b, it.rs, sel, c0, io);
                vals.push_back(rocke_b_cast_to_f32(b, ld));
            }
            for(size_t i = 0; i < items.size(); ++i)
            {
                const Item& it = items[i];
                V ok = e.land(it.ok, wave0);
                V e1 = e.mul(it.k_row, C);
                V e2 = e.add(e1, it.c);
                V e3 = e.muli(e2, T);
                V el = e.add(e3, it.tap);
                V val = rocke_b_fmul(b, val_x, vals[i]);
                if(!spec->atomic)
                {
                    V o = e.select(ok, e.muli(el, EB), oob);
                    V cl = rocke_b_buffer_load(b, dw_rsrc, o, c0, io);
                    V cur = rocke_b_cast_to_f32(b, cl);
                    V out = trunc(rocke_b_fadd(b, cur, val));
                    if(bf16)
                    {
                        rocke_b_buffer_store_bf16(b, dw_rsrc, o, c0, out);
                    }
                    else
                    {
                        rocke_b_buffer_store_f16(b, dw_rsrc, o, c0, out);
                    }
                    continue;
                }
                if(TS)
                {
                    e.if_(ok, [&]() { rocke_b_global_atomic_add(b, dW, el, val, "monotonic"); });
                    continue;
                }
                e.if_(ok, [&]() {
                    V od1 = e.land(el, c1);
                    V odd = rocke_b_cmp_ne(b, od1, c0);
                    V v16 = trunc(val);
                    V pv[2];
                    pv[0] = e.select(odd, zero16, v16);
                    pv[1] = e.select(odd, v16, zero16);
                    V pk = rocke_b_vec_pack(b, pv, 2, io);
                    V bs1 = e.land(el, c1);
                    V base = e.sub(el, bs1);
                    if(bf16)
                    {
                        rocke_b_global_atomic_add_pk_bf16(b, dW, base, pk, "monotonic");
                    }
                    else
                    {
                        rocke_b_global_atomic_add_pk_f16(b, dW, base, pk, "monotonic");
                    }
                });
            }
        };
        /* Item it -> (lead index, filter row rr, column s, ok). */
        auto taps = [&](V it, int n_lead, V* lead, V* rr, V* s_, V* ok) {
            *lead = e.modi(it, n_lead);
            V rs_ = e.divi(it, n_lead);
            V r = KW > 1 ? e.divi(rs_, KW) : rs_;
            *s_ = KW > 1 ? e.modi(rs_, KW) : c0;
            *rr = e.add(y0, r);
            *ok = e.lti(rs_, YG * KW);
        };

        /* X's last element (W odd): dW[k, C-1, rr, s] += X * dY[N-1, k, ho, wo]
         * for the (ho, wo) of this workgroup's tiles. */
        V hi1 = e.addi(H, Pd - 1);
        V hi2 = e.muli(y0, DH);
        V hi = e.sub(hi1, hi2);
        V hh1 = e.divi(hi, S);
        V hh2 = e.sub(Ho, c1);
        V ho_hi = e.smin(hh1, hh2);
        V hl1 = e.subi(hi, (int64_t)(YG - 1) * DH);
        V hl2 = e.smax(hl1, c0);
        V ho_lo = e.divi(hl2, S);
        V wi = e.addi(W, PW - 1);
        V wh1 = e.divi(wi, S);
        V wh2 = e.sub(Wo, c1);
        V wo_hi = e.smin(wh1, wh2);
        V wl1 = e.subi(wi, (int64_t)(KW - 1) * DW);
        V wl2 = e.smax(wl1, c0);
        V wo_lo = e.divi(wl2, S);
        V sp1 = tile_of(ho_lo, wo_lo);
        V sp2 = e.lt(sp1, t_hi);
        V sp3 = tile_of(ho_hi, wo_hi);
        V sp4 = e.ge(sp3, t_lo);
        V span = e.land(sp2, sp4);
        V xe1 = e.land(W, c1);
        V xe2 = rocke_b_cmp_ne(b, xe1, c0);
        V xe3 = tail_has(c_base, TC, C);
        V x_end = e.land(xe2, xe3);
        V xc1 = e.land(x_end, span);
        V xc2 = e.land(xc1, has_work);
        e.if_(u_(xc2), [&]() {
            if(!spec->atomic)
            {
                rocke_b_sync_fence(b, "workgroup"); /* the epilogue's stores */
            }
            V x = rocke_b_cast_to_f32(b, tail_end_load(x_rsrc, X_bytes));
            V dn1 = e.mul(K_img, HoWo);
            V dy_n = e.mul(n1, dn1);
            if(GR)
            {
                dy_n = e.add(dy_n, dy_g);
            }
            std::vector<Item> items;
            int n_it = cdiv(TM * YG * KW, kWave);
            for(int j = 0; j < n_it; ++j)
            {
                V it = j ? e.addi(ti, (int64_t)j * kWave) : ti;
                V kk, rr, s_, ok;
                taps(it, TM, &kk, &rr, &s_, &ok);
                V k = e.add(m_base, kk);
                ok = e.land(ok, e.lt(k, K));
                V k_row = GR ? e.add(g_k0, k) : k;
                V hn1 = e.addi(H, Pd - 1);
                V hn2 = e.muli(rr, DH);
                V hn = e.sub(hn1, hn2);
                V wn1 = e.addi(W, PW - 1);
                V wn2 = e.muli(s_, DW);
                V wn = e.sub(wn1, wn2);
                V ho = S > 1 ? e.divi(hn, S) : hn;
                V wo = S > 1 ? e.divi(wn, S) : wn;
                V a1 = e.ge(hn, c0);
                V a2 = e.lt(ho, Ho);
                ok = e.land(ok, e.land(a1, a2));
                V b1 = e.ge(wn, c0);
                V b2 = e.lt(wo, Wo);
                ok = e.land(ok, e.land(b1, b2));
                if(S > 1)
                {
                    V m1 = e.modi(hn, S);
                    V m2 = e.modi(wn, S);
                    V rem = e.add(m1, m2);
                    ok = e.land(ok, e.eq(rem, c0));
                }
                ok = e.land(ok, in_wg(ho, wo));
                V el1 = e.mul(k, HoWo);
                V el2 = e.add(dy_n, el1);
                V el3 = e.mul(ho, Wo);
                V el4 = e.add(el3, wo);
                V el = e.add(el2, el4);
                V tp1 = e.muli(rr, KW);
                V tap = e.add(tp1, s_);
                V cm1 = e.sub(C, c1);
                V o = e.muli(el, EB);
                items.push_back({ok, k_row, cm1, tap, dy_rsrc, o});
            }
            apply(items, x);
        });
        /* dY's last element (Wo odd): dW[K-1, c, rr, s] += dY * X[N-1, c, h, w]
         * (the X tail element's product is in the X fix already). */
        V de1 = e.land(Wo, c1);
        V de2 = rocke_b_cmp_ne(b, de1, c0);
        V de3 = tail_has(m_base, TM, K);
        V dy_end = e.land(de2, de3);
        V de4 = e.sub(Ho, c1);
        V de5 = e.sub(Wo, c1);
        V de6 = in_wg(de4, de5);
        dy_end = e.land(dy_end, de6);
        V dc1 = e.land(dy_end, has_work);
        e.if_(u_(dc1), [&]() {
            if(!spec->atomic)
            {
                rocke_b_sync_fence(b, "workgroup"); /* the epilogue's / X fix's stores */
            }
            V dy = rocke_b_cast_to_f32(b, tail_end_load(dy_rsrc, dY_bytes));
            V xn1 = e.mul(C_img, HW);
            V x_n = e.mul(n1, xn1);
            if(GR)
            {
                x_n = e.add(x_n, x_g);
            }
            V k_row = e.sub(K, c1);
            if(GR)
            {
                k_row = e.add(g_k0, k_row);
            }
            V xo1 = e.land(W, c1);
            V x_odd = rocke_b_cmp_ne(b, xo1, c0);
            std::vector<Item> items;
            int n_it = cdiv(TC * YG * KW, kWave);
            for(int j = 0; j < n_it; ++j)
            {
                V it = j ? e.addi(ti, (int64_t)j * kWave) : ti;
                V cc, rr, s_, ok;
                taps(it, TC, &cc, &rr, &s_, &ok);
                V c = e.add(c_base, cc);
                ok = e.land(ok, e.lt(c, C));
                V h1 = e.sub(Ho, c1);
                V h2 = e.muli(h1, S);
                V h3 = e.muli(rr, DH);
                V h4 = e.subi(h3, Pd);
                V h = e.add(h2, h4);
                V w1 = e.sub(Wo, c1);
                V w2 = e.muli(w1, S);
                V w3 = e.muli(s_, DW);
                V w4 = e.subi(w3, PW);
                V w = e.add(w2, w4);
                V a1 = e.ge(h, c0);
                V a2 = e.lt(h, H);
                ok = e.land(ok, e.land(a1, a2));
                V b1 = e.ge(w, c0);
                V b2 = e.lt(w, W);
                ok = e.land(ok, e.land(b1, b2));
                V bo1 = e.sub(C, c1);
                V bo2 = e.eq(c, bo1);
                V bo3 = e.land(x_odd, bo2);
                V bo4 = e.sub(H, c1);
                V bo5 = e.eq(h, bo4);
                V bo6 = e.sub(W, c1);
                V bo7 = e.eq(w, bo6);
                V bo8 = e.land(bo5, bo7);
                V both = e.land(bo3, bo8);
                ok = e.land(ok, e.lnot(both));
                V el1 = e.mul(c, HW);
                V el2 = e.add(x_n, el1);
                V el3 = e.mul(h, W);
                V el4 = e.add(el3, w);
                V el = e.add(el2, el4);
                V tp1 = e.muli(rr, KW);
                V tap = e.add(tp1, s_);
                V o = e.muli(el, EB);
                items.push_back({ok, k_row, c, tap, x_rsrc, o});
            }
            apply(items, dy);
        });
    }

    return rocke_ir_builder_ok(b) ? b->kernel : NULL;
}

} // namespace

extern "C" rocke_kernel_def_t* rocke_build_direct_nchw_wgrad(
    rocke_ir_builder_t* b, const rocke_direct_nchw_wgrad_spec_t* spec, const char* arch)
{
    if(b == NULL || spec == NULL)
    {
        return NULL;
    }
    if(arch == NULL)
    {
        arch = "gfx950";
    }
    char reason[ROCKE_ERR_MSG_CAP];
    if(!rocke_direct_nchw_wgrad_is_valid_spec(spec, arch, reason, sizeof reason))
    {
        std::string prefix = std::string("invalid DirectNchwWgradSpec for ") + arch;
        fail_invalid(b, prefix.c_str(), reason);
        return NULL;
    }
    Derived d{};
    char dummy[ROCKE_ERR_MSG_CAP];
    if(!validate_host(spec, &d, dummy, sizeof dummy))
    {
        return NULL;
    }
    const rocke_arch_target_t* target = rocke_arch_target_from_gfx(arch); /* validated */
    if(spec->pp)
    {
        return rocke_dnwpp::build(b, spec, target);
    }
    return build_kernel(b, spec, d, target);
}

extern "C" rocke_kernel_def_t* rocke_build_direct_nchw_wgrad_new(
    rocke_ir_builder_t* b, const rocke_direct_nchw_wgrad_spec_t* spec, const char* arch)
{
    return rocke_dwg::build_new(
        b,
        spec != NULL,
        "build_direct_conv_nchw_wgrad",
        [&](char* out, size_t cap) { return rocke_direct_nchw_wgrad_kernel_name(spec, out, cap); },
        [&]() { return rocke_build_direct_nchw_wgrad(b, spec, arch); });
}

extern "C" rocke_status_t
    rocke_direct_nchw_wgrad_lower_to_llvm(const rocke_direct_nchw_wgrad_spec_t* spec,
                                          const char* arch,
                                          rocke_llvm_flavor_t flavor,
                                          char** out_ll,
                                          char* err,
                                          size_t err_cap)
{
    if(arch == NULL)
    {
        arch = "gfx950";
    }
    return rocke_dwg::lower_to_llvm(
        spec != NULL,
        arch,
        flavor,
        out_ll,
        err,
        err_cap,
        "build_direct_conv_nchw_wgrad failed",
        [&](rocke_ir_builder_t* b) { return rocke_build_direct_nchw_wgrad_new(b, spec, arch); });
}
