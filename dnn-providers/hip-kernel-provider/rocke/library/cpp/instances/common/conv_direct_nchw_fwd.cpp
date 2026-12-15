// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * conv_direct_nchw_fwd.cpp -- C++ engine port of
 * library/kernels/common/conv_direct_nchw_fwd.py: the native-NCHW direct
 * forward convolution (build_direct_conv_nchw_fwd). X is consumed in NCHW and
 * Y produced in NKHW, directly -- no host transpose of the activations.
 *
 * Every IR op (including each arith.constant) is emitted in the order the
 * Python builder emits it; see the byte-identity contract at the top of
 * rocke/instance_conv_direct_wgrad_internal.hpp, which this port reuses (the
 * `Em` helpers: at most one emitting argument per call). The smallk spec
 * routes to conv_direct_nchw_fwd_smallk.cpp.
 */
#include "rocke/instance_conv_direct_nchw_fwd.h"

#include <string.h>

#include <functional>
#include <map>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "rocke/arch_target.h"
#include "rocke/helper_helper_rocke.helpers.spec.h" /* rocke_kernel_name_join */
#include "rocke/helper_rocke.helpers.grid.h" /* rocke_chiplet_aware_super_tile_dynamic */
#include "rocke/instance_conv_direct_grouped_internal.h" /* rocke_dconv_* */
#include "rocke/instance_conv_direct_nchw_fwd_internal.hpp" /* rocke_dnf::smallk_* */
#include "rocke/instance_conv_direct_wgrad_internal.hpp" /* Em, V, cdiv, fail_invalid, build_new */

using rocke_dwg::cdiv;
using rocke_dwg::Em;
using rocke_dwg::fail_invalid;
using rocke_dwg::problem_dtype_ok;
using rocke_dwg::problem_ho;
using rocke_dwg::problem_is_bf16;
using rocke_dwg::problem_wo;
using rocke_dwg::V;

namespace
{

constexpr int kAlign = 8; /* elements in 16 bytes of a 16-bit dtype */
constexpr int32_t kOobBase = 0x7F000000;
/* Widest halo (columns per side) the multi-run halo staging takes. */
constexpr int kMaxHalo = 64;

struct Atom
{
    int tile, k, frag;
};

bool atom_lookup(const char* atom, Atom* out)
{
    if(atom == NULL)
    {
        return false;
    }
    if(strcmp(atom, "32x32x16") == 0)
    {
        *out = {32, 16, 8};
        return true;
    }
    if(strcmp(atom, "32x32x8") == 0)
    {
        *out = {32, 8, 4};
        return true;
    }
    if(strcmp(atom, "16x16x32") == 0)
    {
        *out = {16, 32, 8};
        return true;
    }
    if(strcmp(atom, "16x16x16") == 0)
    {
        *out = {16, 16, 4};
        return true;
    }
    return false;
}

int halo_vec(int h)
{
    int v = 2;
    while(v < h)
    {
        v *= 2;
    }
    return v;
}

/* Every host-computed (compile-time) geometry constant of the spec: the C++
 * twin of DirectNchwFwdSpec's @property methods, computed once the atom is
 * known valid. */
struct Derived
{
    int atom_tile, atom_k, frag;
    int acc_per_lane;
    int n_col_blocks;
    int m_tiles_total;
    int m_tiles_per_wave;
    int rows_per_wave;
    int k_atoms;
    int threads_per_block;
    int kh_eff, kw_eff;
    int halo_l, halo_r;
    int body_w;
    int lds_h, lds_w;
    int plane_w;
    int lds_row;
    int wh_lead, wh_slack;
    int c_stride;
    int row_stride;
    long long lds_x_elems;
    long long lds_w_elems;
    long long lds_bytes;
    long long acc_vgprs;
    long long workspace_bytes;
};

Derived derive(const rocke_direct_nchw_fwd_spec_t* s, const Atom& a)
{
    Derived d{};
    const rocke_direct_conv_problem_t* p = &s->problem;
    int S = p->stride;
    d.atom_tile = a.tile;
    d.atom_k = a.k;
    d.frag = a.frag;
    d.acc_per_lane = a.tile * a.tile / s->wave_size;
    d.n_col_blocks = s->tile_j / a.tile;
    d.m_tiles_total = s->tile_k / a.tile;
    d.m_tiles_per_wave = d.m_tiles_total / s->waves_m;
    d.rows_per_wave = s->tile_i / s->waves_n;
    d.k_atoms = s->ck / a.k;
    d.threads_per_block = s->waves_m * s->waves_n * s->wave_size;
    int pad_w = rocke_direct_conv_problem_pad_w(p);
    /* Window rows / columns one output reads (the dilated filter extent). */
    d.kh_eff = (p->KH - 1) * p->dil_h + 1;
    d.kw_eff = (p->KW - 1) * p->dil_w + 1;
    d.halo_l = pad_w;
    int halo_r = d.kw_eff - pad_w - S;
    d.halo_r = halo_r > 0 ? halo_r : 0;
    d.body_w = s->tile_j * S;
    d.lds_h = s->row_bands ? p->KH * s->tile_i : (s->tile_i - 1) * S + d.kh_eff;
    d.lds_w = d.halo_l + d.body_w + d.halo_r;
    d.plane_w = cdiv(d.lds_w, 2);
    /* whole_halo: slack before row 0 (left-run garbage) and per row (the
     * next row's left-run garbage and this row's right-run garbage). */
    d.wh_lead = (s->whole_halo && d.halo_l) ? kAlign * cdiv(d.halo_l, kAlign) - d.halo_l : 0;
    d.wh_slack = 0;
    if(s->whole_halo)
    {
        int r_slack = d.halo_r ? kAlign * cdiv(d.halo_r, kAlign) - d.halo_r : 0;
        d.wh_slack = d.wh_lead > r_slack ? d.wh_lead : r_slack;
    }
    int w = s->col_split ? 2 * d.plane_w : d.lds_w;
    d.lds_row = w + s->lds_wpad + d.wh_slack;
    d.c_stride = s->ck + s->lds_pad;
    int y = d.wh_lead + d.lds_row;
    d.row_stride = y * d.c_stride + cdiv(y, kAlign) * s->commit_skew * kAlign;
    if(s->commit_skew)
    {
        d.lds_x_elems = (long long)d.lds_h * d.row_stride;
    }
    else
    {
        d.lds_x_elems = ((long long)d.wh_lead + (long long)d.lds_h * d.lds_row) * d.c_stride;
    }
    d.lds_w_elems = (long long)s->tile_k * p->KH * p->KW * s->ck;
    /* + one dump slot per tile for a partial last staging pass. */
    d.lds_bytes = s->smallk ? rocke_dnf::smallk_lds_bytes(s)
                            : 2 * (d.lds_x_elems + kAlign + d.lds_w_elems + d.frag);
    d.acc_vgprs = (long long)d.rows_per_wave * d.n_col_blocks * d.m_tiles_per_wave * d.acc_per_lane;
    d.workspace_bytes = 0;
    if(s->split_c != 1)
    {
        d.workspace_bytes = 4LL * s->split_c * p->N * rocke_direct_conv_problem_total_k(p)
                            * problem_ho(p) * problem_wo(p);
    }
    return d;
}

/* lds_col(x): window column x -> LDS position within a row. */
int lds_col(const rocke_direct_nchw_fwd_spec_t* s, const Derived& d, int x)
{
    if(s->col_split)
    {
        return (x % 2) * d.plane_w + x / 2;
    }
    return x;
}

/* spec.validate(): host-only checks (raises ValueError in Python); returns
 * false + reason on the first that fails, in Python's order. On success fills
 * *atom and *derived. */
bool validate_host(const rocke_direct_nchw_fwd_spec_t* s,
                   Atom* atom,
                   Derived* derived,
                   char* reason,
                   size_t reason_cap)
{
    const rocke_direct_conv_problem_t* p = &s->problem;
    if(s->row_bands && (s->smallk || p->stride != 1 || p->KH < 2 || p->dil_h < 2))
    {
        rocke_spec_set_reason(
            reason, reason_cap, "row_bands: a dilated filter (dil_h > 1, KH > 1), stride 1");
        return false;
    }
    if(s->smallk)
    {
        if(!rocke_dnf::smallk_ok(s, reason, reason_cap))
        {
            return false;
        }
        if(!problem_dtype_ok(p) || p->groups != 1 || p->dil_h != 1 || p->dil_w != 1)
        {
            rocke_spec_set_reason(reason, reason_cap, "smallk: fp16/bf16, groups 1, no dilation");
            return false;
        }
        if(p->cpg % s->ck != 0 || p->W % kAlign != 0 || s->w_tail || s->c_tail)
        {
            rocke_spec_set_reason(reason, reason_cap, "smallk: C % ck, W % 8, no w_tail / c_tail");
            return false;
        }
        if(s->c_mask || s->grouped)
        {
            rocke_spec_set_reason(reason, reason_cap, "smallk: no c_mask / grouped");
            return false;
        }
        /* smallk_ok pinned the atom to 16x16x32. */
        atom_lookup(s->atom, atom);
        *derived = derive(s, *atom);
        return true;
    }
    if(!problem_dtype_ok(p))
    {
        rocke_spec_set_reasonf(
            reason, reason_cap, "unsupported dtype %s (16-bit storage only)", p->dtype);
        return false;
    }
    if(s->grouped)
    {
        if(p->groups < 2)
        {
            rocke_spec_set_reason(reason, reason_cap, "grouped binaries serve groups > 1 only");
            return false;
        }
        if(p->cpg < 2 || p->kpg < 2)
        {
            rocke_spec_set_reason(
                reason, reason_cap, "grouped: depthwise (1 channel per group) not served");
            return false;
        }
        if(s->persist || s->split_c > 1)
        {
            rocke_spec_set_reason(reason, reason_cap, "grouped: persist / split_c not supported");
            return false;
        }
    }
    else if(p->groups != 1)
    {
        rocke_spec_set_reason(reason, reason_cap, "groups==1 only");
        return false;
    }
    if(p->stride != 1 && p->stride != 2)
    {
        rocke_spec_set_reasonf(reason, reason_cap, "stride %d not supported (1 or 2)", p->stride);
        return false;
    }
    if((p->dil_h != 1 || p->dil_w != 1)
       && (p->stride != 1 || (p->dil_h < p->dil_w ? p->dil_h : p->dil_w) < 1))
    {
        rocke_spec_set_reason(reason, reason_cap, "a dilated filter takes stride 1 only");
        return false;
    }
    Atom a;
    if(!atom_lookup(s->atom, &a))
    {
        rocke_spec_set_reasonf(reason, reason_cap, "unknown atom %s", s->atom ? s->atom : "(null)");
        return false;
    }
    *atom = a;
    Derived d = derive(s, a);
    *derived = d;
    int t = d.atom_tile;
    if(s->tile_j % t != 0 || s->tile_j % kAlign != 0)
    {
        rocke_spec_set_reasonf(
            reason, reason_cap, "tile_j must be a multiple of %d and %d", t, kAlign);
        return false;
    }
    if(s->tile_k % t != 0)
    {
        rocke_spec_set_reasonf(reason, reason_cap, "tile_k must be a multiple of %d", t);
        return false;
    }
    if(d.m_tiles_total % s->waves_m != 0)
    {
        rocke_spec_set_reason(reason, reason_cap, "tile_k / atom not divisible by waves_m");
        return false;
    }
    if(s->tile_i % s->waves_n != 0)
    {
        rocke_spec_set_reason(reason, reason_cap, "tile_i not divisible by waves_n");
        return false;
    }
    if(s->ck % d.atom_k != 0 || s->ck % kAlign != 0)
    {
        rocke_spec_set_reasonf(
            reason, reason_cap, "ck must be a multiple of %d and %d", d.atom_k, kAlign);
        return false;
    }
    if((s->stage_group != 1 && s->stage_group != 2 && s->stage_group != 4 && s->stage_group != 8)
       || s->ck % s->stage_group != 0)
    {
        rocke_spec_set_reason(reason, reason_cap, "stage_group must be 1/2/4/8 and divide ck");
        return false;
    }
    if(s->lds_pad < 0 || s->lds_pad % kAlign != 0)
    {
        rocke_spec_set_reasonf(
            reason, reason_cap, "lds_pad must be a non-negative multiple of %d", kAlign);
        return false;
    }
    if(s->lds_wpad < 0)
    {
        rocke_spec_set_reason(reason, reason_cap, "lds_wpad must be >= 0");
        return false;
    }
    if(s->whole_halo && s->col_split)
    {
        rocke_spec_set_reason(reason, reason_cap, "whole_halo does not support col_split");
        return false;
    }
    if(s->col_split && p->stride != 2)
    {
        rocke_spec_set_reason(reason, reason_cap, "col_split needs stride 2");
        return false;
    }
    if(s->waves_per_eu < 0)
    {
        rocke_spec_set_reason(reason, reason_cap, "waves_per_eu must be >= 0");
        return false;
    }
    if(s->commit_skew < 0 || s->load_spread < 0 || s->swizzle_wgm < 1)
    {
        rocke_spec_set_reason(
            reason, reason_cap, "commit_skew / load_spread >= 0, swizzle_wgm >= 1");
        return false;
    }
    if(s->c_mask)
    {
        if(s->c_tail)
        {
            rocke_spec_set_reason(reason, reason_cap, "c_mask and c_tail are exclusive");
            return false;
        }
        if(p->cpg % kAlign == 0)
        {
            rocke_spec_set_reasonf(reason,
                                   reason_cap,
                                   "c_mask binaries serve C %% %d != 0 only (C %d)",
                                   kAlign,
                                   p->cpg);
            return false;
        }
        if(s->persist || s->split_c > 1)
        {
            rocke_spec_set_reason(reason, reason_cap, "c_mask: persist / split_c not supported");
            return false;
        }
    }
    else if(s->c_tail)
    {
        if(p->cpg % s->ck == 0)
        {
            rocke_spec_set_reasonf(reason,
                                   reason_cap,
                                   "c_tail binaries serve C %% ck != 0 only (C %d, ck %d)",
                                   p->cpg,
                                   s->ck);
            return false;
        }
        if(p->cpg % kAlign != 0)
        {
            /* Whole W fragments and staging groups per channel tail. */
            rocke_spec_set_reasonf(
                reason, reason_cap, "c_tail: C %d must be a multiple of %d", p->cpg, kAlign);
            return false;
        }
        if(s->persist || s->split_c > 1)
        {
            rocke_spec_set_reason(reason, reason_cap, "c_tail: persist / split_c not supported");
            return false;
        }
    }
    else if(p->cpg % s->ck != 0)
    {
        rocke_spec_set_reasonf(reason, reason_cap, "C %d not divisible by ck %d", p->cpg, s->ck);
        return false;
    }
    if(s->persist < 0 || s->num_cus < 1 || s->num_xcds == 0 || s->num_cus % s->num_xcds != 0)
    {
        rocke_spec_set_reason(reason, reason_cap, "persist >= 0, num_cus a multiple of num_xcds");
        return false;
    }
    if((s->persist_ep != 0 && s->persist_ep != 1) || (s->persist_ep && !s->persist))
    {
        rocke_spec_set_reason(reason, reason_cap, "persist_ep must be 0 or 1 and needs persist");
        return false;
    }
    if(s->persist && s->split_c > 1)
    {
        rocke_spec_set_reason(reason, reason_cap, "persist: split_c 1 only");
        return false;
    }
    if(s->split_c != 1 && s->split_c != 2 && s->split_c != 4 && s->split_c != 8 && s->split_c != 16)
    {
        rocke_spec_set_reason(reason, reason_cap, "split_c must be 1/2/4/8/16");
        return false;
    }
    if((p->cpg / s->ck) % s->split_c != 0)
    {
        rocke_spec_set_reasonf(
            reason, reason_cap, "C / ck not divisible by split_c %d", s->split_c);
        return false;
    }
    if(d.workspace_bytes > kOobBase)
    {
        rocke_spec_set_reason(
            reason, reason_cap, "split_c workspace must fit below the masked offset");
        return false;
    }
    if(s->w_tail)
    {
        if(p->W % kAlign == 0)
        {
            rocke_spec_set_reasonf(
                reason, reason_cap, "w_tail binaries serve W %% %d != 0 only (W %d)", kAlign, p->W);
            return false;
        }
        if(s->persist)
        {
            rocke_spec_set_reason(reason, reason_cap, "w_tail: persist not supported");
            return false;
        }
    }
    else if(p->W % kAlign != 0)
    {
        rocke_spec_set_reasonf(
            reason, reason_cap, "W %d must be a multiple of %d (whole X runs)", p->W, kAlign);
        return false;
    }
    int pad_w = rocke_direct_conv_problem_pad_w(p);
    if(!(pad_w >= 0 && pad_w <= kMaxHalo) || d.halo_r > kMaxHalo)
    {
        rocke_spec_set_reasonf(reason, reason_cap, "halo wider than %d columns", kMaxHalo);
        return false;
    }
    if((pad_w > d.halo_r ? pad_w : d.halo_r) > kAlign && !s->whole_halo)
    {
        rocke_spec_set_reason(reason, reason_cap, "a halo wider than 8 columns needs whole_halo");
        return false;
    }
    if(p->PAD < 0)
    {
        rocke_spec_set_reason(reason, reason_cap, "negative padding");
        return false;
    }
    if(d.threads_per_block > 1024)
    {
        rocke_spec_set_reason(reason, reason_cap, "too many threads");
        return false;
    }
    if(d.acc_vgprs > 256)
    {
        rocke_spec_set_reasonf(
            reason, reason_cap, "accumulators need %lld registers per lane", d.acc_vgprs);
        return false;
    }
    const long long eb = 2;
    long long total_c = rocke_direct_conv_problem_total_c(p);
    long long total_k = rocke_direct_conv_problem_total_k(p);
    long long Ho = rocke_direct_conv_problem_Ho(p);
    long long Wo = rocke_direct_conv_problem_Wo(p);
    long long big = eb * p->N * total_c * p->H * p->W;
    long long b2 = eb * total_c * total_k * p->KH * p->KW;
    long long b3 = eb * p->N * total_k * Ho * Wo;
    if(b2 > big)
    {
        big = b2;
    }
    if(b3 > big)
    {
        big = b3;
    }
    if(big + eb * s->ck * p->H * p->W > kOobBase)
    {
        rocke_spec_set_reason(
            reason, reason_cap, "tensors must fit below the masked-access offset");
        return false;
    }
    return true;
}

} // namespace

extern "C" rocke_direct_nchw_fwd_spec_t rocke_direct_nchw_fwd_spec_default(void)
{
    rocke_direct_nchw_fwd_spec_t s;
    memset(&s, 0, sizeof(s));
    s.problem = rocke_direct_conv_problem_default();
    s.name = "conv_direct_nchw_fwd";
    s.tile_i = 8;
    s.tile_j = 32;
    s.tile_k = 64;
    s.ck = 32;
    s.waves_m = 2;
    s.waves_n = 2;
    s.atom = "32x32x16";
    s.wave_size = 64;
    s.lds_pad = 8;
    s.lds_wpad = 0;
    s.stage_group = 4;
    s.col_split = false;
    s.waves_per_eu = 0;
    s.pin_prefetch = false;
    s.split_c = 1;
    s.whole_halo = false;
    s.smallk = false;
    s.chiplet_swizzle = false;
    s.swizzle_wgm = 8;
    s.chiplet_chunk = 64;
    s.num_xcds = 8;
    s.commit_skew = 0;
    s.load_spread = 0;
    s.persist = 0;
    s.num_cus = 256;
    s.persist_ep = 0;
    s.w_tail = false;
    s.c_tail = false;
    s.c_mask = false;
    s.grouped = false;
    s.row_bands = false;
    return s;
}

extern "C" rocke_status_t rocke_direct_nchw_fwd_kernel_name(const rocke_direct_nchw_fwd_spec_t* s,
                                                            char* out,
                                                            size_t out_cap)
{
    if(s == NULL)
    {
        return ROCKE_ERR_VALUE;
    }
    const rocke_direct_conv_problem_t* p = &s->problem;
    char f[64], dil[32], t[64], ck[32], w[32], a[48], g[32], lp[32], wp[32], wpe[32];
    char sc[32], xg[32], xc[32], ks[32], ls[32], ps[32], pe[32];
    snprintf(f, sizeof f, "f%dx%ds%dp%d", p->KH, p->KW, p->stride, p->PAD);
    dil[0] = '\0';
    if(p->dil_h != 1 || p->dil_w != 1)
    {
        snprintf(dil, sizeof dil, "d%dx%d", p->dil_h, p->dil_w);
    }
    snprintf(t, sizeof t, "t%dx%dx%d", s->tile_i, s->tile_j, s->tile_k);
    snprintf(ck, sizeof ck, "ck%d", s->ck);
    snprintf(w, sizeof w, "w%dx%d", s->waves_m, s->waves_n);
    snprintf(a, sizeof a, "a%s", s->atom ? s->atom : "");
    snprintf(g, sizeof g, "g%d", s->stage_group);
    snprintf(lp, sizeof lp, "lp%d", s->lds_pad);
    wp[0] = '\0';
    if(s->lds_wpad)
    {
        snprintf(wp, sizeof wp, "wp%d", s->lds_wpad);
    }
    wpe[0] = '\0';
    if(s->waves_per_eu)
    {
        snprintf(wpe, sizeof wpe, "wpe%d", s->waves_per_eu);
    }
    sc[0] = xg[0] = xc[0] = ks[0] = ls[0] = ps[0] = pe[0] = '\0';
    if(s->split_c > 1)
    {
        snprintf(sc, sizeof sc, "sc%d", s->split_c);
    }
    if(s->chiplet_swizzle)
    {
        snprintf(xg, sizeof xg, "xg%d", s->swizzle_wgm);
        if(s->chiplet_chunk != 64)
        {
            snprintf(xc, sizeof xc, "xc%d", s->chiplet_chunk);
        }
    }
    if(s->commit_skew)
    {
        snprintf(ks, sizeof ks, "ks%d", s->commit_skew);
    }
    if(s->load_spread)
    {
        snprintf(ls, sizeof ls, "ls%d", s->load_spread);
    }
    if(s->persist)
    {
        snprintf(ps, sizeof ps, "ps%d", s->persist);
    }
    if(s->persist_ep)
    {
        snprintf(pe, sizeof pe, "pe%d", s->persist_ep);
    }
    const char* parts[] = {
        f,
        dil,
        t,
        ck,
        w,
        a,
        g,
        lp,
        wp,
        s->col_split ? "cs" : "",
        wpe,
        s->pin_prefetch ? "pin" : "",
        sc,
        s->whole_halo ? "wh" : "",
        s->smallk ? "sk" : "",
        xg,
        xc,
        ks,
        ls,
        ps,
        pe,
        s->w_tail ? "wt" : "",
        s->c_tail ? "ct" : "",
        s->c_mask ? "cm" : "",
        s->grouped ? "gr" : "",
        s->row_bands ? "rb" : "",
        problem_is_bf16(p) ? "bf16" : "",
    };
    return rocke_kernel_name_join(
        s->name, parts, sizeof(parts) / sizeof(parts[0]), NULL, NULL, 0, out, out_cap, NULL);
}

extern "C" void rocke_direct_nchw_fwd_grid(const rocke_direct_nchw_fwd_spec_t* s, int grid[3])
{
    const rocke_direct_conv_problem_t* p = &s->problem;
    long long k_tiles = s->grouped ? (long long)p->groups * cdiv(p->kpg, s->tile_k)
                                   : cdiv(rocke_direct_conv_problem_total_k(p), s->tile_k);
    long long n = (long long)cdiv(problem_wo(p), s->tile_j) * cdiv(problem_ho(p), s->tile_i) * p->N
                  * k_tiles;
    long long total = n * s->split_c;
    if(s->persist)
    {
        long long cap = (long long)s->persist * s->num_cus;
        total = total < cap ? total : cap;
    }
    grid[0] = (int)total;
    grid[1] = 1;
    grid[2] = 1;
}

extern "C" bool rocke_direct_nchw_fwd_is_valid_spec(const rocke_direct_nchw_fwd_spec_t* s,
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
    Atom atom;
    Derived d{};
    if(!validate_host(s, &atom, &d, reason, reason_cap))
    {
        return false;
    }
    const char* ab = problem_is_bf16(&s->problem) ? "bf16" : "f16";
    if(!rocke_mma_catalog_has_shape(
           &target->mma, "mma", ab, ab, "fp32", atom.tile, atom.tile, atom.k))
    {
        rocke_spec_set_reasonf(reason, reason_cap, "missing mfma %s %s on %s", s->atom, ab, arch);
        return false;
    }
    if(s->wave_size != target->wave_size)
    {
        rocke_spec_set_reason(reason, reason_cap, "wave size mismatch");
        return false;
    }
    if(d.threads_per_block > rocke_arch_max_threads_per_block(target))
    {
        rocke_spec_set_reason(reason, reason_cap, "too many threads for arch");
        return false;
    }
    if(!rocke_arch_fits_lds(target, d.lds_bytes))
    {
        rocke_spec_set_reasonf(
            reason, reason_cap, "LDS %lld B exceeds %d B", d.lds_bytes, target->lds_capacity_bytes);
        return false;
    }
    return true;
}

namespace
{

/* One X staging unit: a byte offset select (OOB-masked), the window columns
 * it writes, their LDS destinations (OOB-dumped), and its vector width. */
struct XUnit
{
    V off;
    std::vector<int> elems;
    std::vector<V> dsts;
    int width;
};

/* One W staging slot: (global byte offset, LDS element index). */
struct WSlot
{
    V off;
    V lds_idx;
};

rocke_kernel_def_t*
    build_kernel(rocke_ir_builder_t* b, const rocke_direct_nchw_fwd_spec_t* spec, const Derived& d)
{
    Em e{b};
    const rocke_direct_conv_problem_t* p = &spec->problem;
    const char* dtype = p->dtype;
    bool bf16 = problem_is_bf16(p);
    const rocke_type_t* io = rocke_dconv_io_type(b, dtype);
    const int EB = 2;
    const int KH = p->KH, KW = p->KW, S = p->stride;
    const int TI = spec->tile_i, TJ = spec->tile_j, TK = spec->tile_k, CK = spec->ck;
    const int THREADS = d.threads_per_block;
    const int WAVE = spec->wave_size;
    const int AT = d.atom_tile, AK = d.atom_k, FRAG = d.frag;
    const int ACC = d.acc_per_lane;
    const int QUADS = ACC / 4;
    const int NCB = d.n_col_blocks;
    const int M_TILES = d.m_tiles_total;
    const int MT_W = d.m_tiles_per_wave;
    const int ROWS_W = d.rows_per_wave;
    const int KATOMS = d.k_atoms;
    const int CSTRIDE = d.c_stride;
    const int LDS_H = d.lds_h, LDS_ROW = d.lds_row;
    const int G = spec->stage_group;
    const int HALO_L = d.halo_l, HALO_R = d.halo_r;
    const int HV_L = HALO_L ? halo_vec(HALO_L) : 0;
    const int HV_R = HALO_R ? halo_vec(HALO_R) : 0;
    const int BODY = d.body_w;
    const int N_TAPS = KH * KW;
    const bool SPLIT = spec->col_split;
    const int SC = spec->split_c;
    const bool WH = spec->whole_halo;
    const int SKEW = spec->commit_skew;
    const int LEAD = SKEW ? 0 : d.wh_lead * CSTRIDE;
    const int RSE = d.row_stride;
    /* Dilation: tap (r, s) reads window row row*S + r*DH, column + s*DW. */
    const int DH = p->dil_h, DW = p->dil_w;
    const bool WT = spec->w_tail;
    /* c_mask runs the c_tail chunking with per-channel X masks. */
    const bool CM = spec->c_mask;
    const bool CT = spec->c_tail || CM;
    const bool GR = spec->grouped;
    const bool RB = spec->row_bands;

    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", THREADS);
    if(spec->waves_per_eu)
    {
        const int64_t wpe[2] = {spec->waves_per_eu, 8};
        rocke_attr_set_int_list(b, &b->kernel->attrs, "waves_per_eu", wpe, 2);
    }
    rocke_dconv_params_t params;
    rocke_dconv_emit_params(b, &params, "fwd", io);
    V X = params.A, Wt = params.Bp, Y = params.D;
    V p_Hi = params.p_Hi, p_Wi = params.p_Wi;
    V p_Ho = params.p_Ho, p_Wo = params.p_Wo;
    V C = params.p_total_c;
    V K = params.p_total_k;
    /* Image strides span every group; C / K below are per group (grouped). */
    V C_img = C, K_img = K;
    if(GR)
    {
        C = e.div(C_img, params.p_groups);
        K = e.div(K_img, params.p_groups);
    }

    V c0 = e.ci(0);
    V c1 = e.ci(1);
    V c_eb = e.ci(EB);
    V oob = e.ci(kOobBase);
    V x_rsrc = rocke_b_buffer_rsrc(b, X, params.A_bytes);
    V w_rsrc = rocke_b_buffer_rsrc(b, Wt, params.B_bytes);
    V y_rsrc = rocke_b_buffer_rsrc(b, Y, params.D_bytes);

    V x_c_stride = e.mul(p_Hi, p_Wi);
    V x_n_stride = e.mul(C_img, x_c_stride);
    V y_k_stride = e.mul(p_Ho, p_Wo);
    V y_n_stride = e.mul(K_img, y_k_stride);
    /* Channel stride of the repacked weights: C, padded to weight_c_align. */
    V C_W = C;
    if(CM)
    {
        V cw_1 = e.addi(C, kAlign - 1);
        V cw_2 = e.divi(cw_1, kAlign);
        C_W = e.muli(cw_2, kAlign);
    }

    long long x_stage = d.lds_x_elems + kAlign;
    long long w_stage = d.lds_w_elems + FRAG;
    int x_shape[2] = {1, (int)x_stage};
    int w_shape[2] = {1, (int)w_stage};
    V X_smem = rocke_b_smem_alloc(b, io, x_shape, 2, "lds_x");
    V W_smem = rocke_b_smem_alloc(b, io, w_shape, 2, "lds_w");
    V x_dump = e.ci((int64_t)d.lds_x_elems);
    long long w_dump = d.lds_w_elems;

    V tid = rocke_b_thread_id_x(b);
    V lane = e.mod(tid, e.ci(WAVE));
    V wave_id = e.div(tid, e.ci(WAVE));
    V wave_m = e.div(wave_id, e.ci(spec->waves_n));
    V wave_n = e.mod(wave_id, e.ci(spec->waves_n));
    V lane_lo = e.mod(lane, e.ci(AT));
    V lane_hi = e.div(lane, e.ci(AT));

    /* grid decode: k tile fastest (the X window is shared by k tiles). */
    V n_jt_a = e.add(p_Wo, e.ci(TJ - 1));
    V n_jt = e.div(n_jt_a, e.ci(TJ));
    V n_it_a = e.add(p_Ho, e.ci(TI - 1));
    V n_it = e.div(n_it_a, e.ci(TI));
    V n_kt_a = e.add(K, e.ci(TK - 1));
    V n_kt = e.div(n_kt_a, e.ci(TK));
    V n_ktg = NULL;
    if(GR)
    {
        /* Group-major k tiles: tile k_tile of group k_tile / (k tiles of one). */
        n_ktg = n_kt;
        n_kt = e.mul(n_ktg, params.p_groups);
    }
    /* Tile coordinates of (virtual) workgroup wgid. */
    struct Tile
    {
        V s_idx, n_img, i0, j0, k_base, x_img, row0, xcol0, g_k0;
    };
    bool decode_ok = true;
    auto decode = [&](V wgid) -> Tile {
        Tile T{};
        V k_tile = NULL;
        V cell = NULL;
        V s_idx = NULL;
        if(spec->chiplet_swizzle)
        {
            /* Split-major cell axis: the splits count as more spatial cells. */
            V n_cells_a = e.mul(n_jt, n_it);
            V n_cells = e.mul(n_cells_a, params.p_N);
            V n_cols = SC > 1 ? e.muli(n_cells, SC) : n_cells;
            rocke_super_tile_swizzle_result_t sw = rocke_chiplet_aware_super_tile_dynamic(
                b, wgid, n_kt, n_cols, spec->swizzle_wgm, spec->num_xcds, spec->chiplet_chunk);
            if(sw.row == NULL || sw.col == NULL)
            {
                decode_ok = false;
                return T;
            }
            k_tile = sw.row;
            cell = sw.col;
            if(SC > 1)
            {
                s_idx = e.div(cell, n_cells);
                cell = e.mod(cell, n_cells);
            }
        }
        else
        {
            if(SC > 1)
            {
                /* Split index outermost: wgid = s_idx * tiles + tile. */
                V n_tiles_a = e.mul(n_jt, n_it);
                V n_tiles_b = e.mul(n_tiles_a, params.p_N);
                V n_tiles = e.mul(n_tiles_b, n_kt);
                s_idx = e.div(wgid, n_tiles);
                wgid = e.mod(wgid, n_tiles);
            }
            k_tile = e.mod(wgid, n_kt);
            cell = e.div(wgid, n_kt);
        }
        if(WT)
        {
            /* Tiles in reverse: the tiles that hold the outputs of X's last
             * element (tail_end_fix) start first, off the tail of the grid. */
            V kt_1 = e.sub(n_kt, c1);
            k_tile = e.sub(kt_1, k_tile);
            V ce_1 = e.mul(n_jt, n_it);
            V ce_2 = e.mul(ce_1, params.p_N);
            V ce_3 = e.sub(ce_2, c1);
            cell = e.sub(ce_3, cell);
            if(SC > 1)
            {
                V sc_1 = e.ci(SC - 1);
                s_idx = e.sub(sc_1, s_idx);
            }
        }
        V g_k0 = NULL;
        V grp = NULL;
        if(GR)
        {
            grp = e.div(k_tile, n_ktg);
            k_tile = e.mod(k_tile, n_ktg);
            g_k0 = e.mul(grp, K); /* the group's first output channel */
        }
        V n_ij = e.mul(n_jt, n_it);
        V n_img = e.div(cell, n_ij);
        V st = e.mod(cell, n_ij);
        V j_tile = e.mod(st, n_jt);
        V i_tile = e.div(st, n_jt);
        V i0 = e.mul(i_tile, e.ci(TI));
        V j0 = e.mul(j_tile, e.ci(TJ));
        V k_base = e.mul(k_tile, e.ci(TK));

        V x_img = e.mul(n_img, x_n_stride);
        if(GR)
        {
            /* The group's input channel planes. */
            V gx_1 = e.mul(grp, C);
            V gx_2 = e.mul(gx_1, x_c_stride);
            x_img = e.add(x_img, gx_2);
        }
        V row0_a = e.mul(i0, e.ci(S));
        V row0 = e.sub(row0_a, e.ci(p->PAD)); /* first X row */
        V xcol0 = e.mul(j0, e.ci(S)); /* first body column (multiple of 8) */
        T.s_idx = s_idx;
        T.n_img = n_img;
        T.i0 = i0;
        T.j0 = j0;
        T.k_base = k_base;
        T.x_img = x_img;
        T.row0 = row0;
        T.xcol0 = xcol0;
        T.g_k0 = g_k0;
        return T;
    };

    V wg0 = rocke_b_block_id_x(b);
    Tile T0 = decode(wg0);
    if(!decode_ok)
    {
        return NULL;
    }

    /* w_tail: per x unit (in x_units order), W minus its first load column;
     * element e is kept only when e < that (not persist, so one tile).
     * c_tail: channel group of each x unit (in x_units order) and first
     * chunk-relative channel of each W slot; masked against the chunk's
     * channels left (C % 8 == 0: whole groups / fragments). */
    std::vector<V> x_rem, x_cg, w_cin;

    /* (x units, w meta) of tile T: offsets are tile-dependent, LDS
     * destinations are not. */
    auto stage_meta = [&](const Tile& T, std::vector<XUnit>* x_out, std::vector<WSlot>* w_out) {
        V x_img = T.x_img, row0 = T.row0, xcol0 = T.xcol0, k_base = T.k_base;
        V g_k0 = T.g_k0;
        /* X staging metadata */
        const int n_kg = CK / G;
        const int NV = BODY / kAlign;

        auto unit_passes = [&](int n_units) {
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

        auto row_meta = [&](V u, int n_inner, V* inner, V* row, V* cg, V* ok_h, V* src) {
            if(n_inner > 1)
            {
                *inner = e.mod(u, e.ci(n_inner));
            }
            else
            {
                *inner = c0;
            }
            V rest = (n_inner > 1) ? e.div(u, e.ci(n_inner)) : u;
            *row = e.mod(rest, e.ci(LDS_H));
            *cg = e.div(rest, e.ci(LDS_H));
            V h;
            if(RB)
            {
                /* Band row // TI (filter row) of the dilated filter, row % TI in it. */
                V band = TI > 1 ? e.div(*row, e.ci(TI)) : *row;
                V hb = e.muli(band, DH);
                h = e.add(row0, hb);
                if(TI > 1)
                {
                    V hr = e.modi(*row, TI);
                    h = e.add(h, hr);
                }
            }
            else
            {
                h = e.add(row0, *row);
            }
            V ok_lo = e.ge(h, c0);
            V ok_hi = e.lt(h, p_Hi);
            *ok_h = e.land(ok_lo, ok_hi);
            V cc0 = e.mul(*cg, e.ci(G));
            V t1 = e.mul(cc0, x_c_stride);
            V t2 = e.add(x_img, t1);
            V t3 = e.mul(h, p_Wi);
            *src = e.add(t2, t3);
        };

        auto pos = [&](V row, V x_const_or_val, V cg) -> V {
            if(SKEW)
            {
                V y = e.addi(x_const_or_val, d.wh_lead);
                V sk_1 = e.divi(y, kAlign);
                V sk = e.muli(sk_1, SKEW * kAlign);
                V d_1 = e.muli(row, RSE);
                V d_2 = e.muli(y, CSTRIDE);
                V dd = e.add(d_1, d_2);
                V t1 = e.add(dd, sk);
                V t2 = e.muli(cg, G);
                return e.add(t1, t2);
            }
            V t1 = e.mul(row, e.ci(LDS_ROW));
            V t2 = e.add(t1, x_const_or_val);
            V t3 = e.mul(t2, e.ci(CSTRIDE));
            V t4 = e.mul(cg, e.ci(G));
            V dd = e.add(t3, t4);
            return LEAD ? e.addi(dd, LEAD) : dd;
        };

        /* Body: window columns [HALO_L, HALO_L + BODY) == input [xcol0, xcol0+BODY). */
        std::vector<XUnit>& x_units = *x_out;
        if(WH)
        {
            /* Runs v' in [0, NL + NV + NR): input columns xcol0 + 8*(v'-NL);
             * the first NL / last NR are the halo runs (one each up to 8
             * columns), their unused columns fall into the row slack. */
            const int NL = cdiv(HALO_L, kAlign), NR = cdiv(HALO_R, kAlign);
            const int n_runs = NV + NL + NR;
            for(const auto& up : unit_passes(n_kg * LDS_H * n_runs))
            {
                V u = up.first, in_tile = up.second;
                V v, row, cg, ok_h, src;
                row_meta(u, n_runs, &v, &row, &cg, &ok_h, &src);
                V vk = e.muli(v, kAlign);
                V w0 = e.add(xcol0, vk);
                if(NL)
                {
                    w0 = e.subi(w0, kAlign * NL);
                }
                if(WT)
                {
                    x_rem.push_back(e.sub(p_Wi, w0));
                }
                if(CT)
                {
                    x_cg.push_back(cg);
                }
                V v_ge = e.ge(w0, c0);
                V v_lt = e.lt(w0, p_Wi);
                V v_in = e.land(v_ge, v_lt);
                V valid = e.land(ok_h, v_in);
                if(in_tile != NULL)
                {
                    valid = e.land(valid, in_tile);
                }
                V t1 = e.add(src, w0);
                V t2 = e.mul(t1, c_eb);
                V off = e.select(valid, t2, oob);
                std::vector<int> elems;
                std::vector<V> dsts;
                for(int ee = 0; ee < kAlign; ++ee)
                {
                    int x = HALO_L - kAlign * NL + ee;
                    V cv1 = e.muli(v, kAlign);
                    V colv = e.addi(cv1, x);
                    V dd = pos(row, colv, cg);
                    if(in_tile != NULL)
                    {
                        dd = e.select(in_tile, dd, x_dump);
                    }
                    elems.push_back(ee);
                    dsts.push_back(dd);
                }
                x_units.push_back({off, elems, dsts, kAlign});
            }
        }
        for(const auto& up : unit_passes(WH ? 0 : n_kg * LDS_H * NV))
        {
            V u = up.first, in_tile = up.second;
            V v, row, cg, ok_h, src;
            row_meta(u, NV, &v, &row, &cg, &ok_h, &src);
            V vk = e.muli(v, kAlign);
            V w0 = e.add(xcol0, vk);
            if(WT)
            {
                x_rem.push_back(e.sub(p_Wi, w0));
            }
            if(CT)
            {
                x_cg.push_back(cg);
            }
            V valid_lt = e.lt(w0, p_Wi);
            V valid = e.land(ok_h, valid_lt);
            if(in_tile != NULL)
            {
                valid = e.land(valid, in_tile);
            }
            V t1 = e.add(src, w0);
            V t2 = e.mul(t1, c_eb);
            V off = e.select(valid, t2, oob);
            std::vector<int> elems;
            std::vector<V> dsts;
            for(int ee = 0; ee < kAlign; ++ee)
            {
                int x = HALO_L + ee;
                V colv;
                if(SPLIT)
                {
                    V cv1 = e.muli(v, kAlign / 2);
                    colv = e.addi(cv1, (x % 2) * d.plane_w + x / 2);
                }
                else
                {
                    V cv1 = e.muli(v, kAlign);
                    colv = e.addi(cv1, x);
                }
                V dd = pos(row, colv, cg);
                if(in_tile != NULL)
                {
                    dd = e.select(in_tile, dd, x_dump);
                }
                elems.push_back(ee);
                dsts.push_back(dd);
            }
            x_units.push_back({off, elems, dsts, kAlign});
        }

        /* Halo columns: one aligned HV-wide load per (cg, row); only the columns
         * adjacent to the body are written. */
        struct HaloSide
        {
            char side;
            int h, hv;
        };
        std::vector<HaloSide> halo_sides;
        if(HALO_L && !WH)
        {
            halo_sides.push_back({'l', HALO_L, HV_L});
        }
        if(HALO_R && !WH)
        {
            halo_sides.push_back({'r', HALO_R, HV_R});
        }
        for(const HaloSide& hs : halo_sides)
        {
            for(const auto& up : unit_passes(n_kg * LDS_H))
            {
                V u = up.first, in_tile = up.second;
                V ignore_v, row, cg, ok_h, src;
                row_meta(u, 1, &ignore_v, &row, &cg, &ok_h, &src);
                V w0;
                V valid;
                std::vector<int> elems, xs_;
                if(hs.side == 'l')
                {
                    w0 = e.subi(xcol0, hs.hv);
                    valid = e.land(ok_h, e.ge(w0, c0));
                    for(int ee = hs.hv - hs.h; ee < hs.hv; ++ee)
                    {
                        elems.push_back(ee);
                        xs_.push_back(ee - (hs.hv - hs.h));
                    }
                }
                else
                {
                    w0 = e.addi(xcol0, BODY);
                    valid = e.land(ok_h, e.lt(w0, p_Wi));
                    for(int ee = 0; ee < hs.h; ++ee)
                    {
                        elems.push_back(ee);
                        xs_.push_back(HALO_L + BODY + ee);
                    }
                }
                if(WT)
                {
                    x_rem.push_back(e.sub(p_Wi, w0));
                }
                if(CT)
                {
                    x_cg.push_back(cg);
                }
                if(in_tile != NULL)
                {
                    valid = e.land(valid, in_tile);
                }
                V t1 = e.add(src, w0);
                V t2 = e.mul(t1, c_eb);
                V off = e.select(valid, t2, oob);
                std::vector<V> dsts;
                for(int x : xs_)
                {
                    V dd = pos(row, e.ci(lds_col(spec, d, x)), cg);
                    if(in_tile != NULL)
                    {
                        dd = e.select(in_tile, dd, x_dump);
                    }
                    dsts.push_back(dd);
                }
                x_units.push_back({off, elems, dsts, hs.hv});
            }
        }

        /* W staging metadata: fragment-slot layout, [K][KH][KW][C] source. */
        const int W_SLOTS = N_TAPS * M_TILES * KATOMS * WAVE;
        std::vector<WSlot>& w_meta = *w_out;
        int w_passes = cdiv(W_SLOTS, THREADS);
        for(int j = 0; j < w_passes; ++j)
        {
            V g = e.add(tid, e.ci(j * THREADS));
            V g_lane = e.mod(g, e.ci(WAVE));
            V rest = e.div(g, e.ci(WAVE));
            V katom = e.mod(rest, e.ci(KATOMS));
            V rest2 = e.div(rest, e.ci(KATOMS));
            V m_tile = e.mod(rest2, e.ci(M_TILES));
            V tap = e.div(rest2, e.ci(M_TILES));
            V kb1 = e.mul(m_tile, e.ci(AT));
            V kb2 = e.mod(g_lane, e.ci(AT));
            V kb3 = e.add(kb1, kb2);
            V k_out = e.add(k_base, kb3);
            V ci1 = e.mul(katom, e.ci(AK));
            V ci2 = e.div(g_lane, e.ci(AT));
            V ci3 = e.mul(ci2, e.ci(FRAG));
            V c_in = e.add(ci1, ci3);
            if(CT)
            {
                w_cin.push_back(c_in);
            }
            V valid = e.lt(k_out, K);
            V lds_idx = e.mul(g, e.ci(FRAG));
            if(W_SLOTS % THREADS)
            {
                V in_tile = e.lt(g, e.ci(W_SLOTS));
                valid = e.land(valid, in_tile);
                lds_idx = e.select(in_tile, lds_idx, e.ci((int64_t)w_dump));
            }
            V k_row = GR ? e.add(g_k0, k_out) : k_out;
            V em1 = e.mul(k_row, e.ci(N_TAPS));
            V em2 = e.add(em1, tap);
            V em3 = e.mul(em2, C_W);
            V elems = e.add(em3, c_in);
            V em4 = e.mul(elems, c_eb);
            V off = e.select(valid, em4, oob);
            w_meta.push_back({off, lds_idx});
        }
    };
    std::vector<XUnit> x_units;
    std::vector<WSlot> w_meta;
    stage_meta(T0, &x_units, &w_meta);

    V x_chunk_bytes_a = e.mul(e.ci(CK), x_c_stride);
    V x_chunk_bytes = e.mul(x_chunk_bytes_a, c_eb);
    V w_chunk_bytes = e.ci(CK * EB);

    /* load_thunks: the X load of run ee of unit u, the W load of slot ws. */
    /* `off` is the unit's / slot's tile offset (tile T0's unless a
     * persistent loop carries another tile's). */
    auto load_x = [&](const XUnit& u, V off, int ee, V cx) -> V {
        V a;
        if(ee)
        {
            V t1 = e.mul(x_c_stride, e.ci(ee * EB));
            V t2 = e.add(cx, t1);
            a = e.add(off, t2);
        }
        else
        {
            a = e.add(off, cx);
        }
        return rocke_dconv_buf_load_vN(b, bf16, x_rsrc, a, c0, u.width / 2);
    };
    auto load_w = [&](V off, V cw) -> V {
        V a = e.add(off, cw);
        return rocke_dconv_buf_load_vN(b, bf16, w_rsrc, a, c0, FRAG / 2);
    };
    auto x_off = [&](const std::vector<V>* x_offs, size_t i) -> V {
        return x_offs ? (*x_offs)[i] : x_units[i].off;
    };
    auto w_off = [&](const std::vector<V>* w_offs, size_t i) -> V {
        return w_offs ? (*w_offs)[i] : w_meta[i].off;
    };

    /* The offsets of one chunk's loads, in issue order: *xl_out one per X
     * load (unit-major, G per unit), *wl_out one per W slot. `ch`: the chunk
     * index (c_tail masks; NULL without them). */
    auto load_offs = [&](V ch,
                         const std::vector<V>* x_offs,
                         const std::vector<V>* w_offs,
                         std::vector<V>* xl_out,
                         std::vector<V>* wl_out) {
        std::vector<V> xo, wo;
        for(size_t i = 0; i < x_units.size(); ++i)
        {
            xo.push_back(x_off(x_offs, i));
        }
        for(size_t i = 0; i < w_meta.size(); ++i)
        {
            wo.push_back(w_off(w_offs, i));
        }
        std::vector<std::vector<V>> x_keep;
        if(CT)
        {
            /* Channels left from this chunk's first one; units / fragments at
             * or past it read zero (out-of-bounds offset). */
            V cl_1 = e.muli(ch, CK);
            V c_left = e.sub(C, cl_1);
            if(CM)
            {
                /* Per channel load: channel cg*G + e of the chunk. */
                for(V cg : x_cg)
                {
                    V cc = G > 1 ? e.muli(cg, G) : cg;
                    std::vector<V> keep;
                    for(int ee = 0; ee < G; ++ee)
                    {
                        V ce = ee ? e.addi(cc, ee) : cc;
                        keep.push_back(e.lt(ce, c_left));
                    }
                    x_keep.push_back(keep);
                }
            }
            else
            {
                V g_left = G > 1 ? e.divi(c_left, G) : c_left;
                for(size_t i = 0; i < xo.size(); ++i)
                {
                    V in = e.lt(x_cg[i], g_left);
                    xo[i] = e.select(in, xo[i], oob);
                }
            }
            for(size_t i = 0; i < wo.size(); ++i)
            {
                V in = e.lt(w_cin[i], c_left);
                wo[i] = e.select(in, wo[i], oob);
            }
        }
        for(size_t i = 0; i < xo.size(); ++i)
        {
            for(int ee = 0; ee < G; ++ee)
            {
                V off = xo[i];
                if(!x_keep.empty())
                {
                    off = e.select(x_keep[i][(size_t)ee], xo[i], oob);
                }
                xl_out->push_back(off);
            }
        }
        *wl_out = wo;
    };

    auto issue_loads = [&](V cx,
                           V cw,
                           std::vector<V>* xs_out,
                           std::vector<V>* ws_out,
                           const std::vector<V>* x_offs,
                           const std::vector<V>* w_offs,
                           V ch) {
        std::vector<V> xl, wl;
        load_offs(ch, x_offs, w_offs, &xl, &wl);
        size_t k = 0;
        for(size_t i = 0; i < x_units.size(); ++i)
        {
            for(int ee = 0; ee < G; ++ee)
            {
                xs_out->push_back(load_x(x_units[i], xl[k++], ee, cx));
            }
        }
        for(size_t i = 0; i < w_meta.size(); ++i)
        {
            ws_out->push_back(load_w(wl[i], cw));
        }
    };

    auto commit = [&](const std::vector<V>& xs, const std::vector<V>& ws) {
        size_t i = 0;
        V zero16 = NULL;
        if(WT)
        {
            V zv = rocke_b_zero_vec(b, io, 2);
            zero16 = rocke_b_vec_extract(b, zv, 0);
        }
        for(size_t ui = 0; ui < x_units.size(); ++ui)
        {
            const XUnit& u = x_units[ui];
            std::vector<V> runs(xs.begin() + i, xs.begin() + i + G);
            i += G;
            for(size_t k = 0; k < u.elems.size(); ++k)
            {
                int elem = u.elems[k];
                V d2 = u.dsts[k];
                std::vector<V> vals;
                for(V r : runs)
                {
                    vals.push_back(rocke_b_vec_extract(b, r, elem));
                }
                if(WT)
                {
                    /* Column (first load column + e) at or past W: zero. */
                    V ec = e.ci(elem);
                    V keep = e.lt(ec, x_rem[ui]);
                    for(V& v : vals)
                    {
                        v = e.select(keep, v, zero16);
                    }
                }
                if(G == 1)
                {
                    e.smem_store(X_smem, c0, d2, vals[0], 1);
                }
                else
                {
                    V packed = rocke_b_vec_pack(b, vals.data(), (int)vals.size(), io);
                    e.smem_store(X_smem, c0, d2, packed, G);
                }
            }
        }
        for(size_t k = 0; k < w_meta.size(); ++k)
        {
            e.smem_store(W_smem, c0, w_meta[k].lds_idx, ws[k], FRAG);
        }
    };

    /* ---- LDS read bases ---------------------------------------------- */
    V lane_col = SPLIT ? lane_lo : (S > 1 ? e.muli(lane_lo, S) : lane_lo);
    V x_base_1 = e.muli(wave_n, ROWS_W * S * LDS_ROW);
    V x_base_2 = e.add(x_base_1, lane_col);
    V x_base_3 = e.mul(x_base_2, e.ci(CSTRIDE));
    V x_base_4 = e.mul(lane_hi, e.ci(FRAG));
    V x_base = e.add(x_base_3, x_base_4);
    if(LEAD)
    {
        x_base = e.addi(x_base, LEAD);
    }
    V w_base_1 = e.muli(wave_m, MT_W * KATOMS * WAVE * FRAG);
    V w_base_2 = e.mul(lane, e.ci(FRAG));
    V w_base = e.add(w_base_1, w_base_2);

    auto read_w = [&](int tap, int mt, int katom) -> V {
        int off = ((tap * M_TILES + mt) * KATOMS + katom) * WAVE * FRAG;
        V idx = e.addi(w_base, off);
        return e.smem_load(W_smem, c0, idx, io, FRAG);
    };

    auto col_off = [&](int cb, int s) -> int {
        if(SPLIT)
        {
            return (s % 2) * d.plane_w + cb * AT + s / 2;
        }
        return cb * AT * S + s;
    };

    std::map<int, V> skew_bases;
    auto skew_base = [&](int r) -> V {
        /* Lane part of window column c' + l (c' = 8q + r): the skew of
         * c' + l is (q + (r + l) // 8) * SKEW units. */
        auto it = skew_bases.find(r);
        if(it != skew_bases.end())
        {
            return it->second;
        }
        V sk_1 = e.addi(lane_col, r);
        V sk = e.divi(sk_1, kAlign);
        V b1 = e.muli(wave_n, ROWS_W * S * RSE);
        V b2 = e.muli(lane_col, CSTRIDE);
        V b3 = e.add(b1, b2);
        V b4 = e.muli(sk, SKEW * kAlign);
        V b5 = e.muli(lane_hi, FRAG);
        V b6 = e.add(b4, b5);
        V base = e.add(b3, b6);
        skew_bases[r] = base;
        return base;
    };

    auto read_x = [&](int lrow, int cb, int s, int katom) -> V {
        if(SKEW)
        {
            int cp = col_off(cb, s) + d.wh_lead;
            int q = cp / kAlign, r = cp % kAlign;
            int off = lrow * RSE + cp * CSTRIDE + q * SKEW * kAlign + katom * AK;
            V base = skew_base(r);
            V idx = e.addi(base, off);
            return e.smem_load(X_smem, c0, idx, io, FRAG);
        }
        int off = (lrow * LDS_ROW + col_off(cb, s)) * CSTRIDE + katom * AK;
        V idx = e.addi(x_base, off);
        return e.smem_load(X_smem, c0, idx, io, FRAG);
    };

    auto mfma = [&](V a, V bb, V acc) -> V {
        if(strcmp(spec->atom, "32x32x16") == 0)
        {
            return bf16 ? rocke_b_mfma_f32_32x32x16_bf16(b, a, bb, acc)
                        : rocke_b_mfma_f32_32x32x16_f16(b, a, bb, acc);
        }
        if(strcmp(spec->atom, "32x32x8") == 0)
        {
            return bf16 ? rocke_b_mfma_f32_32x32x8_bf16(b, a, bb, acc)
                        : rocke_b_mfma_f32_32x32x8_f16(b, a, bb, acc);
        }
        if(strcmp(spec->atom, "16x16x32") == 0)
        {
            return bf16 ? rocke_b_mfma_f32_16x16x32_bf16(b, a, bb, acc)
                        : rocke_b_mfma_f32_16x16x32_f16(b, a, bb, acc);
        }
        return bf16 ? rocke_b_mfma_f32_16x16x16_bf16(b, a, bb, acc)
                    : rocke_b_mfma_f32_16x16x16_f16(b, a, bb, acc);
    };

    std::map<std::tuple<int, int, int>, int> acc_idx;
    for(int row = 0; row < ROWS_W; ++row)
    {
        for(int cb = 0; cb < NCB; ++cb)
        {
            for(int mt = 0; mt < MT_W; ++mt)
            {
                int idx = (int)acc_idx.size();
                acc_idx[{row, cb, mt}] = idx;
            }
        }
    }
    int n_acc = (int)acc_idx.size();

    const int N_MFMA = KATOMS * KW * KH * ROWS_W * NCB * MT_W;

    auto emit_mfmas = [&](std::vector<V>& accs, const std::function<void(int)>& hook) {
        /* Tap column s outer: the X fragments of one (row, cb, s) are reused
         * by every r that lands on the same window row. */
        int n = 0;
        for(int katom = 0; katom < KATOMS; ++katom)
        {
            std::map<std::pair<int, int>, V> wf;
            for(int s = 0; s < KW; ++s)
            {
                std::map<std::pair<int, int>, V> xf;
                for(int r = 0; r < KH; ++r)
                {
                    int tap = r * KW + s;
                    for(int mt = 0; mt < MT_W; ++mt)
                    {
                        auto key = std::make_pair(tap, mt);
                        if(wf.find(key) == wf.end())
                        {
                            wf[key] = read_w(tap, mt, katom);
                        }
                    }
                    for(int row = 0; row < ROWS_W; ++row)
                    {
                        int lrow = RB ? r * TI + row : row * S + r * DH;
                        for(int cb = 0; cb < NCB; ++cb)
                        {
                            auto key = std::make_pair(lrow, cb);
                            if(xf.find(key) == xf.end())
                            {
                                xf[key] = read_x(lrow, cb, s * DW, katom);
                            }
                            for(int mt = 0; mt < MT_W; ++mt)
                            {
                                if(hook)
                                {
                                    hook(n);
                                }
                                n += 1;
                                int ix = acc_idx[{row, cb, mt}];
                                accs[ix] = mfma(xf[key], wf[{tap, mt}], accs[ix]);
                            }
                        }
                    }
                }
            }
        }
    };

    auto epilogue = [&](const std::vector<V>& accs_out, const Tile& T) -> bool {
        /* ---- epilogue: NKHW, wo-contiguous dwordx2 stores ------------------ */
        V k_wave_1 = e.muli(wave_m, MT_W * AT);
        V k_wave = e.add(T.k_base, k_wave_1);
        V i_wave_1 = e.muli(wave_n, ROWS_W);
        V i_wave = e.add(T.i0, i_wave_1);
        V y_img = e.mul(T.n_img, y_n_stride);
        V c_f32 = NULL;
        if(SC > 1)
        {
            /* D is the fp32 workspace: slab s_idx of [split_c, N, K, Ho, Wo]. */
            V slab_1 = e.mul(params.p_N, y_n_stride);
            V slab = e.mul(T.s_idx, slab_1);
            y_img = e.add(y_img, slab);
            c_f32 = e.ci(4);
        }
        V lane_j = e.muli(lane_hi, 4);
        for(int mt = 0; mt < MT_W; ++mt)
        {
            V kw1 = e.addi(k_wave, mt * AT);
            V k_out = e.add(kw1, lane_lo);
            V k_ok = e.lt(k_out, K);
            V k_row = GR ? e.add(T.g_k0, k_out) : k_out;
            V k_off_1 = e.mul(k_row, y_k_stride);
            V k_off = e.add(y_img, k_off_1);
            for(int row = 0; row < ROWS_W; ++row)
            {
                V ho = e.addi(i_wave, row);
                V hk_ok_1 = e.lt(ho, p_Ho);
                V hk_ok = e.land(k_ok, hk_ok_1);
                V row_off_1 = e.mul(ho, p_Wo);
                V row_off = e.add(k_off, row_off_1);
                for(int cb = 0; cb < NCB; ++cb)
                {
                    V acc = accs_out[acc_idx[{row, cb, mt}]];
                    V vals = SC > 1 ? acc : rocke_dconv_trunc_f32(b, bf16, acc);
                    for(int q = 0; q < QUADS; ++q)
                    {
                        V wo_const = e.ci(cb * AT + q * (AT / 4));
                        V wo_inner = e.add(wo_const, lane_j);
                        V wo = e.add(T.j0, wo_inner);
                        std::vector<V> comps;
                        for(int ee = 0; ee < 4; ++ee)
                        {
                            comps.push_back(rocke_b_vec_extract(b, vals, 4 * q + ee));
                        }
                        V vec = NULL;
                        if(SC == 1)
                        {
                            vec = rocke_b_vec_pack(b, comps.data(), 4, io);
                        }
                        V d_el = e.add(row_off, wo);
                        V wo3 = e.addi(wo, 3);
                        V full_lt = e.lt(wo3, p_Wo);
                        V full = e.land(hk_ok, full_lt);
                        if(SC > 1)
                        {
                            rocke_if_else_t bs = rocke_b_scf_if_else(b, full);
                            if(bs.then_region == NULL || bs.else_region == NULL)
                            {
                                return false;
                            }
                            rocke_b_region_enter(b, bs.then_region);
                            {
                                V d_el_b = e.mul(d_el, c_f32);
                                V packed = rocke_b_vec_pack(b, comps.data(), 4, rocke_f32());
                                rocke_b_buffer_store_vN_f32(b, y_rsrc, d_el_b, c0, packed, 4);
                            }
                            rocke_b_region_leave(b);
                            rocke_b_region_enter(b, bs.else_region);
                            {
                                for(int ee = 0; ee < 4; ++ee)
                                {
                                    V we = ee ? e.addi(wo, ee) : wo;
                                    V ok_e_lt = e.lt(we, p_Wo);
                                    V ok_e = e.land(hk_ok, ok_e_lt);
                                    V de = ee ? e.addi(d_el, ee) : d_el;
                                    V deb = e.mul(de, c_f32);
                                    V o = e.select(ok_e, deb, oob);
                                    rocke_b_buffer_store_f32(b, y_rsrc, o, c0, comps[ee]);
                                }
                            }
                            rocke_b_region_leave(b);
                            continue;
                        }
                        rocke_if_else_t br = rocke_b_scf_if_else(b, full);
                        if(br.then_region == NULL || br.else_region == NULL)
                        {
                            return false;
                        }
                        rocke_b_region_enter(b, br.then_region);
                        {
                            V d_el_b = e.mul(d_el, c_eb);
                            rocke_dconv_buf_store_vN(b, bf16, y_rsrc, d_el_b, c0, vec, 2);
                        }
                        rocke_b_region_leave(b);
                        rocke_b_region_enter(b, br.else_region);
                        {
                            for(int ee = 0; ee < 4; ++ee)
                            {
                                V we = ee ? e.addi(wo, ee) : wo;
                                V ok_e_lt = e.lt(we, p_Wo);
                                V ok_e = e.land(hk_ok, ok_e_lt);
                                V de = ee ? e.addi(d_el, ee) : d_el;
                                V deb = e.mul(de, c_eb);
                                V o = e.select(ok_e, deb, oob);
                                if(bf16)
                                {
                                    rocke_b_buffer_store_bf16(b, y_rsrc, o, c0, comps[ee]);
                                }
                                else
                                {
                                    rocke_b_buffer_store_f16(b, y_rsrc, o, c0, comps[ee]);
                                }
                            }
                        }
                        rocke_b_region_leave(b);
                    }
                }
            }
        }
        return true;
    };

    /* w_tail, W odd: X's last element read as zero (tail_end_load). The tiles
     * that hold its outputs -- the last image's, near the bottom right; first
     * in the (reversed) tile order -- add its products after their epilogue,
     * (k, tap) items by lane (every wave the same, the loads issued
     * together); a uniform branch for every other tile. */
    auto tail_end_fix = [&](const Tile& T) {
        /* Its outputs: rows (Hi - 1 + PAD - r*DH) / S, columns likewise. */
        auto span = [&](V n_in, int pad, int k, int dd, V* lo, V* hi_out) {
            V hi = e.addi(n_in, pad - 1);
            V l1 = e.subi(hi, (int64_t)(k - 1) * dd);
            *lo = e.divi(l1, S);
            *hi_out = e.divi(hi, S);
        };
        const int pad_w = rocke_direct_conv_problem_pad_w(p);
        V ho_lo, ho_hi, wo_lo, wo_hi;
        span(p_Hi, p->PAD, KH, DH, &ho_lo, &ho_hi);
        span(p_Wi, pad_w, KW, DW, &wo_lo, &wo_hi);
        V h1 = e.land(p_Wi, c1);
        V h2 = rocke_b_cmp_ne(b, h1, c0);
        V h3 = e.sub(params.p_N, c1);
        V h4 = e.eq(T.n_img, h3);
        V hit = e.land(h2, h4);
        V r1 = rocke_b_cmp_le(b, T.i0, ho_hi);
        V r2 = e.addi(T.i0, TI);
        V r3 = rocke_b_cmp_gt(b, r2, ho_lo);
        V r4 = e.land(r1, r3);
        V q1 = rocke_b_cmp_le(b, T.j0, wo_hi);
        V q2 = e.addi(T.j0, TJ);
        V q3 = rocke_b_cmp_gt(b, q2, wo_lo);
        V q4 = e.land(q1, q3);
        V rq = e.land(r4, q4);
        hit = e.land(hit, rq);
        if(GR)
        {
            V g1 = e.add(T.g_k0, K);
            V g2 = e.eq(g1, K_img);
            hit = e.land(hit, g2);
        }
        if(SC > 1)
        {
            V s1 = e.eqi(T.s_idx, SC - 1);
            hit = e.land(hit, s1);
        }
        e.if_(hit, [&]() {
            rocke_b_sync_fence(b, "workgroup"); /* the epilogue's stores */
            V nb = e.subi(params.A_bytes, 2);
            V k0 = e.ci(0);
            V xl = bf16 ? rocke_b_buffer_load_bf16(b, x_rsrc, nb, k0)
                        : rocke_b_buffer_load_f16(b, x_rsrc, nb, k0);
            V x = rocke_b_cast_to_f32(b, xl);
            V y_img = e.mul(T.n_img, y_n_stride);
            if(SC > 1)
            {
                V sl1 = e.mul(params.p_N, y_n_stride);
                V sl2 = e.mul(T.s_idx, sl1);
                y_img = e.add(y_img, sl2);
            }
            /* Every wave does all the items, by lane (nothing per thread kept
             * live across the main loop for it): the loads and the sums before
             * a barrier, the stores after, so the waves store the same values.
             * Batches of at most 8 items per lane; no two items share an
             * output. */
            V ti = rocke_b_lane_id(b);
            struct Item
            {
                V ok, w_el, y_el;
            };
            std::vector<Item> items;
            const int n_items = cdiv(TK * N_TAPS, WAVE);
            for(int j = 0; j < n_items; ++j)
            {
                V it = j ? e.addi(ti, (int64_t)j * WAVE) : ti;
                V kk = e.modi(it, TK);
                V tap = e.divi(it, TK);
                V r = KW > 1 ? e.divi(tap, KW) : tap;
                V s_ = KW > 1 ? e.modi(tap, KW) : c0;
                V k = e.add(T.k_base, kk);
                V o1 = e.lti(tap, N_TAPS);
                V o2 = e.lt(k, K);
                V ok = e.land(o1, o2);
                V k_row = GR ? e.add(T.g_k0, k) : k;
                V hn1 = e.addi(p_Hi, p->PAD - 1);
                V hn2 = e.muli(r, DH);
                V hn = e.sub(hn1, hn2);
                V wn1 = e.addi(p_Wi, pad_w - 1);
                V wn2 = e.muli(s_, DW);
                V wn = e.sub(wn1, wn2);
                V ho = S > 1 ? e.divi(hn, S) : hn;
                V wo = S > 1 ? e.divi(wn, S) : wn;
                V a1 = e.ge(hn, c0);
                V a2 = e.lt(ho, p_Ho);
                V a3 = e.land(a1, a2);
                ok = e.land(ok, a3);
                V b1 = e.ge(wn, c0);
                V b2 = e.lt(wo, p_Wo);
                V b3 = e.land(b1, b2);
                ok = e.land(ok, b3);
                if(S > 1)
                {
                    V m1 = e.modi(hn, S);
                    V m2 = e.modi(wn, S);
                    V rem = e.add(m1, m2);
                    V m3 = e.eq(rem, c0);
                    ok = e.land(ok, m3);
                }
                auto tail_in = [&](V xv, int n) {
                    V nv = e.ci(n);
                    V t1 = e.gei(xv, 0);
                    V t2 = e.lt(xv, nv);
                    return e.land(t1, t2);
                };
                V d1 = e.sub(ho, T.i0);
                V d2 = tail_in(d1, TI);
                ok = e.land(ok, d2);
                V d3 = e.sub(wo, T.j0);
                V d4 = tail_in(d3, TJ);
                ok = e.land(ok, d4);
                V we1 = e.muli(k_row, N_TAPS);
                V we2 = e.add(we1, tap);
                V we3 = e.mul(we2, C_W);
                V we4 = e.sub(C, c1);
                V w_el = e.add(we3, we4);
                V ye1 = e.mul(k_row, y_k_stride);
                V ye2 = e.add(y_img, ye1);
                V ye3 = e.mul(ho, p_Wo);
                V ye4 = e.add(ye3, wo);
                V y_el = e.add(ye2, ye4);
                items.push_back({ok, w_el, y_el});
            }
            V eb_y = SC > 1 ? e.ci(4) : c_eb;
            for(size_t q = 0; q < items.size(); q += 8)
            {
                size_t qe = q + 8 < items.size() ? q + 8 : items.size();
                std::vector<V> ys, ws, yv, outs;
                for(size_t i = q; i < qe; ++i)
                {
                    V t = e.mul(items[i].y_el, eb_y);
                    ys.push_back(e.select(items[i].ok, t, oob));
                }
                for(size_t i = q; i < qe; ++i)
                {
                    V t = e.mul(items[i].w_el, c_eb);
                    V o = e.select(items[i].ok, t, oob);
                    ws.push_back(rocke_b_buffer_load(b, w_rsrc, o, c0, io));
                }
                for(V o : ys)
                {
                    yv.push_back(rocke_b_buffer_load(b, y_rsrc, o, c0, SC > 1 ? rocke_f32() : io));
                }
                for(size_t i = 0; i < ws.size(); ++i)
                {
                    V cur = SC > 1 ? yv[i] : rocke_b_cast_to_f32(b, yv[i]);
                    V wf = rocke_b_cast_to_f32(b, ws[i]);
                    V prod = rocke_b_fmul(b, x, wf);
                    V out = rocke_b_fadd(b, cur, prod);
                    if(SC == 1)
                    {
                        out = bf16 ? rocke_b_trunc_f32_to_bf16(b, out)
                                   : rocke_b_trunc_f32_to_f16(b, out);
                    }
                    outs.push_back(out);
                }
                rocke_b_s_waitcnt(b, 0, -1, -1);
                rocke_b_sync_fence(b, "workgroup"); /* every wave's loads before a store */
                for(size_t i = 0; i < ys.size(); ++i)
                {
                    if(SC > 1)
                    {
                        rocke_b_buffer_store_f32(b, y_rsrc, ys[i], c0, outs[i]);
                    }
                    else if(bf16)
                    {
                        rocke_b_buffer_store_bf16(b, y_rsrc, ys[i], c0, outs[i]);
                    }
                    else
                    {
                        rocke_b_buffer_store_f16(b, y_rsrc, ys[i], c0, outs[i]);
                    }
                }
            }
        });
    };

    /* MFMAs of the staged chunk with the loads of chunk (cx, cw) issued among
     * them (offsets x_offs / w_offs, NULL = tile T0's); fills *xs_n / *ws_n. */
    auto chunk_mfmas = [&](std::vector<V>& accs,
                           V cx,
                           V cw,
                           const std::vector<V>* x_offs,
                           const std::vector<V>* w_offs,
                           std::vector<V>* xs_n,
                           std::vector<V>* ws_n,
                           V ch) {
        if(spec->load_spread)
        {
            /* W loads first (L2 hits), then X; group g goes in before MFMA
             * g * N_MFMA / load_spread, pinned by scheduling barriers. */
            struct Ld
            {
                bool is_x;
                int i;
                const XUnit* u;
                int ee;
                V off;
            };
            std::vector<Ld> order;
            std::vector<V> xl, wl;
            load_offs(ch, x_offs, w_offs, &xl, &wl);
            for(size_t i = 0; i < w_meta.size(); ++i)
            {
                order.push_back({false, (int)i, NULL, 0, wl[i]});
            }
            int xi = 0;
            for(size_t i = 0; i < x_units.size(); ++i)
            {
                for(int ee = 0; ee < G; ++ee)
                {
                    order.push_back({true, xi, &x_units[i], ee, xl[(size_t)xi]});
                    ++xi;
                }
            }
            const int LS = spec->load_spread < N_MFMA ? spec->load_spread : N_MFMA;
            const int per = cdiv((int)order.size(), LS);
            std::map<int, std::pair<int, int>> at; /* MFMA index -> [lo, hi) of order */
            for(int g = 0; g < LS; ++g)
            {
                int lo = g * per < (int)order.size() ? g * per : (int)order.size();
                int hi = (g + 1) * per < (int)order.size() ? (g + 1) * per : (int)order.size();
                at[g * N_MFMA / LS] = {lo, hi};
            }
            xs_n->assign((size_t)xi, NULL);
            ws_n->assign(w_meta.size(), NULL);
            emit_mfmas(accs, [&](int n) {
                auto it = at.find(n);
                if(it == at.end() || it->second.first >= it->second.second)
                {
                    return;
                }
                if(n)
                {
                    rocke_b_sched_barrier(b, 0);
                }
                for(int k = it->second.first; k < it->second.second; ++k)
                {
                    const Ld& ld = order[(size_t)k];
                    if(ld.is_x)
                    {
                        (*xs_n)[(size_t)ld.i] = load_x(*ld.u, ld.off, ld.ee, cx);
                    }
                    else
                    {
                        (*ws_n)[(size_t)ld.i] = load_w(ld.off, cw);
                    }
                }
                rocke_b_sched_barrier(b, 0);
            });
        }
        else
        {
            issue_loads(cx, cw, xs_n, ws_n, x_offs, w_offs, ch);
            if(spec->pin_prefetch)
            {
                rocke_b_sched_barrier(b, 0);
            }
            emit_mfmas(accs, nullptr);
        }
    };

    if(spec->persist)
    {
        /* Flattened (tile, chunk) loop over tiles wg0, wg0 + GP, ... (GP is a
         * multiple of num_xcds, so every tile stays on the workgroup's XCD and
         * the chiplet remap of decode() keeps its meaning). */
        V GP = e.ci((int64_t)spec->persist * spec->num_cus);
        V nc_a = e.div(C, e.ci(CK));
        V n_chunks = e.smax(nc_a, c1);
        V nt_a = e.mul(n_jt, n_it);
        V nt_b = e.mul(nt_a, params.p_N);
        V n_tiles = e.mul(nt_b, n_kt);
        V mt_a = e.sub(n_tiles, wg0);
        V mt_b = e.sub(GP, c1);
        V mt_c = e.add(mt_a, mt_b);
        V my_tiles = e.div(mt_c, GP);
        std::vector<V> xs0, ws0;
        issue_loads(c0, c0, &xs0, &ws0, nullptr, nullptr, NULL);
        const size_t n_x = xs0.size(), n_w = ws0.size();
        const size_t n_xo = x_units.size(), n_wo = w_meta.size();
        V zero = rocke_b_zero_vec_f32(b, ACC);
        std::vector<std::string> names;
        std::vector<V> inits;
        for(int i = 0; i < n_acc; ++i)
        {
            names.push_back("acc" + std::to_string(i));
            inits.push_back(zero);
        }
        for(size_t i = 0; i < n_x; ++i)
        {
            names.push_back("xs" + std::to_string(i));
            inits.push_back(xs0[i]);
        }
        for(size_t i = 0; i < n_w; ++i)
        {
            names.push_back("ws" + std::to_string(i));
            inits.push_back(ws0[i]);
        }
        names.push_back("ps_ch");
        inits.push_back(c0);
        names.push_back("ps_t");
        inits.push_back(wg0);
        for(size_t i = 0; i < n_xo; ++i)
        {
            names.push_back("ps_xo" + std::to_string(i));
            inits.push_back(x_units[i].off);
        }
        for(size_t i = 0; i < n_wo; ++i)
        {
            names.push_back("ps_wo" + std::to_string(i));
            inits.push_back(w_meta[i].off);
        }
        std::vector<const rocke_type_t*> acc_types((size_t)n_acc, zero->type);
        std::vector<const rocke_type_t*> off_types(n_xo + n_wo, c0->type);
        bool ok = true;
        /* if_else with results: then_fn / else_fn return the yielded values. */
        auto if_else = [&](V cond,
                           const std::vector<const rocke_type_t*>& types,
                           const std::function<std::vector<V>()>& then_fn,
                           const std::function<std::vector<V>()>& else_fn) {
            rocke_if_else_t ife
                = rocke_b_scf_if_else_results(b, cond, types.data(), (int)types.size());
            if(ife.op == NULL || ife.then_region == NULL || ife.else_region == NULL)
            {
                ok = false;
                return std::vector<V>(types.size(), c0);
            }
            rocke_b_region_enter(b, ife.then_region);
            std::vector<V> tv = then_fn();
            rocke_b_scf_yield(b, tv.data(), (int)tv.size());
            rocke_b_region_leave(b);
            rocke_b_region_enter(b, ife.else_region);
            std::vector<V> fv = else_fn();
            rocke_b_scf_yield(b, fv.data(), (int)fv.size());
            rocke_b_region_leave(b);
            return std::vector<V>(ife.op->results, ife.op->results + ife.op->num_results);
        };
        /* Epilogue of tile `wgid` in the then-branch, zeroed accumulators out;
         * the accumulators pass through the else-branch. */
        auto epilogue_if = [&](V cond, const std::vector<V>& accs, const std::function<V()>& wgid) {
            return if_else(
                cond,
                acc_types,
                [&]() {
                    V w = wgid();
                    Tile T = decode(w);
                    if(!decode_ok || !epilogue(accs, T))
                    {
                        ok = false;
                    }
                    std::vector<V> zs;
                    for(int i = 0; i < n_acc; ++i)
                    {
                        zs.push_back(rocke_b_zero_vec_f32(b, ACC));
                    }
                    return zs;
                },
                [&]() { return accs; });
        };
        V n_iter = e.mul(my_tiles, n_chunks);
        auto ps_body = [&](V it, const std::vector<V>& carried) -> std::vector<V> {
            size_t o = 0;
            std::vector<V> accs(carried.begin(), carried.begin() + n_acc);
            o += (size_t)n_acc;
            std::vector<V> xs(carried.begin() + o, carried.begin() + o + n_x);
            o += n_x;
            std::vector<V> ws(carried.begin() + o, carried.begin() + o + n_w);
            o += n_w;
            V ch = carried[o], t = carried[o + 1];
            o += 2;
            std::vector<V> xo(carried.begin() + o, carried.begin() + o + n_xo);
            o += n_xo;
            std::vector<V> wo(carried.begin() + o, carried.begin() + o + n_wo);
            rocke_b_sync_fence(b, "workgroup");
            commit(xs, ws);
            rocke_b_sync_fence(b, "workgroup");
            if(spec->persist_ep)
            {
                /* Epilogue of the previous tile, now that its staging is done. */
                V first = e.eq(ch, c0);
                V not_iter0 = rocke_b_cmp_ne(b, it, c0);
                V prev = e.land(first, not_iter0);
                accs = epilogue_if(prev, accs, [&]() { return e.sub(t, GP); });
            }
            V last_1 = e.sub(n_chunks, c1);
            V last = e.eq(ch, last_1);
            /* Prefetch target: chunk 0 of the next tile after the last chunk
             * (clamped to a real tile past this workgroup's final one). */
            std::vector<V> nb = if_else(
                last,
                off_types,
                [&]() {
                    V tn_1 = e.add(t, GP);
                    V tn_2 = e.sub(n_tiles, c1);
                    V t_n = e.smin(tn_1, tn_2);
                    Tile Tn = decode(t_n);
                    if(!decode_ok)
                    {
                        ok = false;
                    }
                    std::vector<XUnit> xu;
                    std::vector<WSlot> wm;
                    stage_meta(Tn, &xu, &wm);
                    std::vector<V> out;
                    for(const XUnit& u : xu)
                    {
                        out.push_back(u.off);
                    }
                    for(const WSlot& m : wm)
                    {
                        out.push_back(m.off);
                    }
                    return out;
                },
                [&]() {
                    std::vector<V> out = xo;
                    out.insert(out.end(), wo.begin(), wo.end());
                    return out;
                });
            std::vector<V> xo_n(nb.begin(), nb.begin() + n_xo);
            std::vector<V> wo_n(nb.begin() + n_xo, nb.end());
            V ch_1 = e.add(ch, c1);
            V ch_n = e.select(last, c0, ch_1);
            V cx = e.mul(ch_n, x_chunk_bytes);
            V cw = e.mul(ch_n, w_chunk_bytes);
            std::vector<V> xs_n, ws_n;
            chunk_mfmas(accs, cx, cw, &xo_n, &wo_n, &xs_n, &ws_n, NULL);
            if(!spec->persist_ep)
            {
                accs = epilogue_if(last, accs, [&]() { return t; });
            }
            V tn2_1 = e.add(t, GP);
            V t_n2 = e.select(last, tn2_1, t);
            std::vector<V> out = accs;
            out.insert(out.end(), xs_n.begin(), xs_n.end());
            out.insert(out.end(), ws_n.begin(), ws_n.end());
            out.push_back(ch_n);
            out.push_back(t_n2);
            out.insert(out.end(), xo_n.begin(), xo_n.end());
            out.insert(out.end(), wo_n.begin(), wo_n.end());
            return out;
        };
        std::vector<V> res = e.for_iter(c0, n_iter, c1, names, inits, "c_iter", ps_body);
        if(!ok || res.size() != names.size())
        {
            return NULL;
        }
        if(spec->persist_ep)
        {
            V t_end = res[(size_t)n_acc + n_x + n_w + 1];
            V tl = e.sub(t_end, GP);
            Tile T = decode(tl);
            std::vector<V> accs_end(res.begin(), res.begin() + n_acc);
            if(!decode_ok || !epilogue(accs_end, T))
            {
                return NULL;
            }
        }
        return rocke_ir_builder_ok(b) ? b->kernel : NULL;
    }

    std::vector<V> xs0, ws0;
    V n_chunks = NULL;
    V c_start = NULL;
    if(SC > 1)
    {
        V nc_1 = e.divi(C, CK);
        V nc_2 = e.smax(nc_1, c1);
        n_chunks = e.divi(nc_2, SC);
        c_start = e.mul(T0.s_idx, n_chunks);
        V cx0 = e.mul(c_start, x_chunk_bytes);
        V cw0 = e.mul(c_start, w_chunk_bytes);
        issue_loads(cx0, cw0, &xs0, &ws0, nullptr, nullptr, NULL);
    }
    else
    {
        issue_loads(c0, c0, &xs0, &ws0, nullptr, nullptr, CT ? c0 : NULL);
    }
    size_t n_x = xs0.size();
    V zero = rocke_b_zero_vec_f32(b, ACC);

    std::vector<std::string> names;
    std::vector<V> inits;
    for(int i = 0; i < n_acc; ++i)
    {
        names.push_back("acc" + std::to_string(i));
        inits.push_back(zero);
    }
    for(size_t i = 0; i < xs0.size(); ++i)
    {
        names.push_back("xs" + std::to_string(i));
        inits.push_back(xs0[i]);
    }
    for(size_t i = 0; i < ws0.size(); ++i)
    {
        names.push_back("ws" + std::to_string(i));
        inits.push_back(ws0[i]);
    }
    if(CT)
    {
        n_chunks = e.cdivi(C, CK);
    }
    else if(SC == 1)
    {
        V n_chunks_a = e.div(C, e.ci(CK));
        n_chunks = e.smax(n_chunks_a, c1);
    }

    auto body_fn = [&](V c_iv, const std::vector<V>& carried) -> std::vector<V> {
        std::vector<V> accs(carried.begin(), carried.begin() + n_acc);
        std::vector<V> xs(carried.begin() + n_acc, carried.begin() + n_acc + n_x);
        std::vector<V> ws(carried.begin() + n_acc + n_x, carried.end());
        rocke_b_sync_fence(b, "workgroup");
        commit(xs, ws);
        rocke_b_sync_fence(b, "workgroup");
        V c_next;
        if(SC > 1)
        {
            V cn_1 = e.add(c_start, c_iv);
            c_next = e.add(cn_1, c1);
        }
        else
        {
            c_next = e.add(c_iv, c1);
        }
        V cx = e.mul(c_next, x_chunk_bytes);
        V cw = e.mul(c_next, w_chunk_bytes);
        std::vector<V> xs_n, ws_n;
        chunk_mfmas(accs, cx, cw, nullptr, nullptr, &xs_n, &ws_n, CT ? c_next : NULL);
        std::vector<V> out = accs;
        out.insert(out.end(), xs_n.begin(), xs_n.end());
        out.insert(out.end(), ws_n.begin(), ws_n.end());
        return out;
    };
    std::vector<V> loop_results = e.for_iter(c0, n_chunks, c1, names, inits, "c_iter", body_fn);
    std::vector<V> accs_out(loop_results.begin(), loop_results.begin() + n_acc);
    if(!epilogue(accs_out, T0))
    {
        return NULL;
    }
    if(WT)
    {
        tail_end_fix(T0);
    }
    return rocke_ir_builder_ok(b) ? b->kernel : NULL;
}

} // namespace

extern "C" rocke_kernel_def_t* rocke_build_direct_nchw_fwd(rocke_ir_builder_t* b,
                                                           const rocke_direct_nchw_fwd_spec_t* spec,
                                                           const char* arch)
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
    if(!rocke_direct_nchw_fwd_is_valid_spec(spec, arch, reason, sizeof reason))
    {
        std::string prefix = std::string("invalid DirectNchwFwdSpec for ") + arch;
        fail_invalid(b, prefix.c_str(), reason);
        return NULL;
    }
    Atom atom;
    Derived d{};
    char dummy[ROCKE_ERR_MSG_CAP];
    if(!validate_host(spec, &atom, &d, dummy, sizeof dummy))
    {
        return NULL;
    }
    (void)atom;
    if(spec->smallk)
    {
        return rocke_dnf::build_smallk(b, spec, arch);
    }
    return build_kernel(b, spec, d);
}

extern "C" rocke_kernel_def_t* rocke_build_direct_nchw_fwd_new(
    rocke_ir_builder_t* b, const rocke_direct_nchw_fwd_spec_t* spec, const char* arch)
{
    return rocke_dwg::build_new(
        b,
        spec != NULL,
        "build_direct_conv_nchw_fwd",
        [&](char* out, size_t cap) { return rocke_direct_nchw_fwd_kernel_name(spec, out, cap); },
        [&]() { return rocke_build_direct_nchw_fwd(b, spec, arch); });
}

extern "C" rocke_status_t
    rocke_direct_nchw_fwd_lower_to_llvm(const rocke_direct_nchw_fwd_spec_t* spec,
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
        "build_direct_conv_nchw_fwd failed",
        [&](rocke_ir_builder_t* b) { return rocke_build_direct_nchw_fwd_new(b, spec, arch); });
}
