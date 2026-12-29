// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * conv_direct_nchw_dgrad.cpp -- C++ engine port of
 * library/kernels/common/conv_direct_nchw_dgrad.py: the native-NCHW direct
 * dgrad convolution (build_direct_conv_nchw_dgrad). dY is consumed in NKHW and
 * dX produced in NCHW, directly -- no host transpose of the activations.
 *
 * Every IR op (including each arith.constant) is emitted in the order the
 * Python builder emits it; see the byte-identity contract at the top of
 * rocke/instance_conv_direct_wgrad_internal.hpp, which this port reuses (the
 * `Em` helpers: at most one emitting argument per call).
 */
#include "rocke/instance_conv_direct_nchw_dgrad.h"

#include <string.h>

#include <map>
#include <string>
#include <utility>
#include <vector>

#include "rocke/arch_target.h"
#include "rocke/helper_helper_rocke.helpers.spec.h" /* rocke_kernel_name_join */
#include "rocke/instance_conv_direct_grouped_internal.h" /* rocke_dconv_* */
#include "rocke/instance_conv_direct_nchw_common_internal.hpp" /* rocke_dnchw:: */
#include "rocke/instance_conv_direct_nchw_dgrad_internal.hpp" /* rocke_dnd:: */
#include "rocke/instance_conv_direct_wgrad_internal.hpp" /* Em, V, cdiv, fail_invalid, build_new */

using rocke_dnchw::Atom;
using rocke_dnchw::atom_lookup;
using rocke_dnchw::halo_vec;
using rocke_dnchw::kAlign;
using rocke_dnchw::kOobBase;
using rocke_dwg::cdiv;
using rocke_dwg::Em;
using rocke_dwg::fail_invalid;
using rocke_dwg::problem_dtype_ok;
using rocke_dwg::problem_is_bf16;
using rocke_dwg::V;

namespace
{

/* Widest halo (columns per side) the multi-run halo staging takes. */
constexpr int kMaxHalo = 64;

using rocke_dnd::phase_taps;
using rocke_dnd::span;

/* Every host-computed (compile-time) geometry constant of the spec: the C++
 * twin of DirectNchwDgradSpec's @property methods, computed once the atom is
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
    long long threads_per_block; /* saturating product of unvalidated knobs */
    int d_h_lo, d_h_hi;
    int d_w_lo, d_w_hi;
    int halo_l, halo_r;
    /* A halo past 8 columns: whole 8-column halo runs. */
    bool wide_halo;
    int halo_runs_l, halo_runs_r;
    int col_lead;
    int lds_h, lds_w;
    long long c_stride; /* lds_pad is unbounded until validated */
    long long lds_x_elems;
    long long lds_w_elems;
    long long lds_bytes;
    int n_phases;
    long long acc_vgprs;
    rocke_dnd::Taps taps_h, taps_w;
};

Derived derive(const rocke_direct_nchw_dgrad_spec_t* s, const Atom& a)
{
    Derived d{};
    const rocke_direct_conv_problem_t* p = &s->problem;
    int S = p->stride;
    d.atom_tile = a.tile;
    d.atom_k = a.k;
    d.frag = a.frag;
    d.acc_per_lane = a.tile * a.tile / s->wave_size;
    d.n_col_blocks = s->tile_j / a.tile;
    d.m_tiles_total = s->tile_c / a.tile;
    d.m_tiles_per_wave = d.m_tiles_total / s->waves_m;
    d.rows_per_wave = s->tile_i / s->waves_n;
    d.k_atoms = s->ck / a.k;
    d.threads_per_block = rocke_dnchw::geom_mul(s->waves_m, s->waves_n, s->wave_size);
    d.taps_h = phase_taps(p->KH, p->PAD, S, p->dil_h);
    int pad_w = rocke_direct_conv_problem_pad_w(p);
    d.taps_w = phase_taps(p->KW, pad_w, S, p->dil_w);
    span(d.taps_h, &d.d_h_lo, &d.d_h_hi);
    span(d.taps_w, &d.d_w_lo, &d.d_w_hi);
    d.halo_l = d.d_w_lo < 0 ? -d.d_w_lo : 0;
    d.halo_r = d.d_w_hi > 0 ? d.d_w_hi : 0;
    {
        rocke_dnchw::WideHalo wh = rocke_dnchw::wide_halo_of(d.halo_l, d.halo_r);
        d.wide_halo = wh.wide;
        d.halo_runs_l = wh.runs_l;
        d.halo_runs_r = wh.runs_r;
        d.col_lead = wh.col_lead;
    }
    d.lds_h = s->row_bands ? p->KH * s->tile_i : s->tile_i + d.d_h_hi - d.d_h_lo;
    d.lds_w = d.wide_halo ? s->tile_j + kAlign * (d.halo_runs_l + d.halo_runs_r)
                          : s->tile_j + d.d_w_hi - d.d_w_lo;
    d.c_stride = (long long)s->ck + s->lds_pad;
    d.lds_x_elems = rocke_dnchw::geom_mul(d.lds_h, d.lds_w, d.c_stride);
    d.lds_w_elems = rocke_dnchw::geom_mul((long long)s->tile_c * p->KH * p->KW, s->ck);
    d.lds_bytes = 2 * (d.lds_x_elems + kAlign + d.lds_w_elems + d.frag);
    d.n_phases = S * S;
    d.acc_vgprs = (long long)d.n_phases * d.rows_per_wave * d.n_col_blocks * d.m_tiles_per_wave
                  * d.acc_per_lane;
    return d;
}

/* tg_kchunks 0 is 1: a zero-filled spec (no ..._spec_default()) predates the
 * field, which counts the dY chunks of the tg_ng form, and means one chunk
 * (DirectNchwDgradSpec.__post_init__ reads 0 the same way). */
rocke_direct_nchw_dgrad_spec_t normalized(const rocke_direct_nchw_dgrad_spec_t* s)
{
    rocke_direct_nchw_dgrad_spec_t n = *s;
    if(n.tg_kchunks == 0)
    {
        n.tg_kchunks = 1;
    }
    return n;
}

/* spec.validate(): host-only checks (raises ValueError in Python); returns
 * false + reason on the first that fails, in Python's order. On success fills
 * *atom and *derived. */
bool validate_host(const rocke_direct_nchw_dgrad_spec_t* s,
                   Atom* atom,
                   Derived* derived,
                   char* reason,
                   size_t reason_cap)
{
    const rocke_direct_conv_problem_t* p = &s->problem;
    if((s->tg_ng || s->tg_kchunks != 1) && !s->tap_gemm)
    {
        rocke_spec_set_reason(reason, reason_cap, "tg_ng / tg_kchunks take tap_gemm");
        return false;
    }
    if(s->tap_gemm)
    {
        /* The tap-GEMM kernel (conv_direct_nchw_dgrad_tapgemm.cpp). */
        if(!rocke_dnchw::check_nchw_problem(p, reason, reason_cap, s->grouped))
        {
            return false;
        }
        if(s->w_kcyx)
        {
            rocke_spec_set_reason(reason, reason_cap, "w_kcyx: no tap_gemm");
            return false;
        }
        if(!rocke_dnd::tapgemm_ok(s, reason, reason_cap))
        {
            return false;
        }
        const long long eb = 2;
        if(rocke_dnchw::max_operand_bytes(p, eb)
               + eb * s->ck * rocke_direct_conv_problem_Ho(p) * rocke_direct_conv_problem_Wo(p)
           > kOobBase)
        {
            rocke_spec_set_reason(
                reason, reason_cap, "tensors must fit below the masked-access offset");
            return false;
        }
        Atom a;
        if(!atom_lookup(s->atom, &a)) /* 16x16x32: checked by tapgemm_ok */
        {
            rocke_spec_set_reasonf(
                reason, reason_cap, "unknown atom %s", s->atom ? s->atom : "(null)");
            return false;
        }
        *atom = a;
        Derived d{};
        d.threads_per_block = rocke_dnchw::geom_mul(s->waves_m, s->waves_n, s->wave_size);
        d.lds_bytes = rocke_dnd::tapgemm_lds_bytes(s);
        *derived = d;
        return true;
    }
    if(s->row_bands && (p->stride != 1 || p->KH < 2 || p->dil_h < 2))
    {
        rocke_spec_set_reason(
            reason, reason_cap, "row_bands: a dilated filter (dil_h > 1, KH > 1), stride 1");
        return false;
    }
    if(!rocke_dnchw::check_nchw_problem(p, reason, reason_cap, s->grouped))
    {
        return false;
    }
    const rocke_dnchw::PositiveKnob knobs[] = {
        {"tile_i", s->tile_i},
        {"tile_j", s->tile_j},
        {"tile_c", s->tile_c},
        {"ck", s->ck},
        {"waves_m", s->waves_m},
        {"waves_n", s->waves_n},
        {"wave_size", s->wave_size},
    };
    if(!rocke_dnchw::check_positive(knobs, reason, reason_cap))
    {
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
    if(!rocke_dnchw::check_tiling(a,
                                  s->tile_i,
                                  s->tile_j,
                                  "tile_c",
                                  s->tile_c,
                                  s->ck,
                                  s->waves_m,
                                  s->waves_n,
                                  s->stage_group,
                                  s->lds_pad,
                                  reason,
                                  reason_cap))
    {
        return false;
    }
    if(s->w_kcyx
       && (s->c_mask || s->row_bands || ((long long)p->cpg * p->KH * p->KW) % kAlign != 0))
    {
        rocke_spec_set_reason(
            reason, reason_cap, "w_kcyx: no c_mask / row_bands, C * KH * KW % 8 == 0");
        return false;
    }
    if(s->c_mask)
    {
        if(s->c_tail)
        {
            rocke_spec_set_reason(reason, reason_cap, "c_mask and c_tail are exclusive");
            return false;
        }
        if(p->kpg % kAlign == 0)
        {
            rocke_spec_set_reasonf(reason,
                                   reason_cap,
                                   "c_mask binaries serve K %% %d != 0 only (K %d)",
                                   kAlign,
                                   p->kpg);
            return false;
        }
    }
    else if(s->c_tail)
    {
        if(p->kpg % s->ck == 0)
        {
            rocke_spec_set_reasonf(reason,
                                   reason_cap,
                                   "c_tail binaries serve K %% ck != 0 only (K %d, ck %d)",
                                   p->kpg,
                                   s->ck);
            return false;
        }
        if(p->kpg % kAlign != 0)
        {
            /* Whole W fragments and staging groups per channel tail. */
            rocke_spec_set_reasonf(
                reason, reason_cap, "c_tail: K %d must be a multiple of %d", p->kpg, kAlign);
            return false;
        }
    }
    else if(p->kpg % s->ck != 0)
    {
        rocke_spec_set_reasonf(reason, reason_cap, "K %d not divisible by ck %d", p->kpg, s->ck);
        return false;
    }
    long long Wo = rocke_direct_conv_problem_Wo(p);
    if(s->w_tail)
    {
        if(Wo % kAlign == 0)
        {
            rocke_spec_set_reasonf(reason,
                                   reason_cap,
                                   "w_tail binaries serve Wo %% %d != 0 only (Wo %lld)",
                                   kAlign,
                                   Wo);
            return false;
        }
    }
    else if(Wo % kAlign != 0)
    {
        rocke_spec_set_reasonf(
            reason, reason_cap, "Wo %lld must be a multiple of %d (whole dY runs)", Wo, kAlign);
        return false;
    }
    if(!(d.d_w_lo <= 0 && 0 <= d.d_w_hi))
    {
        rocke_spec_set_reasonf(
            reason, reason_cap, "column tap offsets (%d, %d) must straddle 0", d.d_w_lo, d.d_w_hi);
        return false;
    }
    int halo_max = d.halo_l > d.halo_r ? d.halo_l : d.halo_r;
    if(halo_max > kMaxHalo)
    {
        rocke_spec_set_reasonf(reason, reason_cap, "halo wider than %d columns", kMaxHalo);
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
    long long Ho = rocke_direct_conv_problem_Ho(p);
    if(rocke_dnchw::max_operand_bytes(p, eb) + eb * s->ck * Ho * Wo > kOobBase)
    {
        rocke_spec_set_reason(
            reason, reason_cap, "tensors must fit below the masked-access offset");
        return false;
    }
    return true;
}

} // namespace

extern "C" rocke_direct_nchw_dgrad_spec_t rocke_direct_nchw_dgrad_spec_default(void)
{
    rocke_direct_nchw_dgrad_spec_t s;
    memset(&s, 0, sizeof(s));
    s.problem = rocke_direct_conv_problem_default();
    s.name = "conv_direct_nchw_dgrad";
    s.tile_i = 8;
    s.tile_j = 32;
    s.tile_c = 64;
    s.ck = 32;
    s.waves_m = 2;
    s.waves_n = 2;
    s.atom = "32x32x16";
    s.wave_size = 64;
    s.lds_pad = 8;
    s.stage_group = 8;
    s.w_tail = false;
    s.c_tail = false;
    s.c_mask = false;
    s.grouped = false;
    s.row_bands = false;
    s.w_kcyx = false;
    s.tap_gemm = 0;
    s.tg_ng = 0;
    s.tg_kchunks = 1;
    return s;
}

extern "C" rocke_status_t rocke_direct_nchw_dgrad_kernel_name(
    const rocke_direct_nchw_dgrad_spec_t* s, char* out, size_t out_cap)
{
    if(s == NULL)
    {
        return ROCKE_ERR_VALUE;
    }
    const rocke_direct_nchw_dgrad_spec_t sn = normalized(s);
    s = &sn;
    const rocke_direct_conv_problem_t* p = &s->problem;
    char f[64], dil[32], t[64], ck[32], w[32], a[48], g[32], lp[32], tg[32], ng[32], kc[32];
    snprintf(f, sizeof f, "f%dx%ds%dp%d", p->KH, p->KW, p->stride, p->PAD);
    dil[0] = '\0';
    if(p->dil_h != 1 || p->dil_w != 1)
    {
        snprintf(dil, sizeof dil, "d%dx%d", p->dil_h, p->dil_w);
    }
    snprintf(t, sizeof t, "t%dx%dx%d", s->tile_i, s->tile_j, s->tile_c);
    snprintf(ck, sizeof ck, "ck%d", s->ck);
    snprintf(w, sizeof w, "w%dx%d", s->waves_m, s->waves_n);
    snprintf(a, sizeof a, "a%s", s->atom ? s->atom : "");
    snprintf(g, sizeof g, "g%d", s->stage_group);
    snprintf(lp, sizeof lp, "lp%d", s->lds_pad);
    tg[0] = ng[0] = kc[0] = '\0';
    if(s->tap_gemm)
    {
        snprintf(tg, sizeof tg, "tg%d", s->tap_gemm);
    }
    if(s->tg_ng)
    {
        snprintf(ng, sizeof ng, "ng%d", s->tg_ng);
    }
    if(s->tg_kchunks != 1)
    {
        snprintf(kc, sizeof kc, "kc%d", s->tg_kchunks);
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
        s->w_tail ? "wt" : "",
        s->c_tail ? "ct" : "",
        s->c_mask ? "cm" : "",
        s->grouped ? "gr" : "",
        s->row_bands ? "rb" : "",
        s->w_kcyx ? "wk" : "",
        tg,
        ng,
        kc,
        problem_is_bf16(p) ? "bf16" : "",
    };
    return rocke_kernel_name_join(
        s->name, parts, sizeof(parts) / sizeof(parts[0]), NULL, NULL, 0, out, out_cap, NULL);
}

extern "C" bool rocke_direct_nchw_dgrad_is_valid_spec(const rocke_direct_nchw_dgrad_spec_t* s,
                                                      const char* arch,
                                                      char* reason,
                                                      size_t reason_cap)
{
    if(s == NULL)
    {
        rocke_spec_set_reason(reason, reason_cap, "null spec");
        return false;
    }
    const rocke_direct_nchw_dgrad_spec_t sn = normalized(s);
    s = &sn;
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
    return rocke_dnchw::mfma_arch_check(target,
                                        arch,
                                        s->atom,
                                        atom,
                                        problem_is_bf16(&s->problem),
                                        s->wave_size,
                                        d.threads_per_block,
                                        d.lds_bytes,
                                        reason,
                                        reason_cap);
}

namespace
{

rocke_kernel_def_t* build_kernel(rocke_ir_builder_t* b,
                                 const rocke_direct_nchw_dgrad_spec_t* spec,
                                 const Derived& d)
{
    Em e{b};
    const rocke_direct_conv_problem_t* p = &spec->problem;
    const char* dtype = p->dtype;
    bool bf16 = problem_is_bf16(p);
    const rocke_type_t* io = rocke_dconv_io_type(b, dtype);
    const int EB = 2;
    const int KH = p->KH, KW = p->KW, S = p->stride;
    const int TI = spec->tile_i, TJ = spec->tile_j, TC = spec->tile_c, CK = spec->ck;
    const int THREADS = static_cast<int>(d.threads_per_block); /* validated */
    const int WAVE = spec->wave_size;
    const int AT = d.atom_tile, AK = d.atom_k, FRAG = d.frag;
    const int ACC = d.acc_per_lane;
    const int QUADS = ACC / 4;
    const int NCB = d.n_col_blocks;
    const int MT_W = d.m_tiles_per_wave;
    const int ROWS_W = d.rows_per_wave;
    const int KATOMS = d.k_atoms;
    const int CSTRIDE = static_cast<int>(d.c_stride); /* validated: fits the LDS */
    const int LDS_H = d.lds_h, LDS_W = d.lds_w;
    const int DH_LO = d.d_h_lo;
    const int DW_LO = d.d_w_lo;
    const int G = spec->stage_group;
    const int HALO_L = d.halo_l, HALO_R = d.halo_r;
    const int HV_L = HALO_L ? halo_vec(HALO_L) : 0;
    const int HV_R = HALO_R ? halo_vec(HALO_R) : 0;
    const auto& TAPS_H = d.taps_h;
    const auto& TAPS_W = d.taps_w;
    const int N_TAPS = KH * KW;
    const bool WT = spec->w_tail;
    /* c_mask runs the c_tail chunking with per-channel dY masks. */
    const bool CM = spec->c_mask;
    const bool CT = spec->c_tail || CM;
    const bool GR = spec->grouped;
    const bool RB = spec->row_bands;
    const bool WK = spec->w_kcyx;
    const int DH = p->dil_h;
    const int pad_w = rocke_direct_conv_problem_pad_w(p);

    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", THREADS);
    rocke_dconv_params_t params;
    rocke_dconv_emit_params(b, &params, "fwd", io);
    V dY = params.A, Wt = params.Bp, dX = params.D;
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
    V dy_rsrc = rocke_b_buffer_rsrc(b, dY, params.A_bytes);
    V w_rsrc = rocke_b_buffer_rsrc(b, Wt, params.B_bytes);
    V dx_rsrc = rocke_b_buffer_rsrc(b, dX, params.D_bytes);

    V dy_k_stride = e.mul(p_Ho, p_Wo);
    V dy_n_stride = e.mul(K_img, dy_k_stride);
    V dx_c_stride = e.mul(p_Hi, p_Wi);
    V dx_n_stride = e.mul(C_img, dx_c_stride);
    /* Channel stride of the repacked weights: K, padded to weight_k_align. */
    V K_W = K;
    if(CM)
    {
        V kw_1 = e.addi(K, kAlign - 1);
        V kw_2 = e.divi(kw_1, kAlign);
        K_W = e.muli(kw_2, kAlign);
    }

    long long x_stage = d.lds_x_elems + kAlign;
    long long w_stage = d.lds_w_elems + FRAG;
    int x_shape[2] = {1, (int)x_stage};
    int w_shape[2] = {1, (int)w_stage};
    V X_smem = rocke_b_smem_alloc(b, io, x_shape, 2, "lds_dy");
    V W_smem = rocke_b_smem_alloc(b, io, w_shape, 2, "lds_w");
    V x_dump = e.ci((int64_t)d.lds_x_elems);

    V tid = rocke_b_thread_id_x(b);
    V lane = e.mod(tid, e.ci(WAVE));
    V wave_id = e.div(tid, e.ci(WAVE));
    V wave_m = e.div(wave_id, e.ci(spec->waves_n));
    V wave_n = e.mod(wave_id, e.ci(spec->waves_n));
    V lane_lo = e.mod(lane, e.ci(AT));
    V lane_hi = e.div(lane, e.ci(AT));

    /* grid decode: c tile fastest (the dY window is shared by c tiles). */
    V hp_a = e.add(p_Hi, e.ci(S - 1));
    V hp = e.div(hp_a, e.ci(S));
    V wp_a = e.add(p_Wi, e.ci(S - 1));
    V wp = e.div(wp_a, e.ci(S));
    V n_jt_a = e.add(wp, e.ci(TJ - 1));
    V n_jt = e.div(n_jt_a, e.ci(TJ));
    V n_it_a = e.add(hp, e.ci(TI - 1));
    V n_it = e.div(n_it_a, e.ci(TI));
    V n_ct_a = e.add(C, e.ci(TC - 1));
    V n_ct = e.div(n_ct_a, e.ci(TC));
    V n_ctg = NULL;
    if(GR)
    {
        /* Group-major C tiles: tile c_tile of group c_tile / (C tiles of one). */
        n_ctg = n_ct;
        n_ct = e.mul(n_ctg, params.p_groups);
    }
    V wgid = rocke_b_block_id_x(b);
    if(WT)
    {
        /* Tiles in reverse: the tiles that hold the dX of dY's last element
         * (tail_end_fix) start first, off the tail of the grid. */
        V nw_1 = e.mul(n_jt, n_it);
        V nw_2 = e.mul(n_ct, nw_1);
        V n_wg = e.mul(nw_2, params.p_N);
        V nw_3 = e.sub(n_wg, c1);
        wgid = e.sub(nw_3, wgid);
    }
    V c_tile = e.mod(wgid, n_ct);
    V cell = e.div(wgid, n_ct);
    V grp = NULL, g_c0 = NULL;
    if(GR)
    {
        grp = e.div(c_tile, n_ctg);
        c_tile = e.mod(c_tile, n_ctg);
        g_c0 = e.mul(grp, C); /* the group's first dX channel */
    }
    V n_ij = e.mul(n_jt, n_it);
    V n_img = e.div(cell, n_ij);
    V st = e.mod(cell, n_ij);
    V j_tile = e.mod(st, n_jt);
    V i_tile = e.div(st, n_jt);
    V i0 = e.mul(i_tile, e.ci(TI));
    V j0 = e.mul(j_tile, e.ci(TJ));
    V c_base = e.mul(c_tile, e.ci(TC));

    V dy_img = e.mul(n_img, dy_n_stride);
    if(GR)
    {
        /* The group's dY channel planes. */
        V gy_1 = e.mul(grp, K);
        V gy_2 = e.mul(gy_1, dy_k_stride);
        dy_img = e.add(dy_img, gy_2);
    }
    V row0 = e.addi(i0, DH_LO); /* first staged dY row */

    /* dY staging metadata */
    const int n_kg = CK / G;
    const int NV = TJ / kAlign;

    rocke_dnchw::NchwStage stage(b,
                                 rocke_dnchw::stage_geom(d, WAVE, G, CK, N_TAPS),
                                 spec->atom,
                                 bf16,
                                 io,
                                 tid,
                                 c0,
                                 c1,
                                 c_eb,
                                 oob,
                                 dy_rsrc,
                                 w_rsrc,
                                 X_smem,
                                 W_smem,
                                 dy_k_stride);

    auto row_meta = [&](V u, int n_inner, V* v, V* row, V* kg, V* ok_h, V* src) {
        stage.row_meta(
            u, n_inner, row0, p_Ho, dy_img, p_Wo, v, row, kg, ok_h, src, RB ? TI : 0, DH);
    };

    /* w_tail: per x unit (in x_units order), Wo minus its first load column;
     * element e is kept only when e < that. c_tail: channel group of each x
     * unit (in x_units order) and first chunk-relative channel of each W
     * slot; masked against the chunk's channels left (K % 8 == 0: whole
     * groups / fragments). */
    std::vector<V> x_rem, x_kg, w_kin;

    /* Body: columns [j0, j0+TJ) of the phase grid == dY columns (offset 0).
     * Wide halos: runs v in [0, NL + NV + NR) from dY column j0 - 8*NL, LDS
     * column 8*v (the halo runs are whole runs of the body pass). */
    const bool WIDE = d.wide_halo;
    const int NL = d.halo_runs_l, NR = d.halo_runs_r;
    const int NVW = WIDE ? NV + NL + NR : NV;
    std::vector<rocke_dnchw::XUnit>& x_units = stage.x_units;
    for(const auto& up : stage.unit_passes(n_kg * LDS_H * NVW))
    {
        V u = up.first, in_tile = up.second;
        V v, row, kg, ok_h, src;
        row_meta(u, NVW, &v, &row, &kg, &ok_h, &src);
        V vk = e.muli(v, kAlign);
        V wo0 = e.add(j0, vk);
        if(WIDE)
        {
            wo0 = e.subi(wo0, kAlign * NL);
        }
        if(WT)
        {
            x_rem.push_back(e.sub(p_Wo, wo0));
        }
        if(CT)
        {
            x_kg.push_back(kg);
        }
        V valid_lt = e.lt(wo0, p_Wo);
        V valid = e.land(ok_h, valid_lt);
        if(WIDE)
        {
            V v_ge = e.ge(wo0, c0);
            valid = e.land(valid, v_ge);
        }
        if(in_tile != NULL)
        {
            valid = e.land(valid, in_tile);
        }
        V t1 = e.add(src, wo0);
        V t2 = e.mul(t1, c_eb);
        V off = e.select(valid, t2, oob);
        V col0_a = e.muli(v, kAlign);
        V col0 = WIDE ? col0_a : e.addi(col0_a, -DW_LO);
        V row_lw = e.muli(row, LDS_W);
        V base_a = e.add(row_lw, col0);
        V base_b = e.mul(base_a, e.ci(CSTRIDE));
        V dst0 = e.add(base_b, e.muli(kg, G));
        V step = NULL;
        if(in_tile != NULL)
        {
            dst0 = e.select(in_tile, dst0, x_dump);
            step = e.select(in_tile, e.ci(CSTRIDE), c0);
        }
        std::vector<int> elems;
        std::vector<V> dsts;
        for(int ee = 0; ee < kAlign; ++ee)
        {
            V dd;
            if(ee == 0)
            {
                dd = dst0;
            }
            else if(step == NULL)
            {
                dd = e.addi(dst0, ee * CSTRIDE);
            }
            else
            {
                V t3 = e.muli(step, ee);
                dd = e.add(dst0, t3);
            }
            elems.push_back(ee);
            dsts.push_back(dd);
        }
        x_units.push_back({off, elems, dsts, kAlign});
    }

    /* Halo columns: one aligned HV-wide load per (kg, row); only the |d|
     * columns adjacent to the body are written. */
    struct HaloSide
    {
        char side;
        int h, hv;
    };
    std::vector<HaloSide> halo_sides;
    if(HALO_L && !WIDE)
    {
        halo_sides.push_back({'l', HALO_L, HV_L});
    }
    if(HALO_R && !WIDE)
    {
        halo_sides.push_back({'r', HALO_R, HV_R});
    }
    for(const HaloSide& hs : halo_sides)
    {
        for(const auto& up : stage.unit_passes(n_kg * LDS_H))
        {
            V u = up.first, in_tile = up.second;
            V ignore_v, row, kg, ok_h, src;
            row_meta(u, 1, &ignore_v, &row, &kg, &ok_h, &src);
            V wo0;
            V valid;
            V col0;
            std::vector<int> elems;
            if(hs.side == 'l')
            {
                wo0 = e.subi(j0, hs.hv);
                valid = e.land(ok_h, e.ge(wo0, c0));
                for(int ee = hs.hv - hs.h; ee < hs.hv; ++ee)
                {
                    elems.push_back(ee);
                }
                col0 = e.ci(-DW_LO - hs.hv);
            }
            else
            {
                wo0 = e.addi(j0, TJ);
                valid = e.land(ok_h, e.lt(wo0, p_Wo));
                for(int ee = 0; ee < hs.h; ++ee)
                {
                    elems.push_back(ee);
                }
                col0 = e.ci(-DW_LO + TJ);
            }
            if(WT)
            {
                x_rem.push_back(e.sub(p_Wo, wo0));
            }
            if(CT)
            {
                x_kg.push_back(kg);
            }
            if(in_tile != NULL)
            {
                valid = e.land(valid, in_tile);
            }
            V t1 = e.add(src, wo0);
            V t2 = e.mul(t1, c_eb);
            V off = e.select(valid, t2, oob);
            V row_lw = e.muli(row, LDS_W);
            V base_a = e.add(row_lw, col0);
            V base_b = e.mul(base_a, e.ci(CSTRIDE));
            V base = e.add(base_b, e.muli(kg, G));
            std::vector<V> dsts;
            for(int ee : elems)
            {
                V dd = e.addi(base, ee * CSTRIDE);
                if(in_tile != NULL)
                {
                    dd = e.select(in_tile, dd, x_dump);
                }
                dsts.push_back(dd);
            }
            x_units.push_back({off, elems, dsts, hs.hv});
        }
    }

    /* W staging metadata: fragment-slot layout, [C][KH][KW][K] source. */
    if(WT)
    {
        stage.w_tail = true;
        stage.x_rem = x_rem;
    }
    if(CT)
    {
        stage.c_tail = true;
        stage.x_grp = x_kg;
        stage.c_mask = CM;
    }
    if(WK)
    {
        /* KCYX: the rows of the chunk's K channels, [K][C][taps]. */
        V row_off = GR ? e.mul(grp, K) : NULL;
        stage.stage_w_rows(c_base, C, row_off, CT ? &w_kin : NULL);
    }
    else
    {
        stage.stage_w(c_base, C, K_W, GR ? g_c0 : NULL, CT ? &w_kin : NULL);
    }
    if(CT)
    {
        stage.w_red_in = w_kin;
    }

    /* w_tail, Wo odd: dY's last element read as zero (tail_end_load). The
     * tiles that hold its dX -- the last image's, near the bottom right;
     * first in the (reversed) tile order -- add its products after their
     * epilogue, (c, tap) items by lane (every wave the same, the loads issued
     * together); a uniform branch for every other tile. */
    auto tail_end_fix = [&]() {
        /* Its dX: rows (Ho - 1)*S - PAD + r*DH, columns likewise; the tiles
         * count rows / columns in units of S (h // S). */
        auto span = [&](V n_out, int pad, int k, int dd, V* lo_q, V* hi_q) {
            V l1 = e.sub(n_out, c1);
            V l2 = e.muli(l1, S);
            V lo = e.subi(l2, pad);
            V hi = e.addi(lo, (int64_t)(k - 1) * dd);
            *lo_q = e.divi(lo, S);
            *hi_q = e.divi(hi, S);
        };
        V hq_lo, hq_hi, wq_lo, wq_hi;
        span(p_Ho, p->PAD, KH, DH, &hq_lo, &hq_hi);
        span(p_Wo, pad_w, KW, p->dil_w, &wq_lo, &wq_hi);
        V h1 = e.land(p_Wo, c1);
        V h2 = rocke_b_cmp_ne(b, h1, c0);
        V h3 = e.sub(params.p_N, c1);
        V h4 = e.eq(n_img, h3);
        V hit = e.land(h2, h4);
        V r1 = rocke_b_cmp_le(b, i0, hq_hi);
        V r2 = e.addi(i0, TI);
        V r3 = rocke_b_cmp_gt(b, r2, hq_lo);
        V r4 = e.land(r1, r3);
        V q1 = rocke_b_cmp_le(b, j0, wq_hi);
        V q2 = e.addi(j0, TJ);
        V q3 = rocke_b_cmp_gt(b, q2, wq_lo);
        V q4 = e.land(q1, q3);
        V rq = e.land(r4, q4);
        hit = e.land(hit, rq);
        if(GR)
        {
            V g1 = e.sub(params.p_groups, c1);
            V g2 = e.eq(grp, g1);
            hit = e.land(hit, g2);
        }
        e.if_(hit, [&]() {
            rocke_b_sync_fence(b, "workgroup"); /* the epilogue's stores */
            V dyl = rocke_dnchw::tail_end_load(e, bf16, dy_rsrc, params.A_bytes);
            V dy = rocke_b_cast_to_f32(b, dyl);
            V dx_img_t = e.mul(n_img, dx_n_stride);
            /* Every wave does all the items, by lane (nothing per thread kept
             * live across the main loop for it): the loads and the sums before
             * a barrier, the stores after, so the waves store the same values.
             * Batches of at most 8 items per lane; no two items share an
             * output. */
            V ti = rocke_b_lane_id(b);
            V w_fix = w_rsrc;
            if(RB)
            {
                /* row_bands: W's resource rebuilt from an opaque size, so the
                 * main loop's own W resource is not kept live past the loop. */
                const rocke_type_t* i32_t = rocke_i32();
                rocke_inline_asm_opts_t opts = {};
                opts.sideeffect = true;
                opts.sideeffect_set = true;
                V bb = params.B_bytes;
                rocke_op_t* op = rocke_b_inline_asm(b, "", "=s,0", &bb, 1, &i32_t, 1, &opts);
                if(op == NULL)
                {
                    return;
                }
                w_fix = rocke_b_buffer_rsrc(b, Wt, op->results[0]);
            }
            struct Item
            {
                V ok, w_el, x_el;
            };
            std::vector<Item> items;
            const int n_items = cdiv(TC * N_TAPS, WAVE);
            auto tail_in = [&](V xv, int n) { return rocke_dnchw::tail_in(e, xv, n); };
            for(int j = 0; j < n_items; ++j)
            {
                V it = j ? e.addi(ti, (int64_t)j * WAVE) : ti;
                V cc = e.modi(it, TC);
                V tap = e.divi(it, TC);
                V r = KW > 1 ? e.divi(tap, KW) : tap;
                V s_ = KW > 1 ? e.modi(tap, KW) : c0;
                V c = e.add(c_base, cc);
                V o1 = e.lti(tap, N_TAPS);
                V o2 = e.lt(c, C);
                V ok = e.land(o1, o2);
                V c_row = GR ? e.add(g_c0, c) : c;
                V h_1 = e.sub(p_Ho, c1);
                V h_2 = e.muli(h_1, S);
                V h_3 = e.muli(r, DH);
                V h_4 = e.subi(h_3, p->PAD);
                V h = e.add(h_2, h_4);
                V w_1 = e.sub(p_Wo, c1);
                V w_2 = e.muli(w_1, S);
                V w_3 = e.muli(s_, p->dil_w);
                V w_4 = e.subi(w_3, pad_w);
                V w = e.add(w_2, w_4);
                V a1 = e.ge(h, c0);
                V a2 = e.lt(h, p_Hi);
                V a3 = e.land(a1, a2);
                ok = e.land(ok, a3);
                V b1 = e.ge(w, c0);
                V b2 = e.lt(w, p_Wi);
                V b3 = e.land(b1, b2);
                ok = e.land(ok, b3);
                V hq = S > 1 ? e.divi(h, S) : h;
                V wq = S > 1 ? e.divi(w, S) : w;
                V d1 = e.sub(hq, i0);
                V d2 = tail_in(d1, TI);
                ok = e.land(ok, d2);
                V d3 = e.sub(wq, j0);
                V d4 = tail_in(d3, TJ);
                ok = e.land(ok, d4);
                V w_el;
                if(WK)
                {
                    /* KCYX: row K-1 of the group, column (c, tap). */
                    V k_row;
                    if(GR)
                    {
                        V kr_1 = e.add(grp, c1);
                        V kr_2 = e.mul(kr_1, K);
                        k_row = e.sub(kr_2, c1);
                    }
                    else
                    {
                        k_row = e.sub(K, c1);
                    }
                    V wk_1 = e.mul(k_row, C);
                    V wk_2 = e.add(wk_1, c);
                    V wk_3 = e.muli(wk_2, N_TAPS);
                    w_el = e.add(wk_3, tap);
                }
                else
                {
                    V we1 = e.muli(c_row, N_TAPS);
                    V we2 = e.add(we1, tap);
                    V we3 = e.mul(we2, K_W);
                    V we4 = e.sub(K, c1);
                    w_el = e.add(we3, we4);
                }
                V xe1 = e.mul(c_row, dx_c_stride);
                V xe2 = e.add(dx_img_t, xe1);
                V xe3 = e.mul(h, p_Wi);
                V xe4 = e.add(xe3, w);
                V x_el = e.add(xe2, xe4);
                items.push_back({ok, w_el, x_el});
            }
            for(size_t q = 0; q < items.size(); q += 8)
            {
                size_t qe = q + 8 < items.size() ? q + 8 : items.size();
                std::vector<V> xs, ws, xv, outs;
                for(size_t i = q; i < qe; ++i)
                {
                    V t = e.mul(items[i].x_el, c_eb);
                    xs.push_back(e.select(items[i].ok, t, oob));
                }
                for(size_t i = q; i < qe; ++i)
                {
                    V t = e.mul(items[i].w_el, c_eb);
                    V o = e.select(items[i].ok, t, oob);
                    ws.push_back(rocke_b_buffer_load(b, w_fix, o, c0, io));
                }
                for(V o : xs)
                {
                    xv.push_back(rocke_b_buffer_load(b, dx_rsrc, o, c0, io));
                }
                for(size_t i = 0; i < ws.size(); ++i)
                {
                    V cur = rocke_b_cast_to_f32(b, xv[i]);
                    V wf = rocke_b_cast_to_f32(b, ws[i]);
                    V prod = rocke_b_fmul(b, dy, wf);
                    V out = rocke_b_fadd(b, cur, prod);
                    outs.push_back(bf16 ? rocke_b_trunc_f32_to_bf16(b, out)
                                        : rocke_b_trunc_f32_to_f16(b, out));
                }
                rocke_b_s_waitcnt(b, 0, -1, -1);
                rocke_b_sync_fence(b, "workgroup"); /* every wave's loads before a store */
                for(size_t i = 0; i < xs.size(); ++i)
                {
                    if(bf16)
                    {
                        rocke_b_buffer_store_bf16(b, dx_rsrc, xs[i], c0, outs[i]);
                    }
                    else
                    {
                        rocke_b_buffer_store_f16(b, dx_rsrc, xs[i], c0, outs[i]);
                    }
                }
            }
        });
    };

    /* ---- LDS read bases ---------------------------------------------- */
    stage.read_bases(wave_m, wave_n, lane, lane_lo, lane_hi, ROWS_W * LDS_W);

    auto read_x = [&](int lrow, int lcol, int katom) -> V {
        return stage.read_x((lrow * LDS_W + lcol + d.col_lead) * CSTRIDE + katom * AK);
    };

    /* Accumulator index: (ph, pw, row, cb, mt). */
    std::map<std::tuple<int, int, int, int, int>, int> acc_idx;
    for(int ph = 0; ph < S; ++ph)
    {
        for(int pw = 0; pw < S; ++pw)
        {
            for(int r = 0; r < ROWS_W; ++r)
            {
                for(int cb = 0; cb < NCB; ++cb)
                {
                    for(int mt = 0; mt < MT_W; ++mt)
                    {
                        int idx = (int)acc_idx.size();
                        acc_idx[{ph, pw, r, cb, mt}] = idx;
                    }
                }
            }
        }
    }
    int n_acc = (int)acc_idx.size();

    /* Group the (pw, s, d_s) users by column offset d_s so each dY fragment
     * column is read once per k atom. */
    std::map<int, std::vector<std::pair<int, int>>> by_dw;
    for(int pw = 0; pw < S; ++pw)
    {
        for(const auto& td : TAPS_W[pw])
        {
            int s = td.first;
            int dw = td.second;
            by_dw[dw].push_back({pw, s});
        }
    }

    auto emit_mfmas = [&](std::vector<V>& accs) {
        for(int katom = 0; katom < KATOMS; ++katom)
        {
            std::map<std::pair<int, int>, V> wf;
            for(const auto& kv : by_dw)
            {
                int dw = kv.first;
                std::map<std::pair<int, int>, V> xf;
                for(const auto& pws : kv.second)
                {
                    int pw = pws.first, s = pws.second;
                    for(int ph = 0; ph < S; ++ph)
                    {
                        for(const auto& rd : TAPS_H[ph])
                        {
                            int r = rd.first, dh = rd.second;
                            int tap = r * KW + s;
                            for(int mt = 0; mt < MT_W; ++mt)
                            {
                                auto key = std::make_pair(tap, mt);
                                if(wf.find(key) == wf.end())
                                {
                                    wf[key] = stage.read_w(tap, mt, katom);
                                }
                            }
                            for(int row = 0; row < ROWS_W; ++row)
                            {
                                int lrow = RB ? (dh - DH_LO) / DH * TI + row : row + dh - DH_LO;
                                for(int cb = 0; cb < NCB; ++cb)
                                {
                                    auto key = std::make_pair(lrow, cb);
                                    if(xf.find(key) == xf.end())
                                    {
                                        xf[key] = read_x(lrow, cb * AT + dw - DW_LO, katom);
                                    }
                                    for(int mt = 0; mt < MT_W; ++mt)
                                    {
                                        int ix = acc_idx[{ph, pw, row, cb, mt}];
                                        accs[ix] = stage.mfma(xf[key], wf[{tap, mt}], accs[ix]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    };

    std::vector<V> accs_out = stage.chunk_loop(n_acc, K, emit_mfmas, "k_iter", false, CT);
    if((int)accs_out.size() < n_acc)
    {
        return NULL;
    }

    /* ---- epilogue: NCHW, w-contiguous vector stores -------------------- */
    V c_wave_1 = e.muli(wave_m, MT_W * AT);
    V c_wave = e.add(c_base, c_wave_1);
    V i_wave_1 = e.muli(wave_n, ROWS_W);
    V i_wave = e.add(i0, i_wave_1);
    V dx_img = e.mul(n_img, dx_n_stride);
    V lane_j = e.muli(lane_hi, 4);
    const int VW = 4 * S; /* elements per lane per quad */
    for(int mt = 0; mt < MT_W; ++mt)
    {
        V cw1 = e.addi(c_wave, mt * AT);
        V c_out = e.add(cw1, lane_lo);
        V c_ok = e.lt(c_out, C);
        V c_row = GR ? e.add(g_c0, c_out) : c_out;
        V c_off_1 = e.mul(c_row, dx_c_stride);
        V c_off = e.add(dx_img, c_off_1);
        for(int ph = 0; ph < S; ++ph)
        {
            for(int row = 0; row < ROWS_W; ++row)
            {
                V h_1 = e.addi(i_wave, row);
                V h_2 = e.muli(h_1, S);
                V h = e.addi(h_2, ph);
                V hc_ok_1 = e.lt(h, p_Hi);
                V hc_ok = e.land(c_ok, hc_ok_1);
                V row_off_1 = e.mul(h, p_Wi);
                V row_off = e.add(c_off, row_off_1);
                for(int cb = 0; cb < NCB; ++cb)
                {
                    std::vector<V> vals_pw;
                    for(int pw = 0; pw < S; ++pw)
                    {
                        V acc = accs_out[acc_idx[{ph, pw, row, cb, mt}]];
                        vals_pw.push_back(rocke_dconv_trunc_f32(b, bf16, acc));
                    }
                    for(int q = 0; q < QUADS; ++q)
                    {
                        V j_const = e.ci(cb * AT + q * (AT / 4));
                        V j_inner = e.add(j_const, lane_j);
                        V j = e.add(j0, j_inner);
                        V w0 = (S > 1) ? e.muli(j, S) : j;
                        std::vector<V> comps;
                        for(int ee = 0; ee < VW; ++ee)
                        {
                            comps.push_back(
                                rocke_b_vec_extract(b, vals_pw[ee % S], 4 * q + ee / S));
                        }
                        V vec = rocke_b_vec_pack(b, comps.data(), VW, io);
                        V d_el = e.add(row_off, w0);
                        V w0vw = e.addi(w0, VW - 1);
                        V full_lt = e.lt(w0vw, p_Wi);
                        V full = e.land(hc_ok, full_lt);
                        rocke_if_else_t br = rocke_b_scf_if_else(b, full);
                        if(br.then_region == NULL || br.else_region == NULL)
                        {
                            return NULL;
                        }
                        rocke_b_region_enter(b, br.then_region);
                        {
                            V d_el_b = e.mul(d_el, c_eb);
                            rocke_dconv_buf_store_vN(b, bf16, dx_rsrc, d_el_b, c0, vec, VW / 2);
                        }
                        rocke_b_region_leave(b);
                        rocke_b_region_enter(b, br.else_region);
                        {
                            for(int ee = 0; ee < VW; ++ee)
                            {
                                V we = ee ? e.addi(w0, ee) : w0;
                                V ok_e_lt = e.lt(we, p_Wi);
                                V ok_e = e.land(hc_ok, ok_e_lt);
                                V de = ee ? e.addi(d_el, ee) : d_el;
                                V deb = e.mul(de, c_eb);
                                V o = e.select(ok_e, deb, oob);
                                if(bf16)
                                {
                                    rocke_b_buffer_store_bf16(b, dx_rsrc, o, c0, comps[ee]);
                                }
                                else
                                {
                                    rocke_b_buffer_store_f16(b, dx_rsrc, o, c0, comps[ee]);
                                }
                            }
                        }
                        rocke_b_region_leave(b);
                    }
                }
            }
        }
    }
    if(WT)
    {
        tail_end_fix();
    }
    return rocke_ir_builder_ok(b) ? b->kernel : NULL;
}

} // namespace

extern "C" rocke_kernel_def_t* rocke_build_direct_nchw_dgrad(
    rocke_ir_builder_t* b, const rocke_direct_nchw_dgrad_spec_t* spec, const char* arch)
{
    if(b == NULL || spec == NULL)
    {
        return NULL;
    }
    const rocke_direct_nchw_dgrad_spec_t sn = normalized(spec);
    spec = &sn;
    if(arch == NULL)
    {
        arch = "gfx950";
    }
    char reason[ROCKE_ERR_MSG_CAP];
    if(!rocke_direct_nchw_dgrad_is_valid_spec(spec, arch, reason, sizeof reason))
    {
        std::string prefix = std::string("invalid DirectNchwDgradSpec for ") + arch;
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
    if(spec->tap_gemm)
    {
        return rocke_dnd::build_tapgemm(b, spec);
    }
    return build_kernel(b, spec, d);
}

extern "C" rocke_kernel_def_t* rocke_build_direct_nchw_dgrad_new(
    rocke_ir_builder_t* b, const rocke_direct_nchw_dgrad_spec_t* spec, const char* arch)
{
    return rocke_dwg::build_new(
        b,
        spec != NULL,
        "build_direct_conv_nchw_dgrad",
        [&](char* out, size_t cap) { return rocke_direct_nchw_dgrad_kernel_name(spec, out, cap); },
        [&]() { return rocke_build_direct_nchw_dgrad(b, spec, arch); });
}

extern "C" rocke_status_t
    rocke_direct_nchw_dgrad_lower_to_llvm(const rocke_direct_nchw_dgrad_spec_t* spec,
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
        "build_direct_conv_nchw_dgrad failed",
        [&](rocke_ir_builder_t* b) { return rocke_build_direct_nchw_dgrad_new(b, spec, arch); });
}
