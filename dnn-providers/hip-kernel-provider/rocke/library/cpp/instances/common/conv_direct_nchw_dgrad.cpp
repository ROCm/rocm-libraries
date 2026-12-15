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

/* phase_taps(n_taps, pad, stride): per stride phase, the (tap, d) pairs that
 * reach it. Since every pair here has an exact ((ph + pad - t) % stride == 0)
 * division, C++'s truncating `/` agrees with Python's floor `//`. */
std::vector<std::vector<std::pair<int, int>>> phase_taps(int n_taps, int pad, int stride)
{
    std::vector<std::vector<std::pair<int, int>>> out;
    for(int ph = 0; ph < stride; ++ph)
    {
        std::vector<std::pair<int, int>> row;
        for(int t = 0; t < n_taps; ++t)
        {
            int num = ph + pad - t;
            if(num % stride == 0)
            {
                row.push_back({t, num / stride});
            }
        }
        out.push_back(row);
    }
    return out;
}

/* _span(taps): (min, max) of every d over every phase; (0, 0) if empty. */
void span(const std::vector<std::vector<std::pair<int, int>>>& taps, int* lo, int* hi)
{
    bool any = false;
    int mn = 0, mx = 0;
    for(const auto& ph : taps)
    {
        for(const auto& td : ph)
        {
            int d = td.second;
            if(!any)
            {
                mn = mx = d;
                any = true;
            }
            else
            {
                if(d < mn)
                {
                    mn = d;
                }
                if(d > mx)
                {
                    mx = d;
                }
            }
        }
    }
    *lo = mn;
    *hi = mx;
}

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
    int lds_h, lds_w;
    long long c_stride; /* lds_pad is unbounded until validated */
    long long lds_x_elems;
    long long lds_w_elems;
    long long lds_bytes;
    int n_phases;
    long long acc_vgprs;
    std::vector<std::vector<std::pair<int, int>>> taps_h, taps_w;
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
    d.taps_h = phase_taps(p->KH, p->PAD, S);
    int pad_w = rocke_direct_conv_problem_pad_w(p);
    d.taps_w = phase_taps(p->KW, pad_w, S);
    span(d.taps_h, &d.d_h_lo, &d.d_h_hi);
    span(d.taps_w, &d.d_w_lo, &d.d_w_hi);
    d.lds_h = s->tile_i + d.d_h_hi - d.d_h_lo;
    d.lds_w = s->tile_j + d.d_w_hi - d.d_w_lo;
    d.halo_l = d.d_w_lo < 0 ? -d.d_w_lo : 0;
    d.halo_r = d.d_w_hi > 0 ? d.d_w_hi : 0;
    d.c_stride = (long long)s->ck + s->lds_pad;
    d.lds_x_elems = rocke_dnchw::geom_mul(d.lds_h, d.lds_w, d.c_stride);
    d.lds_w_elems = rocke_dnchw::geom_mul((long long)s->tile_c * p->KH * p->KW, s->ck);
    d.lds_bytes = 2 * (d.lds_x_elems + kAlign + d.lds_w_elems + d.frag);
    d.n_phases = S * S;
    d.acc_vgprs = (long long)d.n_phases * d.rows_per_wave * d.n_col_blocks * d.m_tiles_per_wave
                  * d.acc_per_lane;
    return d;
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
    if(!rocke_dnchw::check_nchw_problem(p, reason, reason_cap))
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
    if(p->kpg % s->ck != 0)
    {
        rocke_spec_set_reasonf(reason, reason_cap, "K %d not divisible by ck %d", p->kpg, s->ck);
        return false;
    }
    long long Wo = rocke_direct_conv_problem_Wo(p);
    if(Wo % kAlign != 0)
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
    if(halo_max > kAlign)
    {
        rocke_spec_set_reason(reason, reason_cap, "halo wider than 8 columns");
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
    return s;
}

extern "C" rocke_status_t rocke_direct_nchw_dgrad_kernel_name(
    const rocke_direct_nchw_dgrad_spec_t* s, char* out, size_t out_cap)
{
    if(s == NULL)
    {
        return ROCKE_ERR_VALUE;
    }
    const rocke_direct_conv_problem_t* p = &s->problem;
    char f[64], t[64], ck[32], w[32], a[48], g[32], lp[32];
    snprintf(f, sizeof f, "f%dx%ds%dp%d", p->KH, p->KW, p->stride, p->PAD);
    snprintf(t, sizeof t, "t%dx%dx%d", s->tile_i, s->tile_j, s->tile_c);
    snprintf(ck, sizeof ck, "ck%d", s->ck);
    snprintf(w, sizeof w, "w%dx%d", s->waves_m, s->waves_n);
    snprintf(a, sizeof a, "a%s", s->atom ? s->atom : "");
    snprintf(g, sizeof g, "g%d", s->stage_group);
    snprintf(lp, sizeof lp, "lp%d", s->lds_pad);
    const char* parts[] = {
        f,
        t,
        ck,
        w,
        a,
        g,
        lp,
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

    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", THREADS);
    rocke_dconv_params_t params;
    rocke_dconv_emit_params(b, &params, "fwd", io);
    V dY = params.A, Wt = params.Bp, dX = params.D;
    V p_Hi = params.p_Hi, p_Wi = params.p_Wi;
    V p_Ho = params.p_Ho, p_Wo = params.p_Wo;
    V C = params.p_total_c;
    V K = params.p_total_k;

    V c0 = e.ci(0);
    V c1 = e.ci(1);
    V c_eb = e.ci(EB);
    V oob = e.ci(kOobBase);
    V dy_rsrc = rocke_b_buffer_rsrc(b, dY, params.A_bytes);
    V w_rsrc = rocke_b_buffer_rsrc(b, Wt, params.B_bytes);
    V dx_rsrc = rocke_b_buffer_rsrc(b, dX, params.D_bytes);

    V dy_k_stride = e.mul(p_Ho, p_Wo);
    V dy_n_stride = e.mul(K, dy_k_stride);
    V dx_c_stride = e.mul(p_Hi, p_Wi);
    V dx_n_stride = e.mul(C, dx_c_stride);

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
    V wgid = rocke_b_block_id_x(b);
    V c_tile = e.mod(wgid, n_ct);
    V cell = e.div(wgid, n_ct);
    V n_ij = e.mul(n_jt, n_it);
    V n_img = e.div(cell, n_ij);
    V st = e.mod(cell, n_ij);
    V j_tile = e.mod(st, n_jt);
    V i_tile = e.div(st, n_jt);
    V i0 = e.mul(i_tile, e.ci(TI));
    V j0 = e.mul(j_tile, e.ci(TJ));
    V c_base = e.mul(c_tile, e.ci(TC));

    V dy_img = e.mul(n_img, dy_n_stride);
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
        stage.row_meta(u, n_inner, row0, p_Ho, dy_img, p_Wo, v, row, kg, ok_h, src);
    };

    /* Body: columns [j0, j0+TJ) of the phase grid == dY columns (offset 0). */
    std::vector<rocke_dnchw::XUnit>& x_units = stage.x_units;
    for(const auto& up : stage.unit_passes(n_kg * LDS_H * NV))
    {
        V u = up.first, in_tile = up.second;
        V v, row, kg, ok_h, src;
        row_meta(u, NV, &v, &row, &kg, &ok_h, &src);
        V vk = e.muli(v, kAlign);
        V wo0 = e.add(j0, vk);
        V valid_lt = e.lt(wo0, p_Wo);
        V valid = e.land(ok_h, valid_lt);
        if(in_tile != NULL)
        {
            valid = e.land(valid, in_tile);
        }
        V t1 = e.add(src, wo0);
        V t2 = e.mul(t1, c_eb);
        V off = e.select(valid, t2, oob);
        V col0_a = e.muli(v, kAlign);
        V col0 = e.addi(col0_a, -DW_LO);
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
    if(HALO_L)
    {
        halo_sides.push_back({'l', HALO_L, HV_L});
    }
    if(HALO_R)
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
    stage.stage_w(c_base, C, K);

    /* ---- LDS read bases ---------------------------------------------- */
    stage.read_bases(wave_m, wave_n, lane, lane_lo, lane_hi, ROWS_W * LDS_W);

    auto read_x = [&](int lrow, int lcol, int katom) -> V {
        return stage.read_x((lrow * LDS_W + lcol) * CSTRIDE + katom * AK);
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
                                int lrow = row + dh - DH_LO;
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

    std::vector<V> accs_out = stage.chunk_loop(n_acc, K, emit_mfmas, "k_iter", false);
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
        V c_off_1 = e.mul(c_out, dx_c_stride);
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
