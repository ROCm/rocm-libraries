// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * conv_direct_nchw_dgrad_tapgemm.cpp -- C++ engine port of
 * library/kernels/common/conv_direct_nchw_dgrad_tapgemm.py: the stride-2
 * native-NCHW dgrad for a few (baked, 1..4) input channels
 * (DirectNchwDgradSpec.tap_gemm). A block owns a tile_i x tile_j block of the
 * phase grid and every channel; per dY pixel of its window it runs a GEMM over
 * K whose N is the (tap, channel) pairs, keeps it in LDS as fp32 and, per
 * stride phase, overlap-adds the taps of that phase into dX. tg_ng is the
 * column-group form (K == ck * tg_kchunks, the A fragments in registers).
 *
 * Every IR op (including each arith.constant) is emitted in the order the
 * Python builder emits it; see the byte-identity contract at the top of
 * rocke/instance_conv_direct_wgrad_internal.hpp (the `Em` helpers: at most
 * one emitting argument per call).
 */
#include <stdint.h>
#include <string.h>

#include <map>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "rocke/instance_conv_direct_grouped_internal.h" /* rocke_dconv_* */
#include "rocke/instance_conv_direct_nchw_dgrad_internal.hpp"
#include "rocke/instance_conv_direct_wgrad_internal.hpp" /* Em, V, cdiv */

using rocke_dnd::Taps;
using rocke_dwg::cdiv;
using rocke_dwg::Em;
using rocke_dwg::problem_is_bf16;
using rocke_dwg::V;

namespace
{

constexpr int kWave = 64;
constexpr int kMaxC = 4; /* TAPGEMM_MAX_C */
constexpr int kLead = 16; /* slack elements before / after a dY buffer */
constexpr int32_t kOob = 0x7F000000;

/* spec.taps_h / taps_w and their spans d_h / d_w. */
struct TapSet
{
    Taps h, w;
    int dlo_h, dhi_h, dlo_w, dhi_w;
};

TapSet tap_set(const rocke_direct_nchw_dgrad_spec_t* s)
{
    const rocke_direct_conv_problem_t* p = &s->problem;
    TapSet t;
    t.h = rocke_dnd::phase_taps(p->KH, p->PAD, p->stride, p->dil_h);
    t.w = rocke_dnd::phase_taps(p->KW, rocke_direct_conv_problem_pad_w(p), p->stride, p->dil_w);
    rocke_dnd::span(t.h, &t.dlo_h, &t.dhi_h);
    rocke_dnd::span(t.w, &t.dlo_w, &t.dhi_w);
    return t;
}

/* _geo(spec): the host-side geometry. */
struct Geo
{
    long long slot;
    int ng, ngrp;
    long long xbase, wbase;
    int nw, dh, roww, nr, katoms, ncol, nt, mtot, mt, threads, qpw;
    long long xb, w_slots, wb, zp, zf, lds_elems;
};

Geo geo(const rocke_direct_nchw_dgrad_spec_t* s)
{
    const rocke_direct_conv_problem_t* p = &s->problem;
    TapSet t = tap_set(s);
    Geo g{};
    g.nw = s->waves_n;
    g.dh = s->tile_i + t.dhi_h - t.dlo_h;
    g.roww = s->tile_j + 16; /* native column 0 = dY column j0 - 8 */
    g.nr = g.roww / 8;
    g.katoms = s->ck / 32;
    g.ncol = p->KH * p->KW * s->tap_gemm;
    g.nt = cdiv(g.ncol, 16);
    g.mtot = g.dh * (g.roww / 16);
    g.mt = cdiv(g.mtot, g.nw);
    g.threads = g.nw * kWave;
    g.qpw = cdiv(cdiv(g.dh * s->ck * g.nr, kWave), g.nw);
    g.xb = 2LL * kLead + (long long)g.qpw * g.nw * kWave * 8;
    g.w_slots = (long long)g.nt * g.katoms * kWave;
    g.wb = (long long)cdiv((int)g.w_slots, g.threads) * g.threads * 8;
    g.ng = s->tg_ng;
    if(g.ng)
    {
        /* Column groups: the dY chunks DMA'd one after the other into one
         * slot, the A fragments held in registers, then per group of ng N
         * tiles the GEMM, its Z (over the dY slot) and the overlap-add. W
         * stays at the front. */
        g.ngrp = cdiv(g.nt, g.ng);
        g.zp = (long long)g.mtot * 16 + 4; /* Z^T: [column][pixel], pitch/4 odd */
        g.zf = (long long)g.ng * 16 * g.zp;
        long long m = g.xb > 2 * g.zf ? g.xb : 2 * g.zf;
        g.slot = (m + 7) / 8 * 8;
        long long wbt = g.wb * s->tg_kchunks; /* every K chunk's W fragments stay resident */
        g.lds_elems = wbt + g.slot;
        g.xbase = wbt;
        g.wbase = 0;
    }
    else
    {
        g.ngrp = 1;
        g.zp = (long long)g.mtot * 16 + 4;
        g.zf = (long long)g.nt * 16 * g.zp; /* fp32 Z elements */
        long long a = 2 * (g.xb + g.wb), z = 2 * g.zf;
        g.lds_elems = a > z ? a : z;
        g.xbase = 0;
        g.wbase = 2 * g.xb;
        g.slot = 0;
    }
    return g;
}

} // namespace

namespace rocke_dnd
{

long long tapgemm_lds_bytes(const rocke_direct_nchw_dgrad_spec_t* spec)
{
    return 2 * geo(spec).lds_elems;
}

bool tapgemm_ok(const rocke_direct_nchw_dgrad_spec_t* s, char* reason, size_t reason_cap)
{
    const rocke_direct_conv_problem_t* p = &s->problem;
    if(p->stride != 2 || p->dil_h != 1 || p->dil_w != 1)
    {
        rocke_spec_set_reason(reason, reason_cap, "tap_gemm: stride 2, no dilation");
        return false;
    }
    /* Every stride phase has taps (an even or 1x1 filter leaves one without):
     * the 3x3 / 5x5 / 7x7 stems the parity configs and GPU cases cover. */
    if(p->KH < 3 || p->KW < 3 || p->KH % 2 == 0 || p->KW % 2 == 0)
    {
        rocke_spec_set_reason(reason, reason_cap, "tap_gemm: KH, KW odd and >= 3");
        return false;
    }
    if(s->tap_gemm < 1 || s->tap_gemm > kMaxC)
    {
        rocke_spec_set_reasonf(reason, reason_cap, "tap_gemm: C 1..%d", kMaxC);
        return false;
    }
    if(p->groups != 1 || s->grouped)
    {
        rocke_spec_set_reason(reason, reason_cap, "tap_gemm: groups 1");
        return false;
    }
    if(p->cpg != s->tap_gemm)
    {
        rocke_spec_set_reasonf(
            reason, reason_cap, "tap_gemm: binary bakes C %d (problem C %d)", s->tap_gemm, p->cpg);
        return false;
    }
    if(s->atom == NULL || strcmp(s->atom, "16x16x32") != 0 || s->waves_m != 1)
    {
        rocke_spec_set_reason(reason, reason_cap, "tap_gemm: atom 16x16x32, waves_m 1");
        return false;
    }
    if(s->waves_n != 4 && s->waves_n != 8)
    {
        rocke_spec_set_reason(reason, reason_cap, "tap_gemm: waves_n 4/8");
        return false;
    }
    if(s->tile_j < 16 || rocke_dwg::pymod(s->tile_j, 16) != 0)
    {
        rocke_spec_set_reason(reason, reason_cap, "tap_gemm: tile_j a positive multiple of 16");
        return false;
    }
    if(s->tile_i < 1)
    {
        rocke_spec_set_reason(reason, reason_cap, "tap_gemm: tile_i >= 1");
        return false;
    }
    /* One overlap-add pass: each thread owns at most one phase-grid point. */
    if((long long)s->tile_i * s->tile_j > (long long)kWave * s->waves_n)
    {
        rocke_spec_set_reason(reason, reason_cap, "tap_gemm: tile_i * tile_j <= 64 * waves_n");
        return false;
    }
    /* One k-atom per chunk. */
    if(s->ck != 32 || rocke_dwg::pymod(p->kpg, s->ck) != 0)
    {
        rocke_spec_set_reason(reason, reason_cap, "tap_gemm: ck 32, K % ck");
        return false;
    }
    if(s->c_tail || s->c_mask || s->row_bands)
    {
        rocke_spec_set_reason(reason, reason_cap, "tap_gemm: no c_tail / c_mask / row_bands");
        return false;
    }
    if(s->lds_pad != 8 || s->stage_group != 8 || s->tile_c != 64)
    {
        rocke_spec_set_reason(
            reason, reason_cap, "tap_gemm: keep lds_pad 8, stage_group 8, tile_c 64");
        return false;
    }
    const int Wo = rocke_dwg::problem_wo(p);
    if(s->w_tail)
    {
        if(rocke_dwg::pymod(Wo, 8) == 0)
        {
            rocke_spec_set_reason(
                reason, reason_cap, "tap_gemm: w_tail binaries serve Wo % 8 != 0 only");
            return false;
        }
    }
    else if(rocke_dwg::pymod(Wo, 8) != 0 || rocke_dwg::pymod(p->W, 2) != 0)
    {
        rocke_spec_set_reason(reason, reason_cap, "tap_gemm: Wo % 8, W % 2 (else w_tail)");
        return false;
    }
    TapSet t = tap_set(s);
    if(-t.dlo_w > 8 || t.dhi_w > 8)
    {
        rocke_spec_set_reason(reason, reason_cap, "tap_gemm: halo wider than 8 columns");
        return false;
    }
    Geo g = geo(s);
    if(s->tg_ng)
    {
        if(s->tg_ng < 1 || s->tg_ng > g.nt)
        {
            rocke_spec_set_reason(reason, reason_cap, "tap_gemm: tg_ng 1 .. N tiles");
            return false;
        }
        if(s->tg_kchunks < 1 || (long long)p->kpg != (long long)s->ck * s->tg_kchunks)
        {
            rocke_spec_set_reason(
                reason, reason_cap, "tap_gemm: column groups take K == ck * tg_kchunks");
            return false;
        }
        long long regs = 4LL * g.mt * (s->tg_ng + (long long)g.katoms * s->tg_kchunks);
        if(regs > 224)
        {
            rocke_spec_set_reasonf(
                reason, reason_cap, "tap_gemm: %lld accumulator / fragment registers", regs);
            return false;
        }
    }
    else if(s->tg_kchunks != 1)
    {
        rocke_spec_set_reason(reason, reason_cap, "tap_gemm: tg_kchunks takes tg_ng");
        return false;
    }
    else if(4 * g.mt * g.nt > 256)
    {
        rocke_spec_set_reasonf(
            reason, reason_cap, "tap_gemm: %d accumulator registers", 4 * g.mt * g.nt);
        return false;
    }
    return true;
}

rocke_kernel_def_t* build_tapgemm(rocke_ir_builder_t* b, const rocke_direct_nchw_dgrad_spec_t* spec)
{
    Em e{b};
    const rocke_direct_conv_problem_t* p = &spec->problem;
    const bool bf16 = problem_is_bf16(p);
    const rocke_type_t* io = rocke_dconv_io_type(b, p->dtype);
    const int EB = 2;
    const int KW = p->KW;
    const int CB = spec->tap_gemm;
    const int TI = spec->tile_i, TJ = spec->tile_j, CK = spec->ck;
    const TapSet ts = tap_set(spec);
    const Taps& TAPS_H = ts.h;
    const Taps& TAPS_W = ts.w;
    const int DLO_H = ts.dlo_h;
    const Geo g = geo(spec);
    const int NW = g.nw, DH = g.dh, ROWW = g.roww, NR = g.nr;
    const int KATOMS = g.katoms, NT = g.nt, MT = g.mt, MTOT = g.mtot;
    const int THREADS = g.threads, QPW = g.qpw;
    const int XB = (int)g.xb, WB = (int)g.wb;
    const int W_SLOTS = (int)g.w_slots, ZP = (int)g.zp;
    const bool WT = spec->w_tail;
    const int NG = g.ng, NGRP = g.ngrp;
    const int XBASE = (int)g.xbase, WBASE = (int)g.wbase;

    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", THREADS);
    rocke_dconv_params_t params;
    rocke_dconv_emit_params(b, &params, "fwd", io);
    V dY = params.A, Wt = params.Bp, dX = params.D;
    V p_H = params.p_Hi, p_W = params.p_Wi;
    V p_Ho = params.p_Ho, p_Wo = params.p_Wo;
    V K = params.p_total_k;

    V c0 = e.ci(0);
    V c1 = e.ci(1);
    V c_eb = e.ci(EB);
    V oob = e.ci(kOob);
    V dy_rsrc = rocke_b_buffer_rsrc(b, dY, params.A_bytes);
    V w_rsrc = rocke_b_buffer_rsrc(b, Wt, params.B_bytes);
    V dx_rsrc = rocke_b_buffer_rsrc(b, dX, params.D_bytes);
    V dy_k_stride = e.mul(p_Ho, p_Wo);
    V dx_c_stride = e.mul(p_H, p_W);

    V lds = e.smem_alloc_1d(io, (int)g.lds_elems, "lds_tg");
    V lds_addr = rocke_b_smem_addr_of(b, lds);

    auto lds_at = [&](V byte_off) -> V {
        V z = e.zext64(byte_off);
        return rocke_b_smem_ptr_add(b, lds_addr, z);
    };

    V tid = rocke_b_thread_id_x(b);
    V lane = e.modi(tid, kWave);
    V wave_id = e.divi(tid, kWave);
    V wave_u = rocke_b_readfirstlane(b, wave_id);
    V l16 = e.modi(lane, 16);
    V gi = e.divi(lane, 16);

    /* grid: one phase-grid tile per block (j fastest), every channel. */
    V hp_1 = e.add(p_H, c1);
    V hp = e.divi(hp_1, 2);
    V wp_1 = e.add(p_W, c1);
    V wp = e.divi(wp_1, 2);
    V n_jt = e.cdivi(wp, TJ);
    V n_it = e.cdivi(hp, TI);
    V wgid = rocke_b_block_id_x(b);

    struct Tile
    {
        V i0, j0, n_img;
    };
    auto tile_coords = [&](V t) -> Tile {
        V j_tile = e.mod(t, n_jt);
        V rest = e.div(t, n_jt);
        V i_tile = e.mod(rest, n_it);
        V n_img = e.div(rest, n_it);
        V i0 = e.muli(i_tile, TI);
        V j0 = e.muli(j_tile, TJ);
        return {i0, j0, n_img};
    };

    /* dY DMA units: u = (row, k, run), run fastest, at LEAD + 8u. */
    struct XDma
    {
        V off, lo, odd, w0, u;
    };
    const int n_units = DH * CK * NR;
    auto make_x_dma = [&](const Tile& tl) -> std::vector<XDma> {
        V row0 = e.addi(tl.i0, DLO_H);
        V dy_img_1 = e.mul(K, dy_k_stride);
        V dy_img = e.mul(tl.n_img, dy_img_1);
        std::vector<XDma> x_dma;
        for(int i = 0; i < QPW; ++i)
        {
            V q = i ? e.addi(wave_u, i * NW) : wave_u;
            V u_1 = e.muli(q, kWave);
            V u = e.add(u_1, lane);
            V run = e.modi(u, NR);
            V r2 = e.divi(u, NR);
            V kch = e.modi(r2, CK);
            V row = e.divi(r2, CK);
            V h = e.add(row0, row);
            V w0_1 = e.sub(run, c1);
            V w0_2 = e.muli(w0_1, 8);
            V w0 = e.add(tl.j0, w0_2);
            V v1 = e.ge(h, c0);
            V v2 = e.lt(h, p_Ho);
            V v3 = e.land(v1, v2);
            V v4 = e.ge(w0, c0);
            V v5 = e.lt(w0, p_Wo);
            V v6 = e.land(v4, v5);
            V valid = e.land(v3, v6);
            if(QPW * NW * kWave > n_units)
            {
                V in_u = e.lti(u, n_units);
                valid = e.land(valid, in_u);
            }
            V s1 = e.mul(kch, dy_k_stride);
            V s2 = e.add(dy_img, s1);
            V s3 = e.mul(h, p_Wo);
            V s4 = e.add(s3, w0);
            V src = e.add(s2, s4);
            V off_1 = e.mul(src, c_eb);
            V off = e.select(valid, off_1, oob);
            V lo_1 = e.ci(XBASE + kLead);
            V lo_2 = e.muli(q, kWave * 8);
            V lo_3 = e.add(lo_1, lo_2);
            V lo = e.mul(lo_3, c_eb);
            if(WT)
            {
                /* Unaligned rows: the dword-aligned 10 elements around the run. */
                V par = e.modi(src, 2);
                V a_1 = e.sub(src, par);
                V a_2 = e.mul(a_1, c_eb);
                off = e.select(valid, a_2, oob);
                V odd = e.eq(par, c1);
                x_dma.push_back({off, lo, odd, w0, u});
            }
            else
            {
                x_dma.push_back({off, lo, NULL, NULL, NULL});
            }
        }
        return x_dma;
    };

    /* W DMA slots: slot (nt, katom, lane) holds B fragment column
     * n = nt*16 + lane%16 = (r*KW + s)*C + c, channels katom*32 + (lane/16)*8 ..
     * from the CYXK repack: ((c*KH + r)*KW + s)*K + k. */
    struct Dma
    {
        V off, lo;
    };
    const int RS = p->KH * KW;
    std::vector<Dma> w_dma;
    const int w_passes = cdiv(W_SLOTS, THREADS);
    for(int j = 0; j < w_passes; ++j)
    {
        V gs = e.addi(tid, j * THREADS);
        V g_lane = e.modi(gs, kWave);
        V r2 = e.divi(gs, kWave);
        V katom = e.modi(r2, KATOMS);
        V nt = e.divi(r2, KATOMS);
        V n_1 = e.muli(nt, 16);
        V n_2 = e.modi(g_lane, 16);
        V n = e.add(n_1, n_2);
        V rs = e.divi(n, CB);
        V cc = e.modi(n, CB);
        V k_1 = e.muli(katom, 32);
        V k_2 = e.divi(g_lane, 16);
        V k_3 = e.muli(k_2, 8);
        V k_in = e.add(k_1, k_3);
        V valid = e.lti(n, g.ncol);
        if(W_SLOTS % THREADS)
        {
            V in_s = e.lti(gs, W_SLOTS);
            valid = e.land(valid, in_s);
        }
        V el_1 = e.muli(cc, RS);
        V el_2 = e.add(el_1, rs);
        V el_3 = e.mul(el_2, K);
        V elems = e.add(el_3, k_in);
        V sl_1 = e.ci(j * THREADS);
        V sl_2 = e.muli(wave_u, kWave);
        V slot0 = e.add(sl_1, sl_2);
        V lo_1 = e.ci(WBASE);
        V lo_2 = e.muli(slot0, 8);
        V lo_3 = e.add(lo_1, lo_2);
        V lo = e.mul(lo_3, c_eb);
        V off_1 = e.mul(elems, c_eb);
        V off = e.select(valid, off_1, oob);
        w_dma.push_back({off, lo});
    }

    V xcb_1 = e.mul(e.ci(CK), dy_k_stride);
    V x_chunk_bytes = e.mul(xcb_1, c_eb);

    /* dY chunk c_idx of a tile into the X buffer at element offset xo_. */
    auto issue_x = [&](const std::vector<XDma>& x_dma, V c_idx, V xo_) {
        V cx = e.mul(c_idx, x_chunk_bytes);
        V xb = e.mul(xo_, c_eb);
        if(WT)
        {
            V zv = rocke_b_zero_vec(b, io, 2);
            V zh = rocke_b_vec_extract(b, zv, 0);
            for(const XDma& dm : x_dma)
            {
                V a = e.add(dm.off, cx);
                V v8 = rocke_dconv_buf_load_vN(b, bf16, dy_rsrc, a, c0, 4);
                V a16 = e.addi(a, 16);
                V v2 = rocke_dconv_buf_load_vN(b, bf16, dy_rsrc, a16, c0, 1);
                std::vector<V> xs;
                for(int k = 0; k < 8; ++k)
                {
                    xs.push_back(rocke_b_vec_extract(b, v8, k));
                }
                for(int k = 0; k < 2; ++k)
                {
                    xs.push_back(rocke_b_vec_extract(b, v2, k));
                }
                std::vector<V> els;
                for(int k = 0; k < 8; ++k)
                {
                    V v = e.select(dm.odd, xs[(size_t)k + 1], xs[(size_t)k]);
                    V wk = e.addi(dm.w0, k);
                    V in_w = e.lt(wk, p_Wo);
                    els.push_back(e.select(in_w, v, zh));
                }
                V id_1 = e.ci(XBASE + kLead);
                V id_2 = e.muli(dm.u, 8);
                V id_3 = e.add(id_2, xo_);
                V idx = e.add(id_1, id_3);
                V pk = rocke_b_vec_pack(b, els.data(), 8, io);
                e.smem_store(lds, c0, idx, pk, 8);
            }
        }
        else
        {
            for(const XDma& dm : x_dma)
            {
                V la = e.add(xb, dm.lo);
                V lp = lds_at(la);
                V vo = e.add(dm.off, cx);
                rocke_b_async_buffer_load_lds(b, dy_rsrc, lp, vo, c0, 4, 0);
            }
        }
    };

    auto issue_w = [&](V c_idx, V buf) {
        V cw = e.muli(c_idx, CK * EB);
        V wb = e.muli(buf, WB * EB);
        for(const Dma& dm : w_dma)
        {
            V la = e.add(wb, dm.lo);
            V lp = lds_at(la);
            V vo = e.add(dm.off, cw);
            rocke_b_async_buffer_load_lds(b, w_rsrc, lp, vo, c0, 4, 0);
        }
    };

    /* per-lane operand offsets. GEMM pixel tile t = wave*MT + mt covers
     * window row t // NCB, native columns (t % NCB)*16 .. +15 (tiles past
     * MTOT recompute the last one; their Z rows are never read). */
    const int NCB = ROWW / 16;
    V xl_1 = e.muli(gi, 8);
    V xl_2 = e.divi(l16, 4);
    V xl_3 = e.add(xl_1, xl_2);
    V xl_4 = e.muli(xl_3, ROWW);
    V xl_5 = e.modi(l16, 4);
    V xl_6 = e.muli(xl_5, 4);
    V xl_7 = e.addi(xl_6, XBASE + kLead);
    V x_lane = e.add(xl_4, xl_7);
    std::vector<V> x_tile, t_tile;
    for(int mt = 0; mt < MT; ++mt)
    {
        V t_1 = e.muli(wave_id, MT);
        V t_2 = e.addi(t_1, mt);
        V t = e.smini(t_2, MTOT - 1);
        t_tile.push_back(t);
        V trow = e.divi(t, NCB);
        V tcb = e.modi(t, NCB);
        V xt_1 = e.muli(trow, CK * ROWW);
        V xt_2 = e.muli(tcb, 16);
        V xt_3 = e.add(xt_1, xt_2);
        x_tile.push_back(e.add(x_lane, xt_3));
    }
    V wl_1 = e.ci(WBASE);
    V wl_2 = e.muli(lane, 8);
    V w_lane = e.add(wl_1, wl_2);

    /* _store_pair: dX[elem], dX[elem + 1] (columns w2, w2 + 1 of one row):
     * one dword, or (w_tail: odd W, unaligned rows) two masked 16-bit
     * stores. */
    auto store_pair = [&](V ok, V elem, V w2, V v_lo, V v_hi) {
        V eb = e.ci(2);
        V z0 = e.ci(0);
        V pair[2] = {v_lo, v_hi};
        V packed = rocke_b_vec_pack(b, pair, 2, rocke_f32());
        V val = rocke_dconv_trunc_f32(b, bf16, packed);
        if(!WT)
        {
            V o_1 = e.mul(elem, eb);
            V off = e.select(ok, o_1, oob);
            rocke_dconv_buf_store_vN(b, bf16, dx_rsrc, off, z0, val, 1);
            return;
        }
        for(int k = 0; k < 2; ++k)
        {
            V w_1 = e.addi(w2, k);
            V w_2 = e.lt(w_1, p_W);
            V oke = e.land(ok, w_2);
            V o_1 = e.addi(elem, k);
            V o_2 = e.mul(o_1, eb);
            V off = e.select(oke, o_2, oob);
            V v = rocke_b_vec_extract(b, val, k);
            if(bf16)
            {
                rocke_b_buffer_store_bf16(b, dx_rsrc, off, z0, v);
            }
            else
            {
                rocke_b_buffer_store_f16(b, dx_rsrc, off, z0, v);
            }
        }
    };

    /* Per phase grid point: [ph][pw][c] tap sums (NULL: no tap reaches
     * that phase -> 0). */
    using Sums = std::vector<std::vector<std::vector<V>>>;

    auto emit_rows = [&](V dx_img, V h2, V w2, V ok, int ph, const Sums& sums) {
        V h = e.addi(h2, ph);
        V okh_1 = e.lt(h, p_H);
        V okh = e.land(ok, okh_1);
        V px_1 = e.mul(h, p_W);
        V px_2 = e.add(px_1, w2);
        V pix = e.add(dx_img, px_2);
        for(int c = 0; c < CB; ++c)
        {
            V vals[2];
            for(int pw = 0; pw < 2; ++pw)
            {
                V v = sums[(size_t)ph][(size_t)pw][(size_t)c];
                vals[pw] = (v == NULL) ? rocke_b_const_f32(b, 0.0) : v;
            }
            V el_1 = e.mul(e.ci(c), dx_c_stride);
            V elem = e.add(pix, el_1);
            store_pair(okh, elem, w2, vals[0], vals[1]);
        }
    };

    const int PTS = TI * TJ;
    const int NPASS = cdiv(PTS, THREADS);

    if(NG)
    {
        /* _grouped_tail: the dY window's tg_kchunks chunks staged one after
         * the other into one slot, their A fragments kept in registers, then
         * per group of tg_ng N tiles GEMM -> Z (over the slot) -> overlap-add
         * into per-thread fp32 sums; one NCHW store. */
        const int KC = spec->tg_kchunks;
        const int GW = NG * 16;
        struct Pt
        {
            V pt, ii, jj, zbase;
        };
        std::vector<Pt> pts;
        for(int it = 0; it < NPASS; ++it)
        {
            V pt = e.addi(tid, it * THREADS);
            V ptc = ((it + 1) * THREADS > PTS) ? e.smini(pt, PTS - 1) : pt;
            V ii = e.divi(ptc, TJ);
            V jj = e.modi(ptc, TJ);
            V zb_1 = e.muli(ii, ROWW);
            V zbase = e.add(zb_1, jj);
            pts.push_back({pt, ii, jj, zbase});
        }

        for(int kc = 0; kc < KC; ++kc)
        {
            V a = e.ci(kc);
            V bb = e.ci(kc);
            issue_w(a, bb);
        }
        Tile tl = tile_coords(wgid);
        std::vector<XDma> x_dma = make_x_dma(tl);
        issue_x(x_dma, c0, c0);

        /* body: the A fragments of the tile staged at slot offset so (c0):
         * chunk c > 0 is DMA'd into the slot after chunk c - 1's fragments
         * are read. */
        V so = c0;
        std::vector<std::vector<V>> xf((size_t)MT);
        for(int kc = 0; kc < KC; ++kc)
        {
            if(kc)
            {
                rocke_b_sync_fence(b, "workgroup");
                V ck = e.ci(kc);
                issue_x(x_dma, ck, so);
            }
            rocke_b_s_waitcnt(b, 0, -1, -1);
            rocke_b_sync_fence(b, "workgroup");
            for(int mt = 0; mt < MT; ++mt)
            {
                for(int katom = 0; katom < KATOMS; ++katom)
                {
                    V bs_1 = e.add(x_tile[(size_t)mt], so);
                    V base = e.addi(bs_1, katom * 32 * ROWW);
                    V r0 = e.ds_read_tr(lds, c0, base, io);
                    V base4 = e.addi(base, 4 * ROWW);
                    V r1 = e.ds_read_tr(lds, c0, base4, io);
                    xf[(size_t)mt].push_back(rocke_b_vec_concat(b, r0, r1));
                }
            }
        }

        /* groups */
        V zoff = e.addi(so, XBASE);
        std::vector<Sums> sums(
            (size_t)NPASS,
            Sums(2, std::vector<std::vector<V>>(2, std::vector<V>((size_t)CB, NULL))));
        const rocke_type_t* v8 = rocke_vector_type(b, io, 8);
        for(int grp = 0; grp < NGRP; ++grp)
        {
            std::vector<int> nts;
            for(int nt = grp * NG; nt < NT && nt < (grp + 1) * NG; ++nt)
            {
                nts.push_back(nt);
            }
            V zero = rocke_b_zero_vec_f32(b, 4);
            std::map<std::pair<int, int>, V> accs;
            for(int katom = 0; katom < KATOMS * KC; ++katom)
            {
                const int kc = katom / KATOMS, ka = katom % KATOMS;
                std::map<int, V> wf;
                for(int nt : nts)
                {
                    V idx = e.addi(w_lane, kc * WB + (nt * KATOMS + ka) * kWave * 8);
                    wf[nt] = e.smem_load(lds, c0, idx, io, 8);
                }
                for(int mt = 0; mt < MT; ++mt)
                {
                    for(int nt : nts)
                    {
                        auto key = std::make_pair(mt, nt);
                        auto f = accs.find(key);
                        V a = (f == accs.end()) ? zero : f->second;
                        accs[key] = e.mfma16x16x32(bf16, xf[(size_t)mt][(size_t)katom], wf[nt], a);
                    }
                }
            }
            /* The previous group's overlap-add (or the fragment reads) is done. */
            rocke_b_sync_lds_only(b);
            for(int mt = 0; mt < MT; ++mt)
            {
                V q_1 = e.muli(t_tile[(size_t)mt], 16);
                V q_2 = e.muli(gi, 4);
                V q0 = e.add(q_1, q_2);
                for(int nt : nts)
                {
                    V col_1 = e.ci((nt - grp * NG) * 16);
                    V col = e.add(col_1, l16);
                    V zi_1 = e.muli(col, ZP);
                    V zi = e.add(zi_1, q0);
                    V zi_2 = e.muli(zi, 2);
                    V idx = e.add(zi_2, zoff);
                    V val = rocke_b_bitcast(b, accs[std::make_pair(mt, nt)], v8);
                    e.smem_store(lds, c0, idx, val, 8);
                }
            }
            rocke_b_sync_lds_only(b);
            const int lo_n = grp * GW, hi_n = (grp + 1) * GW;
            for(int it = 0; it < NPASS; ++it)
            {
                const Pt& pp = pts[(size_t)it];
                std::map<std::tuple<int, int, int>, std::vector<std::pair<int, V>>> zcache;
                for(int ph = 0; ph < 2; ++ph)
                {
                    for(int pw = 0; pw < 2; ++pw)
                    {
                        for(const auto& rd : TAPS_H[(size_t)ph])
                        {
                            for(const auto& sd : TAPS_W[(size_t)pw])
                            {
                                const int r = rd.first, dr = rd.second;
                                const int s_ = sd.first, ds = sd.second;
                                const int n0 = (r * KW + s_) * CB;
                                std::vector<int> cs;
                                for(int c = 0; c < CB; ++c)
                                {
                                    if(lo_n <= n0 + c && n0 + c < hi_n)
                                    {
                                        cs.push_back(c);
                                    }
                                }
                                if(cs.empty())
                                {
                                    continue;
                                }
                                auto key = std::make_tuple(dr, ds, n0);
                                if(zcache.find(key) == zcache.end())
                                {
                                    V zq = e.addi(pp.zbase, (dr - DLO_H) * ROWW + ds + 8);
                                    V zh_1 = e.muli(zq, 2);
                                    V zh = e.add(zh_1, zoff);
                                    std::vector<std::pair<int, V>> vals;
                                    for(int c : cs)
                                    {
                                        V idx = e.addi(zh, 2 * (n0 + c - lo_n) * ZP);
                                        V ld = e.smem_load(lds, c0, idx, io, 2);
                                        vals.push_back({c, rocke_b_bitcast(b, ld, rocke_f32())});
                                    }
                                    zcache[key] = vals;
                                }
                                for(const auto& cv : zcache[key])
                                {
                                    V& a = sums[(size_t)it][(size_t)ph][(size_t)pw]
                                               [(size_t)cv.first];
                                    a = (a == NULL) ? cv.second : rocke_b_fadd(b, a, cv.second);
                                }
                            }
                        }
                    }
                }
            }
        }

        V dx_img_1 = e.mul(e.ci(CB), dx_c_stride);
        V dx_img = e.mul(tl.n_img, dx_img_1);
        for(int it = 0; it < NPASS; ++it)
        {
            const Pt& pp = pts[(size_t)it];
            V h_1 = e.add(tl.i0, pp.ii);
            V h2 = e.muli(h_1, 2);
            V w_1 = e.add(tl.j0, pp.jj);
            V w2 = e.muli(w_1, 2);
            V ok_1 = e.lti(pp.pt, PTS);
            V ok_2 = e.lt(w2, p_W);
            V ok = e.land(ok_1, ok_2);
            for(int ph = 0; ph < 2; ++ph)
            {
                emit_rows(dx_img, h2, w2, ok, ph, sums[(size_t)it]);
            }
        }
        return rocke_ir_builder_ok(b) ? b->kernel : NULL;
    }

    Tile tl = tile_coords(wgid);
    std::vector<XDma> x_dma = make_x_dma(tl);

    auto issue_dma = [&](V c_idx, V buf) {
        V xo = e.muli(buf, XB);
        issue_x(x_dma, c_idx, xo);
        issue_w(c_idx, buf);
    };

    const int n_acc = MT * NT;
    V n_chunks = e.divi(K, CK);
    issue_dma(c0, c0);
    V zero = rocke_b_zero_vec_f32(b, 4);
    std::vector<V> inits((size_t)n_acc, zero);
    std::vector<std::string> names = rocke_dwg::iter_names("acc", (size_t)n_acc);

    auto body_fn = [&](V c_iv, const std::vector<V>& carried) -> std::vector<V> {
        std::vector<V> accs(carried);
        V buf = e.modi(c_iv, 2);
        rocke_b_s_waitcnt(b, 0, -1, -1);
        rocke_b_sync_fence(b, "workgroup");
        rocke_b_sched_barrier(b, 0);
        V c_nx = e.add(c_iv, c1);
        V more = e.lt(c_nx, n_chunks);
        e.if_(more, [&]() {
            V other = e.sub(c1, buf);
            issue_dma(c_nx, other);
        });
        rocke_b_sched_barrier(b, 0);
        V xo = e.muli(buf, XB);
        V wo_1 = e.muli(buf, WB);
        V wo = e.add(w_lane, wo_1);
        for(int katom = 0; katom < KATOMS; ++katom)
        {
            std::vector<V> wf;
            for(int nt = 0; nt < NT; ++nt)
            {
                V idx = e.addi(wo, (nt * KATOMS + katom) * kWave * 8);
                wf.push_back(e.smem_load(lds, c0, idx, io, 8));
            }
            for(int mt = 0; mt < MT; ++mt)
            {
                V bs_1 = e.addi(xo, katom * 32 * ROWW);
                V base = e.add(x_tile[(size_t)mt], bs_1);
                V r0 = e.ds_read_tr(lds, c0, base, io);
                V base4 = e.addi(base, 4 * ROWW);
                V r1 = e.ds_read_tr(lds, c0, base4, io);
                V xf = rocke_b_vec_concat(b, r0, r1);
                for(int nt = 0; nt < NT; ++nt)
                {
                    int ix = mt * NT + nt;
                    accs[(size_t)ix] = e.mfma16x16x32(bf16, xf, wf[(size_t)nt], accs[(size_t)ix]);
                }
            }
        }
        return accs;
    };
    std::vector<V> accs = e.for_iter(c0, n_chunks, c1, names, inits, "k_iter", body_fn);
    if((int)accs.size() < n_acc)
    {
        return NULL;
    }

    /* Z to LDS (over the dY / W buffers): lane holds column l16, pixel rows
     * gi*4 .. +3 of tile t (a clamped duplicate stores the same values);
     * fp32 z at elements 2z, 2z+1. */
    rocke_b_sync_lds_only(b);
    const rocke_type_t* v8 = rocke_vector_type(b, io, 8);
    for(int mt = 0; mt < MT; ++mt)
    {
        V q_1 = e.muli(t_tile[(size_t)mt], 16);
        V q_2 = e.muli(gi, 4);
        V q0 = e.add(q_1, q_2);
        for(int nt = 0; nt < NT; ++nt)
        {
            V col_1 = e.ci(nt * 16);
            V col = e.add(col_1, l16);
            V zi_1 = e.muli(col, ZP);
            V zi = e.add(zi_1, q0);
            V val = rocke_b_bitcast(b, accs[(size_t)(mt * NT + nt)], v8);
            V zi2 = e.muli(zi, 2);
            e.smem_store(lds, c0, zi2, val, 8);
        }
    }
    rocke_b_sync_lds_only(b);

    /* overlap-add: one phase-grid point (its 2x2 dX block, all C) per
     * thread and pass. Window pixel (row, native col) is Z row row*ROWW + col. */
    V dx_img_1 = e.mul(e.ci(CB), dx_c_stride);
    V dx_img = e.mul(tl.n_img, dx_img_1);
    for(int it = 0; it < NPASS; ++it)
    {
        V pt = e.addi(tid, it * THREADS);
        V ptc = ((it + 1) * THREADS > PTS) ? e.smini(pt, PTS - 1) : pt;
        V ii = e.divi(ptc, TJ);
        V jj = e.modi(ptc, TJ);
        V h_1 = e.add(tl.i0, ii);
        V h2 = e.muli(h_1, 2);
        V w_1 = e.add(tl.j0, jj);
        V w2 = e.muli(w_1, 2);
        V ok_1 = e.lti(pt, PTS);
        V ok_2 = e.lt(w2, p_W);
        V ok = e.land(ok_1, ok_2);
        V zb_1 = e.muli(ii, ROWW);
        V zbase = e.add(zb_1, jj);
        std::map<std::tuple<int, int, int>, std::vector<V>> zcache;
        auto zload = [&](int dr, int ds, int rs) -> const std::vector<V>& {
            auto key = std::make_tuple(dr, ds, rs);
            auto f = zcache.find(key);
            if(f != zcache.end())
            {
                return f->second;
            }
            V zq = e.addi(zbase, (dr - DLO_H) * ROWW + ds + 8);
            std::vector<V> vs;
            for(int c = 0; c < CB; ++c)
            {
                V z_1 = e.addi(zq, (rs * CB + c) * ZP);
                V z_2 = e.muli(z_1, 2);
                V ld = e.smem_load(lds, c0, z_2, io, 2);
                vs.push_back(rocke_b_bitcast(b, ld, rocke_f32()));
            }
            return zcache[key] = vs;
        };
        for(int ph = 0; ph < 2; ++ph)
        {
            Sums s1(2, std::vector<std::vector<V>>(2, std::vector<V>((size_t)CB, NULL)));
            for(int pw = 0; pw < 2; ++pw)
            {
                for(const auto& rd : TAPS_H[(size_t)ph])
                {
                    for(const auto& sd : TAPS_W[(size_t)pw])
                    {
                        const std::vector<V>& vs
                            = zload(rd.second, sd.second, rd.first * KW + sd.first);
                        for(int c = 0; c < CB; ++c)
                        {
                            V& a = s1[(size_t)ph][(size_t)pw][(size_t)c];
                            a = (a == NULL) ? vs[(size_t)c] : rocke_b_fadd(b, a, vs[(size_t)c]);
                        }
                    }
                }
            }
            emit_rows(dx_img, h2, w2, ok, ph, s1);
        }
    }
    return rocke_ir_builder_ok(b) ? b->kernel : NULL;
}

} // namespace rocke_dnd
