// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * conv_direct_nchw_fwd_smallk.cpp -- C++ engine port of
 * library/kernels/common/conv_direct_nchw_fwd_smallk.py: the small-K
 * native-NCHW forward (DirectNchwFwdSpec.smallk). A block owns one output
 * tile and every output channel; per input pixel of the tile's window it runs
 * a GEMM over C whose N is the (tap, channel) pairs, keeps it in LDS as fp32
 * and overlap-adds the taps into Y.
 *
 * Every IR op (including each arith.constant) is emitted in the order the
 * Python builder emits it; see the byte-identity contract at the top of
 * rocke/instance_conv_direct_wgrad_internal.hpp (the `Em` helpers: at most
 * one emitting argument per call).
 */
#include <stdint.h>
#include <string.h>

#include <string>
#include <vector>

#include "rocke/helper_rocke.helpers.grid.h" /* rocke_chiplet_transform_chunked_dynamic */
#include "rocke/instance_conv_direct_grouped_internal.h" /* rocke_dconv_* */
#include "rocke/instance_conv_direct_nchw_fwd_internal.hpp"
#include "rocke/instance_conv_direct_wgrad_internal.hpp" /* Em, V, cdiv */

using rocke_dwg::cdiv;
using rocke_dwg::Em;
using rocke_dwg::problem_is_bf16;
using rocke_dwg::problem_wo;
using rocke_dwg::V;

namespace
{

constexpr int kWave = 64;
constexpr int kMaxK = 8; /* SMALLK_MAX_K */
constexpr int kLead = 16; /* slack elements before / after an X buffer */
constexpr int32_t kOob = 0x7F000000;

/* _geo(spec): the host-side geometry. */
struct Geo
{
    int nw, dh, roww, nr, katoms, ncol, nt, mtot, mt, threads, qpw;
    long long xb, w_slots, wb, zp, zf, lds_elems;
};

Geo geo(const rocke_direct_nchw_fwd_spec_t* s)
{
    const rocke_direct_conv_problem_t* p = &s->problem;
    Geo g{};
    g.nw = s->waves_n;
    g.dh = s->tile_i + p->KH - 1;
    g.roww = s->tile_j + 16; /* native column 0 = input column ow0 - 8 */
    g.nr = g.roww / 8;
    g.katoms = s->ck / 32;
    g.ncol = p->KH * p->KW * p->kpg;
    g.nt = cdiv(g.ncol, 16);
    g.mtot = g.dh * (g.roww / 16);
    g.mt = cdiv(g.mtot, g.nw);
    g.threads = g.nw * kWave;
    g.qpw = cdiv(cdiv(g.dh * s->ck * g.nr, kWave), g.nw);
    g.xb = 2LL * kLead + (long long)g.qpw * g.nw * kWave * 8;
    g.w_slots = (long long)g.nt * g.katoms * kWave;
    g.wb = (long long)cdiv((int)g.w_slots, g.threads) * g.threads * 8;
    g.zp = (long long)g.nt * 16 + 4;
    g.zf = (long long)g.nw * g.mt * 16 * g.zp; /* fp32 Z elements */
    long long a = 2 * (g.xb + g.wb), z = 2 * g.zf;
    g.lds_elems = a > z ? a : z;
    return g;
}

} // namespace

namespace rocke_dnf
{

long long smallk_lds_bytes(const rocke_direct_nchw_fwd_spec_t* spec)
{
    return 2 * geo(spec).lds_elems;
}

bool smallk_ok(const rocke_direct_nchw_fwd_spec_t* s, char* reason, size_t reason_cap)
{
    const rocke_direct_conv_problem_t* p = &s->problem;
    if(p->stride != 1)
    {
        rocke_spec_set_reason(reason, reason_cap, "smallk: stride 1 only");
        return false;
    }
    if(p->kpg > kMaxK)
    {
        rocke_spec_set_reasonf(reason, reason_cap, "smallk: K %d > %d", p->kpg, kMaxK);
        return false;
    }
    if(s->atom == NULL || strcmp(s->atom, "16x16x32") != 0 || s->waves_m != 1 || s->tile_k != 16)
    {
        rocke_spec_set_reason(reason, reason_cap, "smallk: atom 16x16x32, waves_m 1, tile_k 16");
        return false;
    }
    if(s->waves_n != 2 && s->waves_n != 4 && s->waves_n != 8)
    {
        rocke_spec_set_reason(reason, reason_cap, "smallk: waves_n 2/4/8");
        return false;
    }
    if(s->tile_j % 16 != 0 || s->tile_i < 1)
    {
        rocke_spec_set_reason(reason, reason_cap, "smallk: tile_j % 16");
        return false;
    }
    if(s->ck % 32 != 0)
    {
        rocke_spec_set_reason(reason, reason_cap, "smallk: ck % 32");
        return false;
    }
    /* Preconditions of the channel and column loads, which are not masked: a
     * tail chunk would read the next image's planes, a ragged row the next
     * row's columns. */
    if(p->cpg % s->ck != 0)
    {
        rocke_spec_set_reasonf(
            reason, reason_cap, "smallk: C %d not divisible by ck %d", p->cpg, s->ck);
        return false;
    }
    if(p->W % 8 != 0)
    {
        rocke_spec_set_reasonf(reason, reason_cap, "smallk: W %d must be a multiple of 8", p->W);
        return false;
    }
    if(s->split_c != 1 || s->col_split || s->whole_halo)
    {
        rocke_spec_set_reason(reason, reason_cap, "smallk: no split_c/col_split/whole_halo");
        return false;
    }
    if(s->commit_skew || s->load_spread)
    {
        rocke_spec_set_reason(reason, reason_cap, "smallk: no commit_skew/load_spread");
        return false;
    }
    if(s->persist || s->persist_ep)
    {
        rocke_spec_set_reason(reason, reason_cap, "smallk: no persist/persist_ep");
        return false;
    }
    if(s->lds_pad || s->lds_wpad || s->stage_group != 4 || s->pin_prefetch)
    {
        rocke_spec_set_reason(
            reason, reason_cap, "smallk: keep lds_pad/lds_wpad 0, stage_group 4, no pin_prefetch");
        return false;
    }
    int pad_w = rocke_direct_conv_problem_pad_w(p);
    if(!(pad_w >= 0 && pad_w <= 8) || p->KW - 1 - pad_w > 8)
    {
        rocke_spec_set_reason(reason, reason_cap, "smallk: halo wider than 8 columns");
        return false;
    }
    if(rocke_dwg::pymod(problem_wo(p), 2) != 0)
    {
        rocke_spec_set_reason(reason, reason_cap, "smallk: Wo % 2");
        return false;
    }
    Geo g = geo(s);
    if(4 * g.mt * g.nt > 256)
    {
        rocke_spec_set_reasonf(
            reason, reason_cap, "smallk: %d accumulator registers", 4 * g.mt * g.nt);
        return false;
    }
    return true;
}

rocke_kernel_def_t*
    build_smallk(rocke_ir_builder_t* b, const rocke_direct_nchw_fwd_spec_t* spec, const char* arch)
{
    (void)arch; /* validated by the caller; the body is gfx950-only */
    Em e{b};
    const rocke_direct_conv_problem_t* p = &spec->problem;
    const bool bf16 = problem_is_bf16(p);
    const rocke_type_t* io = rocke_dconv_io_type(b, p->dtype);
    const int EB = 2;
    const int KH = p->KH, KW = p->KW, Kc = p->kpg;
    const int RS = KH * KW;
    const int OH = spec->tile_i, OW = spec->tile_j, CK = spec->ck;
    const int PAD_W = rocke_direct_conv_problem_pad_w(p);
    const Geo g = geo(spec);
    const int NW = g.nw, DH = g.dh, ROWW = g.roww, NR = g.nr;
    const int KATOMS = g.katoms, NT = g.nt, MT = g.mt, MTOT = g.mtot;
    const int THREADS = g.threads, QPW = g.qpw;
    const int XB = (int)g.xb, WB = (int)g.wb;
    const int W_SLOTS = (int)g.w_slots, ZP = (int)g.zp;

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
    V C = params.p_total_c, K = params.p_total_k;

    V c0 = e.ci(0);
    V c1 = e.ci(1);
    V c_eb = e.ci(EB);
    V oob = e.ci(kOob);
    V x_rsrc = rocke_b_buffer_rsrc(b, X, params.A_bytes);
    V w_rsrc = rocke_b_buffer_rsrc(b, Wt, params.B_bytes);
    V y_rsrc = rocke_b_buffer_rsrc(b, Y, params.D_bytes);
    V x_c_stride = e.mul(p_Hi, p_Wi);
    V y_k_stride = e.mul(p_Ho, p_Wo);

    V lds = e.smem_alloc_1d(io, (int)g.lds_elems, "lds_skn");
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

    /* grid: one output tile per block, all K. */
    V n_jt = e.cdivi(p_Wo, OW);
    V n_it = e.cdivi(p_Ho, OH);
    V wgid = rocke_b_block_id_x(b);
    if(spec->chiplet_swizzle)
    {
        /* Consecutive tiles (j fastest) on one XCD: neighbours share halo
         * rows and partial 128-byte lines in its L2. */
        V nw_1 = e.mul(n_jt, n_it);
        V num_wgs = e.mul(nw_1, params.p_N);
        wgid = rocke_chiplet_transform_chunked_dynamic(
            b, wgid, num_wgs, spec->num_xcds, spec->chiplet_chunk);
        if(wgid == NULL)
        {
            return NULL;
        }
    }
    V j_tile = e.mod(wgid, n_jt);
    V rest = e.div(wgid, n_jt);
    V i_tile = e.mod(rest, n_it);
    V n_img = e.div(rest, n_it);
    V oh0 = e.muli(i_tile, OH);
    V ow0 = e.muli(j_tile, OW);
    V row0 = e.subi(oh0, p->PAD);
    V x_img_1 = e.mul(C, x_c_stride);
    V x_img = e.mul(n_img, x_img_1);

    /* X DMA units: u = (row, c, run), run fastest, at LEAD + 8u. */
    struct Dma
    {
        V off, lo;
    };
    const int n_units = DH * CK * NR;
    std::vector<Dma> x_dma;
    for(int i = 0; i < QPW; ++i)
    {
        V q = i ? e.addi(wave_u, i * NW) : wave_u;
        V u_1 = e.muli(q, kWave);
        V u = e.add(u_1, lane);
        V run = e.modi(u, NR);
        V r2 = e.divi(u, NR);
        V cch = e.modi(r2, CK);
        V row = e.divi(r2, CK);
        V h = e.add(row0, row);
        V w0_1 = e.sub(run, c1);
        V w0_2 = e.muli(w0_1, 8);
        V w0 = e.add(ow0, w0_2);
        V v1 = e.ge(h, c0);
        V v2 = e.lt(h, p_Hi);
        V v3 = e.land(v1, v2);
        V v4 = e.ge(w0, c0);
        V v5 = e.lt(w0, p_Wi);
        V v6 = e.land(v4, v5);
        V valid = e.land(v3, v6);
        if(QPW * NW * kWave > n_units)
        {
            V in_u = e.lti(u, n_units);
            valid = e.land(valid, in_u);
        }
        V s1 = e.mul(cch, x_c_stride);
        V s2 = e.add(x_img, s1);
        V s3 = e.mul(h, p_Wi);
        V s4 = e.add(s3, w0);
        V src = e.add(s2, s4);
        V off_1 = e.mul(src, c_eb);
        V off = e.select(valid, off_1, oob);
        V lo_1 = e.ci(kLead);
        V lo_2 = e.muli(q, kWave * 8);
        V lo_3 = e.add(lo_1, lo_2);
        V lo = e.mul(lo_3, c_eb);
        x_dma.push_back({off, lo});
    }

    /* W DMA slots: slot (nt, katom, lane) holds B fragment column
     * n = nt*16 + lane%16 = (r*KW + s)*K + k, channels katom*32 + (lane/16)*8 .. */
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
        V rs = e.divi(n, Kc);
        V kk = e.modi(n, Kc);
        V c_1 = e.muli(katom, 32);
        V c_2 = e.divi(g_lane, 16);
        V c_3 = e.muli(c_2, 8);
        V c_in = e.add(c_1, c_3);
        V valid = e.lti(n, g.ncol);
        if(W_SLOTS % THREADS)
        {
            V in_s = e.lti(gs, W_SLOTS);
            valid = e.land(valid, in_s);
        }
        V el_1 = e.muli(kk, RS);
        V el_2 = e.add(el_1, rs);
        V el_3 = e.mul(el_2, C);
        V elems = e.add(el_3, c_in);
        V sl_1 = e.ci(j * THREADS);
        V sl_2 = e.muli(wave_u, kWave);
        V slot0 = e.add(sl_1, sl_2);
        V lo_1 = e.ci(2 * XB);
        V lo_2 = e.muli(slot0, 8);
        V lo_3 = e.add(lo_1, lo_2);
        V lo = e.mul(lo_3, c_eb);
        V off_1 = e.mul(elems, c_eb);
        V off = e.select(valid, off_1, oob);
        w_dma.push_back({off, lo});
    }

    V xcb_1 = e.mul(e.ci(CK), x_c_stride);
    V x_chunk_bytes = e.mul(xcb_1, c_eb);

    auto issue_dma = [&](V c_idx, V buf) {
        V cx = e.mul(c_idx, x_chunk_bytes);
        V cw = e.muli(c_idx, CK * EB);
        V xb = e.muli(buf, XB * EB);
        V wb = e.muli(buf, WB * EB);
        for(const Dma& dm : x_dma)
        {
            V la = e.add(xb, dm.lo);
            V lp = lds_at(la);
            V vo = e.add(dm.off, cx);
            rocke_b_async_buffer_load_lds(b, x_rsrc, lp, vo, c0, 4, 0);
        }
        for(const Dma& dm : w_dma)
        {
            V la = e.add(wb, dm.lo);
            V lp = lds_at(la);
            V vo = e.add(dm.off, cw);
            rocke_b_async_buffer_load_lds(b, w_rsrc, lp, vo, c0, 4, 0);
        }
    };

    /* per-lane operand offsets. GEMM pixel tile t = wave*MT + mt covers
     * window row t // NCB, native columns (t % NCB)*16 .. +15 (tiles past MTOT
     * recompute the last one; their Z rows are never read). */
    const int NCB = ROWW / 16;
    V xl_1 = e.muli(gi, 8);
    V xl_2 = e.divi(l16, 4);
    V xl_3 = e.add(xl_1, xl_2);
    V xl_4 = e.muli(xl_3, ROWW);
    V xl_5 = e.modi(l16, 4);
    V xl_6 = e.muli(xl_5, 4);
    V xl_7 = e.addi(xl_6, kLead);
    V x_lane = e.add(xl_4, xl_7);
    std::vector<V> x_tile;
    for(int mt = 0; mt < MT; ++mt)
    {
        V t_1 = e.muli(wave_id, MT);
        V t_2 = e.addi(t_1, mt);
        V t = e.smini(t_2, MTOT - 1);
        V trow = e.divi(t, NCB);
        V tcb = e.modi(t, NCB);
        V xt_1 = e.muli(trow, CK * ROWW);
        V xt_2 = e.muli(tcb, 16);
        V xt_3 = e.add(xt_1, xt_2);
        x_tile.push_back(e.add(x_lane, xt_3));
    }
    V wl_1 = e.ci(2 * XB);
    V wl_2 = e.muli(lane, 8);
    V w_lane = e.add(wl_1, wl_2);

    const int n_acc = MT * NT;
    V n_chunks = e.divi(C, CK);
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
    std::vector<V> accs = e.for_iter(c0, n_chunks, c1, names, inits, "c_iter", body_fn);
    if((int)accs.size() < n_acc)
    {
        return NULL;
    }

    /* Z to LDS (over the X / W buffers): lane holds column l16, pixel rows
     * gi*4 .. +3 of tile slot wave*MT + mt; fp32 z at elements 2z, 2z+1. */
    rocke_b_sync_lds_only(b);
    const rocke_type_t* v2 = rocke_vector_type(b, io, 2);
    for(int mt = 0; mt < MT; ++mt)
    {
        V q_1 = e.muli(wave_id, MT);
        V q_2 = e.addi(q_1, mt);
        V q_3 = e.muli(q_2, 16);
        V q_4 = e.muli(gi, 4);
        V q0 = e.add(q_3, q_4);
        for(int nt = 0; nt < NT; ++nt)
        {
            V col_1 = e.ci(nt * 16);
            V col = e.add(col_1, l16);
            for(int i = 0; i < 4; ++i)
            {
                V zi_1 = e.addi(q0, i);
                V zi_2 = e.muli(zi_1, ZP);
                V zi = e.add(zi_2, col);
                V ex = rocke_b_vec_extract(b, accs[(size_t)(mt * NT + nt)], i);
                V val = rocke_b_bitcast(b, ex, rocke_f32());
                V zi2 = e.muli(zi, 2);
                V pk = rocke_b_bitcast(b, val, v2);
                e.smem_store(lds, c0, zi2, pk, 2);
            }
        }
    }
    rocke_b_sync_lds_only(b);

    /* overlap-add: 2 consecutive wo (all K) per thread and pass. Window
     * pixel (row, native col) is Z row row*ROWW + col. */
    const int PAIRS = OH * OW / 2;
    V y_img_1 = e.mul(K, y_k_stride);
    V y_img = e.mul(n_img, y_img_1);
    const rocke_type_t* fk = rocke_vector_type(b, rocke_f32(), Kc);
    const int passes = cdiv(PAIRS, THREADS);
    for(int it = 0; it < passes; ++it)
    {
        V pr = e.addi(tid, it * THREADS);
        V prc = ((it + 1) * THREADS > PAIRS) ? e.smini(pr, PAIRS - 1) : pr;
        V oy = e.divi(prc, OW / 2);
        V ox_1 = e.modi(prc, OW / 2);
        V ox = e.muli(ox_1, 2);
        V oh = e.add(oh0, oy);
        V ow = e.add(ow0, ox);
        V ok_1 = e.lti(pr, PAIRS);
        V ok_2 = e.lt(oh, p_Ho);
        V ok_3 = e.lt(ow, p_Wo);
        V ok_4 = e.land(ok_2, ok_3);
        V ok = e.land(ok_1, ok_4);
        std::vector<std::vector<V>> sums(2, std::vector<V>((size_t)Kc, NULL));
        for(int ee = 0; ee < 2; ++ee)
        {
            for(int r = 0; r < KH; ++r)
            {
                for(int s = 0; s < KW; ++s)
                {
                    V zq_1 = e.addi(oy, r);
                    V zq_2 = e.muli(zq_1, ROWW);
                    V zq_3 = e.addi(ox, ee + 8 - PAD_W + s);
                    V zq = e.add(zq_2, zq_3);
                    V zi_1 = e.muli(zq, ZP);
                    V zi = e.addi(zi_1, (r * KW + s) * Kc);
                    std::vector<V> vs;
                    if(Kc == 1)
                    {
                        V zi2 = e.muli(zi, 2);
                        V ld = e.smem_load(lds, c0, zi2, io, 2);
                        vs.push_back(rocke_b_bitcast(b, ld, rocke_f32()));
                    }
                    else
                    {
                        V zi2 = e.muli(zi, 2);
                        V ld = e.smem_load(lds, c0, zi2, io, 2 * Kc);
                        V vv = rocke_b_bitcast(b, ld, fk);
                        for(int k = 0; k < Kc; ++k)
                        {
                            vs.push_back(rocke_b_vec_extract(b, vv, k));
                        }
                    }
                    for(int k = 0; k < Kc; ++k)
                    {
                        V a = sums[(size_t)ee][(size_t)k];
                        sums[(size_t)ee][(size_t)k]
                            = (a == NULL) ? vs[(size_t)k] : rocke_b_fadd(b, a, vs[(size_t)k]);
                    }
                }
            }
        }
        V px_1 = e.mul(oh, p_Wo);
        V px_2 = e.add(px_1, ow);
        V pix = e.add(y_img, px_2);
        for(int k = 0; k < Kc; ++k)
        {
            V kc = e.ci(k);
            V vo_1 = e.mul(kc, y_k_stride);
            V vo_2 = e.add(pix, vo_1);
            V vo_3 = e.mul(vo_2, c_eb);
            V voff = e.select(ok, vo_3, oob);
            V pair[2] = {sums[0][(size_t)k], sums[1][(size_t)k]};
            V packed = rocke_b_vec_pack(b, pair, 2, rocke_f32());
            V val = rocke_dconv_trunc_f32(b, bf16, packed);
            rocke_dconv_buf_store_vN(b, bf16, y_rsrc, voff, c0, val, 1);
        }
    }
    return rocke_ir_builder_ok(b) ? b->kernel : NULL;
}

} // namespace rocke_dnf
