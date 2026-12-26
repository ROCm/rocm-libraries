// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * conv_direct_fwd_flex_mfma_cs4.cpp -- C++ engine port of _build_cs4 in
 * library/kernels/common/conv_direct_fwd_flex_mfma.py: X128 x K128 tiles, the
 * reduction split four ways inside the block (FwdFlexMfmaSpec.cs == 4).
 *
 * Group g (waves 4g..4g+3) runs chunks ch0 + g, ch0 + g + 2, ... of the
 * item's piece through its own two LDS stages, the taps of a chunk unrolled
 * with a DMA look-ahead of two steps (CS4_UNROLL, CS4_PF2 and their
 * companions, the committed values of the Python switches); the four partial
 * sums of a tile meet in the stage memory at its end.
 *
 * Every IR op (including each arith.constant) is emitted in the order the
 * Python builder emits it; see rocke/instance_conv_direct_fwd_flex_mfma_internal.hpp.
 */
#include <stdint.h>

#include <functional>
#include <map>
#include <string>
#include <vector>

#include "rocke/instance_conv_direct_fwd_flex_mfma_internal.hpp"

using namespace rocke_dwg;

namespace rocke_ffx
{

namespace
{

/* (resource of the input, resource of the weights). */
struct Rs
{
    V x, w;
};

/* One DMA: resource, (LDS SGPR base, immediate), voffset, soffset. */
struct Dma
{
    V rsrc, base;
    int imm;
    V voff, soff;
};

/* The weight DMA lane parts: plain (wo) or wt (wv0, wv1, k0b). */
struct Wo
{
    V wo, wv0, wv1, k0b;
};

/* A look-ahead slot's chunk: (ok, chunk bytes, tap). */
struct Slot
{
    V ok, chb;
    int tap;
};

} // namespace

rocke_kernel_def_t*
    build_cs4(rocke_ir_builder_t* b, const rocke_fwd_flex_mfma_spec_t* spec, const char* arch)
{
    (void)arch;
    Em e{b};
    const rocke_direct_conv_problem_t& p = spec->problem;
    const bool bf16 = problem_is_bf16(&p);
    const rocke_type_t* io_type = bf16 ? rocke_bf16() : rocke_f16();
    const rocke_type_t* i32_t = rocke_i32();
    const int BX = 128, BK = 128, SP = spec->split_c, KT = 8;
    const int NXI = 4, NWI = 4;
    const int R = p.KH, S = p.KW;
    const int SH = p.stride, PH = p.PAD, PW = rocke_direct_conv_problem_pad_w(&p);
    const int DH = p.dil_h, DW = p.dil_w;
    const int IN_E = BX * kCK; /* input elements of a group's stage */
    const int GE = (BX + BK) * kCK; /* elements of a group's stage */
    const int PART = 32 * BK * 2; /* one partial region (32 pixels x 128 fp32) */

    rocke_dconv_params_t P;
    if(!emit_prologue(b, spec, io_type, "fwd", &P))
    {
        return NULL;
    }
    V c0 = e.ci(0);
    V c1 = e.ci(1);
    V c2 = e.ci(2);
    V oob = e.ci(kOob);
    V p_N = P.p_N, p_Hi = P.p_Hi, p_Wi = P.p_Wi;
    V p_Ho = P.p_Ho, p_Wo = P.p_Wo;
    V C = P.p_total_c, K = P.p_total_k;

    V tid = rocke_b_thread_id_x(b);
    V lane = e.modi(tid, kWave);
    V wave = rocke_b_readfirstlane(b, e.divi(tid, kWave));
    V wq = e.modi(wave, 4);
    V xi = e.modi(wq, 2);
    V sl = e.divi(wq, 2);

    auto opaque_lane = [&]() { return opaque(b, lane, false); };

    V hw = e.mul(p_Ho, p_Wo);
    V NX = e.mul(p_N, hw);
    V nxt = e.cdivi(NX, BX);
    V nkt = e.cdivi(K, BK);
    V TI = e.muli(e.mul(nxt, nkt), SP);
    V G = e.smini(TI, kPersist);
    V nch = e.divi(C, kCK);
    V RSC = e.mul(e.ci((int64_t)R * S), C);
    V blk = rocke_b_block_id_x(b);
    if(spec->xcd)
    {
        /* any G: the first 8 * (G // 8) blocks are renumbered XCD-major, the
         * last G % 8 keep their number */
        V g8 = e.divi(G, 8);
        V xa = e.mul(e.modi(blk, 8), g8);
        V xr = e.add(xa, e.divi(blk, 8));
        V in8 = e.lt(blk, e.muli(g8, 8));
        blk = e.select(in8, xr, blk);
    }
    V full = e.div(TI, G);
    V part = e.mod(TI, G);
    V last_ok = e.lt(e.mod(e.add(blk, e.muli(full, kRot)), G), part);
    V rounds = e.add(full, e.select(last_ok, c1, c0));

    auto tile_of = [&](V i) {
        V m = e.mul(i, G);
        return e.add(m, e.mod(e.add(blk, e.muli(i, kRot)), G));
    };

    auto item_info = [&](V t) {
        std::map<std::string, V> in;
        V tl = e.divi(t, SP);
        V pc = e.modi(t, SP);
        V tx, tk;
        if(spec->kmaj)
        {
            tk = e.div(tl, nxt);
            tx = e.mod(tl, nxt);
        }
        else
        {
            tx = e.div(tl, nkt);
            tk = e.mod(tl, nkt);
        }
        V x0 = e.muli(tx, BX);
        V x1 = e.sub(e.smin(e.addi(x0, BX), NX), c1);
        V n0 = e.div(x0, hw);
        V n1 = e.div(x1, hw);
        V same = e.eq(n0, n1);
        V q0 = e.sub(x0, e.mul(n0, hw));
        V q1 = e.sub(x1, e.mul(n0, hw));
        V ho0 = e.select(same, e.div(q0, p_Wo), c0);
        V ho1_in = e.div(q1, p_Wo);
        V ho1 = e.select(same, ho1_in, e.sub(p_Ho, c1));
        V row = e.land(same, e.eq(ho0, ho1));
        V wo0 = e.select(row, e.sub(q0, e.mul(ho0, p_Wo)), c0);
        V wo1_in = e.sub(q1, e.mul(ho1, p_Wo));
        V wo1 = e.select(row, wo1_in, e.sub(p_Wo, c1));
        V lo_h = e.subi(e.muli(ho1, SH), PH);
        V hi_h = e.subi(e.muli(ho0, SH), PH);
        V lo_w = e.subi(e.muli(wo1, SH), PW);
        V hi_w = e.subi(e.muli(wo0, SH), PW);
        /* the counts in closed form (P3_TAPS) */
        auto cnt = [&](V v, int d, int n) {
            v = e.smax(v, c0);
            if(d > 1)
            {
                v = e.cdivi(v, d);
            }
            return e.smini(v, n);
        };
        V r0 = cnt(e.sub(c0, lo_h), DH, R);
        V r1 = cnt(e.sub(p_Hi, hi_h), DH, R);
        V s0 = cnt(e.sub(c0, lo_w), DW, S);
        V s1 = cnt(e.sub(p_Wi, hi_w), DW, S);
        V er = e.ge(r0, r1);
        V empty = e.lor(er, e.ge(s0, s1));
        in["pc"] = pc;
        in["tx"] = tx;
        in["tk"] = tk;
        in["r0"] = e.select(empty, c0, r0);
        in["r1"] = e.select(empty, c1, r1);
        in["s0"] = e.select(empty, c0, s0);
        in["s1"] = e.select(empty, c1, s1);
        in["ch0"] = e.divi(e.mul(pc, nch), SP);
        in["ch1"] = e.divi(e.mul(e.add(pc, c1), nch), SP);
        return in;
    };

    /* DMA offset table, per wave: [tap][wave][pixel of 8][instr] */
    const int RSP = tab_taps(spec);
    V tab_s = e.smem_alloc_1d(i32_t, RSP * 64 * NXI, "flex_tab");

    auto build_tab = [&](V tx) {
        V ln = opaque_lane();
        V l8 = e.divi(ln, 8);
        V c = e.modi(ln, 8);
        struct Pix
        {
            V xok, hb, wb, base;
        };
        std::vector<Pix> pix;
        for(int i = 0; i < NXI; ++i)
        {
            V xt0 = e.muli(tx, BX);
            V xw = e.muli(e.addi(e.muli(wq, NXI), i), 8);
            V x = e.add(xt0, e.add(xw, l8));
            V n = e.div(x, hw);
            V rem = e.sub(x, e.mul(n, hw));
            V ho = e.div(rem, p_Wo);
            V wo = e.sub(rem, e.mul(ho, p_Wo));
            V hb = e.subi(e.muli(ho, SH), PH);
            V wb = e.subi(e.muli(wo, SH), PW);
            V base = e.add(e.mul(e.add(e.mul(n, p_Hi), hb), p_Wi), wb);
            pix.push_back({e.lt(x, NX), hb, wb, base});
        }
        for(int kk = 0; kk < RSP / 8; ++kk)
        {
            V t = e.addi(c, 8 * kk);
            V r = e.divi(t, S);
            V s_ = e.sub(t, e.muli(r, S));
            V dh = e.muli(r, DH);
            V dw = e.muli(s_, DW);
            V tok = e.lti(t, (int64_t)R * S);
            V toff = e.add(e.mul(dh, p_Wi), dw);
            std::vector<V> ents;
            for(const Pix& px : pix)
            {
                V a = e.land(tok, px.xok);
                V hok = rocke_b_cmp_ult(b, e.add(px.hb, dh), p_Hi);
                V wok = rocke_b_cmp_ult(b, e.add(px.wb, dw), p_Wi);
                V ok = e.land(a, e.land(hok, wok));
                V fo = e.mul(e.mul(e.add(px.base, toff), C), c2);
                ents.push_back(e.select(ok, fo, oob));
            }
            V t8 = e.add(e.muli(t, 8), wave);
            V idx = e.muli(e.add(e.muli(t8, 8), l8), NXI);
            e.smem_store(tab_s, c0, idx, rocke_b_vec_pack(b, ents.data(), NXI, i32_t), NXI);
        }
    };

    /* one allocation per stage (both groups' halves) */
    V st_s[2], st_a[2];
    for(int i = 0; i < 2; ++i)
    {
        std::string h = "flexcs" + std::to_string(i);
        st_s[i] = e.smem_alloc_1d(io_type, 2 * GE, h.c_str());
    }
    for(int i = 0; i < 2; ++i)
    {
        st_a[i] = rocke_b_smem_addr_of(b, st_s[i]);
    }

    V h_r16 = e.modi(lane, 16);
    V h_q = e.divi(lane, 16);
    V h_l8 = e.divi(lane, 8);
    V h_gran = e.muli(e.bxor(e.modi(lane, 8), h_l8), 16);
    V h_sa = e.add(e.muli(sl, 4), h_q);
    V h_sl = e.muli(e.bxor(h_sa, e.modi(h_r16, 8)), 8);
    V h_tab = e.muli(e.add(e.muli(wave, 8), h_l8), NXI);
    (void)h_tab;

    const int RS = R * S;
    V C2 = e.mul(C, c2);
    V RSK = e.mul(e.ci(RS), K); /* wt: a reduction row of the KRSC filter */

    auto run = [&](int g) {
        const int gb = g * GE; /* this group's half of a stage, elements */
        V r16_ = h_r16, sl_ = h_sl;
        {
            /* the group's fragment-read bases: formed (Python emits them),
             * then re-formed at each item's head (CS4_HITEM) */
            V xa = e.ci(gb);
            V xr = e.add(e.muli(xi, 64), r16_);
            V h_xin = e.add(e.add(xa, e.muli(xr, kCK)), sl_);
            (void)h_xin;
            V ka = e.ci(gb + IN_E);
            V h_kw = e.add(ka, e.add(e.muli(r16_, kCK), sl_));
            (void)h_kw;
        }
        V hh_xin = NULL, hh_kw = NULL;

        /* CS4_HITEM: the fragment-read bases re-formed at each item's head */
        auto item_head = [&]() {
            V ln2 = opaque_lane();
            V r2 = e.modi(ln2, 16);
            V q2 = e.divi(ln2, 16);
            V sa = e.add(e.muli(sl, 4), q2);
            V sl2 = e.muli(e.bxor(sa, e.modi(r2, 8)), 8);
            V xa = e.ci(gb);
            V xr = e.add(e.muli(xi, 64), r2);
            hh_xin = e.add(e.add(xa, e.muli(xr, kCK)), sl2);
            V ka = e.ci(gb + IN_E);
            hh_kw = e.add(ka, e.add(e.muli(r2, kCK), sl2));
        };

        auto wlane = [&](V tk) {
            V ln = opaque_lane();
            V l8 = e.divi(ln, 8);
            V c8 = e.bxor(e.modi(ln, 8), l8);
            V ca = e.muli(e.divi(l8, 4), 8);
            V chan = e.add(ca, e.modi(l8, 4));
            V kt0 = e.muli(tk, BK);
            V k = e.add(e.add(kt0, e.muli(wq, NWI * 8)), chan);
            V krsc = e.mul(k, RSC);
            return e.mul(e.add(krsc, e.muli(c8, 8)), c2);
        };

        auto frags_in = [&](int st, bool a_frags, std::vector<V>& a, std::vector<V>& bb) {
            a.clear();
            bb.clear();
            if(a_frags)
            {
                for(int kt = 0; kt < KT; ++kt)
                {
                    V idx = e.addi(hh_kw, kt * 16 * kCK);
                    a.push_back(e.smem_load(st_s[st], c0, idx, io_type, 8));
                }
            }
            for(int xt = 0; xt < kXT; ++xt)
            {
                V idx = e.addi(hh_xin, xt * 16 * kCK);
                bb.push_back(e.smem_load(st_s[st], c0, idx, io_type, 8));
            }
        };

        const int nacc = kXT * KT;
        V zero = rocke_b_zero_vec_f32(b, 4);
        const rocke_type_t* vec4 = zero->type;
        const rocke_type_t* i32x2 = rocke_vector_type(b, i32_t, 2);
        const rocke_type_t* half8 = rocke_vector_type(b, io_type, 8);
        V d_rsrc = rocke_b_buffer_rsrc(b, P.D, P.D_bytes);

        auto reduce_store = [&](const std::vector<V>& accs, std::map<std::string, V>& info) {
            V ln = opaque_lane();
            V q = e.divi(ln, 16);
            V x16 = e.modi(ln, 16);
            V ua = e.mul(e.modi(q, 2), c2);
            V ubase = e.add(ua, e.divi(q, 2));
            /* this wave's partial region: stage g, slot (xi, sl) */
            V rbase = e.muli(e.add(e.mul(xi, c2), sl), PART);
            /* reader: thread -> (pixel half, two (row, 8-channel) items) */
            V rxi = e.divi(tid, 256);
            V t2 = e.modi(tid, 256);
            V tx = info["tx"], tk = info["tk"];
            V s_rsrc = NULL;
            if(SP > 1)
            {
                V slab = e.muli(e.mul(NX, K), 4);
                V pc64 = e.zext64(info["pc"]);
                V sbase = rocke_b_global_ptr_offset(b, P.D, e.mul(pc64, e.zext64(slab)));
                s_rsrc = rocke_b_buffer_rsrc(b, sbase, slab);
            }
            for(int rr = 0; rr < 2; ++rr)
            {
                for(int xl = 0; xl < 2; ++xl)
                {
                    const int xt = 2 * rr + xl;
                    V rowv = e.add(e.ci(xl * 16), x16);
                    for(int kt = 0; kt < KT; ++kt)
                    {
                        V u = e.add(e.ci(kt * 4), ubase);
                        V ra = e.muli(rowv, BK * 2);
                        V el = e.add(rbase, e.add(ra, e.muli(e.bxor(u, rowv), 8)));
                        V val = rocke_b_vec_bitcast(b, accs[xt * KT + kt], half8);
                        e.smem_store(st_s[g], c0, el, val, 8);
                    }
                }
                rocke_b_s_waitcnt(b, -1, 0, -1);
                rocke_b_s_barrier_bare(b);
                for(int j = 0; j < 2; ++j)
                {
                    V it = e.addi(t2, 256 * j);
                    V row = e.divi(it, 16);
                    V k8 = e.modi(it, 16);
                    std::vector<V> sums;
                    for(int hh = 0; hh < 2; ++hh)
                    {
                        V u = e.addi(e.mul(k8, c2), hh);
                        V oa = e.muli(row, BK * 2);
                        V off = e.add(oa, e.muli(e.bxor(u, row), 8));
                        V acc = NULL;
                        for(int gg = 0; gg < 2; ++gg)
                        {
                            for(int ss = 0; ss < 2; ++ss)
                            {
                                V ea = e.muli(e.addi(e.mul(rxi, c2), ss), PART);
                                V el = e.add(ea, off);
                                V v = rocke_b_vec_bitcast(
                                    b, e.smem_load(st_s[gg], c0, el, io_type, 8), vec4);
                                acc = acc == NULL ? v : rocke_b_fadd(b, acc, v);
                            }
                        }
                        sums.push_back(acc);
                    }
                    V xa = e.muli(tx, BX);
                    V xm = e.muli(rxi, 64);
                    V xr = e.add(xm, e.add(e.ci(32 * rr), row));
                    V x = e.add(xa, xr);
                    V ka = e.muli(tk, BK);
                    V k = e.add(ka, e.muli(k8, 8));
                    V xok = e.lt(x, NX);
                    V ok = e.land(xok, e.lt(k, K));
                    if(SP == 1)
                    {
                        V lo = rocke_b_vec_bitcast(
                            b, rocke_dconv_trunc_f32(b, bf16, sums[0]), i32x2);
                        V hi = rocke_b_vec_bitcast(
                            b, rocke_dconv_trunc_f32(b, bf16, sums[1]), i32x2);
                        V w[4];
                        w[0] = rocke_b_vec_extract(b, lo, 0);
                        w[1] = rocke_b_vec_extract(b, lo, 1);
                        w[2] = rocke_b_vec_extract(b, hi, 0);
                        w[3] = rocke_b_vec_extract(b, hi, 1);
                        V val = rocke_b_vec_bitcast(b, rocke_b_vec_pack(b, w, 4, i32_t), half8);
                        V xk = e.mul(x, K);
                        V off = e.select(ok, e.mul(e.add(xk, k), c2), oob);
                        rocke_dconv_buf_store_vN(b, bf16, d_rsrc, off, c0, val, 4);
                    }
                    else
                    {
                        V xk = e.mul(x, K);
                        V off = e.select(ok, e.muli(e.add(xk, k), 4), oob);
                        rocke_b_buffer_store_vN_f32(b, s_rsrc, off, c0, sums[0], 4);
                        V off2 = e.select(ok, e.addi(off, 16), oob);
                        rocke_b_buffer_store_vN_f32(b, s_rsrc, off2, c0, sums[1], 4);
                    }
                }
                rocke_b_s_waitcnt(b, -1, 0, -1);
                rocke_b_s_barrier_bare(b);
            }
        };

        /* ---- run_pf2: the taps of a chunk unrolled, DMA look-ahead of two
         * steps. Lookahead slot m of a chunk pair is chunk cA + 2 (m // RS),
         * tap m % RS; live while that chunk is one of the group's (index <
         * NQ) and < ch1, else its DMAs are dead (zero fill). ---- */
        const int NDMA = NXI + NWI;
        /* formed in the group's branch (CS4_SLIM) */
        V g_tab;
        {
            V ga = e.muli(wave, 8);
            V gl = e.divi(opaque_lane(), 8);
            g_tab = e.muli(e.add(ga, gl), NXI);
        }

        auto ent_of = [&](int tap) {
            V idx = e.addi(g_tab, tap * 64 * NXI);
            return e.smem_load(tab_s, c0, idx, i32_t, NXI);
        };

        auto rsrcs = [&](V ok) {
            Rs r;
            r.x = rocke_b_buffer_rsrc(b, P.A, e.select(ok, P.A_bytes, c0));
            r.w = rocke_b_buffer_rsrc(b, P.Bp, e.select(ok, P.B_bytes, c0));
            return r;
        };

        Rs live_rs;
        live_rs.x = rocke_b_buffer_rsrc(b, P.A, P.A_bytes);
        live_rs.w = rocke_b_buffer_rsrc(b, P.Bp, P.B_bytes);

        /* a per-step copy: products of it are formed where used (CS4_SLIM) */
        auto opaque_s = [&](V v) { return opaque(b, v, true); };

        /* this wave's first DMA slot of each stage (CS4_SBASE) */
        V sbase[2];
        for(int st = 0; st < 2; ++st)
        {
            V ga = e.ci(gb * 2);
            V wa = e.muli(wq, NXI * 1024);
            V off = e.add(ga, wa);
            V pa = rocke_b_smem_ptr_add(b, st_a[st], e.zext64(off));
            sbase[st] = rocke_b_readfirstlane(b, rocke_b_trunc(b, pa, i32_t));
        }

        auto dma_ops
            = [&](const Rs& rs, V ent, V chb, int tap, const Wo& wo, int st, const char* parts) {
                  std::vector<Dma> ops;
                  const bool px = parts[0] == 'x' || parts[1] == 'x';
                  const bool pw = parts[0] == 'w' || (parts[0] != '\0' && parts[1] == 'w');
                  for(int i = 0; i < (px ? NXI : 0); ++i)
                  {
                      V voff = e.add(rocke_b_vec_extract(b, ent, i), h_gran);
                      ops.push_back({rs.x, sbase[st], i * 1024, voff, chb});
                  }
                  if(!pw)
                  {
                      return ops;
                  }
                  if(spec->wt)
                  {
                      /* piece q = wq * 4 + i: reduction rows 4 q + lane // 16 of the
                 * flipped tap */
                      V rsk = opaque_s(RSK);
                      V kk = opaque_s(K);
                      V sa = e.mul(e.mul(e.divi(chb, 2), rsk), c2);
                      V sb2 = e.mul(e.mul(e.ci(RS - 1 - tap), kk), c2);
                      V s1 = e.add(sa, sb2);
                      V wr = e.mul(e.muli(wq, 4 * NWI * 2), RSK);
                      V sb = e.add(s1, e.add(wo.k0b, wr));
                      for(int i = 0; i < NWI; ++i)
                      {
                          V soff = i ? e.add(sb, e.muli(rsk, 8 * i)) : sb;
                          ops.push_back({rs.w,
                                         sbase[st],
                                         IN_E * 2 + i * 1024,
                                         ((i >> 1) & 1) ? wo.wv1 : wo.wv0,
                                         soff});
                      }
                      return ops;
                  }
                  V tc = e.ci(tap);
                  V woff = e.add(e.mul(tc, opaque_s(C2)), chb);
                  V rsc = opaque_s(RSC);
                  for(int i = 0; i < NWI; ++i)
                  {
                      const int wsh = ((i & 1) * 4 + (i >> 1) * 16) * 2;
                      V soff = wsh ? e.add(woff, e.muli(rsc, wsh)) : woff;
                      ops.push_back({rs.w, sbase[st], IN_E * 2 + i * 1024, wo.wo, soff});
                  }
                  return ops;
              };

        auto issue
            = [&](const Dma& op) { dma_lds_at(b, op.rsrc, op.base, op.imm, op.voff, op.soff); };

        /* wt: transposing A reads of the [64 reduction rows][128 outputs]
         * stage; the lane part formed once (CS4_WT_HOIST) from shifts and
         * masks (CS4_WT_BITS), in bytes */
        V t_l0 = NULL;
        if(spec->wt)
        {
            V ln0 = opaque_lane();
            auto bits = [&](int sh, int mask, int to) {
                V v = sh ? e.lshri(ln0, sh) : ln0;
                v = e.land(v, e.ci(mask));
                return to ? e.shli(v, to) : v;
            };
            V a0 = bits(4, 3, 11);
            V a = e.lor(a0, bits(2, 3, 8));
            V b0 = bits(2, 3, 5);
            V bb = e.lor(b0, bits(4, 1, 7));
            V ab = e.lor(a, bb);
            V c0b = bits(0, 1, 4);
            V cc = e.lor(c0b, bits(1, 1, 3));
            V lp = e.lor(ab, cc);
            V ga = e.ci(gb + IN_E);
            V sa = e.add(ga, e.muli(sl, 32 * BK));
            t_l0 = e.lor(lp, rocke_b_shl(b, sa, c1));
        }

        auto frags = [&](int st, std::vector<V>& a, std::vector<V>& bb) {
            if(!spec->wt)
            {
                frags_in(st, true, a, bb);
                return;
            }
            std::vector<V> unused;
            frags_in(st, false, unused, bb);
            a.clear();
            /* the kernel's lane part (one VGPR), laundered per step */
            V t_l = opaque(b, t_l0, false);
            for(int kt = 0; kt < KT; ++kt)
            {
                V x = kt ? e.bxor(t_l, e.ci(kt * 32)) : t_l;
                V base = rocke_b_lshr(b, x, c1);
                V lo = e.ds_read_tr(st_s[st], c0, base, io_type);
                V hi = e.ds_read_tr(st_s[st], c0, e.addi(base, 4 * BK), io_type);
                a.push_back(rocke_b_vec_concat(b, lo, hi));
            }
        };

        struct Tgt
        {
            Rs rs;
            V chb;
            int tap;
        };
        Wo wo_cur;

        /* Step on stage st; tgt = (rsrcs, chunk bytes, tap) of step j + 2
         * (DMAs into stage st during the MFMA phase). */
        auto step2 = [&](std::vector<V> accs, int st, const Tgt& tgt) {
            V ent = ent_of(tgt.tap);
            std::vector<V> a, bb;
            frags(st, a, bb);
            rocke_b_s_waitcnt(b, -1, 0, -1);
            std::vector<Dma> ops = dma_ops(tgt.rs, ent, tgt.chb, tgt.tap, wo_cur, st, "xw");
            rocke_b_sched_barrier(b, 0);
            bar(b, 1);
            const int every = (kXT * KT) / (int)ops.size();
            int j = 0;
            for(int xt = 0; xt < kXT; ++xt)
            {
                for(int kt = 0; kt < KT; ++kt)
                {
                    if(j % every == 0 && j / every < (int)ops.size())
                    {
                        rocke_b_sched_barrier(b, 0);
                        issue(ops[j / every]);
                        rocke_b_sched_barrier(b, 0);
                    }
                    const int i = xt * KT + kt;
                    accs[i] = e.mfma16x16x32(bf16, a[kt], bb[xt], accs[i]);
                    ++j;
                }
            }
            rocke_b_sched_barrier(b, 0);
            rocke_b_s_waitcnt(b, NDMA, -1, -1);
            bar(b, 0);
            return accs;
        };

        auto if_else = [&](V cond,
                           const std::vector<const rocke_type_t*>& types,
                           const std::function<std::vector<V>()>& then_fn,
                           const std::function<std::vector<V>()>& else_fn) {
            rocke_if_else_t ife
                = rocke_b_scf_if_else_results(b, cond, types.data(), (int)types.size());
            if(ife.op == NULL || ife.then_region == NULL || ife.else_region == NULL)
            {
                return std::vector<V>();
            }
            rocke_b_region_enter(b, ife.then_region);
            std::vector<V> t = then_fn();
            rocke_b_scf_yield(b, t.data(), (int)t.size());
            rocke_b_region_leave(b);
            rocke_b_region_enter(b, ife.else_region);
            std::vector<V> f = else_fn();
            rocke_b_scf_yield(b, f.data(), (int)f.size());
            rocke_b_region_leave(b);
            return std::vector<V>(ife.op->results, ife.op->results + ife.op->num_results);
        };

        e.for_iter(c0, rounds, c1, {"o_d"}, {c0}, "rnd", [&](V rnd, std::vector<V>) {
            V t = tile_of(rnd);
            std::map<std::string, V> info = item_info(t);
            item_head();
            if(spec->wt)
            {
                /* slot l % 16 of row 4 q + l // 16 takes group (l % 16) // 2 ^
                 * (l // 16) ^ 4 ((q >> 1) & 1) */
                V wl = opaque_lane();
                V w16 = e.divi(wl, 16);
                V s16 = e.modi(wl, 16);
                V cx = e.bxor(e.divi(s16, 2), w16);
                V ca = e.muli(cx, 16);
                V cb = e.add(ca, e.muli(e.modi(s16, 2), 8));
                V wrow = e.mul(w16, RSK);
                wo_cur.wv0 = e.mul(e.add(wrow, cb), c2);
                wo_cur.wv1 = e.mul(e.add(wrow, e.bxor(cb, e.ci(64))), c2);
                wo_cur.k0b = e.muli(info["tk"], BK * 2);
                wo_cur.wo = NULL;
            }
            else
            {
                wo_cur.wo = wlane(info["tk"]);
            }
            V ch0 = info["ch0"], ch1 = info["ch1"];
            V NQ = e.divi(e.add(e.sub(ch1, ch0), c1), 2); /* chunks per group */
            V chA = e.addi(ch0, g);

            auto slot = [&](V base_q, V cbase, int m) {
                const int q = m / RS;
                V ch = e.addi(cbase, 2 * q);
                V qa = e.addi(base_q, q);
                V qok = e.lt(qa, NQ);
                V ok = e.land(qok, e.lt(ch, ch1));
                return Slot{ok, e.muli(ch, kCK * 2), m % RS};
            };

            /* the weight DMAs of steps 0 and 1 need no table: they go first
             * (CS4_PRO) and land while this wave builds its table rows */
            Slot pro[2];
            for(int m = 0; m < 2; ++m)
            {
                pro[m] = slot(c0, chA, m);
            }
            for(int m = 0; m < 2; ++m)
            {
                Rs rs = rsrcs(pro[m].ok);
                for(const Dma& op : dma_ops(rs, NULL, pro[m].chb, pro[m].tap, wo_cur, m % 2, "w"))
                {
                    issue(op);
                }
            }
            build_tab(info["tx"]);
            for(int m = 0; m < 2; ++m)
            {
                V ent = ent_of(pro[m].tap);
                rocke_b_s_waitcnt(b, -1, 0, -1);
                Rs rs = rsrcs(pro[m].ok);
                for(const Dma& op : dma_ops(rs, ent, pro[m].chb, pro[m].tap, wo_cur, m % 2, "x"))
                {
                    issue(op);
                }
            }
            rocke_b_s_waitcnt(b, NXI, -1, -1);
            rocke_b_s_barrier_bare(b);
            if(g == 1)
            {
                rocke_b_s_barrier_bare(b); /* group 1 runs one barrier behind */
            }
            rocke_b_sched_barrier(b, 0);
            V NP = e.divi(NQ, 2);
            std::vector<std::string> a_names;
            for(int i = 0; i < nacc; ++i)
            {
                a_names.push_back("a" + std::to_string(i));
            }
            std::vector<V> accs
                = e.for_iter(c0,
                             NP,
                             c1,
                             a_names,
                             std::vector<V>(nacc, zero),
                             "cpair",
                             [&](V qp, std::vector<V> la) {
                                 V q0 = e.mul(qp, c2);
                                 V cA = e.add(chA, e.muli(qp, 4));
                                 std::map<int, std::pair<Rs, V>> slots;
                                 for(int m = 2; m < 2 * RS + 2; ++m)
                                 {
                                     const int q = m / RS;
                                     if(slots.count(q) == 0)
                                     {
                                         Slot s = slot(q0, cA, m);
                                         /* the pair's first chunk is always live */
                                         slots[q] = {q ? rsrcs(s.ok) : live_rs, s.chb};
                                     }
                                 }
                                 for(int k = 0; k < 2 * RS; ++k)
                                 {
                                     const int m = k + 2;
                                     const auto& sv = slots[m / RS];
                                     la = step2(la, k % 2, Tgt{sv.first, sv.second, m % RS});
                                 }
                                 return la;
                             });
            if((int)accs.size() != nacc)
            {
                return std::vector<V>();
            }
            V odd = e.eq(e.modi(NQ, 2), c1);
            accs = if_else(
                odd,
                std::vector<const rocke_type_t*>(nacc, vec4),
                [&]() {
                    std::vector<V> ta = accs;
                    V qT = e.mul(NP, c2);
                    V cT = e.add(chA, e.muli(NP, 4));
                    std::map<int, std::pair<Rs, V>> slots;
                    for(int m = 2; m < RS + 2; ++m)
                    {
                        const int q = m / RS;
                        if(slots.count(q) == 0)
                        {
                            Slot s = slot(qT, cT, m);
                            slots[q] = {rsrcs(s.ok), s.chb};
                        }
                    }
                    for(int k = 0; k < RS; ++k)
                    {
                        const int m = k + 2;
                        const auto& sv = slots[m / RS];
                        ta = step2(ta, k % 2, Tgt{sv.first, sv.second, m % RS});
                    }
                    return ta;
                },
                [&]() { return accs; });
            /* the last steps' (dead) DMAs land before any wave reuses the stages */
            rocke_b_s_waitcnt(b, 0, -1, -1);
            rocke_b_s_barrier_bare(b);
            rocke_b_s_setprio(b, 0);
            if(g == 0)
            {
                rocke_b_s_barrier_bare(b); /* wait out group 1's last MFMA phase */
            }
            reduce_store(accs, info);
            rocke_b_sched_barrier(b, 0);
            return std::vector<V>{c0};
        });
    };

    pf_split(b, spec, &P, G, nch, tid, [&]() {
        V top_c = e.eq(e.divi(wave, 4), c0);
        rocke_if_else_t top = rocke_b_scf_if_else(b, top_c);
        if(top.then_region == NULL || top.else_region == NULL)
        {
            return;
        }
        rocke_b_region_enter(b, top.then_region);
        run(0);
        rocke_b_region_leave(b);
        rocke_b_region_enter(b, top.else_region);
        run(1);
        rocke_b_region_leave(b);
    });
    return rocke_ir_builder_ok(b) ? b->kernel : NULL;
}

} // namespace rocke_ffx
