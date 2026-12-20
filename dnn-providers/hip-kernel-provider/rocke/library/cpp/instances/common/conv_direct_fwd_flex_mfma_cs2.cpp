// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * conv_direct_fwd_flex_mfma_cs2.cpp -- C++ engine port of _build_cs2 in
 * library/kernels/common/conv_direct_fwd_flex_mfma.py: X128 x K256 tiles, the
 * reduction split two ways inside the block (FwdFlexMfmaSpec.cs == 2).
 *
 * Both wave groups read every step (one tap and one 64-channel chunk) from
 * one of three shared stages; group g takes the chunk's 32-channel half g and
 * stages half of step j + 1 + g while it reads step j. The taps of a chunk
 * are unrolled; a tile's two partial sums meet in the stage memory at its end.
 *
 * Every IR op (including each arith.constant) is emitted in the order the
 * Python builder emits it; see rocke/instance_conv_direct_fwd_flex_mfma_internal.hpp.
 */
#include <stdint.h>

#include <map>
#include <string>
#include <vector>

#include "rocke/instance_conv_direct_fwd_flex_mfma_internal.hpp"

using namespace rocke_dwg;

namespace rocke_ffx
{

namespace
{

/* One DMA of _dma_lds_at: resource, LDS SGPR base, immediate, voffset, soffset. */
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

} // namespace

rocke_kernel_def_t*
    build_cs2(rocke_ir_builder_t* b, const rocke_fwd_flex_mfma_spec_t* spec, const char* arch)
{
    (void)arch;
    Em e{b};
    const rocke_direct_conv_problem_t& p = spec->problem;
    const bool bf16 = problem_is_bf16(&p);
    const rocke_type_t* io_type = bf16 ? rocke_bf16() : rocke_f16();
    const rocke_type_t* i32_t = rocke_i32();
    const int BX = 128, BK = 256, SP = spec->split_c, KT = 8;
    const int NXI = 2, NWI = 4; /* DMA instructions per wave per step (its group's half) */
    const int R = p.KH, S = p.KW;
    const int RS = R * S;
    const int SH = p.stride, PH = p.PAD, PW = rocke_direct_conv_problem_pad_w(&p);
    const int DH = p.dil_h, DW = p.dil_w;
    const int IN_E = BX * kCK; /* input elements of a stage */
    const int GE = (BX + BK) * kCK; /* elements of a stage */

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
    V ki = e.divi(wq, 2);

    auto opaque_lane = [&]() { return opaque(b, lane, false); };
    auto opaque_s = [&](V v) { return opaque(b, v, true); };

    V hw = e.mul(p_Ho, p_Wo);
    V NX = e.mul(p_N, hw);
    V nxt = e.cdivi(NX, BX);
    V nkt = e.cdivi(K, BK);
    V TI = e.muli(e.mul(nxt, nkt), SP);
    V G = e.smini(TI, kPersist);
    V nch = e.divi(C, kCK);
    V RSC = e.mul(e.ci(RS), C);
    V C2 = e.mul(C, c2);
    V blk = rocke_b_block_id_x(b);
    if(spec->xcd)
    {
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
        V ch0 = e.divi(e.mul(pc, nch), SP);
        V ch1 = e.divi(e.mul(e.add(pc, c1), nch), SP);
        in["pc"] = pc;
        in["ch0"] = ch0;
        in["ch1"] = ch1;
        if(spec->kmaj)
        {
            in["tx"] = e.mod(tl, nxt);
            in["tk"] = e.div(tl, nxt);
        }
        else
        {
            in["tx"] = e.div(tl, nkt);
            in["tk"] = e.mod(tl, nkt);
        }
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
            V xw = e.muli(e.addi(e.muli(wave, NXI), i), 8);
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
            V tok = e.lti(t, RS);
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

    /* one allocation per stage */
    V st_s[3], st_a[3];
    for(int i = 0; i < 3; ++i)
    {
        std::string h = "flexc2s" + std::to_string(i);
        st_s[i] = e.smem_alloc_1d(io_type, GE, h.c_str());
    }
    for(int i = 0; i < 3; ++i)
    {
        st_a[i] = rocke_b_smem_addr_of(b, st_s[i]);
    }
    /* this wave's first input and weight DMA slots of each stage */
    V sb_in[3], sb_w[3];
    for(int o = 0; o < 2; ++o)
    {
        const int base = o ? IN_E * 2 : 0;
        const int n = o ? NWI * 1024 : NXI * 1024;
        for(int st = 0; st < 3; ++st)
        {
            V ba = e.ci(base);
            V off = e.add(ba, e.muli(wave, n));
            V pa = rocke_b_smem_ptr_add(b, st_a[st], e.zext64(off));
            (o ? sb_w : sb_in)[st] = rocke_b_readfirstlane(b, rocke_b_trunc(b, pa, i32_t));
        }
    }

    V r16 = e.modi(lane, 16);
    V h_gm = e.modi(lane, 8);
    V h_gran = e.muli(e.bxor(h_gm, e.divi(lane, 8)), 16);
    /* the group's 32-channel half of the chunk (granules 4 g.. of a row) */
    V h_sl;
    {
        V ga = e.muli(e.divi(wave, 4), 4);
        V gq = e.add(ga, e.divi(lane, 16));
        h_sl = e.muli(e.bxor(gq, e.modi(r16, 8)), 8);
    }
    V h_xin = e.add(e.muli(e.add(e.muli(xi, 64), r16), kCK), h_sl);
    V h_kw;
    {
        V ka = e.ci(IN_E);
        V kr = e.add(e.muli(ki, 128), r16);
        h_kw = e.add(ka, e.add(e.muli(kr, kCK), h_sl));
    }
    V h_tw = e.muli(wave, 8);
    V h_tab = e.muli(e.add(h_tw, e.divi(lane, 8)), NXI);

    V RSK = e.mul(e.ci(RS), K); /* wt: a reduction row of the KRSC filter */
    V GQ = e.divi(wave, 4); /* the group: its 32-row half of a step's 64 */

    /* wt: the weight DMA lane parts and the item's first output (bytes). */
    auto wlane_wt = [&](V tk) {
        V wl = opaque_lane();
        V w4 = e.lshri(wl, 4);
        V w16 = e.land(w4, e.ci(3));
        V s16 = e.land(wl, e.ci(15));
        V cx = e.bxor(rocke_b_lshr(b, s16, c1), w16);
        V ca = e.muli(cx, 16);
        V cb = e.add(ca, e.muli(e.land(s16, c1), 8));
        V wrow = e.mul(w16, RSK);
        Wo w;
        w.wo = NULL;
        w.wv0 = e.mul(e.add(wrow, cb), c2);
        w.wv1 = e.mul(e.add(wrow, e.bxor(cb, e.ci(64))), c2);
        V k0 = e.muli(tk, BK);
        w.k0b = e.mul(e.add(k0, e.muli(GQ, 128)), c2);
        return w;
    };

    /* wt: a transposing read's element offset in the stage (in bytes) */
    auto t_lane = [&]() {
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
        V ia = e.ci(IN_E);
        V kk = e.muli(ki, 8192);
        V st = e.add(ia, e.add(kk, e.muli(GQ, 4096)));
        return e.lor(lp, rocke_b_shl(b, st, c1));
    };

    V t_l0 = spec->wt ? t_lane() : NULL; /* CS2_WT_HOIST */

    auto wlane = [&](V tk) {
        if(spec->wt)
        {
            return wlane_wt(tk);
        }
        V ln = opaque_lane();
        V l8 = e.divi(ln, 8);
        V c8 = e.bxor(e.modi(ln, 8), l8);
        V ca = e.muli(e.divi(l8, 4), 8);
        V chan = e.add(ca, e.modi(l8, 4));
        V kt0 = e.muli(tk, BK);
        V k = e.add(e.add(kt0, e.muli(wave, NWI * 8)), chan);
        V krsc = e.mul(k, RSC);
        Wo w;
        w.wo = e.mul(e.add(krsc, e.muli(c8, 8)), c2);
        w.wv0 = w.wv1 = w.k0b = NULL;
        return w;
    };

    auto ent_of = [&](int tap) {
        V idx = e.addi(h_tab, tap * 64 * NXI);
        return e.smem_load(tab_s, c0, idx, i32_t, NXI);
    };

    V xr = rocke_b_buffer_rsrc(b, P.A, P.A_bytes);
    V wr = rocke_b_buffer_rsrc(b, P.Bp, P.B_bytes);

    /* The wave's 6 DMAs of (tap, chunk at chb bytes) into stage st. */
    auto dma_ops = [&](V ent, V chb, int tap, const Wo& wo, int st) {
        std::vector<Dma> ops;
        for(int i = 0; i < NXI; ++i)
        {
            V voff = e.add(rocke_b_vec_extract(b, ent, i), h_gran);
            ops.push_back({xr, sb_in[st], i * 1024, voff, chb});
        }
        if(spec->wt)
        {
            /* rows chb / 2 + 16 wq + 4 i + lane // 16 of the flipped tap */
            V rsk = opaque_s(RSK);
            V kk = opaque_s(K);
            V sa = e.mul(e.mul(e.divi(chb, 2), rsk), c2);
            V sb2 = e.mul(e.mul(e.ci(RS - 1 - tap), kk), c2);
            V s1 = e.add(sa, sb2);
            V wrow = e.mul(e.muli(wq, 32), RSK);
            V sb = e.add(s1, e.add(wo.k0b, wrow));
            for(int i = 0; i < NWI; ++i)
            {
                V soff = i ? e.add(sb, e.muli(rsk, 8 * i)) : sb;
                ops.push_back({wr, sb_w[st], i * 1024, ((i >> 1) & 1) ? wo.wv1 : wo.wv0, soff});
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
            ops.push_back({wr, sb_w[st], i * 1024, wo.wo, soff});
        }
        return ops;
    };

    const int nacc = kXT * KT;
    V zero = rocke_b_zero_vec_f32(b, 4);
    const rocke_type_t* vec4 = zero->type;

    /* One step on stage tap % 3: the fragment reads with this wave's copies
     * (ops, or none) between them, the table entries of the next step's
     * copies (tap ent_next, or -1), then the MFMA phase. Returns the
     * entries (or NULL). */
    const bool HCW = spec->hcw;
    auto step
        = [&](std::vector<V>& accs, int tap, const std::vector<Dma>& ops, int ent_next, int g) {
              const int st = tap % 3;
              V e2 = ent_next >= 0 ? ent_of(ent_next) : NULL;
              std::vector<V> a(KT, (V)NULL), bb(kXT, (V)NULL);
              const int nreads = KT + kXT;
              const int nops = (int)ops.size();
              const int per = (nreads + (nops > 1 ? nops : 1) - 1) / (nops > 1 ? nops : 1);
              V tl = NULL;
              if(spec->wt)
              {
                  /* the kernel's lane part, laundered per step */
                  tl = opaque(b, t_l0, false);
              }
              for(int j = 0; j < nreads; ++j)
              {
                  if(j % per == 0 && j / per < nops)
                  {
                      const Dma& op = ops[j / per];
                      dma_lds_at(b, op.rsrc, op.base, op.imm, op.voff, op.soff);
                  }
                  if(j < KT)
                  {
                      const int i = j;
                      if(spec->wt)
                      {
                          /* two transposing reads (rows 8 tb + ti and + 4) */
                          V x = i ? e.bxor(tl, e.ci(i * 32)) : tl;
                          V base = rocke_b_lshr(b, x, c1);
                          V lo = e.ds_read_tr(st_s[st], c0, base, io_type);
                          V hi = e.ds_read_tr(st_s[st], c0, e.addi(base, 4 * 128), io_type);
                          a[i] = rocke_b_vec_concat(b, lo, hi);
                      }
                      else
                      {
                          V idx = e.addi(h_kw, i * 16 * kCK);
                          a[i] = e.smem_load(st_s[st], c0, idx, io_type, 8);
                      }
                  }
                  else
                  {
                      const int i = j - KT;
                      V idx = e.addi(h_xin, i * 16 * kCK);
                      bb[i] = e.smem_load(st_s[st], c0, idx, io_type, 8);
                  }
              }
              if(HCW && g == 1)
              {
                  /* hcw: group 1's copies of the step before land before the
             * barrier that opens group 0's read of it (this step's stay in
             * flight) */
                  rocke_b_s_waitcnt(b, nops, 0, -1);
              }
              else
              {
                  rocke_b_s_waitcnt(b, -1, 0, -1);
              }
              rocke_b_sched_barrier(b, 0);
              bar(b, 1);
              for(int xt = 0; xt < kXT; ++xt)
              {
                  for(int kt = 0; kt < KT; ++kt)
                  {
                      const int i = xt * KT + kt;
                      accs[i] = e.mfma16x16x32(bf16, a[kt], bb[xt], accs[i]);
                  }
              }
              rocke_b_sched_barrier(b, 0);
              if(!HCW)
              {
                  /* this step's copies land before any wave's next memory phase */
                  rocke_b_s_waitcnt(b, 0, -1, -1);
              }
              else if(g == 0)
              {
                  /* hcw: the copies of the step before (this step's stay in flight) */
                  rocke_b_s_waitcnt(b, nops, -1, -1);
              }
              bar(b, 0);
              return e2;
          };

    const rocke_type_t* i32x2 = rocke_vector_type(b, i32_t, 2);
    const rocke_type_t* half8 = rocke_vector_type(b, io_type, 8);
    V d_rsrc = rocke_b_buffer_rsrc(b, P.D, P.D_bytes);
    const int WREG = 16 * 128 * 2; /* one wave's partial region (16 pixels x 128 fp32) */

    /* Four rounds (16-pixel tile xt): every wave writes its partial sums of
     * xt to region wq of its group's stage, then each (pixel, 8 channels)
     * item sums the two groups' regions and is stored. */
    auto reduce_store = [&](const std::vector<V>& accs, std::map<std::string, V>& info, int g) {
        V ln = opaque_lane();
        V q = e.divi(ln, 16);
        V x16 = e.modi(ln, 16);
        V ua = e.mul(e.modi(q, 2), c2);
        V ubase = e.add(ua, e.divi(q, 2));
        V wbase = e.muli(wq, WREG);
        V tw = e.muli(wave, kWave);
        V t0 = e.add(tw, opaque_lane());
        V tx = info["tx"], tk = info["tk"];
        V s_rsrc = NULL;
        if(SP > 1)
        {
            V slab = e.muli(e.mul(NX, K), 4);
            V pc64 = e.zext64(info["pc"]);
            V sbase = rocke_b_global_ptr_offset(b, P.D, e.mul(pc64, e.zext64(slab)));
            s_rsrc = rocke_b_buffer_rsrc(b, sbase, slab);
        }
        for(int xt = 0; xt < kXT; ++xt)
        {
            for(int kt = 0; kt < KT; ++kt)
            {
                V u = e.add(e.ci(kt * 4), ubase);
                V xa = e.muli(x16, 256);
                V el = e.add(wbase, e.add(xa, e.muli(e.bxor(u, x16), 8)));
                e.smem_store(st_s[g], c0, el, rocke_b_vec_bitcast(b, accs[xt * KT + kt], half8), 8);
            }
            rocke_b_s_waitcnt(b, -1, 0, -1);
            rocke_b_s_barrier_bare(b);
            for(int j = 0; j < 2; ++j)
            {
                V it = e.addi(t0, 512 * j);
                V wp = e.divi(it, 256); /* the region's wave position (xi, ki) */
                V row, k8;
                if(spec->onchw)
                {
                    /* 16 neighbouring lanes: 16 pixels of one channel group */
                    row = e.modi(it, 16);
                    k8 = e.modi(e.divi(it, 16), 16);
                }
                else
                {
                    row = e.modi(e.divi(it, 16), 16);
                    k8 = e.modi(it, 16);
                }
                std::vector<V> sums;
                for(int hh = 0; hh < 2; ++hh)
                {
                    V u = e.addi(e.mul(k8, c2), hh);
                    V oa = e.muli(wp, WREG);
                    V ob = e.muli(row, 256);
                    V off = e.add(oa, e.add(ob, e.muli(e.bxor(u, row), 8)));
                    V v0 = rocke_b_vec_bitcast(b, e.smem_load(st_s[0], c0, off, io_type, 8), vec4);
                    V v1 = rocke_b_vec_bitcast(b, e.smem_load(st_s[1], c0, off, io_type, 8), vec4);
                    sums.push_back(rocke_b_fadd(b, v0, v1));
                }
                V xa = e.muli(tx, BX);
                V xb = e.muli(e.modi(wp, 2), 64);
                V xr = e.add(xb, e.add(e.ci(16 * xt), row));
                V x = e.add(xa, xr);
                V ka = e.muli(tk, BK);
                V kb = e.muli(e.divi(wp, 2), 128);
                V k = e.add(ka, e.add(kb, e.muli(k8, 8)));
                V xok = e.lt(x, NX);
                V ok = e.land(xok, e.lt(k, K));
                if(spec->onchw)
                {
                    /* NCHW: element (n, k, p) at (n K + k) HW + p, 16-bit stores */
                    V lo = rocke_b_vec_bitcast(b, rocke_dconv_trunc_f32(b, bf16, sums[0]), i32x2);
                    V hi = rocke_b_vec_bitcast(b, rocke_dconv_trunc_f32(b, bf16, sums[1]), i32x2);
                    V w[4];
                    w[0] = rocke_b_vec_extract(b, lo, 0);
                    w[1] = rocke_b_vec_extract(b, lo, 1);
                    w[2] = rocke_b_vec_extract(b, hi, 0);
                    w[3] = rocke_b_vec_extract(b, hi, 1);
                    V val = rocke_b_vec_bitcast(b, rocke_b_vec_pack(b, w, 4, i32_t), half8);
                    V on_n = e.div(x, hw);
                    V ea = e.add(e.mul(on_n, K), k);
                    V eb = e.mul(ea, hw);
                    V ec = e.sub(x, e.mul(on_n, hw));
                    V e0 = e.add(eb, ec);
                    for(int jj = 0; jj < 8; ++jj)
                    {
                        V xo = e.lt(x, NX);
                        V kj = e.addi(k, jj);
                        V okj = e.land(xo, e.lt(kj, K));
                        V jh = e.mul(e.ci(jj), hw);
                        V offj = e.select(okj, e.mul(e.add(e0, jh), c2), oob);
                        V el = rocke_b_vec_extract(b, val, jj);
                        if(bf16)
                        {
                            rocke_b_buffer_store_bf16(b, d_rsrc, offj, c0, el);
                        }
                        else
                        {
                            rocke_b_buffer_store_f16(b, d_rsrc, offj, c0, el);
                        }
                    }
                }
                else if(SP == 1)
                {
                    V lo = rocke_b_vec_bitcast(b, rocke_dconv_trunc_f32(b, bf16, sums[0]), i32x2);
                    V hi = rocke_b_vec_bitcast(b, rocke_dconv_trunc_f32(b, bf16, sums[1]), i32x2);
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

    /* Group g's items: group g stages its half of step j + 1 + g during step
     * j (its own entries read a step ahead). */
    auto run = [&](int g) {
        e.for_iter(c0, rounds, c1, {"o_d"}, {c0}, "rnd", [&](V rnd, std::vector<V>) {
            V t = tile_of(rnd);
            std::map<std::string, V> info = item_info(t);
            Wo wo = wlane(info["tk"]);
            V ch0 = info["ch0"], ch1 = info["ch1"];
            /* the previous item's reduce ended on a barrier: the stages are
             * free; a wave's table rows are its own */
            build_tab(info["tx"]);
            V cb0 = e.muli(ch0, kCK * 2);
            /* group 1 (hcw: both) also stages its half of step 1 */
            const int LA = HCW ? 2 : 1 + g; /* copies of step + LA during a step */
            for(int m = 0; m < (g == 1 || HCW ? 2 : 1); ++m)
            {
                V en = ent_of(m);
                rocke_b_s_waitcnt(b, -1, 0, -1);
                for(const Dma& op : dma_ops(en, cb0, m, wo, m))
                {
                    dma_lds_at(b, op.rsrc, op.base, op.imm, op.voff, op.soff);
                }
            }
            V ent = ent_of(LA); /* the first step's copies (tap LA of each chunk) */
            rocke_b_s_waitcnt(b, 0, 0, -1);
            rocke_b_s_barrier_bare(b);
            if(g == 1)
            {
                rocke_b_s_barrier_bare(b); /* group 1 runs one barrier behind */
            }
            rocke_b_sched_barrier(b, 0);
            std::vector<std::string> a_names;
            for(int i = 0; i < nacc; ++i)
            {
                a_names.push_back("a" + std::to_string(i));
            }
            V nc = e.sub(e.sub(ch1, ch0), c1);
            std::vector<V> la = e.for_iter(
                c0,
                nc,
                c1,
                a_names,
                std::vector<V>(nacc, zero),
                "chunk",
                [&](V cc, std::vector<V> lc) {
                    std::vector<V> l = lc;
                    V chb = e.muli(e.add(ch0, cc), kCK * 2);
                    V chn = e.addi(chb, kCK * 2);
                    V en = ent;
                    for(int tp = 0; tp < RS; ++tp)
                    {
                        const int tt = tp + LA;
                        std::vector<Dma> ops
                            = dma_ops(en, tt < RS ? chb : chn, tt % RS, wo, tt % 3);
                        en = step(l, tp, ops, tp + 1 < RS ? (tp + 1 + LA) % RS : -1, g);
                    }
                    return l;
                });
            if((int)la.size() != nacc)
            {
                return std::vector<V>();
            }
            /* the last chunk: no copies past the item's last step */
            V chb = e.muli(e.sub(ch1, c1), kCK * 2);
            V en = ent;
            for(int tp = 0; tp < RS; ++tp)
            {
                const int tt = tp + LA;
                std::vector<Dma> ops;
                if(tt < RS)
                {
                    ops = dma_ops(en, chb, tt, wo, tt % 3);
                }
                en = step(la, tp, ops, tp + 1 + LA < RS ? tp + 1 + LA : -1, g);
            }
            rocke_b_s_setprio(b, 0);
            if(g == 0)
            {
                rocke_b_s_barrier_bare(b); /* wait out group 1's last MFMA phase */
            }
            reduce_store(la, info, g);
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
