// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * conv_direct_fwd_flex_mfma.cpp -- C++ engine port of
 * library/kernels/common/conv_direct_fwd_flex_mfma.py: the gfx950
 * flattened-pixel implicit-GEMM MFMA direct forward (build_fwd_flex_mfma).
 * This unit holds the spec, the validator, the helpers the three kernels
 * share and the main (cs 1) kernel; conv_direct_fwd_flex_mfma_cs4.cpp and
 * _cs2.cpp hold the cs 4 and cs 2 kernels.
 *
 * Every IR op (including each arith.constant) is emitted in the order the
 * Python builder emits it; see the contract in
 * rocke/instance_conv_direct_wgrad_internal.hpp and the WIP switches in
 * rocke/instance_conv_direct_fwd_flex_mfma_internal.hpp.
 */
#include "rocke/instance_conv_direct_fwd_flex_mfma.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "rocke/arch_target.h" /* rocke_arch_target_from_gfx */
#include "rocke/helper_rocke.helpers.spec.h" /* rocke_kernel_name_join, rocke_ceil_div */
#include "rocke/instance_conv_direct_fwd_flex_mfma_internal.hpp"
#include "rocke/intexpr.h" /* rocke_intexpr_checked_mul */

using namespace rocke_dwg;
using namespace rocke_ffx;

namespace
{

constexpr int64_t kI32Max = kOob;
/* Python DIV_MAX: the runtime divisors of the _Div magic (Ho * Wo, Wo) are
 * exact below 2^24 only. */
constexpr int64_t kDivMax = int64_t(1) << 24;

/* Python _PF_RULE: the pf refusal (range and combinations). */
constexpr const char* kPfRule = "pf: 1 to 6, no ds; cs 1: no flat, grp, zl or spx";

/* Python EPI_CONC and K2_DMIX (module constants of the Python kernel): group
 * 1 takes its post-MFMA barrier at its next step's start, and one DMA goes
 * out after every K2_DMIX fragment reads. The mirror implements these values
 * only (the cold_pf step and the group-0 step below), so a Python change to
 * either needs the matching branches here; test_direct_fwd_flex_knobs.py pins
 * both pairs to each other. */
constexpr bool kEpiConc = true;
constexpr int kK2Dmix = 3;
static_assert(kEpiConc && kK2Dmix == 3,
              "the C++ mirror implements EPI_CONC = True and K2_DMIX = 3 only");

const char* const kFlagNames[20]
    = {"bf16", "xcd", "xc2", "xr0", "km", "ct", "cs4", "cs2", "wt",  "ds",
       "h1",   "zf",  "kx",  "fr",  "x8", "gr", "sw",  "on",  "spx", "hcw"};

/* a * b, saturated at INT64_MAX (Python's ints do not wrap). */
long long mul_sat(long long a, long long b)
{
    int64_t out;
    return rocke_intexpr_checked_mul(a, b, &out) ? out : INT64_MAX;
}

/* Python a // b and a % b for b > 0. */
long long fdiv(long long a, long long b)
{
    long long q = a / b;
    return (a % b != 0 && (a < 0) != (b < 0)) ? q - 1 : q;
}

long long fmod_(long long a, long long b)
{
    return a - fdiv(a, b) * b;
}

/* rocke.helpers.spec.ceil_div: -(-a // b). */
long long cdiv_ll(long long a, long long b)
{
    return -fdiv(-a, b);
}

} // namespace

/* ======================= spec geometry (Python helpers) ======================= */

namespace rocke_ffx
{

std::pair<int, int> ds_strides(const rocke_fwd_flex_mfma_spec_t* s)
{
    return {s->h1 ? 1 : s->problem.stride, s->problem.stride};
}

std::pair<std::vector<Phase>, std::vector<Phase>> ds_phases(const rocke_fwd_flex_mfma_spec_t* s)
{
    const rocke_direct_conv_problem_t* p = &s->problem;
    const std::pair<int, int> st = ds_strides(s);
    const int ns[2] = {p->KH, p->KW};
    const int pads[2] = {p->PAD, rocke_direct_conv_problem_pad_w(p)};
    const int sts[2] = {st.first, st.second};
    std::vector<Phase> out[2];
    for(int ax = 0; ax < 2; ++ax)
    {
        const int n = ns[ax], pad = pads[ax], sd = sts[ax];
        for(int a = 0; a < sd; ++a)
        {
            const int r0 = (int)fmod_(a + pad, sd);
            const int t = (int)fdiv(n - r0 + sd - 1, sd);
            const int q = (int)fdiv(a + pad - r0, sd);
            out[ax].push_back({t, t - 1 - q, r0 + sd * (t - 1)});
        }
    }
    return {out[0], out[1]};
}

std::vector<std::pair<int, int>> ds_order(const rocke_fwd_flex_mfma_spec_t* s)
{
    const std::pair<int, int> st = ds_strides(s);
    const auto ph = ds_phases(s);
    std::vector<std::pair<int, int>> out;
    for(int a = 0; a < st.first; ++a)
    {
        for(int c = 0; c < st.second; ++c)
        {
            out.push_back({a, c});
        }
    }
    auto taps = [&](const std::pair<int, int>& ac) {
        return (long long)ph.first[ac.first].t * ph.second[ac.second].t;
    };
    std::stable_sort(
        out.begin(), out.end(), [&](const auto& x, const auto& y) { return -taps(x) < -taps(y); });
    if(s->zf)
    {
        std::vector<std::pair<int, int>> kept;
        for(const auto& ac : out)
        {
            if(taps(ac) > 0)
            {
                kept.push_back(ac);
            }
        }
        out = kept;
    }
    return out;
}

std::vector<std::pair<int, int>> ds_zero_deltas(const rocke_fwd_flex_mfma_spec_t* s)
{
    const std::pair<int, int> st = ds_strides(s);
    const std::pair<int, int> ab = ds_order(s)[0];
    std::vector<std::pair<int, int>> out;
    for(int a = 0; a < st.first; ++a)
    {
        for(int c = 0; c < st.second; ++c)
        {
            if(a != ab.first || c != ab.second)
            {
                out.push_back({a - ab.first, c - ab.second});
            }
        }
    }
    return out;
}

std::pair<int, int> tap_grid(const rocke_fwd_flex_mfma_spec_t* s)
{
    if(s->ds)
    {
        const auto ph = ds_phases(s);
        int tr = 0, ts = 0;
        for(size_t i = 0; i < ph.first.size(); ++i)
        {
            tr = i == 0 ? ph.first[i].t : std::max(tr, ph.first[i].t);
        }
        for(size_t i = 0; i < ph.second.size(); ++i)
        {
            ts = i == 0 ? ph.second[i].t : std::max(ts, ph.second[i].t);
        }
        return {tr, ts};
    }
    return {s->problem.KH, s->problem.KW};
}

int tab_taps(const rocke_fwd_flex_mfma_spec_t* s)
{
    const std::pair<int, int> t = tap_grid(s);
    return (int)(cdiv_ll((long long)t.first * t.second, 8) * 8);
}

int nxi(const rocke_fwd_flex_mfma_spec_t* s)
{
    /* offset-table entries per lane: the input DMA instructions per wave per
     * step, bx 192's three padded to a 16-byte vector */
    const int n = s->cs == 4 ? 4 : (int)fdiv(s->bx, 64);
    return n == 3 ? 4 : n;
}

long long tab_bytes(const rocke_fwd_flex_mfma_spec_t* s)
{
    return (long long)tab_taps(s) * 8 * 8 * nxi(s) * 4;
}

int wt_half(const rocke_fwd_flex_mfma_spec_t* s)
{
    return s->bk == 192 ? 96 : 128;
}

long long w_elems(const rocke_fwd_flex_mfma_spec_t* s)
{
    if(s->wt)
    {
        return fdiv(s->bk, wt_half(s)) * kCK * 128;
    }
    return (long long)s->bk * kCK;
}

bool tab_db(const rocke_fwd_flex_mfma_spec_t* s, const char* arch)
{
    /* T1_DB (wt with c_tail: VGPR spills on bk 256) */
    if(s->cs != 1 || s->ds || (s->wt && s->c_tail))
    {
        return false;
    }
    const long long stage = ((long long)s->bx * kCK + w_elems(s)) * 2;
    const long long nst = s->cold_pf ? 3 : 2;
    const rocke_arch_target_t* target = rocke_arch_target_from_gfx(arch);
    return target != NULL && rocke_arch_fits_lds(target, (long)(nst * stage + 2 * tab_bytes(s)));
}

bool emit_prologue(rocke_ir_builder_t* b,
                   const rocke_fwd_flex_mfma_spec_t* spec,
                   const rocke_type_t* io_type,
                   const char* direction,
                   rocke_dconv_params_t* P)
{
    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", kWaves * spec->wave_size);
    rocke_attr_set_bool(b, &b->kernel->attrs, "lds_alias_scopes", true);
    rocke_attr_set_int(b, &b->kernel->attrs, "waves_per_eu", 2);
    rocke_dconv_emit_params(b, P, direction, io_type);
    return rocke_ir_builder_ok(b);
}

V Div::div(rocke_ir_builder_t* b, V n) const
{
    V hi = rocke_b_umul_hi_i32(b, n, m);
    V t = rocke_b_add(b, hi, n);
    return rocke_b_lshr(b, t, l);
}

V Div::mod(rocke_ir_builder_t* b, V n) const
{
    V q = div(b, n);
    V qd = rocke_b_mul(b, q, d);
    return rocke_b_sub(b, n, qd);
}

std::vector<Div> divs(rocke_ir_builder_t* b, V lane, const std::vector<V>& ds)
{
    Em e{b};
    V c0 = e.ci(0);
    V c1 = e.ci(1);
    V d = c1;
    for(int i = (int)ds.size() - 1; i >= 0; --i)
    {
        V is = e.eqi(lane, i);
        d = e.select(is, ds[i], d);
    }
    const rocke_type_t* i32_t = rocke_i32();
    V f = rocke_b_sitofp_f32(b, e.sub(d, c1));
    V ex = e.lshri(rocke_b_bitcast(b, f, i32_t), 23);
    V l = e.smax(e.subi(ex, 126), c0);
    V a = e.sub(rocke_b_shl(b, c1, l), d);
    V rcp = rocke_b_rcp_fast(b, rocke_b_sitofp_f32(b, d));
    V rd = rocke_b_fmul(b, rcp, rocke_b_const_f32(b, 65536.0));
    /* (floor(n 2^16 / d), remainder) for 0 <= n < d */
    auto half = [&](V n, V* q_out, V* r_out) {
        V est = rocke_b_fmul(b, rocke_b_sitofp_f32(b, n), rd);
        /* round to nearest: the float of 2^23 + est has an ulp of 1 */
        V fa = rocke_b_fadd(b, est, rocke_b_const_f32(b, 8388608.0));
        V q = e.subi(rocke_b_bitcast(b, fa, i32_t), 0x4B000000);
        /* the remainder's low 32 bits, from i64 products */
        V n64 = e.zext64(n);
        V sh = rocke_b_shl(b, n64, rocke_b_const_i64(b, 16));
        V q64 = e.zext64(q);
        V qd = rocke_b_mul(b, q64, e.zext64(d));
        V r = rocke_b_trunc(b, rocke_b_sub(b, sh, qd), i32_t);
        V neg = e.lt(r, c0);
        *q_out = e.sub(q, e.select(neg, c1, c0));
        *r_out = e.add(r, e.select(neg, d, c0));
    };
    V qh, r, ql, r2;
    half(a, &qh, &r);
    half(r, &ql, &r2);
    V hi = e.shli(qh, 16);
    V m = e.add(hi, e.add(ql, c1));
    std::vector<Div> out(ds.size());
    for(size_t i = 0; i < ds.size(); ++i)
    {
        out[i].d = ds[i];
        out[i].m = rocke_b_readlane(b, m, e.ci((int64_t)i));
        out[i].l = rocke_b_readlane(b, l, e.ci((int64_t)i));
    }
    return out;
}

V opaque(rocke_ir_builder_t* b, V v, bool sgpr)
{
    const rocke_type_t* i32_t = rocke_i32();
    rocke_inline_asm_opts_t opts = {};
    opts.sideeffect = true;
    opts.sideeffect_set = true;
    rocke_op_t* op = rocke_b_inline_asm(b, "", sgpr ? "=s,0" : "=v,0", &v, 1, &i32_t, 1, &opts);
    return op ? op->results[0] : NULL;
}

void dma_lds(rocke_ir_builder_t* b, V rsrc, V dst, V voff, V soff)
{
    /* soff is an "s" operand: readfirstlane it (it is wave-uniform). The
     * hazard recognizer cannot see inside the asm: on GFX9 an LDS DMA reading
     * M0 right after an SALU write of M0 needs one wait state, so the s_nop 0
     * is explicit (here and in dma_lds_at). */
    V so = rocke_b_readfirstlane(b, soff);
    V m0 = rocke_b_readfirstlane(b, rocke_b_trunc(b, dst, rocke_i32()));
    V ops[4] = {voff, rsrc, so, m0};
    rocke_inline_asm_opts_t opts = {};
    opts.sideeffect = true;
    opts.sideeffect_set = true;
    rocke_b_inline_asm(b,
                       "s_mov_b32 m0, $3\n\ts_nop 0\n\tbuffer_load_dwordx4 $0, $1, $2 offen lds",
                       "v,s,s,s,~{m0},~{memory}",
                       ops,
                       4,
                       NULL,
                       0,
                       &opts);
}

void dma_lds_at(rocke_ir_builder_t* b, V rsrc, V base, int imm, V voff, V soff)
{
    V ops[4] = {voff, rsrc, rocke_b_readfirstlane(b, soff), base};
    std::string tmpl = "s_add_u32 m0, $3, " + std::to_string(imm)
                       + "\n\ts_nop 0\n\tbuffer_load_dwordx4 $0, $1, $2 offen lds";
    rocke_inline_asm_opts_t opts = {};
    opts.sideeffect = true;
    opts.sideeffect_set = true;
    rocke_b_inline_asm(b, tmpl.c_str(), "v,s,s,s,~{m0},~{scc},~{memory}", ops, 4, NULL, 0, &opts);
}

namespace
{

/* pf: weight-line loads in flight per prefetch wave */
constexpr int kPfBatch = 4;

/* _pf_weights: prefetch block p_ix of npf touches the weights' 128-byte lines,
 * one per lane, in the order the compute blocks read them (chunk j of every
 * split-C piece, then chunk j + 1); pf 5 / 6 first time one load of the
 * last-consumed lines and walk only on a slow (cold) one. */
void pf_weights(rocke_ir_builder_t* b,
                const rocke_fwd_flex_mfma_spec_t* spec,
                const rocke_dconv_params_t* P,
                V p_ix,
                V npf,
                V nch,
                V tid)
{
    rocke_dwg::Em e{b};
    const int SP = spec->split_c;
    const int RS = spec->problem.KH * spec->problem.KW;
    V C = P->p_total_c, K = P->p_total_k;
    V lpc = e.mul(e.ci(RS), K);
    V nj = e.divi(e.addi(nch, SP - 1), SP);
    V total = e.mul(e.muli(nj, SP), lpc);
    const int NL = spec->pf == 3 ? 64 : (spec->pf == 4 ? 128 : 512); /* loading lanes */
    V span = e.muli(npf, NL * kPfBatch);
    V span1 = e.subi(span, 1);
    V iters = e.div(e.add(total, span1), span);
    V rs = rocke_b_buffer_rsrc(b, P->Bp, P->B_bytes);
    V c2 = e.muli(C, 2);
    const std::string tmpl
        = std::string("buffer_load_dword $0, $1, $2, 0 offen") + (spec->pf == 2 ? " nt" : "");
    const rocke_type_t* i32_t = rocke_i32();

    auto line_addr = [&](V u) {
        V jp = e.div(u, lpc);
        V r = e.sub(u, e.mul(jp, lpc));
        V j = e.divi(jp, SP);
        V pc = e.sub(jp, e.muli(j, SP));
        V ch = e.add(e.divi(e.mul(pc, nch), SP), j);
        V ch1 = e.divi(e.mul(e.addi(pc, 1), nch), SP);
        V o1 = e.lt(ch, ch1);
        V ok = e.land(o1, e.lt(u, total));
        V addr;
        if(spec->wt)
        {
            addr = e.muli(e.add(e.mul(ch, lpc), r), 128);
        }
        else
        {
            V a1 = e.mul(r, c2);
            addr = e.add(a1, e.muli(ch, 128));
        }
        return e.select(ok, addr, e.ci(kOob));
    };

    auto loads = [&]() {
        V lo = e.ci(0);
        V one = e.ci(1);
        rocke_for_t f = rocke_b_scf_for(b, lo, iters, one, "pfi");
        if(f.op == NULL || f.body == NULL)
        {
            return;
        }
        rocke_b_region_enter(b, f.body);
        for(int q = 0; q < kPfBatch; ++q)
        {
            V ra = e.muli(f.iv, kPfBatch);
            V rb = e.addi(ra, q);
            V rc = e.mul(rb, npf);
            V row = e.add(rc, p_ix);
            V u = e.add(e.muli(row, NL), tid);
            V ops[2] = {line_addr(u), rs};
            rocke_inline_asm_opts_t opts = {};
            opts.sideeffect = true;
            opts.sideeffect_set = true;
            rocke_b_inline_asm(b, tmpl.c_str(), "=v,v,s,~{memory}", ops, 2, &i32_t, 1, &opts);
        }
        rocke_b_s_waitcnt(b, 0, -1, -1);
        rocke_b_region_leave(b);
    };

    if(spec->pf == 5 || spec->pf == 6)
    {
        /* unit total - 1 - (p_ix * 512 + tid): lines the compute reads last */
        V t1m = e.subi(total, 1);
        V pa = e.add(e.muli(p_ix, 512), tid);
        V pu = e.sub(t1m, pa);
        V neg = e.lti(pu, 0);
        V z = e.ci(0);
        pu = e.select(neg, z, pu);
        V ops[2] = {line_addr(pu), rs};
        const rocke_type_t* rts[3] = {i32_t, rocke_i64(), rocke_i64()};
        rocke_inline_asm_opts_t opts = {};
        opts.sideeffect = true;
        opts.sideeffect_set = true;
        rocke_op_t* op = rocke_b_inline_asm_multi(
            b,
            "s_memrealtime $1\n s_waitcnt lgkmcnt(0)\n"
            " buffer_load_dword $0, $3, $4, 0 offen\n s_waitcnt vmcnt(0)\n"
            " s_memrealtime $2\n s_waitcnt lgkmcnt(0)",
            "=&v,=&s,=&s,v,s,~{memory}",
            ops,
            2,
            rts,
            3,
            &opts);
        if(op == NULL)
        {
            return;
        }
        V dt = rocke_b_trunc(b, e.sub(op->results[2], op->results[1]), i32_t);
        V slow = rocke_b_cmp_gt(b, dt, e.ci(spec->pf == 5 ? 40 : 70));
        e.if_(slow, [&]() { loads(); });
    }
    else if(NL == 512)
    {
        loads();
    }
    else
    {
        /* waves past NL / 64 skip the loop (wave-uniform condition) */
        V in = e.lti(tid, NL);
        e.if_(in, [&]() { loads(); });
    }
}

} // namespace

void pf_split(rocke_ir_builder_t* b,
              const rocke_fwd_flex_mfma_spec_t* spec,
              const rocke_dconv_params_t* P,
              V G,
              V nch,
              V tid,
              const std::function<void()>& compute)
{
    if(!spec->pf)
    {
        compute();
        return;
    }
    rocke_dwg::Em e{b};
    V blk = rocke_b_block_id_x(b);
    V lt = e.lt(blk, G);
    rocke_if_else_t ie = rocke_b_scf_if_else(b, lt);
    if(ie.then_region == NULL || ie.else_region == NULL)
    {
        return;
    }
    rocke_b_region_enter(b, ie.then_region);
    compute();
    rocke_b_region_leave(b);
    rocke_b_region_enter(b, ie.else_region);
    V p_ix = e.sub(blk, G);
    V pk = e.ci(kPersist);
    V npf = e.sub(pk, G);
    pf_weights(b, spec, P, p_ix, npf, nch, tid);
    rocke_b_region_leave(b);
}

void bar(rocke_ir_builder_t* b, int prio)
{
    rocke_b_s_setprio(b, prio);
    rocke_b_s_barrier_bare(b);
    rocke_b_sched_barrier(b, 0);
}

} // namespace rocke_ffx

/* ============================ the public spec API ============================ */

extern "C" rocke_fwd_flex_mfma_spec_t rocke_fwd_flex_mfma_spec_default(void)
{
    rocke_fwd_flex_mfma_spec_t s;
    memset(&s, 0, sizeof(s));
    s.problem = rocke_direct_conv_problem_default();
    s.bk = 256;
    s.split_c = 1;
    s.bx = 256;
    s.cs = 1;
    s.name = "fwd_flex_mfma";
    s.wave_size = 64;
    return s;
}

extern "C" int rocke_fwd_flex_mfma_kt(const rocke_fwd_flex_mfma_spec_t* s)
{
    if(s->xt8)
    {
        return (int)fdiv(s->bk, 64);
    }
    if(s->bx == 192)
    {
        return (int)fdiv(s->bk, 32);
    }
    const long long wx = fdiv(4, fdiv(s->bx, 128));
    return wx > 0 ? (int)fdiv(s->bk, 16 * wx) : 0;
}

extern "C" int rocke_fwd_flex_mfma_threads_per_block(const rocke_fwd_flex_mfma_spec_t* s)
{
    return kWaves * s->wave_size;
}

extern "C" long long rocke_fwd_flex_mfma_items(const rocke_fwd_flex_mfma_spec_t* s)
{
    const rocke_direct_conv_problem_t* p = &s->problem;
    if(s->bk <= 0 || s->bx <= 0)
    {
        return 0;
    }
    if(s->ds)
    {
        const std::pair<int, int> st = ds_strides(s);
        const long long nxp = (long long)p->N * cdiv_ll(p->H, st.first) * cdiv_ll(p->W, st.second);
        return (long long)ds_order(s).size() * cdiv_ll(nxp, s->bx)
               * cdiv_ll(rocke_direct_conv_problem_total_c(p), s->bk) * s->split_c;
    }
    const long long nx
        = (long long)p->N * rocke_direct_conv_problem_Ho(p) * rocke_direct_conv_problem_Wo(p);
    /* the K tiles of every group follow each other (one group: ceil(K / bk)) */
    const long long tiles = cdiv_ll(nx, s->bx) * (long long)p->groups * cdiv_ll(p->kpg, s->bk);
    return tiles * s->split_c;
}

extern "C" void rocke_fwd_flex_mfma_grid(const rocke_fwd_flex_mfma_spec_t* s, int grid[3])
{
    long long items = rocke_fwd_flex_mfma_items(s);
    if(s->zl)
    {
        /* zl: the light zero units after the items */
        const rocke_direct_conv_problem_t* p = &s->problem;
        const std::pair<int, int> st = ds_strides(s);
        const long long nxp = (long long)p->N * cdiv_ll(p->H, st.first) * cdiv_ll(p->W, st.second);
        items += cdiv_ll(nxp, kZlPx);
    }
    else if(s->pf)
    {
        /* pf: the grid filled to PERSIST blocks (the extra ones prefetch) */
        items = kPersist;
    }
    grid[0] = (int)(items < kPersist ? items : kPersist);
    grid[1] = 1;
    grid[2] = 1;
}

extern "C" long long rocke_fwd_flex_mfma_workspace_bytes(const rocke_fwd_flex_mfma_spec_t* s)
{
    const rocke_direct_conv_problem_t* p = &s->problem;
    if(s->split_c == 1)
    {
        return 0;
    }
    if(s->ds)
    {
        return mul_sat(mul_sat(mul_sat(mul_sat(4LL * s->split_c, p->N), p->H), p->W),
                       rocke_direct_conv_problem_total_c(p));
    }
    return mul_sat(
        mul_sat(mul_sat(mul_sat(4LL * s->split_c, p->N), rocke_direct_conv_problem_Ho(p)),
                rocke_direct_conv_problem_Wo(p)),
        rocke_direct_conv_problem_total_k(p));
}

extern "C" rocke_status_t
    rocke_fwd_flex_mfma_kernel_name(const rocke_fwd_flex_mfma_spec_t* s, char* out, size_t out_cap)
{
    if(s == NULL || out == NULL || out_cap == 0)
    {
        return ROCKE_ERR_VALUE;
    }
    const rocke_direct_conv_problem_t* p = &s->problem;
    char f_buf[48], p_buf[48], s_buf[24], d_buf[48], k_buf[24], sc_buf[24], x_buf[24], zl_buf[24];
    char rb_buf[24], cp_buf[24], pf_buf[24];
    snprintf(f_buf, sizeof f_buf, "f%dx%d", p->KH, p->KW);
    snprintf(p_buf, sizeof p_buf, "p%dx%d", p->PAD, rocke_direct_conv_problem_pad_w(p));
    snprintf(s_buf, sizeof s_buf, "s%d", p->stride);
    snprintf(d_buf, sizeof d_buf, "d%dx%d", p->dil_h, p->dil_w);
    snprintf(k_buf, sizeof k_buf, "k%d", s->bk);
    snprintf(sc_buf, sizeof sc_buf, "sc%d", s->split_c);
    if(s->bx != 256)
    {
        snprintf(x_buf, sizeof x_buf, "x%d", s->bx);
    }
    else
    {
        x_buf[0] = '\0';
    }
    zl_buf[0] = '\0';
    if(s->zl)
    {
        snprintf(zl_buf, sizeof zl_buf, "zl%d", s->zl);
    }
    rb_buf[0] = cp_buf[0] = pf_buf[0] = '\0';
    if(s->rb)
    {
        snprintf(rb_buf, sizeof rb_buf, "rb%d", s->rb);
    }
    if(s->cold_pf)
    {
        snprintf(cp_buf, sizeof cp_buf, "cp%d", s->cold_pf);
    }
    if(s->pf)
    {
        snprintf(pf_buf, sizeof pf_buf, "pf%d", s->pf);
    }
    const char* parts[11]
        = {f_buf, p_buf, s_buf, d_buf, k_buf, sc_buf, x_buf, zl_buf, rb_buf, cp_buf, pf_buf};
    int on[20] = {problem_is_bf16(p) ? 1 : 0,
                  s->xcd ? 1 : 0,
                  s->xcd == 2,
                  s->xcd == 3,
                  s->kmaj,
                  s->c_tail,
                  s->cs == 4,
                  s->cs == 2,
                  s->wt,
                  s->ds,
                  s->h1,
                  s->zf,
                  s->k_tail,
                  s->flat,
                  s->xt8,
                  s->grp,
                  s->sw,
                  s->onchw,
                  s->spx,
                  s->hcw};
    return rocke_kernel_name_join(s->name, parts, 11, kFlagNames, on, 20, out, out_cap, NULL);
}

namespace
{

/* The tail of fwd_flex_mfma_reason: every buffer offset is an i32 over the
 * whole tensor (or workspace slab). Sizes saturate in 64 bits. */
bool limits_reason(const rocke_fwd_flex_mfma_spec_t* s, char* msg, size_t cap)
{
    const rocke_direct_conv_problem_t* p = &s->problem;
    const long long tc = rocke_direct_conv_problem_total_c(p);
    const long long tk = rocke_direct_conv_problem_total_k(p);
    const long long nx
        = mul_sat(mul_sat(p->N, rocke_direct_conv_problem_Ho(p)), rocke_direct_conv_problem_Wo(p));
    const struct
    {
        const char* what;
        long long bytes;
    } tensors[] = {
        {"input", mul_sat(mul_sat(mul_sat(mul_sat(2, p->N), p->H), p->W), tc)},
        {"output", mul_sat(mul_sat(2, nx), tk)},
        {"weights", mul_sat(mul_sat(mul_sat(mul_sat(2, tk), p->KH), p->KW), tc)},
        {"workspace slab", s->split_c > 1 ? mul_sat(mul_sat(4, nx), tk) : 0},
    };
    for(const auto& t : tensors)
    {
        if(t.bytes > kI32Max)
        {
            ROCKE_ERR_SNPRINTF(
                msg, cap, "%s exceeds %lld B, the i32 buffer range", t.what, (long long)kI32Max);
            return true;
        }
    }
    /* the whole workspace's size is an i32 kernarg of the conv and the fold */
    if(rocke_fwd_flex_mfma_workspace_bytes(s) > kI32Max)
    {
        ROCKE_ERR_SNPRINTF(
            msg, cap, "workspace exceeds %lld B, the i32 byte-count kernarg", (long long)kI32Max);
        return true;
    }
    return false;
}

/* fwd_flex_mfma_reason(spec, arch): NULL when valid, else the reason (in
 * `msg` or a literal). */
const char*
    flex_reason(const rocke_fwd_flex_mfma_spec_t* spec0, const char* arch, char* msg, size_t cap)
{
    rocke_fwd_flex_mfma_spec_t sd = *spec0;
    const rocke_fwd_flex_mfma_spec_t* spec = &sd;
    const bool was_ds = spec0->ds;
    if(spec0->rb < 0 || spec0->rb > 3)
    {
        return "rb: 0..3";
    }
    if((spec0->rb & 2) && spec0->cs != 1)
    {
        return "rb 2: cs 1 only";
    }
    /* the stage-count knobs first: the ds LDS sum below already reads
     * cold_pf (2 + cold_pf, out of range for an unchecked C caller's int) */
    if(spec0->cold_pf != 0 && spec0->cold_pf != 1 && spec0->cold_pf != 2)
    {
        return "cold_pf: 0, 1 or 2";
    }
    if(spec0->cold_pf == 2 && !was_ds)
    {
        return "cold_pf 2: ds only";
    }
    if(spec0->pf < 0 || spec0->pf > 6)
    {
        return kPfRule;
    }
    if(spec0->zf && !spec0->ds)
    {
        /* (checked here: the ds branch below goes on with ds off and zf kept) */
        return "zf: needs ds";
    }
    if(spec0->zl && !spec0->zf)
    {
        /* (zl, negative or not, adds light zero units only for a zf spec) */
        return "zl: needs zf";
    }
    if(spec0->ds)
    {
        if(spec0->cs == 4)
        {
            return "ds: no cs 4 (its kernel has no dgrad phases)";
        }
        const rocke_direct_conv_problem_t* p = &spec0->problem;
        const bool dilated = p->dil_h != 1 || p->dil_w != 1;
        if(p->stride < 2 || dilated || p->groups != 1 || p->pad_w < -1)
        {
            return "ds: a dense strided dgrad without dilation";
        }
        if(spec0->h1 && (p->H != 1 || p->KH != 1 || p->PAD != 0))
        {
            return "h1: one dX row, a 1 x S filter and no row padding";
        }
        const auto ph = ds_phases(spec0);
        if(spec0->zf)
        {
            if(spec0->split_c != 1 || spec0->h1 || !spec0->wt)
            {
                return "zf: split_c 1 and wt only, no h1";
            }
            if(ds_order(spec0).size() != 1 || (int)ds_zero_deltas(spec0).size() + kZfBits > 31)
            {
                return "zf: one output phase with taps, the others none";
            }
            if(spec0->zl && (spec0->zl < 0 || spec0->cs != 1 || spec0->xcd != 0 || spec0->k_tail))
            {
                return "zl: zf with cs 1, no xcd / k_tail";
            }
            if(mul_sat(mul_sat(p->N, p->H), p->W) >= (1LL << kZfBits))
            {
                ROCKE_ERR_SNPRINTF(msg, cap, "zf: dX pixels exceed 2^%d", kZfBits);
                return msg;
            }
            for(const auto* ax : {&ph.first, &ph.second})
            {
                for(const Phase& f : *ax)
                {
                    if(f.t > 0 && f.pa < -64)
                    {
                        return "ds: an input offset out of range";
                    }
                }
            }
        }
        else
        {
            for(const auto* ax : {&ph.first, &ph.second})
            {
                for(const Phase& f : *ax)
                {
                    if(f.t < 1 || f.pa < -64)
                    {
                        return "ds: an output phase without taps";
                    }
                }
            }
        }
        if(rocke_direct_conv_problem_Ho(p) < 1 || rocke_direct_conv_problem_Wo(p) < 1)
        {
            return "empty dY";
        }
        if(rocke_direct_conv_problem_Wo(p) >= kDivMax)
        {
            return "Wo must be below 2^24 (a runtime divisor, see _Div)";
        }
        const long long tc = rocke_direct_conv_problem_total_c(p);
        const long long tk = rocke_direct_conv_problem_total_k(p);
        if(mul_sat(mul_sat(mul_sat(mul_sat(2, p->N), p->H), p->W), tc) > kI32Max)
        {
            ROCKE_ERR_SNPRINTF(
                msg, cap, "dX exceeds %lld B, the i32 buffer range", (long long)kI32Max);
            return msg;
        }
        if(mul_sat(mul_sat(mul_sat(mul_sat(2, tk), p->KH), p->KW), tc) > kI32Max)
        {
            ROCKE_ERR_SNPRINTF(
                msg, cap, "weights exceed %lld B, the i32 buffer range", (long long)kI32Max);
            return msg;
        }
        if(rocke_fwd_flex_mfma_workspace_bytes(spec0) > kI32Max)
        {
            ROCKE_ERR_SNPRINTF(msg,
                               cap,
                               "workspace exceeds %lld B, the i32 byte-count kernarg",
                               (long long)kI32Max);
            return msg;
        }
        const std::pair<int, int> tg = tap_grid(spec0);
        if((long long)tg.first * tg.second > 32)
        {
            return "ds: more than 32 taps in a phase";
        }
        const long long lds
            = (2LL + spec0->cold_pf) * ((long long)spec0->bx * kCK + w_elems(spec0)) * 2
              + tab_bytes(spec0) + (3LL + spec0->cold_pf) * spec0->bx * 4;
        const rocke_arch_target_t* t = rocke_arch_target_from_gfx(arch);
        if(t == NULL)
        {
            ROCKE_ERR_SNPRINTF(msg, cap, "unknown arch %s", arch);
            return msg;
        }
        if(!rocke_arch_fits_lds(t, (long)lds))
        {
            ROCKE_ERR_SNPRINTF(msg, cap, "LDS %lld B too large", lds);
            return msg;
        }
        /* the forward over dY the kernel runs (taps checked above) */
        rocke_direct_conv_problem_t q = rocke_direct_conv_problem_default();
        q.N = p->N;
        q.H = rocke_direct_conv_problem_Ho(p);
        q.W = rocke_direct_conv_problem_Wo(p);
        q.groups = 1;
        q.cpg = p->kpg;
        q.kpg = p->cpg;
        q.KH = 1;
        q.KW = 1;
        q.PAD = 0;
        q.stride = 1;
        q.dtype = p->dtype;
        sd.problem = q;
        sd.ds = false;
    }
    const rocke_direct_conv_problem_t* p = &spec->problem;
    const rocke_arch_target_t* target = rocke_arch_target_from_gfx(arch);
    if(target == NULL)
    {
        ROCKE_ERR_SNPRINTF(msg, cap, "unknown arch %s", arch);
        return msg;
    }
    if(!problem_dtype_ok(p))
    {
        return "fp16/bf16 only";
    }
    if(rocke_direct_lds_dma_mfma_caps_reason(
           target, arch, "fwd_flex_mfma", spec->wave_size, false, problem_is_bf16(p), msg, cap))
    {
        return msg;
    }
    if((spec->bx != 128 && spec->bx != 192 && spec->bx != 256)
       || (spec->bx == 128 && spec->bk == 64))
    {
        return "bx must be 256, 192, or 128 with bk 128 / 256";
    }
    if(spec->bx == 192
       && (spec->cs != 1 || (spec->bk != 128 && spec->bk != 256) || was_ds || spec->grp
           || spec->zl))
    {
        return "bx 192: cs 1 and bk 128 / 256 only, no ds, grp or zl";
    }
    if(spec->cs != 1 && spec->cs != 2 && spec->cs != 4)
    {
        return "cs must be 1, 2 or 4";
    }
    const long long tc = rocke_direct_conv_problem_total_c(p);
    const long long tk = rocke_direct_conv_problem_total_k(p);
    if(spec->cs == 2)
    {
        if(spec->bx != 128 || spec->bk != 256 || spec->c_tail || was_ds || spec->flat)
        {
            return "cs 2: bx 128 and bk 256 only, no c_tail, ds or flat";
        }
        if(fmod_((long long)p->KH * p->KW, 3))
        {
            return "cs 2: the tap count must be a multiple of 3 (a tap's stage is fixed)";
        }
        if(fmod_(tc, kCK))
        {
            ROCKE_ERR_SNPRINTF(msg, cap, "cs 2: C must be a multiple of %d", kCK);
            return msg;
        }
    }
    if(spec->cs == 4)
    {
        if(spec->bx != 128 || spec->bk != 128 || spec->c_tail)
        {
            return "cs 4: bx 128 and bk 128 only, no c_tail";
        }
        if(fmod_(tc, kCK) || tc < 2LL * kCK * spec->split_c)
        {
            ROCKE_ERR_SNPRINTF(
                msg,
                cap,
                "cs 4: C must be a multiple of %d and >= %lld (two chunks per piece)",
                kCK,
                2LL * kCK * spec->split_c);
            return msg;
        }
    }
    if(spec->wt
       && ((spec->bk != 128 && spec->bk != 192 && spec->bk != 256)
           || (spec->c_tail && spec->cs == 4)))
    {
        return "wt: bk 128 / 192 / 256 only, no c_tail with cs 4";
    }
    {
        const long long stage
            = ((long long)spec->bx * kCK + w_elems(spec)) * 2 * (spec->cs == 4 ? 2 : 1);
        const long long lds = (spec->cs == 2 ? 3 : 2 + spec->cold_pf) * stage + tab_bytes(spec);
        if(!rocke_arch_fits_lds(target, (long)lds))
        {
            ROCKE_ERR_SNPRINTF(msg, cap, "LDS %lld B > %d", lds, (int)target->lds_capacity_bytes);
            return msg;
        }
    }
    if(rocke_direct_problem_dims_reason(p, msg, cap))
    {
        return msg;
    }
    if(spec->xcd < 0 || spec->xcd > 3)
    {
        return "xcd: off, on, 2 (contiguous XCD runs) or 3 (no rotation)";
    }
    if((spec->xcd == 2 || spec->xcd == 3) && (!spec->sw || was_ds || spec->zl || spec->cs != 1))
    {
        return "xcd 2 / 3: sw, cs 1, no ds / zl";
    }
    /* kmaj under ds is allowed on purpose: the K-major tile list restarts the
     * falling-tap phase order at every K tile, so the ds slot reversal no
     * longer pairs one round's long tiles with the next round's short ones;
     * kmaj trades that pairing for its weight-stationary L2 walk. */
    if(spec->kmaj && (!spec->xcd || spec->grp))
    {
        return "kmaj: needs xcd, no grp";
    }
    if(spec->onchw && (spec->cs == 4 || spec->split_c != 1 || was_ds || spec->grp || spec->k_tail))
    {
        return "onchw: cs 1 / 2 and split_c 1, no ds, grp or k_tail";
    }
    if(spec->sw && (spec->cs != 1 || was_ds || spec->flat || (long long)p->KH * p->KW < 3))
    {
        return "sw: cs 1 only, no ds or flat, at least 3 taps";
    }
    if(spec->cold_pf && was_ds)
    {
        /* the ds cursor walk (the pixel tables by item: LA + 2 buffers) */
        if(!spec->wt || spec->cs != 1 || spec->zf || spec->h1)
        {
            return "cold_pf with ds: wt, cs 1, no zf / h1";
        }
        if((spec->bk != 128 && spec->bk != 256) || (spec->bk == 256 && spec->bx != 128))
        {
            return "cold_pf with ds: bk 128, or bk 256 with bx 128";
        }
    }
    else if(spec->cold_pf && (!spec->sw || spec->grp || spec->bk != 128))
    {
        /* (bk 128: three stages fit; wt keeps its weight stages below 64 KiB) */
        return "cold_pf: sw with bk 128 only, no grp";
    }
    if(spec->spx && (spec->split_c < 2 || spec->cs != 1 || was_ds || spec->grp || spec->xcd))
    {
        return "spx: split_c > 1, cs 1, no ds, grp or xcd";
    }
    if(spec->hcw && spec->cs != 2)
    {
        /* (cs 2 already needs a tap count that is a multiple of 3) */
        return "hcw: cs 2 only";
    }
    if(spec->pf
       && (was_ds || (spec->cs == 1 && (spec->flat || spec->grp || spec->zl || spec->spx))))
    {
        return kPfRule;
    }
    if(spec->grp)
    {
        if(p->groups < 2)
        {
            return "grp: grouped problems only";
        }
        if(was_ds || spec->flat || spec->k_tail || spec->xt8 || spec->cs != 1 || spec->split_c != 1)
        {
            return "grp: cs 1 and split_c 1, no ds, flat, k_tail or xt8";
        }
    }
    else if(p->groups != 1)
    {
        return "groups must be 1";
    }
    /* the reduction / output channels of one group (all of them when dense) */
    const long long CC = spec->grp ? p->cpg : tc;
    const long long KK = spec->grp ? p->kpg : tk;
    if(p->stride < 1 || p->dil_h < 1 || p->dil_w < 1)
    {
        ROCKE_ERR_SNPRINTF(msg,
                           cap,
                           "stride and dilation must be >= 1 (got s%d d%dx%d)",
                           p->stride,
                           p->dil_h,
                           p->dil_w);
        return msg;
    }
    if(rocke_direct_conv_pad_w_reason(p, "", msg, cap))
    {
        return msg;
    }
    if(spec->bk != 64 && spec->bk != 128 && spec->bk != 192 && spec->bk != 256)
    {
        return "bk must be 64, 128, 192 or 256";
    }
    if(spec->bk == 192 && spec->bx != 256)
    {
        return "bk 192 needs bx 256";
    }
    if(spec->xt8
       && ((spec->bx != 192 && spec->bx != 256) || (spec->bk != 128 && spec->bk != 256)
           || spec->cs != 1))
    {
        return "xt8: bx 256 / 192, bk 128 / 256, cs 1 only";
    }
    if(spec->flat)
    {
        if(spec->c_tail || spec->wt || was_ds || spec->cs != 1)
        {
            return "flat: no c_tail, wt, ds or cs";
        }
        if(tc % 8 || tc % kCK == 0)
        {
            ROCKE_ERR_SNPRINTF(
                msg, cap, "flat: C %lld must be a multiple of 8 and not of %d", tc, kCK);
            return msg;
        }
        if(spec->split_c > cdiv_ll(mul_sat(mul_sat(p->KH, p->KW), tc), kCK))
        {
            return "flat: split_c exceeds the reduction chunks";
        }
    }
    else if(spec->c_tail)
    {
        if(CC % 8 || CC % kCK == 0)
        {
            ROCKE_ERR_SNPRINTF(
                msg, cap, "c_tail: C %lld must be a multiple of 8 and not of %d", CC, kCK);
            return msg;
        }
    }
    else if(CC % kCK)
    {
        ROCKE_ERR_SNPRINTF(msg, cap, "C %lld must be a multiple of %d", CC, kCK);
        return msg;
    }
    if(spec->k_tail)
    {
        if(KK % 8 == 0)
        {
            ROCKE_ERR_SNPRINTF(msg, cap, "k_tail: K %lld must not be a multiple of 8", KK);
            return msg;
        }
        if(spec->cs != 1 || spec->wt || was_ds)
        {
            return "k_tail: no cs, wt or ds";
        }
    }
    else if(KK % 8)
    {
        ROCKE_ERR_SNPRINTF(msg, cap, "K %lld must be a multiple of 8 (16-byte output writes)", KK);
        return msg;
    }
    if(spec->split_c < 1 || (!spec->flat && spec->split_c > cdiv_ll(CC, kCK)))
    {
        ROCKE_ERR_SNPRINTF(msg, cap, "split_c %d must be in [1, C / %d]", spec->split_c, kCK);
        return msg;
    }
    if((long long)p->KH * p->KW > 32)
    {
        return "more than 32 taps (the DMA offset table's LDS)";
    }
    if(rocke_direct_conv_problem_Ho(p) < 1 || rocke_direct_conv_problem_Wo(p) < 1)
    {
        return "empty output";
    }
    if((long long)rocke_direct_conv_problem_Ho(p) * rocke_direct_conv_problem_Wo(p) >= kDivMax)
    {
        return "Ho * Wo must be below 2^24 (a runtime divisor, see _Div)";
    }
    if(limits_reason(spec, msg, cap))
    {
        return msg;
    }
    return NULL;
}

} // namespace

extern "C" bool rocke_fwd_flex_mfma_is_valid_spec(const rocke_fwd_flex_mfma_spec_t* s,
                                                  const char* arch,
                                                  char* reason,
                                                  size_t reason_cap)
{
    char msg[ROCKE_ERR_MSG_CAP];
    if(s == NULL)
    {
        rocke_spec_set_reason(reason, reason_cap, "null spec");
        return false;
    }
    const char* why = flex_reason(s, arch ? arch : "gfx950", msg, sizeof msg);
    if(why != NULL)
    {
        rocke_spec_set_reason(reason, reason_cap, why);
        return false;
    }
    rocke_spec_set_reason(reason, reason_cap, "ok");
    return true;
}

/* =============================== the main kernel =============================== */

namespace
{

using Dict = std::map<std::string, V>;

/* A pipeline stage: static (v NULL: stage i) or a scalar parity (sw). */
struct St
{
    int i;
    V v;
};

/* One DMA of dma_prep: operand ('x' input, 'w' weights, '4' the weights of
 * wave + 4), instruction, resource, voffset, soffset. */
struct Op
{
    char kind;
    int i;
    V rsrc, voff, soff;
};

rocke_kernel_def_t*
    build_main(rocke_ir_builder_t* b, const rocke_fwd_flex_mfma_spec_t* spec, const char* arch)
{
    Em e{b};
    const rocke_direct_conv_problem_t& p = spec->problem;
    const bool bf16 = problem_is_bf16(&p);
    const rocke_type_t* io_type = bf16 ? rocke_bf16() : rocke_f16();
    const rocke_type_t* i32_t = rocke_i32();
    const int BK = spec->bk, KT = rocke_fwd_flex_mfma_kt(spec), SP = spec->split_c;
    const int BX = spec->bx;
    /* 16-pixel MFMA tiles per wave (bx 192: 3, with xt8 6) */
    const int XT = BX == 192 ? (spec->xt8 ? 6 : 3) : (spec->xt8 ? 8 : kXT);
    const int WKN = BK / (KT * 16); /* waves of a group along K */
    const int NXI = BX / 64; /* DMA instructions per wave per step */
    const int NXT = NXI == 3 ? 4 : NXI; /* offset-table entries per lane (bx 192: padded) */
    int NWI = BK / 64;
    const int R = p.KH, S = p.KW;
    const int SH = p.stride, PH = p.PAD, PW = rocke_direct_conv_problem_pad_w(&p);
    const int DH = p.dil_h, DW = p.dil_w;
    const int IN_E = BX * kCK; /* elements per stage */
    const int W_E = (int)w_elems(spec);
    const bool WT = spec->wt;
    const bool SW = spec->sw; /* positions-inner sweep */
    const int NT = R * S; /* sw: the taps of a chunk */
    const bool CP = spec->cold_pf != 0; /* three stages, DMA look-ahead of two steps (sw) */
    const int NST = 2 + spec->cold_pf; /* LDS stages (cold_pf 2: ds only, four stages) */
    const int LA = NST - 1; /* cold_pf: DMA look-ahead in steps */
    /* the stage as a scalar (one allocation per operand): sw, or the ds cursor
     * walk with cold_pf (the stage of step j is j mod NST) */
    const bool DYN = SW || CP;
    const int NOP = CP && spec->ds ? LA + 2 : 3; /* ds: pixel-table buffers by item */
    const bool RB_LB = (spec->rb & 2) != 0; /* lane bases formed at each use */
    int HK = 0;
    if(WT)
    {
        /* wt: NH halves of HK outputs, each [64 reduction rows][128] */
        HK = wt_half(spec);
        NWI = 2 * (BK / HK);
    }
    const bool DS = spec->ds;
    const bool GRP = spec->grp;
    const bool FLAT = spec->flat;

    rocke_dconv_params_t P;
    if(!emit_prologue(b, spec, io_type, DS ? "dgrad" : "fwd", &P))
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
    const std::pair<int, int> tg = tap_grid(spec);
    const int TR = tg.first, TS = tg.second;
    int SDH = 1, SDW = 1;
    std::vector<Phase> PHS_H, PHS_W;
    std::vector<std::pair<int, int>> PORD;
    if(DS)
    {
        /* the forward over dY: input dY [N, Ho, Wo, K], output dX [N, H, W, C] */
        std::swap(p_Hi, p_Ho);
        std::swap(p_Wi, p_Wo);
        std::swap(C, K);
        const std::pair<int, int> st = ds_strides(spec);
        SDH = st.first;
        SDW = st.second;
        const auto ph = ds_phases(spec);
        PHS_H = ph.first;
        PHS_W = ph.second;
        PORD = ds_order(spec);
    }
    /* input / output pixel strides (the totals); grp: C, K become one group's */
    V XS = C, YS = K;
    V NG = NULL;
    if(GRP)
    {
        NG = P.p_groups;
        C = e.div(C, NG);
        K = e.div(K, NG);
    }

    V tid = rocke_b_thread_id_x(b);
    V lane = e.modi(tid, kWave);
    V wave = rocke_b_readfirstlane(b, e.divi(tid, kWave));
    V g = e.divi(wave, 4);
    V wq = e.modi(wave, 4);
    V wk = e.modi(wq, WKN);
    V wx = e.divi(wq, WKN);

    /* Lane-derived addressing is recomputed where it is used instead of being
     * hoisted into long-lived VGPRs. */
    auto opaque_lane = [&]() { return opaque(b, lane, false); };

    V Hq = NULL, Wq = NULL, hwq = NULL, NXP = NULL, TPP = NULL, hw = NULL;
    V nxt, NX;
    if(DS)
    {
        /* phase-major pixels: phase (a, b) holds dX[n, SDH i + a, SDW j + b]
         * for i < Hq, j < Wq, padded to TPP whole tiles */
        Hq = e.cdivi(p_Ho, SDH);
        Wq = e.cdivi(p_Wo, SDW);
        hwq = e.mul(Hq, Wq);
        NXP = e.mul(p_N, hwq);
        TPP = e.cdivi(NXP, BX);
        nxt = e.muli(TPP, (int64_t)PORD.size());
        NX = e.mul(p_N, e.mul(p_Ho, p_Wo)); /* dX pixels (split-C slab rows) */
    }
    else
    {
        hw = e.mul(p_Ho, p_Wo);
        NX = e.mul(p_N, hw);
        nxt = e.cdivi(NX, BX);
    }

    auto phase_sel = [&](V idx, const std::vector<int>& vals) {
        V out = e.ci(vals[0]);
        for(size_t i = 1; i < vals.size(); ++i)
        {
            V is = e.eqi(idx, (int64_t)i);
            V v = e.ci(vals[i]);
            out = e.select(is, v, out);
        }
        return out;
    };
    std::vector<int> pord_a, pord_b, ph_t, ph_pa, ph_f, pw_t, pw_pa, pw_f;
    for(const auto& ac : PORD)
    {
        pord_a.push_back(ac.first);
        pord_b.push_back(ac.second);
    }
    for(const Phase& f : PHS_H)
    {
        ph_t.push_back(f.t);
        ph_pa.push_back(f.pa);
        ph_f.push_back(f.f0);
    }
    for(const Phase& f : PHS_W)
    {
        pw_t.push_back(f.t);
        pw_pa.push_back(f.pa);
        pw_f.push_back(f.f0);
    }
    /* Phase row a and column b of the ph-th phase in PORD. */
    auto phase_ab = [&](V ph, V* pa, V* pb) {
        *pa = phase_sel(ph, pord_a);
        *pb = phase_sel(ph, pord_b);
    };

    V nkt = e.cdivi(K, BK);
    V nktg = NULL;
    if(GRP)
    {
        /* grp: K tile = group * (K tiles per group) + tile */
        nktg = nkt;
        nkt = e.mul(nktg, NG);
    }
    const bool SPX = spec->spx;
    V TT = e.mul(nxt, nkt); /* tiles */
    V TI = e.muli(TT, SP);
    V G = e.smini(TI, kPersist);
    std::vector<V> dl;
    if(!DS)
    {
        dl.push_back(hw);
    }
    dl.push_back(p_Wo);
    dl.push_back(nkt);
    dl.push_back(G);
    if(SPX)
    {
        dl.push_back(TT);
        dl.push_back(nxt);
    }
    if(FLAT)
    {
        dl.push_back(e.divi(C, 8));
    }
    if(GRP)
    {
        dl.push_back(nktg);
    }
    /* ds with cold_pf: the phase-pixel divisions (by TPP, Hq Wq, Wq) by magic
     * numbers formed once, in the same sequence */
    const bool QD = DS && CP;
    if(QD)
    {
        dl.push_back(TPP);
        dl.push_back(hwq);
        dl.push_back(Wq);
    }
    std::vector<Div> fd = divs(b, lane, dl);
    size_t fdi = 0;
    Div f_hw, f_cg, f_nktg, f_tt, f_nxt;
    if(!DS)
    {
        f_hw = fd[fdi++];
    }
    const Div f_wo = fd[fdi++];
    const Div f_nkt = fd[fdi++];
    const Div f_g = fd[fdi++];
    if(SPX)
    {
        f_tt = fd[fdi++];
        f_nxt = fd[fdi++];
    }
    if(FLAT)
    {
        f_cg = fd[fdi++];
    }
    if(GRP)
    {
        f_nktg = fd[fdi++];
    }
    Div fq[3];
    if(QD)
    {
        for(int k = 0; k < 3; ++k)
        {
            fq[k] = fd[fdi++];
        }
    }
    /* qdiv(a, k): a over TPP, Hq Wq or Wq (k 0, 1, 2); ds with cold_pf by the
     * magic numbers */
    auto qdiv = [&](V a, int k) {
        if(QD)
        {
            return fq[k].div(b, a);
        }
        V d = k == 0 ? TPP : (k == 1 ? hwq : Wq);
        return e.div(a, d);
    };

    /* grp: (group, its K tile) of the item's K tile. */
    auto grp_tk = [&](V tk, V* gi, V* tko) {
        *gi = f_nktg.div(b, tk);
        *tko = e.sub(tk, e.mul(*gi, nktg));
    };
    V CG = NULL, RSG = NULL, nch;
    if(FLAT)
    {
        CG = e.divi(C, 8); /* granules per tap */
        RSG = e.mul(e.ci((int64_t)R * S), CG); /* granules of a reduction row */
        nch = e.divi(e.addi(RSG, 7), 8);
    }
    else if(spec->c_tail)
    {
        nch = e.cdivi(C, kCK);
    }
    else
    {
        nch = e.divi(C, kCK);
    }
    V RSC = e.mul(e.ci((int64_t)R * S), C);
    V RSK = e.mul(e.ci((int64_t)R * S), K); /* wt: a reduction row of the KRSC filter */
    V blk = rocke_b_block_id_x(b);
    const bool XR = spec->xcd == 2;
    /* xcd 3: the xcd walk without the per-round rotation */
    const int rot = spec->xcd == 3 ? 0 : kRot;
    V run0 = NULL, wpx = NULL, rounds = NULL;
    if(XR)
    {
        /* xcd 2: XCD x (block % 8) owns the contiguous run of tiles
         * [x q + min(x, r), + q + (x < r)) of TI = 8 q + r and its block w
         * (block / 8) takes run[w + i G / 8] in round i, so a round's tiles of
         * one XCD neighbour its previous round's and every XCD gets the same
         * share of the last round (G % 8 != 0: one round, dealt order) */
        V is8 = e.eq(e.modi(G, 8), c0);
        V x8 = e.select(is8, e.modi(blk, 8), c0);
        V w8 = e.select(is8, e.divi(blk, 8), blk);
        wpx = e.select(is8, e.divi(G, 8), G);
        V q8 = e.select(is8, e.divi(TI, 8), TI);
        V k8 = e.ci(8);
        V r8 = e.sub(TI, e.mul(q8, e.select(is8, k8, c1)));
        V xq = e.mul(x8, q8);
        run0 = e.add(e.add(xq, e.smin(x8, r8)), w8);
        V rlen = e.add(q8, e.select(e.lt(x8, r8), c1, c0));
        V rw = e.sub(rlen, w8);
        rounds = e.div(e.add(rw, e.sub(wpx, c1)), wpx);
    }
    else if(spec->xcd)
    {
        /* 8 XCDs; only when G is a multiple of 8 (else keep the dealt order) */
        V g8 = e.divi(G, 8);
        V xa = e.mul(e.modi(blk, 8), g8);
        V xr = e.add(xa, e.divi(blk, 8));
        V m8 = e.eq(e.modi(G, 8), c0);
        blk = e.select(m8, xr, blk);
    }
    V blk_raw = blk;
    if(SPX)
    {
        /* XCD x = b % 8 takes the contiguous slots [x (G / 8) + min(x, G % 8),
         * + its block count): a bijection of [0, G) for any G */
        V x8 = e.land(blk, e.ci(7));
        V g8 = rocke_b_lshr(b, G, e.ci(3));
        V xa = e.mul(x8, g8);
        V gm = e.land(G, e.ci(7));
        V xs = e.smin(x8, gm);
        V xb = e.add(xa, xs);
        V bh = rocke_b_lshr(b, blk, e.ci(3));
        blk = e.add(xb, bh);
    }
    /* the rounds from the grid size's magic (no signed division) */
    V full = f_g.div(b, TI);
    V part = e.sub(TI, e.mul(full, G));
    /* ds: a block takes slot b in even rounds and G - 1 - b in odd ones */
    auto slot = [&](V i) {
        V odd = e.eq(e.mod(i, c2), c1);
        V mir = e.sub(e.sub(G, c1), blk);
        return e.select(odd, mir, blk);
    };
    if(!XR)
    {
        V last_ok;
        if(DS)
        {
            last_ok = e.lt(slot(full), part);
        }
        else if(SPX)
        {
            last_ok = e.lt(blk_raw, part);
        }
        else
        {
            V r = e.add(blk, e.muli(full, rot));
            last_ok = e.lt(f_g.mod(b, r), part);
        }
        rounds = e.add(full, e.select(last_ok, c1, c0));
    }

    auto tile_of = [&](V i) {
        if(DS)
        {
            V m = e.mul(i, G);
            return e.add(m, slot(i));
        }
        if(XR)
        {
            return e.add(run0, e.mul(i, wpx));
        }
        if(SPX)
        {
            /* u = i G + slot (no rotation), piece-major then K-tile-major:
             * u = (piece * nkt + tk) * nxt + tx -> the item (tx * nkt + tk) *
             * SP + piece (u past the last item stays past it) */
            V ig = e.mul(i, G);
            V last = e.eq(i, full);
            V sl = e.select(last, blk_raw, blk);
            V u = e.add(ig, sl);
            V pcx = f_tt.div(b, u);
            V tl = e.sub(u, e.mul(pcx, TT));
            V tkx = f_nxt.div(b, tl);
            V txx = e.sub(tl, e.mul(tkx, nxt));
            V ta = e.mul(txx, nkt);
            V tb = e.add(ta, tkx);
            V tc = e.muli(tb, SP);
            V t = e.add(tc, pcx);
            V live = e.lt(u, TI);
            return e.select(live, t, u);
        }
        V m = e.mul(i, G);
        V r = e.add(blk, e.muli(i, rot));
        return e.add(m, f_g.mod(b, r));
    };

    /* ---- item -> (tile, piece, valid tap ranges) ---- */
    auto item_info = [&](V t) {
        Dict in;
        V tl = e.divi(t, SP);
        V pc = e.modi(t, SP);
        V tx, tk;
        if(spec->kmaj)
        {
            tk = e.div(tl, nxt);
            tx = e.sub(tl, e.mul(tk, nxt));
        }
        else
        {
            tx = f_nkt.div(b, tl);
            tk = e.sub(tl, e.mul(tx, nkt));
        }
        in["pc"] = pc;
        in["tx"] = tx;
        in["tk"] = tk;
        if(DS)
        {
            V ph = qdiv(tx, 0);
            V pa, pb;
            phase_ab(ph, &pa, &pb);
            V fa = e.muli(phase_sel(pa, ph_f), S);
            in["fb"] = e.add(fa, phase_sel(pb, pw_f));
            in["r0"] = c0;
            in["s0"] = c0;
            in["ch0"] = e.divi(e.mul(pc, nch), SP);
            in["ch1"] = e.divi(e.mul(e.add(pc, c1), nch), SP);
            in["r1"] = phase_sel(pa, ph_t);
            in["s1"] = phase_sel(pb, pw_t);
            return in;
        }
        if(SW)
        {
            /* every tap runs (padding taps load zeros) */
            in["r0"] = c0;
            in["r1"] = e.ci(R);
            in["s0"] = c0;
            in["s1"] = e.ci(S);
            in["ch0"] = e.divi(e.mul(pc, nch), SP);
            in["ch1"] = e.divi(e.mul(e.add(pc, c1), nch), SP);
            if(GRP)
            {
                grp_tk(tk, &in["gi"], &in["tk"]);
            }
            return in;
        }
        V x0 = e.muli(tx, BX);
        V x1 = e.sub(e.smin(e.addi(x0, BX), NX), c1);
        V n0 = f_hw.div(b, x0);
        V n1 = f_hw.div(b, x1);
        V same = e.eq(n0, n1);
        V q0 = e.sub(x0, e.mul(n0, hw));
        V q1 = e.sub(x1, e.mul(n0, hw));
        V ho0 = e.select(same, f_wo.div(b, q0), c0);
        V ho1_in = f_wo.div(b, q1);
        V ho1 = e.select(same, ho1_in, e.sub(p_Ho, c1));
        V row = e.land(same, e.eq(ho0, ho1));
        V wo0 = e.select(row, e.sub(q0, e.mul(ho0, p_Wo)), c0);
        V wo1_in = e.sub(q1, e.mul(ho1, p_Wo));
        V wo1 = e.select(row, wo1_in, e.sub(p_Wo, c1));
        /* valid taps are an interval: a prefix of the rows reads only the top
         * padding (lo < 0 at the tile's last row) and a suffix only the bottom */
        V lo_h = e.subi(e.muli(ho1, SH), PH);
        V hi_h = e.subi(e.muli(ho0, SH), PH);
        V lo_w = e.subi(e.muli(wo1, SH), PW);
        V hi_w = e.subi(e.muli(wo0, SH), PW);
        /* the counts in closed form: #{r < n: lo + r d < 0} =
         * min(ceil(max(-lo, 0) / d), n), #{r < n: hi + r d < E} =
         * min(ceil(max(E - hi, 0) / d), n) */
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
        if(FLAT)
        {
            /* one cursor tap; the chunks walk the whole reduction */
            r0 = c0;
            r1 = c1;
            s0 = c0;
            s1 = c1;
        }
        /* a tile reading only padding still runs one (zero) step */
        V er = e.ge(r0, r1);
        V empty = e.lor(er, e.ge(s0, s1));
        in["r0"] = e.select(empty, c0, r0);
        in["r1"] = e.select(empty, c1, r1);
        in["s0"] = e.select(empty, c0, s0);
        in["s1"] = e.select(empty, c1, s1);
        in["ch0"] = e.divi(e.mul(pc, nch), SP);
        in["ch1"] = e.divi(e.mul(e.add(pc, c1), nch), SP);
        if(GRP)
        {
            grp_tk(tk, &in["gi"], &in["tk"]);
        }
        return in;
    };

    /* ---- DMA cursor ---- */
    std::vector<std::string> names;
    if(SW)
    {
        names = {"i", "t", "ch", "ch1"};
    }
    else
    {
        names = {"i", "t", "ch", "ch1", "r", "s", "r0", "r1", "s0", "s1"};
    }
    if(DS)
    {
        names.push_back("fb");
    }
    if(WT)
    {
        names.push_back("wk0");
    }
    names.push_back("wo");
    if(WT && NWI >= 4)
    {
        names.push_back("wo1");
    }
    const int NN = (int)names.size();
    auto pack = [&](const Dict& d) {
        std::vector<V> out;
        for(const std::string& k : names)
        {
            auto it = d.find(k);
            out.push_back(it == d.end() ? NULL : it->second);
        }
        return out;
    };
    auto unpack = [&](const std::vector<V>& v, size_t off) {
        Dict d;
        for(int k = 0; k < NN; ++k)
        {
            d[names[k]] = off + k < v.size() ? v[off + k] : NULL;
        }
        return d;
    };

    /* Input DMA offsets: a per-wave LDS table [tap][wave][pixel of 8][instr]
     * built at each tile change (byte offset of the tap's input fibre, or the
     * zero-fill offset). A wave reads only its own rows. */
    const int RSP = tab_taps(spec);
    /* wt: the weight stages first, at LDS offsets below 64 KiB */
    V w_s_wt[2] = {NULL, NULL};
    if(WT && DYN)
    {
        /* sw: every stage in one allocation (the stage is a scalar offset) */
        w_s_wt[0] = w_s_wt[1] = e.smem_alloc_1d(rocke_i8(), NST * W_E * 2, "flex_w");
    }
    else if(WT)
    {
        for(int i = 0; i < 2; ++i)
        {
            std::string h = "flex_w" + std::to_string(i);
            w_s_wt[i] = e.smem_alloc_1d(rocke_i8(), W_E * 2, h.c_str());
        }
    }
    const bool TB2 = tab_db(spec, arch);
    const int TABN = RSP * 64 * NXT; /* elements of one table buffer */
    V tab_s = e.smem_alloc_1d(i32_t, (TB2 ? 2 : 1) * TABN, "flex_tab");
    /* T1_DB: the group of the code being built and its round (set by run) */
    bool t_g1 = false;
    V t_rnd = NULL;
    V opix_s = NULL;
    if(DS)
    {
        /* ds: the dX pixel (or -1) of each tile pixel, formed with the offset
         * table and read by the epilogue; 3 buffers by item (cold_pf: LA + 2,
         * the cursor runs LA steps ahead) */
        opix_s = e.smem_alloc_1d(i32_t, NOP * BX, "flex_opix");
    }

    auto tab_index = [&](V tap, V l8, V wv, V buf) {
        V t8 = e.add(e.muli(tap, 8), wv);
        V en = e.muli(e.add(e.muli(t8, 8), l8), NXT);
        return buf == NULL ? en : e.add(en, e.muli(buf, TABN));
    };

    /* (valid, n, i, j, phase row a, phase column b) of the tile's pixel xi */
    auto ds_pix = [&](V tx, V xi, V* xok, V* n, V* i, V* j, V* pa, V* pb) {
        V ph = qdiv(tx, 0);
        V xo = e.muli(e.sub(tx, e.mul(ph, TPP)), BX);
        V xl = e.add(xo, xi);
        *n = qdiv(xl, 1);
        V rem = e.sub(xl, e.mul(*n, hwq));
        *i = qdiv(rem, 2);
        *j = e.sub(rem, e.mul(*i, Wq));
        *xok = e.lt(xl, NXP);
        phase_ab(ph, pa, pb);
    };

    struct Pix
    {
        V xok, hb, wb, base;
    };
    /* Wave wv's (default: this wave's) table rows for the tile, into buffer
     * buf (T1_DB): lane (l8, c) writes taps c, c + 8, ... of its NXI pixels. */
    auto build_tab = [&](const Dict& info, V ln, V l8, V wv, V buf) {
        wv = wv == NULL ? wave : wv;
        V c = e.modi(ln, 8);
        std::vector<Pix> pix;
        const V tx = info.at("tx");
        for(int i = 0; i < NXI; ++i)
        {
            V xt0 = e.muli(tx, BX);
            V xw = e.muli(e.addi(e.muli(wv, NXI), i), 8);
            V x = e.add(xt0, e.add(xw, l8));
            if(DS)
            {
                V xi = e.add(e.muli(e.addi(e.muli(wave, NXI), i), 8), l8);
                V xok, n, qi, qj, pa, pb;
                ds_pix(tx, xi, &xok, &n, &qi, &qj, &pa, &pb);
                V hb = e.sub(qi, phase_sel(pa, ph_pa));
                V wb = e.sub(qj, phase_sel(pb, pw_pa));
                V base = e.add(e.mul(e.add(e.mul(n, p_Hi), hb), p_Wi), wb);
                pix.push_back({xok, hb, wb, base});
                V oh = e.add(e.muli(qi, SDH), pa);
                V ow = e.add(e.muli(qj, SDW), pb);
                V ohk = e.lt(oh, p_Ho);
                V ook = e.land(xok, e.land(ohk, e.lt(ow, p_Wo)));
                V op = e.add(e.mul(e.add(e.mul(n, p_Ho), oh), p_Wo), ow);
                if(spec->zf)
                {
                    const auto zd = ds_zero_deltas(spec);
                    for(size_t d = 0; d < zd.size(); ++d)
                    {
                        V zh = e.lt(e.addi(oh, zd[d].first), p_Ho);
                        V zok = e.land(zh, e.lt(e.addi(ow, zd[d].second), p_Wo));
                        V bit = e.ci((int64_t)1 << (kZfBits + d));
                        op = e.add(op, e.select(zok, bit, c0));
                    }
                }
                V slot3 = e.muli(e.modi(info.at("rnd"), NOP), BX);
                V idx = e.add(slot3, xi);
                V m1 = e.ci(-1);
                e.smem_store(opix_s, c0, idx, e.select(ook, op, m1), 1);
                continue;
            }
            V n = f_hw.div(b, x);
            V rem = e.sub(x, e.mul(n, hw));
            V ho = f_wo.div(b, rem);
            V wo = e.sub(rem, e.mul(ho, p_Wo));
            V hb = e.subi(e.muli(ho, SH), PH);
            V wb = e.subi(e.muli(wo, SH), PW);
            V base = e.add(e.mul(e.add(e.mul(n, p_Hi), hb), p_Wi), wb);
            pix.push_back({e.lt(x, NX), hb, wb, base});
        }
        V gc = GRP ? e.mul(info.at("gi"), C) : NULL;
        for(int kk = 0; kk < RSP / 8; ++kk)
        {
            V t = e.addi(c, 8 * kk);
            V r = e.divi(t, TS);
            V s_ = e.sub(t, e.muli(r, TS));
            V dh = e.muli(r, DH);
            V dw = e.muli(s_, DW);
            V tok = e.lti(t, (int64_t)TR * TS);
            V toff = e.add(e.mul(dh, p_Wi), dw);
            std::vector<V> ents;
            for(const Pix& px : pix)
            {
                V a = e.land(tok, px.xok);
                V hok = rocke_b_cmp_ult(b, e.add(px.hb, dh), p_Hi);
                V wok = rocke_b_cmp_ult(b, e.add(px.wb, dw), p_Wi);
                V ok = e.land(a, e.land(hok, wok));
                V fo = e.mul(e.add(px.base, toff), XS);
                if(GRP)
                {
                    fo = e.add(fo, gc);
                }
                ents.push_back(e.select(ok, e.mul(fo, c2), oob));
            }
            while((int)ents.size() < NXT)
            {
                /* bx 192: the fourth entry pads the 16-byte vector */
                ents.push_back(ents.back());
            }
            V val = NXT == 1 ? ents[0] : rocke_b_vec_pack(b, ents.data(), (int)ents.size(), i32_t);
            V idx = tab_index(t, l8, wv, buf);
            e.smem_store(tab_s, c0, idx, val, NXT);
        }
    };

    /* T1_DB, group 1: the rows of this wave and of its group-0 partner
     * (wave - 4) for item k, into buffer k & 1. */
    auto build_tab_all = [&](const Dict& info, V k) {
        V ln = opaque_lane();
        V l8 = e.divi(ln, 8);
        V buf = e.land(k, c1);
        build_tab(info, ln, l8, wave, buf);
        ln = opaque_lane();
        V l8b = e.divi(ln, 8);
        build_tab(info, ln, l8b, e.subi(wave, 4), buf);
    };

    /* The cursor's lane parts (and the item's offset table). */
    auto lanes_of = [&](const Dict& info, bool first, Dict& out) {
        V ln = opaque_lane();
        V l8 = e.divi(ln, 8);
        V c8 = e.bxor(e.modi(ln, 8), l8);
        if(first || DS)
        {
            build_tab(info, ln, l8, NULL, TB2 ? c0 : NULL);
        }
        else if(TB2)
        {
            if(t_g1)
            {
                /* built here unless built after the epilogue of item k - 2;
                 * item 1: group 0 built its rows in its prologue */
                V k = info.at("rnd");
                V rnd_ = t_rnd;
                V k1 = e.eq(k, c1);
                V one = e.land(k1, e.lt(k, rounds));
                e.if_(one, [&]() { build_tab(info, ln, l8, NULL, c1); });
                V kl = e.lt(k, rounds);
                V need = e.land(kl, e.ge(k, e.add(rnd_, c2)));
                e.if_(need, [&]() { build_tab_all(info, k); });
            }
        }
        else
        {
            /* no table for the item past the block's last */
            e.if_(e.lt(info.at("rnd"), rounds), [&]() { build_tab(info, ln, l8, NULL, NULL); });
        }
        /* Weight rows: wave w DMAs LDS rows (w * NWI + i) * 8 + l / 8, row
         * 4g + j of a 16-row tile holding channel (g & 1) * 8 + (g >> 1) * 4 + j;
         * tail rows (k >= K) fall past B_bytes. */
        V m = l8;
        V gq = e.divi(m, 4);
        V g8 = e.muli(gq, 8);
        V chan = e.add(g8, e.modi(m, 4));
        const V tk = info.at("tk");
        V k = NULL;
        if(NWI == 1)
        {
            /* WIP bk 64: one weight DMA per wave; row group w holds channels
             * (w // 2) * 16 + (w % 2) * 4 + chan */
            V wa = e.muli(e.divi(wave, 2), 16);
            V wbase = e.add(wa, e.muli(e.modi(wave, 2), 4));
            V kt0 = e.muli(tk, BK);
            k = e.add(e.add(kt0, wbase), chan);
        }
        else if(WT)
        {
            k = NULL;
        }
        else if(NWI == 3)
        {
            /* WIP bk 192: the instruction's channel offset carries the wave */
            k = e.add(e.muli(tk, BK), chan);
        }
        else
        {
            V kt0 = e.muli(tk, BK);
            k = e.add(e.add(kt0, e.muli(wave, NWI * 8)), chan);
        }
        if(GRP && k != NULL)
        {
            /* the group's filter rows */
            k = e.add(k, e.mul(info.at("gi"), K));
        }
        if(WT)
        {
            /* LDS slot l % 16 of row 4 q + l // 16 (piece q) takes the global
             * granule of its group: the lane part (row in the piece, column)
             * per tile, the rest is the soffset */
            V w16 = e.divi(ln, 16);
            V s16 = e.modi(ln, 16);
            V cx = e.bxor(e.divi(s16, 2), w16);
            V ca = e.muli(cx, 16);
            V cb = e.add(ca, e.muli(e.modi(s16, 2), 8));
            auto wlane = [&](V qb) {
                V col = e.bxor(cb, e.muli(qb, 64));
                V wr = e.mul(w16, RSK);
                V v = e.mul(e.add(wr, col), c2);
                if(HK == 128)
                {
                    return v;
                }
                return e.select(e.lti(col, HK), v, oob);
            };
            if(NWI >= 4)
            {
                out["wo"] = wlane(c0);
                out["wo1"] = wlane(c1);
            }
            else
            {
                /* q = 2 wave + i: qb = wave & 1 */
                out["wo"] = wlane(e.modi(wave, 2));
            }
            /* the scalar part of the tile: its first output, the wave's half
             * and rows (made scalar) */
            V q0 = e.muli(wave, NWI);
            V kt0 = e.muli(tk, BK);
            V wa = e.add(kt0, e.muli(e.divi(q0, 16), HK));
            V wb = e.mul(e.muli(e.modi(q0, 16), 4), RSK);
            V wkv = e.add(wa, wb);
            if(GRP)
            {
                /* the group's reduction rows of the KRSC filter */
                V gc = e.mul(info.at("gi"), C);
                wkv = e.add(wkv, e.mul(gc, RSK));
            }
            out["wk0"] = rocke_b_readfirstlane(b, e.mul(wkv, c2));
        }
        else
        {
            V krsc = e.mul(k, RSC);
            out["wo"] = e.mul(e.add(krsc, e.muli(c8, 8)), c2);
        }
    };

    auto cursor_at = [&](V i, bool first) {
        V t = tile_of(i);
        Dict info = item_info(t);
        info["rnd"] = i;
        Dict cur;
        cur["i"] = i;
        cur["t"] = t;
        cur["ch"] = info["ch0"];
        cur["ch1"] = info["ch1"];
        cur["r"] = info["r0"];
        cur["s"] = info["s0"];
        cur["r0"] = info["r0"];
        cur["r1"] = info["r1"];
        cur["s0"] = info["s0"];
        cur["s1"] = info["s1"];
        if(DS)
        {
            cur["fb"] = info["fb"];
        }
        lanes_of(info, first, cur);
        return cur;
    };

    /* scf_if_else(cond, types): then_fn / else_fn return the yielded values. */
    auto if_else =
        [&](V cond, const std::vector<const rocke_type_t*>& types, auto&& then_fn, auto&& else_fn) {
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

    const std::vector<const rocke_type_t*> cur_types(NN, i32_t);
    auto cur_adv = [&](const Dict& cur) {
        V s = e.add(cur.at("s"), c1);
        V ws = e.ge(s, cur.at("s1"));
        s = e.select(ws, cur.at("s0"), s);
        V r = e.add(cur.at("r"), e.select(ws, c1, c0));
        V wr = e.ge(r, cur.at("r1"));
        r = e.select(wr, cur.at("r0"), r);
        V ch = e.add(cur.at("ch"), e.select(wr, c1, c0));
        V wc = e.ge(ch, cur.at("ch1"));
        Dict keep = cur;
        keep["s"] = s;
        keep["r"] = r;
        keep["ch"] = ch;
        std::vector<V> out = if_else(
            wc,
            cur_types,
            [&]() { return pack(cursor_at(e.add(cur.at("i"), c1), false)); },
            [&]() { return pack(keep); });
        return unpack(out, 0);
    };

    /* ---- LDS: one allocation per stage and operand (sw: per operand) ---- */
    V in_s[2], w_s[2], in_a[2], w_a[2];
    if(DYN)
    {
        /* one allocation per operand, stage st at st * (stage size) */
        in_s[0] = in_s[1] = e.smem_alloc_1d(io_type, NST * IN_E, "flex_in");
        if(WT)
        {
            w_s[0] = w_s_wt[0];
            w_s[1] = w_s_wt[1];
        }
        else
        {
            w_s[0] = w_s[1] = e.smem_alloc_1d(io_type, NST * W_E, "flex_w");
        }
    }
    else
    {
        for(int i = 0; i < 2; ++i)
        {
            std::string h = "flex_in" + std::to_string(i);
            in_s[i] = e.smem_alloc_1d(io_type, IN_E, h.c_str());
        }
        if(WT)
        {
            w_s[0] = w_s_wt[0];
            w_s[1] = w_s_wt[1];
        }
        else
        {
            for(int i = 0; i < 2; ++i)
            {
                std::string h = "flex_w" + std::to_string(i);
                w_s[i] = e.smem_alloc_1d(io_type, W_E, h.c_str());
            }
        }
    }
    for(int i = 0; i < 2; ++i)
    {
        in_a[i] = rocke_b_smem_addr_of(b, in_s[i]);
    }
    for(int i = 0; i < 2; ++i)
    {
        w_a[i] = rocke_b_smem_addr_of(b, w_s[i]);
    }

    /* sw: the stage as a value (a static stage or a scalar parity). */
    auto sv = [&](St st) { return st.v != NULL ? st.v : e.ci(st.i); };
    auto s_other
        = [&](St st) { return st.v == NULL ? St{1 - st.i, NULL} : St{0, e.bxor(st.v, c1)}; };
    /* cold_pf: the stage d steps after st (a scalar in [0, NST)). */
    auto s_next = [&](V st, int d) {
        V top = NST == 3 ? c2 : e.ci(NST - 1);
        for(int k = 0; k < d % NST; ++k)
        {
            V at_top = e.eq(st, top);
            V nx = e.add(st, c1);
            st = e.select(at_top, c0, nx);
        }
        return st;
    };

    /* The lane-derived LDS bases, formed per group in run (P2_LB). */
    V h_gran = NULL, h_tab = NULL;
    V h_xin[2] = {NULL, NULL}, h_kw[2] = {NULL, NULL};
    /* lane_bases(ln): the input granule, input / weight fragment rows and
     * table row of lane value ln. */
    auto lane_bases = [&](V ln, V* gran, V xin[2], V kw[2], V* tab) {
        V h_r16 = e.modi(ln, 16);
        V h_q = e.divi(ln, 16);
        V h_l8 = e.divi(ln, 8);
        *gran = e.muli(e.bxor(e.modi(ln, 8), h_l8), 16);
        for(int h = 0; h < 2; ++h)
        {
            V hq = e.add(e.ci(h * 4), h_q);
            V sl = e.muli(e.bxor(hq, e.modi(h_r16, 8)), 8);
            V xg = e.muli(g, BX / 2);
            V xrow = e.add(e.add(xg, e.muli(wx, XT * 16)), h_r16);
            V krow = e.add(e.muli(wk, KT * 16), h_r16);
            xin[h] = e.add(e.muli(xrow, kCK), sl);
            kw[h] = e.add(e.muli(krow, kCK), sl);
        }
        *tab = e.muli(e.add(e.muli(wave, 8), h_l8), NXT);
    };

    auto dma_issue = [&](const std::vector<Op>& ops, St st) {
        for(const Op& op : ops)
        {
            const bool x = op.kind == 'x';
            V* base = x ? in_a : w_a;
            const int n = x ? NXI : NWI;
            V wv = op.kind == '4' ? e.addi(wave, 4) : wave;
            if(DYN)
            {
                /* the wave's first slot of the stage as one SGPR, the
                 * instruction's slot the m0 add's immediate */
                const int sb = x ? IN_E * 2 : W_E * 2;
                V wo_ = e.muli(wv, n * 1024);
                V so = e.muli(sv(st), sb);
                V off = e.add(wo_, so);
                V pa = rocke_b_smem_ptr_add(b, base[0], e.zext64(off));
                V sbase = rocke_b_readfirstlane(b, rocke_b_trunc(b, pa, i32_t));
                dma_lds_at(b, op.rsrc, sbase, op.i * 1024, op.voff, op.soff);
                continue;
            }
            V off = e.muli(e.addi(e.muli(wv, n), op.i), 1024);
            V dst = rocke_b_smem_ptr_add(b, base[st.i], e.zext64(off));
            dma_lds(b, op.rsrc, dst, op.voff, op.soff);
        }
    };

    /* (operand, instruction, rsrc, voffset, soffset) of the cursor's DMAs
     * (parts: "x" input, "w" weights; sw: stap the static tap, ct whether
     * the chunk may be the channel tail's). */
    auto dma_prep = [&](const Dict& cur, const char* parts, int stap, bool ct) {
        std::vector<Op> ops;
        const bool CT = spec->c_tail && ct;
        V live = e.lt(cur.at("t"), TI);
        V xr = rocke_b_buffer_rsrc(b, P.A, e.select(live, P.A_bytes, c0));
        V tap;
        if(stap >= 0)
        {
            tap = e.ci(stap);
        }
        else
        {
            tap = e.add(e.muli(cur.at("r"), TS), cur.at("s"));
        }
        V g_ok = NULL, fl_gran = NULL;
        if(CT)
        {
            /* this lane's granule lies past C in the last chunk: zeros */
            V tl_ln = opaque_lane();
            V tm = e.modi(tl_ln, 8);
            V tl_c8 = e.bxor(tm, e.divi(tl_ln, 8));
            V cb = e.muli(cur.at("ch"), kCK);
            V gb = e.muli(e.modi(tl_c8, 8), 8);
            g_ok = e.lt(e.add(cb, gb), C);
        }
        if(FLAT)
        {
            /* this lane's granule of the step: tap and channel granule */
            V fl_ln = opaque_lane();
            V fc = e.muli(cur.at("ch"), 8);
            V fm = e.modi(fl_ln, 8);
            V fl_g = e.add(fc, e.bxor(fm, e.divi(fl_ln, 8)));
            g_ok = e.lt(fl_g, RSG);
            tap = e.select(g_ok, f_cg.div(b, fl_g), c0);
            fl_gran = e.muli(e.sub(fl_g, e.mul(tap, CG)), 16);
        }
        if(strchr(parts, 'x') != NULL)
        {
            V x_gran = h_gran, x_tab = h_tab;
            if(RB_LB)
            {
                V xi_[2], kw_[2];
                lane_bases(opaque_lane(), &x_gran, xi_, kw_, &x_tab);
            }
            V ta;
            if(stap >= 0)
            {
                ta = e.add(x_tab, e.ci((int64_t)stap * 64 * NXT));
            }
            else
            {
                ta = e.add(e.muli(tap, 64 * NXT), x_tab);
            }
            if(TB2)
            {
                V bsel = e.muli(e.land(cur.at("i"), c1), TABN);
                ta = e.add(ta, bsel);
            }
            V ent = e.smem_load(tab_s, c0, ta, i32_t, NXT);
            V soff = FLAT ? c0 : e.muli(cur.at("ch"), kCK * 2);
            for(int i = 0; i < NXI; ++i)
            {
                V en = NXT == 1 ? ent : rocke_b_vec_extract(b, ent, i);
                V voff = e.add(en, FLAT ? fl_gran : x_gran);
                if(CT || FLAT)
                {
                    voff = e.select(g_ok, voff, oob);
                }
                ops.push_back({'x', i, xr, voff, soff});
            }
        }
        if(strchr(parts, 'w') == NULL)
        {
            return ops;
        }
        V wr = rocke_b_buffer_rsrc(b, P.Bp, e.select(live, P.B_bytes, c0));
        if(WT)
        {
            /* piece q = wave * NWI + i: rows 4 (q % 16) + l // 16 of the
             * chunk, outputs k0 + HK (q // 16) + column of the flipped tap */
            V tapf;
            if(DS)
            {
                V fr = e.muli(cur.at("r"), (int64_t)SDH * S);
                V fo = e.add(fr, e.muli(cur.at("s"), SDW));
                tapf = e.sub(cur.at("fb"), fo);
            }
            else if(stap >= 0)
            {
                tapf = e.ci((int64_t)R * S - 1 - stap);
            }
            else
            {
                tapf = e.sub(e.ci((int64_t)R * S - 1), tap);
            }
            V rc = e.muli(cur.at("ch"), kCK);
            V qm = e.modi(e.muli(wave, NWI), 16);
            V row0 = e.add(rc, e.muli(qm, 4));
            V cr = e.mul(e.muli(cur.at("ch"), kCK), RSK);
            V sbase = e.add(e.mul(e.add(cr, e.mul(tapf, K)), c2), cur.at("wk0"));
            V ct_l16 = NULL;
            if(CT)
            {
                /* rows past C (the last chunk) read zeros */
                ct_l16 = e.divi(opaque_lane(), 16);
            }
            for(int i = 0; i < NWI; ++i)
            {
                V voff = (NWI >= 4 && ((i >> 1) & 1)) ? cur.at("wo1") : cur.at("wo");
                if(CT)
                {
                    V rr = e.add(e.addi(row0, 4 * i), ct_l16);
                    V rok = e.lt(rr, C);
                    voff = e.select(rok, voff, oob);
                }
                V soff = i ? e.add(sbase, e.muli(RSK, 8 * i)) : sbase;
                ops.push_back({'w', i, wr, voff, soff});
            }
            return ops;
        }
        if(DS)
        {
            /* the transposed filter (C/K swapped, flipped): position R*S-1-f */
            V top = e.ci((int64_t)R * S - 1);
            V fr = e.muli(cur.at("r"), (int64_t)SDH * S);
            V fo = e.add(fr, e.muli(cur.at("s"), SDW));
            tap = e.sub(top, e.sub(cur.at("fb"), fo));
        }
        V woff;
        if(FLAT)
        {
            /* the KRSC row read linearly */
            woff = e.muli(cur.at("ch"), kCK * 2);
        }
        else
        {
            V tc = e.mul(tap, C);
            woff = e.mul(e.add(tc, e.muli(cur.at("ch"), kCK)), c2);
        }
        for(int i = 0; i < NWI; ++i)
        {
            V wsh = e.ci(((i & 1) * 4 + (i >> 1) * 16) * 2);
            if(NWI == 3)
            {
                V ii = e.addi(e.muli(wave, 3), i);
                V wa = e.muli(e.divi(ii, 2), 16);
                wsh = e.mul(e.add(wa, e.muli(e.modi(ii, 2), 4)), c2);
            }
            V voff = (CT || FLAT) ? e.select(g_ok, cur.at("wo"), oob) : cur.at("wo");
            V soff = e.add(woff, e.mul(RSC, wsh));
            ops.push_back({'w', i, wr, voff, soff});
        }
        return ops;
    };

    /* wt: lane (tb, ti, tj) of a transposing read takes row 8 tb + ti (+ 4)
     * of a 32-row half and outputs P(tj) * 4.. of a 16-output group; a
     * fragment's byte address is one XOR of a lane constant. */
    V wt_l = NULL;
    std::function<V(V)> wt_lane;
    if(WT)
    {
        V kt0 = e.muli(wk, KT);
        const int GPH = HK / 16;
        V wt_wv = rocke_b_readfirstlane(b, e.muli(e.modi(kt0, GPH), 32));
        V wt_hv = rocke_b_readfirstlane(b, e.muli(e.divi(kt0, GPH), kCK * 256));
        wt_lane = [&e, wt_wv, wt_hv](V ln) {
            auto bits = [&](int sh, int mask, int to) {
                V v = sh ? e.lshri(ln, sh) : ln;
                v = e.land(v, e.ci(mask));
                return to ? e.shli(v, to) : v;
            };
            /* row 8 tb + ti: tb = l >> 4 at 2048, ti = (l >> 2) & 3 at 256;
             * swz = ti | 4 (tb & 1) at 32; P(tj) at 8 */
            V a0 = bits(4, 3, 11);
            V a = e.lor(a0, bits(2, 3, 8));
            V b0 = bits(2, 3, 5);
            V bb = e.lor(b0, bits(4, 1, 7));
            V ab = e.lor(a, bb);
            V c0b = bits(0, 1, 4);
            V cc = e.lor(c0b, bits(1, 1, 3));
            V lp = e.lor(ab, cc);
            return e.add(e.bxor(lp, wt_wv), wt_hv);
        };
        wt_l = wt_lane(lane);
    }

    /* A fragment (16 outputs x 32 reduction rows): two transposing reads. */
    auto wt_frag = [&](int st, int h, int kt, V wl) {
        V base = kt ? e.bxor(wl, e.ci(kt * 32)) : wl;
        V lo = e.ds_read_tr(w_s[st], c0, e.addi(base, h * 32 * 256), io_type);
        V hi = e.ds_read_tr(w_s[st], c0, e.addi(base, (h * 32 + 4) * 256), io_type);
        return rocke_b_vec_concat(b, lo, hi);
    };

    /* The step's A / B fragments from stage st; hook(i) runs before the i-th
     * LDS read. sw: st is a scalar parity, the stage's offset is added to
     * the lane bases. */
    auto frags = [&](St st,
                     const std::function<void(int)>& hook,
                     std::vector<std::vector<V>>& a,
                     std::vector<std::vector<V>>& bb) {
        a.assign(2, std::vector<V>());
        bb.assign(2, std::vector<V>());
        int nrd = 0;
        V xin[2] = {h_xin[0], h_xin[1]};
        V kw[2] = {h_kw[0], h_kw[1]};
        V wo_ = NULL;
        int sti = st.i;
        if(DYN)
        {
            V xo = e.muli(sv(st), IN_E);
            wo_ = e.muli(sv(st), WT ? W_E * 2 : W_E);
            for(int h = 0; h < 2; ++h)
            {
                xin[h] = e.add(h_xin[h], xo);
            }
            if(!WT)
            {
                for(int h = 0; h < 2; ++h)
                {
                    kw[h] = e.add(h_kw[h], wo_);
                }
            }
            sti = 0;
        }
        else if(RB_LB)
        {
            V gran_, tab_;
            lane_bases(opaque_lane(), &gran_, xin, kw, &tab_);
        }
        auto tick = [&]() {
            if(hook)
            {
                hook(nrd);
            }
            ++nrd;
        };
        V tl = NULL;
        for(int h = 0; h < 2; ++h)
        {
            for(int xt = 0; xt < XT; ++xt)
            {
                tick();
                V idx = e.addi(xin[h], xt * 16 * kCK);
                bb[h].push_back(e.smem_load(in_s[sti], c0, idx, io_type, 8));
            }
            if(WT)
            {
                if(h == 0)
                {
                    /* KT 8: the XORs stay in the step */
                    tl = wt_l;
                    if(RB_LB)
                    {
                        tl = wt_lane(opaque_lane());
                    }
                    else if(KT >= 8)
                    {
                        tl = opaque(b, wt_l, false);
                    }
                    if(wo_ != NULL)
                    {
                        /* (the stage offset, 2^15, is above the XORed bits) */
                        tl = e.add(tl, wo_);
                    }
                }
                for(int kt = 0; kt < KT; ++kt)
                {
                    a[h].push_back(wt_frag(sti, h, kt, tl));
                }
                continue;
            }
            for(int kt = 0; kt < KT; ++kt)
            {
                tick();
                V idx = e.addi(kw[h], kt * 16 * kCK);
                a[h].push_back(e.smem_load(w_s[sti], c0, idx, io_type, 8));
            }
        }
    };

    V zero = NULL; /* set below, before any step is built */
    /* The step's MFMAs; inter callables are spread evenly between them from
     * MFMA start on (pinned by scheduling barriers). */
    auto mfmas = [&](std::vector<V> accs,
                     const std::vector<std::vector<V>>& a,
                     const std::vector<std::vector<V>>& bb,
                     const std::vector<std::function<void()>>& inter,
                     int start) {
        const int n = 2 * XT * KT;
        const int ni = (int)inter.size();
        const int every = ni ? (n - start) / ni : 0;
        int j = 0;
        for(int h = 0; h < 2; ++h)
        {
            for(int xt = 0; xt < XT; ++xt)
            {
                for(int kt = 0; kt < KT; ++kt)
                {
                    const int q = j - start;
                    if(every && q >= 0 && q % every == 0 && q / every < ni)
                    {
                        rocke_b_sched_barrier(b, 0);
                        inter[q / every]();
                        rocke_b_sched_barrier(b, 0);
                    }
                    const int i = xt * KT + kt;
                    /* NULL: an item's first step (C = 0, no zeroed registers) */
                    V c_in = accs[i] == NULL ? zero : accs[i];
                    accs[i] = e.mfma16x16x32(bf16, a[h][kt], bb[h][xt], c_in);
                    ++j;
                }
            }
        }
        return accs;
    };

    /* ---- epilogue ---- */
    const rocke_type_t* i32x2 = rocke_vector_type(b, i32_t, 2);
    const rocke_type_t* i32x4 = rocke_vector_type(b, i32_t, 4);
    const rocke_type_t* half8 = rocke_vector_type(b, io_type, 8);
    V d_rsrc = rocke_b_buffer_rsrc(b, P.D, P.D_bytes);

    auto epilogue = [&](const std::vector<V>& accs, V t, V rnd) {
        V tl = e.divi(t, SP);
        V tx, tk;
        if(spec->kmaj)
        {
            tk = e.div(tl, nxt);
            tx = e.sub(tl, e.mul(tk, nxt));
        }
        else
        {
            tx = f_nkt.div(b, tl);
            tk = e.sub(tl, e.mul(tx, nkt));
        }
        V gk = NULL;
        if(GRP)
        {
            V gi;
            grp_tk(tk, &gi, &tk);
            gk = e.mul(gi, K); /* the group's first output channel */
        }
        V ln = opaque_lane();
        V l16 = e.modi(ln, 16);
        V q = e.divi(ln, 16);
        /* onchw: 16-bit NCHW stores from the MFMA lane layout (no coalescing
         * permute) */
        const bool coal = !spec->onchw;
        V src = NULL;
        if(coal)
        {
            /* lane 4 p + j stores pixel p's j-th 16 bytes of the store's 64: one
             * ds_bpermute per dword pair, a store's lanes then cover 16 64-byte
             * rows, 4 lanes per row */
            l16 = e.divi(ln, 4);
            q = e.modi(ln, 4);
            V sq = q;
            if(SP != 1)
            {
                V sa = e.mul(e.modi(q, 2), c2);
                sq = e.add(sa, e.divi(q, 2));
            }
            src = e.muli(e.add(e.muli(sq, 16), l16), 4);
        }

        auto permute = [&](const std::vector<V>& words) {
            std::vector<V> out;
            for(int pr_i = 0; pr_i < 2; ++pr_i)
            {
                V uv[2] = {words[2 * pr_i], words[2 * pr_i + 1]};
                V pk = rocke_b_vec_pack(b, uv, 2, i32_t);
                V pr = rocke_b_ds_bpermute_b64(b, src, rocke_b_vec_bitcast(b, pk, rocke_i64()));
                pr = rocke_b_vec_bitcast(b, pr, i32x2);
                for(int j = 0; j < 2; ++j)
                {
                    out.push_back(rocke_b_vec_extract(b, pr, j));
                }
            }
            return out;
        };
        V xa = e.muli(tx, BX);
        V xg = e.add(xa, e.muli(g, BX / 2));
        V xw = e.add(e.muli(wx, XT * 16), l16);
        V xbase = e.add(xg, xw);
        V ka = e.muli(tk, BK);
        V kbase = e.add(ka, e.muli(wk, KT * 16));

        V zfl = NULL;
        /* (valid, output pixel) of tile pixel x: x itself, or for ds the dX
         * pixel of its phase */
        auto opix = [&](V x, V* xok, V* xp) {
            if(!DS)
            {
                *xok = e.lt(x, NX);
                *xp = x;
                return;
            }
            V sl3 = e.muli(e.modi(rnd, NOP), BX);
            V xo = e.sub(x, e.muli(tx, BX));
            V en = e.smem_load(opix_s, c0, e.add(sl3, xo), i32_t, 1);
            en = rocke_b_vec_extract(b, en, 0);
            if(spec->zf)
            {
                zfl = en;
                *xok = e.ge(en, c0);
                *xp = e.land(en, e.ci(((int64_t)1 << kZfBits) - 1));
                return;
            }
            *xok = e.ge(en, c0);
            *xp = en;
        };

        if(SP == 1)
        {
            V qa = e.muli(e.divi(q, 2), 16);
            V kq = e.add(qa, e.muli(e.modi(q, 2), 8)); /* = 8 q */
            std::vector<std::vector<V>> packed(XT * (KT / 2));
            for(int xt = 0; xt < XT; ++xt)
            {
                for(int cc = 0; cc < KT / 2; ++cc)
                {
                    V da = rocke_b_vec_bitcast(
                        b, rocke_dconv_trunc_f32(b, bf16, accs[xt * KT + 2 * cc]), i32x2);
                    V db = rocke_b_vec_bitcast(
                        b, rocke_dconv_trunc_f32(b, bf16, accs[xt * KT + 2 * cc + 1]), i32x2);
                    V lo0, hi0, lo1, hi1;
                    V a0 = rocke_b_vec_extract(b, da, 0);
                    rocke_b_permlane32_swap(b, a0, rocke_b_vec_extract(b, db, 0), &lo0, &hi0);
                    V a1 = rocke_b_vec_extract(b, da, 1);
                    rocke_b_permlane32_swap(b, a1, rocke_b_vec_extract(b, db, 1), &lo1, &hi1);
                    packed[xt * (KT / 2) + cc] = {lo0, lo1, hi0, hi1};
                }
            }
            if(coal)
            {
                /* every accumulator narrowed first: the permutes then take
                 * registers from the freed half */
                rocke_b_sched_barrier(b, 0);
            }
            V klim = e.sub(K, kbase); /* channels left from the wave's first */
            /* (zl: the light zero units store the zeros) */
            const auto zd
                = spec->zf && !spec->zl ? ds_zero_deltas(spec) : std::vector<std::pair<int, int>>();
            for(int xt = 0; xt < XT; ++xt)
            {
                V xok, xp;
                opix(e.addi(xbase, xt * 16), &xok, &xp);
                if(spec->onchw)
                {
                    /* NCHW: element (n, k, p) at (n K + k) HW + p */
                    V on_n = f_hw.div(b, xp);
                    V ona = e.mul(e.mul(on_n, K), hw);
                    V onb = e.sub(xp, e.mul(on_n, hw));
                    V on_e = e.add(ona, onb);
                    for(int cc = 0; cc < KT / 2; ++cc)
                    {
                        const std::vector<V>& wd = packed[xt * (KT / 2) + cc];
                        V val = rocke_b_vec_bitcast(
                            b, rocke_b_vec_pack(b, wd.data(), 4, i32_t), half8);
                        V k = e.add(e.addi(kbase, cc * 32), kq);
                        V e0 = e.add(on_e, e.mul(k, hw));
                        for(int j = 0; j < 8; ++j)
                        {
                            V kj = e.addi(k, j);
                            V ok = e.land(xok, e.lt(kj, K));
                            V jh = e.mul(e.ci(j), hw);
                            V off = e.select(ok, e.mul(e.add(e0, jh), c2), oob);
                            V el = rocke_b_vec_extract(b, val, j);
                            if(bf16)
                            {
                                rocke_b_buffer_store_bf16(b, d_rsrc, off, c0, el);
                            }
                            else
                            {
                                rocke_b_buffer_store_f16(b, d_rsrc, off, c0, el);
                            }
                        }
                    }
                    continue;
                }
                V b0 = NULL;
                if(!spec->k_tail)
                {
                    V po = e.mul(xp, YS);
                    if(GRP)
                    {
                        po = e.add(po, gk);
                    }
                    V pk = e.add(po, e.add(kbase, kq));
                    b0 = e.select(xok, e.mul(pk, c2), oob);
                }
                std::vector<V> zb;
                for(size_t d = 0; d < zd.size(); ++d)
                {
                    /* the tapless neighbours' pixels: zeros */
                    V zm = e.land(zfl, e.ci((int64_t)1 << (kZfBits + d)));
                    V zok = e.land(xok, rocke_b_cmp_ne(b, zm, c0));
                    V dpa = e.mul(e.ci(zd[d].first), p_Wo);
                    V dp = e.add(dpa, e.ci(zd[d].second));
                    V zo = e.add(b0, e.mul(e.mul(dp, K), c2));
                    zb.push_back(e.select(zok, zo, oob));
                }
                for(int cc = 0; cc < KT / 2; ++cc)
                {
                    std::vector<V> words = permute(packed[xt * (KT / 2) + cc]);
                    V val = rocke_b_vec_bitcast(
                        b, rocke_b_vec_pack(b, words.data(), 4, i32_t), half8);
                    V k = e.add(e.addi(kbase, cc * 32), kq);
                    if(!zb.empty())
                    {
                        V kok = e.lt(kq, e.subi(klim, cc * 32));
                        V zs[4] = {c0, c0, c0, c0};
                        V zv = rocke_b_vec_bitcast(b, rocke_b_vec_pack(b, zs, 4, i32_t), half8);
                        for(V z : zb)
                        {
                            V off = e.addi(e.select(kok, z, oob), cc * 64);
                            rocke_dconv_buf_store_vN(b, bf16, d_rsrc, off, c0, zv, 4);
                        }
                    }
                    if(spec->k_tail)
                    {
                        /* 16-bit stores, each masked by K */
                        V e0 = e.mul(e.add(e.mul(xp, K), k), c2);
                        for(int j = 0; j < 8; ++j)
                        {
                            V ok = e.land(xok, e.lt(e.addi(k, j), K));
                            V off = e.select(ok, e.addi(e0, 2 * j), oob);
                            V el = rocke_b_vec_extract(b, val, j);
                            if(bf16)
                            {
                                rocke_b_buffer_store_bf16(b, d_rsrc, off, c0, el);
                            }
                            else
                            {
                                rocke_b_buffer_store_f16(b, d_rsrc, off, c0, el);
                            }
                        }
                        continue;
                    }
                    V kok = e.lt(kq, e.subi(klim, cc * 32));
                    V off = e.addi(e.select(kok, b0, oob), cc * 64);
                    rocke_dconv_buf_store_vN(b, bf16, d_rsrc, off, c0, val, 4);
                }
            }
        }
        else
        {
            V pc = e.modi(t, SP);
            V slab = e.muli(e.mul(NX, K), 4);
            V pc64 = e.zext64(pc);
            V base = rocke_b_global_ptr_offset(b, P.D, e.mul(pc64, e.zext64(slab)));
            V s_rsrc = rocke_b_buffer_rsrc(b, base, slab);
            V kq = e.muli(q, 4);
            for(int xt = 0; xt < XT; ++xt)
            {
                V xok, xp;
                opix(e.addi(xbase, xt * 16), &xok, &xp);
                for(int kt = 0; kt < KT; ++kt)
                {
                    V k = e.add(e.addi(kbase, kt * 16), kq);
                    V ok = e.land(xok, e.lt(k, K));
                    V xk = e.mul(xp, K);
                    V off = e.select(ok, e.muli(e.add(xk, k), 4), oob);
                    V v = accs[xt * KT + kt];
                    V w = rocke_b_vec_bitcast(b, v, i32x4);
                    std::vector<V> ws;
                    for(int j = 0; j < 4; ++j)
                    {
                        ws.push_back(rocke_b_vec_extract(b, w, j));
                    }
                    std::vector<V> pw = permute(ws);
                    V pk = rocke_b_vec_pack(b, pw.data(), 4, i32_t);
                    v = rocke_b_vec_bitcast(b, pk, v->type);
                    if(spec->k_tail)
                    {
                        /* fp32 element stores, each masked by K */
                        V e0 = e.muli(e.add(e.mul(xp, K), k), 4);
                        for(int j = 0; j < 4; ++j)
                        {
                            V okj = e.land(xok, e.lt(e.addi(k, j), K));
                            V so = e.select(okj, e.addi(e0, 4 * j), oob);
                            rocke_b_buffer_store_f32(
                                b, s_rsrc, so, c0, rocke_b_vec_extract(b, v, j));
                        }
                    }
                    else
                    {
                        rocke_b_buffer_store_vN_f32(b, s_rsrc, off, c0, v, 4);
                    }
                    rocke_b_sched_barrier(b, 0);
                }
            }
        }
    };

    /* ---- the two groups ---- */
    zero = rocke_b_zero_vec_f32(b, 4);
    const rocke_type_t* vec4 = zero->type;
    const int nacc = XT * KT;
    std::vector<const rocke_type_t*> res_types(nacc, vec4);
    res_types.insert(res_types.end(), NN + 1, i32_t);

    /* S1_G1DMA 6: bk 256 plain (wave + 4's weight rows = one scalar offset);
     * the other kernels except wt: group 1's inputs in its memory phase */
    const bool S6 = BK == 256 && BX == 256 && !WT && !DS && !FLAT;
    const bool S5 = !S6 && !WT;

    /* sw: the cursor's advance in the step of tap tau: it moves to the next
     * chunk in the step of tap NT - 2 (into the next item in the last chunk),
     * else only its static tap moves. */
    auto adv_sw = [&](const Dict& cur, int tau, bool last) {
        if(tau != NT - (CP ? 3 : 2))
        {
            return cur;
        }
        if(!last)
        {
            Dict out = cur;
            out["ch"] = e.add(cur.at("ch"), c1);
            return out;
        }
        Dict nx = cursor_at(e.add(cur.at("i"), c1), false);
        Dict out;
        for(const std::string& k : names)
        {
            out[k] = nx[k];
        }
        return out;
    };

    struct Sw
    {
        bool on;
        int tau;
        bool last;
    };

    /* One step reading stage st (static; sw: a scalar parity); updates accs
     * and cur. sw = (tap, last chunk): the step's static tap. */
    auto step = [&](std::vector<V>& accs, Dict& cur, St st, bool g1, Sw sw) {
        auto prep = [&](const Dict& c, const char* parts, int d) {
            if(!sw.on)
            {
                return dma_prep(c, parts, -1, true);
            }
            return dma_prep(c, parts, (sw.tau + d) % NT, sw.last || sw.tau + d >= NT);
        };
        auto adv = [&](const Dict& c) {
            if(!sw.on)
            {
                return cur_adv(c);
            }
            return adv_sw(c, sw.tau, sw.last);
        };
        std::vector<std::vector<V>> a, bb;
        if(CP)
        {
            /* cold_pf: this wave's DMAs of step + LA into the stage step - 1
             * read (both groups are past it); the wait leaves them in flight
             * and covers step + 1's (and anything older) */
            const St nst{0, s_next(sv(st), LA)};
            if(g1 && kEpiConc)
            {
                bar(b, 0);
            }
            std::vector<Op> ops = prep(cur, "xw", LA);
            dma_issue(std::vector<Op>(ops.begin(), ops.begin() + 1), nst);
            cur = adv(cur);
            size_t nx = 1;
            frags(
                st,
                [&](int i) {
                    if(i % kK2Dmix == 0 && nx < ops.size())
                    {
                        dma_issue(std::vector<Op>(1, ops[nx]), nst);
                        ++nx;
                    }
                },
                a,
                bb);
            for(; nx < ops.size(); ++nx)
            {
                dma_issue(std::vector<Op>(1, ops[nx]), nst);
            }
            const int left = (LA - 1) * (int)ops.size();
            if(g1)
            {
                rocke_b_s_waitcnt(b, left, 0, -1);
            }
            else
            {
                rocke_b_s_waitcnt(b, -1, 0, -1);
            }
            rocke_b_sched_barrier(b, 0);
            bar(b, 1);
            accs = mfmas(accs, a, bb, {}, 0);
            rocke_b_sched_barrier(b, 0);
            if(!g1)
            {
                rocke_b_s_waitcnt(b, left, -1, -1);
                bar(b, 0);
            }
            return;
        }
        const St ost = s_other(st);
        if(!g1)
        {
            /* the DMAs of step j + 1 between the fragment reads (one every
             * K2_DMIX reads), the cursor advance after them */
            std::vector<Op> ops = prep(cur, "xw", 1);
            if(S6)
            {
                /* group 1's weight rows too (wave + 4: channel + 128) */
                const size_t n0 = ops.size();
                for(size_t k = 0; k < n0; ++k)
                {
                    if(ops[k].kind == 'w')
                    {
                        V so = e.add(ops[k].soff, e.muli(RSC, 256));
                        ops.push_back({'4', ops[k].i, ops[k].rsrc, ops[k].voff, so});
                    }
                }
            }
            /* the first DMA before the advance */
            dma_issue(std::vector<Op>(ops.begin(), ops.begin() + 1), ost);
            cur = adv(cur);
            size_t nx = 1;
            const int every = S6 ? 2 : kK2Dmix;
            frags(
                st,
                [&](int i) {
                    if(i % every == 0 && nx < ops.size())
                    {
                        dma_issue(std::vector<Op>(1, ops[nx]), ost);
                        ++nx;
                    }
                },
                a,
                bb);
            for(; nx < ops.size(); ++nx)
            {
                dma_issue(std::vector<Op>(1, ops[nx]), ost);
            }
            rocke_b_s_waitcnt(b, -1, 0, -1);
            rocke_b_sched_barrier(b, 0);
            bar(b, 1);
            accs = mfmas(accs, a, bb, {}, 0);
            rocke_b_sched_barrier(b, 0);
            rocke_b_s_waitcnt(b, 0, -1, -1);
            bar(b, 0);
            return;
        }
        /* Group 1 advances its cursor at the start of its memory phase; the
         * barrier that ends its MFMA phase opens its next memory phase. */
        bar(b, 0);
        if(S6)
        {
            /* only this group's input rows (step + 1, the other stage) at the
             * start of the memory phase; group 0 issues all weight rows */
            dma_issue(prep(cur, "x", 1), ost);
            cur = adv(cur);
            rocke_b_sched_barrier(b, 0);
            frags(st, nullptr, a, bb);
            rocke_b_s_waitcnt(b, -1, 0, -1);
            rocke_b_sched_barrier(b, 0);
            bar(b, 1);
            /* the inputs land before the barrier that opens the next memory
             * phase: waited in the MFMA phase's last quarter */
            const int n_ = 2 * XT * KT;
            accs = mfmas(accs, a, bb, {[&]() { rocke_b_s_waitcnt(b, 0, -1, -1); }}, n_ - n_ / 4);
            rocke_b_sched_barrier(b, 0);
            return;
        }
        if(S5)
        {
            /* the input DMAs of step + 1 into the other stage at the start of
             * the memory phase; the weight DMAs of step + 2 stay in the MFMA
             * phase (second half) */
            dma_issue(prep(cur, "x", 1), ost);
            cur = adv(cur);
            rocke_b_sched_barrier(b, 0);
            frags(st, nullptr, a, bb);
            std::vector<Op> wops = prep(cur, "w", 2);
            rocke_b_s_waitcnt(b, NXI, 0, -1);
            rocke_b_sched_barrier(b, 0);
            bar(b, 1);
            std::vector<std::function<void()>> inter;
            inter.push_back([&]() { rocke_b_s_waitcnt(b, 0, -1, -1); });
            for(const Op& op : wops)
            {
                inter.push_back([&, op]() { dma_issue(std::vector<Op>(1, op), st); });
            }
            accs = mfmas(accs, a, bb, inter, (2 * XT * KT) / 2);
            rocke_b_sched_barrier(b, 0);
            return;
        }
        cur = adv(cur);
        rocke_b_sched_barrier(b, 0);
        frags(st, nullptr, a, bb);
        std::vector<Op> ops = prep(cur, "xw", 2);
        rocke_b_s_waitcnt(b, 0, 0, -1);
        rocke_b_sched_barrier(b, 0);
        bar(b, 1);
        std::vector<std::function<void()>> inter;
        for(const Op& op : ops)
        {
            inter.push_back([&, op]() { dma_issue(std::vector<Op>(1, op), st); });
        }
        accs = mfmas(accs, a, bb, inter, 0);
        rocke_b_sched_barrier(b, 0);
    };

    /* wt and c_tail kernels carry no step count (P2_STEPS 1) */
    const bool STEPS = !WT && !spec->c_tail && !SW;
    /* zero-first (T3_ZF: bk <= 128; the wider tiles spill) */
    const bool ZF = BK <= 128 && !SW;

    /* sw: the NT steps of one chunk, stage parity p0 at its first. */
    auto chunk_sw = [&](std::vector<V>& accs, Dict& cur, V p0, bool g1, bool last) {
        for(int tau = 0; tau < NT; ++tau)
        {
            V sp;
            if(CP)
            {
                sp = s_next(p0, tau);
            }
            else
            {
                sp = tau % 2 == 0 ? p0 : e.bxor(p0, c1);
            }
            /* an opaque copy per step: the stage's lane bases are formed in
             * the step */
            sp = opaque(b, sp, true);
            step(accs, cur, St{0, sp}, g1, Sw{true, tau, last});
        }
        if(CP)
        {
            return s_next(p0, NT);
        }
        return NT % 2 ? e.bxor(p0, c1) : p0;
    };

    /* sw: an item's plain chunks (a loop), then its last chunk; returns
     * accs + cur + the stage parity. */
    auto item_sw = [&](const Dict& cur0, V st0, V rnd, bool g1) {
        V nci;
        if(SP == 1)
        {
            nci = nch;
        }
        else
        {
            V pc = e.modi(tile_of(rnd), SP);
            V hi = e.divi(e.mul(e.add(pc, c1), nch), SP);
            nci = e.sub(hi, e.divi(e.mul(pc, nch), SP));
        }
        std::vector<std::string> it_names;
        std::vector<V> inits;
        for(int i = 0; i < nacc; ++i)
        {
            it_names.push_back("sa" + std::to_string(i));
            inits.push_back(zero);
        }
        for(int k = 0; k < NN; ++k)
        {
            it_names.push_back("sc_" + names[k]);
            inits.push_back(cur0.at(names[k]));
        }
        it_names.push_back("ssp");
        inits.push_back(st0);
        std::vector<V> res = e.for_iter(
            c0, e.sub(nci, c1), c1, it_names, inits, "chunk", [&](V, std::vector<V> lc) {
                std::vector<V> la(lc.begin(), lc.begin() + nacc);
                Dict lcur = unpack(lc, nacc);
                V lp = chunk_sw(la, lcur, lc.back(), g1, false);
                std::vector<V> out = la;
                std::vector<V> pc = pack(lcur);
                out.insert(out.end(), pc.begin(), pc.end());
                out.push_back(lp);
                return out;
            });
        if((int)res.size() != nacc + NN + 1)
        {
            return std::vector<V>();
        }
        std::vector<V> accs(res.begin(), res.begin() + nacc);
        Dict cur = unpack(res, nacc);
        V st = chunk_sw(accs, cur, res.back(), g1, true);
        std::vector<V> out = accs;
        std::vector<V> pc = pack(cur);
        out.insert(out.end(), pc.begin(), pc.end());
        out.push_back(st);
        return out;
    };

    /* All steps of an item that starts on stage p: pairs, then an odd tail
     * (ZF: the first step peeled, its MFMAs on C = 0). Returns accs + cur +
     * the next stage. */
    auto item_steps = [&](const std::vector<V>& accs0,
                          const Dict& cur0,
                          V steps,
                          int par,
                          bool g1,
                          const std::string& tag) {
        std::vector<V> accs = accs0;
        Dict cur = cur0;
        if(ZF)
        {
            accs.assign(nacc, (V)NULL);
            step(accs, cur, St{par, NULL}, g1, Sw{false, 0, false});
            steps = e.sub(steps, c1);
            par = 1 - par;
        }
        std::vector<std::string> it_names;
        std::vector<V> inits;
        for(int i = 0; i < nacc; ++i)
        {
            it_names.push_back(tag + "a" + std::to_string(i));
            inits.push_back(accs[i]);
        }
        for(int k = 0; k < NN; ++k)
        {
            it_names.push_back(tag + "c_" + names[k]);
            inits.push_back(cur.at(names[k]));
        }
        std::string iv = tag + "pair";
        std::vector<V> res = e.for_iter(
            c0, e.div(steps, c2), c1, it_names, inits, iv.c_str(), [&](V, std::vector<V> lc) {
                std::vector<V> la(lc.begin(), lc.begin() + nacc);
                Dict lcur = unpack(lc, nacc);
                step(la, lcur, St{par, NULL}, g1, Sw{false, 0, false});
                step(la, lcur, St{1 - par, NULL}, g1, Sw{false, 0, false});
                std::vector<V> pc = pack(lcur);
                la.insert(la.end(), pc.begin(), pc.end());
                return la;
            });
        if((int)res.size() != nacc + NN)
        {
            return std::vector<V>();
        }
        accs.assign(res.begin(), res.begin() + nacc);
        cur = unpack(res, nacc);
        V odd = e.eq(e.mod(steps, c2), c1);
        return if_else(
            odd,
            res_types,
            [&]() {
                std::vector<V> ta = accs;
                Dict tcur = cur;
                step(ta, tcur, St{par, NULL}, g1, Sw{false, 0, false});
                std::vector<V> pc = pack(tcur);
                ta.insert(ta.end(), pc.begin(), pc.end());
                ta.push_back(e.ci(1 - par));
                return ta;
            },
            [&]() {
                std::vector<V> out = accs;
                std::vector<V> pc = pack(cur);
                out.insert(out.end(), pc.begin(), pc.end());
                out.push_back(e.ci(par));
                return out;
            });
    };

    /* cold_pf, cursor walk (ds): all steps of an item, the stage a scalar
     * (step j reads stage j mod NST); ZF: the first step peeled. Returns accs
     * + cur + the next stage. */
    auto item_cp = [&](const std::vector<V>& accs0, const Dict& cur0, V steps, V st, bool g1) {
        std::vector<V> accs = accs0;
        Dict cur = cur0;
        st = opaque(b, st, true);
        if(ZF)
        {
            accs.assign(nacc, (V)NULL);
            step(accs, cur, St{0, st}, g1, Sw{false, 0, false});
            steps = e.sub(steps, c1);
            st = s_next(st, 1);
        }
        /* pairs of steps, then an odd tail */
        std::vector<std::string> it_names;
        std::vector<V> inits;
        for(int i = 0; i < nacc; ++i)
        {
            it_names.push_back("qa" + std::to_string(i));
            inits.push_back(accs[i]);
        }
        for(int k = 0; k < NN; ++k)
        {
            it_names.push_back("qc_" + names[k]);
            inits.push_back(cur.at(names[k]));
        }
        it_names.push_back("qst");
        inits.push_back(st);
        std::vector<V> res = e.for_iter(
            c0, e.div(steps, c2), c1, it_names, inits, "qpair", [&](V, std::vector<V> lc) {
                std::vector<V> la(lc.begin(), lc.begin() + nacc);
                Dict lcur = unpack(lc, nacc);
                V sp = opaque(b, lc.back(), true);
                step(la, lcur, St{0, sp}, g1, Sw{false, 0, false});
                sp = s_next(sp, 1);
                step(la, lcur, St{0, sp}, g1, Sw{false, 0, false});
                std::vector<V> pc = pack(lcur);
                la.insert(la.end(), pc.begin(), pc.end());
                la.push_back(s_next(sp, 1));
                return la;
            });
        if((int)res.size() != nacc + NN + 1)
        {
            return std::vector<V>();
        }
        accs.assign(res.begin(), res.begin() + nacc);
        cur = unpack(res, nacc);
        st = res.back();
        V odd = e.eq(e.mod(steps, c2), c1);
        return if_else(
            odd,
            res_types,
            [&]() {
                std::vector<V> ta = accs;
                Dict tcur = cur;
                step(ta, tcur, St{0, st}, g1, Sw{false, 0, false});
                std::vector<V> pc = pack(tcur);
                ta.insert(ta.end(), pc.begin(), pc.end());
                ta.push_back(s_next(st, 1));
                return ta;
            },
            [&]() {
                std::vector<V> out = accs;
                std::vector<V> pc = pack(cur);
                out.insert(out.end(), pc.begin(), pc.end());
                out.push_back(st);
                return out;
            });
    };

    /* the item's step count */
    auto steps_of = [&](V i) {
        Dict info = item_info(tile_of(i));
        V dr = e.sub(info["r1"], info["r0"]);
        V nrs = e.mul(dr, e.sub(info["s1"], info["s0"]));
        return e.mul(nrs, e.sub(info["ch1"], info["ch0"]));
    };

    auto run = [&](bool g1) {
        t_g1 = g1;
        t_rnd = c0;
        {
            /* the lane-derived LDS bases per group, from an opaque lane */
            lane_bases(opaque_lane(), &h_gran, h_xin, h_kw, &h_tab);
        }
        Dict cur = cursor_at(c0, true);
        if(SW)
        {
            dma_issue(dma_prep(cur, "xw", 0, true), St{0, NULL});
        }
        else
        {
            dma_issue(dma_prep(cur, "xw", -1, true), St{0, NULL});
        }
        if(TB2 && !g1)
        {
            /* group 0's rows of item 1 while it waits for group 1 at the
             * first barrier */
            e.if_(e.lt(c1, rounds), [&]() {
                V ln1 = opaque_lane();
                Dict info1 = item_info(tile_of(c1));
                build_tab(info1, ln1, e.divi(ln1, 8), NULL, c1);
            });
        }
        if(!SW)
        {
            cur = cur_adv(cur);
        }
        const int st1 = SW ? 1 : -1;
        if(CP)
        {
            /* cold_pf: both groups issue step 1 too; the wait leaves it in
             * flight (waited at the end of each group's first step) */
            std::vector<Op> ops1 = dma_prep(cur, "xw", st1, true);
            dma_issue(ops1, St{1, NULL});
            if(!SW)
            {
                /* the cursor walk: steps 2 .. LA - 1 too, the cursor then at
                 * step LA (each step issues the DMAs of step + LA) */
                for(int d = 2; d < LA; ++d)
                {
                    cur = cur_adv(cur);
                    dma_issue(dma_prep(cur, "xw", -1, true), St{d, NULL});
                }
                cur = cur_adv(cur);
            }
            const int left = (LA - 1) * (int)ops1.size();
            if(DS || TB2)
            {
                rocke_b_s_waitcnt(b, left, 0, -1);
            }
            else
            {
                rocke_b_s_waitcnt(b, left, -1, -1);
            }
            rocke_b_s_barrier_bare(b);
        }
        else if(g1 && !S6)
        {
            /* group 1's DMAs of step 1 before the first barrier: the wait
             * leaves them in flight */
            if(S5)
            {
                /* (step 1's inputs come at the first memory phase) */
                dma_issue(dma_prep(cur, "w", st1, true), St{1, NULL});
            }
            else
            {
                dma_issue(dma_prep(cur, "xw", st1, true), St{1, NULL});
            }
            /* (ds, T1_DB: LDS writes other waves read after the barrier) */
            const int n1 = S5 ? NWI : NXI + NWI;
            if(DS || TB2)
            {
                rocke_b_s_waitcnt(b, n1, 0, -1);
            }
            else
            {
                rocke_b_s_waitcnt(b, n1, -1, -1);
            }
            rocke_b_s_barrier_bare(b);
        }
        else
        {
            if(DS || TB2)
            {
                rocke_b_s_waitcnt(b, 0, 0, -1);
            }
            else
            {
                rocke_b_s_waitcnt(b, 0, -1, -1);
            }
            rocke_b_s_barrier_bare(b);
        }
        rocke_b_sched_barrier(b, 0);

        std::vector<std::string> o_names;
        std::vector<V> o_inits = pack(cur);
        for(int k = 0; k < NN; ++k)
        {
            o_names.push_back("o_" + names[k]);
        }
        o_names.push_back("o_st");
        o_inits.push_back(c0);
        if(STEPS)
        {
            o_names.push_back("o_steps");
            o_inits.push_back(steps_of(c0));
        }
        e.for_iter(c0, rounds, c1, o_names, o_inits, "rnd", [&](V rnd, std::vector<V> oc) {
            Dict ocur = unpack(oc, 0);
            V st = oc[NN];
            V t = tile_of(rnd);
            /* the item's step count comes with the round (STEPS) */
            V steps = NULL;
            if(SW)
            {
                steps = NULL;
            }
            else if(STEPS)
            {
                steps = oc[NN + 1];
            }
            else
            {
                steps = steps_of(rnd);
            }
            std::vector<V> accs(nacc, zero);
            t_rnd = rnd;
            std::vector<V> res;
            if(SW)
            {
                res = item_sw(ocur, st, rnd, g1);
            }
            else if(CP)
            {
                res = item_cp(accs, ocur, steps, st, g1);
            }
            else
            {
                res = if_else(
                    e.eq(st, c0),
                    res_types,
                    [&]() { return item_steps(accs, ocur, steps, 0, g1, "p0"); },
                    [&]() { return item_steps(accs, ocur, steps, 1, g1, "p1"); });
            }
            if((int)res.size() != nacc + NN + 1)
            {
                return std::vector<V>();
            }
            Dict ncur = unpack(res, nacc);
            /* T5_EARLY: the next item's step count before the epilogue */
            V nxt_steps = STEPS ? steps_of(e.add(rnd, c1)) : NULL;
            epilogue(std::vector<V>(res.begin(), res.begin() + nacc), t, rnd);
            rocke_b_sched_barrier(b, 0);
            if(TB2 && g1)
            {
                /* item rnd + 2's rows while this group idles, unless the
                 * cursor already crossed into it (it built them then) */
                V k2 = e.add(rnd, c2);
                V here = e.eq(ncur.at("i"), e.add(rnd, c1));
                V cond = e.land(here, e.lt(k2, rounds));
                e.if_(cond, [&]() {
                    build_tab_all(item_info(tile_of(k2)), k2);
                    rocke_b_s_waitcnt(b, -1, 0, -1);
                });
                rocke_b_sched_barrier(b, 0);
            }
            std::vector<V> out = pack(ncur);
            out.push_back(res.back());
            if(STEPS)
            {
                out.push_back(nxt_steps);
            }
            return out;
        });
        rocke_b_s_setprio(b, 0);
        rocke_b_s_barrier_bare(b); /* balance the barrier count */
    };

    auto groups = [&]() {
        rocke_if_else_t top = rocke_b_scf_if_else(b, e.eq(g, c0));
        if(top.then_region == NULL || top.else_region == NULL)
        {
            return false;
        }
        rocke_b_region_enter(b, top.then_region);
        run(false);
        rocke_b_region_leave(b);
        rocke_b_region_enter(b, top.else_region);
        run(true);
        rocke_b_region_leave(b);
        return true;
    };

    if(!spec->zl)
    {
        /* pf: the blocks past G prefetch the weights (without pf: groups()) */
        pf_split(b, spec, &P, G, nch, tid, [&]() { groups(); });
        return rocke_ir_builder_ok(b) ? b->kernel : NULL;
    }

    /* ---- zl: light zero units after the items ---- */
    /* blocks past G (the items alone fill fewer CUs) run no item */
    e.if_(e.lt(blk, G), [&]() { groups(); });
    V ZU = e.cdivi(NXP, kZlPx);
    V big = e.gei(TI, kPersist);
    V GL = e.smini(e.add(TI, ZU), kPersist);
    V xtra = e.sub(GL, G); /* 0 when big */
    /* light blocks (one item fewer): ds deals slot G - 1 - b in odd rounds,
     * so the heavy ones are b >= G - part (full odd) or b < part (even) */
    V pg = rocke_b_cmp_gt(b, part, c0);
    V uneven = e.select(big, pg, rocke_b_cmp_gt(b, xtra, c0));
    V lb = e.select(uneven, e.sub(G, part), G);
    V L = e.select(big, lb, e.select(uneven, xtra, G));
    V odd = e.eq(e.mod(full, c2), c1);
    V o_big = e.select(odd, blk, e.mod(e.add(blk, L), G));
    V bg = e.ge(blk, G);
    V bs = e.sub(blk, G);
    V o_sm = e.select(bg, bs, e.add(blk, xtra));
    V o = e.select(big, o_big, o_sm);
    V NB = e.select(big, G, GL);
    V E = e.select(uneven, e.ci(spec->zl), c0);
    V few = rocke_b_cmp_le(b, ZU, e.mul(L, E)); /* the light blocks' slack takes them all */
    V RZ = e.sub(ZU, e.mul(L, E));

    auto first_unit = [&](V o_) {
        V ol = e.smin(o_, L);
        V a = e.div(e.mul(ol, ZU), L);
        V oe = e.mul(ol, E);
        V bb = e.add(oe, e.div(e.mul(o_, RZ), NB));
        return e.select(few, a, bb);
    };
    V u0 = first_unit(o);
    V u1 = first_unit(e.add(o, c1));
    const int za0 = PORD[0].first, zb0 = PORD[0].second;
    const auto ZD = ds_zero_deltas(spec);
    V ln = opaque_lane();
    V pp = e.divi(ln, 8);
    V jg = e.modi(ln, 8);
    V nkc = e.cdivi(K, 64);
    V zs[4] = {c0, c0, c0, c0};
    V zv = rocke_b_vec_bitcast(b, rocke_b_vec_pack(b, zs, 4, i32_t), half8);
    rocke_for_t fu = rocke_b_scf_for(b, u0, u1, c1, "zu");
    if(fu.body == NULL)
    {
        return NULL;
    }
    rocke_b_region_enter(b, fu.body);
    {
        V u = fu.iv;
        V uz = e.muli(u, kZlPx);
        V xl = e.add(uz, e.add(e.muli(wave, 8), pp));
        V ok = e.lt(xl, NXP);
        V n = e.div(xl, hwq);
        V rem = e.sub(xl, e.mul(n, hwq));
        V qi = e.div(rem, Wq);
        V qj = e.sub(rem, e.mul(qi, Wq));
        V oh = e.addi(e.muli(qi, SDH), za0);
        V ow = e.addi(e.muli(qj, SDW), zb0);
        V no = e.mul(n, p_Ho);
        V op = e.add(e.mul(e.add(no, oh), p_Wo), ow);
        std::vector<std::pair<V, V>> zb;
        for(const auto& d : ZD)
        {
            V zh = e.lt(e.addi(oh, d.first), p_Ho);
            V zw = e.lt(e.addi(ow, d.second), p_Wo);
            V zok = e.land(ok, e.land(zh, zw));
            V da = e.ci(d.first);
            V dm = e.mul(da, p_Wo);
            V zp = e.add(op, e.addi(dm, d.second));
            V zk = e.mul(e.mul(zp, K), c2);
            V zo = e.add(zk, e.muli(jg, 16));
            zb.push_back(std::make_pair(zok, zo));
        }
        rocke_for_t fk = rocke_b_scf_for(b, c0, nkc, c1, "zk");
        if(fk.body != NULL)
        {
            rocke_b_region_enter(b, fk.body);
            V kc = fk.iv;
            V k64 = e.muli(kc, 64);
            V kok = e.lt(e.add(k64, e.muli(jg, 8)), K);
            V ko = e.muli(kc, 128);
            for(const auto& z : zb)
            {
                V zk = e.land(z.first, kok);
                V off = e.select(zk, e.add(z.second, ko), oob);
                rocke_dconv_buf_store_vN(b, bf16, d_rsrc, off, c0, zv, 4);
            }
            rocke_b_region_leave(b);
        }
    }
    rocke_b_region_leave(b);
    return rocke_ir_builder_ok(b) ? b->kernel : NULL;
}

rocke_kernel_def_t*
    build_flex(rocke_ir_builder_t* b, const rocke_fwd_flex_mfma_spec_t* spec, const char* arch)
{
    char reason[ROCKE_ERR_MSG_CAP];
    if(!rocke_fwd_flex_mfma_is_valid_spec(spec, arch, reason, sizeof reason))
    {
        std::string prefix = std::string("invalid FwdFlexMfmaSpec for ") + arch;
        fail_invalid(b, prefix.c_str(), reason);
        return NULL;
    }
    rocke_kernel_def_t* kernel = spec->cs == 4   ? build_cs4(b, spec, arch)
                                 : spec->cs == 2 ? build_cs2(b, spec, arch)
                                                 : build_main(b, spec, arch);
    if(kernel != NULL && (spec->rb & 1))
    {
        /* rb 1: the machine scheduler that minimises register pressure
         * (apply_codegen_policy(kernel, CodegenPolicy(ITERATIVE_MINREG))) */
        rocke_attr_set_str(b, &kernel->attrs, "scheduler_strategy", "iterative-minreg");
    }
    return kernel;
}

} // namespace

extern "C" rocke_kernel_def_t* rocke_build_fwd_flex_mfma(rocke_ir_builder_t* b,
                                                         const rocke_fwd_flex_mfma_spec_t* spec,
                                                         const char* arch)
{
    if(b == NULL || spec == NULL)
    {
        return NULL;
    }
    return build_flex(b, spec, arch ? arch : "gfx950");
}

extern "C" rocke_kernel_def_t* rocke_build_fwd_flex_mfma_new(rocke_ir_builder_t* b,
                                                             const rocke_fwd_flex_mfma_spec_t* spec,
                                                             const char* arch)
{
    return build_new(
        b,
        spec != NULL,
        "build_fwd_flex_mfma",
        [&](char* out, size_t cap) { return rocke_fwd_flex_mfma_kernel_name(spec, out, cap); },
        [&]() { return rocke_build_fwd_flex_mfma(b, spec, arch); });
}

extern "C" rocke_status_t rocke_fwd_flex_mfma_lower_to_llvm(const rocke_fwd_flex_mfma_spec_t* spec,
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
    return lower_to_llvm(
        spec != NULL,
        arch,
        flavor,
        out_ll,
        err,
        err_cap,
        "build_fwd_flex_mfma failed",
        [&](rocke_ir_builder_t* b) { return rocke_build_fwd_flex_mfma_new(b, spec, arch); });
}
