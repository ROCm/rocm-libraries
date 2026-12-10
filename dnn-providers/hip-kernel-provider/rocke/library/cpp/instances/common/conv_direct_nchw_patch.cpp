// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * conv_direct_nchw_patch.cpp -- C++ engine port of
 * library/kernels/common/conv_direct_nchw_patch.py: the native-NCHW "patch"
 * convolutions (build_direct_conv_nchw_patch_fwd / _dgrad / _wgrad).
 *
 * Every IR op (including each arith.constant) is emitted in the order the
 * Python builders emit it; see the byte-identity contract at the top of
 * rocke/instance_conv_direct_wgrad_internal.hpp (the `Em` helpers: at most
 * one emitting argument per call).
 */
#include "rocke/instance_conv_direct_nchw_patch.h"

#include <string.h>

#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "rocke/arch_target.h"
#include "rocke/helper_helper_rocke.helpers.spec.h" /* rocke_kernel_name_join */
#include "rocke/instance_conv_direct_grouped_internal.h" /* rocke_dconv_* */
#include "rocke/instance_conv_direct_wgrad_internal.hpp" /* Em, V, fail_invalid, build_new */

using rocke_dwg::Em;
using rocke_dwg::fail_invalid;
using rocke_dwg::problem_dtype_ok;
using rocke_dwg::problem_is_bf16;
using rocke_dwg::V;

namespace
{

constexpr int32_t kOobBase = 0x7F000000;
constexpr int kAt = 32; /* MFMA 32x32x8: output tile */
constexpr int kAk = 8; /* reduction depth of one MFMA */
constexpr int kFrag = 4; /* 16-bit elements per lane per operand */
constexpr int kWave = 64;

enum class Dir
{
    Fwd,
    Dgrad,
    Wgrad
};

long long cdivll(long long a, long long b)
{
    return (a + b - 1) / b;
}

int block_m(const rocke_direct_nchw_patch_spec_t* s)
{
    return s->waves_m * s->tm * kAt;
}

int block_n(const rocke_direct_nchw_patch_spec_t* s)
{
    return s->waves_n * s->tn * kAt;
}

int threads_per_block(const rocke_direct_nchw_patch_spec_t* s)
{
    return s->waves_m * s->waves_n * s->wave_size;
}

int acc_vgprs(const rocke_direct_nchw_patch_spec_t* s)
{
    return s->tm * s->tn * kAt * kAt / kWave;
}

bool is_dilated(const rocke_direct_conv_problem_t* p)
{
    return p->dil_h != 1 || p->dil_w != 1;
}

/* _PatchSpec._validate_common(). */
bool validate_common(const rocke_direct_nchw_patch_spec_t* s, char* reason, size_t cap)
{
    const rocke_direct_conv_problem_t* p = &s->problem;
    if(!problem_dtype_ok(p))
    {
        if(p->dtype == NULL)
        {
            rocke_spec_set_reason(reason, cap, "unsupported dtype None (16-bit storage only)");
        }
        else
        {
            rocke_spec_set_reasonf(
                reason, cap, "unsupported dtype '%s' (16-bit storage only)", p->dtype);
        }
        return false;
    }
    if(p->groups != 1)
    {
        rocke_spec_set_reason(reason, cap, "groups==1 only");
        return false;
    }
    if(is_dilated(p))
    {
        rocke_spec_set_reason(reason, cap, "no dilation");
        return false;
    }
    if(p->PAD < 0 || rocke_direct_conv_problem_pad_w(p) < 0)
    {
        rocke_spec_set_reason(reason, cap, "negative padding");
        return false;
    }
    if(s->wave_size != kWave)
    {
        rocke_spec_set_reason(reason, cap, "wave64 only");
        return false;
    }
    if((s->tm != 1 && s->tm != 2 && s->tm != 4) || (s->tn != 1 && s->tn != 2 && s->tn != 4))
    {
        rocke_spec_set_reason(reason, cap, "tm / tn must be 1, 2 or 4");
        return false;
    }
    if(s->waves_m < 1 || s->waves_n < 1 || threads_per_block(s) > 1024)
    {
        rocke_spec_set_reason(reason, cap, "waves_m x waves_n: 1 .. 16 waves");
        return false;
    }
    if(s->ku != 1 && s->ku != 2 && s->ku != 4)
    {
        rocke_spec_set_reason(reason, cap, "ku must be 1, 2 or 4");
        return false;
    }
    if(acc_vgprs(s) > 128)
    {
        rocke_spec_set_reasonf(
            reason, cap, "accumulators need %d registers per lane", acc_vgprs(s));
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
    if(big >= kOobBase)
    {
        rocke_spec_set_reason(reason, cap, "tensors must fit below the masked-access offset");
        return false;
    }
    return true;
}

bool validate_fwd(const rocke_direct_nchw_patch_spec_t* s, char* reason, size_t cap)
{
    if(!validate_common(s, reason, cap))
    {
        return false;
    }
    const rocke_direct_conv_problem_t* p = &s->problem;
    int S = p->stride;
    int pw = rocke_direct_conv_problem_pad_w(p);
    if(S % kFrag || p->KW % kFrag || pw % kFrag || p->W % kFrag)
    {
        rocke_spec_set_reason(reason,
                              cap,
                              "stride, KW, column padding and W must be multiples of 4 "
                              "(whole aligned 4-element patch runs)");
        return false;
    }
    if((p->cpg * p->KH * p->KW) % kAk)
    {
        rocke_spec_set_reason(reason, cap, "C * KH * KW must be a multiple of 8");
        return false;
    }
    return true;
}

bool validate_dgrad(const rocke_direct_nchw_patch_spec_t* s, char* reason, size_t cap)
{
    if(!validate_common(s, reason, cap))
    {
        return false;
    }
    const rocke_direct_conv_problem_t* p = &s->problem;
    int S = p->stride;
    int sh = rocke_direct_nchw_patch_row_step(p);
    int pw = rocke_direct_conv_problem_pad_w(p);
    if(S % kFrag || pw % kFrag || p->W % kFrag)
    {
        rocke_spec_set_reason(reason,
                              cap,
                              "stride, column padding and W must be multiples of 4 "
                              "(whole aligned 4-column dX runs)");
        return false;
    }
    if(S <= 0 || p->KW % S || (p->KW / S != 1 && p->KW / S != 2))
    {
        rocke_spec_set_reasonf(reason, cap, "KW %d must be 1 or 2 strides (%d)", p->KW, S);
        return false;
    }
    if(sh <= 0 || p->KH % sh || (p->KH / sh != 1 && p->KH / sh != 2))
    {
        rocke_spec_set_reasonf(
            reason, cap, "KH %d must be 1 or 2 row strides (%d; a 1-D row: H == 1)", p->KH, sh);
        return false;
    }
    if(p->kpg % kAk)
    {
        rocke_spec_set_reasonf(reason, cap, "K %d must be a multiple of 8", p->kpg);
        return false;
    }
    return true;
}

bool validate_wgrad(const rocke_direct_nchw_patch_spec_t* s, char* reason, size_t cap)
{
    if(!validate_common(s, reason, cap))
    {
        return false;
    }
    const rocke_direct_conv_problem_t* p = &s->problem;
    if(p->kpg % kFrag)
    {
        rocke_spec_set_reasonf(reason, cap, "K %d must be a multiple of 4", p->kpg);
        return false;
    }
    if(s->target_blocks < 1)
    {
        rocke_spec_set_reason(reason, cap, "target_blocks >= 1");
        return false;
    }
    if(rocke_direct_nchw_patch_wgrad_workspace_bytes(s) >= kOobBase)
    {
        rocke_spec_set_reason(reason, cap, "partial-slot workspace must fit below 2 GiB");
        return false;
    }
    return true;
}

/* _is_valid(spec, arch). */
bool is_valid(
    Dir dir, const rocke_direct_nchw_patch_spec_t* s, const char* arch, char* reason, size_t cap)
{
    if(s == NULL)
    {
        rocke_spec_set_reason(reason, cap, "null spec");
        return false;
    }
    if(arch == NULL)
    {
        arch = "gfx950";
    }
    const rocke_arch_target_t* target = rocke_arch_target_from_gfx(arch);
    if(target == NULL)
    {
        rocke_spec_set_reasonf(reason, cap, "unknown arch %s", arch);
        return false;
    }
    bool ok = dir == Dir::Fwd     ? validate_fwd(s, reason, cap)
              : dir == Dir::Dgrad ? validate_dgrad(s, reason, cap)
                                  : validate_wgrad(s, reason, cap);
    if(!ok)
    {
        return false;
    }
    const char* ab = problem_is_bf16(&s->problem) ? "bf16" : "f16";
    if(!rocke_mma_catalog_has_shape(&target->mma, "mma", ab, ab, "fp32", kAt, kAt, kAk))
    {
        rocke_spec_set_reasonf(reason, cap, "missing mfma 32x32x8 %s on %s", ab, arch);
        return false;
    }
    if(s->wave_size != target->wave_size)
    {
        rocke_spec_set_reason(reason, cap, "wave size mismatch");
        return false;
    }
    if(threads_per_block(s) > rocke_arch_max_threads_per_block(target))
    {
        rocke_spec_set_reason(reason, cap, "too many threads for arch");
        return false;
    }
    return true;
}

rocke_status_t kernel_name(Dir dir, const rocke_direct_nchw_patch_spec_t* s, char* out, size_t cap)
{
    if(s == NULL)
    {
        return ROCKE_ERR_VALUE;
    }
    const rocke_direct_conv_problem_t* p = &s->problem;
    int pw = rocke_direct_conv_problem_pad_w(p);
    char f[64], pwb[32], t[32], w[32], ku[32], c[32], tb[32];
    snprintf(f, sizeof f, "f%dx%ds%dp%d", p->KH, p->KW, p->stride, p->PAD);
    pwb[0] = '\0';
    if(pw != p->PAD)
    {
        snprintf(pwb, sizeof pwb, "pw%d", pw);
    }
    snprintf(t, sizeof t, "t%dx%d", s->tm, s->tn);
    snprintf(w, sizeof w, "w%dx%d", s->waves_m, s->waves_n);
    snprintf(ku, sizeof ku, "ku%d", s->ku);
    std::vector<const char*> parts = {f, pwb, t, w, ku};
    if(dir == Dir::Wgrad)
    {
        snprintf(c, sizeof c, "c%d", p->cpg);
        snprintf(tb, sizeof tb, "tb%d", s->target_blocks);
        parts.push_back(c);
        parts.push_back(tb);
    }
    parts.push_back(problem_is_bf16(p) ? "bf16" : "");
    return rocke_kernel_name_join(
        s->name ? s->name : "", parts.data(), parts.size(), NULL, NULL, 0, out, cap, NULL);
}

rocke_direct_nchw_patch_spec_t spec_default(const char* name, int ku)
{
    rocke_direct_nchw_patch_spec_t s;
    memset(&s, 0, sizeof(s));
    s.problem = rocke_direct_conv_problem_default();
    s.tm = 2;
    s.tn = 2;
    s.waves_m = 2;
    s.waves_n = 2;
    s.ku = ku;
    s.wave_size = 64;
    s.name = name;
    s.target_blocks = 1024;
    return s;
}

/* class _Ctx: the IR helpers of one patch kernel. */
struct Ctx
{
    rocke_ir_builder_t* b;
    Em e;
    bool bf16;
    const rocke_type_t* io;
    const rocke_direct_nchw_patch_spec_t* spec;
    V c0, oob, wm, wn, lo, hi;

    Ctx(rocke_ir_builder_t* bb, const rocke_direct_nchw_patch_spec_t* s)
        : b(bb)
        , e{bb}
        , spec(s)
    {
        bf16 = problem_is_bf16(&s->problem);
        io = rocke_dconv_io_type(b, s->problem.dtype);
        c0 = e.ci(0);
        oob = e.ci(kOobBase);
        V tid = rocke_b_thread_id_x(b);
        V lane = e.modi(tid, kWave);
        V wave = e.divi(tid, kWave);
        wm = e.divi(wave, s->waves_n);
        wn = e.modi(wave, s->waves_n);
        lo = e.modi(lane, kAt);
        hi = e.divi(lane, kAt);
    }

    V ci(int64_t v) const
    {
        return e.ci(v);
    }

    V cdiv(V a, int d) const
    {
        return e.cdivi(a, d);
    }

    V in_range(V x, V n) const
    {
        V g = e.ge(x, c0);
        V l = e.lt(x, n);
        return e.land(g, l);
    }

    std::pair<V, V> wave_origin(V t_m, V t_n) const
    {
        V a1 = e.muli(t_m, block_m(spec));
        V a2 = e.muli(wm, spec->tm * kAt);
        V m_w = e.add(a1, a2);
        V b1 = e.muli(t_n, block_n(spec));
        V b2 = e.muli(wn, spec->tn * kAt);
        V n_w = e.add(b1, b2);
        return {m_w, n_w};
    }

    /* Four consecutive elements (one aligned 8-byte load), zero if not ok. */
    V load4(V rsrc, V elem, V ok) const
    {
        V t = e.muli(elem, 2);
        V voff = e.select(ok, t, oob);
        return rocke_dconv_buf_load_vN(b, bf16, rsrc, voff, c0, 2);
    }

    /* Four elements, one 16-bit load each (zero where not ok). */
    V gather4(V rsrc, const std::vector<V>& elems, const std::vector<V>& oks) const
    {
        std::vector<V> comps;
        for(size_t i = 0; i < elems.size(); ++i)
        {
            V t = e.muli(elems[i], 2);
            V voff = e.select(oks[i], t, oob);
            comps.push_back(bf16 ? rocke_b_buffer_load_bf16(b, rsrc, voff, c0)
                                 : rocke_b_buffer_load_f16(b, rsrc, voff, c0));
        }
        return rocke_b_vec_pack(b, comps.data(), (int)comps.size(), io);
    }

    V mfma(V a, V bv, V acc) const
    {
        return bf16 ? rocke_b_mfma_f32_32x32x8_bf16(b, a, bv, acc)
                    : rocke_b_mfma_f32_32x32x8_f16(b, a, bv, acc);
    }

    using Frag = std::pair<std::vector<V>, std::vector<V>>;

    void mfmas(std::vector<V>& accs, const std::vector<Frag>& frags) const
    {
        int tn = spec->tn;
        for(const Frag& f : frags)
        {
            for(size_t i = 0; i < f.first.size(); ++i)
            {
                for(size_t j = 0; j < f.second.size(); ++j)
                {
                    size_t ix = i * tn + j;
                    accs[ix] = mfma(f.first[i], f.second[j], accs[ix]);
                }
            }
        }
    }

    /* Four consecutive 16-bit outputs: one 8-byte store when `full`, else
     * scalar() -> [(ok, elem)] per element. Returns false on a builder error. */
    bool store4(V rsrc,
                V elem,
                V full,
                const std::vector<V>& comps,
                const std::function<std::vector<std::pair<V, V>>()>& scalar) const
    {
        rocke_if_else_t br = rocke_b_scf_if_else(b, full);
        if(br.then_region == NULL || br.else_region == NULL)
        {
            return false;
        }
        rocke_b_region_enter(b, br.then_region);
        {
            V off = e.muli(elem, 2);
            V vec = rocke_b_vec_pack(b, comps.data(), (int)comps.size(), io);
            rocke_dconv_buf_store_vN(b, bf16, rsrc, off, c0, vec, 2);
        }
        rocke_b_region_leave(b);
        rocke_b_region_enter(b, br.else_region);
        {
            std::vector<std::pair<V, V>> sc = scalar();
            for(size_t i = 0; i < sc.size(); ++i)
            {
                V t = e.muli(sc[i].second, 2);
                V o = e.select(sc[i].first, t, oob);
                if(bf16)
                {
                    rocke_b_buffer_store_bf16(b, rsrc, o, c0, comps[i]);
                }
                else
                {
                    rocke_b_buffer_store_f16(b, rsrc, o, c0, comps[i]);
                }
            }
        }
        rocke_b_region_leave(b);
        return true;
    }
};

std::vector<std::string> acc_names(const std::string& prefix, int n)
{
    std::vector<std::string> out;
    for(int i = 0; i < n; ++i)
    {
        out.push_back(prefix + std::to_string(i));
    }
    return out;
}

/* Python b.add(base, b.add(ci(c), x.lo)): lane lo's row / column of an MFMA
 * tile at offset c. */
V lane_at(const Ctx& x, V base, int c)
{
    V k = x.ci(c);
    V t = x.e.add(k, x.lo);
    return x.e.add(base, t);
}

/* Python b.add(base, b.add(ci(c), b.mul(x.hi, ci(4)))): the first of a lane's
 * four accumulator rows of quad q (c = tile offset + 8 q). */
V quad_at(const Ctx& x, V base, int c)
{
    V k = x.ci(c);
    V h4 = x.e.muli(x.hi, kFrag);
    V t = x.e.add(k, h4);
    return x.e.add(base, t);
}

/* Python b.add(b.mul(iv, ci(STEP)), b.mul(x.hi, ci(4))): the lane's first
 * reduction index of loop iteration iv. */
V step_origin(const Ctx& x, V iv, int step)
{
    V a = x.e.muli(iv, step);
    V h4 = x.e.muli(x.hi, kFrag);
    return x.e.add(a, h4);
}

/* ------------------------------------------------------------------ fwd */
rocke_kernel_def_t* build_fwd(rocke_ir_builder_t* b, const rocke_direct_nchw_patch_spec_t* spec)
{
    const rocke_direct_conv_problem_t* p = &spec->problem;
    const int KH = p->KH, KW = p->KW, S = p->stride, PH = p->PAD;
    const int PW = rocke_direct_conv_problem_pad_w(p);
    const int KHW = KH * KW;
    const int TM = spec->tm, TN = spec->tn, KU = spec->ku;
    const int STEP = kAk * KU;

    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", threads_per_block(spec));
    Ctx x(b, spec);
    const Em& e = x.e;
    V c0 = x.c0;
    V c1 = x.ci(1);
    rocke_dconv_params_t params;
    rocke_dconv_emit_params(b, &params, "fwd", x.io);
    V H = params.p_Hi, W = params.p_Wi;
    V Ho = params.p_Ho, Wo = params.p_Wo;
    V C = params.p_total_c, K = params.p_total_k;
    V x_rsrc = rocke_b_buffer_rsrc(b, params.A, params.A_bytes);
    V w_rsrc = rocke_b_buffer_rsrc(b, params.Bp, params.B_bytes);
    V y_rsrc = rocke_b_buffer_rsrc(b, params.D, params.D_bytes);
    V HW = e.mul(H, W);
    V HoWo = e.mul(Ho, Wo);
    V M = e.mul(params.p_N, HoWo);
    V RED = e.muli(C, KHW);

    /* k tile fastest: neighbouring workgroups read the same X patches. */
    V tiles_n = x.cdiv(K, block_n(spec));
    V bid = rocke_b_block_id_x(b);
    V t_m = e.div(bid, tiles_n);
    V t_n = e.mod(bid, tiles_n);
    std::pair<V, V> mn = x.wave_origin(t_m, t_n);
    V m_w = mn.first, n_w = mn.second;

    struct Dec
    {
        V n_img, ho, wo;
    };
    auto decode = [&](V m) -> Dec {
        V n_img = e.div(m, HoWo);
        V rem = e.mod(m, HoWo);
        V ho = e.div(rem, Wo);
        V wo = e.mod(rem, Wo);
        return {n_img, ho, wo};
    };

    struct Row
    {
        V valid, h0, w0, xb;
    };
    std::vector<Row> rows; /* (valid, h0, w0, X element of tap (0, 0, 0)) */
    for(int i = 0; i < TM; ++i)
    {
        V m = lane_at(x, m_w, i * kAt);
        Dec d = decode(m);
        V h0a = e.muli(d.ho, S);
        V h0 = e.subi(h0a, PH);
        V w0a = e.muli(d.wo, S);
        V w0 = e.subi(w0a, PW);
        V chw = e.mul(C, HW);
        V xb1 = e.mul(d.n_img, chw);
        V xb2 = e.mul(h0, W);
        V xb3 = e.add(xb2, w0);
        V xb = e.add(xb1, xb3);
        V valid = e.lt(m, M);
        rows.push_back({valid, h0, w0, xb});
    }
    struct Col
    {
        V valid, k, wb;
    };
    std::vector<Col> cols; /* (valid, k, W element of (k, 0)) */
    for(int j = 0; j < TN; ++j)
    {
        V k = lane_at(x, n_w, j * kAt);
        V kv = e.lt(k, K);
        V wb = e.mul(k, RED);
        cols.push_back({kv, k, wb});
    }

    V zero = rocke_b_zero_vec_f32(b, kAt * kAt / kWave);
    V n_iter = x.cdiv(RED, STEP);
    std::vector<V> inits((size_t)(TM * TN), zero);
    std::vector<V> accs = e.for_iter(c0,
                                     n_iter,
                                     c1,
                                     acc_names("acc", TM * TN),
                                     inits,
                                     "red_it",
                                     [&](V it, std::vector<V> carried) {
                                         std::vector<V> acc = carried;
                                         V g0 = step_origin(x, it, STEP);
                                         std::vector<Ctx::Frag> frags;
                                         for(int u = 0; u < KU; ++u)
                                         {
                                             /* This lane's four reduction elements: (c, r, kw .. kw + 3). */
                                             V g = u ? e.addi(g0, u * kAk) : g0;
                                             V gv = e.lt(g, RED);
                                             V c = e.divi(g, KHW);
                                             V rr = e.modi(g, KHW);
                                             V r = KH > 1 ? e.divi(rr, KW) : c0;
                                             V kw = KH > 1 ? e.modi(rr, KW) : rr;
                                             V ro1 = e.mul(c, HW);
                                             V ro2 = e.mul(r, W);
                                             V ro3 = e.add(ro2, kw);
                                             V roff = e.add(ro1, ro3);
                                             std::vector<V> a_fr;
                                             for(const Row& row : rows)
                                             {
                                                 V ok1 = e.land(row.valid, gv);
                                                 V hr = e.add(row.h0, r);
                                                 V okh = x.in_range(hr, H);
                                                 V wk = e.add(row.w0, kw);
                                                 V okw = x.in_range(wk, W);
                                                 V ok2 = e.land(okh, okw);
                                                 V ok = e.land(ok1, ok2);
                                                 V el = e.add(row.xb, roff);
                                                 a_fr.push_back(x.load4(x_rsrc, el, ok));
                                             }
                                             std::vector<V> b_fr;
                                             for(const Col& col : cols)
                                             {
                                                 V el = e.add(col.wb, g);
                                                 V ok = e.land(col.valid, gv);
                                                 b_fr.push_back(x.load4(w_rsrc, el, ok));
                                             }
                                             frags.push_back({a_fr, b_fr});
                                         }
                                         x.mfmas(acc, frags);
                                         return acc;
                                     });
    if(accs.size() != (size_t)(TM * TN))
    {
        return NULL;
    }

    /* ---- epilogue: NKHW; a lane holds 4 consecutive positions of one k ---- */
    V wo4_a = e.modi(Wo, kFrag);
    V wo4 = e.eq(wo4_a, c0);
    for(int i = 0; i < TM; ++i)
    {
        for(int j = 0; j < TN; ++j)
        {
            const Col& col = cols[(size_t)j];
            V vals = rocke_dconv_trunc_f32(b, x.bf16, accs[(size_t)(i * TN + j)]);
            for(int q = 0; q < 4; ++q)
            {
                V mq = quad_at(x, m_w, i * kAt + q * 8);
                Dec d = decode(mq);
                auto y_el = [&](const Dec& dd) -> V {
                    V a1 = e.mul(dd.n_img, K);
                    V a2 = e.add(a1, col.k);
                    V a3 = e.mul(a2, HoWo);
                    V b1 = e.mul(dd.ho, Wo);
                    V b2 = e.add(b1, dd.wo);
                    return e.add(a3, b2);
                };
                V f1 = e.land(col.valid, wo4);
                V m3 = e.addi(mq, 3);
                V f2 = e.lt(m3, M);
                V w3 = e.addi(d.wo, 3);
                V f3 = e.lt(w3, Wo);
                V f4 = e.land(f2, f3);
                V full = e.land(f1, f4);
                std::vector<V> comps;
                for(int ee = 0; ee < 4; ++ee)
                {
                    comps.push_back(rocke_b_vec_extract(b, vals, 4 * q + ee));
                }
                V el = y_el(d);
                auto scalar = [&]() {
                    std::vector<std::pair<V, V>> out;
                    for(int ee = 0; ee < 4; ++ee)
                    {
                        V me = ee ? e.addi(mq, ee) : mq;
                        V lt = e.lt(me, M);
                        V ok = e.land(col.valid, lt);
                        Dec de = decode(me);
                        out.push_back({ok, y_el(de)});
                    }
                    return out;
                };
                if(!x.store4(y_rsrc, el, full, comps, scalar))
                {
                    return NULL;
                }
            }
        }
    }
    return rocke_ir_builder_ok(b) ? b->kernel : NULL;
}

/* ---------------------------------------------------------------- dgrad */
rocke_kernel_def_t* build_dgrad(rocke_ir_builder_t* b, const rocke_direct_nchw_patch_spec_t* spec)
{
    const rocke_direct_conv_problem_t* p = &spec->problem;
    const int KH = p->KH, KW = p->KW, S = p->stride, PH = p->PAD;
    const int PW = rocke_direct_conv_problem_pad_w(p);
    const int SH = rocke_direct_nchw_patch_row_step(p);
    const int MH = KH / SH, MW = KW / S;
    const int NQ = SH * S; /* phases per channel */
    const int TM = spec->tm, TN = spec->tn, KU = spec->ku;
    const int STEP = kAk * KU;

    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", threads_per_block(spec));
    Ctx x(b, spec);
    const Em& e = x.e;
    V c0 = x.c0;
    V c1 = x.ci(1);
    rocke_dconv_params_t params;
    rocke_dconv_emit_params(b, &params, "fwd", x.io);
    V H = params.p_Hi, W = params.p_Wi;
    V Ho = params.p_Ho, Wo = params.p_Wo;
    V C = params.p_total_c, K = params.p_total_k;
    V dy_rsrc = rocke_b_buffer_rsrc(b, params.A, params.A_bytes);
    V w_rsrc = rocke_b_buffer_rsrc(b, params.Bp, params.B_bytes);
    V dx_rsrc = rocke_b_buffer_rsrc(b, params.D, params.D_bytes);
    V HoWo = e.mul(Ho, Wo);
    V hp = e.addi(H, PH);
    V Hq = SH > 1 ? x.cdiv(hp, SH) : hp;
    V wp = e.addi(W, PW);
    V Wq = x.cdiv(wp, S);
    V HqWq = e.mul(Hq, Wq);
    V NC = e.muli(C, NQ);
    V MP = e.mul(params.p_N, HqWq);

    /* Row (channel-phase) tile fastest: neighbouring workgroups read the same
     * dY positions. */
    V tiles_m = x.cdiv(NC, block_m(spec));
    V bid = rocke_b_block_id_x(b);
    V t_m = e.mod(bid, tiles_m);
    V t_n = e.div(bid, tiles_m);
    std::pair<V, V> mn = x.wave_origin(t_m, t_n);
    V m_w = mn.first, n_w = mn.second;

    struct RowDec
    {
        V c, qh, qw;
    };
    auto decode_row = [&](V j) -> RowDec {
        V c = e.divi(j, NQ);
        V q = e.modi(j, NQ);
        V qh = e.divi(q, S);
        V qw = e.modi(q, S);
        return {c, qh, qw};
    };

    std::vector<std::pair<int, int>> shifts;
    for(int ah = 0; ah < MH; ++ah)
    {
        for(int aw = 0; aw < MW; ++aw)
        {
            shifts.push_back({ah, aw});
        }
    }
    struct Row
    {
        V valid;
        std::vector<V> wr; /* W' element of (row, shift, k = 0) */
    };
    std::vector<Row> rows;
    for(int i = 0; i < TM; ++i)
    {
        V j = lane_at(x, m_w, i * kAt);
        RowDec d = decode_row(j);
        std::vector<V> wr;
        for(const auto& sh : shifts)
        {
            V r = sh.first ? e.addi(d.qh, sh.first * SH) : d.qh;
            V s = sh.second ? e.addi(d.qw, sh.second * S) : d.qw;
            V a1 = e.muli(d.c, KH);
            V a2 = e.add(a1, r);
            V a3 = e.muli(a2, KW);
            V a4 = e.add(a3, s);
            wr.push_back(e.mul(a4, K));
        }
        V valid = e.lt(j, NC);
        rows.push_back({valid, wr});
    }
    struct Col
    {
        V pv, n_img, ih, iw;
        std::vector<std::pair<V, V>> per; /* (ok, dY element of k = 0) per shift */
    };
    std::vector<Col> cols;
    for(int jj = 0; jj < TN; ++jj)
    {
        V pp = lane_at(x, n_w, jj * kAt);
        V pv = e.lt(pp, MP);
        V n_img = e.div(pp, HqWq);
        V rem = e.mod(pp, HqWq);
        V ih = e.div(rem, Wq);
        V iw = e.mod(rem, Wq);
        std::vector<std::pair<V, V>> per;
        for(const auto& sh : shifts)
        {
            V ho = sh.first ? e.subi(ih, sh.first) : ih;
            V wo = sh.second ? e.subi(iw, sh.second) : iw;
            V okh = x.in_range(ho, Ho);
            V okw = x.in_range(wo, Wo);
            V ok1 = e.land(okh, okw);
            V okp = e.land(pv, ok1);
            V khw = e.mul(K, HoWo);
            V el1 = e.mul(n_img, khw);
            V el2 = e.mul(ho, Wo);
            V el3 = e.add(el2, wo);
            V el = e.add(el1, el3);
            per.push_back({okp, el});
        }
        cols.push_back({pv, n_img, ih, iw, per});
    }

    std::vector<V> accs;
    for(int i = 0; i < TM * TN; ++i)
    {
        accs.push_back(rocke_b_zero_vec_f32(b, kAt * kAt / kWave));
    }
    V n_iter = x.cdiv(K, STEP);
    for(size_t si = 0; si < shifts.size(); ++si)
    {
        std::string pre = "acc" + std::to_string(si) + "_";
        std::string iv = "k_it" + std::to_string(si);
        accs = e.for_iter(c0,
                          n_iter,
                          c1,
                          acc_names(pre, TM * TN),
                          accs,
                          iv.c_str(),
                          [&](V it, std::vector<V> carried) {
                              std::vector<V> acc = carried;
                              V k0 = step_origin(x, it, STEP);
                              std::vector<Ctx::Frag> frags;
                              for(int u = 0; u < KU; ++u)
                              {
                                  V k = u ? e.addi(k0, u * kAk) : k0;
                                  V kv = e.lt(k, K); /* K % 8 == 0: all four or none */
                                  std::vector<V> a_fr;
                                  for(const Row& row : rows)
                                  {
                                      V el = e.add(row.wr[si], k);
                                      V ok = e.land(row.valid, kv);
                                      a_fr.push_back(x.load4(w_rsrc, el, ok));
                                  }
                                  std::vector<V> b_fr;
                                  for(const Col& col : cols)
                                  {
                                      V ok = e.land(col.per[si].first, kv);
                                      std::vector<V> els;
                                      for(int ee = 0; ee < kFrag; ++ee)
                                      {
                                          V ke = e.addi(k, ee);
                                          V kk = e.mul(ke, HoWo);
                                          els.push_back(e.add(col.per[si].second, kk));
                                      }
                                      std::vector<V> oks((size_t)kFrag, ok);
                                      b_fr.push_back(x.gather4(dy_rsrc, els, oks));
                                  }
                                  frags.push_back({a_fr, b_fr});
                              }
                              x.mfmas(acc, frags);
                              return acc;
                          });
        if(accs.size() != (size_t)(TM * TN))
        {
            return NULL;
        }
    }

    /* ---- epilogue: NCHW; a lane holds 4 consecutive qw (dX columns) ---- */
    V w4_a = e.modi(W, kFrag);
    V w4 = e.eq(w4_a, c0);

    auto dx_at = [&](V n_img, V c, V h, V w) -> V {
        V a1 = e.mul(n_img, C);
        V a2 = e.add(a1, c);
        V hw = e.mul(H, W);
        V a3 = e.mul(a2, hw);
        V b1 = e.mul(h, W);
        V b2 = e.add(b1, w);
        return e.add(a3, b2);
    };

    for(int i = 0; i < TM; ++i)
    {
        for(int jj = 0; jj < TN; ++jj)
        {
            const Col& col = cols[(size_t)jj];
            V vals = rocke_dconv_trunc_f32(b, x.bf16, accs[(size_t)(i * TN + jj)]);
            for(int q = 0; q < 4; ++q)
            {
                V jq = quad_at(x, m_w, i * kAt + q * 8);
                auto hw = [&](V j) -> RowDec {
                    RowDec d = decode_row(j);
                    V h1 = e.muli(col.ih, SH);
                    V h2 = e.add(h1, d.qh);
                    V h = e.subi(h2, PH);
                    V w1 = e.muli(col.iw, S);
                    V w2 = e.add(w1, d.qw);
                    V w = e.subi(w2, PW);
                    return {d.c, h, w};
                };
                RowDec chw = hw(jq);
                V f1 = e.land(col.pv, w4);
                V f2 = e.lt(jq, NC);
                V f3 = e.land(f1, f2);
                V f4 = x.in_range(chw.qh, H);
                V f5 = e.ge(chw.qw, c0);
                V w3 = e.addi(chw.qw, kFrag - 1);
                V f6 = e.lt(w3, W);
                V f7 = e.land(f5, f6);
                V f8 = e.land(f4, f7);
                V full = e.land(f3, f8);
                std::vector<V> comps;
                for(int ee = 0; ee < 4; ++ee)
                {
                    comps.push_back(rocke_b_vec_extract(b, vals, 4 * q + ee));
                }
                V el = dx_at(col.n_img, chw.c, chw.qh, chw.qw);
                auto scalar = [&]() {
                    std::vector<std::pair<V, V>> out;
                    for(int ee = 0; ee < 4; ++ee)
                    {
                        V je = ee ? e.addi(jq, ee) : jq;
                        RowDec de = hw(je);
                        V o1 = e.lt(je, NC);
                        V o2 = e.land(col.pv, o1);
                        V o3 = x.in_range(de.qh, H);
                        V o4 = x.in_range(de.qw, W);
                        V o5 = e.land(o3, o4);
                        V ok = e.land(o2, o5);
                        out.push_back({ok, dx_at(col.n_img, de.c, de.qh, de.qw)});
                    }
                    return out;
                };
                if(!x.store4(dx_rsrc, el, full, comps, scalar))
                {
                    return NULL;
                }
            }
        }
    }
    return rocke_ir_builder_ok(b) ? b->kernel : NULL;
}

/* ---------------------------------------------------------------- wgrad */
rocke_kernel_def_t* build_wgrad(rocke_ir_builder_t* b, const rocke_direct_nchw_patch_spec_t* spec)
{
    const rocke_direct_conv_problem_t* p = &spec->problem;
    const int KH = p->KH, KW = p->KW, S = p->stride, PH = p->PAD;
    const int PW = rocke_direct_conv_problem_pad_w(p);
    const int KHW = KH * KW;
    const int CB = p->cpg; /* baked */
    const int T = rocke_direct_nchw_patch_wgrad_taps(spec);
    const int TM = spec->tm, TN = spec->tn, KU = spec->ku;
    const int STEP = kAk * KU;

    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", threads_per_block(spec));
    Ctx x(b, spec);
    const Em& e = x.e;
    V c0 = x.c0;
    V c1 = x.ci(1);
    rocke_dconv_params_t params;
    rocke_dconv_emit_params(b, &params, "wgrad", x.io);
    V H = params.p_Hi, W = params.p_Wi;
    V Ho = params.p_Ho, Wo = params.p_Wo;
    V K = params.p_total_k;
    V dy_rsrc = rocke_b_buffer_rsrc(b, params.A, params.A_bytes);
    V x_rsrc = rocke_b_buffer_rsrc(b, params.Bp, params.B_bytes);
    V ws_rsrc = rocke_b_buffer_rsrc(b, params.D, params.D_bytes);

    /* Partitions over the N * Ho (image, output row) rows: as n_partitions(). */
    V tiles_m = x.cdiv(K, block_m(spec));
    const int TILES_N = (int)cdivll(T, block_n(spec));
    V tiles = e.muli(tiles_m, TILES_N);
    V R = e.mul(params.p_N, Ho);
    V tb = x.ci(spec->target_blocks);
    V pa1 = e.div(tb, tiles);
    V pa2 = e.smin(pa1, R);
    V parts = e.smax(pa2, c1);
    V bid = rocke_b_block_id_x(b);
    V tile = e.mod(bid, tiles);
    V part = e.div(bid, tiles);
    V t_m = e.divi(tile, TILES_N);
    V t_n = e.modi(tile, TILES_N);
    std::pair<V, V> mn = x.wave_origin(t_m, t_n);
    V m_w = mn.first, n_w = mn.second;
    V rl1 = e.mul(part, R);
    V r_lo = e.div(rl1, parts);
    V rh1 = e.add(part, c1);
    V rh2 = e.mul(rh1, R);
    V r_hi = e.div(rh2, parts);

    std::vector<std::pair<V, V>> ks; /* (valid, k) */
    for(int i = 0; i < TM; ++i)
    {
        V k = lane_at(x, m_w, i * kAt);
        V kv = e.lt(k, K);
        ks.push_back({kv, k});
    }
    struct Tap
    {
        V valid, t, c, r, kw;
    };
    std::vector<Tap> taps;
    for(int j = 0; j < TN; ++j)
    {
        V t = lane_at(x, n_w, j * kAt);
        V c = e.divi(t, KHW);
        V rr = e.modi(t, KHW);
        V r = KH > 1 ? e.divi(rr, KW) : c0;
        V kw = KH > 1 ? e.modi(rr, KW) : rr;
        V tv = e.lti(t, T);
        taps.push_back({tv, t, c, r, kw});
    }

    V zero = rocke_b_zero_vec_f32(b, kAt * kAt / kWave);
    V n_wc = x.cdiv(Wo, STEP);
    std::vector<V> inits((size_t)(TM * TN), zero);
    bool ok_all = true;
    std::vector<V> accs
        = e.for_iter(r_lo,
                     r_hi,
                     c1,
                     acc_names("acc", TM * TN),
                     inits,
                     "row",
                     [&](V row, std::vector<V> carried) {
                         V n_img = e.div(row, Ho);
                         V ho = e.mod(row, Ho);
                         std::vector<std::pair<V, V>> a_rows;
                         for(const auto& kk : ks)
                         {
                             V a1 = e.mul(n_img, K);
                             V a2 = e.add(a1, kk.second);
                             V a3 = e.mul(a2, Ho);
                             V a4 = e.add(a3, ho);
                             a_rows.push_back({kk.first, e.mul(a4, Wo)});
                         }
                         struct BRow
                         {
                             V okh, w0, el;
                         };
                         std::vector<BRow> b_rows;
                         for(const Tap& tp : taps)
                         {
                             V h1 = e.muli(ho, S);
                             V h2 = e.subi(h1, PH);
                             V h = e.add(h2, tp.r);
                             V hin = x.in_range(h, H);
                             V okh = e.land(tp.valid, hin);
                             V w0 = e.subi(tp.kw, PW);
                             V e1 = e.muli(n_img, CB);
                             V e2 = e.add(e1, tp.c);
                             V hw = e.mul(H, W);
                             V e3 = e.mul(e2, hw);
                             V e4 = e.mul(h, W);
                             V el = e.add(e3, e4);
                             b_rows.push_back({okh, w0, e.add(el, w0)});
                         }
                         std::vector<V> inner
                             = e.for_iter(c0,
                                          n_wc,
                                          c1,
                                          acc_names("iacc", (int)carried.size()),
                                          carried,
                                          "wc",
                                          [&](V wc, std::vector<V> icarried) {
                                              std::vector<V> acc = icarried;
                                              V wo0 = step_origin(x, wc, STEP);
                                              std::vector<Ctx::Frag> frags;
                                              for(int u = 0; u < KU; ++u)
                                              {
                                                  std::vector<V> wos, wok;
                                                  for(int ee = 0; ee < kFrag; ++ee)
                                                  {
                                                      int o = u * kAk + ee;
                                                      wos.push_back(o ? e.addi(wo0, o) : wo0);
                                                  }
                                                  for(V wo : wos)
                                                  {
                                                      wok.push_back(e.lt(wo, Wo));
                                                  }
                                                  std::vector<V> a_fr;
                                                  for(const auto& ar : a_rows)
                                                  {
                                                      std::vector<V> els, oks;
                                                      for(V wo : wos)
                                                      {
                                                          els.push_back(e.add(ar.second, wo));
                                                      }
                                                      for(V okw : wok)
                                                      {
                                                          oks.push_back(e.land(ar.first, okw));
                                                      }
                                                      a_fr.push_back(x.gather4(dy_rsrc, els, oks));
                                                  }
                                                  std::vector<V> b_fr;
                                                  for(const BRow& br : b_rows)
                                                  {
                                                      std::vector<V> oks, els;
                                                      for(size_t ee = 0; ee < wos.size(); ++ee)
                                                      {
                                                          V ws_ = e.muli(wos[ee], S);
                                                          V o1 = e.land(br.okh, wok[ee]);
                                                          V wx = e.add(br.w0, ws_);
                                                          V o2 = x.in_range(wx, W);
                                                          oks.push_back(e.land(o1, o2));
                                                          els.push_back(e.add(br.el, ws_));
                                                      }
                                                      b_fr.push_back(x.gather4(x_rsrc, els, oks));
                                                  }
                                                  frags.push_back({a_fr, b_fr});
                                              }
                                              x.mfmas(acc, frags);
                                              return acc;
                                          });
                         if(inner.size() != carried.size())
                         {
                             ok_all = false;
                             return carried;
                         }
                         return inner;
                     });
    if(!ok_all || accs.size() != (size_t)(TM * TN))
    {
        return NULL;
    }

    /* ---- epilogue: slot ws[part][t][k]; a lane holds 4 consecutive k ---- */
    V k4_a = e.modi(K, kFrag);
    V k4 = e.eq(k4_a, c0);
    V sl1 = e.muli(part, T);
    V slot = e.mul(sl1, K);
    for(int i = 0; i < TM; ++i)
    {
        for(int j = 0; j < TN; ++j)
        {
            const Tap& tp = taps[(size_t)j];
            V acc = accs[(size_t)(i * TN + j)];
            for(int q = 0; q < 4; ++q)
            {
                V kq = quad_at(x, m_w, i * kAt + q * 8);
                V el1 = e.mul(tp.t, K);
                V el2 = e.add(el1, kq);
                V el = e.add(slot, el2);
                std::vector<V> comps;
                for(int ee = 0; ee < 4; ++ee)
                {
                    comps.push_back(rocke_b_vec_extract(b, acc, 4 * q + ee));
                }
                V f1 = e.land(tp.valid, k4);
                V k3 = e.addi(kq, 3);
                V f2 = e.lt(k3, K);
                V full = e.land(f1, f2);
                rocke_if_else_t br = rocke_b_scf_if_else(b, full);
                if(br.then_region == NULL || br.else_region == NULL)
                {
                    return NULL;
                }
                rocke_b_region_enter(b, br.then_region);
                {
                    V off = e.muli(el, 4);
                    V vec = rocke_b_vec_pack(b, comps.data(), 4, rocke_f32());
                    rocke_b_buffer_store_vN_f32(b, ws_rsrc, off, c0, vec, 4);
                }
                rocke_b_region_leave(b);
                rocke_b_region_enter(b, br.else_region);
                for(int ee = 0; ee < 4; ++ee)
                {
                    V ke = e.addi(kq, ee);
                    V lt = e.lt(ke, K);
                    V ok = e.land(tp.valid, lt);
                    V ele = e.addi(el, ee);
                    V t4 = e.muli(ele, 4);
                    V o = e.select(ok, t4, x.oob);
                    rocke_b_buffer_store_f32(b, ws_rsrc, o, c0, comps[(size_t)ee]);
                }
                rocke_b_region_leave(b);
            }
        }
    }
    return rocke_ir_builder_ok(b) ? b->kernel : NULL;
}

const char* dir_class(Dir dir)
{
    return dir == Dir::Fwd     ? "DirectNchwPatchFwdSpec"
           : dir == Dir::Dgrad ? "DirectNchwPatchDgradSpec"
                               : "DirectNchwPatchWgradSpec";
}

rocke_kernel_def_t* build(Dir dir,
                          rocke_ir_builder_t* b,
                          const rocke_direct_nchw_patch_spec_t* spec,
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
    if(!is_valid(dir, spec, arch, reason, sizeof reason))
    {
        std::string prefix = std::string("invalid ") + dir_class(dir) + " for " + arch;
        fail_invalid(b, prefix.c_str(), reason);
        return NULL;
    }
    switch(dir)
    {
    case Dir::Fwd:
        return build_fwd(b, spec);
    case Dir::Dgrad:
        return build_dgrad(b, spec);
    default:
        return build_wgrad(b, spec);
    }
}

const char* dir_builder(Dir dir)
{
    return dir == Dir::Fwd     ? "build_direct_conv_nchw_patch_fwd"
           : dir == Dir::Dgrad ? "build_direct_conv_nchw_patch_dgrad"
                               : "build_direct_conv_nchw_patch_wgrad";
}

rocke_kernel_def_t* build_new_dir(Dir dir,
                                  rocke_ir_builder_t* b,
                                  const rocke_direct_nchw_patch_spec_t* spec,
                                  const char* arch)
{
    return rocke_dwg::build_new(
        b,
        spec != NULL,
        dir_builder(dir),
        [&](char* out, size_t cap) { return kernel_name(dir, spec, out, cap); },
        [&]() { return build(dir, b, spec, arch); });
}

rocke_status_t lower_dir(Dir dir,
                         const rocke_direct_nchw_patch_spec_t* spec,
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
    std::string who = std::string(dir_builder(dir)) + " failed";
    return rocke_dwg::lower_to_llvm(
        spec != NULL, arch, flavor, out_ll, err, err_cap, who.c_str(), [&](rocke_ir_builder_t* b) {
            return build_new_dir(dir, b, spec, arch);
        });
}

void grid_mn(long long m, long long n, const rocke_direct_nchw_patch_spec_t* s, int grid[3])
{
    grid[0] = (int)(cdivll(m, block_m(s)) * cdivll(n, block_n(s)));
    grid[1] = 1;
    grid[2] = 1;
}

} // namespace

extern "C" int rocke_direct_nchw_patch_row_step(const rocke_direct_conv_problem_t* p)
{
    if(p->KH == 1 && p->H == 1 && p->PAD == 0)
    {
        return 1;
    }
    return p->stride;
}

extern "C" rocke_direct_nchw_patch_spec_t rocke_direct_nchw_patch_fwd_spec_default(void)
{
    return spec_default("conv_direct_nchw_patch_fwd", 2);
}

extern "C" rocke_direct_nchw_patch_spec_t rocke_direct_nchw_patch_dgrad_spec_default(void)
{
    return spec_default("conv_direct_nchw_patch_dgrad", 2);
}

extern "C" rocke_direct_nchw_patch_spec_t rocke_direct_nchw_patch_wgrad_spec_default(void)
{
    return spec_default("conv_direct_nchw_patch_wgrad", 1);
}

extern "C" rocke_status_t rocke_direct_nchw_patch_fwd_kernel_name(
    const rocke_direct_nchw_patch_spec_t* spec, char* out, size_t out_cap)
{
    return kernel_name(Dir::Fwd, spec, out, out_cap);
}

extern "C" rocke_status_t rocke_direct_nchw_patch_dgrad_kernel_name(
    const rocke_direct_nchw_patch_spec_t* spec, char* out, size_t out_cap)
{
    return kernel_name(Dir::Dgrad, spec, out, out_cap);
}

extern "C" rocke_status_t rocke_direct_nchw_patch_wgrad_kernel_name(
    const rocke_direct_nchw_patch_spec_t* spec, char* out, size_t out_cap)
{
    return kernel_name(Dir::Wgrad, spec, out, out_cap);
}

extern "C" void rocke_direct_nchw_patch_fwd_grid(const rocke_direct_nchw_patch_spec_t* s,
                                                 int grid[3])
{
    const rocke_direct_conv_problem_t* p = &s->problem;
    long long m
        = (long long)p->N * rocke_direct_conv_problem_Ho(p) * rocke_direct_conv_problem_Wo(p);
    grid_mn(m, rocke_direct_conv_problem_total_k(p), s, grid);
}

extern "C" void rocke_direct_nchw_patch_dgrad_grid(const rocke_direct_nchw_patch_spec_t* s,
                                                   int grid[3])
{
    const rocke_direct_conv_problem_t* p = &s->problem;
    int sh = rocke_direct_nchw_patch_row_step(p);
    long long hq = cdivll(p->H + p->PAD, sh);
    long long wq = cdivll(p->W + rocke_direct_conv_problem_pad_w(p), p->stride);
    long long m = rocke_direct_conv_problem_total_c(p) * sh * p->stride;
    grid_mn(m, (long long)p->N * hq * wq, s, grid);
}

extern "C" int rocke_direct_nchw_patch_wgrad_taps(const rocke_direct_nchw_patch_spec_t* s)
{
    return s->problem.cpg * s->problem.KH * s->problem.KW;
}

extern "C" long long rocke_direct_nchw_patch_wgrad_tiles(const rocke_direct_nchw_patch_spec_t* s)
{
    return cdivll(rocke_direct_conv_problem_total_k(&s->problem), block_m(s))
           * cdivll(rocke_direct_nchw_patch_wgrad_taps(s), block_n(s));
}

extern "C" long long
    rocke_direct_nchw_patch_wgrad_n_partitions(const rocke_direct_nchw_patch_spec_t* s)
{
    const rocke_direct_conv_problem_t* p = &s->problem;
    long long tiles = rocke_direct_nchw_patch_wgrad_tiles(s);
    long long a = tiles > 0 ? s->target_blocks / tiles : 0;
    long long rows = (long long)p->N * rocke_direct_conv_problem_Ho(p);
    long long n = a < rows ? a : rows;
    return n > 1 ? n : 1;
}

extern "C" long long
    rocke_direct_nchw_patch_wgrad_workspace_bytes(const rocke_direct_nchw_patch_spec_t* s)
{
    return 4LL * rocke_direct_nchw_patch_wgrad_n_partitions(s)
           * rocke_direct_conv_problem_total_k(&s->problem) * rocke_direct_nchw_patch_wgrad_taps(s);
}

extern "C" void rocke_direct_nchw_patch_wgrad_grid(const rocke_direct_nchw_patch_spec_t* s,
                                                   int grid[3])
{
    grid[0] = (int)(rocke_direct_nchw_patch_wgrad_tiles(s)
                    * rocke_direct_nchw_patch_wgrad_n_partitions(s));
    grid[1] = 1;
    grid[2] = 1;
}

extern "C" bool rocke_direct_nchw_patch_fwd_is_valid_spec(const rocke_direct_nchw_patch_spec_t* s,
                                                          const char* arch,
                                                          char* reason,
                                                          size_t reason_cap)
{
    return is_valid(Dir::Fwd, s, arch, reason, reason_cap);
}

extern "C" bool rocke_direct_nchw_patch_dgrad_is_valid_spec(const rocke_direct_nchw_patch_spec_t* s,
                                                            const char* arch,
                                                            char* reason,
                                                            size_t reason_cap)
{
    return is_valid(Dir::Dgrad, s, arch, reason, reason_cap);
}

extern "C" bool rocke_direct_nchw_patch_wgrad_is_valid_spec(const rocke_direct_nchw_patch_spec_t* s,
                                                            const char* arch,
                                                            char* reason,
                                                            size_t reason_cap)
{
    return is_valid(Dir::Wgrad, s, arch, reason, reason_cap);
}

extern "C" rocke_kernel_def_t* rocke_build_direct_nchw_patch_fwd(
    rocke_ir_builder_t* b, const rocke_direct_nchw_patch_spec_t* spec, const char* arch)
{
    return build(Dir::Fwd, b, spec, arch);
}

extern "C" rocke_kernel_def_t* rocke_build_direct_nchw_patch_dgrad(
    rocke_ir_builder_t* b, const rocke_direct_nchw_patch_spec_t* spec, const char* arch)
{
    return build(Dir::Dgrad, b, spec, arch);
}

extern "C" rocke_kernel_def_t* rocke_build_direct_nchw_patch_wgrad(
    rocke_ir_builder_t* b, const rocke_direct_nchw_patch_spec_t* spec, const char* arch)
{
    return build(Dir::Wgrad, b, spec, arch);
}

extern "C" rocke_kernel_def_t* rocke_build_direct_nchw_patch_fwd_new(
    rocke_ir_builder_t* b, const rocke_direct_nchw_patch_spec_t* spec, const char* arch)
{
    return build_new_dir(Dir::Fwd, b, spec, arch);
}

extern "C" rocke_kernel_def_t* rocke_build_direct_nchw_patch_dgrad_new(
    rocke_ir_builder_t* b, const rocke_direct_nchw_patch_spec_t* spec, const char* arch)
{
    return build_new_dir(Dir::Dgrad, b, spec, arch);
}

extern "C" rocke_kernel_def_t* rocke_build_direct_nchw_patch_wgrad_new(
    rocke_ir_builder_t* b, const rocke_direct_nchw_patch_spec_t* spec, const char* arch)
{
    return build_new_dir(Dir::Wgrad, b, spec, arch);
}

extern "C" rocke_status_t
    rocke_direct_nchw_patch_fwd_lower_to_llvm(const rocke_direct_nchw_patch_spec_t* spec,
                                              const char* arch,
                                              rocke_llvm_flavor_t flavor,
                                              char** out_ll,
                                              char* err,
                                              size_t err_cap)
{
    return lower_dir(Dir::Fwd, spec, arch, flavor, out_ll, err, err_cap);
}

extern "C" rocke_status_t
    rocke_direct_nchw_patch_dgrad_lower_to_llvm(const rocke_direct_nchw_patch_spec_t* spec,
                                                const char* arch,
                                                rocke_llvm_flavor_t flavor,
                                                char** out_ll,
                                                char* err,
                                                size_t err_cap)
{
    return lower_dir(Dir::Dgrad, spec, arch, flavor, out_ll, err, err_cap);
}

extern "C" rocke_status_t
    rocke_direct_nchw_patch_wgrad_lower_to_llvm(const rocke_direct_nchw_patch_spec_t* spec,
                                                const char* arch,
                                                rocke_llvm_flavor_t flavor,
                                                char** out_ll,
                                                char* err,
                                                size_t err_cap)
{
    return lower_dir(Dir::Wgrad, spec, arch, flavor, out_ll, err, err_cap);
}
