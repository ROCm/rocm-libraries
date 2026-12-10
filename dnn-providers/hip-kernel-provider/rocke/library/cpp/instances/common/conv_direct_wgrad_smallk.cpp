// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * conv_direct_wgrad_smallk.cpp -- C++ engine port of build_wgrad_smallk
 * (library/kernels/common/conv_direct_wgrad_smallk.py): the dense small-K
 * direct wgrad on the wave32 VALU (gfx12 and gfx11 RDNA).
 *
 * Every IR op (including each arith.constant) is emitted in the order the
 * Python builder emits it; see the contract in
 * rocke/instance_conv_direct_wgrad_internal.hpp.
 */
#include "rocke/instance_conv_direct_wgrad_smallk.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <map>
#include <string>
#include <utility>
#include <vector>

#include "rocke/arch_target.h" /* rocke_set_unknown_arch_reason */
#include "rocke/helper_rocke.core.arch.h" /* rocke_archtarget_from_gfx */
#include "rocke/helper_rocke.helpers.spec.h" /* rocke_kernel_name_join */
#include "rocke/instance_conv_direct_grouped_internal.h" /* rocke_dconv_emit_params */
#include "rocke/instance_conv_direct_wgrad_internal.hpp"

using namespace rocke_dwg;

namespace
{

constexpr int kWave32 = 32;
/* Masked X loads read past the buffer's end (the hardware returns 0). */
constexpr int64_t kOob = ((int64_t)1 << 31) - 1;

/* Python int.bit_length(). */
int bit_length(int v)
{
    unsigned int u = v < 0 ? (unsigned int)(-(int64_t)v) : (unsigned int)v;
    int n = 0;
    while(u)
    {
        ++n;
        u >>= 1;
    }
    return n;
}

int wave_c(const rocke_direct_wgrad_smallk_spec_t* s)
{
    return kWave32 * s->cpl;
}

/* dY columns a chunk of `unroll` input columns meets. */
int stage_cols(const rocke_direct_wgrad_smallk_spec_t* s)
{
    return s->unroll + s->problem.KW - 1;
}

/* fp32 slots per staged dY pixel (K rounded up to a power of two). */
int k_slot(const rocke_direct_wgrad_smallk_spec_t* s)
{
    return 1 << bit_length(s->problem.kpg - 1);
}

/* Per-wave dY stage: the chunk's pixels plus a junk slot per lane. */
int stage_floats(const rocke_direct_wgrad_smallk_spec_t* s)
{
    return s->problem.KH * stage_cols(s) * k_slot(s) + kWave32;
}

int n_c_blocks(const rocke_direct_wgrad_smallk_spec_t* s)
{
    return cdiv(s->problem.cpg, wave_c(s));
}

/* Python WGRAD_SMALLK_MAX_ACC[dtype]. */
int max_acc(const rocke_direct_conv_problem_t* p)
{
    return problem_is_bf16(p) ? 144 : 108;
}

} // namespace

extern "C" rocke_direct_wgrad_smallk_spec_t rocke_direct_wgrad_smallk_spec_default(void)
{
    rocke_direct_wgrad_smallk_spec_t s;
    memset(&s, 0, sizeof(s));
    s.problem = rocke_direct_conv_problem_default();
    s.name = "wgrad_smallk";
    s.cpl = 2;
    s.waves = 4;
    s.unroll = 8;
    s.target_blocks = 512;
    return s;
}

extern "C" int rocke_direct_wgrad_smallk_threads(const rocke_direct_wgrad_smallk_spec_t* s)
{
    return s->waves * kWave32;
}

extern "C" int rocke_direct_wgrad_smallk_n_acc(const rocke_direct_wgrad_smallk_spec_t* s)
{
    const rocke_direct_conv_problem_t* p = &s->problem;
    return p->kpg * p->KH * p->KW * s->cpl;
}

extern "C" long rocke_direct_wgrad_smallk_lds_bytes(const rocke_direct_wgrad_smallk_spec_t* s)
{
    /* The per-wave dY stages and the block reduction buffer (none for one
     * wave). */
    const rocke_direct_conv_problem_t* p = &s->problem;
    long stage = (long)s->waves * stage_floats(s) * 4;
    if(s->waves == 1)
    {
        return stage;
    }
    return stage + (long)s->waves * p->kpg * p->KH * p->KW * wave_c(s) * 4;
}

extern "C" int rocke_direct_wgrad_smallk_n_partitions(const rocke_direct_wgrad_smallk_spec_t* s)
{
    const rocke_direct_conv_problem_t* p = &s->problem;
    int a = cdiv(p->N * p->H, s->waves);
    int c = cdiv(s->target_blocks, n_c_blocks(s));
    int n = a < c ? a : c;
    return n > 1 ? n : 1;
}

extern "C" long rocke_direct_wgrad_smallk_fold_channels(const rocke_direct_wgrad_smallk_spec_t* s)
{
    const rocke_direct_conv_problem_t* p = &s->problem;
    return (long)p->kpg * p->KH * p->KW * p->cpg;
}

extern "C" long rocke_direct_wgrad_smallk_workspace_bytes(const rocke_direct_wgrad_smallk_spec_t* s)
{
    return (long)rocke_direct_wgrad_smallk_n_partitions(s)
           * rocke_direct_wgrad_smallk_fold_channels(s) * 4;
}

extern "C" void rocke_direct_wgrad_smallk_launch_geometry(const rocke_direct_wgrad_smallk_spec_t* s,
                                                          int grid[3],
                                                          int block[3])
{
    grid[0] = n_c_blocks(s);
    grid[1] = rocke_direct_wgrad_smallk_n_partitions(s);
    grid[2] = 1;
    block[0] = rocke_direct_wgrad_smallk_threads(s);
    block[1] = 1;
    block[2] = 1;
}

extern "C" rocke_status_t rocke_direct_wgrad_smallk_kernel_name(
    const rocke_direct_wgrad_smallk_spec_t* s, char* out, size_t out_cap)
{
    if(s == NULL || out == NULL || out_cap == 0)
    {
        return ROCKE_ERR_VALUE;
    }
    const rocke_direct_conv_problem_t* p = &s->problem;
    char f_buf[80], cpl_buf[24], w_buf[24], u_buf[24], tb_buf[24];
    snprintf(f_buf, sizeof f_buf, "f%dx%dp%ds%dk%d", p->KH, p->KW, p->PAD, p->stride, p->kpg);
    snprintf(cpl_buf, sizeof cpl_buf, "cpl%d", s->cpl);
    snprintf(w_buf, sizeof w_buf, "w%d", s->waves);
    snprintf(u_buf, sizeof u_buf, "u%d", s->unroll);
    snprintf(tb_buf, sizeof tb_buf, "tb%d", s->target_blocks);
    const char* parts[5] = {f_buf, cpl_buf, w_buf, u_buf, tb_buf};
    const char* flag_names[1] = {"bf16"};
    int on[1] = {problem_is_bf16(p) ? 1 : 0};
    return rocke_kernel_name_join(s->name, parts, 5, flag_names, on, 1, out, out_cap, NULL);
}

extern "C" bool rocke_direct_wgrad_smallk_is_valid_spec(const rocke_direct_wgrad_smallk_spec_t* s,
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
    if(arch == NULL)
    {
        arch = "gfx1201";
    }
    const rocke_archtarget_t* target = rocke_archtarget_from_gfx(arch);
    if(target == NULL)
    {
        rocke_set_unknown_arch_reason(reason, reason_cap, arch);
        return false;
    }
    /* Python WGRAD_SMALLK_FAMILIES. */
    if(target->target_family == NULL
       || (strcmp(target->target_family, "gfx12_rdna") != 0
           && strcmp(target->target_family, "gfx11_rdna") != 0))
    {
        rocke_spec_set_reason(reason, reason_cap, "wave32 RDNA only (gfx12_rdna, gfx11_rdna)");
        return false;
    }
    if(target->wave_size != kWave32)
    {
        rocke_spec_set_reason(reason, reason_cap, "wave32 only");
        return false;
    }
    const rocke_direct_conv_problem_t* p = &s->problem;
    if(rocke_direct_dilation_reason(p, msg, sizeof msg))
    {
        rocke_spec_set_reason(reason, reason_cap, msg);
        return false;
    }
    const char* why = NULL;
    const int n_acc = rocke_direct_wgrad_smallk_n_acc(s);
    if(p->groups != 1)
    {
        why = "dense layers only";
    }
    else if(!problem_dtype_ok(p))
    {
        why = "fp16/bf16 only";
    }
    else if(p->stride != 1)
    {
        why = "stride 1 only";
    }
    else if(rocke_direct_conv_problem_pad_w(p) != p->PAD || p->PAD >= p->KH || p->PAD >= p->KW)
    {
        why = "one padding below the filter extent";
    }
    else if(p->kpg < 1 || p->kpg > 8)
    {
        why = "small K only (1..8)";
    }
    else if(s->cpl != 2 && s->cpl != 4 && s->cpl != 8)
    {
        why = "cpl in {2, 4, 8}";
    }
    else if(pymod(p->cpg, s->cpl))
    {
        ROCKE_ERR_SNPRINTF(msg, sizeof msg, "C=%d not a multiple of cpl=%d", p->cpg, s->cpl);
        why = msg;
    }
    else if(n_acc > max_acc(p))
    {
        ROCKE_ERR_SNPRINTF(msg, sizeof msg, "%d accumulators per lane (> %d)", n_acc, max_acc(p));
        why = msg;
    }
    else if(s->waves < 1 || s->waves > 8)
    {
        why = "waves in 1..8";
    }
    else if(s->unroll < 1 || s->unroll > 16)
    {
        why = "unroll in 1..16";
    }
    else if(s->target_blocks < 1)
    {
        why = "target_blocks >= 1";
    }
    else if(rocke_direct_wgrad_smallk_lds_bytes(s) > target->lds_capacity_bytes)
    {
        ROCKE_ERR_SNPRINTF(msg,
                           sizeof msg,
                           "LDS %ld B > %d B",
                           rocke_direct_wgrad_smallk_lds_bytes(s),
                           target->lds_capacity_bytes);
        why = msg;
    }
    /* Byte offsets of X (buffer loads) and element offsets of dY are i32. */
    else if((int64_t)p->N * p->H * p->W * p->cpg * 2 >= kOob)
    {
        why = "X must stay below 2 GiB";
    }
    if(why != NULL)
    {
        rocke_spec_set_reason(reason, reason_cap, why);
        return false;
    }
    rocke_spec_set_reason(reason, reason_cap, "ok");
    return true;
}

namespace
{

rocke_kernel_def_t*
    build(rocke_ir_builder_t* b, const rocke_direct_wgrad_smallk_spec_t* spec, const char* arch)
{
    char reason[ROCKE_ERR_MSG_CAP];
    if(!rocke_direct_wgrad_smallk_is_valid_spec(spec, arch, reason, sizeof reason))
    {
        fail_invalid(b, "invalid WgradSmallKSpec", reason);
        return NULL;
    }
    Em e{b};
    const rocke_direct_conv_problem_t& p = spec->problem;
    const int KH = p.KH, KW = p.KW, PAD = p.PAD, K = p.kpg;
    const int CPL = spec->cpl, WPB = spec->waves, U = spec->unroll;
    const int CW = wave_c(spec);
    const int KT = K * KH * KW;
    const int N_ACC = rocke_direct_wgrad_smallk_n_acc(spec);
    const bool bf16 = problem_is_bf16(&p);
    const rocke_type_t* io_type = bf16 ? rocke_bf16() : rocke_f16();

    rocke_attr_set_int(
        b, &b->kernel->attrs, "max_workgroup_size", rocke_direct_wgrad_smallk_threads(spec));
    rocke_dconv_params_t P;
    rocke_dconv_emit_params(b, &P, "wgrad", io_type);
    if(!rocke_ir_builder_ok(b))
    {
        return NULL;
    }

    V c0 = e.ci(0);
    V c1 = e.ci(1);
    V p_H = P.p_Hi, p_W = P.p_Wi;
    V p_C = P.p_total_c;
    V tid = rocke_b_thread_id_x(b);
    V lane = e.modi(tid, kWave32);
    V wave = rocke_b_readfirstlane(b, e.divi(tid, kWave32));
    V cb = rocke_b_block_id_x(b);
    V part = rocke_b_block_id_y(b);

    /* Partition / wave row ranges (the host's n_partitions, recomputed). */
    V n_units = e.mul(P.p_N, p_H);
    V n_cb = e.cdivi(p_C, CW);
    V n_part;
    {
        V a = e.cdivi(n_units, WPB);
        V k = e.ci(spec->target_blocks);
        V t = e.add(k, e.sub(n_cb, c1));
        n_part = e.smin(a, e.div(t, n_cb));
    }
    n_part = e.select(e.lt(n_part, c1), c1, n_part);
    V u_lo = e.div(e.mul(part, n_units), n_part);
    V u_hi = e.div(e.mul(e.add(part, c1), n_units), n_part);
    V span = e.sub(u_hi, u_lo);
    V w_lo = e.add(u_lo, e.divi(e.mul(wave, span), WPB));
    V w_hi = e.add(u_lo, e.divi(e.mul(e.add(wave, c1), span), WPB));

    V c_lane;
    {
        V a = e.muli(cb, CW);
        c_lane = e.add(a, e.muli(lane, CPL));
    }
    V c_ok = e.lt(c_lane, p_C);
    V x_rsrc = rocke_b_buffer_rsrc(b, P.Bp, P.B_bytes);
    V dy_rsrc = rocke_b_buffer_rsrc(b, P.A, P.A_bytes);
    V sx_n = P.p_B_stride_n, sx_h = P.p_B_stride_hi, sx_w = P.p_B_stride_wi;
    V sd_n = P.p_A_stride_n, sd_h = P.p_A_stride_hi, sd_w = P.p_A_stride_wi;
    V zero = rocke_b_const_f32(b, 0.0);
    V n_steps = e.cdivi(p_W, U);
    const int x_dwords = CPL / 2;
    const int QC = stage_cols(spec), KP = k_slot(spec);
    const int E = KH * QC * K; /* dY elements staged per chunk */
    const int n_ld = cdiv(E, kWave32);
    /* Wave-private dY stage: [KH][QC] pixels of KP fp32 slots, then a junk
     * slot per lane for the staging lanes past E. */
    V stage;
    {
        int shape[2] = {WPB, stage_floats(spec)};
        stage = rocke_b_smem_alloc(b, rocke_f32(), shape, 2, "dys");
    }
    const rocke_type_t* x_vec_i32 = rocke_vector_type(b, rocke_i32(), x_dwords);

    /* The two 16-bit elements of dword `d` as fp32 (low first). */
    auto halves = [&](V d, std::vector<V>& out) {
        if(bf16)
        {
            V lo = rocke_b_bitcast(b, e.shli(d, 16), rocke_f32());
            V k = e.ci(-65536);
            V hi = rocke_b_bitcast(b, e.land(d, k), rocke_f32());
            out.push_back(lo);
            out.push_back(hi);
            return;
        }
        V lo = rocke_b_bitcast(b, rocke_b_trunc(b, d, rocke_i16()), rocke_f16());
        V hi = rocke_b_bitcast(b, rocke_b_trunc(b, e.lshri(d, 16), rocke_i16()), rocke_f16());
        V lo32 = rocke_b_cast_to_f32(b, lo);
        V hi32 = rocke_b_cast_to_f32(b, hi);
        out.push_back(lo32);
        out.push_back(hi32);
    };

    /* This lane's CPL channels of X pixel (row, wi): CPL / 2 raw dwords. */
    auto load_x = [&](V x_row, V wi, std::vector<V>& out) {
        V ok = e.land(c_ok, e.lt(wi, p_W));
        V off = e.add(x_row, e.mul(wi, sx_w));
        V m = e.muli(off, 2);
        V voff = e.select(ok, m, e.ci(kOob));
        V v = bf16 ? rocke_b_buffer_load_vN_bf16(b, x_rsrc, voff, c0, x_dwords)
                   : rocke_b_buffer_load_vN_f16(b, x_rsrc, voff, c0, x_dwords);
        v = rocke_b_vec_bitcast(b, v, x_vec_i32);
        for(int i = 0; i < x_dwords; ++i)
        {
            out.push_back(rocke_b_vec_extract(b, v, i));
        }
    };

    /* Staging element e = lane + 32 * i of a chunk: (r, q, k), constant per
     * lane and i except for the chunk's first column. */
    std::vector<V> st_r, st_q, st_k, st_ok, st_dst;
    for(int i = 0; i < n_ld; ++i)
    {
        V el = e.addi(lane, i * kWave32);
        st_r.push_back(e.divi(el, QC * K));
        V rem = e.modi(el, QC * K);
        st_q.push_back(e.divi(rem, K));
        st_k.push_back(e.modi(rem, K));
        st_ok.push_back(e.lti(el, E));
        V dst = e.muli(st_r[i], QC);
        dst = e.add(dst, st_q[i]);
        dst = e.muli(dst, KP);
        dst = e.add(dst, st_k[i]);
        V junk = e.ci(KH * QC * KP);
        junk = e.add(junk, lane);
        st_dst.push_back(e.select(st_ok[i], dst, junk));
    }

    /* This lane's raw dY elements of chunk `st` (0 outside dY). */
    auto load_dy = [&](V n_img, V hi, V st, std::vector<V>& out) {
        V wo0 = e.addi(e.muli(st, U), PAD - KW + 1);
        for(int i = 0; i < n_ld; ++i)
        {
            V ho = e.sub(e.addi(hi, PAD), st_r[i]);
            V wo = e.add(wo0, st_q[i]);
            V a = e.ge(ho, c0);
            V bb = e.lt(ho, P.p_Ho);
            V ok = e.land(st_ok[i], e.land(a, bb));
            V c = e.ge(wo, c0);
            V d = e.lt(wo, P.p_Wo);
            ok = e.land(ok, e.land(c, d));
            V o1 = e.mul(n_img, sd_n);
            V o2 = e.mul(ho, sd_h);
            V off = e.add(o1, o2);
            V o3 = e.mul(wo, sd_w);
            off = e.add(off, e.add(o3, st_k[i]));
            V m = e.muli(off, 2);
            V voff = e.select(ok, m, e.ci(kOob));
            out.push_back(rocke_b_buffer_load(b, dy_rsrc, voff, c0, io_type));
        }
    };

    /* Accumulator index: ((k * KH + r) * KW + s) * CPL + j. */
    auto ai = [&](int k, int r, int s, int j) { return ((k * KH + r) * KW + s) * CPL + j; };

    const int n_x = U * x_dwords;
    std::vector<V> acc_init(N_ACC, zero);
    std::vector<V> accs
        = e.for_iter(w_lo,
                     w_hi,
                     c1,
                     iter_names("acc", N_ACC),
                     acc_init,
                     "row",
                     [&](V u, std::vector<V> carried) {
                         V n_img = e.div(u, p_H);
                         V hi = e.mod(u, p_H);
                         V x_row = e.mul(n_img, sx_n);
                         x_row = e.add(x_row, e.mul(hi, sx_h));
                         x_row = e.add(x_row, c_lane);

                         auto load_chunk = [&](V st) {
                             std::vector<V> xs;
                             V wi0 = e.muli(st, U);
                             for(int t = 0; t < U; ++t)
                             {
                                 load_x(x_row, e.addi(wi0, t), xs);
                             }
                             load_dy(n_img, hi, st, xs);
                             return xs;
                         };

                         /* Chunk 0 is loaded ahead of the loop; every step loads the next
             * chunk before it computes its own (one chunk in flight). */
                         std::vector<V> pre = load_chunk(c0);
                         std::vector<std::string> names = iter_names("a", carried.size());
                         std::vector<std::string> pnames = iter_names("p", pre.size());
                         names.insert(names.end(), pnames.begin(), pnames.end());
                         std::vector<V> inits = carried;
                         inits.insert(inits.end(), pre.begin(), pre.end());
                         std::vector<V> inner = e.for_iter(
                             c0, n_steps, c1, names, inits, "step", [&](V st, std::vector<V> vals) {
                                 std::vector<V> acc(vals.begin(), vals.begin() + N_ACC);
                                 std::vector<V> cur(vals.begin() + N_ACC, vals.end());
                                 std::vector<V> nxt = load_chunk(e.add(st, c1));
                                 /* Publish this chunk's dY block (fp32) in the wave's
                       * stage. */
                                 for(int i = 0; i < n_ld; ++i)
                                 {
                                     V v = rocke_b_cast_to_f32(b, cur[n_x + i]);
                                     V ix[2] = {wave, st_dst[i]};
                                     rocke_b_smem_store_vN_f32(b, stage, ix, 2, v, 1);
                                 }
                                 std::map<std::pair<int, int>, std::vector<V>> pix;
                                 /* The K fp32 values of staged pixel (r, q): uniform LDS
                       * reads. */
                                 auto dy_pixel = [&](int r, int q) -> const std::vector<V>& {
                                     auto key = std::make_pair(r, q);
                                     auto it = pix.find(key);
                                     if(it == pix.end())
                                     {
                                         const int base = (r * QC + q) * KP;
                                         const int n = KP < 4 ? KP : 4;
                                         std::vector<V> got;
                                         for(int k0 = 0; k0 < KP; k0 += n)
                                         {
                                             V ix[2] = {wave, e.ci(base + k0)};
                                             V v = rocke_b_smem_load_vN_f32(b, stage, ix, 2, n);
                                             for(int m = 0; m < n; ++m)
                                             {
                                                 got.push_back(rocke_b_vec_extract(b, v, m));
                                             }
                                         }
                                         got.resize(K);
                                         it = pix.emplace(key, got).first;
                                     }
                                     return it->second;
                                 };
                                 for(int t = 0; t < U; ++t)
                                 {
                                     std::vector<V> xs;
                                     for(int d = t * x_dwords; d < (t + 1) * x_dwords; ++d)
                                     {
                                         halves(cur[d], xs);
                                     }
                                     for(int s = 0; s < KW; ++s)
                                     {
                                         const int q = t + KW - 1 - s; /* wo = wi + PAD - s */
                                         for(int r = 0; r < KH; ++r)
                                         {
                                             const std::vector<V>& dys = dy_pixel(r, q);
                                             for(int k = 0; k < K; ++k)
                                             {
                                                 for(int j = 0; j < CPL; ++j)
                                                 {
                                                     const int i = ai(k, r, s, j);
                                                     acc[i] = rocke_b_fma(b, dys[k], xs[j], acc[i]);
                                                 }
                                             }
                                         }
                                     }
                                 }
                                 std::vector<V> out = acc;
                                 out.insert(out.end(), nxt.begin(), nxt.end());
                                 return out;
                             });
                         if((int)inner.size() < N_ACC)
                         {
                             return std::vector<V>();
                         }
                         return std::vector<V>(inner.begin(), inner.begin() + N_ACC);
                     });
    if((int)accs.size() != N_ACC)
    {
        return NULL;
    }

    /* ws[part][kt][c], kt = (k * KH + r) * KW + s. */
    V part_base = e.mul(part, e.mul(e.ci(KT), p_C));
    if(WPB == 1)
    {
        for(int kt = 0; kt < KT; ++kt)
        {
            V k = e.ci(kt);
            V off0 = e.add(part_base, e.mul(k, p_C));
            off0 = e.add(off0, c_lane);
            e.if_(c_ok, [&]() {
                for(int j = 0; j < CPL; ++j)
                {
                    rocke_b_global_store(b, P.D, e.addi(off0, j), accs[kt * CPL + j], 4);
                }
            });
        }
        return rocke_ir_builder_ok(b) ? b->kernel : NULL;
    }

    /* Waves meet in LDS: red[wave][kt][lane * CPL + j]; thread t then sums
     * elements t, t + threads, ... over the waves. */
    V red;
    {
        int shape[2] = {WPB * KT, CW};
        red = rocke_b_smem_alloc(b, rocke_f32(), shape, 2, "red");
    }
    rocke_b_sync(b);
    V lane_c = e.muli(lane, CPL);
    for(int kt = 0; kt < KT; ++kt)
    {
        V row = e.addi(e.muli(wave, KT), kt);
        for(int j = 0; j < CPL; ++j)
        {
            V ix[2] = {row, e.addi(lane_c, j)};
            rocke_b_smem_store_vN_f32(b, red, ix, 2, accs[kt * CPL + j], 1);
        }
    }
    rocke_b_sync(b);
    const int T = rocke_direct_wgrad_smallk_threads(spec);
    for(int it = 0; it < cdiv(KT * CW, T); ++it)
    {
        V el = e.addi(tid, it * T);
        V kt = e.divi(el, CW);
        V cl = e.modi(el, CW);
        V c = e.add(e.muli(cb, CW), cl);
        V in_range = e.lti(el, KT * CW);
        V cond = e.land(in_range, e.lt(c, p_C));
        e.if_(cond, [&]() {
            V tot = NULL;
            for(int w = 0; w < WPB; ++w)
            {
                V ix[2] = {e.addi(kt, w * KT), cl};
                V v = rocke_b_vec_extract(b, rocke_b_smem_load_vN_f32(b, red, ix, 2, 1), 0);
                tot = (tot == NULL) ? v : rocke_b_fadd(b, tot, v);
            }
            V off = e.add(part_base, e.mul(kt, p_C));
            off = e.add(off, c);
            rocke_b_global_store(b, P.D, off, tot, 4);
        });
    }
    return rocke_ir_builder_ok(b) ? b->kernel : NULL;
}

} // namespace

extern "C" rocke_kernel_def_t* rocke_build_direct_wgrad_smallk(
    rocke_ir_builder_t* b, const rocke_direct_wgrad_smallk_spec_t* spec, const char* arch)
{
    if(b == NULL || spec == NULL)
    {
        return NULL;
    }
    return build(b, spec, arch ? arch : "gfx1201");
}

extern "C" rocke_kernel_def_t* rocke_build_direct_wgrad_smallk_new(
    rocke_ir_builder_t* b, const rocke_direct_wgrad_smallk_spec_t* spec, const char* arch)
{
    return build_new(
        b,
        spec != NULL,
        "build_wgrad_smallk",
        [&](char* out, size_t cap) {
            return rocke_direct_wgrad_smallk_kernel_name(spec, out, cap);
        },
        [&]() { return rocke_build_direct_wgrad_smallk(b, spec, arch); });
}

extern "C" rocke_status_t
    rocke_direct_wgrad_smallk_lower_to_llvm(const rocke_direct_wgrad_smallk_spec_t* spec,
                                            const char* arch,
                                            rocke_llvm_flavor_t flavor,
                                            char** out_ll,
                                            char* err,
                                            size_t err_cap)
{
    if(arch == NULL)
    {
        arch = "gfx1201";
    }
    return lower_to_llvm(
        spec != NULL,
        arch,
        flavor,
        out_ll,
        err,
        err_cap,
        "build_wgrad_smallk failed",
        [&](rocke_ir_builder_t* b) { return rocke_build_direct_wgrad_smallk_new(b, spec, arch); });
}
