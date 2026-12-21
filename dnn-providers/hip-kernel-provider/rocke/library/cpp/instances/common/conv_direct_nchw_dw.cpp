// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * conv_direct_nchw_dw.cpp -- C++ engine port of
 * library/kernels/common/conv_direct_nchw_dw_fwd.py (the native-NCHW
 * depthwise forward, and the dgrad it builds with the gather index math) and
 * library/kernels/common/conv_direct_nchw_dw_bwd.py (the depthwise wgrad).
 *
 * Every IR op (including each arith.constant) is emitted in the order the
 * Python builders emit it; see the byte-identity contract at the top of
 * rocke/instance_conv_direct_wgrad_internal.hpp, which this port reuses (the
 * `Em` helpers: at most one emitting argument per call).
 */
#include "rocke/instance_conv_direct_nchw_dw.h"

#include <cassert>
#include <string.h>

#include <algorithm>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "rocke/arch_target.h"
#include "rocke/helper_helper_rocke.helpers.spec.h" /* rocke_kernel_name_join */
#include "rocke/instance_conv_direct_grouped_internal.h" /* rocke_dconv_* */
#include "rocke/instance_conv_direct_nchw_common_internal.hpp" /* rocke_dnchw:: */
#include "rocke/instance_conv_direct_wgrad_internal.hpp" /* Em, V, cdiv, fail_invalid, build_new */

using rocke_dnchw::kOobBase;
using rocke_dwg::cdiv;
using rocke_dwg::Em;
using rocke_dwg::fail_invalid;
using rocke_dwg::problem_dtype_ok;
using rocke_dwg::problem_ho;
using rocke_dwg::problem_is_bf16;
using rocke_dwg::problem_wo;
using rocke_dwg::pyfloordiv;
using rocke_dwg::V;

namespace
{

constexpr int kV = 4; /* fp32 elements of one 16-byte LDS read */
constexpr int kMaxTaps = 128; /* taps held in registers per thread */
constexpr int kMaxAcc = 64; /* accumulators per thread */
constexpr int kD2Vw = 8; /* halves per staging vector of the dot2 path (16 bytes) */

enum class Kind
{
    Fwd,
    Dgrad,
    Wgrad
};

/* The three Python spec classes share their fields (the wgrad adds
 * target_blocks); the port works on one internal copy. */
struct Spec
{
    Kind kind;
    rocke_direct_conv_problem_t problem;
    const char* name;
    int tile_h, tile_w, rows, vec, planes, wave_size, waves_per_eu;
    int target_blocks;
    bool dot2, mfma; /* the forward's / dgrad's opt-in paths (wgrad: false) */
};

inline void set_opt_in(Spec& o, const rocke_direct_nchw_dw_fwd_spec_t* s)
{
    o.dot2 = s->dot2;
    o.mfma = s->mfma;
}
inline void set_opt_in(Spec& o, const rocke_direct_nchw_dw_dgrad_spec_t* s)
{
    o.dot2 = s->dot2;
    o.mfma = s->mfma;
}
inline void set_opt_in(Spec& o, const rocke_direct_nchw_dw_wgrad_spec_t*)
{
    o.dot2 = false;
    o.mfma = false;
}

template <class T>
Spec to_spec(const T* s, Kind kind, int target_blocks)
{
    Spec o;
    o.kind = kind;
    o.problem = s->problem;
    o.name = s->name;
    o.tile_h = s->tile_h;
    o.tile_w = s->tile_w;
    o.rows = s->rows;
    o.vec = s->vec;
    o.planes = s->planes;
    o.wave_size = s->wave_size;
    o.waves_per_eu = s->waves_per_eu;
    o.target_blocks = target_blocks;
    set_opt_in(o, s);
    return o;
}

const char* class_name(Kind k)
{
    switch(k)
    {
    case Kind::Dgrad:
        return "DirectNchwDwDgradSpec";
    case Kind::Wgrad:
        return "DirectNchwDwWgradSpec";
    default:
        return "DirectNchwDwFwdSpec";
    }
}

/* _col_segments(width, wave): (start, width, lanes per row). */
std::vector<std::tuple<int, int, int>> col_segments(int width, int wave)
{
    int body;
    if(width >= wave)
    {
        body = width - width % wave;
    }
    else
    {
        body = 1;
        while(body * 2 <= width)
        {
            body *= 2;
        }
    }
    std::vector<std::tuple<int, int, int>> segs;
    segs.emplace_back(0, body, wave < body ? wave : body);
    int rest = width - body;
    if(rest)
    {
        int v = 1;
        while(v < rest)
        {
            v *= 2;
        }
        segs.emplace_back(body, rest, v);
    }
    return segs;
}

/* The spec's @property geometry (the dgrad overrides where it has them). */
struct Geo
{
    int S;
    int tpr, tpp, tpb, n_waves;
    int win_y0, win_x0;
    int win_h, win_w;
    int seg;
    int x_row_step, x_col_step;
    int thread_rows;
    int seg_reads;
    int row_tasks;
    int taps;
    int w_stride;
    int acc_vgprs;
    /* dot2 path (16-bit window): the column the staged window starts at
     * before the tile's first window column, the halves per segment read,
     * the segment's offset in its first read, reads per window row, staged
     * halves per window row. */
    int d2_sh, d2_rw, d2_r0, d2_reads, d2_stage_w;
    /* Toeplitz MFMA path: staged halves per window row and the row stride. */
    int mf_stage_w, mf_row_stride;
};

Geo geo(const Spec& s)
{
    Geo g{};
    const rocke_direct_conv_problem_t* p = &s.problem;
    int S = p->stride;
    int pad_w = rocke_direct_conv_problem_pad_w(p);
    g.S = S;
    g.tpr = s.vec ? s.tile_w / s.vec : 0;
    if(s.mfma)
    {
        g.tpp = s.rows * s.wave_size;
    }
    else
    {
        g.tpp = s.rows ? (s.tile_h / s.rows) * g.tpr : 0;
    }
    g.tpb = s.planes * g.tpp;
    g.n_waves = s.wave_size ? g.tpb / s.wave_size : 0;
    g.taps = p->KH * p->KW;
    g.w_stride = cdiv(g.taps, kV) * kV;
    g.acc_vgprs = s.rows * s.vec;
    if(s.kind == Kind::Dgrad && S > 0)
    {
        g.win_y0 = -pyfloordiv(p->KH - 1 - p->PAD, S);
        g.win_x0 = -pyfloordiv(p->KW - 1 - pad_w, S);
        g.win_h = pyfloordiv(s.tile_h - 1 + p->PAD, S) - g.win_y0 + 1;
        g.win_w = pyfloordiv(s.tile_w - 1 + pad_w, S) - g.win_x0 + 1;
        g.seg = pyfloordiv(s.vec - 1 + pad_w, S) - g.win_x0 + 1;
        g.x_row_step = s.rows / S;
        g.x_col_step = s.vec / S;
        g.thread_rows = pyfloordiv(s.rows - 1 + p->PAD, S) - g.win_y0 + 1;
    }
    else
    {
        g.win_h = (s.tile_h - 1) * S + p->KH;
        g.win_w = (s.tile_w - 1) * S + p->KW;
        g.seg = (s.vec - 1) * S + p->KW;
        g.x_row_step = s.rows * S;
        g.x_col_step = s.vec * S;
        g.thread_rows = (s.rows - 1) * S + p->KH;
    }
    g.seg_reads = cdiv(g.seg, kV);
    g.row_tasks = s.planes * g.win_h;
    g.d2_sh = s.kind == Kind::Dgrad ? rocke_dwg::pymod(g.win_x0, kD2Vw)
                                    : rocke_dwg::pymod(-pad_w, kD2Vw);
    g.d2_rw = g.x_col_step % 8 == 0 ? 8 : 4;
    g.d2_r0 = g.d2_sh % g.d2_rw;
    g.d2_reads = cdiv(g.d2_r0 + g.seg + 1, g.d2_rw);
    g.d2_stage_w = cdiv(g.d2_sh + g.win_w + 1, kD2Vw) * kD2Vw;
    int mw = s.tile_w + 16 > g.d2_sh + g.win_w ? s.tile_w + 16 : g.d2_sh + g.win_w;
    g.mf_stage_w = cdiv(mw, kD2Vw) * kD2Vw;
    g.mf_row_stride = g.mf_stage_w % 16 == 8 ? g.mf_stage_w : g.mf_stage_w + 8;
    return g;
}

/* _read_ways(spec, rs): worst bank-conflict degree of the first 16-byte
 * window read at row stride rs (16-lane phases, distinct addresses that agree
 * modulo 256 bytes conflict). */
int read_ways(const Spec& s, const Geo& g, int rs)
{
    int worst = 1;
    for(int w = 0; w < g.n_waves; ++w)
    {
        std::map<std::pair<int, int>, std::set<long long>> groups;
        for(int lane = 0; lane < s.wave_size; ++lane)
        {
            int tid = w * s.wave_size + lane;
            int pl = tid / g.tpp, rem = tid % g.tpp;
            int ty = rem / g.tpr, tx = rem % g.tpr;
            long long e = ((long long)pl * g.win_h + (long long)ty * g.x_row_step) * rs
                          + (long long)tx * g.x_col_step;
            long long addr = 4 * e;
            groups[{lane / 16, (int)(addr % 256)}].insert(addr);
        }
        for(const auto& kv : groups)
        {
            if((int)kv.second.size() > worst)
            {
                worst = (int)kv.second.size();
            }
        }
    }
    return worst;
}

/* _row_stride(spec): wide enough for the last thread's 16-byte reads, then
 * the (fewest conflict ways, smallest) stride over the next 64 elements. */
int row_stride(const Spec& s, const Geo& g)
{
    int last = (g.tpr - 1) * g.x_col_step;
    int base = cdiv(last, kV) * kV + kV * g.seg_reads;
    int best_w = 0, best_rs = 0;
    bool have = false;
    for(int rs = base; rs < base + 64; rs += kV)
    {
        int w = read_ways(s, g, rs);
        if(!have || w < best_w || (w == best_w && rs < best_rs))
        {
            have = true;
            best_w = w;
            best_rs = rs;
        }
    }
    return best_rs;
}

/* _d2_read_ways(spec, rs): worst bank-conflict degree of the dot2 path's
 * first segment read (b64 / b128 of 16-bit pairs) at row stride rs halves:
 * distinct dwords per bank within a 32-lane (b64) or 16-lane (b128) phase. */
int d2_read_ways(const Spec& s, const Geo& g, int rs)
{
    const int rw = g.d2_rw;
    const int phase = rw == 4 ? 32 : 16;
    const int off = g.d2_sh - g.d2_r0;
    int worst = 1;
    for(int w = 0; w < g.n_waves; ++w)
    {
        std::map<std::pair<int, int>, std::set<long long>> banks;
        for(int lane = 0; lane < s.wave_size; ++lane)
        {
            int tid = w * s.wave_size + lane;
            int pl = tid / g.tpp, rem = tid % g.tpp;
            int ty = rem / g.tpr, tx = rem % g.tpr;
            long long e = ((long long)pl * g.win_h + (long long)ty * g.x_row_step) * rs
                          + (long long)tx * g.x_col_step + off;
            for(int d = 0; d < rw / 2; ++d)
            {
                long long dw = e / 2 + d;
                banks[{lane / phase, (int)(dw % 64)}].insert(dw);
            }
        }
        for(const auto& kv : banks)
        {
            if((int)kv.second.size() > worst)
            {
                worst = (int)kv.second.size();
            }
        }
    }
    return worst;
}

/* _d2_row_stride(spec): the (fewest conflict ways, smallest) row stride over
 * 16 candidates from the widest row the segment reads need. */
int d2_row_stride(const Spec& s, const Geo& g)
{
    int need = (g.tpr - 1) * g.x_col_step + g.d2_sh - g.d2_r0 + g.d2_reads * g.d2_rw;
    int widest = g.d2_stage_w > need ? g.d2_stage_w : need;
    int base = cdiv(widest, kD2Vw) * kD2Vw;
    int best_w = 0, best_rs = 0;
    bool have = false;
    for(int rs = base; rs < base + 128; rs += kD2Vw)
    {
        int w = d2_read_ways(s, g, rs);
        if(!have || w < best_w || (w == best_w && rs < best_rs))
        {
            have = true;
            best_w = w;
            best_rs = rs;
        }
    }
    return best_rs;
}

struct Lds
{
    int row_stride;
    long long lds_x_elems, lds_w_elems, red_elems, lds_bytes;
    /* dot2: the 16-bit window's row stride and halves; mfma: the window's and
     * the banded filter rows' halves. */
    int d2_row_stride;
    long long d2_lds_x_halves, mf_lds_x_halves, mf_lds_w_halves;
};

Lds lds_of(const Spec& s, const Geo& g)
{
    Lds l{};
    l.row_stride = row_stride(s, g);
    l.lds_x_elems = (long long)g.row_tasks * l.row_stride + kV;
    l.lds_w_elems = (long long)s.planes * g.w_stride + kV;
    l.red_elems = 2LL * g.n_waves * g.taps;
    l.mf_lds_x_halves = (long long)g.row_tasks * g.mf_row_stride + 2 * kD2Vw;
    l.mf_lds_w_halves = (long long)s.planes * s.problem.KH * 64;
    if(s.dot2 && !s.mfma)
    {
        /* + slack for the last row's over-read and one 16-byte dump slot. */
        l.d2_row_stride = d2_row_stride(s, g);
        l.d2_lds_x_halves = (long long)g.row_tasks * l.d2_row_stride + 2 * kD2Vw + 8;
    }
    if(s.kind == Kind::Wgrad)
    {
        l.lds_bytes = 4 * (l.lds_x_elems + l.red_elems);
    }
    else if(s.mfma)
    {
        l.lds_bytes = 2 * (l.mf_lds_x_halves + l.mf_lds_w_halves);
    }
    else if(s.dot2)
    {
        l.lds_bytes = 2 * l.d2_lds_x_halves + 4 * l.lds_w_elems;
    }
    else
    {
        l.lds_bytes = 4 * (l.lds_x_elems + l.lds_w_elems);
    }
    return l;
}

/* spec.validate() (raises ValueError in Python); false + reason on the first
 * check that fails, in Python's order. */
bool validate(const Spec& s, char* reason, size_t cap)
{
    const rocke_direct_conv_problem_t* p = &s.problem;
    if(!problem_dtype_ok(p))
    {
        rocke_spec_set_reasonf(reason,
                               cap,
                               "unsupported dtype '%s' (16-bit storage only)",
                               p->dtype ? p->dtype : "None");
        return false;
    }
    if(p->cpg != 1 || p->kpg != 1)
    {
        rocke_spec_set_reasonf(reason,
                               cap,
                               "depthwise (1 input and 1 output channel per group) only "
                               "(cpg %d, kpg %d)",
                               p->cpg,
                               p->kpg);
        return false;
    }
    if(p->dil_h != 1 || p->dil_w != 1)
    {
        rocke_spec_set_reason(reason, cap, "dilation is not supported");
        return false;
    }
    if(p->stride != 1 && p->stride != 2)
    {
        rocke_spec_set_reasonf(reason, cap, "stride %d not supported (1 or 2)", p->stride);
        return false;
    }
    if(p->PAD < 0 || rocke_direct_conv_problem_pad_w(p) < 0)
    {
        rocke_spec_set_reason(reason, cap, "negative padding");
        return false;
    }
    if(problem_ho(p) < 1 || problem_wo(p) < 1)
    {
        rocke_spec_set_reason(reason, cap, "empty output");
        return false;
    }
    if(s.rows != 1 && s.rows != 2 && s.rows != 4)
    {
        rocke_spec_set_reason(reason, cap, "rows must be 1, 2 or 4");
        return false;
    }
    if(s.mfma)
    {
        /* _validate_mfma */
        Geo gm = geo(s);
        if(s.wave_size != 64)
        {
            rocke_spec_set_reason(reason, cap, "mfma: the 16x16x32 lane mapping assumes wave64");
            return false;
        }
        if(p->stride != 1)
        {
            rocke_spec_set_reason(reason, cap, "mfma: stride 1 only");
            return false;
        }
        if(s.vec != 4)
        {
            rocke_spec_set_reason(
                reason, cap, "mfma: vec must be 4 (the 4 output columns of a lane)");
            return false;
        }
        if(s.tile_w % 16 != 0 || s.rows == 0 || s.tile_h % (16 * s.rows) != 0)
        {
            rocke_spec_set_reason(
                reason, cap, "mfma: tile_w a multiple of 16, tile_h of 16 * rows");
            return false;
        }
        if(gm.d2_sh + 15 + p->KW - 1 >= 32)
        {
            rocke_spec_set_reason(
                reason, cap, "mfma: a filter row must fit one 32-column chunk run");
            return false;
        }
        if(p->KH > 16 || p->KW > 16)
        {
            rocke_spec_set_reason(reason, cap, "mfma: filter too large");
            return false;
        }
        /* At stride 1 (the only stride MFMA takes) the dgrad window always starts at the
         * flipped filter: an invariant, not a refusal. */
        assert(s.kind != Kind::Dgrad
               || (p->PAD - gm.win_y0 == p->KH - 1
                   && rocke_direct_conv_problem_pad_w(p) - gm.win_x0 == p->KW - 1));
    }
    else if(s.vec != 4 && s.vec != 8)
    {
        rocke_spec_set_reason(reason, cap, "vec must be 4 or 8 (whole 16-byte LDS reads)");
        return false;
    }
    if(s.mfma && s.dot2)
    {
        rocke_spec_set_reason(reason, cap, "mfma and dot2 are exclusive");
        return false;
    }
    if(s.tile_h < 1 || s.tile_h % s.rows != 0)
    {
        rocke_spec_set_reason(reason, cap, "tile_h must be a positive multiple of rows");
        return false;
    }
    if(s.tile_w < 1 || s.tile_w % s.vec != 0)
    {
        rocke_spec_set_reason(reason, cap, "tile_w must be a positive multiple of vec");
        return false;
    }
    if(s.planes < 1)
    {
        rocke_spec_set_reason(reason, cap, "planes must be >= 1");
        return false;
    }
    Geo g = geo(s);
    if(s.wave_size <= 0 || g.tpb % s.wave_size != 0)
    {
        rocke_spec_set_reason(reason, cap, "threads per block must be whole waves");
        return false;
    }
    if(g.tpb > 1024)
    {
        rocke_spec_set_reason(reason, cap, "too many threads");
        return false;
    }
    if(s.waves_per_eu < 0)
    {
        rocke_spec_set_reason(reason, cap, "waves_per_eu must be >= 0");
        return false;
    }
    if(g.taps > kMaxTaps)
    {
        rocke_spec_set_reasonf(reason, cap, "%d taps exceed %d registers", g.taps, kMaxTaps);
        return false;
    }
    if(g.acc_vgprs > kMaxAcc && !s.mfma)
    {
        rocke_spec_set_reasonf(reason, cap, "%d accumulators exceed %d", g.acc_vgprs, kMaxAcc);
        return false;
    }
    if(s.dot2)
    {
        int step = s.kind == Kind::Dgrad ? s.tile_w / p->stride : s.tile_w * p->stride;
        if(step % kD2Vw != 0)
        {
            rocke_spec_set_reason(reason, cap, "dot2: the tile origin must advance by 8 columns");
            return false;
        }
        if(g.x_col_step % 4 != 0)
        {
            rocke_spec_set_reason(reason, cap, "dot2: thread column step must be a multiple of 4");
            return false;
        }
    }
    const long long eb = 2;
    long long total_c = rocke_direct_conv_problem_total_c(p);
    long long big = eb * p->N * total_c * p->H * p->W;
    long long b2 = eb * p->N * total_c * problem_ho(p) * problem_wo(p);
    long long b3 = eb * total_c * g.taps;
    if(b2 > big)
    {
        big = b2;
    }
    if(b3 > big)
    {
        big = b3;
    }
    if(big > kOobBase)
    {
        rocke_spec_set_reason(reason, cap, "tensors must fit below the masked-access offset");
        return false;
    }
    if(s.kind == Kind::Dgrad)
    {
        int S = p->stride;
        /* vec (4 or 8) is always a multiple of the stride (1 or 2). */
        if(s.rows % S != 0)
        {
            rocke_spec_set_reasonf(reason, cap, "rows must be a multiple of the stride %d", S);
            return false;
        }
        if(g.x_col_step % kV != 0)
        {
            rocke_spec_set_reasonf(
                reason, cap, "vec / stride must be a multiple of %d (whole 16-byte LDS reads)", kV);
            return false;
        }
    }
    if(s.kind == Kind::Wgrad)
    {
        if(s.target_blocks < 1)
        {
            rocke_spec_set_reason(reason, cap, "target_blocks must be >= 1");
            return false;
        }
        if(s.wave_size != 64)
        {
            rocke_spec_set_reason(reason, cap, "the half-wave butterfly assumes wave64");
            return false;
        }
    }
    return true;
}

/* is_valid_direct_nchw_dw_*_spec(spec, arch). */
bool is_valid(const Spec& s, const char* arch, char* reason, size_t cap)
{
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
    if(!validate(s, reason, cap))
    {
        return false;
    }
    /* mma_reason (the Toeplitz path's 16x16x32 atom) / _DOT2_BF16_ARCHES */
    if(s.mfma
       && !rocke_dnchw::mma_check(
           target, arch, "16x16x32", 16, 32, problem_is_bf16(&s.problem), reason, cap))
    {
        return false;
    }
    if(s.dot2 && problem_is_bf16(&s.problem) && strcmp(arch, "gfx950") != 0)
    {
        rocke_spec_set_reasonf(reason, cap, "dot2: no bf16 dot2 on %s", arch);
        return false;
    }
    Geo g = geo(s);
    return rocke_dnchw::launch_arch_check(
        target, s.wave_size, g.tpb, lds_of(s, g).lds_bytes, reason, cap);
}

rocke_status_t kernel_name(const Spec& s, char* out, size_t out_cap)
{
    const rocke_direct_conv_problem_t* p = &s.problem;
    int pad_w = rocke_direct_conv_problem_pad_w(p);
    char f[96], t[48], r[48], pl[32], wpe[32];
    if(pad_w != p->PAD)
    {
        snprintf(f, sizeof f, "f%dx%ds%dp%dq%d", p->KH, p->KW, p->stride, p->PAD, pad_w);
    }
    else
    {
        snprintf(f, sizeof f, "f%dx%ds%dp%d", p->KH, p->KW, p->stride, p->PAD);
    }
    snprintf(t, sizeof t, "t%dx%d", s.tile_h, s.tile_w);
    snprintf(r, sizeof r, "r%dv%d", s.rows, s.vec);
    snprintf(pl, sizeof pl, "pl%d", s.planes);
    wpe[0] = '\0';
    if(s.waves_per_eu)
    {
        snprintf(wpe, sizeof wpe, "wpe%d", s.waves_per_eu);
    }
    const char* parts[] = {
        f, t, r, pl, wpe, problem_is_bf16(p) ? "bf16" : "", s.dot2 ? "d2" : "", s.mfma ? "mf" : ""};
    if(s.kind != Kind::Wgrad)
    {
        return rocke_kernel_name_join(
            s.name, parts, sizeof(parts) / sizeof(parts[0]), NULL, NULL, 0, out, out_cap, NULL);
    }
    char base[512];
    rocke_status_t st = rocke_kernel_name_join(
        s.name, parts, sizeof(parts) / sizeof(parts[0]), NULL, NULL, 0, base, sizeof base, NULL);
    if(st != ROCKE_OK)
    {
        return st;
    }
    char tb[32];
    snprintf(tb, sizeof tb, "tb%d", s.target_blocks);
    const char* wparts[] = {tb};
    return rocke_kernel_name_join(base, wparts, 1, NULL, NULL, 0, out, out_cap, NULL);
}

long long wgrad_n_units(const Spec& s)
{
    const rocke_direct_conv_problem_t* p = &s.problem;
    return (long long)cdiv(p->N, s.planes) * cdiv(problem_ho(p), s.tile_h)
           * cdiv(problem_wo(p), s.tile_w);
}

long long wgrad_n_partitions(const Spec& s)
{
    long long u = wgrad_n_units(s);
    long long c = rocke_direct_conv_problem_total_c(&s.problem);
    long long t = (s.target_blocks + c - 1) / c;
    return u < t ? u : t;
}

void grid_of(const Spec& s, int grid[3])
{
    const rocke_direct_conv_problem_t* p = &s.problem;
    if(s.kind == Kind::Wgrad)
    {
        grid[0] = (int)rocke_direct_conv_problem_total_c(p);
        grid[1] = (int)wgrad_n_partitions(s);
        grid[2] = 1;
        return;
    }
    int oh = s.kind == Kind::Dgrad ? p->H : problem_ho(p);
    int ow = s.kind == Kind::Dgrad ? p->W : problem_wo(p);
    long long nc = (long long)p->N * rocke_direct_conv_problem_total_c(p);
    long long n
        = (long long)cdiv(ow, s.tile_w) * cdiv(oh, s.tile_h) * ((nc + s.planes - 1) / s.planes);
    grid[0] = (int)n;
    grid[1] = 1;
    grid[2] = 1;
}

/* ------------------------------------------------------------------------ */
/* Builders                                                                 */
/* ------------------------------------------------------------------------ */

/* plane(pj) -> (element offset base, in-range predicate emitter). */
using PlaneFn = std::function<std::pair<V, std::function<V()>>(V)>;

/* _stage_window: the window of every plane, win_h rows of win_w columns from
 * row iy0 / column ix0 of a p_H x p_W plane, into LDS (fp32,
 * [plane][row][col]); every element outside the image or past the planes
 * reads zero. */
void stage_window(Em& e,
                  const Spec& s,
                  const Geo& g,
                  int RS,
                  V lds,
                  V rsrc,
                  V lane,
                  V wave,
                  V iy0,
                  V ix0,
                  V p_H,
                  V p_W,
                  const PlaneFn& plane,
                  V dump,
                  V c0,
                  V eb,
                  V oob)
{
    rocke_ir_builder_t* b = e.b;
    const char* dtype = s.problem.dtype;
    const int WAVE = s.wave_size, NW = g.n_waves;
    const int WH = g.win_h, RT = g.row_tasks;
    for(const auto& seg : col_segments(g.win_w, WAVE))
    {
        const int c_start = std::get<0>(seg), width = std::get<1>(seg), lpr = std::get<2>(seg);
        const int rpp = WAVE / lpr;
        V lr = e.divi(lane, lpr);
        V lc = e.modi(lane, lpr);
        struct Col
        {
            V c, ix, cok;
            bool past_row;
        };
        std::vector<Col> cols;
        for(int q = 0; q < cdiv(width, lpr); ++q)
        {
            V c = e.addi(lc, c_start + q * lpr);
            V ix = e.add(ix0, c);
            V ge = e.ge(ix, c0);
            V lt = e.lt(ix, p_W);
            V cok = e.land(ge, lt);
            if((q + 1) * lpr > width)
            {
                V t = e.lti(c, c_start + width);
                cok = e.land(cok, t);
            }
            cols.push_back({c, ix, cok, c_start + (q + 1) * lpr > RS});
        }
        const int n_pass = cdiv(RT, NW * rpp);
        for(int i = 0; i < n_pass; ++i)
        {
            V j1 = e.addi(wave, i * NW);
            V j2 = e.muli(j1, rpp);
            V j = e.add(j2, lr);
            V pj = e.divi(j, WH);
            V r = e.modi(j, WH);
            std::pair<V, std::function<V()>> gp = plane(pj);
            V gg = gp.first;
            V iy = e.add(iy0, r);
            V gok = gp.second();
            V iy_ge = e.ge(iy, c0);
            V iy_lt = e.lt(iy, p_H);
            V iy_ok = e.land(iy_ge, iy_lt);
            V rok = e.land(gok, iy_ok);
            const bool partial = (i + 1) * NW * rpp > RT;
            if(partial)
            {
                V t = e.lti(j, RT);
                rok = e.land(rok, t);
            }
            V ro1 = e.mul(gg, p_H);
            V ro2 = e.add(ro1, iy);
            V row_off = e.mul(ro2, p_W);
            V lds_row = e.muli(j, RS);
            for(const Col& col : cols)
            {
                V ok = e.land(rok, col.cok);
                V o1 = e.add(row_off, col.ix);
                V o2 = e.mul(o1, eb);
                V off = e.select(ok, o2, oob);
                V ld = rocke_dconv_scalar_load(b, dtype, rsrc, off, c0);
                V v = rocke_b_cast_to_f32(b, ld);
                V idx = e.add(lds_row, col.c);
                V keep = NULL;
                if(col.past_row)
                {
                    keep = e.lti(col.c, RS);
                }
                if(partial)
                {
                    V jt = e.lti(j, RT);
                    keep = keep == NULL ? jt : e.land(keep, jt);
                }
                if(keep != NULL)
                {
                    idx = e.select(keep, idx, dump);
                }
                e.smem_store(lds, c0, idx, v, 1);
            }
        }
    }
}

std::vector<V> read4(Em& e, V lds, V c0, V idx)
{
    V v = e.smem_load(lds, c0, idx, rocke_f32(), kV);
    std::vector<V> out;
    for(int t = 0; t < kV; ++t)
    {
        out.push_back(rocke_b_vec_extract(e.b, v, t));
    }
    return out;
}

/* chain(widths, body, extent) of the dot2 / mfma paths: body(widths[0]) when
 * extent % widths[0] == 0, else the next width (the last one unconditionally). */
void width_chain(Em& e,
                 const std::vector<int>& widths,
                 size_t at,
                 const std::function<void(int)>& body,
                 V extent,
                 V c0)
{
    int vw = widths[at];
    if(at + 1 == widths.size())
    {
        body(vw);
        return;
    }
    V m = e.modi(extent, vw);
    V cond = e.eq(m, c0);
    rocke_if_else_t br = rocke_b_scf_if_else(e.b, cond);
    if(br.then_region == NULL || br.else_region == NULL)
    {
        return;
    }
    rocke_b_region_enter(e.b, br.then_region);
    body(vw);
    rocke_b_region_leave(e.b);
    rocke_b_region_enter(e.b, br.else_region);
    width_chain(e, widths, at + 1, body, extent, c0);
    rocke_b_region_leave(e.b);
}

/* The 16-bit window of the dot2 / mfma paths -> LDS: whole vw-wide vectors
 * from the 8-aligned image column ix0a, rows of RSH halves (_build_*_body's
 * stage(vw)). */
void stage_window16(Em& e,
                    const char* dtype,
                    const rocke_type_t* DT,
                    int vw,
                    int SW,
                    int RT,
                    int WH,
                    int RSH,
                    int T,
                    V tid,
                    V X16,
                    V x_rsrc,
                    V iy0,
                    V ix0a,
                    V in_H,
                    V in_W,
                    const PlaneFn& plane,
                    V dump,
                    V c0,
                    V eb,
                    V oob)
{
    rocke_ir_builder_t* b = e.b;
    const int nv = SW / vw;
    const int tasks = RT * nv;
    for(int i = 0; i < cdiv(tasks, T); ++i)
    {
        V ee = i ? e.addi(tid, (int64_t)i * T) : tid;
        V j = e.divi(ee, nv);
        V v = e.modi(ee, nv);
        V pj = e.divi(j, WH);
        V r = e.modi(j, WH);
        std::pair<V, std::function<V()>> gp = plane(pj);
        V gg = gp.first;
        V iy = e.add(iy0, r);
        V ix_1 = e.muli(v, vw);
        V ix = e.add(ix0a, ix_1);
        V gok = gp.second();
        V iy_ge = e.ge(iy, c0);
        V iy_lt = e.lt(iy, in_H);
        V iy_ok = e.land(iy_ge, iy_lt);
        V ok = e.land(gok, iy_ok);
        V ix_ge = e.ge(ix, c0);
        V ix_lt = e.lt(ix, in_W);
        V ix_ok = e.land(ix_ge, ix_lt);
        ok = e.land(ok, ix_ok);
        const bool partial = (i + 1) * T > tasks;
        if(partial)
        {
            V t = e.lti(ee, tasks);
            ok = e.land(ok, t);
        }
        V o1 = e.mul(gg, in_H);
        V o2 = e.add(o1, iy);
        V o3 = e.mul(o2, in_W);
        V o4 = e.add(o3, ix);
        V o5 = e.mul(o4, eb);
        V off = e.select(ok, o5, oob);
        V val = vw == 1 ? rocke_dconv_scalar_load(b, dtype, x_rsrc, off, c0)
                        : rocke_b_buffer_load_vN(b, x_rsrc, off, c0, DT, vw);
        V i1 = e.muli(j, RSH);
        V i2 = e.muli(v, vw);
        V idx = e.add(i1, i2);
        if(partial)
        {
            V t = e.lti(ee, tasks);
            idx = e.select(t, idx, dump);
        }
        e.smem_store(X16, c0, idx, val, vw);
    }
}

/* Insertion-ordered map of the dot2 path's lone taps ((i, jx) -> (col, tap)),
 * with Python dict semantics (overwrite keeps the slot, pop removes). */
struct LoneMap
{
    std::vector<std::pair<std::pair<int, int>, std::pair<int, int>>> items;
    void set(std::pair<int, int> k, std::pair<int, int> v)
    {
        for(auto& kv : items)
        {
            if(kv.first == k)
            {
                kv.second = v;
                return;
            }
        }
        items.push_back({k, v});
    }
    bool pop(std::pair<int, int> k, std::pair<int, int>* v)
    {
        for(size_t i = 0; i < items.size(); ++i)
        {
            if(items[i].first == k)
            {
                *v = items[i].second;
                items.erase(items.begin() + (long)i);
                return true;
            }
        }
        return false;
    }
};

/* _build_dot2_body: window staging (16-bit, whole vectors), the tap pairs
 * and the v_dot2c compute, and the vector-store epilogue. */
void build_dot2_body(Em& e,
                     const Spec& s,
                     const Geo& g,
                     const Lds& l,
                     V X16,
                     V W_lds,
                     V x_rsrc,
                     V y_rsrc,
                     V tid,
                     V iy0,
                     V ix0,
                     V in_H,
                     V in_W,
                     V out_H,
                     V out_W,
                     V oy0,
                     V ox0,
                     V g0,
                     V NC,
                     const PlaneFn& plane,
                     V c0,
                     V eb,
                     V oob)
{
    rocke_ir_builder_t* b = e.b;
    const rocke_direct_conv_problem_t* p = &s.problem;
    const char* dtype = p->dtype;
    const rocke_type_t* DT = rocke_dconv_io_type(b, dtype);
    const rocke_type_t* PT = rocke_vector_type(b, DT, 2);
    const int KH = p->KH, KW = p->KW, S = p->stride;
    const int PAD = p->PAD, PAD_W = rocke_direct_conv_problem_pad_w(p);
    const int RY = s.rows, RX = s.vec;
    const int T = g.tpb;
    const int WH = g.win_h, RSH = l.d2_row_stride, SW = g.d2_stage_w;
    const int RT = g.row_tasks;
    const int KK = g.taps, WS = g.w_stride;
    const int TPR = g.tpr, TPP = g.tpp;
    const int SH = g.d2_sh, RW = g.d2_rw, R0 = g.d2_r0, NR = g.d2_reads;
    const bool DG = s.kind == Kind::Dgrad;

    V ix0a = e.subi(ix0, SH);
    V dump = e.ci(l.d2_lds_x_halves - 2 * kD2Vw);

    /* window -> LDS (16-bit), whole vectors */
    width_chain(
        e,
        {8, 4, 2, 1},
        0,
        [&](int vw) {
            stage_window16(e,
                           dtype,
                           DT,
                           vw,
                           SW,
                           RT,
                           WH,
                           RSH,
                           T,
                           tid,
                           X16,
                           x_rsrc,
                           iy0,
                           ix0a,
                           in_H,
                           in_W,
                           plane,
                           dump,
                           c0,
                           eb,
                           oob);
        },
        in_W,
        c0);
    rocke_b_sync(b);

    /* taps (fp32 in LDS) -> packed 16-bit pairs */
    V pc = e.divi(tid, TPP);
    V rem = e.modi(tid, TPP);
    V ty = e.divi(rem, TPR);
    V tx = e.modi(rem, TPR);

    V w_base = e.muli(pc, WS);
    std::vector<V> w;
    for(int t = 0; t < WS / kV; ++t)
    {
        V idx = e.addi(w_base, t * kV);
        std::vector<V> r4 = read4(e, W_lds, c0, idx);
        w.insert(w.end(), r4.begin(), r4.end());
    }
    w.resize((size_t)KK);
    V zf = rocke_b_const_f32(b, 0.0);
    V zero16 = rocke_b_cast_f32_to(b, zf, DT);
    std::map<std::pair<int, int>, V> tap_pairs; /* (ta, tb or -1) */
    auto tap_pair = [&](int ta, int tb) -> V {
        auto key = std::make_pair(ta, tb);
        auto it = tap_pairs.find(key);
        if(it != tap_pairs.end())
        {
            return it->second;
        }
        V lo = rocke_b_cast_f32_to(b, w[(size_t)ta], DT);
        V hi = tb < 0 ? zero16 : rocke_b_cast_f32_to(b, w[(size_t)tb], DT);
        V lh[2] = {lo, hi};
        V pk = rocke_b_vec_pack(b, lh, 2, DT);
        tap_pairs[key] = pk;
        return pk;
    };

    /* compute */
    V xb1 = e.muli(pc, WH);
    V xb2 = e.muli(ty, g.x_row_step);
    V xb3 = e.add(xb1, xb2);
    V xb4 = e.muli(xb3, RSH);
    V xb5 = e.muli(tx, g.x_col_step);
    V xb6 = e.addi(xb5, SH - R0);
    V x_base = e.add(xb4, xb6);
    V zero = rocke_b_const_f32(b, 0.0);
    std::vector<std::vector<V>> acc((size_t)RY, std::vector<V>((size_t)RX, zero));
    /* A lone tap pairs with the lone tap of the same output one window row
     * below when both read the same column (vertical pairs start on even
     * thread rows); filters below 5 wide keep the zero-tap partner. */
    const bool VPAIR = KW >= 5;
    using Memo = std::map<int, V>;
    struct Row
    {
        std::vector<V> words;
        Memo memo;
    };
    const rocke_type_t* I32V1 = rocke_i32();
    auto pair_of = [&](V wd) -> V {
        V one[1] = {wd};
        V pk = rocke_b_vec_pack(b, one, 1, I32V1);
        return rocke_b_vec_bitcast(b, pk, PT);
    };
    auto row_pair = [&](Row& rw, int c) -> V {
        auto it = rw.memo.find(c);
        if(it != rw.memo.end())
        {
            return it->second;
        }
        int q = R0 + c;
        V wd;
        if(q % 2 == 0)
        {
            wd = rw.words[(size_t)(q / 2)];
        }
        else
        {
            wd = rocke_b_byte_perm(
                b, rw.words[(size_t)((q + 1) / 2)], rw.words[(size_t)((q - 1) / 2)], 0x05040302);
        }
        V pv = pair_of(wd);
        rw.memo[c] = pv;
        return pv;
    };
    std::map<std::pair<int, int>, V> vmemo;
    auto vert_pair = [&](int lrow, const Row& lo, const Row& hi, int c) -> V {
        auto key = std::make_pair(lrow, c);
        auto it = vmemo.find(key);
        if(it != vmemo.end())
        {
            return it->second;
        }
        int q = R0 + c;
        int64_t sel = q % 2 == 0 ? 0x05040100 : 0x07060302;
        V wd = rocke_b_byte_perm(b, hi.words[(size_t)(q / 2)], lo.words[(size_t)(q / 2)], sel);
        V pv = pair_of(wd);
        vmemo[key] = pv;
        return pv;
    };
    const rocke_type_t* WV = rocke_vector_type(b, rocke_i32(), RW / 2);
    Row prev;
    bool have_prev = false;
    LoneMap pending;
    for(int lrow = 0; lrow < g.thread_rows; ++lrow)
    {
        V rb = e.addi(x_base, (int64_t)lrow * RSH);
        Row cur;
        for(int t = 0; t < NR; ++t)
        {
            V idx = e.addi(rb, t * RW);
            V v = e.smem_load(X16, c0, idx, DT, RW);
            V vi = rocke_b_vec_bitcast(b, v, WV);
            for(int q = 0; q < RW / 2; ++q)
            {
                cur.words.push_back(rocke_b_vec_extract(b, vi, q));
            }
        }
        LoneMap new_pending, lone_here;
        for(int i = 0; i < RY; ++i)
        {
            std::vector<int> khs;
            if(DG)
            {
                for(int kh = 0; kh < KH; ++kh)
                {
                    if(rocke_dwg::pymod(i + PAD - kh, S) == 0
                       && pyfloordiv(i + PAD - kh, S) - g.win_y0 == lrow)
                    {
                        khs.push_back(kh);
                    }
                }
            }
            else if(lrow - i * S >= 0 && lrow - i * S < KH)
            {
                khs.push_back(lrow - i * S);
            }
            for(int kh : khs)
            {
                for(int jx = 0; jx < RX; ++jx)
                {
                    std::vector<std::pair<int, int>> terms;
                    for(int kw = 0; kw < KW; ++kw)
                    {
                        int col;
                        if(!DG)
                        {
                            col = jx * S + kw;
                        }
                        else if(rocke_dwg::pymod(jx + PAD_W - kw, S) == 0)
                        {
                            col = pyfloordiv(jx + PAD_W - kw, S) - g.win_x0;
                        }
                        else
                        {
                            continue;
                        }
                        terms.push_back({col, kh * KW + kw});
                    }
                    std::sort(terms.begin(), terms.end());
                    V a = acc[(size_t)i][(size_t)jx];
                    size_t n = 0;
                    while(n < terms.size())
                    {
                        int col = terms[n].first, ta = terms[n].second;
                        if(n + 1 < terms.size() && terms[n + 1].first == col + 1)
                        {
                            V xp = row_pair(cur, col);
                            V tp = tap_pair(ta, terms[n + 1].second);
                            a = rocke_b_fdot2(b, xp, tp, a);
                            n += 2;
                        }
                        else if(VPAIR)
                        {
                            lone_here.set({i, jx}, {col, ta});
                            n += 1;
                        }
                        else
                        {
                            V xp = row_pair(cur, col);
                            V tp = tap_pair(ta, -1);
                            a = rocke_b_fdot2(b, xp, tp, a);
                            n += 1;
                        }
                    }
                    acc[(size_t)i][(size_t)jx] = a;
                }
            }
        }
        /* Lone taps: pair with the pending ones of the row above, else keep
         * (even row) or emit alone (odd row). */
        for(const auto& kv : lone_here.items)
        {
            int i = kv.first.first, jx = kv.first.second;
            int col = kv.second.first, ta = kv.second.second;
            std::pair<int, int> up;
            bool has_up = pending.pop(kv.first, &up);
            V& a = acc[(size_t)i][(size_t)jx];
            if(has_up && up.first == col)
            {
                V xp = vert_pair(lrow - 1, prev, cur, col);
                V tp = tap_pair(up.second, ta);
                a = rocke_b_fdot2(b, xp, tp, a);
            }
            else if(lrow % 2 == 0)
            {
                new_pending.set(kv.first, {col, ta});
            }
            else
            {
                V xp = row_pair(cur, col);
                V tp = tap_pair(ta, -1);
                a = rocke_b_fdot2(b, xp, tp, a);
            }
            if(has_up && up.first != col)
            {
                V xp = row_pair(prev, up.first);
                V tp = tap_pair(up.second, -1);
                a = rocke_b_fdot2(b, xp, tp, a);
            }
        }
        for(const auto& kv : pending.items)
        {
            int i = kv.first.first, jx = kv.first.second;
            V xp = row_pair(prev, kv.second.first);
            V tp = tap_pair(kv.second.second, -1);
            acc[(size_t)i][(size_t)jx] = rocke_b_fdot2(b, xp, tp, acc[(size_t)i][(size_t)jx]);
        }
        pending = new_pending;
        prev = cur;
        have_prev = true;
    }
    (void)have_prev;
    for(const auto& kv : pending.items)
    {
        int i = kv.first.first, jx = kv.first.second;
        V xp = row_pair(prev, kv.second.first);
        V tp = tap_pair(kv.second.second, -1);
        acc[(size_t)i][(size_t)jx] = rocke_b_fdot2(b, xp, tp, acc[(size_t)i][(size_t)jx]);
    }

    /* epilogue: vector stores */
    V gg = e.add(g0, pc);
    V gok = e.lt(gg, NC);
    V hw = e.mul(out_H, out_W);
    V y_plane = e.mul(gg, hw);
    V oyt1 = e.muli(ty, RY);
    V oy_t = e.add(oy0, oyt1);
    V oxt1 = e.muli(tx, RX);
    V ox_t = e.add(ox0, oxt1);
    std::vector<std::vector<V>> outs((size_t)RY);
    for(int i = 0; i < RY; ++i)
    {
        for(int jx = 0; jx < RX; ++jx)
        {
            outs[(size_t)i].push_back(rocke_b_cast_f32_to(b, acc[(size_t)i][(size_t)jx], DT));
        }
    }
    std::vector<int> widths;
    for(int wv : {RX, 2, 1})
    {
        if(std::find(widths.begin(), widths.end(), wv) == widths.end())
        {
            widths.push_back(wv);
        }
    }
    std::sort(widths.rbegin(), widths.rend());
    width_chain(
        e,
        widths,
        0,
        [&](int vw) {
            for(int i = 0; i < RY; ++i)
            {
                V oy = e.addi(oy_t, i);
                V oyl = e.lt(oy, out_H);
                V rok = e.land(gok, oyl);
                V yr1 = e.mul(oy, out_W);
                V y_row = e.add(y_plane, yr1);
                for(int j0 = 0; j0 < RX; j0 += vw)
                {
                    V ox = j0 ? e.addi(ox_t, j0) : ox_t;
                    V oxl = e.lt(ox, out_W);
                    V ok = e.land(rok, oxl);
                    V o1 = e.add(y_row, ox);
                    V o2 = e.mul(o1, eb);
                    V off = e.select(ok, o2, oob);
                    if(vw == 1)
                    {
                        rocke_dconv_scalar_store(
                            b, dtype, y_rsrc, off, c0, acc[(size_t)i][(size_t)j0]);
                    }
                    else
                    {
                        V pk = rocke_b_vec_pack(b, &outs[(size_t)i][(size_t)j0], vw, DT);
                        rocke_b_buffer_store_vN(b, y_rsrc, off, c0, pk);
                    }
                }
            }
        },
        out_W,
        c0);
}

/* _build_mfma_body: the depthwise stencil of a plane as dense 16x16x32
 * MFMAs against banded (Toeplitz) filter rows (stride 1). */
void build_mfma_body(Em& e,
                     const Spec& s,
                     const Geo& g,
                     const Lds& l,
                     const rocke_dconv_params_t& params,
                     V w_rsrc,
                     V x_rsrc,
                     V y_rsrc,
                     V C,
                     V NC,
                     V c0,
                     V eb,
                     V oob)
{
    rocke_ir_builder_t* b = e.b;
    const rocke_direct_conv_problem_t* p = &s.problem;
    const char* dtype = p->dtype;
    const bool bf16 = problem_is_bf16(p);
    const rocke_type_t* DT = rocke_dconv_io_type(b, dtype);
    const int KH = p->KH, KW = p->KW;
    const int TH = s.tile_h, TW = s.tile_w, P = s.planes, WPP = s.rows;
    const int T = g.tpb;
    const int WAVE = s.wave_size;
    const int WH = g.win_h, RSH = g.mf_row_stride, SW = g.mf_stage_w, RT = g.row_tasks;
    const int SH = g.d2_sh;
    const bool DG = s.kind == Kind::Dgrad;
    const int KK = KH * KW;
    V in_H = DG ? params.p_Ho : params.p_Hi;
    V in_W = DG ? params.p_Wo : params.p_Wi;
    V out_H = DG ? params.p_Hi : params.p_Ho;
    V out_W = DG ? params.p_Wi : params.p_Wo;

    V X16 = e.smem_alloc_1d(DT, (int)l.mf_lds_x_halves, "lds_x");
    V F16 = e.smem_alloc_1d(DT, (int)l.mf_lds_w_halves, "lds_w");
    V dump = e.ci(l.mf_lds_x_halves - 2 * kD2Vw);

    V tid = rocke_b_thread_id_x(b);
    V bid = rocke_b_block_id_x(b);
    V n_tw = e.cdivi(out_W, TW);
    V n_th = e.cdivi(out_H, TH);
    V tw_i = e.mod(bid, n_tw);
    V rest = e.div(bid, n_tw);
    V th_i = e.mod(rest, n_th);
    V pg = e.div(rest, n_th);
    V oy0 = e.muli(th_i, TH);
    V ox0 = e.muli(tw_i, TW);
    V iy0, ix0;
    if(DG)
    {
        iy0 = e.addi(oy0, g.win_y0);
        ix0 = e.addi(ox0, g.win_x0);
    }
    else
    {
        iy0 = e.subi(oy0, p->PAD);
        ix0 = e.subi(ox0, rocke_direct_conv_problem_pad_w(p));
    }
    V g0 = e.muli(pg, P);
    V ix0a = e.subi(ix0, SH);

    /* zero-padded filter rows -> LDS: [plane][r][64], taps at 24 .. */
    const int FW = P * KH * 64;
    for(int i = 0; i < cdiv(FW, T); ++i)
    {
        V ee = i ? e.addi(tid, (int64_t)i * T) : tid;
        V pl = e.divi(ee, KH * 64);
        V rem = e.modi(ee, KH * 64);
        V ri = e.divi(rem, 64);
        V dc_1 = e.modi(rem, 64);
        V dc = e.subi(dc_1, 24);
        V gg = e.add(g0, pl);
        V g_ok = e.lt(gg, NC);
        V d_ge = e.ge(dc, c0);
        V d_lt = e.lti(dc, KW);
        V d_ok = e.land(d_ge, d_lt);
        V ok = e.land(g_ok, d_ok);
        const bool partial = (i + 1) * T > FW;
        if(partial)
        {
            V t = e.lti(ee, FW);
            ok = e.land(ok, t);
        }
        V tap;
        if(DG)
        {
            V last = e.ci(KK - 1);
            V t1 = e.muli(ri, KW);
            V t2 = e.add(t1, dc);
            tap = e.sub(last, t2);
        }
        else
        {
            V t1 = e.muli(ri, KW);
            tap = e.add(t1, dc);
        }
        V o1 = e.mod(gg, C);
        V o2 = e.muli(o1, KK);
        V o3 = e.add(o2, tap);
        V o4 = e.mul(o3, eb);
        V off = e.select(ok, o4, oob);
        V v = rocke_dconv_scalar_load(b, dtype, w_rsrc, off, c0);
        V idx = ee;
        if(partial)
        {
            V t = e.lti(ee, FW);
            V last = e.ci(FW - 1);
            idx = e.select(t, ee, last);
        }
        e.smem_store(F16, c0, idx, v, 1);
    }

    /* window -> LDS (16-bit), whole vectors from the 8-aligned column */
    PlaneFn plane = [&](V pj) {
        V gg = e.add(g0, pj);
        return std::make_pair(gg, std::function<V()>([&e, gg, NC]() { return e.lt(gg, NC); }));
    };
    width_chain(
        e,
        {8, 4, 2, 1},
        0,
        [&](int vw) {
            stage_window16(e,
                           dtype,
                           DT,
                           vw,
                           SW,
                           RT,
                           WH,
                           RSH,
                           T,
                           tid,
                           X16,
                           x_rsrc,
                           iy0,
                           ix0a,
                           in_H,
                           in_W,
                           plane,
                           dump,
                           c0,
                           eb,
                           oob);
        },
        in_W,
        c0);
    rocke_b_sync(b);

    /* per wave: plane, sub-tile rows; per lane: column / row, chunk */
    V wave = e.divi(tid, WAVE);
    V lane = e.modi(tid, WAVE);
    V pl = e.divi(wave, WPP);
    V wr = e.modi(wave, WPP);
    V l16 = e.modi(lane, 16);
    V q = e.divi(lane, 16);

    /* Banded filter rows (A): lane (w = l16, chunk q) holds f[r, 8q + e - SH - w]. */
    V ab1 = e.muli(pl, KH * 64);
    V ab2 = e.muli(q, 8);
    V ab3 = e.add(ab1, ab2);
    V ab4 = e.sub(ab3, l16);
    V a_base = e.addi(ab4, 24 - SH);
    std::vector<V> A;
    for(int r = 0; r < KH; ++r)
    {
        std::vector<V> vals;
        for(int ee = 0; ee < 8; ++ee)
        {
            V idx = e.addi(a_base, r * 64 + ee);
            vals.push_back(e.smem_load(F16, c0, idx, DT, 1));
        }
        std::vector<V> sc;
        for(V x : vals)
        {
            sc.push_back(rocke_b_vec_extract(b, x, 0));
        }
        A.push_back(rocke_b_vec_pack(b, sc.data(), (int)sc.size(), DT));
    }

    const int NSH = TH / 16 / WPP;
    V xb1 = e.muli(pl, WH);
    V xb2 = e.muli(wr, NSH * 16);
    V xb3 = e.add(xb1, xb2);
    V xb4 = e.add(xb3, l16);
    V xb5 = e.muli(xb4, RSH);
    V xb6 = e.muli(q, 8);
    V x_base = e.add(xb5, xb6);
    V gg = e.add(g0, pl);
    V gok = e.lt(gg, NC);
    V hw = e.mul(out_H, out_W);
    V y_plane = e.mul(gg, hw);
    V ow1 = e.muli(wr, NSH * 16);
    V ow2 = e.add(oy0, ow1);
    V oy_w = e.add(ow2, l16);
    V ol1 = e.muli(q, 4);
    V ox_l = e.add(ox0, ol1);

    /* Each sub-tile is stored as soon as it is done (4 live accumulators). */
    for(int sh = 0; sh < NSH; ++sh)
    {
        for(int sw = 0; sw < TW / 16; ++sw)
        {
            V acc = rocke_b_zero_vec_f32(b, 4);
            for(int r = 0; r < KH; ++r)
            {
                V idx = e.addi(x_base, (int64_t)(16 * sh + r) * RSH + 16 * sw);
                V bv = e.smem_load(X16, c0, idx, DT, 8);
                acc = e.mfma16x16x32(bf16, A[(size_t)r], bv, acc);
            }
            width_chain(
                e,
                {4, 2, 1},
                0,
                [&](int vw) {
                    V oy = sh ? e.addi(oy_w, 16 * sh) : oy_w;
                    V oyl = e.lt(oy, out_H);
                    V rok = e.land(gok, oyl);
                    V yr1 = e.mul(oy, out_W);
                    V y_row = e.add(y_plane, yr1);
                    std::vector<V> outs;
                    for(int t = 0; t < 4; ++t)
                    {
                        V x = rocke_b_vec_extract(b, acc, t);
                        outs.push_back(rocke_b_cast_f32_to(b, x, DT));
                    }
                    for(int j0 = 0; j0 < 4; j0 += vw)
                    {
                        V ox = (sw || j0) ? e.addi(ox_l, 16 * sw + j0) : ox_l;
                        V oxl = e.lt(ox, out_W);
                        V ok = e.land(rok, oxl);
                        V o1 = e.add(y_row, ox);
                        V o2 = e.mul(o1, eb);
                        V off = e.select(ok, o2, oob);
                        if(vw == 1)
                        {
                            V x = rocke_b_vec_extract(b, acc, j0);
                            rocke_dconv_scalar_store(b, dtype, y_rsrc, off, c0, x);
                        }
                        else
                        {
                            V pk = rocke_b_vec_pack(b, &outs[(size_t)j0], vw, DT);
                            rocke_b_buffer_store_vN(b, y_rsrc, off, c0, pk);
                        }
                    }
                },
                out_W,
                c0);
        }
    }
}

void set_attrs(rocke_ir_builder_t* b, const Spec& s, int threads)
{
    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", threads);
    if(s.waves_per_eu)
    {
        const int64_t wpe[2] = {s.waves_per_eu, 8};
        rocke_attr_set_int_list(b, &b->kernel->attrs, "waves_per_eu", wpe, 2);
    }
}

/* build_direct_conv_nchw_dw_fwd (the forward, or the dgrad when DG). */
rocke_kernel_def_t* build_fwd(rocke_ir_builder_t* b, const Spec& s, const Geo& g, const Lds& l)
{
    Em e{b};
    const rocke_direct_conv_problem_t* p = &s.problem;
    const char* dtype = p->dtype;
    const bool DG = s.kind == Kind::Dgrad;
    const int KH = p->KH, KW = p->KW, S = p->stride;
    const int PAD = p->PAD, PAD_W = rocke_direct_conv_problem_pad_w(p);
    const int TH = s.tile_h, TW = s.tile_w, RY = s.rows, RX = s.vec, P = s.planes;
    const int WAVE = s.wave_size;
    const int T = g.tpb;
    const int WH = g.win_h, RS = l.row_stride;
    const int KK = g.taps, WS = g.w_stride;
    const int TPR = g.tpr, TPP = g.tpp;
    const int SEGV = g.seg_reads;

    set_attrs(b, s, T);
    rocke_dconv_params_t params;
    rocke_dconv_emit_params(b, &params, "fwd", rocke_dconv_io_type(b, dtype));
    V p_H = params.p_Hi, p_W = params.p_Wi;
    V p_Ho = params.p_Ho, p_Wo = params.p_Wo;
    V C = params.p_total_c;
    /* The window is read from A (X, or dY for the dgrad), the tiles cover D. */
    V in_H = DG ? p_Ho : p_H, in_W = DG ? p_Wo : p_W;
    V out_H = DG ? p_H : p_Ho, out_W = DG ? p_W : p_Wo;

    V c0 = e.ci(0);
    V eb = e.ci(2);
    V oob = e.ci(kOobBase);
    V x_rsrc = rocke_b_buffer_rsrc(b, params.A, params.A_bytes);
    V w_rsrc = rocke_b_buffer_rsrc(b, params.Bp, params.B_bytes);
    V y_rsrc = rocke_b_buffer_rsrc(b, params.D, params.D_bytes);
    V NC = e.mul(params.p_N, C);

    if(s.mfma)
    {
        build_mfma_body(e, s, g, l, params, w_rsrc, x_rsrc, y_rsrc, C, NC, c0, eb, oob);
        return rocke_ir_builder_ok(b) ? b->kernel : NULL;
    }

    V X_lds = s.dot2
                  ? e.smem_alloc_1d(rocke_dconv_io_type(b, dtype), (int)l.d2_lds_x_halves, "lds_x")
                  : e.smem_alloc_1d(rocke_f32(), (int)l.lds_x_elems, "lds_x");
    V W_lds = e.smem_alloc_1d(rocke_f32(), (int)l.lds_w_elems, "lds_w");
    V x_dump = e.ci(l.lds_x_elems - kV);
    V w_dump = e.ci(l.lds_w_elems - kV);

    V tid = rocke_b_thread_id_x(b);
    V lane = e.modi(tid, WAVE);
    V wave = e.divi(tid, WAVE);

    /* Workgroup -> (plane group, tile row, tile column), tile column fastest. */
    V bid = rocke_b_block_id_x(b);
    V n_tw = e.cdivi(out_W, TW);
    V n_th = e.cdivi(out_H, TH);
    V tw_i = e.mod(bid, n_tw);
    V rest = e.div(bid, n_tw);
    V th_i = e.mod(rest, n_th);
    V pg = e.div(rest, n_th);
    V oy0 = e.muli(th_i, TH);
    V ox0 = e.muli(tw_i, TW);
    V iy0, ix0;
    if(DG)
    {
        V a = e.muli(th_i, TH / S);
        iy0 = e.addi(a, g.win_y0);
        V c = e.muli(tw_i, TW / S);
        ix0 = e.addi(c, g.win_x0);
    }
    else
    {
        V a = e.muli(oy0, S);
        iy0 = e.subi(a, PAD);
        V c = e.muli(ox0, S);
        ix0 = e.subi(c, PAD_W);
    }
    V g0 = e.muli(pg, P);

    /* taps -> LDS: [plane][w_stride] fp32, the pad taps read zero */
    for(int i = 0; i < cdiv(P * WS, T); ++i)
    {
        V ee = e.addi(tid, (int64_t)i * T);
        V pw = e.divi(ee, WS);
        V tap = e.modi(ee, WS);
        V gg = e.add(g0, pw);
        V t_ok = e.lti(tap, KK);
        V g_ok = e.lt(gg, NC);
        V ok = e.land(t_ok, g_ok);
        const bool part = (i + 1) * T > P * WS;
        if(part)
        {
            V t = e.lti(ee, P * WS);
            ok = e.land(ok, t);
        }
        V o1 = e.mod(gg, C);
        V o2 = e.muli(o1, KK);
        V o3 = e.add(o2, tap);
        V off = e.mul(o3, eb);
        V sel = e.select(ok, off, oob);
        V ld = rocke_dconv_scalar_load(b, dtype, w_rsrc, sel, c0);
        V v = rocke_b_cast_to_f32(b, ld);
        V idx = ee;
        if(part)
        {
            V t = e.lti(ee, P * WS);
            idx = e.select(t, ee, w_dump);
        }
        e.smem_store(W_lds, c0, idx, v, 1);
    }

    /* input window -> LDS: [plane][row][col] fp32 */
    PlaneFn plane = [&](V pj) {
        V gg = e.add(g0, pj);
        return std::make_pair(gg, std::function<V()>([&e, gg, NC]() { return e.lt(gg, NC); }));
    };
    if(s.dot2)
    {
        build_dot2_body(e,
                        s,
                        g,
                        l,
                        X_lds,
                        W_lds,
                        x_rsrc,
                        y_rsrc,
                        tid,
                        iy0,
                        ix0,
                        in_H,
                        in_W,
                        out_H,
                        out_W,
                        oy0,
                        ox0,
                        g0,
                        NC,
                        plane,
                        c0,
                        eb,
                        oob);
        return rocke_ir_builder_ok(b) ? b->kernel : NULL;
    }
    stage_window(
        e, s, g, RS, X_lds, x_rsrc, lane, wave, iy0, ix0, in_H, in_W, plane, x_dump, c0, eb, oob);

    rocke_b_sync(b);

    /* compute */
    V pc = e.divi(tid, TPP);
    V rem = e.modi(tid, TPP);
    V ty = e.divi(rem, TPR);
    V tx = e.modi(rem, TPR);

    V w_base = e.muli(pc, WS);
    std::vector<V> w;
    for(int t = 0; t < WS / kV; ++t)
    {
        V idx = e.addi(w_base, t * kV);
        std::vector<V> r4 = read4(e, W_lds, c0, idx);
        w.insert(w.end(), r4.begin(), r4.end());
    }
    w.resize((size_t)KK);

    V xb1 = e.muli(pc, WH);
    V xb2 = e.muli(ty, g.x_row_step);
    V xb3 = e.add(xb1, xb2);
    V xb4 = e.muli(xb3, RS);
    V xb5 = e.muli(tx, g.x_col_step);
    V x_base = e.add(xb4, xb5);
    V zero = rocke_b_const_f32(b, 0.0);
    std::vector<std::vector<V>> acc((size_t)RY, std::vector<V>((size_t)RX, zero));
    for(int lrow = 0; lrow < g.thread_rows; ++lrow)
    {
        V rb = e.addi(x_base, (int64_t)lrow * RS);
        std::vector<V> seg;
        for(int t = 0; t < SEGV; ++t)
        {
            V idx = e.addi(rb, t * kV);
            std::vector<V> r4 = read4(e, X_lds, c0, idx);
            seg.insert(seg.end(), r4.begin(), r4.end());
        }
        for(int i = 0; i < RY; ++i)
        {
            std::vector<int> khs;
            if(DG)
            {
                /* dX row i gathers the taps kh of its stride phase; tap kh
                 * reads window row (i + PAD - kh) / S - win_y0 of the thread. */
                for(int kh = 0; kh < KH; ++kh)
                {
                    if(rocke_dwg::pymod(i + PAD - kh, S) == 0
                       && pyfloordiv(i + PAD - kh, S) - g.win_y0 == lrow)
                    {
                        khs.push_back(kh);
                    }
                }
            }
            else if(lrow - i * S >= 0 && lrow - i * S < KH)
            {
                khs.push_back(lrow - i * S);
            }
            for(int kh : khs)
            {
                for(int jx = 0; jx < RX; ++jx)
                {
                    V a = acc[(size_t)i][(size_t)jx];
                    for(int kw = 0; kw < KW; ++kw)
                    {
                        int col;
                        if(!DG)
                        {
                            col = jx * S + kw;
                        }
                        else if(rocke_dwg::pymod(jx + PAD_W - kw, S) == 0)
                        {
                            col = pyfloordiv(jx + PAD_W - kw, S) - g.win_x0;
                        }
                        else
                        {
                            continue;
                        }
                        a = rocke_b_fma(b, w[(size_t)(kh * KW + kw)], seg[(size_t)col], a);
                    }
                    acc[(size_t)i][(size_t)jx] = a;
                }
            }
        }
    }

    /* epilogue: one masked store per output */
    V gg = e.add(g0, pc);
    V gok = e.lt(gg, NC);
    V hw = e.mul(out_H, out_W);
    V y_plane = e.mul(gg, hw);
    V oyt1 = e.muli(ty, RY);
    V oy_t = e.add(oy0, oyt1);
    V oxt1 = e.muli(tx, RX);
    V ox_t = e.add(ox0, oxt1);
    std::vector<std::pair<V, V>> oxs;
    for(int jx = 0; jx < RX; ++jx)
    {
        V ox = e.addi(ox_t, jx);
        V ok = e.lt(ox, out_W);
        oxs.push_back({ox, ok});
    }
    for(int i = 0; i < RY; ++i)
    {
        V oy = e.addi(oy_t, i);
        V oyl = e.lt(oy, out_H);
        V rok = e.land(gok, oyl);
        V yr1 = e.mul(oy, out_W);
        V y_row = e.add(y_plane, yr1);
        for(int jx = 0; jx < RX; ++jx)
        {
            V ox = oxs[(size_t)jx].first, cok = oxs[(size_t)jx].second;
            V ok = e.land(rok, cok);
            V o1 = e.add(y_row, ox);
            V o2 = e.mul(o1, eb);
            V off = e.select(ok, o2, oob);
            rocke_dconv_scalar_store(b, dtype, y_rsrc, off, c0, acc[(size_t)i][(size_t)jx]);
        }
    }
    return rocke_ir_builder_ok(b) ? b->kernel : NULL;
}

/* build_direct_conv_nchw_dw_wgrad. */
rocke_kernel_def_t* build_wgrad(rocke_ir_builder_t* b, const Spec& s, const Geo& g, const Lds& l)
{
    Em e{b};
    const rocke_direct_conv_problem_t* p = &s.problem;
    const char* dtype = p->dtype;
    const int KH = p->KH, KW = p->KW, S = p->stride;
    const int PAD = p->PAD, PAD_W = rocke_direct_conv_problem_pad_w(p);
    const int TH = s.tile_h, TW = s.tile_w, RY = s.rows, RX = s.vec, P = s.planes;
    const int T = g.tpb, NW = g.n_waves;
    const int WH = g.win_h, RS = l.row_stride;
    const int KK = g.taps;
    const int TPR = g.tpr, TPP = g.tpp;
    const int SEGV = g.seg_reads;

    set_attrs(b, s, T);
    rocke_dconv_params_t params;
    rocke_dconv_emit_params(b, &params, "wgrad", rocke_dconv_io_type(b, dtype));
    V p_N = params.p_N, C = params.p_total_c;
    V p_H = params.p_Hi, p_W = params.p_Wi;
    V p_Ho = params.p_Ho, p_Wo = params.p_Wo;
    V ws = params.D;

    V c0 = e.ci(0);
    V eb = e.ci(2);
    V oob = e.ci(kOobBase);
    V dy_rsrc = rocke_b_buffer_rsrc(b, params.A, params.A_bytes);
    V x_rsrc = rocke_b_buffer_rsrc(b, params.Bp, params.B_bytes);

    V X_lds = e.smem_alloc_1d(rocke_f32(), (int)l.lds_x_elems, "lds_x");
    V R_lds = e.smem_alloc_1d(rocke_f32(), (int)l.red_elems, "lds_red");
    V x_dump = e.ci(l.lds_x_elems - kV);

    V tid = rocke_b_thread_id_x(b);
    V lane = e.modi(tid, 64);
    V wave = e.divi(tid, 64);
    V pc = e.divi(tid, TPP);
    V rem = e.modi(tid, TPP);
    V ty = e.divi(rem, TPR);
    V tx = e.modi(rem, TPR);

    /* Workgroup -> (channel, partition); the partition's contiguous unit run. */
    V c = rocke_b_block_id_x(b);
    V part = rocke_b_block_id_y(b);
    V n_tw = e.cdivi(p_Wo, TW);
    V n_th = e.cdivi(p_Ho, TH);
    V n_ng = e.cdivi(p_N, P);
    V nu1 = e.mul(n_ng, n_th);
    V n_units = e.mul(nu1, n_tw);
    V tb = e.ci(s.target_blocks);
    V cm1 = e.subi(C, 1);
    V tb1 = e.add(tb, cm1);
    V tb_per_c = e.div(tb1, C);
    V n_part = e.smin(n_units, tb_per_c);
    V u0a = e.mul(part, n_units);
    V u0 = e.div(u0a, n_part);
    V u1a = e.addi(part, 1);
    V u1b = e.mul(u1a, n_units);
    V u1 = e.div(u1b, n_part);

    V xb1 = e.muli(pc, WH);
    V xb2 = e.muli(ty, g.x_row_step);
    V xb3 = e.add(xb1, xb2);
    V xb4 = e.muli(xb3, RS);
    V xb5 = e.muli(tx, g.x_col_step);
    V x_base = e.add(xb4, xb5);
    V plane_hw = e.mul(p_Ho, p_Wo);
    V zero = rocke_b_const_f32(b, 0.0);

    std::vector<std::string> names = rocke_dwg::iter_names("dwa", (size_t)KK);
    std::vector<V> inits((size_t)KK, zero);
    V step = e.ci(1);
    std::vector<V> acc
        = e.for_iter(u0, u1, step, names, inits, "dwu", [&](V u, const std::vector<V>& acc_in) {
              std::vector<V> a_(acc_in);
              V tw_i = e.mod(u, n_tw);
              V rest = e.div(u, n_tw);
              V th_i = e.mod(rest, n_th);
              V n0a = e.div(rest, n_th);
              V n0 = e.muli(n0a, P);
              V oy0 = e.muli(th_i, TH);
              V ox0 = e.muli(tw_i, TW);
              V iya = e.muli(oy0, S);
              V iy0 = e.subi(iya, PAD);
              V ixa = e.muli(ox0, S);
              V ix0 = e.subi(ixa, PAD_W);

              PlaneFn plane = [&](V pj) {
                  V n = e.add(n0, pj);
                  V nc = e.mul(n, C);
                  V gg = e.add(nc, c);
                  return std::make_pair(
                      gg, std::function<V()>([&e, n, p_N]() { return e.lt(n, p_N); }));
              };

              /* The previous unit's window reads are done before it is replaced. */
              rocke_b_sync(b);
              stage_window(e,
                           s,
                           g,
                           RS,
                           X_lds,
                           x_rsrc,
                           lane,
                           wave,
                           iy0,
                           ix0,
                           p_H,
                           p_W,
                           plane,
                           x_dump,
                           c0,
                           eb,
                           oob);

              /* The thread's dY outputs (zero outside the image / past N). */
              V n_t = e.add(n0, pc);
              V nok = e.lt(n_t, p_N);
              V dp1 = e.mul(n_t, C);
              V dp2 = e.add(dp1, c);
              V dy_plane = e.mul(dp2, plane_hw);
              V oyt1 = e.muli(ty, RY);
              V oy_t = e.add(oy0, oyt1);
              V oxt1 = e.muli(tx, RX);
              V ox_t = e.add(ox0, oxt1);
              std::vector<std::pair<V, V>> oxs;
              for(int jx = 0; jx < RX; ++jx)
              {
                  V ox = e.addi(ox_t, jx);
                  V ok = e.lt(ox, p_Wo);
                  oxs.push_back({ox, ok});
              }
              std::vector<std::vector<V>> dy;
              for(int i = 0; i < RY; ++i)
              {
                  V oy = e.addi(oy_t, i);
                  V oyl = e.lt(oy, p_Ho);
                  V rok = e.land(nok, oyl);
                  V dr1 = e.mul(oy, p_Wo);
                  V dy_row = e.add(dy_plane, dr1);
                  std::vector<V> vals;
                  for(const auto& oc : oxs)
                  {
                      V ok = e.land(rok, oc.second);
                      V o1 = e.add(dy_row, oc.first);
                      V o2 = e.mul(o1, eb);
                      V off = e.select(ok, o2, oob);
                      V ld = rocke_dconv_scalar_load(b, dtype, dy_rsrc, off, c0);
                      vals.push_back(rocke_b_cast_to_f32(b, ld));
                  }
                  dy.push_back(vals);
              }
              rocke_b_sync(b);

              for(int lrow = 0; lrow < g.thread_rows; ++lrow)
              {
                  V rb = e.addi(x_base, (int64_t)lrow * RS);
                  std::vector<V> seg;
                  for(int t = 0; t < SEGV; ++t)
                  {
                      V idx = e.addi(rb, t * kV);
                      std::vector<V> r4 = read4(e, X_lds, c0, idx);
                      seg.insert(seg.end(), r4.begin(), r4.end());
                  }
                  for(int i = 0; i < RY; ++i)
                  {
                      int kh = lrow - i * S;
                      if(kh < 0 || kh >= KH)
                      {
                          continue;
                      }
                      for(int kw = 0; kw < KW; ++kw)
                      {
                          V a = a_[(size_t)(kh * KW + kw)];
                          for(int jx = 0; jx < RX; ++jx)
                          {
                              a = rocke_b_fma(
                                  b, dy[(size_t)i][(size_t)jx], seg[(size_t)(jx * S + kw)], a);
                          }
                          a_[(size_t)(kh * KW + kw)] = a;
                      }
                  }
              }
              return a_;
          });
    if(acc.size() != (size_t)KK)
    {
        return NULL;
    }

    /* reduce the workgroup's threads, store the partition's slot */
    for(int m : {1, 2, 4, 8, 16})
    {
        for(auto& a : acc)
        {
            V sh = rocke_b_warp_shuffle_xor(b, a, m);
            a = rocke_b_fadd(b, a, sh);
        }
    }
    V h1 = e.muli(wave, 2);
    V h2 = e.divi(lane, 32);
    V half = e.add(h1, h2);
    V lm = e.modi(lane, 32);
    V first = e.eq(lm, c0);
    e.if_(first, [&]() {
        V r_base = e.muli(half, KK);
        for(int t = 0; t < KK; ++t)
        {
            V idx = e.addi(r_base, t);
            e.smem_store(R_lds, c0, idx, acc[(size_t)t], 1);
        }
    });
    rocke_b_sync(b);
    V slot = e.muli(part, KK);
    for(int t0 = 0; t0 < KK; t0 += T)
    {
        V tap = e.addi(tid, t0);
        V in = e.lti(tap, KK);
        e.if_(in, [&]() {
            V tot = NULL;
            for(int h = 0; h < 2 * NW; ++h)
            {
                V idx = e.addi(tap, (int64_t)h * KK);
                V v = e.smem_load(R_lds, c0, idx, rocke_f32(), 1);
                v = rocke_b_vec_extract(b, v, 0);
                tot = tot == NULL ? v : rocke_b_fadd(b, tot, v);
            }
            V s1 = e.add(slot, tap);
            V s2 = e.mul(s1, C);
            V s3 = e.add(s2, c);
            rocke_b_global_store(b, ws, s3, tot, 4);
        });
    }
    return rocke_ir_builder_ok(b) ? b->kernel : NULL;
}

rocke_kernel_def_t* build(rocke_ir_builder_t* b, const Spec& s, const char* arch)
{
    if(b == NULL)
    {
        return NULL;
    }
    if(arch == NULL)
    {
        arch = "gfx950";
    }
    char reason[ROCKE_ERR_MSG_CAP];
    if(!is_valid(s, arch, reason, sizeof reason))
    {
        std::string prefix = std::string("invalid ") + class_name(s.kind) + " for " + arch;
        fail_invalid(b, prefix.c_str(), reason);
        return NULL;
    }
    Geo g = geo(s);
    Lds l = lds_of(s, g);
    if(s.kind == Kind::Wgrad)
    {
        return build_wgrad(b, s, g, l);
    }
    return build_fwd(b, s, g, l);
}

rocke_kernel_def_t*
    build_new(rocke_ir_builder_t* b, const Spec* s, const char* arch, const char* who)
{
    return rocke_dwg::build_new(
        b,
        s != NULL,
        who,
        [&](char* out, size_t cap) { return kernel_name(*s, out, cap); },
        [&]() { return build(b, *s, arch); });
}

rocke_status_t lower(const Spec* s,
                     const char* arch,
                     rocke_llvm_flavor_t flavor,
                     char** out_ll,
                     char* err,
                     size_t err_cap,
                     const char* who,
                     const char* failed)
{
    if(arch == NULL)
    {
        arch = "gfx950";
    }
    return rocke_dwg::lower_to_llvm(
        s != NULL, arch, flavor, out_ll, err, err_cap, failed, [&](rocke_ir_builder_t* b) {
            return build_new(b, s, arch, who);
        });
}

template <class T>
rocke_status_t name_or_null(const T* spec, Kind k, int tb, char* out, size_t cap)
{
    if(spec == NULL)
    {
        return ROCKE_ERR_VALUE;
    }
    return kernel_name(to_spec(spec, k, tb), out, cap);
}

template <class T>
bool valid_or_null(const T* spec, Kind k, int tb, const char* arch, char* reason, size_t cap)
{
    if(spec == NULL)
    {
        rocke_spec_set_reason(reason, cap, "null spec");
        return false;
    }
    return is_valid(to_spec(spec, k, tb), arch, reason, cap);
}

template <class T>
void fill_defaults(T* s, const char* name)
{
    memset(s, 0, sizeof(*s));
    s->problem = rocke_direct_conv_problem_default();
    s->name = name;
    s->tile_h = 16;
    s->tile_w = 32;
    s->rows = 2;
    s->vec = 4;
    s->planes = 4;
    s->wave_size = 64;
    s->waves_per_eu = 0;
}

} // namespace

/* ---- forward ------------------------------------------------------------ */

extern "C" rocke_direct_nchw_dw_fwd_spec_t rocke_direct_nchw_dw_fwd_spec_default(void)
{
    rocke_direct_nchw_dw_fwd_spec_t s;
    fill_defaults(&s, "conv_direct_nchw_dw_fwd");
    return s;
}

extern "C" rocke_status_t rocke_direct_nchw_dw_fwd_kernel_name(
    const rocke_direct_nchw_dw_fwd_spec_t* spec, char* out, size_t out_cap)
{
    return name_or_null(spec, Kind::Fwd, 0, out, out_cap);
}

extern "C" void rocke_direct_nchw_dw_fwd_grid(const rocke_direct_nchw_dw_fwd_spec_t* spec,
                                              int grid[3])
{
    grid_of(to_spec(spec, Kind::Fwd, 0), grid);
}

extern "C" bool rocke_direct_nchw_dw_fwd_is_valid_spec(const rocke_direct_nchw_dw_fwd_spec_t* spec,
                                                       const char* arch,
                                                       char* reason,
                                                       size_t reason_cap)
{
    return valid_or_null(spec, Kind::Fwd, 0, arch, reason, reason_cap);
}

extern "C" rocke_kernel_def_t* rocke_build_direct_nchw_dw_fwd(
    rocke_ir_builder_t* b, const rocke_direct_nchw_dw_fwd_spec_t* spec, const char* arch)
{
    if(spec == NULL)
    {
        return NULL;
    }
    return build(b, to_spec(spec, Kind::Fwd, 0), arch);
}

extern "C" rocke_kernel_def_t* rocke_build_direct_nchw_dw_fwd_new(
    rocke_ir_builder_t* b, const rocke_direct_nchw_dw_fwd_spec_t* spec, const char* arch)
{
    Spec s{};
    if(spec != NULL)
    {
        s = to_spec(spec, Kind::Fwd, 0);
    }
    return build_new(b, spec ? &s : NULL, arch, "build_direct_conv_nchw_dw_fwd");
}

extern "C" rocke_status_t
    rocke_direct_nchw_dw_fwd_lower_to_llvm(const rocke_direct_nchw_dw_fwd_spec_t* spec,
                                           const char* arch,
                                           rocke_llvm_flavor_t flavor,
                                           char** out_ll,
                                           char* err,
                                           size_t err_cap)
{
    Spec s{};
    if(spec != NULL)
    {
        s = to_spec(spec, Kind::Fwd, 0);
    }
    return lower(spec ? &s : NULL,
                 arch,
                 flavor,
                 out_ll,
                 err,
                 err_cap,
                 "build_direct_conv_nchw_dw_fwd",
                 "build_direct_conv_nchw_dw_fwd failed");
}

/* ---- dgrad -------------------------------------------------------------- */

extern "C" rocke_direct_nchw_dw_dgrad_spec_t rocke_direct_nchw_dw_dgrad_spec_default(void)
{
    rocke_direct_nchw_dw_dgrad_spec_t s;
    fill_defaults(&s, "conv_direct_nchw_dw_dgrad");
    return s;
}

extern "C" rocke_status_t rocke_direct_nchw_dw_dgrad_kernel_name(
    const rocke_direct_nchw_dw_dgrad_spec_t* spec, char* out, size_t out_cap)
{
    return name_or_null(spec, Kind::Dgrad, 0, out, out_cap);
}

extern "C" void rocke_direct_nchw_dw_dgrad_grid(const rocke_direct_nchw_dw_dgrad_spec_t* spec,
                                                int grid[3])
{
    grid_of(to_spec(spec, Kind::Dgrad, 0), grid);
}

extern "C" bool
    rocke_direct_nchw_dw_dgrad_is_valid_spec(const rocke_direct_nchw_dw_dgrad_spec_t* spec,
                                             const char* arch,
                                             char* reason,
                                             size_t reason_cap)
{
    return valid_or_null(spec, Kind::Dgrad, 0, arch, reason, reason_cap);
}

extern "C" rocke_kernel_def_t* rocke_build_direct_nchw_dw_dgrad(
    rocke_ir_builder_t* b, const rocke_direct_nchw_dw_dgrad_spec_t* spec, const char* arch)
{
    if(spec == NULL)
    {
        return NULL;
    }
    return build(b, to_spec(spec, Kind::Dgrad, 0), arch);
}

extern "C" rocke_kernel_def_t* rocke_build_direct_nchw_dw_dgrad_new(
    rocke_ir_builder_t* b, const rocke_direct_nchw_dw_dgrad_spec_t* spec, const char* arch)
{
    Spec s{};
    if(spec != NULL)
    {
        s = to_spec(spec, Kind::Dgrad, 0);
    }
    return build_new(b, spec ? &s : NULL, arch, "build_direct_conv_nchw_dw_dgrad");
}

extern "C" rocke_status_t
    rocke_direct_nchw_dw_dgrad_lower_to_llvm(const rocke_direct_nchw_dw_dgrad_spec_t* spec,
                                             const char* arch,
                                             rocke_llvm_flavor_t flavor,
                                             char** out_ll,
                                             char* err,
                                             size_t err_cap)
{
    Spec s{};
    if(spec != NULL)
    {
        s = to_spec(spec, Kind::Dgrad, 0);
    }
    return lower(spec ? &s : NULL,
                 arch,
                 flavor,
                 out_ll,
                 err,
                 err_cap,
                 "build_direct_conv_nchw_dw_dgrad",
                 "build_direct_conv_nchw_dw_dgrad failed");
}

/* ---- wgrad -------------------------------------------------------------- */

extern "C" rocke_direct_nchw_dw_wgrad_spec_t rocke_direct_nchw_dw_wgrad_spec_default(void)
{
    rocke_direct_nchw_dw_wgrad_spec_t s;
    fill_defaults(&s, "conv_direct_nchw_dw_wgrad");
    s.target_blocks = 1024;
    return s;
}

extern "C" rocke_status_t rocke_direct_nchw_dw_wgrad_kernel_name(
    const rocke_direct_nchw_dw_wgrad_spec_t* spec, char* out, size_t out_cap)
{
    return name_or_null(spec, Kind::Wgrad, spec ? spec->target_blocks : 0, out, out_cap);
}

extern "C" void rocke_direct_nchw_dw_wgrad_grid(const rocke_direct_nchw_dw_wgrad_spec_t* spec,
                                                int grid[3])
{
    grid_of(to_spec(spec, Kind::Wgrad, spec->target_blocks), grid);
}

extern "C" long long
    rocke_direct_nchw_dw_wgrad_n_units(const rocke_direct_nchw_dw_wgrad_spec_t* spec)
{
    return wgrad_n_units(to_spec(spec, Kind::Wgrad, spec->target_blocks));
}

extern "C" long long
    rocke_direct_nchw_dw_wgrad_n_partitions(const rocke_direct_nchw_dw_wgrad_spec_t* spec)
{
    return wgrad_n_partitions(to_spec(spec, Kind::Wgrad, spec->target_blocks));
}

extern "C" long long
    rocke_direct_nchw_dw_wgrad_workspace_bytes(const rocke_direct_nchw_dw_wgrad_spec_t* spec)
{
    Spec s = to_spec(spec, Kind::Wgrad, spec->target_blocks);
    return wgrad_n_partitions(s) * spec->problem.KH * spec->problem.KW
           * rocke_direct_conv_problem_total_c(&spec->problem) * 4;
}

extern "C" bool
    rocke_direct_nchw_dw_wgrad_is_valid_spec(const rocke_direct_nchw_dw_wgrad_spec_t* spec,
                                             const char* arch,
                                             char* reason,
                                             size_t reason_cap)
{
    return valid_or_null(
        spec, Kind::Wgrad, spec ? spec->target_blocks : 0, arch, reason, reason_cap);
}

extern "C" rocke_kernel_def_t* rocke_build_direct_nchw_dw_wgrad(
    rocke_ir_builder_t* b, const rocke_direct_nchw_dw_wgrad_spec_t* spec, const char* arch)
{
    if(spec == NULL)
    {
        return NULL;
    }
    return build(b, to_spec(spec, Kind::Wgrad, spec->target_blocks), arch);
}

extern "C" rocke_kernel_def_t* rocke_build_direct_nchw_dw_wgrad_new(
    rocke_ir_builder_t* b, const rocke_direct_nchw_dw_wgrad_spec_t* spec, const char* arch)
{
    Spec s{};
    if(spec != NULL)
    {
        s = to_spec(spec, Kind::Wgrad, spec->target_blocks);
    }
    return build_new(b, spec ? &s : NULL, arch, "build_direct_conv_nchw_dw_wgrad");
}

extern "C" rocke_status_t
    rocke_direct_nchw_dw_wgrad_lower_to_llvm(const rocke_direct_nchw_dw_wgrad_spec_t* spec,
                                             const char* arch,
                                             rocke_llvm_flavor_t flavor,
                                             char** out_ll,
                                             char* err,
                                             size_t err_cap)
{
    Spec s{};
    if(spec != NULL)
    {
        s = to_spec(spec, Kind::Wgrad, spec->target_blocks);
    }
    return lower(spec ? &s : NULL,
                 arch,
                 flavor,
                 out_ll,
                 err,
                 err_cap,
                 "build_direct_conv_nchw_dw_wgrad",
                 "build_direct_conv_nchw_dw_wgrad failed");
}
