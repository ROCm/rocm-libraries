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

#include <string.h>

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
#include "rocke/instance_conv_direct_wgrad_internal.hpp" /* Em, V, cdiv, fail_invalid, build_new */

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

constexpr int32_t kOobBase = 0x7F000000;
constexpr int kV = 4; /* fp32 elements of one 16-byte LDS read */
constexpr int kMaxTaps = 128; /* taps held in registers per thread */
constexpr int kMaxAcc = 64; /* accumulators per thread */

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
};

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
};

Geo geo(const Spec& s)
{
    Geo g{};
    const rocke_direct_conv_problem_t* p = &s.problem;
    int S = p->stride;
    int pad_w = rocke_direct_conv_problem_pad_w(p);
    g.S = S;
    g.tpr = s.vec ? s.tile_w / s.vec : 0;
    g.tpp = s.rows ? (s.tile_h / s.rows) * g.tpr : 0;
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

struct Lds
{
    int row_stride;
    long long lds_x_elems, lds_w_elems, red_elems, lds_bytes;
};

Lds lds_of(const Spec& s, const Geo& g)
{
    Lds l{};
    l.row_stride = row_stride(s, g);
    l.lds_x_elems = (long long)g.row_tasks * l.row_stride + kV;
    l.lds_w_elems = (long long)s.planes * g.w_stride + kV;
    l.red_elems = 2LL * g.n_waves * g.taps;
    if(s.kind == Kind::Wgrad)
    {
        l.lds_bytes = 4 * (l.lds_x_elems + l.red_elems);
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
    if(s.vec != 4 && s.vec != 8)
    {
        rocke_spec_set_reason(reason, cap, "vec must be 4 or 8 (whole 16-byte LDS reads)");
        return false;
    }
    if(s.rows != 1 && s.rows != 2 && s.rows != 4)
    {
        rocke_spec_set_reason(reason, cap, "rows must be 1, 2 or 4");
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
    if(g.acc_vgprs > kMaxAcc)
    {
        rocke_spec_set_reasonf(reason, cap, "%d accumulators exceed %d", g.acc_vgprs, kMaxAcc);
        return false;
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
        if(s.rows % S != 0 || s.vec % S != 0)
        {
            rocke_spec_set_reasonf(
                reason, cap, "rows and vec must be multiples of the stride %d", S);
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
    Geo g = geo(s);
    if(s.wave_size != target->wave_size)
    {
        rocke_spec_set_reason(reason, cap, "wave size mismatch");
        return false;
    }
    if(g.tpb > rocke_arch_max_threads_per_block(target))
    {
        rocke_spec_set_reason(reason, cap, "too many threads for arch");
        return false;
    }
    Lds l = lds_of(s, g);
    if(!rocke_arch_fits_lds(target, l.lds_bytes))
    {
        rocke_spec_set_reasonf(
            reason, cap, "LDS %lld B exceeds %d B", l.lds_bytes, target->lds_capacity_bytes);
        return false;
    }
    return true;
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
    const char* parts[] = {f, t, r, pl, wpe, problem_is_bf16(p) ? "bf16" : ""};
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

    V X_lds = e.smem_alloc_1d(rocke_f32(), (int)l.lds_x_elems, "lds_x");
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
