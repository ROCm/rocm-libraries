// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * conv_direct_nchw_wgrad_pp.cpp -- C++ engine port of
 * library/kernels/common/conv_direct_nchw_wgrad_pp.py: the row-pipelined
 * (`pp`) mode of the native-NCHW direct wgrad (DirectNchwWgradSpec.pp, dense
 * "same" 3x3 stride 1 only). A workgroup owns tile_m output channels x tile_c
 * input channels (all nine taps) and walks segments -- one tile_w-column strip
 * of one image over a range of input rows -- DMAing (buffer_load ... lds) the
 * dY and X rows of the strip into an LDS ring pp_depth rows ahead of the
 * MFMAs; the partials meet in dW through packed 16-bit atomics (f32 atomics
 * with two_stage).
 *
 * Every IR op (including each arith.constant) is emitted in the order the
 * Python builder emits it; see the byte-identity contract at the top of
 * rocke/instance_conv_direct_wgrad_internal.hpp (the `Em` helpers: at most
 * one emitting argument per call).
 *
 * gfx942 runs the same kernel with two changes, as the Python one does: each
 * MFMA is two 16x16x16 over the fragment halves (rocke_dnchw::K32Mfma), and
 * each 16-byte DMA is four one-dword ones that leave the same LDS layout (its
 * vmcnt waits saturate at the count's field).
 */
#include "rocke/instance_conv_direct_nchw_wgrad_pp_internal.hpp"

#include <stdio.h>
#include <string.h>

#include <numeric>
#include <string>
#include <vector>

#include "rocke/helper_rocke.helpers.spec.h" /* rocke_spec_set_reason(f) */
#include "rocke/instance_conv_direct_grouped_internal.h" /* rocke_dconv_io_type */
#include "rocke/instance_conv_direct_nchw_common_internal.hpp" /* geom_mul */
#include "rocke/instance_conv_direct_wgrad_internal.hpp" /* Em, V */

using rocke_dwg::Em;
using rocke_dwg::V;
using Frag = rocke_dnchw::K32Mfma::Frag;

namespace
{

constexpr int kAtom = 16;
constexpr int kVec = 8; /* 16-bit elements per 16-byte chunk */
/* PP_MAX_DEPTH: the largest pp_depth (rows in flight). */
constexpr int kPpMaxDepth = 8;
constexpr int kWave = 64;
constexpr int kAk = 32; /* MFMA reduction depth */
/* v_perm_b32 selector: result = src1[31:16] | src0[15:0] << 16. */
constexpr int kSelShift16 = 0x05040302;

bool is_bf16(const rocke_direct_conv_problem_t* p)
{
    return p->dtype != NULL && strcmp(p->dtype, "bf16") == 0;
}

/* dY chunks per channel row (the strip, tile_w columns). */
int chy(const rocke_direct_nchw_wgrad_spec_t* s)
{
    return s->tile_w / kVec;
}

/* X chunks per channel row (the strip plus 8-column halos). */
int chx(const rocke_direct_nchw_wgrad_spec_t* s)
{
    return s->tile_w / kVec + 2;
}

long long n_buffers(const rocke_direct_nchw_wgrad_spec_t* s)
{
    return (long long)s->pp_depth + (s->pp_pong ? 2 : 1);
}

/* dY rows stay in LDS for the KH steps that read them (no register ring):
 * the 64-column strip. */
bool lds_ring(const rocke_direct_nchw_wgrad_spec_t* s)
{
    return s->tile_w == 64;
}

long long n_ybuffers(const rocke_direct_nchw_wgrad_spec_t* s)
{
    return n_buffers(s) + (lds_ring(s) ? s->problem.KH - 1 : 0);
}

long long unroll(const rocke_direct_nchw_wgrad_spec_t* s)
{
    long long a = std::lcm(n_buffers(s), n_ybuffers(s));
    return std::lcm(a, (long long)s->problem.KH);
}

int n_waves(const rocke_direct_nchw_wgrad_spec_t* s)
{
    return s->waves_m * s->waves_c;
}

int cdiv(long long a, long long b)
{
    return (int)((a + b - 1) / b);
}

/* 16-byte DMA instructions per wave and row: (dY, X). */
void dma_instrs(const rocke_direct_nchw_wgrad_spec_t* s, int* ik, int* ix)
{
    int nw = n_waves(s);
    *ik = cdiv(cdiv((long long)s->tile_m * chy(s), kWave), nw);
    *ix = cdiv(cdiv((long long)s->tile_c * chx(s), kWave), nw);
}

} // namespace

namespace rocke_dnwpp
{

bool validate(const rocke_direct_nchw_wgrad_spec_t* s, char* reason, size_t reason_cap)
{
    const rocke_direct_conv_problem_t* p = &s->problem;
    if(p->dtype == NULL || (strcmp(p->dtype, "fp16") != 0 && strcmp(p->dtype, "bf16") != 0))
    {
        if(p->dtype == NULL)
        {
            rocke_spec_set_reason(reason, reason_cap, "unsupported dtype None");
        }
        else
        {
            rocke_spec_set_reasonf(reason, reason_cap, "unsupported dtype '%s'", p->dtype);
        }
        return false;
    }
    if(s->grouped || p->groups != 1)
    {
        rocke_spec_set_reason(reason, reason_cap, "pp: groups must be 1");
        return false;
    }
    if(p->KH != 3 || p->KW != 3 || p->stride != 1 || p->PAD != 1
       || rocke_direct_conv_problem_pad_w(p) != 1 || p->dil_h != 1 || p->dil_w != 1)
    {
        rocke_spec_set_reason(reason, reason_cap, "pp: 3x3 stride-1 pad-1 filters only");
        return false;
    }
    if(rocke_direct_conv_problem_Ho(p) != p->H || rocke_direct_conv_problem_Wo(p) != p->W)
    {
        rocke_spec_set_reason(reason, reason_cap, "pp: needs Ho == H and Wo == W");
        return false;
    }
    if(p->W % kVec != 0)
    {
        rocke_spec_set_reasonf(reason, reason_cap, "pp: W %d must be a multiple of %d", p->W, kVec);
        return false;
    }
    if(s->w_tail || s->c_tail || s->c_mask)
    {
        rocke_spec_set_reason(
            reason, reason_cap, "pp: no tail binaries (channel edges are masked)");
        return false;
    }
    if(!s->atomic)
    {
        rocke_spec_set_reason(reason, reason_cap, "pp: needs the atomic epilogue");
        return false;
    }
    if(s->tile_w != 32 && s->tile_w != 64)
    {
        rocke_spec_set_reason(reason, reason_cap, "pp: tile_w must be 32 or 64");
        return false;
    }
    if(s->waves_t != 1 || s->y_groups != 1)
    {
        rocke_spec_set_reason(reason, reason_cap, "pp: waves_t and y_groups must be 1");
        return false;
    }
    /* PP_IGNORED_KNOBS: the non-pp knobs the pp builder does not read must stay
     * at their defaults (the kernel name spells them); the defaults are the
     * spec's own (rocke_direct_nchw_wgrad_spec_default), as in Python. */
    const rocke_direct_nchw_wgrad_spec_t d = rocke_direct_nchw_wgrad_spec_default();
    auto str_is = [](const char* v, const char* w) {
        return v == w || (v != NULL && w != NULL && strcmp(v, w) == 0);
    };
    struct
    {
        const char* n;
        bool is_default;
    } ignored[] = {
        {"stage_group", s->stage_group == d.stage_group},
        {"lds_pad", s->lds_pad == d.lds_pad},
        {"waves_per_eu", s->waves_per_eu == d.waves_per_eu},
        {"mfma_order", str_is(s->mfma_order, d.mfma_order)},
        {"prefetch", s->prefetch == d.prefetch},
        {"xcd_remap", s->xcd_remap == d.xcd_remap},
        {"epilogue", str_is(s->epilogue, d.epilogue)},
        {"kmap", str_is(s->kmap, d.kmap)},
        {"lds_wpad", s->lds_wpad == d.lds_wpad},
        {"lds_buffers", s->lds_buffers == d.lds_buffers},
    };
    for(const auto& k : ignored)
    {
        if(!k.is_default)
        {
            rocke_spec_set_reasonf(
                reason, reason_cap, "pp: ignores %s (leave it at the default)", k.n);
            return false;
        }
    }
    struct
    {
        const char* n;
        long long t, w;
    } tiles[2] = {{"tile_m", s->tile_m, s->waves_m}, {"tile_c", s->tile_c, s->waves_c}};
    for(const auto& tw : tiles)
    {
        long long m = tw.w * kAtom;
        bool bad = tw.w < 1 || (tw.w & (tw.w - 1)) != 0 || tw.t % m != 0;
        if(!bad)
        {
            long long q = tw.t / m;
            bad = q != 1 && q != 2 && q != 4;
        }
        if(bad)
        {
            rocke_spec_set_reasonf(
                reason, reason_cap, "pp: %s must be waves * 16 * (1, 2 or 4)", tw.n);
            return false;
        }
    }
    if(s->pp_depth < 1)
    {
        rocke_spec_set_reason(reason, reason_cap, "pp_depth must be >= 1");
        return false;
    }
    if(s->pp_depth > kPpMaxDepth)
    {
        /* Before unroll(): its lcm of the ring depths grows with the depth. */
        rocke_spec_set_reasonf(reason, reason_cap, "pp_depth must be <= %d", kPpMaxDepth);
        return false;
    }
    if(s->pp_pong && n_waves(s) % 2 != 0)
    {
        rocke_spec_set_reason(reason, reason_cap, "pp_pong needs an even wave count");
        return false;
    }
    if(s->pp_pong && s->waves_c % 2 != 0)
    {
        rocke_spec_set_reason(reason, reason_cap, "pp_pong splits the waves_c halves");
        return false;
    }
    int mt_w = s->tile_m / (s->waves_m * kAtom);
    int ct_w = s->tile_c / (s->waves_c * kAtom);
    int acc = 9 * mt_w * ct_w * 4;
    if(acc > 192)
    {
        rocke_spec_set_reasonf(reason, reason_cap, "pp: %d accumulator registers (> 192)", acc);
        return false;
    }
    long long u = unroll(s);
    if(s->tile_h < 0 || s->tile_h % u != 0)
    {
        rocke_spec_set_reasonf(reason, reason_cap, "pp: tile_h must be 0 or a multiple of %lld", u);
        return false;
    }
    long long total_c = rocke_direct_conv_problem_total_c(p);
    if(total_c % 2 != 0 && !s->two_stage)
    {
        /* Two-stage adds one f32 per tap, unpaired (channel edges are masked). */
        rocke_spec_set_reason(reason, reason_cap, "pp: C must be even (packed 16-bit dW atomics)");
        return false;
    }
    long long total_k = rocke_direct_conv_problem_total_k(p);
    long long big_x = rocke_dnchw::geom_mul(rocke_dnchw::geom_mul(2LL * p->N, total_c),
                                            rocke_dnchw::geom_mul(p->H, p->W));
    long long big_y = rocke_dnchw::geom_mul(
        rocke_dnchw::geom_mul(2LL * p->N, total_k),
        rocke_dnchw::geom_mul(rocke_direct_conv_problem_Ho(p), rocke_direct_conv_problem_Wo(p)));
    long long big = big_x > big_y ? big_x : big_y;
    if(big + 64 >= (1LL << 31) - 1)
    {
        rocke_spec_set_reason(reason, reason_cap, "tensors must fit below the masked-load offset");
        return false;
    }
    return true;
}

long long lds_bytes(const rocke_direct_nchw_wgrad_spec_t* s)
{
    int ik, ix;
    dma_instrs(s, &ik, &ix);
    long long nb = n_buffers(s), nby = n_ybuffers(s);
    long long per = rocke_dnchw::geom_mul(nby, ik) + rocke_dnchw::geom_mul(nb, ix);
    return rocke_dnchw::geom_mul(rocke_dnchw::geom_mul(n_waves(s), per), kWave * 16);
}

namespace
{

/* The builder state shared by the nested Python closures. */
struct Ctx
{
    Em e;
    const rocke_direct_nchw_wgrad_spec_t* s;
    const rocke_type_t* io;
    bool bf16;
    int KH, KW, PAD;
    int NW, WK16, WC16, BK, BC, D, NB, NBY, U, KS, CHY, CHX, SWY_SH, IK, IX, N_INSTR;
    /* 16-byte DMA lanes (DMA_DW 4), or four one-dword DMAs per 16-byte lane. */
    int DMA_DW, DMA_SUB, VMCNT;
    bool LR, PONG;
    int T_PRO;
    V c0, c1, c2, oob;
    V wave, lane;
    V Ho, Wo, W;
    V dy_rsrc, x_rsrc;
    std::vector<V> dy_bufs, x_bufs, dy_addr, x_addr;
    /* [ks][mi] dY fragment element indices; [ks][ni] (centre, prev, next). */
    std::vector<std::vector<V>> dy_idx;
    std::vector<std::vector<std::vector<V>>> x_idx;
    V sel;
    const rocke_type_t *v4i, *v1i, *vio;
    V zero_frag;
    V pp_grp;
    /* Per one-dword sub-load d: its byte offset in the 16-byte chunk (NULL:
     * the 16-byte form). */
    std::vector<V> dma_bytes;
    /* 16x16x32, or (gfx942) two 16x16x16 over the fragment halves. */
    const rocke_dnchw::K32Mfma* mf = NULL;

    V ci(long long v) const
    {
        return e.ci(v);
    }

    V swz_y(V row) const
    {
        V t = e.lshri(row, SWY_SH);
        return e.land(t, ci(CHY - 1));
    }

    /* swaps chunk pairs of the X chunks */
    V swz_x(V row) const
    {
        V t = e.lshri(row, 3);
        return e.land(t, c1);
    }

    V mfma(const Frag& a, const Frag& bb, V acc) const
    {
        return (*mf)(a, bb, acc);
    }

    void wait_rows(bool lead) const
    {
        if(PONG)
        {
            if(lead)
            {
                rocke_b_s_waitcnt(e.b, -1, 0, -1);
            }
            else
            {
                rocke_b_s_waitcnt(e.b, VMCNT, -1, -1);
            }
        }
        else if(lead)
        {
            rocke_b_s_waitcnt(e.b, VMCNT, 0, -1);
        }
        else
        {
            rocke_b_s_waitcnt(e.b, -1, 0, -1);
        }
    }

    void mid_barrier() const
    {
        wait_rows(false);
        rocke_b_s_barrier_bare(e.b);
        rocke_b_sched_barrier(e.b, 0);
    }

    /* dY fragments of one row: [ks * WK16 + mi]. */
    std::vector<V> read_dy(int buf) const
    {
        std::vector<V> out;
        for(int ks = 0; ks < KS; ++ks)
        {
            for(int mi = 0; mi < WK16; ++mi)
            {
                out.push_back(e.smem_load(dy_bufs[buf], c0, dy_idx[ks][mi], io, kVec));
            }
        }
        return out;
    }

    /* Per tap column s and c atom: the B fragment shifted by s - 1. */
    std::vector<std::vector<Frag>> read_x(int buf, int ks) const
    {
        std::vector<std::vector<Frag>> out(KW, std::vector<Frag>(WC16));
        for(int ni = 0; ni < WC16; ++ni)
        {
            const std::vector<V>& ix = x_idx[ks][ni];
            V cen = e.smem_load(x_bufs[buf], c0, ix[0], io, kVec);
            V prv = e.smem_load(x_bufs[buf], c0, ix[1], io, 2);
            V nxt = e.smem_load(x_bufs[buf], c0, ix[2], io, 2);
            V dw = rocke_b_vec_bitcast(e.b, cen, v4i);
            std::vector<V> d;
            V pb = rocke_b_vec_bitcast(e.b, prv, v1i);
            d.push_back(rocke_b_vec_extract(e.b, pb, 0));
            for(int i = 0; i < 4; ++i)
            {
                d.push_back(rocke_b_vec_extract(e.b, dw, i));
            }
            V nb = rocke_b_vec_bitcast(e.b, nxt, v1i);
            d.push_back(rocke_b_vec_extract(e.b, nb, 0));
            /* e[i] = columns 2i - 1, 2i of the centre chunk (i = 0..4). */
            std::vector<V> ev;
            for(int i = 0; i < 5; ++i)
            {
                ev.push_back(rocke_b_perm_b32(e.b, d[i + 1], d[i], sel));
            }
            V p0 = rocke_b_vec_pack(e.b, ev.data(), 4, rocke_i32());
            out[0][ni] = mf->operand(rocke_b_vec_bitcast(e.b, p0, vio));
            out[1][ni] = mf->operand(cen);
            V p2 = rocke_b_vec_pack(e.b, ev.data() + 1, 4, rocke_i32());
            out[2][ni] = mf->operand(rocke_b_vec_bitcast(e.b, p2, vio));
        }
        return out;
    }

    int acc_index(int r, int sx, int mi, int ni) const
    {
        return ((r * KW + sx) * WK16 + mi) * WC16 + ni;
    }
};

/* One DMA lane of a segment: (element offset, in-range predicate), and its
 * instruction i and one-dword sub-load d. */
struct LaneOff
{
    V off, ok;
    int i, d;
};

/* Segment-invariant DMA lane: (offset, column, predicate, i, d). */
struct Lane
{
    V off, col, ok;
    int i, d;
};

struct SegLanes
{
    std::vector<LaneOff> dy, xs;
};

/* issue_row: DMA row t (ring position pos) into X slot pos % NB, dY slot
 * pos % NBY. */
void issue_row(Ctx& c, int pos, V t, V h0, V h_end, const SegLanes& lo)
{
    const Em& e = c.e;
    int xb = pos % c.NB, yb = pos % c.NBY;
    V hi_1 = e.subi(t, c.T_PRO);
    V hi = e.add(h0, hi_1);
    V ho = e.addi(hi, c.PAD);
    V dy_1 = e.ge(ho, c.c0);
    V dy_2 = e.lt(ho, c.Ho);
    V dy_ok = e.land(dy_1, dy_2);
    V x_1 = e.gei(t, c.T_PRO);
    V x_2 = e.ge(hi, c.c0);
    V x_3 = e.lt(hi, h_end);
    V x_4 = e.land(x_2, x_3);
    V x_ok = e.land(x_1, x_4);
    V dy_row = e.mul(ho, c.Wo);
    V x_row = e.mul(hi, c.W);
    auto dma = [&](V rsrc, V addr, int n_i, const LaneOff& l, V row, V row_ok) {
        V ok = e.land(l.ok, row_ok);
        V v_1 = e.add(l.off, row);
        V e2 = e.mul(v_1, c.c2);
        if(c.dma_bytes[(size_t)l.d] != NULL)
        {
            e2 = e.add(e2, c.dma_bytes[(size_t)l.d]);
        }
        V voff = e.select(ok, e2, c.oob);
        V l_1 = e.muli(c.wave, n_i);
        V l_2 = e.addi(l_1, (long long)l.i);
        V slot = e.muli(l_2, kWave * 16);
        if(l.d)
        {
            slot = e.addi(slot, (long long)l.d * kWave * 4);
        }
        V lds = rocke_b_smem_ptr_add(e.b, addr, e.zext64(slot));
        rocke_b_async_buffer_load_lds(e.b, rsrc, lds, voff, c.c0, c.DMA_DW, 0);
    };
    for(const LaneOff& l : lo.dy)
    {
        dma(c.dy_rsrc, c.dy_addr[yb], c.IK, l, dy_row, dy_ok);
    }
    for(const LaneOff& l : lo.xs)
    {
        dma(c.x_rsrc, c.x_addr[xb], c.IX, l, x_row, x_ok);
    }
}

/* The register ring: KH rows of KS * WK16 dY fragments. */
using Ring = std::vector<std::vector<V>>;

template <class Issue>
void step(Ctx& c, int pos, V t, Ring& ring, std::vector<V>& accs, bool compute, Issue&& issue)
{
    const Em& e = c.e;
    int buf = pos % c.NB;
    c.wait_rows(true);
    rocke_b_s_barrier_bare(e.b);
    if(!c.PONG)
    {
        V tn = e.addi(t, c.D);
        issue(pos + c.D, tn);
    }
    if(!c.LR)
    {
        Ring nr(ring.begin() + 1, ring.end());
        nr.push_back(c.read_dy(buf));
        ring = nr;
    }
    std::vector<std::vector<Frag>> xf;
    if(compute)
    {
        xf = c.read_x(buf, 0);
    }
    if(c.PONG)
    {
        rocke_b_sched_barrier(e.b, 0);
        V tn = e.addi(t, c.D);
        issue(pos + c.D, tn);
    }
    if(!compute)
    {
        if(c.PONG)
        {
            c.mid_barrier();
        }
        return;
    }
    if(c.PONG)
    {
        c.mid_barrier();
        rocke_b_s_setprio(e.b, 1);
    }
    for(int ks = 0; ks < c.KS; ++ks)
    {
        if(ks)
        {
            xf = c.read_x(buf, ks);
        }
        for(int r = 0; r < c.KH; ++r)
        {
            std::vector<V> dyv;
            if(c.LR)
            {
                /* dY row t - r is still in its slot (NBY = NB + KH - 1). */
                int yb = ((pos - r) % c.NBY + c.NBY) % c.NBY;
                for(int mi = 0; mi < c.WK16; ++mi)
                {
                    dyv.push_back(e.smem_load(c.dy_bufs[yb], c.c0, c.dy_idx[ks][mi], c.io, kVec));
                }
            }
            else
            {
                const std::vector<V>& row = ring[c.KH - 1 - r];
                dyv.assign(row.begin() + ks * c.WK16, row.begin() + (ks + 1) * c.WK16);
            }
            std::vector<Frag> dyf;
            for(V v : dyv)
            {
                dyf.push_back(c.mf->operand(v));
            }
            for(int sx = 0; sx < c.KW; ++sx)
            {
                for(int mi = 0; mi < c.WK16; ++mi)
                {
                    for(int ni = 0; ni < c.WC16; ++ni)
                    {
                        int i = c.acc_index(r, sx, mi, ni);
                        accs[i] = c.mfma(dyf[mi], xf[sx][ni], accs[i]);
                    }
                }
            }
        }
    }
    rocke_b_sched_barrier(e.b, 0);
    if(c.PONG)
    {
        rocke_b_s_setprio(e.b, 0);
    }
}

} // namespace

rocke_kernel_def_t* build(rocke_ir_builder_t* b,
                          const rocke_direct_nchw_wgrad_spec_t* spec,
                          const rocke_arch_target_t* target)
{
    const rocke_direct_conv_problem_t* p = &spec->problem;
    Ctx c{Em{b}};
    const Em& e = c.e;
    c.s = spec;
    c.bf16 = is_bf16(p);
    c.io = rocke_dconv_io_type(b, p->dtype);
    const rocke_type_t* io = c.io;
    c.KH = p->KH;
    c.KW = p->KW;
    c.PAD = p->PAD;
    /* 16-byte DMA lanes (gfx950), or four one-dword DMAs per 16-byte lane. */
    c.DMA_DW = rocke_dnchw::async_lds_has_dwords(target, 4) ? 4 : 1;
    c.DMA_SUB = 4 / c.DMA_DW;
    c.NW = n_waves(spec);
    c.WK16 = spec->tile_m / (spec->waves_m * kAtom);
    c.WC16 = spec->tile_c / (spec->waves_c * kAtom);
    c.BK = spec->tile_m;
    c.BC = spec->tile_c;
    c.D = spec->pp_depth;
    c.NB = (int)n_buffers(spec);
    c.NBY = (int)n_ybuffers(spec);
    c.LR = lds_ring(spec);
    c.U = (int)unroll(spec);
    const int HPB = spec->tile_h;
    const bool AUTO = HPB == 0;
    c.T_PRO = c.KH - 1;
    c.PONG = spec->pp_pong;
    const int STRIP = spec->tile_w;
    c.KS = STRIP / kAk; /* MFMA reduction steps per row */
    c.CHY = chy(spec);
    c.CHX = chx(spec);
    /* dY: rows per 256 bytes; the chunk XOR spreads those rows over the banks. */
    {
        int v = 16 / c.CHY, bl = 0;
        while(v)
        {
            ++bl;
            v >>= 1;
        }
        c.SWY_SH = bl - 1;
    }
    dma_instrs(spec, &c.IK, &c.IX);
    c.N_INSTR = (c.IK + c.IX) * c.DMA_SUB;
    /* vmcnt saturates: a deeper wait than the count's field waits for more. */
    {
        const int vm_max = (1 << target->vmcnt_bits) - 1;
        const int vm = (c.D - 1) * c.N_INSTR;
        c.VMCNT = vm < vm_max ? vm : vm_max;
    }
    const int DY_ELEMS = c.NW * c.IK * kWave * kVec;
    const int X_ELEMS = c.NW * c.IX * kWave * kVec;

    const int threads = spec->waves_m * spec->waves_c * spec->waves_t * kWave;
    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", threads);
    rocke_attr_set_bool(b, &b->kernel->attrs, "lds_alias_scopes", true);
    {
        const int64_t wpe[2] = {2, 8};
        rocke_attr_set_int_list(b, &b->kernel->attrs, "waves_per_eu", wpe, 2);
    }

    rocke_param_opts_t ro;
    memset(&ro, 0, sizeof(ro));
    ro.noalias = ro.noalias_set = true;
    ro.readonly = ro.readonly_set = true;
    ro.align = 16;
    ro.align_set = true;
    rocke_param_opts_t wo_opts;
    memset(&wo_opts, 0, sizeof(wo_opts));
    wo_opts.noalias = wo_opts.noalias_set = true;
    wo_opts.align = 4;
    wo_opts.align_set = true;
    V dY = rocke_b_param(b, "dY", rocke_ptr_type(b, io, "global"), &ro);
    V X = rocke_b_param(b, "X", rocke_ptr_type(b, io, "global"), &ro);
    /* two_stage: dW is the fp32 KCYX workspace (Stage 1 of a two-stage launch). */
    const bool TS = spec->two_stage;
    V dW = rocke_b_param(b, "dW", rocke_ptr_type(b, TS ? rocke_f32() : io, "global"), &wo_opts);
    V dY_bytes = rocke_b_param(b, "dY_bytes", rocke_i32(), NULL);
    V X_bytes = rocke_b_param(b, "X_bytes", rocke_i32(), NULL);
    V split = rocke_b_param(b, "split", rocke_i32(), NULL);
    V N = rocke_b_param(b, "N", rocke_i32(), NULL);
    V C = rocke_b_param(b, "C", rocke_i32(), NULL);
    V K = rocke_b_param(b, "K", rocke_i32(), NULL);
    V H = rocke_b_param(b, "H", rocke_i32(), NULL);
    V W = rocke_b_param(b, "W", rocke_i32(), NULL);
    V Ho = rocke_b_param(b, "Ho", rocke_i32(), NULL);
    V Wo = rocke_b_param(b, "Wo", rocke_i32(), NULL);
    for(const char* n : {"nwt_magic", "nwt_shift", "nht_magic", "nht_shift"})
    {
        rocke_b_param(b, n, rocke_i32(), NULL);
    }
    V num_xcds = rocke_b_param(b, "num_xcds", rocke_i32(), NULL);
    c.Ho = Ho;
    c.Wo = Wo;
    c.W = W;

    c.c0 = c.ci(0);
    c.c1 = c.ci(1);
    c.c2 = c.ci(2);
    V c0 = c.c0, c1 = c.c1, c2 = c.c2;
    c.oob = c.ci((1LL << 31) - 1);
    V HW = e.mul(H, W);
    V HoWo = e.mul(Ho, Wo);

    V tid = rocke_b_thread_id_x(b);
    c.lane = e.modi(tid, kWave);
    V lane = c.lane;
    c.wave = rocke_b_readfirstlane(b, e.divi(tid, kWave));
    V wave = c.wave;
    V wave_k_id = e.modi(wave, spec->waves_m);
    V wave_c_id = e.divi(wave, spec->waves_m);

    /* ---- grid decode (DirectNchwWgradSpec.grid: c tiles x k tiles x split) */
    V n_c_tiles = e.cdivi(C, c.BC);
    V n_k_tiles = e.cdivi(K, c.BK);
    V n_ch = e.mul(n_c_tiles, n_k_tiles);
    V lin = rocke_b_block_id_x(b);
    V n_blocks = e.mul(n_ch, split);
    V xcd = e.mod(lin, num_xcds);
    V pos = e.div(lin, num_xcds);
    V per = e.div(n_blocks, num_xcds);
    V rem = e.mod(n_blocks, num_xcds);
    {
        V l_1 = e.mul(xcd, per);
        V l_2 = e.smin(xcd, rem);
        V l_3 = e.add(l_1, l_2);
        lin = e.add(l_3, pos);
    }
    V ch_tile = e.mod(lin, n_ch);
    V z = e.div(lin, n_ch);
    V c_tile = e.mod(ch_tile, n_c_tiles);
    V k_tile = e.div(ch_tile, n_c_tiles);
    V k_blk0 = e.muli(k_tile, c.BK);
    V c_blk0 = e.muli(c_tile, c.BC);

    /* ---- segments --------------------------------------------------------- */
    V NWT = e.cdivi(W, STRIP);
    V strips = e.mul(N, NWT);
    V rps, n_hb, n_rb;
    if(AUTO)
    {
        /* Smallest (rounds x segment steps) over 1..8 row blocks per strip. */
        V best = NULL;
        rps = n_hb = NULL;
        for(int cand = 1; cand <= 8; ++cand)
        {
            V rows = e.cdivi(H, cand);
            V ru_1 = e.cdivi(rows, c.U);
            V rows_u = e.muli(ru_1, c.U);
            V nh_1 = e.sub(rows_u, c1);
            V nh_2 = e.add(H, nh_1);
            V nhb = e.div(nh_2, rows_u);
            V segs = e.mul(strips, nhb);
            V ro_1 = e.sub(split, c1);
            V ro_2 = e.add(segs, ro_1);
            V rounds = e.div(ro_2, split);
            V co_1 = e.addi(rows_u, c.T_PRO);
            V cost = e.mul(rounds, co_1);
            if(best == NULL)
            {
                best = cost;
                rps = rows_u;
                n_hb = nhb;
            }
            else
            {
                V better = e.lt(cost, best);
                best = e.select(better, cost, best);
                rps = e.select(better, rows_u, rps);
                n_hb = e.select(better, nhb, n_hb);
            }
        }
        n_rb = e.divi(rps, c.U);
    }
    else
    {
        rps = c.ci(HPB);
        n_hb = e.cdivi(H, HPB);
        n_rb = c.ci(HPB / c.U);
    }
    V total_segs = e.mul(strips, n_hb);

    c.dy_rsrc = rocke_b_buffer_rsrc(b, dY, dY_bytes);
    c.x_rsrc = rocke_b_buffer_rsrc(b, X, X_bytes);

    /* ---- LDS ring (one allocation per buffer: one alias scope each) ------- */
    for(int i = 0; i < c.NBY; ++i)
    {
        std::string hint = "dy" + std::to_string(i);
        c.dy_bufs.push_back(e.smem_alloc_1d(io, DY_ELEMS, hint.c_str()));
    }
    for(int i = 0; i < c.NB; ++i)
    {
        std::string hint = "xs" + std::to_string(i);
        c.x_bufs.push_back(e.smem_alloc_1d(io, X_ELEMS, hint.c_str()));
    }
    for(V sm : c.dy_bufs)
    {
        c.dy_addr.push_back(rocke_b_smem_addr_of(b, sm));
    }
    for(V sm : c.x_bufs)
    {
        c.x_addr.push_back(rocke_b_smem_addr_of(b, sm));
    }

    /* ---- DMA lanes (segment invariant) ------------------------------------ */
    /* Slot L = (wave * I + i) * 64 + lane: row = L / CH, physical chunk L % CH,
     * logical chunk = physical ^ swizzle(row). One-dword DMA (gfx942): the
     * sub-load d of instruction i takes the 16-byte lanes 16d .. 16d + 15,
     * four lanes each (dword lane % 4 of chunk lane 16d + lane / 4). */
    std::vector<V> dma_lanes;
    if(c.DMA_SUB == 1)
    {
        dma_lanes.push_back(lane);
        c.dma_bytes.push_back(NULL);
    }
    else
    {
        V q4 = e.divi(lane, c.DMA_SUB);
        for(int d = 0; d < c.DMA_SUB; ++d)
        {
            dma_lanes.push_back(d ? e.addi(q4, 16 * d) : q4);
        }
        V by_1 = e.modi(lane, c.DMA_SUB);
        V by = e.muli(by_1, 4);
        c.dma_bytes.assign((size_t)c.DMA_SUB, by);
    }
    std::vector<Lane> dy_lanes, x_lanes;
    for(int i = 0; i < c.IK; ++i)
    {
        for(int d = 0; d < c.DMA_SUB; ++d)
        {
            V s_1 = e.muli(wave, c.IK);
            V s_2 = e.addi(s_1, i);
            V s_3 = e.muli(s_2, kWave);
            V slot = e.add(s_3, dma_lanes[(size_t)d]);
            V row = e.divi(slot, c.CHY);
            V j_1 = e.modi(slot, c.CHY);
            V j_2 = c.swz_y(row);
            V j = e.bxor(j_1, j_2);
            V k = e.add(k_blk0, row);
            V ok_1 = e.lti(slot, (long long)c.BK * c.CHY);
            V ok_2 = e.lt(k, K);
            V ok = e.land(ok_1, ok_2);
            V col = e.muli(j, kVec);
            V o_1 = e.mul(k, HoWo);
            V off = e.add(o_1, col);
            dy_lanes.push_back({off, col, ok, i, d});
        }
    }
    for(int i = 0; i < c.IX; ++i)
    {
        for(int d = 0; d < c.DMA_SUB; ++d)
        {
            V s_1 = e.muli(wave, c.IX);
            V s_2 = e.addi(s_1, i);
            V s_3 = e.muli(s_2, kWave);
            V slot = e.add(s_3, dma_lanes[(size_t)d]);
            V row = e.divi(slot, c.CHX);
            V j_1 = e.modi(slot, c.CHX);
            V j_2 = c.swz_x(row);
            V j = e.bxor(j_1, j_2);
            V cc = e.add(c_blk0, row);
            V ok_1 = e.lti(slot, (long long)c.BC * c.CHX);
            V ok_2 = e.lt(cc, C);
            V ok = e.land(ok_1, ok_2);
            V col_1 = e.muli(j, kVec);
            V col = e.subi(col_1, kVec);
            V o_1 = e.mul(cc, HW);
            V off = e.add(o_1, col);
            x_lanes.push_back({off, col, ok, i, d});
        }
    }

    auto seg_lane_offsets = [&](V n0, V q0) {
        SegLanes out;
        for(const Lane& l : dy_lanes)
        {
            V wo = e.add(q0, l.col);
            V o_1 = e.mul(K, HoWo);
            V o_2 = e.mul(n0, o_1);
            V o_3 = e.add(o_2, q0);
            V off = e.add(o_3, l.off);
            V ok_1 = e.lt(wo, Wo);
            V ok = e.land(l.ok, ok_1);
            out.dy.push_back({off, ok, l.i, l.d});
        }
        for(const Lane& l : x_lanes)
        {
            V wi = e.add(q0, l.col);
            V o_1 = e.mul(C, HW);
            V o_2 = e.mul(n0, o_1);
            V o_3 = e.add(o_2, q0);
            V off = e.add(o_3, l.off);
            V ok_1 = e.ge(wi, c0);
            V ok_2 = e.lt(wi, W);
            V ok_3 = e.land(ok_1, ok_2);
            V ok = e.land(l.ok, ok_3);
            out.xs.push_back({off, ok, l.i, l.d});
        }
        return out;
    };

    /* ---- fragment read indices (elements into a buffer) ------------------- */
    V lane_lo = e.modi(lane, kAtom);
    V lane_hi = e.divi(lane, kAtom);
    V k_wave0 = e.muli(wave_k_id, c.WK16 * kAtom);
    V c_wave0 = e.muli(wave_c_id, c.WC16 * kAtom);
    /* [ks][mi] / [ks][ni]: reduction step ks reads columns 32*ks + 8*lane_hi. */
    for(int ks = 0; ks < c.KS; ++ks)
    {
        std::vector<V> row_i;
        for(int mi = 0; mi < c.WK16; ++mi)
        {
            V r_1 = e.addi(k_wave0, mi * kAtom);
            V row = e.add(r_1, lane_lo);
            V p_1 = e.addi(lane_hi, 4 * ks);
            V p_2 = c.swz_y(row);
            V phys = e.bxor(p_1, p_2);
            V i_1 = e.muli(row, c.CHY);
            V i_2 = e.add(i_1, phys);
            row_i.push_back(e.muli(i_2, kVec));
        }
        c.dy_idx.push_back(row_i);
    }
    for(int ks = 0; ks < c.KS; ++ks)
    {
        std::vector<std::vector<V>> row_i;
        for(int ni = 0; ni < c.WC16; ++ni)
        {
            V r_1 = e.addi(c_wave0, ni * kAtom);
            V row = e.add(r_1, lane_lo);
            V sw = c.swz_x(row);
            V base = e.muli(row, c.CHX);
            V j0 = e.addi(lane_hi, 4 * ks);
            auto at = [&](V j, int el) {
                V a_1 = e.bxor(j, sw);
                V a_2 = e.add(base, a_1);
                V a_3 = e.muli(a_2, kVec);
                return e.addi(a_3, el);
            };
            V jc = e.add(j0, c1);
            V ic = at(jc, 0); /* centre chunk */
            V ip = at(j0, kVec - 2); /* last dword of the chunk before */
            V jn = e.add(j0, c2);
            V inx = at(jn, 0); /* first dword of the chunk after */
            row_i.push_back({ic, ip, inx});
        }
        c.x_idx.push_back(row_i);
    }
    c.sel = c.ci(kSelShift16);
    c.v4i = rocke_vector_type(b, rocke_i32(), 4);
    c.v1i = rocke_vector_type(b, rocke_i32(), 1);
    c.vio = rocke_vector_type(b, io, kVec);

    V zero_acc = rocke_b_zero_vec_f32(b, 4);
    c.zero_frag = rocke_b_zero_vec(b, io, kVec);
    const rocke_dnchw::K32Mfma mf(b, target, c.bf16, io);
    c.mf = &mf;
    const int n_acc = c.KH * c.KW * c.WK16 * c.WC16;

    c.pp_grp = c.PONG ? e.divi(wave, c.NW / 2) : NULL;

    auto segment = [&](std::vector<V> accs, V n0, V q, V h0, V h_end) {
        V q0 = e.muli(q, STRIP);
        SegLanes lane_offs = seg_lane_offsets(n0, q0);
        auto issue = [&](int buf, V t) { issue_row(c, buf, t, h0, h_end, lane_offs); };
        for(int t = 0; t < c.D; ++t)
        {
            issue(t, c.ci(t));
        }
        if(c.PONG)
        {
            rocke_b_s_waitcnt(b, c.VMCNT, -1, -1);
            e.if_(e.eq(c.pp_grp, c1), [&]() { rocke_b_s_barrier_bare(b); });
        }
        Ring ring(c.KH, std::vector<V>(c.KS * c.WK16, c.zero_frag));
        for(int t = 0; t < c.T_PRO; ++t)
        {
            step(c, t, c.ci(t), ring, accs, false, issue);
        }
        const int RW = c.LR ? 0 : c.KS * c.WK16; /* register ring width (loop carried) */
        std::vector<std::string> names;
        std::vector<V> inits;
        for(int i = 0; i < n_acc; ++i)
        {
            names.push_back("a" + std::to_string(i));
            inits.push_back(accs[i]);
        }
        for(int j = 1; j < c.KH; ++j)
        {
            for(int mi = 0; mi < RW; ++mi)
            {
                names.push_back("r" + std::to_string(j) + "c" + std::to_string(mi));
                inits.push_back(ring[j][mi]);
            }
        }
        std::vector<V> res
            = e.for_iter(c0, n_rb, c1, names, inits, "rb", [&](V rb, std::vector<V> rc) {
                  std::vector<V> accs_i(rc.begin(), rc.begin() + n_acc);
                  Ring ring_i;
                  ring_i.push_back(std::vector<V>(RW, c.zero_frag));
                  for(int j = 1; j < c.KH; ++j)
                  {
                      ring_i.push_back(std::vector<V>(rc.begin() + n_acc + (j - 1) * RW,
                                                      rc.begin() + n_acc + j * RW));
                  }
                  V tb_1 = e.muli(rb, c.U);
                  V t_base = e.addi(tb_1, c.T_PRO);
                  for(int u = 0; u < c.U; ++u)
                  {
                      V tu = e.addi(t_base, u);
                      step(c, c.T_PRO + u, tu, ring_i, accs_i, true, issue);
                  }
                  std::vector<V> out = accs_i;
                  for(int j = 1; j < c.KH; ++j)
                  {
                      out.insert(out.end(), ring_i[j].begin(), ring_i[j].end());
                  }
                  return out;
              });
        std::vector<V> accs_out(res.begin(),
                                res.begin() + (res.size() < (size_t)n_acc ? res.size() : n_acc));
        rocke_b_s_waitcnt(b, 0, 0, -1);
        rocke_b_s_barrier_bare(b);
        if(c.PONG)
        {
            e.if_(e.eq(c.pp_grp, c0), [&]() { rocke_b_s_barrier_bare(b); });
        }
        return accs_out;
    };

    std::vector<std::string> acc_names;
    std::vector<V> zero_accs;
    for(int i = 0; i < n_acc; ++i)
    {
        acc_names.push_back("acc" + std::to_string(i));
        zero_accs.push_back(zero_acc);
    }
    std::vector<V> accs = e.for_iter(
        z, total_segs, split, acc_names, zero_accs, "seg", [&](V seg, std::vector<V> carried) {
            /* seg_origin(seg) */
            V q = e.mod(seg, NWT);
            V rest = e.div(seg, NWT);
            V hb = e.mod(rest, n_hb);
            V n0 = e.div(rest, n_hb);
            V h0 = e.mul(hb, rps);
            V he_1 = e.add(h0, rps);
            V h_end = e.smin(he_1, H);
            return segment(carried, n0, q, h0, h_end);
        });
    if(!rocke_ir_builder_ok(b) || accs.size() != (size_t)n_acc)
    {
        return NULL;
    }

    /* ---- epilogue: packed 16-bit atomics into KCYX dW ----------------------- */
    /* Lane: k = lane_hi*4 + slot (+ atoms), c = lane % 16 (+ atoms); the run of
     * nine taps starts at (k*C + c)*9, whose parity is c's (C even): even c
     * adds pairs (0,1)..(6,7),(8,-), odd c (-,0),(1,2)..(7,8). Two-stage: one
     * f32 atomic per tap into the fp32 workspace, so none of the pairing (nor
     * the 16-bit values) is built. */
    const int T = c.KH * c.KW;
    V zero16 = NULL;
    if(!TS)
    {
        V z2 = rocke_b_zero_vec(b, io, 2);
        zero16 = rocke_b_vec_extract(b, z2, 0);
    }
    auto trunc = [&](V v) {
        return c.bf16 ? rocke_b_trunc_f32_to_bf16(b, v) : rocke_b_trunc_f32_to_f16(b, v);
    };
    auto atomic = [&](V idx, V pk) {
        if(c.bf16)
        {
            rocke_b_global_atomic_add_pk_bf16(b, dW, idx, pk, NULL);
        }
        else
        {
            rocke_b_global_atomic_add_pk_f16(b, dW, idx, pk, NULL);
        }
    };
    V in_range = e.lt(z, total_segs);
    e.if_(in_range, [&]() {
        for(int ni = 0; ni < c.WC16; ++ni)
        {
            V cc_1 = e.add(c_blk0, c_wave0);
            V cc_k = c.ci(ni * kAtom);
            V cc_2 = e.add(cc_k, lane_lo);
            V cc = e.add(cc_1, cc_2);
            V odd = NULL;
            if(!TS)
            {
                V od_1 = e.land(cc, c1);
                odd = rocke_b_cmp_ne(b, od_1, c0);
            }
            V c_ok = e.lt(cc, C);
            for(int mi = 0; mi < c.WK16; ++mi)
            {
                for(int slot = 0; slot < 4; ++slot)
                {
                    V k_1 = e.add(k_blk0, k_wave0);
                    V k_k = c.ci(mi * kAtom + slot);
                    V k_2 = e.muli(lane_hi, 4);
                    V k_3 = e.add(k_k, k_2);
                    V k = e.add(k_1, k_3);
                    V f_1 = e.mul(k, C);
                    V f_2 = e.add(f_1, cc);
                    V flat0 = e.muli(f_2, T);
                    std::vector<V> vals;
                    for(int t = 0; t < (TS ? 0 : T); ++t)
                    {
                        V x = rocke_b_vec_extract(
                            b, accs[c.acc_index(t / c.KW, t % c.KW, mi, ni)], slot);
                        vals.push_back(trunc(x));
                    }
                    auto v_at = [&](int t) { return (t >= 0 && t < T) ? vals[t] : zero16; };
                    V lv_1 = e.lt(k, K);
                    V live = e.land(c_ok, lv_1);
                    e.if_(live, [&]() {
                        if(TS)
                        {
                            /* One f32 atomic per tap (no pairing). */
                            for(int t = 0; t < T; ++t)
                            {
                                V idx = t ? e.addi(flat0, t) : flat0;
                                V v = rocke_b_vec_extract(
                                    b, accs[c.acc_index(t / c.KW, t % c.KW, mi, ni)], slot);
                                rocke_b_global_atomic_add(b, dW, idx, v, NULL);
                            }
                            return;
                        }
                        for(int qd = 0; qd < 5; ++qd)
                        {
                            int s_even = 2 * qd, s_odd = 2 * qd - 1;
                            V lo = e.select(odd, v_at(s_odd), v_at(s_even));
                            V hi = e.select(odd, v_at(s_odd + 1), v_at(s_even + 1));
                            V i_o = c.ci(s_odd);
                            V i_e = c.ci(s_even);
                            V i_s = e.select(odd, i_o, i_e);
                            V idx = e.add(flat0, i_s);
                            V pair[2] = {lo, hi};
                            V pk = rocke_b_vec_pack(b, pair, 2, io);
                            atomic(idx, pk);
                        }
                    });
                }
            }
        }
    });
    return rocke_ir_builder_ok(b) ? b->kernel : NULL;
}

} // namespace rocke_dnwpp
