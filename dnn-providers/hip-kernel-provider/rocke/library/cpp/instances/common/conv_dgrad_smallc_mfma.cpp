// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * conv_dgrad_smallc_mfma.cpp -- C++ engine port of
 * library/kernels/common/conv_dgrad_smallc_mfma.py: the gfx950 wave64 MFMA
 * small-C NHWC dgrad (build_dgrad_smallc_mfma).
 *
 * Every IR op (including each arith.constant) is emitted in the order the
 * Python builder emits it; see the contract in
 * rocke/instance_conv_direct_wgrad_internal.hpp.
 */
#include "rocke/instance_conv_dgrad_smallc_mfma.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <string>
#include <vector>

#include "rocke/arch_target.h" /* rocke_set_unknown_arch_reason */
#include "rocke/helper_rocke.core.arch.h" /* rocke_archtarget_fits_lds */
#include "rocke/helper_rocke.helpers.spec.h" /* rocke_kernel_name_join, rocke_ceil_div */
#include "rocke/instance_conv_direct_grouped_internal.h" /* rocke_dconv_* */
#include "rocke/instance_conv_direct_wgrad_internal.hpp" /* Em, build_new */
#include "rocke/ir_internal.h" /* rocke_i_set_err_msg */
#include "rocke/launch_limits.h" /* ROCKE_HIP_GRID_YZ_MAX */
#include "rocke/lower_llvm.h"

using namespace rocke_dwg;

namespace
{

/* conv_dgrad_smallc_mfma.WAVE / SMALLC_MFMA_VGPR_BUDGET / _OOB. */
constexpr int kSmallcWave = 64;
constexpr int kSmallcVgprBudget = 192;
constexpr int64_t kSmallcOob = 0x7F000000;

long long cdiv(long long a, long long b)
{
    return (a + b - 1) / b;
}

/* rocke.helpers.spec.align_up for a > 0, b > 0. */
long long align_up(long long a, long long b)
{
    return cdiv(a, b) * b;
}

int dy_w(const rocke_dgrad_smallc_mfma_spec_t* s)
{
    return s->out_w + s->problem.KW - 1;
}

int dy_h(const rocke_dgrad_smallc_mfma_spec_t* s)
{
    return s->out_h + s->problem.KH - 1;
}

long long chunk_bytes(const rocke_dgrad_smallc_mfma_spec_t* s)
{
    return (long long)s->ck * rocke_dgrad_smallc_mfma_ncols(s) * 2;
}

long long w_rounds(const rocke_dgrad_smallc_mfma_spec_t* s)
{
    return cdiv(chunk_bytes(s), 16LL * rocke_dgrad_smallc_mfma_threads_per_block(s));
}

long long w_buf_bytes(const rocke_dgrad_smallc_mfma_spec_t* s)
{
    /* every DMA round lands whole; the B reads of the last row's padded tile
     * run up to 32 bytes past the chunk */
    const long long dma = w_rounds(s) * 16 * rocke_dgrad_smallc_mfma_threads_per_block(s);
    return align_up(std::max(dma, chunk_bytes(s) + 64), 16);
}

int z_pitch(const rocke_dgrad_smallc_mfma_spec_t* s)
{
    return rocke_dgrad_smallc_mfma_m_total(s) * 16 + 4;
}

} // namespace

extern "C" rocke_dgrad_smallc_mfma_spec_t rocke_dgrad_smallc_mfma_spec_default(void)
{
    rocke_dgrad_smallc_mfma_spec_t s;
    memset(&s, 0, sizeof(s));
    s.problem = rocke_direct_conv_problem_default();
    s.name = "dgrad_smallc_mfma";
    s.waves = 4;
    s.out_h = 4;
    s.out_w = 16;
    s.ck = 64;
    s.wave_size = 64;
    s.waves_per_eu = 2;
    return s;
}

extern "C" int rocke_dgrad_smallc_mfma_ncols(const rocke_dgrad_smallc_mfma_spec_t* s)
{
    return s->problem.KH * s->problem.KW * s->problem.cpg;
}

extern "C" int rocke_dgrad_smallc_mfma_n_tiles(const rocke_dgrad_smallc_mfma_spec_t* s)
{
    return (int)cdiv(rocke_dgrad_smallc_mfma_ncols(s), 16);
}

extern "C" int rocke_dgrad_smallc_mfma_n_px(const rocke_dgrad_smallc_mfma_spec_t* s)
{
    return dy_h(s) * dy_w(s);
}

extern "C" int rocke_dgrad_smallc_mfma_m_total(const rocke_dgrad_smallc_mfma_spec_t* s)
{
    return (int)cdiv(rocke_dgrad_smallc_mfma_n_px(s), 16);
}

extern "C" int rocke_dgrad_smallc_mfma_m_tiles(const rocke_dgrad_smallc_mfma_spec_t* s)
{
    return (int)cdiv(rocke_dgrad_smallc_mfma_m_total(s), s->waves);
}

extern "C" int rocke_dgrad_smallc_mfma_threads_per_block(const rocke_dgrad_smallc_mfma_spec_t* s)
{
    return s->waves * kSmallcWave;
}

extern "C" long rocke_dgrad_smallc_mfma_lds_bytes(const rocke_dgrad_smallc_mfma_spec_t* s)
{
    const long long z = 4LL * rocke_dgrad_smallc_mfma_n_tiles(s) * 16 * z_pitch(s);
    return (long)align_up(std::max(2 * w_buf_bytes(s), z), 16);
}

extern "C" void rocke_dgrad_smallc_mfma_grid(const rocke_dgrad_smallc_mfma_spec_t* s, int grid[3])
{
    grid[0] = (int)cdiv(s->problem.W, s->out_w);
    grid[1] = (int)cdiv(s->problem.H, s->out_h);
    grid[2] = s->problem.N;
}

extern "C" rocke_status_t rocke_dgrad_smallc_mfma_kernel_name(
    const rocke_dgrad_smallc_mfma_spec_t* s, char* out, size_t out_cap)
{
    if(s == NULL || out == NULL || out_cap == 0)
    {
        return ROCKE_ERR_VALUE;
    }
    const rocke_direct_conv_problem_t* p = &s->problem;
    char f[32], st[32], pad[32], cc[32], w[32], oh[32], ow[32], ck[32];
    snprintf(f, sizeof f, "f%dx%d", p->KH, p->KW);
    snprintf(st, sizeof st, "s%d", p->stride);
    snprintf(pad, sizeof pad, "p%d", p->PAD);
    snprintf(cc, sizeof cc, "c%d", p->cpg);
    snprintf(w, sizeof w, "w%d", s->waves);
    snprintf(oh, sizeof oh, "oh%d", s->out_h);
    snprintf(ow, sizeof ow, "ow%d", s->out_w);
    snprintf(ck, sizeof ck, "ck%d", s->ck);
    const char* parts[] = {f, st, pad, cc, w, oh, ow, ck};
    const char* flags[] = {"bf16"};
    int on[] = {rocke_direct_conv_problem_is_bf16(p) ? 1 : 0};
    return rocke_kernel_name_join(s->name ? s->name : "dgrad_smallc_mfma",
                                  parts,
                                  sizeof(parts) / sizeof(parts[0]),
                                  flags,
                                  on,
                                  1,
                                  out,
                                  out_cap,
                                  NULL);
}

extern "C" bool rocke_dgrad_smallc_mfma_is_valid_spec(const rocke_dgrad_smallc_mfma_spec_t* s,
                                                      const char* arch,
                                                      char* reason,
                                                      size_t reason_cap)
{
    char msg[512];
    if(s == NULL)
    {
        rocke_spec_set_reason(reason, reason_cap, "null spec");
        return false;
    }
    if(arch == NULL)
    {
        arch = "gfx950";
    }
    const rocke_archtarget_t* target = rocke_archtarget_from_gfx(arch);
    if(target == NULL)
    {
        rocke_set_unknown_arch_reason(reason, reason_cap, arch);
        return false;
    }
    const rocke_direct_conv_problem_t* p = &s->problem;
    const auto fail = [&](const char* why) {
        rocke_spec_set_reason(reason, reason_cap, why);
        return false;
    };
    const char* dtype = rocke_direct_conv_problem_dtype(p);
    if(strcmp(dtype, "fp16") != 0 && strcmp(dtype, "bf16") != 0)
    {
        snprintf(msg, sizeof msg, "unsupported dtype '%s'", dtype);
        return fail(msg);
    }
    if(rocke_direct_lds_dma_mfma_caps_reason(target,
                                             arch,
                                             "dgrad_smallc_mfma",
                                             s->wave_size,
                                             false,
                                             rocke_direct_conv_problem_is_bf16(p),
                                             reason,
                                             reason_cap))
    {
        return false;
    }
    if(rocke_direct_problem_dims_reason(p, reason, reason_cap))
    {
        return false;
    }
    char dil[256];
    if(p->groups != 1 || rocke_direct_dilation_reason(p, dil, sizeof dil))
    {
        return fail("ungrouped, undilated convolutions only");
    }
    if(p->stride != 1)
    {
        return fail("stride 1 only");
    }
    if(p->KH != p->KW || p->KH < 2 || p->KH > 7)
    {
        return fail("square filters 2..7");
    }
    if(p->cpg != 4 && p->cpg != 8 && p->cpg != 16)
    {
        snprintf(msg, sizeof msg, "C %d not in (4, 8, 16)", p->cpg);
        return fail(msg);
    }
    if(!(0 <= p->PAD && p->PAD <= p->KH - 1))
    {
        snprintf(msg, sizeof msg, "PAD %d outside 0..K-1", p->PAD);
        return fail(msg);
    }
    if(rocke_direct_conv_one_padding_reason(p, "", reason, reason_cap))
    {
        return false;
    }
    if(s->ck != 32 && s->ck != 64 && s->ck != 128)
    {
        snprintf(msg, sizeof msg, "ck %d not in (32, 64, 128)", s->ck);
        return fail(msg);
    }
    if(s->ck <= 0 || p->kpg % s->ck)
    {
        snprintf(msg, sizeof msg, "K %d must be a multiple of ck %d", p->kpg, s->ck);
        return fail(msg);
    }
    if(s->waves != 2 && s->waves != 4 && s->waves != 8)
    {
        return fail("waves 2 / 4 / 8");
    }
    if(s->waves_per_eu != 1 && s->waves_per_eu != 2 && s->waves_per_eu != 4)
    {
        return fail("waves_per_eu 1 / 2 / 4");
    }
    if(s->out_h < 1 || s->out_w < 1 || (long long)s->out_h * s->out_w > 1024)
    {
        snprintf(msg, sizeof msg, "out tile %dx%d", s->out_h, s->out_w);
        return fail(msg);
    }
    const long lds = rocke_dgrad_smallc_mfma_lds_bytes(s);
    if(!rocke_archtarget_fits_lds(target, lds))
    {
        snprintf(msg, sizeof msg, "LDS %ld B > %ld", lds, (long)target->lds_capacity_bytes);
        return fail(msg);
    }
    const int katoms = s->ck / 32;
    const long long mt = rocke_dgrad_smallc_mfma_m_tiles(s);
    const long long vgprs = 4 * mt * rocke_dgrad_smallc_mfma_n_tiles(s) + 2LL * 4 * mt * katoms;
    if(vgprs > kSmallcVgprBudget)
    {
        snprintf(msg, sizeof msg, "~%lld VGPRs of accumulators and fragments", vgprs);
        return fail(msg);
    }
    /* every buffer offset is an i32 below the _OOB sentinel: dY, dX and the
     * filter (the W chunk DMA walks the whole KRSC filter, c * CHB + 16 u) */
    const long long tk = rocke_direct_conv_problem_total_k(p);
    const long long tc = rocke_direct_conv_problem_total_c(p);
    const long long t0
        = 2LL * p->N * rocke_direct_conv_problem_Ho(p) * rocke_direct_conv_problem_Wo(p) * tk;
    const long long t1 = 2LL * tk * p->KH * p->KW * p->cpg;
    const long long t2 = 2LL * p->N * p->H * p->W * tc;
    const long long tmax = std::max({t0, t1, t2});
    if(tmax > kSmallcOob - 2 * tk)
    {
        snprintf(msg, sizeof msg, "tensors of %lld B exceed the i32 byte offsets", tmax);
        return fail(msg);
    }
    /* grid (column tiles, row tiles, images): HIP caps gridDim.y / .z */
    const long long gx = cdiv(p->W, s->out_w);
    const long long gy = cdiv(p->H, s->out_h);
    const long long gz = p->N;
    if(std::max(gy, gz) > ROCKE_HIP_GRID_YZ_MAX)
    {
        snprintf(msg,
                 sizeof msg,
                 "grid %lldx%lldx%lld: y / z above %d",
                 gx,
                 gy,
                 gz,
                 ROCKE_HIP_GRID_YZ_MAX);
        return fail(msg);
    }
    rocke_spec_set_reason(reason, reason_cap, "ok");
    return true;
}

namespace
{

rocke_kernel_def_t* build(rocke_ir_builder_t* b, const rocke_dgrad_smallc_mfma_spec_t* spec)
{
    Em e{b};
    const rocke_direct_conv_problem_t* p = &spec->problem;
    const bool bf16 = rocke_direct_conv_problem_is_bf16(p);
    const rocke_type_t* io = bf16 ? rocke_bf16() : rocke_f16();
    const int KH = p->KH, KW = p->KW, PAD = p->PAD, C = p->cpg;
    const int NC = rocke_dgrad_smallc_mfma_ncols(spec), NT = rocke_dgrad_smallc_mfma_n_tiles(spec);
    const int OH = spec->out_h, OW = spec->out_w, DW = dy_w(spec);
    const int NPX = rocke_dgrad_smallc_mfma_n_px(spec);
    const int MTOT = rocke_dgrad_smallc_mfma_m_total(spec);
    const int MT = rocke_dgrad_smallc_mfma_m_tiles(spec);
    const int T = rocke_dgrad_smallc_mfma_threads_per_block(spec), CK = spec->ck;
    const int KATOMS = CK / 32;
    const long long CHB = chunk_bytes(spec), WR = w_rounds(spec), WBUF = w_buf_bytes(spec);
    const int ZP = z_pitch(spec);

    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", T);
    rocke_attr_set_int(b, &b->kernel->attrs, "waves_per_eu", spec->waves_per_eu);
    rocke_dconv_params_t params;
    rocke_dconv_emit_params(b, &params, "dgrad", io);
    if(!rocke_ir_builder_ok(b))
    {
        return NULL;
    }
    V dY = params.A, Wt = params.Bp, dX = params.D;
    V p_H = params.p_Hi, p_W = params.p_Wi, p_Ho = params.p_Ho, p_Wo = params.p_Wo;
    V K = params.p_total_k;
    V dy_sn = params.p_A_stride_n, dy_sh = params.p_A_stride_hi;
    V dx_sn = params.p_D_stride_n, dx_sh = params.p_D_stride_ho;

    V c0 = e.ci(0);
    V c1 = e.ci(1);
    V oob = e.ci(kSmallcOob);
    V dy_rsrc = rocke_b_buffer_rsrc(b, dY, params.A_bytes);
    V w_rsrc = rocke_b_buffer_rsrc(b, Wt, params.B_bytes);
    V dx_rsrc = rocke_b_buffer_rsrc(b, dX, params.D_bytes);

    V lds = e.smem_alloc_1d(io, (int)(rocke_dgrad_smallc_mfma_lds_bytes(spec) / 2), "lds_scm");
    V lds_addr = rocke_b_smem_addr_of(b, lds);
    const auto lds_at = [&](V byte_off) {
        V off64 = e.zext64(byte_off);
        return rocke_b_smem_ptr_add(b, lds_addr, off64);
    };

    V tid = rocke_b_thread_id_x(b);
    V lane = e.modi(tid, kSmallcWave);
    V wv = e.divi(tid, kSmallcWave);
    V wave_u = rocke_b_readfirstlane(b, wv);
    V l16 = e.modi(lane, 16);
    V gi = e.divi(lane, 16);

    /* ---- block: dX tile (h0, w0) of image n (grid x = column tiles). */
    V bx = rocke_b_block_id_x(b);
    V w0 = e.muli(bx, OW);
    V by = rocke_b_block_id_y(b);
    V h0 = e.muli(by, OH);
    V n_img = rocke_b_block_id_z(b);
    V i_base = e.addi(h0, PAD - (KH - 1));
    V j_base = e.addi(w0, PAD - (KW - 1));
    V dy_img = e.mul(n_img, dy_sn);

    /* ---- A fragments: wave tile t = wave*MT + mt (clamped), lane pixel
     * q = t*16 + l16 of the window, channels k0 + gi*8 .. +7. */
    std::vector<V> a_off, t_tile;
    for(int mt = 0; mt < MT; ++mt)
    {
        V t = e.muli(wave_u, MT);
        t = e.addi(t, mt);
        t = e.smini(t, MTOT - 1);
        t_tile.push_back(t);
        V q = e.muli(t, 16);
        q = e.add(q, l16);
        V qi = e.divi(q, DW);
        V i = e.add(i_base, qi);
        V qj = e.modi(q, DW);
        V j = e.add(j_base, qj);
        V v0 = e.lti(q, NPX);
        V v1 = e.ge(i, c0);
        V v2 = e.lt(i, p_Ho);
        V v12 = e.land(v1, v2);
        V va = e.land(v0, v12);
        V v3 = e.ge(j, c0);
        V v4 = e.lt(j, p_Wo);
        V vb = e.land(v3, v4);
        V valid = e.land(va, vb);
        V ea = e.mul(i, dy_sh);
        V eb = e.add(dy_img, ea);
        V ec = e.mul(j, K);
        V ed = e.muli(gi, 8);
        V ee = e.add(ec, ed);
        V elem = e.add(eb, ee);
        V off = e.muli(elem, 2);
        a_off.push_back(e.select(valid, off, oob));
    }

    const auto load_a = [&](V c_idx) {
        V kb = e.muli(c_idx, CK * 2);
        std::vector<V> out;
        for(int mt = 0; mt < MT; ++mt)
        {
            for(int ka = 0; ka < KATOMS; ++ka)
            {
                V x = e.addi(kb, ka * 64);
                V off = e.add(a_off[mt], x);
                out.push_back(rocke_dconv_buf_load_vN(b, bf16, dy_rsrc, off, c0, 4));
            }
        }
        return out;
    };

    /* ---- W chunk DMA: the contiguous bytes [c*CHB, (c+1)*CHB) of the KRSC
     * filter, 16 bytes per lane, into W buffer `buf` (row-major [k][n]). */
    std::vector<std::pair<V, V>> w_dma;
    for(long long jr = 0; jr < WR; ++jr)
    {
        V u = e.addi(tid, jr * T);
        V valid = e.lti(u, CHB / 16);
        V la = e.ci(jr * T);
        V lb = e.muli(wave_u, kSmallcWave);
        V lc = e.add(la, lb);
        V lo = e.muli(lc, 16);
        V uo = e.muli(u, 16);
        w_dma.push_back({e.select(valid, uo, oob), lo});
    }

    const auto issue_w = [&](V c_idx, V buf) {
        V cw = e.muli(c_idx, CHB);
        V wb = e.muli(buf, WBUF);
        for(const auto& [off, lo] : w_dma)
        {
            V at = e.add(wb, lo);
            V ptr = lds_at(at);
            V voff = e.add(off, cw);
            rocke_b_async_buffer_load_lds(b, w_rsrc, ptr, voff, c0, 4, 0);
        }
    };

    /* B fragment (n tile nt, K atom ka) of buffer element base wo: lane column
     * n = nt*16 + l16, channels ka*32 + gi*8 .. +7, two transposing reads. */
    V w_lane;
    {
        V x = e.muli(gi, 8);
        V y = e.divi(l16, 4);
        V z = e.add(x, y);
        V u = e.muli(z, NC);
        V v = e.modi(l16, 4);
        V w = e.muli(v, 4);
        w_lane = e.add(u, w);
    }

    const int n_acc = MT * NT;
    const int n_af = MT * KATOMS;
    V n_chunks = e.divi(K, CK);
    issue_w(c0, c0);
    std::vector<V> a0 = load_a(c0);
    V zero = rocke_b_zero_vec_f32(b, 4);
    std::vector<std::string> names;
    std::vector<V> inits;
    for(int x = 0; x < n_acc; ++x)
    {
        names.push_back("acc" + std::to_string(x));
        inits.push_back(zero);
    }
    for(int x = 0; x < n_af; ++x)
    {
        names.push_back("af" + std::to_string(x));
        inits.push_back(a0[x]);
    }
    std::vector<V> results
        = e.for_iter(c0, n_chunks, c1, names, inits, "k_iter", [&](V c_iv, std::vector<V> carried) {
              std::vector<V> accs(carried.begin(), carried.begin() + n_acc);
              std::vector<V> afr(carried.begin() + n_acc, carried.end());
              V buf = e.modi(c_iv, 2);
              rocke_b_s_waitcnt(b, 0, -1, -1);
              rocke_b_sync_fence(b, "workgroup");
              rocke_b_sched_barrier(b, 0);
              V c_nx = e.add(c_iv, c1);
              V more = e.lt(c_nx, n_chunks);
              e.if_(more, [&]() {
                  V other = e.sub(c1, buf);
                  issue_w(c_nx, other);
              });
              V last = e.sub(n_chunks, c1);
              V nx = e.smin(c_nx, last);
              std::vector<V> a_nx = load_a(nx);
              rocke_b_sched_barrier(b, 0);
              V wo;
              {
                  V x = e.muli(buf, WBUF / 2);
                  wo = e.add(w_lane, x);
              }
              for(int ka = 0; ka < KATOMS; ++ka)
              {
                  std::vector<V> wf;
                  for(int nt = 0; nt < NT; ++nt)
                  {
                      V base = e.addi(wo, (int64_t)ka * 32 * NC + nt * 16);
                      V r0 = e.ds_read_tr(lds, c0, base, io);
                      V b1 = e.addi(base, 4 * NC);
                      V r1 = e.ds_read_tr(lds, c0, b1, io);
                      wf.push_back(rocke_b_vec_concat(b, r0, r1));
                  }
                  for(int mt = 0; mt < MT; ++mt)
                  {
                      V xf = afr[mt * KATOMS + ka];
                      for(int nt = 0; nt < NT; ++nt)
                      {
                          const int ix = mt * NT + nt;
                          accs[ix] = e.mfma16x16x32(bf16, xf, wf[nt], accs[ix]);
                      }
                  }
              }
              std::vector<V> out = accs;
              out.insert(out.end(), a_nx.begin(), a_nx.end());
              return out;
          });
    if(results.size() < (size_t)n_acc)
    {
        return NULL;
    }
    std::vector<V> accs(results.begin(), results.begin() + n_acc);

    /* ---- Z to LDS (over the W buffers): lane holds column nt*16 + l16, window
     * pixels t*16 + gi*4 .. +3 (fp32 Z element z at io elements 2z, 2z + 1). */
    rocke_b_s_waitcnt(b, 0, -1, -1);
    rocke_b_sync_lds_only(b);
    const rocke_type_t* v8 = rocke_vector_type(b, io, 8);
    for(int mt = 0; mt < MT; ++mt)
    {
        V qa = e.muli(t_tile[mt], 16);
        V qb = e.muli(gi, 4);
        V q0 = e.add(qa, qb);
        for(int nt = 0; nt < NT; ++nt)
        {
            V ca = e.ci(nt * 16);
            V col = e.add(ca, l16);
            V za = e.muli(col, ZP);
            V zi = e.add(za, q0);
            V idx = e.muli(zi, 2);
            V val = rocke_b_bitcast(b, accs[mt * NT + nt], v8);
            e.smem_store(lds, c0, idx, val, 8);
        }
    }
    rocke_b_sync_lds_only(b);

    /* ---- col2im: one dX pixel (all C) per thread and pass. */
    const int PTS = OH * OW;
    for(int it = 0; it < (int)cdiv(PTS, T); ++it)
    {
        V pt = e.addi(tid, (int64_t)it * T);
        V ptc = (it + 1) * T > PTS ? e.smini(pt, PTS - 1) : pt;
        V a = e.divi(ptc, OW);
        V bb = e.modi(ptc, OW);
        V h = e.add(h0, a);
        V w = e.add(w0, bb);
        V o0 = e.lti(pt, PTS);
        V o1 = e.lt(h, p_H);
        V o01 = e.land(o0, o1);
        V o2 = e.lt(w, p_W);
        V ok = e.land(o01, o2);
        V za = e.muli(a, DW);
        V zq = e.add(za, bb); /* window pixel of tap (KH-1, KW-1) */
        std::vector<V> sums(C, NULL);
        for(int r = 0; r < KH; ++r)
        {
            for(int s = 0; s < KW; ++s)
            {
                V qq = e.addi(zq, (int64_t)(KH - 1 - r) * DW + (KW - 1 - s));
                for(int c = 0; c < C; ++c)
                {
                    V kx = e.ci((int64_t)(r * KW + s) * C + c);
                    V kz = e.ci(ZP);
                    V zm = e.mul(kx, kz);
                    V zi = e.add(zm, qq);
                    V li = e.muli(zi, 2);
                    V lv = e.smem_load(lds, c0, li, io, 2);
                    V v = rocke_b_bitcast(b, lv, rocke_f32());
                    sums[c] = sums[c] == NULL ? v : rocke_b_fadd(b, sums[c], v);
                }
            }
        }
        V ea = e.mul(n_img, dx_sn);
        V eb = e.mul(h, dx_sh);
        V ec = e.add(ea, eb);
        V ed = e.muli(w, C);
        V elem = e.add(ec, ed);
        for(int part = 0; part < (int)cdiv(C, 8); ++part)
        {
            const int nel = std::min(8, C - part * 8);
            V packed = rocke_b_vec_pack(b, sums.data() + part * 8, nel, rocke_f32());
            V pv = rocke_dconv_trunc_f32(b, bf16, packed);
            V oa = e.addi(elem, part * 8);
            V ob = e.muli(oa, 2);
            V off = e.select(ok, ob, oob);
            rocke_dconv_buf_store_vN(b, bf16, dx_rsrc, off, c0, pv, nel / 2);
        }
    }
    return rocke_ir_builder_ok(b) ? b->kernel : NULL;
}

} // namespace

extern "C" rocke_kernel_def_t* rocke_build_dgrad_smallc_mfma(
    rocke_ir_builder_t* b, const rocke_dgrad_smallc_mfma_spec_t* spec, const char* arch)
{
    if(b == NULL || spec == NULL)
    {
        return NULL;
    }
    if(arch == NULL)
    {
        arch = "gfx950";
    }
    char reason[512];
    if(!rocke_dgrad_smallc_mfma_is_valid_spec(spec, arch, reason, sizeof reason))
    {
        std::string msg = std::string("invalid DgradSmallcMfmaSpec for ") + arch + ": " + reason;
        rocke_i_set_err_msg(b, ROCKE_ERR_VALUE, msg.c_str());
        return NULL;
    }
    return build(b, spec);
}

extern "C" rocke_kernel_def_t* rocke_build_dgrad_smallc_mfma_new(
    rocke_ir_builder_t* b, const rocke_dgrad_smallc_mfma_spec_t* spec, const char* arch)
{
    return build_new(
        b,
        spec != NULL,
        "build_dgrad_smallc_mfma",
        [&](char* out, size_t cap) { return rocke_dgrad_smallc_mfma_kernel_name(spec, out, cap); },
        [&]() { return rocke_build_dgrad_smallc_mfma(b, spec, arch); });
}

extern "C" rocke_status_t
    rocke_dgrad_smallc_mfma_lower_to_llvm(const rocke_dgrad_smallc_mfma_spec_t* spec,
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
        "build_dgrad_smallc_mfma failed",
        [&](rocke_ir_builder_t* b) { return rocke_build_dgrad_smallc_mfma_new(b, spec, arch); });
}
