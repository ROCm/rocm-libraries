#pragma once

// Conv2d dgrad onto fewer than 16 channels (the stem of an image network) on CDNA 4.
//
// An output-stationary GEMM per F x F block of dx: M is the block's pixels by channel, (ry, rx, c)
// over the stride phases, at most 16 * mb rows; N is 16 blocks along a dx row; the reduction runs
// over the dy pixels (ey, ex) that reach the block and their filters k. Wave w takes the dy column
// offset ex = emin + w % ne and a 1 / wk share of the filters, holding the A operand, the filter
// taps of its (ex, ey, k), in VGPRs for the whole kernel. dy rows stream through an LDS ring by
// async loads; each row meets ne / g phase rows of dx in turn, and the waves add their fp32
// partials of a finished phase row through LDS in a fixed order.
//
// A layer with more filters than a workgroup covers runs a slice of them per grid row, each into
// its own fp32 partial of dx, which a second kernel adds in slice order.

#include "bunnies.hpp"
#include "bunnies_cdna4.hpp"
#include "config.h"
#include "config_desc.h"
#include "config_table.h"
#include "direct_conv_kernel.h"
#include "hip_util.h"
#include "launch_params.h"
#include "layer_work.h"
#include "mathutil.h"
#include "mfma_flops.h"
#include "input_type_dispatch.h"
#include "resident_waves.h"
#include "types.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace hipconv::cdna4::stem_dgrad
{
using namespace hipconv;

// Buffer offsets and the out-of-range sentinel are 32-bit.
constexpr int64_t MAX_BYTES = 0x7fffff00;
constexpr uint32_t OOB      = 0x80000000u;
constexpr int SUM_BLOCK     = 256;

struct DgradPars
{
    int n, h, w, c, k, p, q, pad_h, pad_w;
    // A unit walks vb phase rows of dx, one of `bands` per strip.
    int vb, bands;
};

// The dy strips of UNIT_COLS phase columns that tile a dx row, and the phase rows of an image.
inline int strips(const DgradPars& s)
{
    return (ceil_div(s.w + s.pad_w, F) + UNIT_COLS - 1) / UNIT_COLS;
}
inline __host__ __device__ int phase_row_lo(int pad_h)
{
    return ceil_div(pad_h - (F - 1), F);
}
inline __host__ __device__ int phase_row_hi(int h, int pad_h)
{
    return floor_div(h - 1 + pad_h, F);
}

template <Config cfg, typename T>
__global__ __launch_bounds__(cfg.threads()) __attribute__((
    amdgpu_waves_per_eu(cfg.occ))) void conv2d_stem_dgrad_cdna4(const T* __restrict__ dy,
                                                                const T* __restrict__ wt,
                                                                T* __restrict__ dx,
                                                                float* __restrict__ slices,
                                                                DgradPars s)
{
    using arch = bunnies::arch_cdna4;
    using bunnies::use;
    constexpr bunnies::fpfmt FMT =
        std::is_same_v<T, bf16_t> ? bunnies::fpfmt::e8m7 : bunnies::fpfmt::e5m10;
    using mat_a     = arch::matrix<FMT, 16, 32, use::A>;
    using mat_b     = arch::matrix<FMT, 32, 16, use::B>;
    using mat_c     = arch::matrix<bunnies::fpfmt::e8m23, 16, 16, use::Acc>;
    using t8        = typename mat_a::storage_t;
    using u8        = unsigned short __attribute__((ext_vector_type(8)));
    constexpr int S = cfg.stride, KH = cfg.kh, G = cfg.g(), NE = cfg.ne(), EMIN = cfg.emin();
    constexpr int MB = cfg.mb, KBW = cfg.kbw, KL = cfg.kl(), KC = cfg.kc(), KP = cfg.kp();
    constexpr int NW = cfg.waves(), TH = cfg.threads(), CH = cfg.chunks(), LD = cfg.loads();
    constexpr int R = cfg.r, DG = cfg.dg, NQ = NE / R, ROWB = cfg.row_bytes();
    // dx elements of a unit, at the most channels; each thread stores OE of them per phase row.
    constexpr int OE = cfg.oe();
    static_assert(NE % R == 0 && NE % G == 0, "a step's rows and the phase rows tile ne");
    static_assert(cfg.lds_bytes() <= LDS_BYTES && cfg.max_vmcnt() <= MAX_VMCNT);

    __shared__ __attribute__((aligned(16))) char rows[DG][R][ROWB];
    __shared__ float part[2][R][NW][16 * MB][PART_STRIDE];
    const int lane = bunnies::lane_id();
    const int wave = bunnies::wave_id();
    const int ex = EMIN + wave % NE, kw = wave / NE;
    const int C = s.c, M = F * F * C;
    const int ks = blockIdx.y, kbase = ks * KL;
    // The first filter of the lane's eight in K block kb.
    auto lane_k = [&](int kb) { return kbase + (kw * KBW + kb) * 32 + lane / 16 * 8; };

    // A row i = (ry * F + rx) * C + c of M meets dy row offset emin + e and column offset ex at
    // filter tap (ry - S (emin + e), rx - S ex).
    bunnies::reg_tile<mat_a, MB, KBW> a[NE];
    {
        const auto* w16 = reinterpret_cast<const unsigned short*>(wt);
#pragma unroll
        for(int mb = 0; mb < MB; ++mb)
        {
            const int i = mb * 16 + lane % 16, c = i % C, rx = i / C % F, ry = i / C / F;
#pragma unroll
            for(int e = 0; e < NE; ++e)
            {
                const int ky = ry - S * (EMIN + e), kx = rx - S * ex;
                const bool tap = i < M && ky >= 0 && ky < KH && kx >= 0 && kx < KH;
#pragma unroll
                for(int kb = 0; kb < KBW; ++kb)
                {
                    u8 v;
#pragma unroll
                    for(int j = 0; j < 8; ++j)
                    {
                        const int k = lane_k(kb) + j;
                        v[j]        = tap && k < s.k ? w16[((k * KH + ky) * KH + kx) * C + c] : 0;
                    }
                    a[e].block(mb, kb).data = __builtin_bit_cast(t8, v);
                }
            }
        }
    }

    const int nstrip = (ceil_div(s.w + s.pad_w, F) + UNIT_COLS - 1) / UNIT_COLS;
    const int vtop = phase_row_lo(s.pad_h), vend = phase_row_hi(s.h, s.pad_h);
    const int units        = s.n * nstrip * s.bands;
    const bool ragged      = s.k % 8 != 0;
    const bool single      = __builtin_amdgcn_readfirstlane(gridDim.y) == 1;
    const int row_bytes    = s.q * s.k * 2;
    const int64_t dx_elems = static_cast<int64_t>(s.n) * s.h * s.w * C;
    for(int unit = blockIdx.x; unit < units; unit += gridDim.x)
    {
        // Strips innermost: the workgroups in flight read neighbouring pixels of the same rows.
        const int st = unit % nstrip, band = unit / nstrip % s.bands;
        const int n = unit / nstrip / s.bands, u0 = st * UNIT_COLS;
        // The band's phase rows, and the dy rows that reach them.
        const int vlo = vtop + band * s.vb, vhi = std::min(vend, vlo + s.vb - 1);
        const int py0 = G * vlo + EMIN, nrow = G * (vhi - vlo) + NE, nstep = (nrow + R - 1) / R;
        // The lane's chunks of a dy row: pixel G u0 + emin + L / KP, filters kbase + 8 (L % KP).
        uint32_t goff[LD];
#pragma unroll
        for(int t = 0; t < LD; ++t)
        {
            const int L = (t * NW + wave) * WAVE_SIZE + lane, px = L / KP, kc = L % KP;
            const int gx = G * u0 + EMIN + px, k = kbase + kc * 8;
            goff[t] = L < CH && kc < KC && k < s.k && gx >= 0 && gx < s.q
                          ? static_cast<uint32_t>((gx * s.k + k) * 2)
                          : OOB;
        }
        // A row of dy is at a scalar offset into image n; a row outside dy reads nothing.
        const auto dy_img  = arch::make_buffer(dy + static_cast<int64_t>(n) * s.p * s.q * s.k,
                                              static_cast<int64_t>(s.p) * s.q * s.k);
        const auto dy_none = arch::make_buffer(dy, 0);
        auto issue         = [&](int step) {
#pragma unroll
            for(int r = 0; r < R; ++r)
            {
                const int py  = py0 + step * R + r;
                const bool ok = py >= 0 && py < s.p;
#pragma unroll
                for(int t = 0; t < LD; ++t)
                    arch::template buffer_load_async_lds<16>::load(
                        ok ? dy_img : dy_none,
                        &rows[step % DG][r][(t * NW + wave) * WAVE_SIZE * 16],
                        goff[t],
                        ok ? static_cast<uint32_t>(py * row_bytes) : 0);
            }
        };
        // The thread's dx elements, fixed but for the phase row: phase row offset ry, pixel
        // column F (u0 + u) + rx - pad_w, channel c; M row i. Offsets are within image n.
        int ory[OE], oi[OE], ou[OE], oxc[OE];
        bool oxok[OE];
#pragma unroll
        for(int q = 0; q < OE; ++q)
        {
            const int ot = threadIdx.x + q * TH, per_row = UNIT_COLS * F * C;
            const int rem = ot % per_row, oxl = rem / C, oc = rem % C, orx = oxl % F;
            ory[q]       = ot / per_row;
            ou[q]        = oxl / F;
            oi[q]        = (ory[q] * F + orx) * C + oc;
            const int ox = F * (u0 + ou[q]) + orx - s.pad_w;
            oxok[q]      = ot < F * per_row && ox >= 0 && ox < s.w;
            oxc[q]       = ox * C + oc;
        }
        const int64_t img = static_cast<int64_t>(n) * s.h * s.w * C;
        const auto dx_buf = arch::make_buffer(dx + img, static_cast<int64_t>(s.h) * s.w * C);
        const auto sl_buf =
            arch::make_buffer(slices + ks * dx_elems + img, static_cast<int64_t>(s.h) * s.w * C);
        // The phase rows the rows of step - 1 finished, a store per row and element whatever
        // the step, out of range where none finishes: the vmcnt waits count them.
        auto store = [&](int step) {
#pragma unroll
            for(int r = 0; r < R; ++r)
            {
                // Row it finishes phase row v when it - NE + 1 is a multiple of G.
                const int it  = (step - 1) * R + r - (NE - 1);
                const int v   = vlo + (it >= 0 ? it / G : 0);
                const bool ok = step >= 1 && it >= 0 && it % G == 0 && v <= vhi;
                const int pb  = (step - 1) & 1;
#pragma unroll
                for(int q = 0; q < OE; ++q)
                {
                    const int y     = F * v + ory[q] - s.pad_h;
                    const bool live = ok && oxok[q] && y >= 0 && y < s.h;
                    float sum       = 0;
                    if(live)
#pragma unroll
                        for(int w = 0; w < NW; ++w)
                            sum += part[pb][r][w][oi[q]][ou[q]];
                    const uint32_t at = static_cast<uint32_t>(y * s.w * C + oxc[q]);
                    if(single)
                    {
                        T t = static_cast<T>(sum);
                        arch::template buffer_store<2>::store(dx_buf, &t, live ? at * 2 : OOB, 0);
                    }
                    else
                        arch::template buffer_store<4>::store(sl_buf, &sum, live ? at * 4 : OOB, 0);
                }
            }
        };
        bunnies::reg_tile<mat_c, MB, NE / G> acc;
        mat_c zero;
        zero.data = {};
#pragma unroll
        for(int d = 0; d < DG - 1; ++d)
        {
            if(d < nstep)
                issue(d);
            // The waits count the stores after the loads; keep the compiler from reordering them.
            __builtin_amdgcn_sched_barrier(0);
            store(0);
        }
        for(int step0 = 0; step0 <= nstep; step0 += NQ)
        {
            bunnies::static_unroll<NQ>([&](auto Q) {
                const int step = step0 + Q;
                if(step > nstep)
                    return;
                // Groups issued after this one so far: min(DG - 2, nstep - 1 - step).
                const int after = std::min(DG - 2, nstep - 1 - step);
                bunnies::static_unroll<DG - 1>([&](auto A) {
                    if(after == A)
                        arch::template s_wait_vmcnt<A * LD * R + (DG - 1) * R * OE>();
                });
                __syncthreads();
                if(step + DG - 1 < nstep)
                    issue(step + DG - 1);
                __builtin_amdgcn_sched_barrier(0);
                store(step);
                if(step == nstep)
                    return;
                // Every B of the step's rows first, so that the MFMAs wait on none.
                bunnies::reg_tile<mat_b, R, KBW> bb;
                bunnies::load_tile<arch::ds_load_b128>(
                    bb,
                    reinterpret_cast<const T*>(rows[step % DG][0]),
                    [&](int rr, int kb, int k, int n) {
                    return rr * (ROWB / 2) + ((G * n + wave % NE) * KP + (kw * KBW + kb) * 4) * 8 +
                           k;
                });
                // Past K, a chunk holds the next pixel's first filters, which the zero A
                // operand would turn into NaN where they are not finite.
                if(ragged)
                {
#pragma unroll
                    for(int r = 0; r < R; ++r)
#pragma unroll
                        for(int kb = 0; kb < KBW; ++kb)
                        {
                            u8 v = __builtin_bit_cast(u8, bb.block(r, kb).data);
#pragma unroll
                            for(int j = 0; j < 8; ++j)
                                if(lane_k(kb) + j >= s.k)
                                    v[j] = 0;
                            bb.block(r, kb).data = __builtin_bit_cast(t8, v);
                        }
                }
                __builtin_amdgcn_sched_barrier(0);
                bunnies::static_unroll<R>([&](auto RR) {
                    constexpr int itl = Q * R + RR; // the row's index mod NE
                    // The row meets tap row offset E of phase row (it - E) / G, whose first
                    // tap row starts its accumulator from zero.
                    auto taps = [&](auto E, int kb) {
                        if constexpr(((itl - E) % G + G) % G == 0)
                        {
                            constexpr int slot = ((itl - E) % NE + NE) % NE / G;
#pragma unroll
                            for(int mb = 0; mb < MB; ++mb)
                            {
                                mat_c& c = acc.block(mb, slot);
                                if(E == 0 && kb == 0)
                                    arch::template mma<>::wmma(
                                        c, a[E].block(mb, kb), bb.block(RR, kb), zero);
                                else
                                    arch::template mma<>::wmma(
                                        c, a[E].block(mb, kb), bb.block(RR, kb), c);
                            }
                        }
                    };
                    // The phase row the row finishes takes its last tap row first, so that its
                    // sum is ready for LDS once the row's other MFMAs have issued.
#pragma unroll
                    for(int kb = 0; kb < KBW; ++kb)
                        taps(std::integral_constant<int, NE - 1>{}, kb);
#pragma unroll
                    for(int kb = 0; kb < KBW; ++kb)
                        bunnies::static_unroll<NE - 1>([&](auto E) { taps(E, kb); });
                    constexpr int dl = ((itl - (NE - 1)) % NE + NE) % NE, done = dl / G;
                    if constexpr(dl % G == 0)
                    {
                        auto fin = acc.template sub<MB, 1>(0, done);
                        bunnies::store_tile<arch::ds_store_b32>(fin,
                                                                &part[step & 1][RR][wave][0][0],
                                                                [](int mb, int, int row, int col) {
                            return (mb * 16 + row) * PART_STRIDE + col;
                        });
                    }
                });
            });
        }
        __syncthreads();
    }
}

// dx from the filter slices' fp32 partials, added in slice order.
template <typename T>
__global__ __launch_bounds__(SUM_BLOCK) void sum_stem_dgrad_cdna4(const float* __restrict__ slices,
                                                                  T* __restrict__ dx,
                                                                  int64_t elems,
                                                                  int count)
{
    const int64_t i = blockIdx.x * static_cast<int64_t>(SUM_BLOCK) + threadIdx.x;
    if(i >= elems)
        return;
    // Loads in batches, so that their latencies overlap; a slice past count adds zero.
    constexpr int BATCH = 8;
    float sum           = 0;
    for(int k0 = 0; k0 < count; k0 += BATCH)
    {
        float v[BATCH];
#pragma unroll
        for(int k = 0; k < BATCH; ++k)
            v[k] = k0 + k < count ? slices[(k0 + k) * elems + i] : 0.0f;
#pragma unroll
        for(int k = 0; k < BATCH; ++k)
            sum += v[k];
    }
    dx[i] = static_cast<T>(sum);
}

// The workgroups a CU holds, by the kernel's compiled registers and LDS where the resource table
// knows them, and otherwise by its LDS alone, at most two.
inline int groups_per_cu(const Config& cfg, const KernelResources* resources)
{
    const std::uint32_t waves = compiled_waves_per_simd(resources, cfg.threads());
    if(waves == 0)
        return std::clamp(LDS_BYTES / cfg.lds_bytes(), 1, 2);
    return std::max(1, static_cast<int>(waves) * 4 / cfg.waves());
}

// The persistent grid of a filter slice, as many workgroups as the CUs hold, and the bands of
// phase rows that give them about four units each, at least 4 ne() rows a band so that the rows
// a band shares with the next stay few.
inline DgradPars dgrad_pars(const Config& cfg, const ConvParams& par, int resident)
{
    DgradPars s{par.n, par.h, par.w, par.c, par.k, par.p, par.q, par.pad_h, par.pad_w, 0, 1};
    const int nv       = phase_row_hi(par.h, par.pad_h) - phase_row_lo(par.pad_h) + 1;
    const int64_t base = static_cast<int64_t>(par.n) * strips(s);
    const int64_t want = (4 * static_cast<int64_t>(resident) + base - 1) / base;
    const int bands =
        static_cast<int>(std::clamp<int64_t>(want, 1, std::max(1, nv / (4 * cfg.ne()))));
    s.vb    = (nv + bands - 1) / bands;
    s.bands = (nv + s.vb - 1) / s.vb;
    return s;
}

inline int slice_count(const Config& cfg, const ConvParams& par)
{
    return (par.k + cfg.kl() - 1) / cfg.kl();
}

inline int64_t dx_elems(const ConvParams& par)
{
    return static_cast<int64_t>(par.n) * par.h * par.w * par.c;
}

inline uint32_t sum_grid(const ConvParams& par)
{
    return static_cast<uint32_t>((dx_elems(par) + SUM_BLOCK - 1) / SUM_BLOCK);
}

inline LaunchParams get_launch_params(const Config& cfg, const ConvParams& par, int resident)
{
    const DgradPars s   = dgrad_pars(cfg, par, resident);
    const int64_t units = static_cast<int64_t>(par.n) * strips(s) * s.bands;
    LaunchParams lp;
    lp.grid =
        dim3(static_cast<uint32_t>(std::min<int64_t>(units, resident)), slice_count(cfg, par));
    lp.block_size = dim3(cfg.threads());
    return lp;
}

inline size_t get_workspace_size(const Config& cfg, const ConvParams& par)
{
    const int count = slice_count(cfg, par);
    return count > 1 ? static_cast<size_t>(count) * dx_elems(par) * sizeof(float) : 0;
}

// Offsets into dy, a dy row and the filters fit the 32-bit buffer offsets and int indices.
inline bool is_valid_config(const ConvParams& par, const Config& cfg, int cu_count)
{
    if(par.c > cfg.max_c() || par.c <= cfg.max_c() - 4)
        return false;
    if(par.kh != cfg.kh || par.stride_h != cfg.stride)
        return false;
    // The filter slices are grid y.
    if(slice_count(cfg, par) > 65535)
        return false;
    if(static_cast<int64_t>(par.p) * par.q * par.k * 2 > MAX_BYTES)
        return false;
    if(static_cast<int64_t>(par.k) * par.kh * par.kw * par.c * 2 > MAX_BYTES)
        return false;
    // An image of dx, or of a slice's fp32 partial, is a buffer.
    if(static_cast<int64_t>(par.h) * par.w * par.c * 4 > MAX_BYTES)
        return false;
    // The sum of a sliced launch is one thread per dx element, under 2^32 in x.
    if(slice_count(cfg, par) > 1 &&
       (dx_elems(par) + SUM_BLOCK - 1) / SUM_BLOCK * SUM_BLOCK > UINT32_MAX)
        return false;
    // A CU holds at most 16 workgroups, so the last unit plus the grid stays an int.
    const DgradPars s = dgrad_pars(cfg, par, 16 * cu_count);
    return static_cast<int64_t>(par.n) * strips(s) * s.bands + 16 * cu_count <= INT32_MAX;
}

// The launch's conv pass and, with more than one filter slice, the sum of their partials; the
// reads and MFMAs it counts follow "Row stream" in docs/algorithms/direct/stem-dgrad-cdna4.md.
inline LaunchCost launch_cost(const Config& cfg,
                              const ConvParams& par,
                              int cu_count,
                              const KernelResources* conv_resources,
                              const KernelResources* sum_resources)
{
    const int resident    = groups_per_cu(cfg, conv_resources) * cu_count;
    const LaunchParams lp = get_launch_params(cfg, par, resident);
    const DgradPars s     = dgrad_pars(cfg, par, resident);
    const int nstrip = strips(s), count = lp.grid.y;
    const int64_t units = static_cast<int64_t>(par.n) * nstrip * s.bands;
    // Each band loads the dy rows that reach its phase rows, ne() - g() of them shared with
    // the next band, and runs whole steps of r rows.
    const int vtop = phase_row_lo(par.pad_h), vend = phase_row_hi(par.h, par.pad_h);
    double rows_in = 0, rows = 0;
    for(int b = 0; b < s.bands; ++b)
    {
        const int vlo = vtop + b * s.vb, vhi = std::min(vend, vlo + s.vb - 1);
        const int loaded = (cfg.g() * (vhi - vlo) + cfg.ne() + cfg.r - 1) / cfg.r * cfg.r;
        rows_in += overlap(cfg.g() * vlo + cfg.emin(), loaded, par.p);
        rows += loaded;
    }
    rows /= s.bands;
    double pixels = 0;
    for(int st = 0; st < nstrip; ++st)
        pixels += overlap(cfg.g() * st * UNIT_COLS + cfg.emin(), cfg.npx(), par.q);
    const double dy_bytes = static_cast<double>(par.n) * rows_in * pixels * ((par.k + 7) / 8 * 8) *
                            sizeof_data_type(par.input_type);
    // Each workgroup loads its slice's live taps, each once per phase that takes it: g()^2 times.
    const double weight_bytes = static_cast<double>(lp.grid.x) * par.k * par.kh * par.kw * par.c *
                                cfg.g() * cfg.g() * sizeof_data_type(par.weight_type);
    const double mfmas = static_cast<double>(units) * count * rows * cfg.waves() * cfg.kbw *
                         (cfg.ne() / cfg.g()) * cfg.mb;
    PassCost conv      = conv_pass(lp, conv_resources, cu_count);
    conv.tasks         = static_cast<std::uint64_t>(units) * count;
    conv.matrix_flops  = mfmas * MFMA_16X16X32.flops;
    conv.matrix_cycles = mfmas * MFMA_16X16X32.cycles;
    conv.bytes_read    = dy_bytes + weight_bytes;
    conv.bytes_written =
        count > 1 ? static_cast<double>(get_workspace_size(cfg, par)) : result_bytes(par);
    LaunchCost cost;
    cost.add(conv);
    if(count > 1)
    {
        const std::uint32_t grid = sum_grid(par);
        cost.add({.kind           = "reduce",
                  .grid           = grid,
                  .block          = SUM_BLOCK,
                  .tasks          = grid,
                  .waves_per_simd = resident_waves_per_simd(
                      compiled_waves_per_simd(sum_resources, SUM_BLOCK), grid, SUM_BLOCK, cu_count),
                  .other_flops   = static_cast<double>(count) * dx_elems(par),
                  .bytes_read    = static_cast<double>(get_workspace_size(cfg, par)),
                  .bytes_written = result_bytes(par)});
    }
    return cost;
}

template <Config cfg>
void launch_impl(const LaunchParams& lp,
                 const Device& dev,
                 const ConvParams& par,
                 const void* in,
                 const void* wei,
                 void* out,
                 void* workspace,
                 hipStream_t stream)
{
    const int count = static_cast<int>(lp.grid.y);
    if(count > 1 && workspace == nullptr)
        throw HipError(hipErrorInvalidValue, "stem_dgrad's filter slices need a workspace");
    dispatch_half_type(par.input_type, [&]<DataType DT>() {
        using T            = ToType<DT>;
        auto* const slices = static_cast<float*>(workspace);
        const auto kernel  = conv2d_stem_dgrad_cdna4<cfg, T>;
        const int resident = groups_per_cu(cfg, resources_of(kernel_handle(kernel))) * dev.cu_count;
        kernel<<<lp.grid, lp.block_size, 0, stream>>>(static_cast<const T*>(in),
                                                      static_cast<const T*>(wei),
                                                      static_cast<T*>(out),
                                                      slices,
                                                      dgrad_pars(cfg, par, resident));
        if(count > 1)
            sum_stem_dgrad_cdna4<T><<<sum_grid(par), SUM_BLOCK, 0, stream>>>(
                slices, static_cast<T*>(out), dx_elems(par), count);
    });
}

// The kernels launch_impl<cfg> launches on `par`.
template <Config cfg>
KernelHandles kernel_handles(const Device&, const ConvParams& par)
{
    KernelHandles handles;
    dispatch_half_type(par.input_type, [&]<DataType DT>() {
        using T      = ToType<DT>;
        handles.main = kernel_handle(conv2d_stem_dgrad_cdna4<cfg, T>);
        if(slice_count(cfg, par) > 1)
            handles.reduce = kernel_handle(sum_stem_dgrad_cdna4<T>);
    });
    return handles;
}

// Leaf kernel, one instance per Config.
class StemDgrad_ConvKernel : public DirectConvKernel
{
public:
    constexpr StemDgrad_ConvKernel(const Config& cfg, LaunchFn launch_fn)
        : DirectConvKernel(launch_fn)
        , cfg_(cfg)
    {
    }

    static constexpr std::string_view FAMILY = "stem_dgrad";

    std::string_view name() const override { return FAMILY; }

    KVDescriptor config_descriptor() const override { return ConfigMatcher(cfg_); }

    // Square 3 x 3, 5 x 5 and 7 x 7 filters at stride 2, 3 x 3 at stride 1, onto fewer than 16
    // channels from an even number of filters, 16 or more; stem runs fewer filters.
    bool is_applicable(const Device& /*dev*/, const ConvParams& par) const override
    {
        if(par.direction != Direction::Dgrad)
            return false;
        if(par.input_type != DataType::fp16 && par.input_type != DataType::bf16)
            return false;
        if(par.weight_type != par.input_type || par.output_type != par.input_type)
            return false;
        if(par.order != TensorOrder::NHWC || par.groups != 1)
            return false;
        // A dy pixel starts on a whole dword, which the async loads' offsets need.
        if(par.c >= 16 || par.k < 16 || par.k % 2 != 0)
            return false;
        if(par.kh != par.kw || par.stride_h != par.stride_w)
            return false;
        if(par.stride_h == 2 ? par.kh != 3 && par.kh != 5 && par.kh != 7
                             : par.stride_h != 1 || par.kh != 3)
            return false;
        return par.dilation_h == 1 && par.dilation_w == 1;
    }

    bool is_valid_config(const Device& dev, const ConvParams& par) const override
    {
        return stem_dgrad::is_valid_config(par, cfg_, dev.cu_count);
    }

    size_t get_workspace_size(const Device& /*dev*/, const ConvParams& par) const override
    {
        return stem_dgrad::get_workspace_size(cfg_, par);
    }

    LaunchParams get_launch_params(const Device& dev, const ConvParams& par) const override
    {
        const int per_cu = groups_per_cu(cfg_, resources_of(launched_kernels(dev, par).main));
        return stem_dgrad::get_launch_params(cfg_, par, per_cu * dev.cu_count);
    }

    LaunchCost get_launch_cost(const Device& dev, const ConvParams& par) const override
    {
        const KernelHandles kernels = launched_kernels(dev, par);
        return stem_dgrad::launch_cost(
            cfg_, par, dev.cu_count, resources_of(kernels.main), resources_of(kernels.reduce));
    }

    // A wave chains, per dy row it meets, kbw MFMAs into an accumulator; the waves' partials
    // and then the filter slices' add after.
    ReductionShape get_reduction_shape(const Device& dev, const ConvParams& par) const override
    {
        return {.instruction_k = 32,
                .chain         = static_cast<size_t>(cfg_.ne()) * cfg_.kbw,
                .partials      = static_cast<size_t>(cfg_.waves() - 1) +
                            static_cast<size_t>(get_launch_params(dev, par).grid.y - 1)};
    }

private:
    const Config& cfg_;
};

} // namespace hipconv::cdna4::stem_dgrad
