#pragma once

// Conv2d fprop to 16 or fewer filters on CDNA 4, stride 1 or 2.
//
// y is a GEMM: M the output pixels, N the filters, the reduction (r, s, c). Per filter row r a
// pixel's reduction is kw × C contiguous elements of one x row, so an MFMA's A operand reads an x
// row as it lies in memory. A unit of work is a strip of qt output pixels down a band of output
// rows. The workgroup streams the strip's x rows into an LDS ring by async loads, and uses each
// row once, for every output row it meets; the weights stay in VGPRs, each wave holding the
// k-steps ks = wave + nw * i of every filter row, and the waves' sums add in LDS.
// docs/algorithms/direct/lowk-fprop-cdna4.md describes the design.

#include "bunnies.hpp"
#include "bunnies_cdna4.hpp"
#include "config.h"
#include "config_desc.h"
#include "config_table.h"
#include "detail.h"
#include "direct_conv_kernel.h"
#include "hip_util.h"
#include "input_type_dispatch.h"
#include "launch_params.h"
#include "layer_work.h"
#include "mathutil.h"
#include "mfma_flops.h"
#include "persistent_grid.h"
#include "resident_waves.h"
#include "types.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <utility>

namespace hipconv::cdna4::lowk_fprop
{
using namespace hipconv;

constexpr uint32_t OOB = 0x80000000u;

struct FpropPars
{
    int n, h, w, c, k, kw, sw, ph, pw, p, q;
    int qs;     // output pixels of a strip
    int strips; // strips of an output row
    int bands;  // bands of output rows of an image
    int rl;     // kw * c, a filter row's reduction
    int ks;     // 32-element k-steps of rl
    int span;   // bytes of x a strip's row reads, from its first pixel
};

// First output row of band `band` of `bands`; band × p passes an int from p(2^23) at 256 bands.
__host__ __device__ constexpr int band_start(int band, int p, int bands)
{
    return static_cast<int>(static_cast<int64_t>(band) * p / bands);
}
static_assert(band_start(256, 1 << 24, 256) == 1 << 24 &&
              band_start(255, 1 << 24, 256) == 255 << 16);

// Output pixels of a strip: as many as the slot holds, at most qt. The last pixel's reads run to
// the end of its last k-step, past kw × C, from up to 14 bytes into the slot.
inline int strip_outputs(const Config& cfg, const ConvParams& par)
{
    const int room = cfg.slot_bytes() - 14 - 64 * ceil_div(par.kw * par.c, 32);
    if(room < 0)
        return 0;
    return std::min(cfg.qt, room / (2 * par.c * par.stride_w) + 1);
}

// The A reads' alignment: the strips' first pixels and the rows' pixel steps share it.
inline int read_align(const ConvParams& par, int qs)
{
    const int64_t c2 = 2 * static_cast<int64_t>(par.c);
    for(int a : {16, 8})
        if((c2 * par.stride_w) % a == 0 && (c2 * qs * par.stride_w) % a == 0 &&
           (c2 * par.pad_w) % a == 0)
            return a;
    return 4;
}

// The workgroups a CU holds, by the compiled registers where the resource table knows them, and
// otherwise by LDS alone.
inline int groups_per_cu(const Config& cfg, const KernelResources* resources)
{
    const std::uint32_t waves = compiled_waves_per_simd(resources, cfg.threads());
    const int by_lds =
        std::max(1, static_cast<int>(bunnies::arch_cdna4::lds_bytes / cfg.lds_bytes()));
    if(waves == 0)
        return by_lds;
    return std::max(1, std::min(by_lds, static_cast<int>(waves) * 4 / cfg.nw));
}

// Bands of output rows per image: the fewest whose units fill the grid's rounds evenly, each band
// reading kh - sh rows its neighbour reads too.
inline int band_count(const Config& cfg, const ConvParams& par, int strips, int grid)
{
    int best         = 1;
    double best_cost = 0;
    for(int bands = 1; bands <= std::max(1, std::min(256, par.p / 4)); ++bands)
    {
        const int64_t units = static_cast<int64_t>(par.n) * bands * strips;
        const double rounds = static_cast<double>(ceil_div<int64_t>(units, grid)) * grid / units;
        const double rows   = 1.0 + static_cast<double>(cfg.kh - cfg.sh) * bands /
                                      (cfg.sh * static_cast<double>(par.p));
        const double cost = rounds * rows;
        if(bands == 1 || cost < best_cost - 1e-9)
        {
            best      = bands;
            best_cost = cost;
        }
    }
    return best;
}

inline FpropPars fprop_pars(const Config& cfg, const ConvParams& par, int grid)
{
    FpropPars s{par.n,
                par.h,
                par.w,
                par.c,
                par.k,
                par.kw,
                par.stride_w,
                par.pad_h,
                par.pad_w,
                par.p,
                par.q};
    s.qs     = strip_outputs(cfg, par);
    s.strips = ceil_div(par.q, s.qs);
    s.bands  = band_count(cfg, par, s.strips, grid);
    s.rl     = par.kw * par.c;
    s.ks     = ceil_div(s.rl, 32);
    s.span   = ((s.qs - 1) * par.stride_w + par.kw) * par.c * 2;
    return s;
}

inline LaunchParams get_launch_params(const Config& cfg, int resident)
{
    LaunchParams lp;
    lp.grid       = dim3(resident);
    lp.block_size = dim3(cfg.threads());
    return lp;
}

inline bool is_valid_config(const ConvParams& par, const Config& cfg)
{
    if(par.kh != cfg.kh || par.stride_h != cfg.sh)
        return false;
    if(cfg.pack != (par.k <= cfg.block()))
        return false;
    if(ceil_div(par.kw * par.c, 32) > cfg.ks_max())
        return false;
    const int qs = strip_outputs(cfg, par);
    if(qs < 1)
        return false;
    // A row is a buffer with 32-bit offsets, and a unit index, up to 256 bands an image, an int.
    if(static_cast<int64_t>(par.w) * par.c * 2 > INT32_MAX - 2 * cfg.slot_bytes())
        return false;
    return static_cast<int64_t>(par.n) * ceil_div(par.q, qs) * 256 <= INT32_MAX;
}

// One pass: every strip's rows through LDS, an MFMA per k-step and live block of each row.
inline LaunchCost launch_cost(const Config& cfg,
                              const ConvParams& par,
                              int cu_count,
                              const KernelResources* resources)
{
    const int resident    = groups_per_cu(cfg, resources) * cu_count;
    const FpropPars s     = fprop_pars(cfg, par, resident);
    const LaunchParams lp = get_launch_params(cfg, resident);
    const double esize    = sizeof_data_type(par.input_type);
    // x the strips read inside the image: padding pixels and rows load nothing.
    int64_t cols = 0, rows_in = 0, rows_all = 0;
    for(int t = 0; t < s.strips; ++t)
    {
        const int x0 = t * s.qs * par.stride_w - par.pad_w;
        const int x1 = x0 + (std::min(s.qs, par.q - t * s.qs) - 1) * par.stride_w + par.kw;
        cols += std::max(0, std::min(x1, par.w) - std::max(x0, 0));
    }
    for(int band = 0; band < s.bands; ++band)
    {
        const int64_t p0 = band_start(band, par.p, s.bands);
        const int64_t p1 = band_start(band + 1, par.p, s.bands);
        const int64_t h0 = p0 * cfg.sh - par.pad_h, h1 = (p1 - 1) * cfg.sh - par.pad_h + cfg.kh;
        rows_in += std::max<int64_t>(0, std::min<int64_t>(h1, par.h) - std::max<int64_t>(h0, 0));
        rows_all += h1 - h0;
    }
    const double x_bytes = static_cast<double>(par.n) * rows_in * cols * par.c * esize;
    // Packed, one MFMA set per x row; unpacked, kh sets per output row.
    const double sets =
        cfg.pack ? static_cast<double>(rows_all) : static_cast<double>(par.p) * cfg.kh;
    const double mfmas = static_cast<double>(par.n) * s.strips * sets * s.ks * cfg.mb();
    PassCost conv      = conv_pass(lp, resources, cu_count);
    conv.tasks         = static_cast<std::uint64_t>(par.n) * s.bands * s.strips;
    conv.matrix_flops  = mfmas * MFMA_16X16X32.flops;
    conv.matrix_cycles = mfmas * MFMA_16X16X32.cycles;
    // Every workgroup loads the weights.
    conv.bytes_read =
        x_bytes + static_cast<double>(lp.grid.x) * par.k * par.kh * par.kw * par.c * esize;
    conv.bytes_written = result_bytes(par);
    LaunchCost cost;
    cost.add(conv);
    return cost;
}

// One wave's work, WV a template so that its loads and k-steps are constants: a runtime wave
// index made the 5 × 5 layers 5% slower.
template <Config cfg, DataType DT, int A, int WV>
__device__ __forceinline__ void run_wave(char* lds,
                                         const ToType<DT>* __restrict__ x,
                                         const ToType<DT>* __restrict__ w,
                                         ToType<DT>* __restrict__ y,
                                         const FpropPars& s)
{
    using arch = bunnies::arch_cdna4;
    using bunnies::use;
    using T                      = ToType<DT>;
    constexpr bunnies::fpfmt FMT = bunnies::fpfmt_of<DT>;
    using mat_a                  = arch::matrix<FMT, 16, 32, use::A>;
    using mat_b                  = arch::matrix<FMT, 32, 16, use::B>;
    using mat_c                  = arch::matrix<bunnies::fpfmt::e8m23, 16, 16, use::Acc>;
    using acc_t                  = decltype(mat_c::data);
    constexpr int SH = cfg.sh, KH = cfg.kh, NW = cfg.nw, MB = cfg.mb(), NSLOT = cfg.nslot,
                  DG   = cfg.dg;
    constexpr int LIVE = cfg.live(), RG = SH, NKS = cfg.nks, LOADS = cfg.loads(WV);
    constexpr int NB = cfg.pack ? SH : KH;
    // The row of each parity after the completing one sees the blocks already moved up by one.
    constexpr int DONE = (KH - 1) % SH;
    const int lane     = bunnies::lane_id();
    const int C = s.c, K = s.k, RL = s.rl, SW = s.sw;
    // A bare barrier: __syncthreads' fence would wait for every async load in flight.
    auto barrier = [] {
        arch::s_wait_lgkmcnt<0>();
        __builtin_amdgcn_s_barrier();
    };

    // Weights: B[t][n] of k-step ks; with pack, column n is filter n % BW of block n / BW.
    constexpr int BW = cfg.block();
    // Block (i, r0) is k-step WV + NW * i; past the filters, the filter row or rl it stays zero.
    bunnies::reg_tile<mat_b, NKS, NB> b{};
    {
        auto filter_row = [&](int r0, int n) {
            const int shifted = cfg.pack && r0 > DONE ? 1 : 0;
            return cfg.pack ? r0 + SH * (n / BW - shifted) : r0;
        };
        auto at = [&](int i, int r0, int row, int n) {
            const int kk = cfg.pack ? n % BW : n;
            return (kk * KH + filter_row(r0, n)) * RL + 32 * (WV + NW * i) + row;
        };
        auto live = [&](int i, int r0, int row, int n) {
            const int kk = cfg.pack ? n % BW : n, r = filter_row(r0, n);
            return kk < K && (!cfg.pack || (n < BW * LIVE && r >= 0 && r < KH)) &&
                   32 * (WV + NW * i) + row < RL;
        };
        // rl is even, so a dword is in or out whole.
        bunnies::load_sparse<arch::global_load_b32>(b, w, at, live);
    }
    float* red = reinterpret_cast<float*>(lds + cfg.red_offset());
    // The wave's k-steps WV + NW * i below the reduction's.
    const int live_ks = std::clamp((s.ks - WV + NW - 1) / NW, 0, NKS);
    // The flush: the last FW waves sum the waves' partials of elements e[i] of an output row, FE
    // per lane, with no branch, so that its LDS reads can overlap the MFMAs.
    constexpr int FW = std::min(NW, ceil_div(cfg.qt * 16, WAVE_SIZE));
    constexpr int FE = ceil_div(cfg.qt * 16, FW * WAVE_SIZE);
    int e[FE], red_at[FE];
    static_for<FE>([&]<int i>() {
        e[i]         = (i * FW + WV - (NW - FW)) * WAVE_SIZE + lane;
        const int qi = e[i] / K, k = e[i] - qi * K;
        const int kc = cfg.pack ? BW * (LIVE - 1) : 0;
        // Past the strip's elements the read stays in the buffer and the store out of y's range.
        red_at[i] =
            qi < cfg.qt ? ((qi / 16 * WAVE_SIZE) + (qi % 16 / 4) * 16 + k + kc) * 4 + qi % 4 : 0;
    });

    const int units = s.n * s.bands * s.strips;
    // Each XCD takes a contiguous run of units, so that neighbouring strips share its L2.
    const int xcd = blockIdx.x % persistent::NUM_XCD;
    const int nl  = (gridDim.x - xcd + persistent::NUM_XCD - 1) / persistent::NUM_XCD;
    const int end = static_cast<int>(static_cast<int64_t>(xcd + 1) * units / persistent::NUM_XCD);
    // The units, for a wave of LK k-steps below the reduction's: one copy of the loop for each
    // count, so that a row's reads and MFMAs carry no branch on it.
    auto run_units = [&]<int LK>() {
        for(int unit = static_cast<int>(static_cast<int64_t>(xcd) * units / persistent::NUM_XCD) +
                       blockIdx.x / persistent::NUM_XCD;
            unit < end;
            unit += nl)
        {
            const int strip = unit % s.strips;
            const int nb    = unit / s.strips;
            const int band = nb % s.bands, img = nb / s.bands;
            const int p_beg  = band_start(band, s.p, s.bands);
            const int np     = band_start(band + 1, s.p, s.bands) - p_beg;
            const int q0     = strip * s.qs;
            const int qn     = std::min(s.qs, s.q - q0);
            const int xb     = (q0 * SW - s.pw) * C * 2;
            const int origin = xb >= 0 ? (xb & ~15) : -((-xb + 15) & ~15);
            const int delta  = xb - origin;
            const int hs     = p_beg * SH - s.ph;
            const int nr     = (np - 1) * SH + KH;
            const int ng     = ceil_div(nr, RG);

            auto issue = [&](int u) {
                char* base    = lds + (u % NSLOT) * cfg.slot_bytes();
                const int h   = hs + u;
                const bool in = h >= 0 && h < s.h;
                const auto rs = arch::make_buffer(
                    x + (static_cast<int64_t>(img) * s.h + (in ? h : 0)) * s.w * C,
                    in ? static_cast<int64_t>(s.w) * C : 0);
                static_for<LOADS>([&]<int i>() {
                    constexpr int gi = WV + NW * i;
                    const int at     = gi * 1024 + lane * 16;
                    arch::template buffer_load_async_lds<16>::load(
                        rs,
                        base + gi * 1024,
                        at < delta + s.span ? static_cast<uint32_t>(origin + at) : OOB,
                        0);
                });
            };
            auto issue_group = [&](int g) {
                static_for<RG>([&]<int c>() {
                    if(g * RG + c < nr)
                        issue(g * RG + c);
                });
            };
            // Rows issued after group g's: through group g + DG - 1, issued before g's wait. An
            // explicit vmcnt: the compiler lowers an async-mark wait after conditional loads to
            // vmcnt(0), which drains the prefetch.
            auto wait_group = [&](int g) {
                const int after = std::max(0, std::min(nr, (g + DG) * RG) - (g + 1) * RG);
                bunnies::static_unroll<(DG - 1) * RG + 1>([&](auto af) {
                    if(after == af)
                        arch::template s_wait_vmcnt<af * LOADS>();
                });
            };

            for(int g = 0; g < DG && g < ng; ++g)
                issue_group(g);

            bunnies::reg_tile<mat_c, MB, 1> acc[LIVE]{};

            // Output row pd's sum over the waves, if pd is a row of the band.
            auto flush = [&](int pd) {
                if constexpr(WV >= NW - FW)
                {
                    const auto yr = arch::make_buffer(
                        y + ((static_cast<int64_t>(img) * s.p + p_beg + pd) * s.q + q0) * K,
                        pd >= 0 ? qn * K : 0);
                    static_for<FE>([&]<int i>() {
                        const float* rb = red + (pd & 1) * (NW * MB * 256) + red_at[i];
                        float sum       = 0;
                        static_for<NW>([&]<int ww>() { sum += rb[ww * MB * 256]; });
                        T v = static_cast<T>(sum);
                        arch::template buffer_store<2>::store(yr, &v, e[i] * 2, 0);
                    });
                }
            };

            int done = -1;
            for(int g = 0; g < ng; ++g)
            {
                wait_group(g);
                barrier();
                if(g + DG < ng)
                    issue_group(g + DG);
                const int flushed = done;
                done              = -1;
                static_for<RG>([&]<int CC>() {
                    const int u = g * RG + CC;
                    if(u >= nr)
                        return;
                    const T* sb =
                        reinterpret_cast<const T*>(lds + (u % NSLOT) * cfg.slot_bytes() + delta);
                    // Row m of M block mm is output pixel 16 mm + m, SW pixels on from the last; a
                    // pixel of C % 8 != 0 leaves the reads 8- or 4-byte aligned. Rows past the
                    // strip read its last pixel, whose results are discarded, and stay inside the
                    // slot. The wave's first L k-steps, those below the reduction's: the reads of
                    // the others would leave the slot.
                    auto row = [&]<int L>() {
                        bunnies::reg_tile<mat_a, MB, L> av;
                        bunnies::load_tile<arch::template ds_load<A>>(
                            av, sb, [&](int mm, int i, int row, int col) {
                            return std::min(mm * 16 + row, s.qs - 1) * SW * C + 32 * (WV + NW * i) +
                                   col;
                        });
                        static_for<L>([&]<int i>() {
                            // Past the filter row's reduction the operand reads the next pixels:
                            // zero them, by dwords, as rl is even.
                            const int valid = RL - (32 * (WV + NW * i) + 8 * (lane / 16));
                            static_for<MB>([&]<int mm>() {
                                auto& a = av.block(mm, i).data;
                                auto dw = __builtin_bit_cast(bunnies::int32x4, a);
#pragma unroll
                                for(int d = 0; d < 4; ++d)
                                    dw[d] = 2 * d < valid ? dw[d] : 0;
                                a = __builtin_bit_cast(std::remove_reference_t<decltype(a)>, dw);
                            });
                        });
                        if constexpr(cfg.pack)
                        {
                            auto bs = b.template sub<L, 1>(0, CC % SH);
                            // free: sched_group_barrier (bunnies.hpp) costs an extra s_nop per
                            // k-step group here.
                            bunnies::mma<bunnies::walk_order::free>(acc[0], av, bs, acc[0]);
                        }
                        else
                        {
                            static_for<KH>([&]<int r>() {
                                if constexpr(((CC - r) % SH + SH) % SH == 0)
                                {
                                    constexpr int j =
                                        floor_div(CC - r, SH) - ceil_div(CC - KH + 1, SH);
                                    const int pl = g + floor_div(CC - r, SH);
                                    if(pl >= 0 && pl < np)
                                    {
                                        auto bs = b.template sub<L, 1>(0, r);
                                        bunnies::mma<bunnies::walk_order::free>(
                                            acc[j], av, bs, acc[j]);
                                    }
                                }
                            });
                        }
                    };
                    if constexpr(LK > 0)
                        row.template operator()<LK>();
                    if constexpr(CC == DONE)
                    {
                        const int pd = g + (CC - KH + 1) / SH;
                        if(pd >= 0 && pd < np)
                        {
                            // Each lane's four sums in a row, as the flush reads them.
                            bunnies::store_tile<arch::ds_store_b128>(
                                acc[0],
                                red + (pd % 2) * (NW * MB * 256),
                                [&](int mm, int, int row, int col) {
                                return ((WV * MB + mm) * WAVE_SIZE + row / 4 * 16 + col) * 4;
                            });
                            done = pd;
                        }
                        if constexpr(cfg.pack)
                        {
                            // Columns move up one block; the completed row's leave the end.
                            static_for<MB>([&]<int mm>() {
                                auto shift = [&](float v) {
                                    return __builtin_bit_cast(
                                        float,
                                        __builtin_amdgcn_update_dpp(0,
                                                                    __builtin_bit_cast(int, v),
                                                                    0x110 | BW,
                                                                    0xf,
                                                                    0xf,
                                                                    true));
                                };
                                // Shifting the vector's elements in place miscompiles; rebuild it.
                                const acc_t a4 = acc[0].block(mm, 0).data;
                                acc[0].block(mm, 0).data =
                                    acc_t{shift(a4[0]), shift(a4[1]), shift(a4[2]), shift(a4[3])};
                            });
                        }
                        else
                        {
                            static_for<LIVE - 1>([&]<int jj>() { acc[jj] = acc[jj + 1]; });
                            acc[LIVE - 1] = {};
                        }
                    }
                });
                flush(flushed);
            }
            barrier();
            flush(done);
            // The next unit's first loads reuse the slots.
            barrier();
        }
    };
    bunnies::static_unroll<NKS + 1>([&](auto l) {
        if(live_ks == l)
            run_units.template operator()<l>();
    });
}

template <Config cfg, DataType DT, int A>
__global__
__launch_bounds__(cfg.threads()) void conv2d_lowk_fprop_cdna4(const ToType<DT>* __restrict__ x,
                                                              const ToType<DT>* __restrict__ w,
                                                              ToType<DT>* __restrict__ y,
                                                              FpropPars s)
{
    static_assert(cfg.lds_bytes() <= bunnies::arch_cdna4::lds_bytes);
    __shared__ __attribute__((aligned(1024))) char lds[cfg.lds_bytes()];
    const int wave = bunnies::wave_id();
    bunnies::static_unroll<cfg.nw>([&](auto wv) {
        if(wave == wv)
            run_wave<cfg, DT, A, wv>(lds, x, w, y, s);
    });
}

template <class F>
void dispatch_align(int a, F&& f)
{
    if(a == 16)
        f.template operator()<16>();
    else if(a == 8)
        f.template operator()<8>();
    else
        f.template operator()<4>();
}

template <Config cfg>
void launch_impl(const LaunchParams& lp,
                 const Device& /*dev*/,
                 const ConvParams& par,
                 const void* in,
                 const void* wei,
                 void* out,
                 void* /*workspace*/,
                 hipStream_t stream)
{
    const FpropPars s = fprop_pars(cfg, par, static_cast<int>(lp.grid.x));
    dispatch_half_type(par.input_type, [&]<DataType DT>() {
        using T = ToType<DT>;
        dispatch_align(read_align(par, s.qs), [&]<int A>() {
            conv2d_lowk_fprop_cdna4<cfg, DT, A><<<lp.grid, lp.block_size, 0, stream>>>(
                static_cast<const T*>(in), static_cast<const T*>(wei), static_cast<T*>(out), s);
        });
    });
}

// The kernel launch_impl<cfg> launches on `par`.
template <Config cfg>
KernelHandles kernel_handles(const Device&, const ConvParams& par)
{
    KernelHandles handles;
    dispatch_half_type(par.input_type, [&]<DataType DT>() {
        dispatch_align(read_align(par, std::max(strip_outputs(cfg, par), 1)), [&]<int A>() {
            handles.main = kernel_handle(conv2d_lowk_fprop_cdna4<cfg, DT, A>);
        });
    });
    return handles;
}

// Leaf kernel, one instance per Config.
class LowkFprop_ConvKernel : public DirectConvKernel
{
public:
    constexpr LowkFprop_ConvKernel(const Config& cfg, LaunchFn launch_fn)
        : DirectConvKernel(launch_fn)
        , cfg_(cfg)
    {
    }

    static constexpr std::string_view FAMILY = "lowk_fprop";

    std::string_view name() const override { return FAMILY; }

    KVDescriptor config_descriptor() const override { return ConfigMatcher(cfg_); }

    // 3 × 3 and 5 × 5 fprop at stride 1 or 2 to 16 or fewer filters from an even channel count of
    // 16 or more, fp16 and bf16. The configurations' k-steps (is_valid_config) cap C at 426 at
    // 3 × 3 and 153 at 5 × 5.
    bool is_applicable(const Device& /*dev*/, const ConvParams& par) const override
    {
        if(par.direction != Direction::Fprop || par.dims != 2)
            return false;
        if(par.input_type != DataType::fp16 && par.input_type != DataType::bf16)
            return false;
        if(par.weight_type != par.input_type || par.output_type != par.input_type)
            return false;
        if(par.order != TensorOrder::NHWC || par.groups != 1)
            return false;
        // An x pixel starts on a whole dword, which the async loads' offsets need.
        if(par.c % 2 != 0 || par.c < 16 || par.k > 16)
            return false;
        if(par.kh != par.kw || par.stride_h != par.stride_w || par.stride_h < 1 || par.stride_h > 2)
            return false;
        if(par.pad_h < 0 || par.pad_w < 0 || par.pad_h >= par.kh || par.pad_w >= par.kw)
            return false;
        return par.dilation_h == 1 && par.dilation_w == 1;
    }

    bool is_valid_config(const Device& /*dev*/, const ConvParams& par) const override
    {
        return lowk_fprop::is_valid_config(par, cfg_);
    }

    size_t get_workspace_size(const Device& /*dev*/, const ConvParams& /*par*/) const override
    {
        return 0;
    }

    LaunchParams get_launch_params(const Device& dev, const ConvParams& par) const override
    {
        return lowk_fprop::get_launch_params(cfg_, resident(dev, par));
    }

    LaunchCost get_launch_cost(const Device& dev, const ConvParams& par) const override
    {
        return lowk_fprop::launch_cost(
            cfg_, par, dev.cu_count, resources_of(launched_kernels(dev, par).main));
    }

    // An accumulator chains a wave's k-steps of every filter row; the waves' sums add after.
    ReductionShape get_reduction_shape(const Device& /*dev*/, const ConvParams& par) const override
    {
        return {.instruction_k = 32,
                .chain =
                    static_cast<size_t>(ceil_div(ceil_div(par.kw * par.c, 32), cfg_.nw)) * par.kh,
                .partials = static_cast<size_t>(cfg_.nw - 1)};
    }

private:
    int resident(const Device& dev, const ConvParams& par) const
    {
        return groups_per_cu(cfg_, resources_of(launched_kernels(dev, par).main)) * dev.cu_count;
    }

    const Config& cfg_;
};

} // namespace hipconv::cdna4::lowk_fprop
