#pragma once

// Conv2d wgrad from 32 or fewer filters on CDNA 4, stride 1.
//
// dW is a GEMM: M is (ky, kx, k), N the input channels c, the reduction the pixels. A unit of work
// is a band of x rows of one image and a segment of 32 x pixels; a group of nw waves takes one
// unit and cw() channels, each wave nb N blocks and every tap. The group streams the band's x
// rows and the dy rows they meet through its own LDS ring, row by row, and keeps the last kh
// x rows' B operands in VGPRs, so each operand is read from LDS once. Each unit writes an fp32
// partial of dW to the workspace, which a second kernel adds in unit order.
// docs/algorithms/direct/lowk-wgrad-cdna4.md describes the design.

#include "bunnies.hpp"
#include "bunnies_cdna4.hpp"
#include "config.h"
#include "config_desc.h"
#include "config_table.h"
#include "direct_conv_kernel.h"
#include "hip_util.h"
#include "input_type_dispatch.h"
#include "launch_params.h"
#include "layer_work.h"
#include "mathutil.h"
#include "mfma_flops.h"
#include "resident_waves.h"
#include "types.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace hipconv::cdna4::lowk_wgrad
{
using namespace hipconv;

// Buffer offsets and the out-of-range sentinel are 32-bit.
constexpr int64_t MAX_BYTES = 0x7fffff00;
constexpr uint32_t OOB      = 0x80000000u;
constexpr int SUM_BLOCK     = 256;
// The workgroups of consecutive ids land on the XCDs in turn.
constexpr int XCDS = 8;

struct WgradPars
{
    int n, h, w, c, p, q, pad_h, pad_w;
    // A unit walks `band` x rows of ipu images in turn and one segment; channel groups vary
    // fastest.
    int band, nband, nseg, ncb, ipu, units;
};

template <Config cfg, typename T>
__global__ __launch_bounds__(cfg.threads()) void conv2d_lowk_wgrad_cdna4(const T* __restrict__ x,
                                                                         const T* __restrict__ dy,
                                                                         float* __restrict__ part,
                                                                         WgradPars s)
{
    using arch = bunnies::arch_cdna4;
    using bunnies::use;
    constexpr bunnies::fpfmt FMT =
        std::is_same_v<T, bf16_t> ? bunnies::fpfmt::e8m7 : bunnies::fpfmt::e5m10;
    using mat_a      = arch::matrix<FMT, 16, 32, use::A>;
    using mat_b      = arch::matrix<FMT, 32, 16, use::B>;
    using mat_c      = arch::matrix<bunnies::fpfmt::e8m23, 16, 16, use::Acc>;
    constexpr int KH = cfg.kh, K = cfg.k, NB = cfg.nb, NW = cfg.nw, NP = cfg.np, XDG = cfg.xdg;
    constexpr int MBK = cfg.mbk(), CW = cfg.cw(), WCW = cfg.wcw();
    constexpr int LX = cfg.lx(), LD = cfg.ld(), XP = cfg.x_pitch(), DP = cfg.dy_pitch();
    static_assert(cfg.lds_bytes() <= arch::lds_bytes);
    static_assert(XDG >= 2 && K % 8 == 0);

    __shared__ __attribute__((aligned(16))) char xs_all[NP][XDG][cfg.x_row_bytes()];
    __shared__ __attribute__((aligned(16))) char ds_all[NP][XDG][cfg.dy_row_bytes()];
    // Each wave's step count, by which the waves of a group hand each other their rows.
    __shared__ int done[NP][NW];
    const int lane = bunnies::lane_id();
    const int wid  = bunnies::wave_id();
    const int wave = wid % NW, grp = wid / NW;
    char(*xs)[cfg.x_row_bytes()]  = xs_all[grp];
    char(*ds)[cfg.dy_row_bytes()] = ds_all[grp];
    using lds_flag                = volatile __attribute__((address_space(3))) int;
    lds_flag* const flags         = (lds_flag*)done[grp];
    if(lane == 0)
        flags[wave] = 0;
    __syncthreads();

    // Adjacent channel groups of a unit run on one XCD, so that its L2 holds the x lines they
    // share. The grid is a multiple of XCDS.
    const int per = gridDim.x / XCDS, vb = blockIdx.x % XCDS * per + blockIdx.x / XCDS;
    const int gi = vb * NP + grp, cb = gi % s.ncb, unit = gi / s.ncb;
    if(unit >= s.units)
        return;
    const int seg = unit % s.nseg, band = unit / s.nseg % s.nband;
    const int n0 = unit / s.nseg / s.nband * s.ipu, nimg = std::min(s.n - n0, s.ipu);
    const int c0 = cb * CW, cw0 = c0 + wave * WCW, x0 = seg * SEG_PX;
    const int q0 = x0 - (KH - 1) + s.pad_w;
    const int y0 = band * s.band, y1 = std::min(s.h, y0 + s.band);
    // The lane's chunks of an x row (pixel x0 + px, channels c0 + 8 j) and of a dy row.
    uint32_t xo[LX], dof[LD];
#pragma unroll
    for(int t = 0; t < LX; ++t)
    {
        const int L = (t * NW + wave) * WAVE_SIZE + lane, px = L / XP;
        const int j = (L % XP - cfg.x_rot(px) + XP) % XP, xx = x0 + px, c = c0 + 8 * j;
        xo[t] = L < cfg.x_chunks() && xx < s.w && c < s.c
                    ? static_cast<uint32_t>((xx * s.c + c) * 2)
                    : OOB;
    }
#pragma unroll
    for(int t = 0; t < LD; ++t)
    {
        const int L = (t * NW + wave) * WAVE_SIZE + lane, qq = q0 + L / DP, j = L % DP;
        dof[t] = L < cfg.dy_chunks() && j < K / 8 && qq >= 0 && qq < s.q
                     ? static_cast<uint32_t>((qq * K + 8 * j) * 2)
                     : OOB;
    }
    const auto none      = arch::make_buffer(x, 0);
    const uint32_t x_row = s.w * s.c * 2, dy_row = s.q * K * 2;
    // A band of an image takes nst steps (below). Its step i loads x row y0 + i and dy row
    // y0 + i - (KH - 1) + pad_h; rows outside read zeros, so their taps add nothing.
    const int nst = y1 - y0 + KH - 1;
    // Loads come in step order: ln is the image of the next and li its step within the band.
    int ln = n0, li = 0;
    auto x_img  = arch::make_buffer(x + static_cast<int64_t>(n0) * s.h * s.w * s.c,
                                   static_cast<int64_t>(s.h) * s.w * s.c);
    auto dy_img = arch::make_buffer(dy + static_cast<int64_t>(n0) * s.p * s.q * K,
                                    static_cast<int64_t>(s.p) * s.q * K);
    auto load   = [&](int st) {
        const int y = y0 + li, p = y - (KH - 1) + s.pad_h, slot = st % XDG;
        const bool xok = y < y1, dok = p >= 0 && p < s.p;
#pragma unroll
        for(int t = 0; t < LX; ++t)
            arch::template buffer_load_async_lds<16>::load(
                xok ? x_img : none, &xs[slot][(t * NW + wave) * 1024], xo[t], xok ? y * x_row : 0);
#pragma unroll
        for(int t = 0; t < LD; ++t)
            arch::template buffer_load_async_lds<16>::load(dok ? dy_img : none,
                                                           &ds[slot][(t * NW + wave) * 1024],
                                                           dof[t],
                                                           dok ? p * dy_row : 0);
        arch::async_mark();
        if(++li == nst && ++ln < n0 + nimg)
        {
            li     = 0;
            x_img  = arch::make_buffer(x + static_cast<int64_t>(ln) * s.h * s.w * s.c,
                                      static_cast<int64_t>(s.h) * s.w * s.c);
            dy_img = arch::make_buffer(dy + static_cast<int64_t>(ln) * s.p * s.q * K,
                                       static_cast<int64_t>(s.p) * s.q * K);
        }
    };

    // The offsets of the lane's two transposed reads of an operand, at the tap and channel of
    // their first items and at pixel pi + 16 h of its read h: the reduction index is a pixel in any
    // order A and B share, and in this one a half-wave's eight pixels are consecutive, which the x
    // rotation and the dy pitch keep on distinct banks. Computed once, as the taps divide by K.
    const int pi   = lane / 4 % 4 + 4 * (lane / 16);
    using tr       = arch::ds_read_b64_tr_b16;
    const auto ca0 = mat_a::map(tr::map(lane, 0, 16)), ca1 = mat_a::map(tr::map(lane, 4, 16));
    const auto cb0 = mat_b::map(tr::map(lane, 0, 16)), cb1 = mat_b::map(tr::map(lane, 4, 16));
    int aoff[2][MBK], bo[2][NB];
#pragma unroll
    for(int h = 0; h < 2; ++h)
    {
        const auto ca = h ? ca1 : ca0, cb = h ? cb1 : cb0;
#pragma unroll
        for(int mb = 0; mb < MBK; ++mb)
        {
            const int r = mb * 16 + ca[0], kx = std::min(r / K, KH - 1), k = r / K < KH ? r % K : 0;
            aoff[h][mb] = (pi + 16 * h + KH - 1 - kx) * DP * 16 + k * 2;
        }
#pragma unroll
        for(int nb = 0; nb < NB; ++nb)
        {
            const int c = wave * WCW + nb * 16 + cb[1];
            bo[h][nb]   = (pi + 16 * h) * XP * 16 + (c / 8 + cfg.x_rot(pi)) % XP * 16 + c % 8 * 2;
        }
    }

    bunnies::reg_tile<mat_c, KH * MBK, NB> acc;
    bunnies::zero_tile(acc);
    // The B operands of the last KH x rows; rows before the band are zero.
    bunnies::reg_tile<mat_b, KH, NB> bx;
    bunnies::zero_tile(bx);

    // Step i of a band meets dy row y0 + i - (KH - 1) + pad_h with x rows y0 + i - (KH - 1) to
    // y0 + i, at filter rows 0 to KH - 1: KH - 1 steps past the band's last row, whose zero x
    // rows also clear the registers for the next image.
    const int total = nimg * nst;
#pragma unroll
    for(int d = 0; d < XDG - 1; ++d)
        if(d < total)
            load(d);
    for(int st0 = 0; st0 < total; st0 += KH)
        bunnies::static_unroll<KH>([&](auto U) {
            const int st = st0 + U;
            if(st >= total)
                return;
            // Rows loaded after this one so far: min(XDG - 2, total - 1 - st).
            const int after = std::min(XDG - 2, total - 1 - st);
            bunnies::static_unroll<XDG - 1>([&](auto A) {
                if(after == A)
                    arch::template s_wait_asyncmark<A>();
            });
            // The group's waves wait for each other's loads of the row, by LDS flags in
            // place of a workgroup barrier, so that the groups run apart.
            if constexpr(NW > 1)
            {
                // This wave's reads of the slot the other wave loads next are done.
                arch::template s_wait_lgkmcnt<0>();
                asm volatile("" ::: "memory");
                if(lane == 0)
                    flags[wave] = st + 1;
#pragma unroll
                for(int w = 0; w < NW; ++w)
                    if(w != wave)
                        while(__builtin_amdgcn_readfirstlane(flags[w]) <= st)
                            __builtin_amdgcn_s_sleep(0);
                asm volatile("" ::: "memory");
            }
            if(st + XDG - 1 < total)
                load(st + XDG - 1);
            const int slot = st % XDG;
            // B row x pixel, column channel; A row tap (kx, k), column dy pixel.
            auto bu = bx.template sub<1, NB>(U, 0);
            bunnies::load_tile<arch::ds_read_b64_tr_b16>(
                bu, xs[slot], [&](int, int nb, int px, int) {
                return px == cb0[0] ? bo[0][nb] : bo[1][nb];
            });
#pragma unroll
            for(int mb = 0; mb < MBK; ++mb)
            {
                bunnies::reg_tile<mat_a, 1, 1> a;
                bunnies::load_tile<arch::ds_read_b64_tr_b16>(
                    a, ds[slot], [&](int, int, int, int px) {
                    return px == ca0[1] ? aoff[0][mb] : aoff[1][mb];
                });
#pragma unroll
                for(int ky = 0; ky < KH; ++ky)
#pragma unroll
                    for(int nb = 0; nb < NB; ++nb)
                    {
                        mat_c& c = acc.block(ky * MBK + mb, nb);
                        arch::template mma<>::wmma(
                            c, a.block(0, 0), bx.block((U + 1 + ky) % KH, nb), c);
                    }
            }
        });

    // The unit's partial, dW's layout (k, ky, kx, c); M rows past the KH x K taps are padding.
    float* const pu = part + static_cast<int64_t>(unit) * K * KH * KH * s.c;
    // Row block ky * MBK + mb holds taps (k, ky, kx) of rows mb * 16 + m = kx * K + k.
    bunnies::global_store_checked<4>(pu, acc, [&](int mbk, int nb, int m, int n) {
        const int ky = mbk / MBK, row = mbk % MBK * 16 + m;
        return static_cast<int64_t>((row % K * KH + ky) * KH + row / K) * s.c + cw0 + nb * 16 + n;
    }, [&](int mbk, int nb, int m, int n) {
        return (mbk % MBK * 16 + m) / K < KH && cw0 + nb * 16 + n < s.c;
    });
}

// dW from the units' fp32 partials, added in unit order.
template <typename T>
__global__ __launch_bounds__(SUM_BLOCK) void sum_lowk_wgrad_cdna4(const float* __restrict__ part,
                                                                  T* __restrict__ dw,
                                                                  int64_t elems,
                                                                  int count)
{
    const int64_t i = blockIdx.x * static_cast<int64_t>(SUM_BLOCK) + threadIdx.x;
    if(i >= elems)
        return;
    // Loads in batches, so that their latencies overlap; a unit past count adds zero.
    constexpr int BATCH = 8;
    float sum           = 0;
    for(int u0 = 0; u0 < count; u0 += BATCH)
    {
        float v[BATCH];
#pragma unroll
        for(int u = 0; u < BATCH; ++u)
            v[u] = u0 + u < count ? part[(u0 + u) * elems + i] : 0.0f;
#pragma unroll
        for(int u = 0; u < BATCH; ++u)
            sum += v[u];
    }
    dw[i] = static_cast<T>(sum);
}

// The workgroups a CU holds, by the kernel's compiled registers and LDS where the resource table
// knows them, and otherwise by its LDS alone.
inline int groups_per_cu(const Config& cfg, const KernelResources* resources)
{
    const std::uint32_t waves = compiled_waves_per_simd(resources, cfg.threads());
    if(waves == 0)
        return std::max(1, static_cast<int>(bunnies::arch_cdna4::lds_bytes / cfg.lds_bytes()));
    return std::max(1, static_cast<int>(waves) * 4 / cfg.waves());
}

// Units that give the grid about two workgroups per one the CUs hold: with fewer channel groups
// than that, bands of x rows, each at least 16 rows; with more, several images a unit, so that
// the partials, one dW each, stay few. The images a unit then double while the partials outweigh
// x and dy, so a unit can take a band of each of several images.
inline WgradPars wgrad_pars(const Config& cfg, const ConvParams& par, int resident)
{
    WgradPars s{par.n, par.h, par.w, par.c, par.p, par.q, par.pad_h, par.pad_w};
    s.nseg               = ceil_div(par.w, SEG_PX);
    s.ncb                = ceil_div(par.c, cfg.cw());
    const int64_t base   = static_cast<int64_t>(par.n) * s.nseg * s.ncb;
    const int64_t target = 2 * static_cast<int64_t>(resident) * cfg.np;
    const int64_t want   = ceil_div<int64_t>(target, base);
    const int bands      = static_cast<int>(std::clamp<int64_t>(want, 1, std::max(1, par.h / 16)));
    s.band               = ceil_div(par.h, bands);
    s.nband              = ceil_div(par.h, s.band);
    // A unit's steps over its images stay an int.
    const int64_t most = std::min<int64_t>(par.n, INT32_MAX / (s.band + cfg.kh - 1));
    s.ipu              = static_cast<int>(std::clamp<int64_t>(base / target, 1, most));
    // More images a unit while the partials, written and read once, outweigh x and dy and the
    // units' groups still fill one round of the grid.
    const double io =
        2.0 * par.n *
        (static_cast<double>(par.h) * par.w * par.c + static_cast<double>(par.p) * par.q * par.k);
    auto units_at = [&](int64_t ipu) { return ceil_div<int64_t>(par.n, ipu) * s.nband * s.nseg; };
    while(2 * s.ipu <= most && 8.0 * units_at(s.ipu) * par.k * par.kh * par.kw * par.c > io &&
          units_at(2 * s.ipu) * s.ncb >= static_cast<int64_t>(resident) * cfg.np)
        s.ipu *= 2;
    // The units' channel groups number below 2 × target plus one image's, so the units fit an int.
    s.units = static_cast<int>(std::min<int64_t>(
        static_cast<int64_t>(ceil_div(par.n, s.ipu)) * s.nband * s.nseg, INT32_MAX));
    return s;
}

inline int64_t dw_elems(const ConvParams& par)
{
    return static_cast<int64_t>(par.k) * par.kh * par.kw * par.c;
}

inline uint32_t sum_grid(const ConvParams& par)
{
    return static_cast<uint32_t>(ceil_div<int64_t>(dw_elems(par), SUM_BLOCK));
}

// Workgroups for the units' channel groups, rounded up to whole rounds of the XCDs.
inline uint32_t workgroups(const Config& cfg, const WgradPars& s)
{
    const int64_t wgs = ceil_div<int64_t>(static_cast<int64_t>(s.units) * s.ncb, cfg.np);
    return static_cast<uint32_t>(ceil_div<int64_t>(wgs, XCDS) * XCDS);
}

inline LaunchParams get_launch_params(const Config& cfg, const ConvParams& par, int resident)
{
    LaunchParams lp;
    lp.grid       = dim3(workgroups(cfg, wgrad_pars(cfg, par, resident)));
    lp.block_size = dim3(cfg.threads());
    return lp;
}

inline size_t get_workspace_size(const Config& cfg, const ConvParams& par, int resident)
{
    return static_cast<size_t>(wgrad_pars(cfg, par, resident).units) * dw_elems(par) *
           sizeof(float);
}

// An image of x and of dy is a buffer with 32-bit offsets.
inline bool is_valid_config(const ConvParams& par, const Config& cfg)
{
    if(par.kh != cfg.kh || par.k != cfg.k)
        return false;
    if(static_cast<int64_t>(par.h) * par.w * par.c * 2 > MAX_BYTES)
        return false;
    if(static_cast<int64_t>(par.p) * par.q * par.k * 2 > MAX_BYTES)
        return false;
    // HIP rejects a grid of 2^32 work items or more.
    return ceil_div<int64_t>(dw_elems(par), SUM_BLOCK) * SUM_BLOCK <= UINT32_MAX;
}

// The conv pass and the sum of the units' partials. Each group reads its channels of the band's x
// rows and every dy row they meet, and runs a step per x row and kh - 1 more.
inline LaunchCost launch_cost(const Config& cfg,
                              const ConvParams& par,
                              int cu_count,
                              const KernelResources* conv_resources,
                              const KernelResources* sum_resources)
{
    const int resident    = groups_per_cu(cfg, conv_resources) * cu_count;
    const WgradPars s     = wgrad_pars(cfg, par, resident);
    const LaunchParams lp = get_launch_params(cfg, par, resident);
    const int64_t groups  = static_cast<int64_t>(s.units) * s.ncb;
    // Every image's band of every segment's channel group takes its rows and kh - 1 steps more.
    const double steps =
        static_cast<double>(par.n) * s.nseg * s.ncb * (par.h + s.nband * (cfg.kh - 1));
    const double esize    = sizeof_data_type(par.input_type);
    const double x_bytes  = static_cast<double>(par.n) * par.h * par.w * par.c * esize;
    const double dy_bytes = steps * cfg.dpx() * par.k * esize;
    const double mfmas    = steps * cfg.nw * cfg.mb() * cfg.nb;
    PassCost conv         = conv_pass(lp, conv_resources, cu_count);
    // A workgroup runs np groups at once, so it is the task.
    conv.tasks         = static_cast<std::uint64_t>(ceil_div<int64_t>(groups, cfg.np));
    conv.matrix_flops  = mfmas * MFMA_16X16X32.flops;
    conv.matrix_cycles = mfmas * MFMA_16X16X32.cycles;
    conv.bytes_read    = x_bytes + dy_bytes;
    conv.bytes_written = static_cast<double>(s.units) * dw_elems(par) * sizeof(float);
    LaunchCost cost;
    cost.add(conv);
    const std::uint32_t grid = sum_grid(par);
    cost.add({.kind           = "reduce",
              .grid           = grid,
              .block          = SUM_BLOCK,
              .tasks          = grid,
              .waves_per_simd = resident_waves_per_simd(
                  compiled_waves_per_simd(sum_resources, SUM_BLOCK), grid, SUM_BLOCK, cu_count),
              .other_flops   = static_cast<double>(s.units) * dw_elems(par),
              .bytes_read    = conv.bytes_written,
              .bytes_written = result_bytes(par)});
    return cost;
}

// The x and dy type, and dW's: fp32 or the input type.
template <class F>
void dispatch_types(const ConvParams& par, F&& f)
{
    dispatch_half_type(par.input_type, [&]<DataType DT>() {
        if(par.weight_grad_type == DataType::fp32)
            f.template operator()<DT, DataType::fp32>();
        else
            f.template operator()<DT, DT>();
    });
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
    if(workspace == nullptr)
        throw HipError(hipErrorInvalidValue, "lowk_wgrad's partials need a workspace");
    dispatch_types(par, [&]<DataType DT, DataType DW>() {
        using T            = ToType<DT>;
        auto* const part   = static_cast<float*>(workspace);
        const auto kernel  = conv2d_lowk_wgrad_cdna4<cfg, T>;
        const int resident = groups_per_cu(cfg, resources_of(kernel_handle(kernel))) * dev.cu_count;
        const WgradPars s  = wgrad_pars(cfg, par, resident);
        kernel<<<lp.grid, lp.block_size, 0, stream>>>(
            static_cast<const T*>(in), static_cast<const T*>(wei), part, s);
        sum_lowk_wgrad_cdna4<ToType<DW>><<<sum_grid(par), SUM_BLOCK, 0, stream>>>(
            part, static_cast<ToType<DW>*>(out), dw_elems(par), s.units);
    });
}

// The kernels launch_impl<cfg> launches on `par`.
template <Config cfg>
KernelHandles kernel_handles(const Device&, const ConvParams& par)
{
    KernelHandles handles;
    dispatch_types(par, [&]<DataType DT, DataType DW>() {
        handles.main   = kernel_handle(conv2d_lowk_wgrad_cdna4<cfg, ToType<DT>>);
        handles.reduce = kernel_handle(sum_lowk_wgrad_cdna4<ToType<DW>>);
    });
    return handles;
}

// Leaf kernel, one instance per Config.
class LowkWgrad_ConvKernel : public DirectConvKernel
{
public:
    constexpr LowkWgrad_ConvKernel(const Config& cfg, LaunchFn launch_fn)
        : DirectConvKernel(launch_fn)
        , cfg_(cfg)
    {
    }

    static constexpr std::string_view FAMILY = "lowk_wgrad";

    std::string_view name() const override { return FAMILY; }

    KVDescriptor config_descriptor() const override { return ConfigMatcher(cfg_); }

    // 3 × 3 wgrad at stride 1 from 8, 16, 24 or 32 filters over an even channel count, dW in fp32
    // or the input type.
    bool is_applicable(const Device& /*dev*/, const ConvParams& par) const override
    {
        if(par.direction != Direction::Wgrad)
            return false;
        if(par.input_type != DataType::fp16 && par.input_type != DataType::bf16)
            return false;
        if(par.weight_type != par.input_type || par.output_grad_type() != par.input_type)
            return false;
        if(par.weight_grad_type != DataType::fp32 && par.weight_grad_type != par.input_type)
            return false;
        if(par.order != TensorOrder::NHWC || par.groups != 1)
            return false;
        // An x pixel starts on a whole dword, which the async loads' offsets need.
        if(par.c % 2 != 0 || par.k > 32 || par.k % 8 != 0)
            return false;
        if(par.kh != 3 || par.kw != 3 || par.stride_h != 1 || par.stride_w != 1)
            return false;
        return par.dilation_h == 1 && par.dilation_w == 1;
    }

    bool is_valid_config(const Device& /*dev*/, const ConvParams& par) const override
    {
        return lowk_wgrad::is_valid_config(par, cfg_);
    }

    size_t get_workspace_size(const Device& dev, const ConvParams& par) const override
    {
        return lowk_wgrad::get_workspace_size(cfg_, par, resident(dev, par));
    }

    LaunchParams get_launch_params(const Device& dev, const ConvParams& par) const override
    {
        return lowk_wgrad::get_launch_params(cfg_, par, resident(dev, par));
    }

    LaunchCost get_launch_cost(const Device& dev, const ConvParams& par) const override
    {
        const KernelHandles kernels = launched_kernels(dev, par);
        return lowk_wgrad::launch_cost(
            cfg_, par, dev.cu_count, resources_of(kernels.main), resources_of(kernels.reduce));
    }

    // An accumulator chains an MFMA per step of its unit; the units' partials add after.
    ReductionShape get_reduction_shape(const Device& dev, const ConvParams& par) const override
    {
        const WgradPars s = wgrad_pars(cfg_, par, resident(dev, par));
        return {.instruction_k = 32,
                .chain         = static_cast<size_t>(s.band + cfg_.kh - 1) * s.ipu,
                .partials      = static_cast<size_t>(s.units - 1)};
    }

private:
    int resident(const Device& dev, const ConvParams& par) const
    {
        return groups_per_cu(cfg_, resources_of(launched_kernels(dev, par).main)) * dev.cu_count;
    }

    const Config& cfg_;
};

} // namespace hipconv::cdna4::lowk_wgrad
