#pragma once

// Conv2d wgrad over fewer than 16 input channels (the stem of an image network) on CDNA 4.
//
// An implicit GEMM: M is the filters, N the filter window as columns of kh pixels, each column
// padded to cs halves, and the reduction runs over the output pixels. The accumulators stay
// in VGPRs for the whole kernel. A persistent workgroup walks tiles of tw output pixels of one
// row as two groups of four waves half a step apart, so that one group's MFMAs run while the
// other loads dY and X. Each group's partial dW goes to the workspace, and a second kernel sums
// the partials into dW.

#include "bunnies.hpp"
#include "bunnies_cdna4.hpp"
#include "config.h"
#include "config_desc.h"
#include "config_table.h"
#include "../stem/tile.h"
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
#include <array>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace hipconv::cdna4::stem_wgrad
{
using namespace hipconv;

struct WgradPars
{
    int n, h, w, k, p, q, pad_h, pad_w;
};

// A swapped layer's stride phase, its own kernel argument so that the others' stays as small.
struct PhasePars : WgradPars
{
    // dY's pixel, row and image steps and its end from the base, in elements: the phase reads
    // every s-th pixel of x.
    int gpx, grow;
    int64_t gimg, gend;
};

// dY's steps and end, read only under PHASED; elsewhere they follow from the extents.
inline __device__ int g_px(const WgradPars& s)
{
    return s.k;
}
inline __device__ int g_px(const PhasePars& s)
{
    return s.gpx;
}
inline __device__ int64_t g_row(const WgradPars& s)
{
    return static_cast<int64_t>(s.q) * s.k;
}
inline __device__ int64_t g_row(const PhasePars& s)
{
    return s.grow;
}
inline __device__ int64_t g_img(const WgradPars& s)
{
    return static_cast<int64_t>(s.p) * s.q * s.k;
}
inline __device__ int64_t g_img(const PhasePars& s)
{
    return s.gimg;
}
inline __device__ int64_t g_end(const WgradPars& s)
{
    return g_img(s) * s.n;
}
inline __device__ int64_t g_end(const PhasePars& s)
{
    return s.gend;
}

// A swapped layer's filter taps a, a + s, ... along one dimension read x's pixels r, r + s, ...,
// r = (a - pad) mod s: out of them, the stride-1 wgrad whose filter is those nk taps, flipped,
// at padding pad over dY.
struct WPhase
{
    int out, pad, r, nk;
};

inline WPhase wphase(int in, int filter, int stride, int pad, int a)
{
    const int d = a - pad, r = ((d % stride) + stride) % stride, b = (d - r) / stride;
    const int nk = (filter - a + stride - 1) / stride;
    return {r < in ? (in - r + stride - 1) / stride : 0, nk - 1 + b, r, nk};
}

// Under 16 filters over 16 channels or more, the wgrad with dY as the input and x as the output
// gradient, whose dW is the layer's with k and c exchanged and the filter flipped; at stride 2,
// one per stride phase of the filter, at an even c. Only where direct_flex_wgrad (c and k
// multiples of 8) and direct_wgrad (stride 1, c and k even) do not apply: on their layers it
// ran up to 2x slower, which the performance model, not trained on it, does not foresee.
inline bool swapped(const ConvParams& par)
{
    const bool unit = par.stride_h == 1 && par.stride_w == 1;
    if(par.c % 8 == 0 && par.k % 8 == 0)
        return false;
    // direct_wgrad compiles filters up to 5 x 5.
    if(unit && par.c % 2 == 0 && par.k % 2 == 0 && par.kh <= 5 && par.kw <= 5)
        return false;
    // The filters and strides of the unswapped wgrad.
    if(par.kh != par.kw || (par.kh != 3 && par.kh != 5 && par.kh != 7))
        return false;
    if(par.stride_h != par.stride_w || par.stride_h > 2)
        return false;
    return par.c >= 16 && par.k < 16 && (unit || par.c % 2 == 0);
}

// The smallest compiled filter that holds every phase's taps, or 0.
inline int view_filter(const ConvParams& par)
{
    const int t = std::max((par.kh + par.stride_h - 1) / par.stride_h,
                           (par.kw + par.stride_w - 1) / par.stride_w);
    return t <= 2 ? 2 : t <= 3 ? 3 : t <= 5 ? 5 : t <= 7 ? 7 : 0;
}

inline ConvParams wgrad_view(const ConvParams& par, int ay = 0, int ax = 0)
{
    if(!swapped(par))
        return par;
    const WPhase y = wphase(par.h, par.kh, par.stride_h, par.pad_h, ay);
    const WPhase x = wphase(par.w, par.kw, par.stride_w, par.pad_w, ax);
    ConvParams v   = par;
    v.h            = par.p;
    v.w            = par.q;
    v.p            = y.out;
    v.q            = x.out;
    v.c            = par.k;
    v.k            = par.c;
    v.kh = v.kw = view_filter(par);
    v.pad_h     = y.pad;
    v.pad_w     = x.pad;
    v.stride_h = v.stride_w = 1;
    return v;
}

inline PhasePars wgrad_pars(const ConvParams& par, int ay = 0, int ax = 0)
{
    const ConvParams v = wgrad_view(par, ay, ax);
    PhasePars s{{v.n, v.h, v.w, v.k, v.p, v.q, v.pad_h, v.pad_w}, v.k, v.q * v.k};
    s.gimg = static_cast<int64_t>(v.p) * v.q * v.k;
    s.gend = s.gimg * v.n;
    if(swapped(par))
    {
        const int ry = wphase(par.h, par.kh, par.stride_h, par.pad_h, ay).r;
        const int rx = wphase(par.w, par.kw, par.stride_w, par.pad_w, ax).r;
        s.gpx        = par.stride_w * par.c;
        s.grow       = par.stride_h * par.w * par.c;
        s.gimg       = static_cast<int64_t>(par.h) * par.w * par.c;
        s.gend       = s.gimg * par.n - (static_cast<int64_t>(ry) * par.w + rx) * par.c;
    }
    return s;
}

// A launch's phases, blockIdx.z: each reads dY from its offset and writes its partials to its
// own run of the workspace.
struct Phases
{
    PhasePars s[4];
    int64_t dy_off[4], part_off[4];
};

inline int64_t dw_elems(const ConvParams& par)
{
    return static_cast<int64_t>(par.k) * par.kh * par.kw * par.c;
}

// Whether cfg runs par. The family gate (is_applicable) has already taken the types and layout.
inline bool is_valid_config(const ConvParams& par, const Config& cfg, int cu_count)
{
    if(par.c != cfg.c || par.kh != cfg.kh || par.kw != cfg.kw)
        return false;
    if(par.stride_h != cfg.stride || par.stride_w != cfg.stride)
        return false;
    if(par.k % 8 != 0 && !any_k(cfg))
        return false;
    // grid.y = ceil(K / kch()) must stay within 65,535, which also keeps the int dY offsets
    // below 2^31.
    if(par.k > 65535 * cfg.kch())
        return false;
    // X and dY offsets are ints, and the masked-load sentinel must lie past every dY descriptor.
    // A tile's X offsets reach past its image by its padding, window and overhang, and a step
    // advances by up to one image before it wraps.
    // The bounds divide rather than multiply, so no product of the int fields can overflow.
    const int64_t img_rows = par.h + 2 * static_cast<int64_t>(par.pad_h);
    const int64_t xrow_bytes =
        (par.w + 2 * static_cast<int64_t>(par.pad_w) + cfg.stride * cfg.tw + cfg.kw) * cfg.c * 2;
    const int64_t rows = MAX_X_BYTES / xrow_bytes - cfg.stride - cfg.kh;
    if(rows < img_rows || (static_cast<int64_t>(par.n) + 1) > rows / img_rows)
        return false;
    // The byte offsets into one partial, and into them all, are ints.
    return static_cast<int64_t>(par.q) * par.k <= MAX_X_BYTES / 2 &&
           dw_elems(par) * 4 <= MAX_X_BYTES / (2 * (cu_count + 8));
}

inline int tile_count(const Config& cfg, const ConvParams& par)
{
    return par.n * par.p * ((par.q + cfg.tw - 1) / cfg.tw);
}

// The workgroups of a filter slice that take a fitted time least, in ns: one more saves steps
// of `step` and costs `wg`, its partials and a pass of the second kernel's loop
// (docs/algorithms/details/direct/stem-wgrad-cdna4.md).
inline int workgroups(int tiles, int slices, double step, const ConvParams& par, int cu_count)
{
    const double wg  = 50 + static_cast<double>(dw_elems(par)) * sizeof(float) / 1100;
    const double fit = std::sqrt(step * tiles / (2 * wg));
    const double all = std::max(1, cu_count);
    const double cap = std::max(1, cu_count / slices);
    // Past the CUs' share of one slice the workgroups queue in rounds of the CUs, a part of a
    // round costing a whole one, and a round more saves a sixteenth as much.
    const double rounds = std::clamp(std::round(fit * fit / (16 * cap * cap)), 1.0, all / cap);
    const double best   = fit < cap ? fit : cap * std::floor(rounds);
    return std::clamp(static_cast<int>(std::lround(best)), 1, std::max(1, (tiles + 1) / 2));
}

// The fitted time of a group's step, in ns.
inline double step_ns(const Config& cfg)
{
    return 600 + 25 * (cfg.kt * cfg.tbw() * cfg.tw / 32);
}

inline LaunchParams get_launch_params(const Config& cfg, const Device& dev, const ConvParams& par)
{
    LaunchParams lp;
    const int slices = (par.k + cfg.kch() - 1) / cfg.kch();
    // Each workgroup walks two tiles a step, one per group.
    lp.grid =
        dim3(workgroups(tile_count(cfg, par), slices, step_ns(cfg), par, dev.cu_count), slices);
    lp.block_size = dim3(THREADS);
    return lp;
}

// One partial dW per group of every workgroup column.
inline size_t get_workspace_size(const Config& cfg, const Device& dev, const ConvParams& par)
{
    return static_cast<size_t>(2) * get_launch_params(cfg, dev, par).grid.x *
           static_cast<size_t>(dw_elems(par)) * sizeof(float);
}

// Workgroup sizes of the tail and reduction kernels.
constexpr int TAIL_BLOCK   = 256;
constexpr int REDUCE_BLOCK = 256;

// Whether a launch runs tail_stem_wgrad_cdna4.
inline bool runs_tail(const ConvParams& par)
{
    return par.k % 2 == 1;
}

// Workgroups of the tail, a thread per filter element.
inline unsigned tail_grid(const Config& cfg)
{
    return (cfg.kh * cfg.kw * cfg.c + TAIL_BLOCK - 1) / TAIL_BLOCK;
}

// Workgroups of the reduction, a thread per dW element.
inline unsigned reduce_grid(const ConvParams& par)
{
    return static_cast<unsigned>((dw_elems(par) + REDUCE_BLOCK - 1) / REDUCE_BLOCK);
}

// The rows of X inside the windows of `rows` rows that start at rows i × h + top, summed over
// the n images i. X holds the images end to end, h rows each.
inline double rows_in_x(int64_t top, int rows, int n, int h)
{
    const int64_t total = static_cast<int64_t>(n) * h;
    // Images [lo, hi) have the whole window inside X.
    const int64_t lo = std::clamp<int64_t>(ceil_div<int64_t>(-top, h), 0, n);
    const int64_t hi = std::clamp<int64_t>(floor_div<int64_t>(total - top - rows, h) + 1, lo, n);
    double sum       = static_cast<double>(hi - lo) * rows;
    for(int64_t i = 0; i < lo; ++i)
        sum += static_cast<double>(overlap<int64_t>(i * h + top, rows, total));
    for(int64_t i = hi; i < n; ++i)
        sum += static_cast<double>(overlap<int64_t>(i * h + top, rows, total));
    return sum;
}

// The cost of a launch: the main kernel, the tail kernel when K is odd, and the reduction.
//
// Each filter slice (grid.y index) walks every tile once: a tile stages kh input rows of cpr()
// 16-byte chunks, loads its pixels of dY in 16-byte chunks of the slice's filters, and runs 4 × kt
// × tbw() MFMAs per 32 pixels. A staged row outside X, a dY pixel past Q and a chunk past the
// slice's filters read nothing; a row of a neighbouring image counts, since the main kernel loads
// it before its repack zeroes it. Every wave group stores a whole fp32 partial of dW, filling the
// workspace, which the reduction reads back.
//
// `conv_resources`, `tail_resources` and `reduce_resources` are the three kernels' compiled
// registers and LDS.
inline LaunchCost launch_cost(const Config& cfg,
                              const ConvParams& par,
                              int cu_count,
                              const KernelResources* conv_resources,
                              const KernelResources* tail_resources,
                              const KernelResources* reduce_resources)
{
    const Device dev{nullptr, cu_count};
    const LaunchParams lp = get_launch_params(cfg, dev, par);
    const int tiles       = tile_count(cfg, par);
    const int nq          = (par.q + cfg.tw - 1) / cfg.tw;
    const double slices   = lp.grid.y;

    double rows = 0;
    for(int oy = 0; oy < par.p; ++oy)
        rows += rows_in_x(static_cast<int64_t>(oy) * cfg.stride - par.pad_h, cfg.kh, par.n, par.h);
    // A tile loads its pixels' dY in eights of the slice's filters; the slices' filter counts sum
    // to K rounded up to 8.
    const double dy_bytes = static_cast<double>(par.n) * par.p * par.q * round_up(par.k, 8) *
                            sizeof_data_type(par.input_type);
    const double partial_bytes = static_cast<double>(get_workspace_size(cfg, dev, par));
    const double elems         = static_cast<double>(dw_elems(par));

    const double mfmas =
        stem::executed_tiles(tiles, lp.grid.x) * slices * 4 * cfg.kt * cfg.tbw() * (cfg.tw / 32);
    PassCost conv      = conv_pass(lp, conv_resources, cu_count);
    conv.tasks         = static_cast<std::uint64_t>(tiles) * lp.grid.y;
    conv.matrix_flops  = mfmas * MFMA_16X16X32.flops;
    conv.matrix_cycles = mfmas * MFMA_16X16X32.cycles;
    conv.bytes_read    = slices * nq * rows * cfg.cpr() * 16.0 + dy_bytes;
    conv.bytes_written = partial_bytes;
    LaunchCost cost;
    cost.add(conv);

    if(runs_tail(par))
    {
        // One thread per filter element; where the element's tap reads X at the last output
        // pixel, the thread adds that X value times dY's last element into the first partial.
        const double live =
            static_cast<double>(overlap((par.p - 1) * cfg.stride - par.pad_h, cfg.kh, par.h)) *
            overlap((par.q - 1) * cfg.stride - par.pad_w, cfg.kw, par.w) * cfg.c;
        const std::uint32_t grid = tail_grid(cfg);
        cost.add(
            {.kind           = "tail",
             .grid           = grid,
             .block          = TAIL_BLOCK,
             .tasks          = grid,
             .waves_per_simd = resident_waves_per_simd(
                 compiled_waves_per_simd(tail_resources, TAIL_BLOCK), grid, TAIL_BLOCK, cu_count),
             .other_flops   = 2 * live,
             .bytes_read    = live * (2 * sizeof_data_type(par.input_type) + sizeof(float)),
             .bytes_written = live * sizeof(float)});
    }

    const std::uint32_t grid = reduce_grid(par);
    cost.add(
        {.kind           = "reduce",
         .grid           = grid,
         .block          = REDUCE_BLOCK,
         .tasks          = grid,
         .waves_per_simd = resident_waves_per_simd(
             compiled_waves_per_simd(reduce_resources, REDUCE_BLOCK), grid, REDUCE_BLOCK, cu_count),
         .other_flops   = (2.0 * lp.grid.x - 1) * elems,
         .bytes_read    = partial_bytes,
         .bytes_written = result_bytes(par)});
    return cost;
}

using stem::phase_barrier;
using stem::TC;
using stem::unit_t;

template <int NE, int NU, typename UT>
struct Px
{
    UT v[NE][NU];
    int loff[NE];
    bool ok[NE];
};

// PHASED: a swapped layer's stride phases, z of the grid, each its own pars and offsets.
template <Config cfg, typename T, bool PHASED>
__global__ __launch_bounds__(THREADS) __attribute__((flatten)) void conv2d_stem_wgrad_cdna4(
    const T* x,
    const T* __restrict__ dy_base,
    float* __restrict__ part_base,
    std::conditional_t<PHASED, Phases, WgradPars> arg)
{
    const int z = PHASED ? blockIdx.z : 0;
    std::conditional_t<PHASED, PhasePars, WgradPars> s;
    const T* __restrict__ dy = dy_base;
    float* __restrict__ part = part_base;
    if constexpr(PHASED)
    {
        s    = arg.s[z];
        dy   = dy_base + arg.dy_off[z];
        part = part_base + arg.part_off[z];
    }
    else
        s = arg;
    using arch = bunnies::arch_cdna4;
    using bunnies::use;
    constexpr bunnies::fpfmt FMT =
        std::is_same_v<T, bf16_t> ? bunnies::fpfmt::e8m7 : bunnies::fpfmt::e5m10;
    using mat_a      = arch::matrix<FMT, 16, 32, use::A>;
    using mat_b      = arch::matrix<FMT, 32, 16, use::B>;
    using mat_c      = arch::matrix<bunnies::fpfmt::e8m23, 16, 16, use::Acc>;
    using t8         = typename mat_a::storage_t;
    using tr4        = typename arch::ds_read_b64_tr_b16::type;
    constexpr int SH = cfg.stride, KT = cfg.kt, KCH = cfg.kch();
    constexpr int WIN = cfg.win(), RH = cfg.kh;
    constexpr int CPR = cfg.cpr(), DPW = cfg.dtl_per_wave(), NL = cfg.loads(), NE = cfg.repacks();
    constexpr int CPRP = cfg.cprp();
    constexpr int C = cfg.c, TW = cfg.tw, XSH = cfg.xs_halves();
    constexpr int CP = cfg.cp(), CS = cfg.cs, TS = cfg.ts, TBW = cfg.tbw();
    constexpr int OOB = 0x7fffffff, IDLE = XSH - round_up(CP, 8);
    static_assert(4 % TS == 0, "the waves of a group split the N blocks evenly");
    static_assert(TW % 32 == 0, "an MFMA reduces over 32 output pixels");
    static_assert(SH * CS % 4 == 0, "a transposed read starts on a multiple of 8 bytes");
    static_assert(CS >= cfg.kh * CP, "a column holds the filter's rows");
    static_assert(cfg.lds_bytes() <= LDS_BYTES);

    // readfirstlane: the group is wave-uniform. Without it the tile coordinates and buffer
    // descriptors look divergent and every buffer op is wrapped in a waterfall loop.
    const int grp = __builtin_amdgcn_readfirstlane(threadIdx.x / GROUP_THREADS);
    const int tid = threadIdx.x % GROUP_THREADS, lane = bunnies::lane_id();
    const int wave = bunnies::wave_id() % (GROUP_THREADS / WAVE_SIZE);
    // The wave's filters and its share of the N blocks.
    const int kg = wave / TS, tg = wave % TS;

    __shared__ __attribute__((aligned(16))) T xs_all[2][XSH];
    // Distinct arrays, so every access names one: the staging ring of raw input rows.
    __shared__ __attribute__((aligned(16))) T stg_0[2][cfg.stage_halves()];
    __shared__ __attribute__((aligned(16))) T stg_1[2][cfg.stage_halves()];
    __shared__ __attribute__((aligned(16))) T stg_2[2][cfg.stage_halves()];
    // dY of a tile, [row][pixel][k]: the compute phase reads one while the next tile's loads fill
    // the other.
    __shared__ __attribute__((aligned(16))) T ds_0[2][cfg.ds_halves()];
    __shared__ __attribute__((aligned(16))) T ds_1[2][cfg.ds_halves()];
    T* const xs = xs_all[grp];

    // Tile (kt, tb) accumulates filters k_base + 16 (kg KT + kt) + row at filter index
    // t = 16 (tg TBW + tb) + col = kx * CS + ky * CP + c.
    auto tap = [](int t) { return std::array<int, 3>{t % CS / CP, t / CS, t % CS % CP}; };
    bunnies::reg_tile<mat_c, KT, TBW> acc{};

    const int img_bytes = s.h * s.w * C * 2;
    // With many accumulators the memory phase derives its per-thread offsets from a fresh id each
    // time, so that none of them holds a VGPR across the compute phase.
    constexpr bool FRESH_TID = KT * TBW * 4 > 120;
    auto phase_tid           = [&]() __attribute__((always_inline))
    {
        if constexpr(FRESH_TID)
            return bunnies::volatile_lane_id() + wave * WAVE_SIZE;
        else
            return tid;
    };
    // One descriptor for all of x, its base rounded down to 16 bytes, the stage's chunk.
    // Rows that cross into a neighbouring image are zeroed by the repack.
    const int rem0    = static_cast<int>(reinterpret_cast<uintptr_t>(x) & 15);
    const uint64_t xa = reinterpret_cast<uint64_t>(x) - rem0;
    const arch::buffer_t xr =
        arch::make_buffer(reinterpret_cast<const char*>(xa),
                          (rem0 + static_cast<int64_t>(s.n) * img_bytes + 15) & ~15);
    struct Org
    {
        int iy0, ix0, base;
        bool valid;
    };
    auto origin = [&](const TC& c) __attribute__((always_inline))
    {
        const bool valid = c.n < s.n;
        return Org{c.iy0, c.ix0, valid ? c.xb : 0, valid};
    };
    // An asynchronous load to LDS is outside the waitcnt pass, which would otherwise hold every
    // LDS access it cannot prove apart behind it; s_wait_asyncmark and the barrier order the load.
    // Staging load m of a tile is issued by every wave and fills slots tv + 256 m, slot e being
    // chunk e % CPRP of row e / CPRP.
    auto fetch = [&](const T* stg, const TC& c, int tv) __attribute__((always_inline))
    {
        const Org o = origin(c);
#pragma unroll
        for(int m = 0; m < DPW; ++m)
        {
            const unsigned e = static_cast<unsigned>(tv) + m * GROUP_THREADS;
            const int row = e / CPRP, chunk = e % CPRP;
            const bool slive = row < RH && chunk < CPR;
            const int roff = row * s.w * C * 2, coff = chunk * 16;
            arch::buffer_load_async_lds<16>::load(
                xr,
                const_cast<T*>(stg) + (wave + 4 * m) * WAVE_SIZE * 8,
                (o.valid & slive) ? ((o.base + roff) & ~15) + coff : OOB,
                0);
        }
    };

    // Repack: pixel (r, xx) of the staged rows to its slot in xs; a pixel outside the image is 0.
    // A staged row starts at its offset in x rounded down to 16 bytes, so pixel (r, xx) sits at
    // si0 + ((r's offset + tile base) & 15) / 2 halves into the stage; x offsets are even.
    // Units of U halves stay aligned in the stage when x's base is aligned to 2U bytes, since
    // a pixel spans C halves, a multiple of U.
    auto repack_read = [&]<int U>(const T* stg, const TC& c, int tv) __attribute__((always_inline))
    {
        using UT     = unit_t<U>;
        const Org o  = origin(c);
        const UT* sp = reinterpret_cast<const UT*>(stg);
        const int bh = (o.base & 15) >> 1;
        Px<NE, CP / U, UT> px;
#pragma unroll
        for(int u = 0; u < NE; ++u)
        {
            const int e     = tv + u * GROUP_THREADS;
            const bool live = e < RH * WIN;
            const int r = live ? e / WIN : 0, pc = e % WIN;
            const int pr  = live ? r : -(1 << 30); // iy stays negative for an idle lane
            px.loff[u]    = !live ? IDLE : pc * CS + r * CP;
            const int si0 = r * CPRP * 8 + pc * C, rh = (r * s.w * C * 2 & 15) >> 1;
            const int si = (si0 + ((rh + bh) & 7)) / U;
            const int iy = o.iy0 + pr, ix = o.ix0 + pc;
            px.ok[u] = o.valid & (static_cast<unsigned>(iy) < static_cast<unsigned>(s.h)) &
                       (static_cast<unsigned>(ix) < static_cast<unsigned>(s.w));
#pragma unroll
            for(int e = 0; e < CP / U; ++e)
                px.v[u][e] = sp[si + e];
        }
        return px;
    };
    // The same from any alignment, and for a pixel narrower than its slot: the units that cover
    // the pixel, shifted down by its offset in the first. The slot's pad half gets what follows
    // the pixel.
    auto repack_shift = [&]<int U>(const T* stg, const TC& c, int tv) __attribute__((always_inline))
    {
        using UT         = unit_t<U>;
        constexpr int NO = CP / U, NI = (C + 2 * U - 2) / U, BITS = 16 * U;
        const Org o  = origin(c);
        const UT* sp = reinterpret_cast<const UT*>(stg);
        const int bh = (o.base & 15) >> 1;
        Px<NE, NO, UT> px;
#pragma unroll
        for(int u = 0; u < NE; ++u)
        {
            const int e     = tv + u * GROUP_THREADS;
            const bool live = e < RH * WIN;
            const int r = live ? e / WIN : 0, pc = e % WIN;
            const int pr  = live ? r : -(1 << 30);
            px.loff[u]    = !live ? IDLE : pc * CS + r * CP;
            const int si0 = r * CPRP * 8 + pc * C, rh = (r * s.w * C * 2 & 15) >> 1;
            const int h = si0 + ((rh + bh) & 7), down = h % U * 16;
            const int iy = o.iy0 + pr, ix = o.ix0 + pc;
            px.ok[u] = o.valid & (static_cast<unsigned>(iy) < static_cast<unsigned>(s.h)) &
                       (static_cast<unsigned>(ix) < static_cast<unsigned>(s.w));
            UT in[NI + 1];
#pragma unroll
            for(int j = 0; j < NI; ++j)
                in[j] = sp[h / U + j];
            in[NI] = 0;
#pragma unroll
            for(int j = 0; j < NO; ++j)
                px.v[u][j] = (in[j] >> down) | ((in[j + 1] << 1) << (BITS - 1 - down));
        }
        return px;
    };

    // dY in ds, for the transposed reads of compute(): the 32 pixels of an MFMA's reduction fall
    // into four classes x % 4, and a block of 256 bytes holds, for one class and 16 filters, the
    // class's eight pixels in 8-byte units 4 m + a, pixel 4 m of the class at filters 4 a .. + 3.
    // The blocks run over the tile's NG classes, then over the filters. Thread tid loads the
    // 16-byte slots tid + 256 u of these blocks, the same pixel at every u.
    constexpr int NG = TW / 8;
    static_assert(16 % NG == 0, "a thread's slots are one pixel's");
    const int kb = blockIdx.y * KCH, kn = std::min(KCH, s.k - kb), chunks = KCH / 8;
    // A dY chunk is the 16 bytes from a filter that is a multiple of 8, loaded straight to LDS
    // from any alignment. With K off a multiple of 8 a pixel's last chunk runs into the next
    // pixel, whose filters are rows no one stores. The descriptor then ends with the tile's
    // last chunk or with dY, where a load keeps the four-byte units of its own that are in
    // range: an odd K leaves dY's last element alone in its unit, and tail_stem_wgrad_cdna4
    // adds it. That end costs scalar work in every step, which the short steps of a small
    // filter show, so a pass is compiled with it and without: rag is a constant where this is
    // called.
    struct Dt
    {
        arch::buffer_t dr;
        int npx;
    };
    // An invalid tile gets an empty descriptor, whose loads read zeros.
    auto dtile = [&](const TC& c, bool rag) __attribute__((always_inline))
    {
        const bool valid = c.n < s.n;
        const int64_t at = (valid ? c.yb : 0) + kb;
        const int npx    = std::min(TW, s.q - c.qt * TW);
        int span         = PHASED ? s.q * g_px(s) : s.q * s.k;
        if(rag)
        {
            if constexpr(PHASED)
                span = static_cast<int>(std::min<int64_t>(
                    static_cast<int64_t>(npx - 1) * g_px(s) + s.k - kb + 8, g_end(s) - at));
            else
            {
                const int64_t dy_elems = static_cast<int64_t>(s.n) * s.p * s.q * s.k;
                span                   = static_cast<int>(
                    std::min<int64_t>(static_cast<int64_t>(npx) * s.k - kb + 8, dy_elems - at));
            }
        }
        return Dt{arch::make_buffer(dy + at, valid ? span : 0), npx};
    };
    auto doffset = [&](const Dt& t, int tv, int u) __attribute__((always_inline))
    {
        const unsigned i = static_cast<unsigned>(tv) + u * GROUP_THREADS, blk = i / 16;
        const int cls = blk % NG, kc = (blk / NG * 2 + i % 2) * 8;
        const int px = cls / 4 * 32 + i % 16 / 2 * 4 + cls % 4;
        return kc < kn && px < t.npx ? (px * (PHASED ? g_px(s) : s.k) + kc) * 2 : OOB;
    };
    // A lane's chunk lands at its thread's slot.
    auto dfetch = [&](T * ds, const Dt& t, int tv) __attribute__((always_inline))
    {
#pragma unroll
        for(int u = 0; u < NL; ++u)
            arch::buffer_load_async_lds<16>::load(
                t.dr, ds + (wave + 4 * u) * WAVE_SIZE * 8, doffset(t, tv, u), 0);
    };

    // A transposed read hands lane l the four reduction indices 4 b' .. + 3 of column l % 16,
    // from the 8-byte words that lanes (a, b) of its 16 read at reduction index b, columns
    // 4 a .. + 3; two of them, `step` apart, fill a lane's eight. It drops the address bits below
    // 8 bytes, and its lanes read in two halves of 32, each free of bank conflicts when its
    // 8-byte units differ mod 32.
    auto read_tr = [&](const T* p, int step) __attribute__((always_inline))
    {
        tr4 lo, hi;
        arch::ds_read_b64_tr_b16::load(const_cast<T*>(p), &lo);
        arch::ds_read_b64_tr_b16::load(const_cast<T*>(p + step), &hi);
        return __builtin_bit_cast(t8, __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7));
    };
    auto compute = [&](const T* ds) __attribute__((always_inline))
    {
        // The reduction index of a lane's read r is pixel 4 m + cls + r of the 32, in any order
        // the two operands share: a half-wave then reads the eight pixels of one class.
        const int m = (lane / 4) % 4 + 4 * ((lane / 16) & 1), cls = 2 * (lane / 32);
        const int m4 = (lane % 4) * 4;
        // Lane column m4 of the wave's block tb is filter index 16 (tg TBW + tb) + m4 of the
        // pixel's window, one run of xs.
        auto read_b = [&](int j) __attribute__((always_inline))
        {
            const int px = j / TBW * 32 + 4 * m + cls;
            mat_b bb;
            bb.data = read_tr(&xs[px * SH * CS + (tg * TBW + j % TBW) * 16 + m4], SH * CS);
            return bb;
        };
        // The compiler orders reads and MFMAs so that MFMAs wait on reads just issued. Here
        // the read of a block is issued PIPE blocks before its MFMAs, through both halves of
        // the tile, and barriers keep that order. Three blocks ahead is as fast as it gets;
        // the widest accumulators leave the VGPRs for two. A wave of few N blocks keeps the
        // compiler's order, which is faster there: a read serves kt MFMAs.
        constexpr int NB   = TW / 32 * TBW;
        constexpr bool PIN = TBW >= (KT == 1 ? 7 : 9);
        constexpr int PIPE = !PIN ? 0 : KT * TBW * 4 > 148 ? 2 : 3;
        mat_b ring[PIPE + 1];
        mat_a aa[KT];
#pragma unroll
        for(int j = 0; j < PIPE && j < NB; ++j)
            ring[j] = read_b(j);
#pragma unroll
        for(int j = 0; j < NB; ++j)
        {
            const int qc = j / TBW, tb = j % TBW;
            if(tb == 0)
            {
#pragma unroll
                for(int kt = 0; kt < KT; ++kt)
                    aa[kt].data = read_tr(
                        &ds[((kg * KT + kt) * NG + qc * 4 + cls) * 128 + (lane % 32) * 4], 128);
            }
            if(j + PIPE < NB)
                ring[(j + PIPE) % (PIPE + 1)] = read_b(j + PIPE);
            if constexpr(PIN)
                __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for(int kt = 0; kt < KT; ++kt)
                arch::mma<>::wmma(
                    acc.block(kt, tb), aa[kt], ring[j % (PIPE + 1)], acc.block(kt, tb));
            if constexpr(PIN)
                __builtin_amdgcn_sched_barrier(0);
        }
    };

    for(int i = tid; i < XSH / 2; i += GROUP_THREADS)
        reinterpret_cast<uint32_t*>(xs)[i] = 0;

    const int V = 2 * static_cast<int>(gridDim.x), v0 = 2 * static_cast<int>(blockIdx.x);

    // One pass over the tiles of every image; group grp of block b walks tiles 2b + grp,
    // stepping by twice the grid.
    auto pass = [&]<int U, bool SHIFT, bool RAG>() __attribute__((always_inline))
    {
        using UT         = unit_t<U>;
        constexpr int NU = CP / U;
        UT* const xd     = reinterpret_cast<UT*>(xs);
        const int nq = (s.q + TW - 1) / TW, np = s.p;
        const int tiles = s.n * np * nq;
        // Unit moves: one tile right, one tile row down, one image on.
        const TC Q{1, 0, 0, 0, TW * SH, TW * SH * C * 2, PHASED ? TW * g_px(s) : TW * s.k};
        const TC O{
            0, 1, 0, SH, 0, SH * s.w * C * 2, PHASED ? g_row(s) : static_cast<int64_t>(s.q) * s.k};
        const TC N{
            0, 0, 1, 0, 0, img_bytes, PHASED ? g_img(s) : static_cast<int64_t>(s.p) * s.q * s.k};
        const TC dv = Q * (V % nq) + O * (V / nq % np) + N * (V / nq / np);
        const TC wq = O + Q * -nq, wo = N + O * -np;
        auto adv = [&](TC c) __attribute__((always_inline))
        {
            c = c + dv;
            if(c.qt >= nq)
                c = c + wq;
            if(c.oy >= np)
                c = c + wo;
            return c;
        };
        auto repack = [&](const T* stg, const TC& c, int tv) __attribute__((always_inline))
        {
            if constexpr(SHIFT)
                return repack_shift.template operator()<U>(stg, c, tv);
            else
                return repack_read.template operator()<U>(stg, c, tv);
        };
        auto write_x = [&](const Px<NE, NU, UT>& px) __attribute__((always_inline))
        {
#pragma unroll
            for(int u = 0; u < NE; ++u)
#pragma unroll
                for(int e = 0; e < NU; ++e)
                    xd[px.loff[u] / U + e] = px.ok[u] ? px.v[u][e] : UT(0);
        };

        // Both groups run group 0's step count so that their barriers pair up.
        const int nit = v0 < tiles ? (tiles - v0 + V - 1) / V : 0;
        const int vg  = v0 + grp;
        const TC base{0, 0, 0, -s.pad_h, -s.pad_w, rem0 - (s.pad_h * s.w + s.pad_w) * C * 2, 0};
        TC cc = base + Q * (vg % nq) + O * (vg / nq % np) + N * (vg / nq / np);
        if(vg >= tiles)
            cc.n = s.n; // past the end: loads read zeros
        TC cn = adv(cc), cf = adv(cn);

        // Prologue: tile 0 into xs and ds, and tiles 1 and 2 staged.
        // Tile i's dY is in ds buffer i % 2.
        T* const dsb[2] = {ds_0[grp], ds_1[grp]};
        {
            const int tv = phase_tid();
            fetch(stg_0[grp], cc, tv);
            fetch(stg_1[grp], cn, tv);
            dfetch(dsb[0], dtile(cc, RAG), tv);
            dfetch(dsb[1], dtile(cn, RAG), tv);
            arch::s_wait_vmcnt<0>();
            phase_barrier();
            write_x(repack(stg_0[grp], cc, tv));
            if(2 < nit)
                fetch(stg_2[grp], cf, tv);
        }
        arch::async_mark();
        phase_barrier(); // xs and ds hold tile 0 before group 0's first compute()
        if(grp == 1)
            phase_barrier(); // group 1 runs half a step behind

        // Step i: the compute phase runs the MFMAs of tile i. The memory phase repacks the X of
        // tile i + 1 from stage (i + 1) % 3, stages tile i + 3 into stage i % 3 and loads the dY
        // of tile i + 2 into the ds buffer tile i leaves. The stage and the ds buffer are
        // constants in each of the six unrolled steps, so every LDS access names its array.
        TC ring[3]               = {cc, cn, cf};
        const T* const stages[3] = {stg_0[grp], stg_1[grp], stg_2[grp]};
        // live: tile i + 3 is in the pass, so step i stages it.
        auto step = [&]<int I>(std::integral_constant<int, I>, bool live)
            __attribute__((always_inline))
        {
            constexpr int R = I % 3, D = I % 2;
            if(grp == 0)
                __builtin_amdgcn_s_setprio(1);
            compute(dsb[D]);
            __builtin_amdgcn_s_setprio(0);
            phase_barrier();
            const int tv = phase_tid();
            const TC nf  = adv(ring[(R + 2) % 3]);
            dfetch(dsb[D], dtile(ring[(R + 2) % 3], RAG), tv);
            const auto px = repack(stages[(R + 1) % 3], ring[(R + 1) % 3], tv);
            if(live)
                fetch(stages[R], nf, tv);
            write_x(px);
            // The loads the previous memory phase issued are in; the barrier publishes the
            // group's.
            arch::async_mark();
            arch::s_wait_asyncmark<1>();
            ring[R] = nf;
            phase_barrier();
        };
        // Every step of this loop stages a tile in the pass, so its fetch needs no test.
        int it = 0;
#pragma unroll 1
        for(; it + 9 <= nit; it += 6)
            bunnies::static_unroll<6>([&](auto i) { step(i, true); });
        bunnies::static_unroll<8>([&](auto i) {
            if(it + i < nit)
                step(std::integral_constant<int, i % 6>{}, it + i + 3 < nit);
        });
        if(grp == 0)
            phase_barrier();
    };
    // The widest unit that divides a pixel's slot. It moves as it is where the slot is the pixel
    // and x's base is aligned to the unit, and shifted otherwise.
    constexpr int UW = CP % 4 == 0 && CS % 4 == 0 ? 4 : CP % 2 == 0 && CS % 2 == 0 ? 2 : 1;
    auto run         = [&]<bool RAG>() __attribute__((always_inline))
    {
        if constexpr(UW == 1)
            pass.template operator()<1, false, RAG>();
        else if constexpr(C != CP)
            pass.template operator()<UW, true, RAG>();
        else if(rem0 % (2 * UW) == 0)
            pass.template operator()<UW, false, RAG>();
        else
            pass.template operator()<UW, true, RAG>();
    };
    if constexpr(any_k(cfg))
    {
        if(s.k % 8 == 0)
            run.template operator()<false>();
        else
            run.template operator()<true>();
    }
    else
        run.template operator()<false>();

    // This group's partial dW, in dW's layout; a slot outside the filter or past K has no store.
    const int elems             = s.k * cfg.kh * cfg.kw * C;
    const arch::buffer_t pr_buf = arch::make_buffer(
        part + static_cast<int64_t>(2 * static_cast<int>(blockIdx.x) + grp) * elems, elems);
    // An accumulator's column is lane % 16 whatever the item, so a lane's tap depends on tb alone.
    std::array<int, TBW> toff;
#pragma unroll
    for(int tb = 0; tb < TBW; ++tb)
    {
        const auto [ky, kx, c] = tap((tg * TBW + tb) * 16 + lane % 16);
        toff[tb] = ky < cfg.kh && kx < cfg.kw && c < C ? (ky * cfg.kw + kx) * C + c : -1;
    }
    bunnies::buffer_store<4>(pr_buf, acc, [&](int kt, int tb, int r, int) {
        const int k = kb + (kg * KT + kt) * 16 + r;
        return k < s.k && toff[tb] >= 0 ? (k * cfg.kh * cfg.kw * C + toff[tb]) * 4 : OOB;
    });
}

// With K odd, the load of dY's last chunk drops dY's last element, whose four-byte unit ends
// past dY. This adds that element's terms, the last filter's at the last output pixel, to the
// first partial.
template <typename T>
__global__ void tail_stem_wgrad_cdna4(const T* __restrict__ x,
                                      const T* __restrict__ dy,
                                      float* __restrict__ part,
                                      WgradPars s,
                                      int kh,
                                      int kw,
                                      int c,
                                      int stride)
{
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if(e >= kh * kw * c)
        return;
    const int ky = e / c / kw, kx = e / c % kw;
    const int iy = (s.p - 1) * stride - s.pad_h + ky, ix = (s.q - 1) * stride - s.pad_w + kx;
    if(iy < 0 || iy >= s.h || ix < 0 || ix >= s.w)
        return;
    const int64_t pixels = static_cast<int64_t>(s.n) * s.p * s.q;
    const int64_t at     = ((static_cast<int64_t>(s.n - 1) * s.h + iy) * s.w + ix) * c + e % c;
    part[static_cast<int64_t>(s.k - 1) * kh * kw * c + e] +=
        static_cast<float>(dy[pixels * s.k - 1]) * static_cast<float>(x[at]);
}

// Where the summing kernel finds dW element e. Swapped, the taps (ay + sh t, ax + sw t') of dW,
// [k][kh][kw][c], are phase (ay, ax)'s, at [c][nky - 1 - t][nkx - 1 - t'][k] of its partials,
// [c][khv][kwv][k] (k, c: the layer's), phase_floats on from the previous phase's.
struct Fold
{
    bool swap;
    int kh, kw, c, k, sh, sw, khv, kwv;
    int nky[2], nkx[2];
    int64_t phase_floats;
};

// dW element e is the sum of its partials, each of `elems` floats.
//
// A thread loads a batch of partials before it adds them: one at a time, each load waits out
// its latency, and 512 of them took 0.08 ms.
// LANES: the threads of a block that share an element, each summing every LANES-th partial,
// whose sums the first adds in a fixed order. A block's threads run over 256 / LANES elements,
// so neighbours still read neighbouring floats. A small dW takes several lanes, which a lone
// thread's walk over hundreds of partials would otherwise leave to a few CUs.
struct NoFold
{
};

template <typename DW, int LANES, bool SWAP>
__global__ void reduce_stem_wgrad_cdna4(const float* __restrict__ part,
                                        DW* __restrict__ dw,
                                        int outs,
                                        int elems,
                                        int slots,
                                        std::conditional_t<SWAP, Fold, NoFold> f)
{
    using arch          = bunnies::arch_cdna4;
    constexpr int BATCH = 16;
    constexpr int PER   = 256 / LANES;
    __shared__ double sums[LANES > 1 ? 256 : 1];
    const int j = LANES > 1 ? threadIdx.x / PER : 0;
    const int e = blockIdx.x * PER + threadIdx.x % PER;
    if(LANES == 1 && e >= outs)
        return;
    const bool in = e < outs;
    int pe        = e;
    int64_t at    = 0;
    if constexpr(SWAP)
    {
        const int ci = e % f.c, kx = e / f.c % f.kw, ky = e / f.c / f.kw % f.kh;
        const int ki = e / f.c / f.kw / f.kh;
        const int ay = ky % f.sh, ax = kx % f.sw;
        const int uy = f.nky[ay] - 1 - ky / f.sh, ux = f.nkx[ax] - 1 - kx / f.sw;
        pe = ((ci * f.khv + uy) * f.kwv + ux) * f.k + ki;
        at = (ay * f.sw + ax) * f.phase_floats;
    }
    // A slot past the last reads zero.
    const int64_t floats       = static_cast<int64_t>(slots) * elems;
    const arch::buffer_t parts = arch::make_buffer(part + at, floats);
    const int step             = elems * 4;
    double sum                 = 0;
    for(int sl = j; (LANES == 1 || in) && sl < slots; sl += BATCH * LANES)
    {
        float v[BATCH];
#pragma unroll
        for(int i = 0; i < BATCH; ++i)
            arch::buffer_load<4>::load(parts, &v[i], pe * 4, (sl + i * LANES) * step);
#pragma unroll
        for(int i = 0; i < BATCH; ++i)
            sum += v[i];
    }
    if constexpr(LANES > 1)
    {
        sums[threadIdx.x] = sum;
        __syncthreads();
        if(j > 0 || !in)
            return;
        for(int i = 1; i < LANES; ++i)
            sum += sums[threadIdx.x + i * PER];
    }
    dw[e] = static_cast<DW>(static_cast<float>(sum));
}

// Call `f.template operator()<DT, DW>()` for the input and dW types of `par`, dW being fp32 or the
// input type. launch_impl and kernel_handles share it, so that they pick the same kernels.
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

// A swapped layer's phases run side by side, z of the grid: the workgroups of every slice and
// phase together fill the CUs once. Over 64 to 768 channels at stride 2 that was fastest, and
// the fit that sizes one phase's grid (workgroups()) gave up to 2.7x the time.
inline LaunchParams phase_launch(const Config& cfg, const Device& dev, const ConvParams& layer)
{
    const int sy = swapped(layer) ? layer.stride_h : 1, sx = swapped(layer) ? layer.stride_w : 1;
    LaunchParams lp = get_launch_params(cfg, dev, wgrad_view(layer));
    if(sy * sx == 1)
        return lp;
    const ConvParams v = wgrad_view(layer);
    const int slices   = (v.k + cfg.kch() - 1) / cfg.kch();
    // No more workgroups than any phase has pairs of tiles.
    int pairs = 1;
    for(int ay = 0; ay < sy; ++ay)
        for(int ax = 0; ax < sx; ++ax)
            pairs = std::max(pairs, (tile_count(cfg, wgrad_view(layer, ay, ax)) + 1) / 2);
    lp.grid.x = std::clamp((dev.cu_count + slices * sy * sx / 2) / (slices * sy * sx), 1, pairs);
    lp.grid.z = sy * sx;
    return lp;
}

// What a launch runs: the grid, whose z are a swapped layer's stride phases, the view and its
// partials, and the lanes of the summing kernel per dW element.
struct Plan
{
    LaunchParams lp;
    ConvParams view;
    bool swap, phased;
    int elems, slots, outs, lanes;
};

inline Plan plan(const Config& cfg, const Device& dev, const ConvParams& layer)
{
    Plan p;
    p.lp     = phase_launch(cfg, dev, layer);
    p.view   = wgrad_view(layer);
    p.swap   = swapped(layer);
    p.phased = p.lp.grid.z > 1;
    p.elems  = static_cast<int>(dw_elems(p.view));
    p.slots  = 2 * static_cast<int>(p.lp.grid.x);
    p.outs   = static_cast<int>(dw_elems(layer));
    // Lanes per element, up to 16, until the threads cover the CUs, 256 each, while each lane
    // keeps two batches of partials.
    p.lanes = 1;
    while(p.lanes < 16 && static_cast<int64_t>(p.outs) * p.lanes < 256 * dev.cu_count &&
          4 * p.lanes * 16 <= p.slots)
        p.lanes *= 2;
    return p;
}

// Calls f.template operator()<PHASED, LANES, SWAP>() for the plan's kernels. Stride phases are
// stride-1 views, so only stride-1 configs (PHASES) compile PHASED kernels.
template <bool PHASES, class F>
void dispatch_plan(const Plan& p, F&& f)
{
    auto lanes = [&]<bool PHASED, bool SWAP>() {
        switch(p.lanes)
        {
        case 1:
            f.template operator()<PHASED, 1, SWAP>();
            break;
        case 2:
            f.template operator()<PHASED, 2, SWAP>();
            break;
        case 4:
            f.template operator()<PHASED, 4, SWAP>();
            break;
        case 8:
            f.template operator()<PHASED, 8, SWAP>();
            break;
        default:
            f.template operator()<PHASED, 16, SWAP>();
            break;
        }
    };
    if constexpr(PHASES)
        if(p.phased)
            return lanes.template operator()<true, true>();
    if(p.swap)
        lanes.template operator()<false, true>();
    else
        lanes.template operator()<false, false>();
}

template <Config cfg>
void launch_impl(const LaunchParams& /*lp*/,
                 const Device& dev,
                 const ConvParams& layer,
                 const void* in,
                 const void* wei,
                 void* out,
                 void* workspace,
                 hipStream_t stream)
{
    if(workspace == nullptr)
        throw HipError(hipErrorInvalidValue, "stem_wgrad's partials need a workspace");
    auto* partials = static_cast<float*>(workspace);
    const Plan p   = plan(cfg, dev, layer);
    // Swapped, dY is the input and x the output gradient, and each stride phase of the filter
    // is a z of the grid that writes its own partials.
    const void* const xin = p.swap ? wei : in;
    const void* const gin = p.swap ? in : wei;
    const int sy = p.swap ? layer.stride_h : 1, sx = p.swap ? layer.stride_w : 1;
    Phases ph{};
    Fold f{p.swap, layer.kh, layer.kw, layer.c, layer.k, sy, sx, p.view.kh, p.view.kw};
    f.phase_floats = static_cast<int64_t>(p.slots) * p.elems;
    for(int ay = 0; ay < sy; ++ay)
        for(int ax = 0; ax < sx; ++ax)
        {
            const int z     = ay * sx + ax;
            const WPhase wy = wphase(layer.h, layer.kh, sy, layer.pad_h, ay);
            const WPhase wx = wphase(layer.w, layer.kw, sx, layer.pad_w, ax);
            ph.s[z]         = wgrad_pars(layer, ay, ax);
            ph.dy_off[z]    = p.swap ? (static_cast<int64_t>(wy.r) * layer.w + wx.r) * layer.c : 0;
            ph.part_off[z]  = z * f.phase_floats;
            f.nky[ay]       = wy.nk;
            f.nkx[ax]       = wx.nk;
        }
    dispatch_types(layer, [&]<DataType DT, DataType DW>() {
        using T = ToType<DT>;
        dispatch_plan<cfg.stride == 1>(p, [&]<bool PHASED, int LANES, bool SWAP>() {
            const T* const x = static_cast<const T*>(xin);
            const T* const g = static_cast<const T*>(gin);
            if constexpr(PHASED)
                conv2d_stem_wgrad_cdna4<cfg, T, true>
                    <<<p.lp.grid, p.lp.block_size, 0, stream>>>(x, g, partials, ph);
            else
                conv2d_stem_wgrad_cdna4<cfg, T, false>
                    <<<p.lp.grid, p.lp.block_size, 0, stream>>>(x, g, partials, ph.s[0]);
            if(runs_tail(p.view))
                tail_stem_wgrad_cdna4<T><<<tail_grid(cfg), TAIL_BLOCK, 0, stream>>>(
                    x, g, partials, ph.s[0], cfg.kh, cfg.kw, cfg.c, cfg.stride);
            const dim3 grid((p.outs + REDUCE_BLOCK / LANES - 1) / (REDUCE_BLOCK / LANES));
            auto* const dw = static_cast<ToType<DW>*>(out);
            if constexpr(SWAP)
                reduce_stem_wgrad_cdna4<ToType<DW>, LANES, true>
                    <<<grid, REDUCE_BLOCK, 0, stream>>>(partials, dw, p.outs, p.elems, p.slots, f);
            else
                reduce_stem_wgrad_cdna4<ToType<DW>, LANES, false>
                    <<<grid, REDUCE_BLOCK, 0, stream>>>(
                        partials, dw, p.outs, p.elems, p.slots, NoFold{});
        });
    });
}

// The kernels launch_impl<cfg> launches on `layer`.
template <Config cfg>
KernelHandles kernel_handles(const Device& dev, const ConvParams& layer)
{
    KernelHandles handles;
    const Plan p = plan(cfg, dev, layer);
    dispatch_types(layer, [&]<DataType DT, DataType DW>() {
        using T = ToType<DT>;
        dispatch_plan<cfg.stride == 1>(p, [&]<bool PHASED, int LANES, bool SWAP>() {
            handles.main   = kernel_handle(conv2d_stem_wgrad_cdna4<cfg, T, PHASED>);
            handles.reduce = kernel_handle(reduce_stem_wgrad_cdna4<ToType<DW>, LANES, SWAP>);
            if(runs_tail(p.view))
                handles.tail = kernel_handle(tail_stem_wgrad_cdna4<T>);
        });
    });
    return handles;
}

// Leaf kernel, one instance per Config.
class StemWgrad_ConvKernel : public DirectConvKernel
{
public:
    constexpr StemWgrad_ConvKernel(const Config& cfg, LaunchFn launch_fn)
        : DirectConvKernel(launch_fn)
        , cfg_(cfg)
    {
    }

    static constexpr std::string_view FAMILY = "stem_wgrad";

    std::string_view name() const override { return FAMILY; }

    KVDescriptor config_descriptor() const override { return ConfigMatcher(cfg_); }

    // Does not chain to DirectConvKernel::is_applicable, which rejects Wgrad.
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
        if(par.order != TensorOrder::NHWC)
            return false;
        if(par.groups != 1 || wgrad_view(par).c >= 16)
            return false;
        return par.dilation_h == 1 && par.dilation_w == 1;
    }

    bool is_valid_config(const Device& dev, const ConvParams& par) const override
    {
        // 2 x 2 serves only the stride phases of a swapped 3 x 3.
        if(!swapped(par))
            return cfg_.kh != 2 && stem_wgrad::is_valid_config(par, cfg_, dev.cu_count);
        // A phase's dY span is s pixels of x a step.
        if(view_filter(par) == 0 ||
           static_cast<int64_t>(par.stride_w) * par.w * par.c > MAX_X_BYTES / 2)
            return false;
        // Every phase writes its partials, and at a view padding of zero or more the bounds on
        // the view's padded extents bound dY's offsets.
        for(int ay = 0; ay < par.stride_h; ++ay)
            for(int ax = 0; ax < par.stride_w; ++ax)
            {
                const ConvParams v = wgrad_view(par, ay, ax);
                if(v.p <= 0 || v.q <= 0 || v.pad_h < 0 || v.pad_w < 0 ||
                   !stem_wgrad::is_valid_config(v, cfg_, dev.cu_count))
                    return false;
            }
        return true;
    }

    size_t get_workspace_size(const Device& dev, const ConvParams& par) const override
    {
        const LaunchParams lp = phase_launch(cfg_, dev, par);
        return static_cast<size_t>(2) * lp.grid.x * lp.grid.z *
               static_cast<size_t>(dw_elems(wgrad_view(par))) * sizeof(float);
    }

    LaunchParams get_launch_params(const Device& dev, const ConvParams& par) const override
    {
        return phase_launch(cfg_, dev, par);
    }

    // Swapped, the cost of the view; its stride phases are z of one grid, each a phase's work,
    // and their partials sum in one pass.
    LaunchCost get_launch_cost(const Device& dev, const ConvParams& layer) const override
    {
        const KernelHandles kernels = launched_kernels(dev, layer);
        const Plan p                = plan(cfg_, dev, layer);
        LaunchCost cost             = stem_wgrad::launch_cost(cfg_,
                                                  p.view,
                                                  dev.cu_count,
                                                  resources_of(kernels.main),
                                                  resources_of(kernels.tail),
                                                  resources_of(kernels.reduce));
        // Unswapped, keep the one-lane summing pass's cost: the gfx950 model was trained on it.
        if(!p.swap)
            return cost;
        const double z    = p.lp.grid.z;
        const double part = 2.0 * p.lp.grid.x * z * p.elems * sizeof(float);
        PassCost& conv    = cost.pass[0];
        conv.grid         = p.lp.grid.x * p.lp.grid.y * p.lp.grid.z;
        conv.tasks *= z;
        conv.matrix_flops *= z;
        conv.matrix_cycles *= z;
        conv.bytes_read *= z;
        conv.bytes_written   = part;
        PassCost& reduce     = cost.pass[cost.passes - 1];
        reduce.grid          = (p.outs + REDUCE_BLOCK / p.lanes - 1) / (REDUCE_BLOCK / p.lanes);
        reduce.tasks         = reduce.grid;
        reduce.other_flops   = part / sizeof(float);
        reduce.bytes_read    = part;
        reduce.bytes_written = result_bytes(layer);
        return cost;
    }

    // A group chains one MFMA per 32 pixels of its tiles into an accumulator, and the second
    // kernel adds the groups' partials.
    ReductionShape get_reduction_shape(const Device& dev, const ConvParams& par) const override
    {
        const size_t groups = 2 * static_cast<size_t>(get_launch_params(dev, par).grid.x);
        const int sy = swapped(par) ? par.stride_h : 1, sx = swapped(par) ? par.stride_w : 1;
        size_t tiles = 0;
        for(int ay = 0; ay < sy; ++ay)
            for(int ax = 0; ax < sx; ++ax)
                tiles =
                    std::max(tiles, static_cast<size_t>(tile_count(cfg_, wgrad_view(par, ay, ax))));
        return {.instruction_k = 32,
                .chain         = (tiles + groups - 1) / groups * (cfg_.tw / 32),
                .partials      = groups - 1};
    }

private:
    const Config& cfg_;
};

} // namespace hipconv::cdna4::stem_wgrad
