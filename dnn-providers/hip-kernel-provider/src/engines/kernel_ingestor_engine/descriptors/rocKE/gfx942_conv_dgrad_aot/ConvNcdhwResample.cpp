// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "ConvNcdhwResampleContract.hpp"
#include <hip/hip_runtime.h>

using namespace hkp_conv_ncdhw_resample;

namespace
{

template <int32_t WIDTH>
struct alignas(2 * WIDTH) Pack
{
    uint16_t v[WIDTH];
};

/// The LDS tile [channel][sample]; the pitch keeps a column's elements on distinct banks.
constexpr int32_t PITCH = TILE_SAMPLES + 2;

/// The tile a block moves: channels [c0, c0 + nc) and samples [p0, p0 + np) of the image's
/// dout * ho * wo; @c dense is the image's first element in the NDHWC tensor, @c volume in
/// the NCDHW one.
struct Tile
{
    int64_t dense;
    int64_t volume;
    int32_t c0;
    int32_t nc;
    int32_t p0;
    int32_t np;
};

__device__ Tile tileOf(const Args& a)
{
    const uint32_t samples = static_cast<uint32_t>(a.dout * a.ho * a.wo);
    const uint32_t tilesP = (samples + TILE_SAMPLES - 1) / TILE_SAMPLES;
    const uint32_t tilesC = static_cast<uint32_t>(a.channels + TILE_CHANNELS - 1) / TILE_CHANNELS;
    const uint32_t block = blockIdx.x;
    const uint32_t n = block / (tilesP * tilesC);
    const uint32_t inImage = block % (tilesP * tilesC);
    Tile t;
    t.dense = static_cast<int64_t>(n) * samples * a.channels;
    t.volume = static_cast<int64_t>(n) * a.channels * a.di * a.hi * a.wi;
    t.c0 = static_cast<int32_t>(inImage % tilesC) * TILE_CHANNELS;
    t.nc = min(TILE_CHANNELS, a.channels - t.c0);
    t.p0 = static_cast<int32_t>(inImage / tilesC) * TILE_SAMPLES;
    t.np = min(TILE_SAMPLES, static_cast<int32_t>(samples) - t.p0);
    return t;
}

/// Where sample @p sample of a channel lies in its volume.
struct Position
{
    int32_t d;
    int32_t h;
    int32_t w;
};
__device__ Position positionOf(const Args& a, int32_t sample)
{
    const uint32_t row = static_cast<uint32_t>(sample) / static_cast<uint32_t>(a.wo);
    const uint32_t plane = row / static_cast<uint32_t>(a.ho);
    return {static_cast<int32_t>(plane) * a.strideD,
            static_cast<int32_t>(row - plane * a.ho) * a.strideH,
            static_cast<int32_t>(sample - row * a.wo) * a.strideW};
}

/// The accesses of a tile side of @p WIDTH channels each that one thread makes.
template <int32_t WIDTH>
constexpr int32_t DENSE_PER_THREAD
    = (TILE_CHANNELS / WIDTH * TILE_SAMPLES + BLOCK_THREADS - 1) / BLOCK_THREADS;

template <int32_t WIDTH>
__device__ void loadDense(const Args& a, const Tile& t, const uint16_t* src, uint16_t (*lds)[PITCH])
{
    constexpr int32_t RUNS = TILE_CHANNELS / WIDTH;
    constexpr int32_t COUNT = DENSE_PER_THREAD<WIDTH>;
    // Every load is issued before the first one's data is needed.
    Pack<WIDTH> packs[COUNT];
#pragma unroll
    for(int32_t u = 0; u < COUNT; ++u)
    {
        const int32_t s = static_cast<int32_t>(threadIdx.x) + u * BLOCK_THREADS;
        const int32_t p = s / RUNS;
        const int32_t c = s % RUNS * WIDTH;
        if(p < t.np && c < t.nc)
        {
            packs[u] = *reinterpret_cast<const Pack<WIDTH>*>(
                src + t.dense + static_cast<int64_t>(t.p0 + p) * a.channels + t.c0 + c);
        }
    }
#pragma unroll
    for(int32_t u = 0; u < COUNT; ++u)
    {
        const int32_t s = static_cast<int32_t>(threadIdx.x) + u * BLOCK_THREADS;
        const int32_t p = s / RUNS;
        const int32_t c = s % RUNS * WIDTH;
        if(p < t.np && c < t.nc)
        {
#pragma unroll
            for(int32_t i = 0; i < WIDTH; ++i)
            {
                lds[c + i][p] = packs[u].v[i];
            }
        }
    }
}

template <int32_t WIDTH>
__device__ void storeDense(const Args& a, const Tile& t, uint16_t* dst, uint16_t (*lds)[PITCH])
{
    constexpr int32_t RUNS = TILE_CHANNELS / WIDTH;
#pragma unroll
    for(int32_t u = 0; u < DENSE_PER_THREAD<WIDTH>; ++u)
    {
        const int32_t s = static_cast<int32_t>(threadIdx.x) + u * BLOCK_THREADS;
        const int32_t p = s / RUNS;
        const int32_t c = s % RUNS * WIDTH;
        if(p < t.np && c < t.nc)
        {
            Pack<WIDTH> pack;
#pragma unroll
            for(int32_t i = 0; i < WIDTH; ++i)
            {
                pack.v[i] = lds[c + i][p];
            }
            *reinterpret_cast<Pack<WIDTH>*>(
                dst + t.dense + static_cast<int64_t>(t.p0 + p) * a.channels + t.c0 + c)
                = pack;
        }
    }
}

/// The scatter's writes, RUN samples of one row per access: with RUN > 0 a row of dX is
/// exactly wo pairs (sample, zero), RUN of which are one aligned store; RUN 0 writes element
/// by element.
template <int32_t RUN>
__device__ void storeScattered(const Args& a, const Tile& t, uint16_t* dst, uint16_t (*lds)[PITCH])
{
    constexpr int32_t STEP = RUN > 0 ? RUN : 1;
    constexpr int32_t RUNS = TILE_SAMPLES / STEP;
    const int64_t plane = static_cast<int64_t>(a.hi) * a.wi;
    for(int32_t s = static_cast<int32_t>(threadIdx.x); s < TILE_CHANNELS * RUNS; s += BLOCK_THREADS)
    {
        const int32_t c = s / RUNS;
        const int32_t p = s % RUNS * STEP;
        if(c >= t.nc || p >= t.np)
        {
            continue;
        }
        const Position at = positionOf(a, t.p0 + p);
        uint16_t* volume = dst + t.volume + (t.c0 + c) * plane * a.di;
        // The strideD x strideH x strideW elements of dX this sample owns.
        const int32_t dEnd = min(at.d + a.strideD, a.di);
        const int32_t hEnd = min(at.h + a.strideH, a.hi);
        const int32_t wEnd = min(at.w + a.strideW, a.wi);
        for(int32_t z = at.d; z < dEnd; ++z)
        {
            for(int32_t y = at.h; y < hEnd; ++y)
            {
                uint16_t* row = volume + z * plane + static_cast<int64_t>(y) * a.wi;
                const bool sampled = z == at.d && y == at.h;
                if constexpr(RUN > 0)
                {
                    Pack<2 * STEP> pack;
#pragma unroll
                    for(int32_t i = 0; i < STEP; ++i)
                    {
                        pack.v[2 * i] = sampled ? lds[c][p + i] : uint16_t{0};
                        pack.v[2 * i + 1] = 0;
                    }
                    *reinterpret_cast<Pack<2 * STEP>*>(row + at.w) = pack;
                }
                else
                {
                    for(int32_t x = at.w; x < wEnd; ++x)
                    {
                        row[x] = sampled && x == at.w ? lds[c][p] : uint16_t{0};
                    }
                }
            }
        }
    }
}

/// The sum over the depth taps of vector @p offset of the fp32 images of output plane
/// @p plane and channel @p channel in volume @p batch, rounded to fp16 once.
template <int32_t WIDTH>
__device__ Pack<WIDTH> sumTaps(const PlaneArgs& a,
                               const uint16_t* src,
                               uint32_t batch,
                               uint32_t channel,
                               uint32_t plane,
                               uint32_t offset)
{
    struct alignas(WIDTH > 4 ? 16 : 4 * WIDTH) Floats
    {
        float v[WIDTH];
    };
    const auto* images = reinterpret_cast<const float*>(src);
    float sums[WIDTH]{};
    for(int32_t t = 0; t < a.taps; ++t)
    {
        const int32_t image = static_cast<int32_t>(plane) + a.lead - t;
        if(image < 0 || image >= a.rows)
        {
            continue;
        }
        const int64_t line
            = static_cast<int64_t>(batch * a.rows + image) * a.srcCols + channel * a.taps + t;
        const Floats part
            = *reinterpret_cast<const Floats*>(images + line * a.run + offset * WIDTH);
#pragma unroll
        for(int32_t i = 0; i < WIDTH; ++i)
        {
            sums[i] += part.v[i];
        }
    }
    Pack<WIDTH> pack;
#pragma unroll
    for(int32_t i = 0; i < WIDTH; ++i)
    {
        pack.v[i] = __builtin_bit_cast(uint16_t, static_cast<_Float16>(sums[i]));
    }
    return pack;
}

/// ConvNcdhwPlanes16's block, WIDTH elements per access: consecutive vectors of dst.
template <int32_t WIDTH>
__device__ void swapAxes(const PlaneArgs& a, const uint16_t* src, uint16_t* dst, uint32_t block)
{
    const uint32_t runs = static_cast<uint32_t>(a.run / WIDTH);
    const uint32_t rows = static_cast<uint32_t>(a.dstRows);
    const uint32_t cols = static_cast<uint32_t>(a.cols);
    const uint32_t total = static_cast<uint32_t>(a.batch) * rows * cols * runs;
    const auto* in = reinterpret_cast<const Pack<WIDTH>*>(src);
    auto* out = reinterpret_cast<Pack<WIDTH>*>(dst);
    // Every load is issued before the first one's data is needed.
    Pack<WIDTH> packs[PLANE_VECTORS];
    const uint32_t first
        = block * static_cast<uint32_t>(BLOCK_THREADS * PLANE_VECTORS) + threadIdx.x;
#pragma unroll
    for(int32_t u = 0; u < PLANE_VECTORS; ++u)
    {
        const uint32_t i = first + u * BLOCK_THREADS;
        if(i < total)
        {
            const uint32_t line = i / runs;
            const uint32_t column = line / rows;
            const uint32_t row = line - column * rows;
            const uint32_t batch = column / cols;
            packs[u] = Pack<WIDTH>{};
            const uint32_t offset = i - line * runs;
            if(a.sum != 0)
            {
                packs[u] = sumTaps<WIDTH>(a, src, batch, column - batch * cols, row, offset);
            }
            else if(a.taps > 1)
            {
                const uint32_t channel = row / static_cast<uint32_t>(a.taps);
                const int32_t plane = static_cast<int32_t>(column - batch * cols) - a.lead
                                      + static_cast<int32_t>(row - channel * a.taps);
                if(row < static_cast<uint32_t>(a.rows) && plane >= 0 && plane < a.srcCols)
                {
                    packs[u] = in[((batch * (a.rows / a.taps) + channel) * a.srcCols + plane) * runs
                                  + offset];
                }
            }
            else if(row < static_cast<uint32_t>(a.rows))
            {
                packs[u] = in[((batch * a.rows + row) * a.srcCols + (column - batch * cols)) * runs
                              + offset];
            }
        }
    }
#pragma unroll
    for(int32_t u = 0; u < PLANE_VECTORS; ++u)
    {
        const uint32_t i = first + u * BLOCK_THREADS;
        if(i < total)
        {
            out[i] = packs[u];
        }
    }
}

} // namespace

extern "C" __global__ void __launch_bounds__(BLOCK_THREADS)
    ConvNcdhwGather16(const uint16_t* __restrict__ src,
                      uint16_t* __restrict__ dst,
                      int32_t batch,
                      int32_t channels,
                      int32_t di,
                      int32_t hi,
                      int32_t wi,
                      int32_t strideD,
                      int32_t strideH,
                      int32_t strideW,
                      int32_t dout,
                      int32_t ho,
                      int32_t wo)
{
    __shared__ uint16_t lds[TILE_CHANNELS][PITCH];
    const Args a{batch, channels, di, hi, wi, strideD, strideH, strideW, dout, ho, wo};
    const Tile t = tileOf(a);
    // A thread's elements are one sample of COUNT channels.
    constexpr int32_t COUNT = TILE_CHANNELS * TILE_SAMPLES / BLOCK_THREADS;
    static_assert(BLOCK_THREADS % TILE_SAMPLES == 0, "ConvNcdhwGather16 lanes");
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t p = tid % TILE_SAMPLES;
    if(p < t.np)
    {
        const Position at = positionOf(a, t.p0 + p);
        const int64_t plane = static_cast<int64_t>(hi) * wi;
        const uint16_t* sample
            = src + t.volume + at.d * plane + static_cast<int64_t>(at.h) * wi + at.w;
        uint16_t values[COUNT];
#pragma unroll
        for(int32_t u = 0; u < COUNT; ++u)
        {
            const int32_t c = tid / TILE_SAMPLES + u * (BLOCK_THREADS / TILE_SAMPLES);
            if(c < t.nc)
            {
                values[u] = sample[(t.c0 + c) * plane * di];
            }
        }
#pragma unroll
        for(int32_t u = 0; u < COUNT; ++u)
        {
            const int32_t c = tid / TILE_SAMPLES + u * (BLOCK_THREADS / TILE_SAMPLES);
            if(c < t.nc)
            {
                lds[c][p] = values[u];
            }
        }
    }
    __syncthreads();
    if(channels % 8 == 0)
    {
        storeDense<8>(a, t, dst, lds);
    }
    else
    {
        storeDense<1>(a, t, dst, lds);
    }
}

extern "C" __global__ void __launch_bounds__(BLOCK_THREADS)
    ConvNcdhwScatter16(const uint16_t* __restrict__ src,
                       uint16_t* __restrict__ dst,
                       int32_t batch,
                       int32_t channels,
                       int32_t di,
                       int32_t hi,
                       int32_t wi,
                       int32_t strideD,
                       int32_t strideH,
                       int32_t strideW,
                       int32_t dout,
                       int32_t ho,
                       int32_t wo)
{
    __shared__ uint16_t lds[TILE_CHANNELS][PITCH];
    const Args a{batch, channels, di, hi, wi, strideD, strideH, strideW, dout, ho, wo};
    const Tile t = tileOf(a);
    if(channels % 8 == 0)
    {
        loadDense<8>(a, t, src, lds);
    }
    else
    {
        loadDense<1>(a, t, src, lds);
    }
    __syncthreads();
    const bool pairs = strideW == 2 && wi == 2 * wo;
    if(pairs && wo % 4 == 0)
    {
        storeScattered<4>(a, t, dst, lds);
    }
    else if(pairs)
    {
        storeScattered<1>(a, t, dst, lds);
    }
    else
    {
        storeScattered<0>(a, t, dst, lds);
    }
}

extern "C" __global__ void __launch_bounds__(BLOCK_THREADS) ConvNcdhwPlanes16(PlaneLaunch launch)
{
    const int32_t block = static_cast<int32_t>(blockIdx.x);
    int32_t begin = 0;
#pragma unroll
    for(int32_t t = 0; t < PLANE_TASKS; ++t)
    {
        const int32_t end = launch.tasks[t].blockEnd;
        if(block >= begin && block < end)
        {
            const PlaneArgs a = launch.tasks[t].args;
            const auto* src = static_cast<const uint16_t*>(launch.tasks[t].src);
            auto* dst = static_cast<uint16_t*>(launch.tasks[t].dst);
            const auto local = static_cast<uint32_t>(block - begin);
            switch(planeWidth(a.run))
            {
            case 8:
                swapAxes<8>(a, src, dst, local);
                break;
            case 4:
                swapAxes<4>(a, src, dst, local);
                break;
            default:
                swapAxes<1>(a, src, dst, local);
                break;
            }
            return;
        }
        begin = end;
    }
    auto* zero = static_cast<Pack<8>*>(launch.zero);
#pragma unroll
    for(int32_t u = 0; u < PLANE_VECTORS; ++u)
    {
        const int64_t i = (static_cast<int64_t>(block - begin) * PLANE_VECTORS + u) * BLOCK_THREADS
                          + threadIdx.x;
        if(i < launch.zeroUnits)
        {
            zero[i] = Pack<8>{};
        }
    }
}
