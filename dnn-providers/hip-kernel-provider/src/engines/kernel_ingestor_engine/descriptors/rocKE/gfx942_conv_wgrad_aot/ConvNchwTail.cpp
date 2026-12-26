// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "ConvNchwTailContract.hpp"
#include <hip/hip_runtime.h>

namespace tail = hkp_conv_nchw_tail;

namespace
{

__device__ inline uint16_t toBits(float value, int32_t bf16)
{
    if(bf16 != 0)
    {
        return __builtin_bit_cast(uint16_t, static_cast<__bf16>(value));
    }
    return __builtin_bit_cast(uint16_t, static_cast<_Float16>(value));
}

/// Sums @p S slabs at @p p (stride @p slabStride) in order, slab 0 first: every load issued
/// before the first add.
template <int32_t S>
__device__ inline float foldFixed(const float* __restrict__ p, int64_t slabStride)
{
    float v[S];
#pragma unroll
    for(int32_t s = 0; s < S; ++s)
    {
        v[s] = p[s * slabStride];
    }
    float acc = v[0];
#pragma unroll
    for(int32_t s = 1; s < S; ++s)
    {
        acc += v[s];
    }
    return acc;
}

/// The same fold for any slab count: chunks of 8 loads, summed in order.
__device__ inline float foldAny(const float* __restrict__ p, int64_t slabStride, int32_t slabs)
{
    float acc = 0.0f;
    for(int32_t s0 = 0; s0 < slabs; s0 += 8)
    {
        float v[8];
#pragma unroll
        for(int32_t s = 0; s < 8; ++s)
        {
            v[s] = s0 + s < slabs ? p[(s0 + s) * slabStride] : 0.0f;
        }
#pragma unroll
        for(int32_t s = 0; s < 8; ++s)
        {
            if(s0 + s < slabs)
            {
                acc = s0 + s == 0 ? v[s] : acc + v[s];
            }
        }
    }
    return acc;
}

template <int32_t S>
__device__ void tailTile(const tail::Args& a,
                         const float* __restrict__ src,
                         int32_t rt,
                         int32_t ct,
                         int32_t pitch,
                         uint16_t* lds)
{
    const int32_t elements = rt * ct;
    float acc[tail::ELEMENTS_PER_THREAD];
#pragma unroll
    for(int32_t e = 0; e < tail::ELEMENTS_PER_THREAD; ++e)
    {
        const int32_t i = static_cast<int32_t>(threadIdx.x) + e * tail::BLOCK_THREADS;
        acc[e] = 0.0f;
        if(i < elements)
        {
            const int32_t r = i / ct;
            const int32_t c = i - r * ct;
            const float* p = src + static_cast<int64_t>(r) * a.cols + c;
            if constexpr(S > 0)
            {
                acc[e] = foldFixed<S>(p, a.slabStride);
            }
            else
            {
                acc[e] = foldAny(p, a.slabStride, a.slabs);
            }
        }
    }
#pragma unroll
    for(int32_t e = 0; e < tail::ELEMENTS_PER_THREAD; ++e)
    {
        const int32_t i = static_cast<int32_t>(threadIdx.x) + e * tail::BLOCK_THREADS;
        if(i < elements)
        {
            const int32_t r = i / ct;
            const int32_t c = i - r * ct;
            lds[c * pitch + r] = toBits(acc[e], a.bf16);
        }
    }
}

} // namespace

extern "C" __global__ void __launch_bounds__(tail::BLOCK_THREADS) ConvNchwTail(tail::Args a)
{
    __shared__ uint16_t lds[tail::LDS_ELEMENTS];
    const int32_t tiles = a.tilesRows * a.tilesCols;
    const int32_t block = static_cast<int32_t>(blockIdx.x);
    const int32_t b = block / tiles;
    const int32_t t = block - b * tiles;
    const int32_t tr = t / a.tilesCols;
    const int32_t tc = t - tr * a.tilesCols;
    const int32_t r0 = tr * a.tileRows;
    const int32_t c0 = tc * a.tileCols;
    const int32_t rt = min(a.tileRows, a.rows - r0);
    const int32_t ct = min(a.tileCols, a.cols - c0);
    // An odd line pitch keeps a wave's LDS stores (consecutive lines) off one bank.
    const int32_t pitch = rt | 1;
    const float* src = a.src + static_cast<int64_t>(b / a.perGroup) * a.groupStride
                       + static_cast<int64_t>(b % a.perGroup) * a.batchStride
                       + static_cast<int64_t>(r0) * a.cols + c0;
    switch(a.slabs)
    {
    case 1:
        tailTile<1>(a, src, rt, ct, pitch, lds);
        break;
    case 2:
        tailTile<2>(a, src, rt, ct, pitch, lds);
        break;
    case 3:
        tailTile<3>(a, src, rt, ct, pitch, lds);
        break;
    case 4:
        tailTile<4>(a, src, rt, ct, pitch, lds);
        break;
    case 8:
        tailTile<8>(a, src, rt, ct, pitch, lds);
        break;
    case 16:
        tailTile<16>(a, src, rt, ct, pitch, lds);
        break;
    default:
        tailTile<0>(a, src, rt, ct, pitch, lds);
        break;
    }
    __syncthreads();
    auto* dst = static_cast<uint16_t*>(a.dst) + static_cast<int64_t>(b) * a.rows * a.cols
                + static_cast<int64_t>(c0) * a.rows + r0;
    const int32_t elements = rt * ct;
#pragma unroll
    for(int32_t e = 0; e < tail::ELEMENTS_PER_THREAD; ++e)
    {
        const int32_t i = static_cast<int32_t>(threadIdx.x) + e * tail::BLOCK_THREADS;
        if(i < elements)
        {
            const int32_t c = i / rt;
            const int32_t r = i - c * rt;
            dst[static_cast<int64_t>(c) * a.rows + r] = lds[c * pitch + r];
        }
    }
}
