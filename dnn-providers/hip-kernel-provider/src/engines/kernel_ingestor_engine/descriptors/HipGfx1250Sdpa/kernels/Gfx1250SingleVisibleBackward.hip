// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "SingleVisibleBackwardContract.hpp"

#include <cmath>
#include <cstdint>
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

namespace hip_kernel_provider::gfx1250_sdpa_engine::single_visible_backward
{
namespace
{
constexpr int LANES = 32;
constexpr int THREADS = 256;
constexpr int PADDED_THREADS = 128;
constexpr int KEYS_PER_TILE = 16;
constexpr int WAVES = THREADS / LANES;
using Bf16 = hip_bfloat16;
static_assert(sizeof(Bf16) == 2);

__device__ float waveSum(float x)
{
    for(int step = LANES / 2; step > 0; step /= 2)
    {
        x += __shfl_down(x, step, LANES);
    }
    return x;
}

__device__ __forceinline__ void visibleKeyKernelImpl(Geometry g, Buffers buffers)
{
    const auto batch = static_cast<int64_t>(blockIdx.x);
    const auto row = batch * g.heads;
    const auto key = batch * g.keys;
    const auto* q = static_cast<const Bf16*>(buffers.data[Q]) + row * DQK;
    const auto* k = static_cast<const Bf16*>(buffers.data[K]) + key * DQK;
    const auto* v = static_cast<const Bf16*>(buffers.data[V]) + key * DV_WIDTH;
    const auto* o = static_cast<const Bf16*>(buffers.data[O]) + row * DV_WIDTH;
    const auto* dout = static_cast<const Bf16*>(buffers.data[DO]) + row * DV_WIDTH;
    const auto* lse = static_cast<const float*>(buffers.data[LSE]) + row;
    auto* dq = static_cast<Bf16*>(buffers.data[DQ]) + row * DQK;
    auto* dk = static_cast<Bf16*>(buffers.data[DK]) + key * DQK;
    auto* dv = static_cast<Bf16*>(buffers.data[DV]) + key * DV_WIDTH;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid % LANES;

    __shared__ bool live[MAX_QUERY_HEADS];
    __shared__ float dKeyWeight[MAX_QUERY_HEADS];
    __shared__ float dValueWeight[MAX_QUERY_HEADS];

    // One tile per batch and one wave per query head at a time. Only j=0
    // survives the top-left mask. Use the supplied O and LSE just as a general
    // SDPA backward does, rather than assuming that P==1 and O==V exactly.
    for(int h = tid / LANES; h < g.heads; h += WAVES)
    {
        const float norm = lse[h];
        const bool valid = !isinf(norm);
        if(lane == 0)
        {
            live[h] = valid;
        }
        float dS = 0.0F;
        if(valid)
        {
            float score = 0.0F;
            for(int d = lane; d < DQK; d += LANES)
            {
                score = fmaf(float(q[h * DQK + d]), float(k[d]), score);
            }
            float dP = 0.0F;
            float delta = 0.0F;
            for(int d = lane; d < DV_WIDTH; d += LANES)
            {
                const float grad = float(dout[h * DV_WIDTH + d]);
                dP = fmaf(grad, float(v[d]), dP);
                delta = fmaf(grad, float(o[h * DV_WIDTH + d]), delta);
            }
            score = waveSum(score);
            dP = waveSum(dP);
            delta = waveSum(delta);
            if(lane == 0)
            {
                const float p = expf(score * g.scale - norm);
                dS = g.scale * (p * (dP - delta));
                dKeyWeight[h] = dS;
                dValueWeight[h] = p;
            }
            dS = __shfl(dS, 0, LANES);
        }
        for(int d = lane; d < DQK; d += LANES)
        {
            dq[h * DQK + d] = valid ? dS * float(k[d]) : 0.0F;
        }
    }
    __syncthreads();

    // dK and dV are shared across query heads. One thread owns each column,
    // so it can sum in FP32 and write BF16 once, without atomics or scratch.
    for(int d = tid; d < DQK; d += THREADS)
    {
        float dkSum = 0.0F;
        float dvSum = 0.0F;
        for(int h = 0; h < g.heads; ++h)
        {
            if(live[h])
            {
                dkSum = fmaf(dKeyWeight[h], float(q[h * DQK + d]), dkSum);
                if(d < DV_WIDTH)
                {
                    dvSum = fmaf(dValueWeight[h], float(dout[h * DV_WIDTH + d]), dvSum);
                }
            }
        }
        dk[d] = dkSum;
        if(d < DV_WIDTH)
        {
            dv[d] = dvSum;
        }
    }
}

__device__ __forceinline__ void paddedMhaKernelImpl(Geometry g, Buffers buffers)
{
    const auto batch = static_cast<int>(blockIdx.z);
    const auto head = static_cast<int>(blockIdx.y);
    const auto tile = static_cast<int>(blockIdx.x);
    const auto thread = static_cast<int>(threadIdx.x);
    constexpr auto width = PADDED_WIDTH;
    const int64_t qRow = static_cast<int64_t>(batch) * g.heads + head;
    const int64_t kRow = static_cast<int64_t>(batch) * g.keys * g.heads + head;
    auto* dk = static_cast<Bf16*>(buffers.data[DK]);
    auto* dv = static_cast<Bf16*>(buffers.data[DV]);

    // The first wave of tile zero owns the only visible key and the query row.
    // No other workgroup reads attention inputs or writes those gradients.
    if(tile == 0 && thread < LANES)
    {
        const auto qOffset = qRow * width;
        const auto kOffset = kRow * width;
        auto* dq = static_cast<Bf16*>(buffers.data[DQ]) + qOffset;
        const auto norm = static_cast<const float*>(buffers.data[LSE])[qRow];
        const bool live = static_cast<const int32_t*>(buffers.data[Q_LENGTH])[batch] > 0
                          && static_cast<const int32_t*>(buffers.data[KV_LENGTH])[batch] > 0
                          && !isinf(norm);
        if(live)
        {
            const auto* q = static_cast<const Bf16*>(buffers.data[Q]) + qOffset;
            const auto* k = static_cast<const Bf16*>(buffers.data[K]) + kOffset;
            const auto* v = static_cast<const Bf16*>(buffers.data[V]) + kOffset;
            const auto* o = static_cast<const Bf16*>(buffers.data[O]) + qOffset;
            const auto* dout = static_cast<const Bf16*>(buffers.data[DO]) + qOffset;
            float score = 0.0F;
            float dp = 0.0F;
            float delta = 0.0F;
#pragma unroll
            for(int d = thread; d < width; d += LANES)
            {
                score = fmaf(float(q[d]), float(k[d]), score);
                dp = fmaf(float(dout[d]), float(v[d]), dp);
                delta = fmaf(float(dout[d]), float(o[d]), delta);
            }
            score = waveSum(score);
            dp = waveSum(dp);
            delta = waveSum(delta);
            const auto p = expf(__shfl(score, 0, LANES) * g.scale - norm);
            const auto ds = p * (__shfl(dp, 0, LANES) - __shfl(delta, 0, LANES)) * g.scale;
#pragma unroll
            for(int d = thread; d < width; d += LANES)
            {
                dq[d] = ds * float(k[d]);
                dk[kOffset + d] = ds * float(q[d]);
                dv[kOffset + d] = p * float(dout[d]);
            }
        }
        else
        {
#pragma unroll
            for(int d = thread; d < width; d += LANES)
            {
                dq[d] = Bf16{};
                dk[kOffset + d] = Bf16{};
                dv[kOffset + d] = Bf16{};
            }
        }
    }

    // Zero invisible keys and physical padding, including when Q or KV is empty.
    constexpr int vec = sizeof(uint4) / sizeof(Bf16);
    const auto first = tile * KEYS_PER_TILE;
    if((reinterpret_cast<uintptr_t>(dk) | reinterpret_cast<uintptr_t>(dv)) % alignof(uint4) == 0)
    {
#pragma unroll
        for(int i = thread * vec; i < KEYS_PER_TILE * width; i += PADDED_THREADS * vec)
        {
            const auto row = first + i / width;
            if(row != 0 && row < g.keys)
            {
                const auto offset = (kRow + row * g.heads) * width + i % width;
                *reinterpret_cast<uint4*>(dk + offset) = uint4{};
                *reinterpret_cast<uint4*>(dv + offset) = uint4{};
            }
        }
    }
    else
    {
        for(int row = first; row < first + KEYS_PER_TILE && row < g.keys; ++row)
        {
            if(row != 0)
            {
                const auto offset = (kRow + row * g.heads) * width + thread;
                dk[offset] = Bf16{};
                dv[offset] = Bf16{};
            }
        }
    }
}

template <typename T>
__device__ void clearTail(T* out, int64_t elements)
{
    // Keep each wave's stores contiguous while capping the number of workgroups.
    const auto tid = static_cast<int64_t>(blockIdx.x) * THREADS + threadIdx.x;
    const auto stride = static_cast<int64_t>(gridDim.x) * THREADS;
    for(auto i = tid; i < elements; i += stride)
    {
        out[i] = T{};
    }
}

__device__ __forceinline__ void invisibleKeysKernelImpl(int keys, Bf16* dk, Bf16* dv)
{
    const int64_t width = blockIdx.z == 0 ? DQK : DV_WIDTH;
    auto* out = (blockIdx.z == 0 ? dk : dv) + (static_cast<int64_t>(blockIdx.y) * keys + 1) * width;
    const auto elements = (keys - int64_t{1}) * width;
    // Both widths keep the tail start aligned when the buffer is aligned.
    // Use vector stores when possible without requiring a vector-aligned ABI.
    constexpr int VEC = sizeof(uint4) / sizeof(Bf16);
    static_assert(DQK % VEC == 0 && DV_WIDTH % VEC == 0);
    if(reinterpret_cast<uintptr_t>(out) % alignof(uint4) == 0)
    {
        clearTail(reinterpret_cast<uint4*>(out), elements / VEC);
    }
    else
    {
        clearTail(out, elements);
    }
}
} // namespace
} // namespace hip_kernel_provider::gfx1250_sdpa_engine::single_visible_backward

extern "C" __global__ __launch_bounds__(256) void hkp_single_visible_key(
    hip_kernel_provider::gfx1250_sdpa_engine::single_visible_backward::Geometry g,
    hip_kernel_provider::gfx1250_sdpa_engine::single_visible_backward::Buffers buffers)
{
    hip_kernel_provider::gfx1250_sdpa_engine::single_visible_backward::visibleKeyKernelImpl(
        g, buffers);
}

extern "C" __global__ __launch_bounds__(128) void hkp_single_visible_padded_mha(
    hip_kernel_provider::gfx1250_sdpa_engine::single_visible_backward::Geometry g,
    hip_kernel_provider::gfx1250_sdpa_engine::single_visible_backward::Buffers buffers)
{
    hip_kernel_provider::gfx1250_sdpa_engine::single_visible_backward::paddedMhaKernelImpl(g,
                                                                                           buffers);
}

extern "C" __global__ __launch_bounds__(256) void hkp_single_visible_invisible_keys(int keys,
                                                                                    uint16_t* dk,
                                                                                    uint16_t* dv)
{
    hip_kernel_provider::gfx1250_sdpa_engine::single_visible_backward::invisibleKeysKernelImpl(
        keys, reinterpret_cast<hip_bfloat16*>(dk), reinterpret_cast<hip_bfloat16*>(dv));
}
