// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "ShortMhaBackwardLaunch.hpp"

namespace hip_kernel_provider::gfx1250_sdpa_engine::short_mha_backward
{
namespace
{
using U8 = uint16_t __attribute__((ext_vector_type(8)));
using U16 = uint16_t __attribute__((ext_vector_type(16)));
using B8 = __bf16 __attribute__((ext_vector_type(8)));
using B16 = __bf16 __attribute__((ext_vector_type(16)));
using F8 = float __attribute__((ext_vector_type(8)));
constexpr float LOG2E = 1.4426950408889634F;

__device__ __forceinline__ U8 load8(const uint16_t* ptr)
{
    return *reinterpret_cast<const U8*>(ptr);
}

__device__ __forceinline__ U16 concatenate(U8 lo, U8 hi)
{
    return __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7,
                                         8, 9, 10, 11, 12, 13, 14, 15);
}

__device__ __forceinline__ F8 widen(U8 value)
{
    return __builtin_convertvector(__builtin_bit_cast(B8, value), F8);
}

__device__ __forceinline__ U8 narrow(F8 value)
{
    return __builtin_bit_cast(U8, __builtin_convertvector(value, B8));
}

__device__ __forceinline__ F8 mma(U8 a, U8 b, F8 c, U8 aHi, U8 bHi)
{
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_f32_16x16x32_bf16(
        false, __builtin_bit_cast(B16, concatenate(a, aHi)),
        false, __builtin_bit_cast(B16, concatenate(b, bHi)), 0, c, false, false);
#else
    return c;
#endif
}

__device__ __forceinline__ float exp2(float value)
{
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_exp2f(value);
#else
    return exp2f(value);
#endif
}

// The upper K16 half carries the BF16 residual of P or dS. This is the
// compensated contraction from tile_shared_backward.py, not a BF16-only P/dS.
__device__ __forceinline__ F8 compensated(U8 source, F8 weights)
{
    const auto lo = narrow(weights);
    const auto hi = narrow(weights - widen(lo));
    auto finiteSource = source;
#pragma unroll
    for(int i = 0; i < 8; ++i)
    {
        if((source[i] & 0x7FFF) >= 0x7F80)
        {
            finiteSource[i] = 0;
        }
    }
    return mma(source, lo, F8{}, finiteSource, hi);
}

template<int Heads>
__device__ __forceinline__ void gradient(const uint16_t* source, uint16_t* output,
                                          F8 weights, float scale, int head, int inner, int low)
{
#pragma unroll
    for(int d = 0; d < HEAD_DIM / SEQUENCE; ++d)
    {
        U8 transposed{};
#pragma unroll
        for(int i = 0; i < 8; ++i)
        {
            transposed[i] = source[((low + i) * Heads + head) * HEAD_DIM + d * SEQUENCE + inner];
        }
        const auto result = narrow(compensated(transposed, weights) * scale);
        // C's row is the feature; its column is the output sequence row.
#pragma unroll
        for(int i = 0; i < 8; ++i)
        {
            output[(inner * Heads + head) * HEAD_DIM + d * SEQUENCE + low + i] = result[i];
        }
    }
}

// A direct port of the qualified S16 separate producer. Native K32 slots are
// K=16*(slot/8)+8*(lane/16)+slot%8; C/D is (row=low+r,column=inner).
// Every (head,z-role) owns disjoint output rows; no atomics or merge launch.
template<int Heads>
__global__ __launch_bounds__(THREADS) void shortMhaKernel(Buffers buffers, float scale)
{
    const int head = blockIdx.y;
    const int lane = threadIdx.x;
    const int inner = lane % SEQUENCE;
    const int low = (lane / SEQUENCE) * 8;
    const auto* q = static_cast<const uint16_t*>(buffers.data[Q]);
    const auto* k = static_cast<const uint16_t*>(buffers.data[K]);
    const auto* v = static_cast<const uint16_t*>(buffers.data[V]);
    const auto* o = static_cast<const uint16_t*>(buffers.data[O]);
    const auto* dout = static_cast<const uint16_t*>(buffers.data[DO]);
    const auto* lse = static_cast<const float*>(buffers.data[LSE]);
    const int row = (inner * Heads + head) * HEAD_DIM + low;
    F8 scores{}, dp{};
#pragma unroll
    for(int d = 0; d < HEAD_DIM; d += 32)
    {
        scores = mma(load8(q + row + d), load8(k + row + d), scores,
                     load8(q + row + d + 16), load8(k + row + d + 16));
        dp = mma(load8(dout + row + d), load8(v + row + d), dp,
                 load8(dout + row + d + 16), load8(v + row + d + 16));
    }
    float rowDelta = 0;
#pragma unroll
    for(int d = 0; d < HEAD_DIM; d += SEQUENCE)
    {
        const auto saved = widen(load8(o + row + d));
        const auto dy = widen(load8(dout + row + d));
#pragma unroll
        for(int i = 0; i < 8; ++i)
        {
            rowDelta += saved[i] * dy[i];
        }
    }
    rowDelta += __shfl_xor(rowDelta, 16, THREADS);
    F8 probabilities{}, deltas{};
#pragma unroll
    for(int r = 0; r < 8; ++r)
    {
        const int query = low + r;
        const float delta = __shfl(rowDelta, query, THREADS);
        const float p = exp2((scores[r] * scale - lse[head * SEQUENCE + query]) * LOG2E);
        probabilities[r] = p;
        deltas[r] = p * (dp[r] - delta);
    }

    if(blockIdx.z == 0)
    {
        __shared__ float ds[SEQUENCE][SEQUENCE];
#pragma unroll
        for(int r = 0; r < 8; ++r)
        {
            ds[low + r][inner] = deltas[r];
        }
        __syncthreads();
        F8 transposed{};
#pragma unroll
        for(int r = 0; r < 8; ++r)
        {
            transposed[r] = ds[inner][low + r];
        }
        gradient<Heads>(k, static_cast<uint16_t*>(buffers.data[DQ]), transposed,
                        scale, head, inner, low);
    }
    else
    {
        gradient<Heads>(q, static_cast<uint16_t*>(buffers.data[DK]), deltas,
                        scale, head, inner, low);
        gradient<Heads>(dout, static_cast<uint16_t*>(buffers.data[DV]), probabilities,
                        1.0F, head, inner, low);
    }
}

template<int Heads>
hipError_t resolve()
{
    hipFuncAttributes attributes{};
    return hipFuncGetAttributes(&attributes, reinterpret_cast<const void*>(shortMhaKernel<Heads>));
}

template<int Heads>
hipError_t enqueue(hipStream_t stream, float scale, Buffers buffers)
{
    shortMhaKernel<Heads><<<dim3(1, Heads, 2), THREADS, 0, stream>>>(buffers, scale);
    return hipGetLastError();
}
} // namespace

hipError_t resolveKernels(int heads)
{
    switch(heads)
    {
    case 4: return resolve<4>();
    case 8: return resolve<8>();
    case 16: return resolve<16>();
    case 32: return resolve<32>();
    default: return hipErrorInvalidValue;
    }
}

hipError_t launch(hipStream_t stream, int heads, float scale, Buffers buffers)
{
    switch(heads)
    {
    case 4: return enqueue<4>(stream, scale, buffers);
    case 8: return enqueue<8>(stream, scale, buffers);
    case 16: return enqueue<16>(stream, scale, buffers);
    case 32: return enqueue<32>(stream, scale, buffers);
    default: return hipErrorInvalidValue;
    }
}
} // namespace hip_kernel_provider::gfx1250_sdpa_engine::short_mha_backward
