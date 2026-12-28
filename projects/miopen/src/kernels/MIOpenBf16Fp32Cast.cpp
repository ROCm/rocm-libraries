// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Linear conversion between BF16 and FP32. BF16 is handled as raw bits, so no BF16 type is needed.

#ifndef MIOPEN_HIP_RUNTIME_COMPILE
#include <hip/hip_runtime.h>
#endif

#include "miopen_cstdint.hpp"

#ifndef BLOCK_SIZE
#define BLOCK_SIZE 256
#endif

// Elements converted by one work item
#ifndef UNROLL
#define UNROLL 4
#endif

__device__ inline uint32_t Bf16ToFp32Bits(uint16_t x) { return static_cast<uint32_t>(x) << 16; }

// Rounds to nearest, ties to even
__device__ inline uint16_t Fp32ToBf16Bits(uint32_t x)
{
    if((x & 0x7fffffffu) > 0x7f800000u)
        return static_cast<uint16_t>((x >> 16) | 0x40u); // quiet NaN
    return static_cast<uint16_t>((x + 0x7fffu + ((x >> 16) & 1u)) >> 16);
}

__device__ inline uint64_t FirstElement()
{
    return (static_cast<uint64_t>(blockIdx.x) * BLOCK_SIZE + threadIdx.x) * UNROLL;
}

extern "C" __global__ __launch_bounds__(BLOCK_SIZE) void CastBf16ToFp32(
    const uint16_t* __restrict__ in, uint32_t* __restrict__ out, uint64_t size)
{
    const uint64_t begin = FirstElement();
    for(uint64_t i = begin; i < begin + UNROLL && i < size; ++i)
        out[i] = Bf16ToFp32Bits(in[i]);
}

extern "C" __global__ __launch_bounds__(BLOCK_SIZE) void CastFp32ToBf16(
    const uint32_t* __restrict__ in, uint16_t* __restrict__ out, uint64_t size)
{
    const uint64_t begin = FirstElement();
    for(uint64_t i = begin; i < begin + UNROLL && i < size; ++i)
        out[i] = Fp32ToBf16Bits(in[i]);
}
