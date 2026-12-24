// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#if defined(HIPDNN_BWD_D256_MQA_MERGE) || defined(HIPDNN_BWD_RUNTIME_FP16_MERGE)
#include <hip/hip_fp16.h>
using GradientElement = __half;
#elif defined(HIPDNN_BWD_D203_FP32_MERGE) || defined(HIPDNN_BWD_RUNTIME_FP32_MERGE)
using GradientElement = float;
#else
using GradientElement = hip_bfloat16;
#endif

#include <cstdint>

#if !defined(HIPDNN_BWD_RUNTIME_SPLIT_MERGE)
#ifndef HIPDNN_BWD_GRADIENT_SPLITS
#define HIPDNN_BWD_GRADIENT_SPLITS 2
#endif
#if defined(HIPDNN_BWD_D64_MQA_MERGE)
static_assert(HIPDNN_BWD_GRADIENT_SPLITS == 2 || HIPDNN_BWD_GRADIENT_SPLITS == 4
              || HIPDNN_BWD_GRADIENT_SPLITS == 8);
#elif defined(HIPDNN_BWD_D256_MQA_MERGE)
static_assert(HIPDNN_BWD_GRADIENT_SPLITS == 4 || HIPDNN_BWD_GRADIENT_SPLITS == 8);
#elif defined(HIPDNN_BWD_D203_FP32_MERGE)
static_assert(HIPDNN_BWD_GRADIENT_SPLITS == 5);
#else
static_assert(HIPDNN_BWD_GRADIENT_SPLITS >= 2 && HIPDNN_BWD_GRADIENT_SPLITS <= 4);
#endif
#endif

#if defined(HIPDNN_BWD_RUNTIME_SPLIT_MERGE)
// One workgroup owns 64 rows of one KV head. Each partial plane uses
// [batch, head, split, row, channel] order with gridDim.y == numKvHeads.
extern "C" __global__ __launch_bounds__(128) void fmha_bwd_c2_merge_gfx1250(const float* partK,
                                                                            const float* partV,
                                                                            GradientElement* dk,
                                                                            GradientElement* dv,
                                                                            int64_t batchK,
                                                                            int64_t headK,
                                                                            int64_t rowK,
                                                                            int64_t batchV,
                                                                            int64_t headV,
                                                                            int64_t rowV,
                                                                            float scale,
                                                                            int32_t length,
                                                                            int32_t width,
                                                                            int32_t splits)
{
    constexpr int64_t rows = 64;
    constexpr int64_t threads = 128;
    const int64_t batch = blockIdx.z;
    const int64_t head = blockIdx.y;
    const int64_t heads = gridDim.y;
    const int64_t width64 = width;
    const int64_t splits64 = splits;
    const int64_t partialStride = static_cast<int64_t>(length) * width64;
    const int64_t base = (batch * heads + head) * splits64 * partialStride;
    const int64_t firstRow = blockIdx.x * rows;
    if(width64 == 64)
    {
        const int64_t lane = threadIdx.x & 63;
        for(int64_t i = threadIdx.x >> 6; i < rows && firstRow + i < length; i += 2)
        {
            const auto row = firstRow + i;
            const auto idx = base + row * width64 + lane;
            // Do not round the partials or apply scale before the ordered FP32 sum.
            float k = partK[idx];
            float v = partV[idx];
            for(int64_t s = 1; s < splits64; ++s)
            {
                k += partK[idx + s * partialStride];
                v += partV[idx + s * partialStride];
            }
            dk[batch * batchK + head * headK + row * rowK + lane] = GradientElement(k * scale);
            dv[batch * batchV + head * headV + row * rowV + lane] = GradientElement(v);
        }
        return;
    }
    for(int64_t i = 0; i < rows && firstRow + i < length; ++i)
    {
        const auto row = firstRow + i;
        for(int64_t lane = threadIdx.x; lane < width64; lane += threads)
        {
            const auto idx = base + row * width64 + lane;
            // Do not round the partials or apply scale before the ordered FP32 sum.
            float k = partK[idx];
            float v = partV[idx];
            for(int64_t s = 1; s < splits64; ++s)
            {
                k += partK[idx + s * partialStride];
                v += partV[idx + s * partialStride];
            }
            dk[batch * batchK + head * headK + row * rowK + lane] = GradientElement(k * scale);
            dv[batch * batchV + head * headV + row * rowV + lane] = GradientElement(v);
        }
    }
}
#else
// One workgroup owns 64 rows of one KV head. Each partial plane uses
// [batch, head, split, row, channel] order.
extern "C" __global__ __launch_bounds__(128) void fmha_bwd_c2_merge_gfx1250(const float* partK,
                                                                            const float* partV,
                                                                            GradientElement* dk,
                                                                            GradientElement* dv,
                                                                            int64_t batchK,
                                                                            int64_t headK,
                                                                            int64_t rowK,
                                                                            int64_t batchV,
                                                                            int64_t headV,
                                                                            int64_t rowV,
                                                                            float scale,
                                                                            int32_t length)
{
#if defined(HIPDNN_BWD_D64_MQA_MERGE)
    constexpr int64_t width = 64;
    constexpr int64_t heads = 1;
#elif defined(HIPDNN_BWD_D256_MQA_MERGE)
    constexpr int64_t width = 256;
    constexpr int64_t heads = 1;
#elif defined(HIPDNN_BWD_D203_FP32_MERGE)
    constexpr int64_t width = 203;
    constexpr int64_t heads = 2;
#else
    constexpr int64_t width = 128;
    constexpr int64_t heads = 4;
#endif
#if defined(HIPDNN_BWD_D203_FP32_MERGE)
    constexpr int64_t rows = 8;
#else
    constexpr int64_t rows = 64;
#endif
    constexpr int64_t threads = 128;
    const int64_t batch = blockIdx.z;
    const int64_t head = blockIdx.y;
    const int64_t partialStride = static_cast<int64_t>(length) * width;
    constexpr int64_t splits = HIPDNN_BWD_GRADIENT_SPLITS;
    const int64_t base = (batch * heads + head) * splits * partialStride;
    const int64_t firstRow = blockIdx.x * rows;
#if defined(HIPDNN_BWD_D64_MQA_MERGE)
    const int64_t lane = threadIdx.x % width;
    for(int64_t i = threadIdx.x / width; i < rows && firstRow + i < length; i += threads / width)
#else
#if !defined(HIPDNN_BWD_D256_MQA_MERGE) && !defined(HIPDNN_BWD_D203_FP32_MERGE)
    const int64_t lane = threadIdx.x;
#endif
    for(int64_t i = 0; i < rows && firstRow + i < length; ++i)
#endif
    {
        const auto row = firstRow + i;
#if defined(HIPDNN_BWD_D256_MQA_MERGE) || defined(HIPDNN_BWD_D203_FP32_MERGE)
        for(int64_t lane = threadIdx.x; lane < width; lane += threads)
        {
#endif
            const auto idx = base + row * width + lane;
            // Do not round the partials or apply scale before the ordered FP32 sum.
            float k = partK[idx];
            float v = partV[idx];
#pragma unroll
            for(int64_t s = 1; s < splits; ++s)
            {
                k += partK[idx + s * partialStride];
                v += partV[idx + s * partialStride];
            }
            dk[batch * batchK + head * headK + row * rowK + lane] = GradientElement(k * scale);
            dv[batch * batchV + head * headV + row * rowV + lane] = GradientElement(v);
#if defined(HIPDNN_BWD_D256_MQA_MERGE) || defined(HIPDNN_BWD_D203_FP32_MERGE)
        }
#endif
    }
}
#endif
