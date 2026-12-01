// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

#ifndef HIPDNN_BWD_GRADIENT_SPLITS
#define HIPDNN_BWD_GRADIENT_SPLITS 2
#endif
static_assert(HIPDNN_BWD_GRADIENT_SPLITS >= 2 && HIPDNN_BWD_GRADIENT_SPLITS <= 4);

// One workgroup owns 64 output rows of one KV head. The two producer
// intervals are stored as [batch, head, split, row, channel] in each plane.
extern "C" __global__ __launch_bounds__(128) void fmha_bwd_c2_merge_gfx1250(
    const float* partK, const float* partV, hip_bfloat16* dk, hip_bfloat16* dv,
    int64_t batchK, int64_t headK, int64_t rowK,
    int64_t batchV, int64_t headV, int64_t rowV, float scale, int32_t length)
{
    constexpr int64_t width = 128;
    constexpr int64_t rows = 64;
    constexpr int64_t heads = 4;
    constexpr int64_t threads = 128;
    const int64_t batch = blockIdx.z;
    const int64_t head = blockIdx.y;
    const int64_t partialStride = static_cast<int64_t>(length) * width;
    constexpr int64_t splits = HIPDNN_BWD_GRADIENT_SPLITS;
    const int64_t base = (batch * heads + head) * splits * partialStride;
    const int64_t firstRow = blockIdx.x * rows;
    const int64_t lane = threadIdx.x;
    for(int64_t i = 0; i < rows && firstRow + i < length; ++i)
    {
        const auto row = firstRow + i;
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
        dk[batch * batchK + head * headK + row * rowK + lane] = hip_bfloat16(k * scale);
        dv[batch * batchV + head * headV + row * rowV + lane] = hip_bfloat16(v);
    }
}
