// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <hip/hip_runtime_api.h>

namespace hip_kernel_provider::gfx1250_sdpa_engine::grouped_backward
{
struct RowStrides
{
    int64_t seq, head;
};

struct Geometry
{
    int seq, cols, heads, kvHeads, dqk, dv;
    float scale;
    RowStrides q, dout, o, lse, dq;

    int group() const { return heads / kvHeads; }
    int rows() const { return seq * heads; }
};

hipError_t resolveKernels();
hipError_t pack(hipStream_t stream, const Geometry& g, int queryBegin, const float* q,
                const float* dout, const float* o, const float* lse, float* packedQ,
                float* packedDo, float* delta);
hipError_t derivative(hipStream_t stream, const Geometry& g, int queryBegin, float* p, float* ds,
                      const float* delta, const float* lse);
hipError_t scatter(hipStream_t stream, const Geometry& g, int queryBegin, const float* packedDq,
                   const float* lse, float* dq);
} // namespace hip_kernel_provider::gfx1250_sdpa_engine::grouped_backward
