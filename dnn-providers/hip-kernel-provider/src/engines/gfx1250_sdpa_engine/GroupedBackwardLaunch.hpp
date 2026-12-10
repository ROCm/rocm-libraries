// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstdint>
#include <hip/hip_runtime_api.h>

namespace hip_kernel_provider::gfx1250_sdpa_engine::grouped_backward
{
struct RowStrides
{
    int64_t seq, head, batch;
};

struct Geometry
{
    int seq, cols, heads, kvHeads, dqk, dv, batch;
    float scale;
    RowStrides q, dout, o, lse, dq;

    int group() const
    {
        return heads / kvHeads;
    }
    int rows() const
    {
        return seq * heads;
    }
    int contractions() const
    {
        return batch * kvHeads;
    }
};

// The device pointer table has one plane per GEMM operand. Inside a plane,
// matrices are ordered by (batch, KV head), just like the packed rows.
enum MatrixSlot
{
    PACKED_Q,
    PACKED_DO,
    PACKED_DQ,
    P,
    DS,
    KEYS,
    VALUES,
    D_KEYS,
    D_VALUES,
    MATRIX_COUNT
};

struct MatrixView
{
    float* data;
    int64_t batch, head;
    int leading;
};

struct GemmMatrices
{
    std::array<MatrixView, MATRIX_COUNT> views;
};

struct KvTransfer
{
    float* native;
    float* packed;
    RowStrides strides;
};

hipError_t resolveKernels(bool usesPointers, bool packsKv);
hipError_t packKv(hipStream_t stream, const Geometry& g, KvTransfer k, KvTransfer v);
hipError_t
    scatterKv(hipStream_t stream, const Geometry& g, KvTransfer dk, KvTransfer dv, bool accumulate);
hipError_t
    buildPointers(hipStream_t stream, const Geometry& g, GemmMatrices matrices, float** pointers);
hipError_t pack(hipStream_t stream,
                const Geometry& g,
                int queryBegin,
                const float* q,
                const float* dout,
                const float* o,
                const float* lse,
                float* packedQ,
                float* packedDo,
                float* delta);
hipError_t derivative(hipStream_t stream,
                      const Geometry& g,
                      int queryBegin,
                      float* p,
                      float* ds,
                      const float* delta,
                      const float* lse);
hipError_t scatter(hipStream_t stream,
                   const Geometry& g,
                   int queryBegin,
                   const float* packedDq,
                   const float* lse,
                   float* dq);
} // namespace hip_kernel_provider::gfx1250_sdpa_engine::grouped_backward

namespace hip_kernel_provider::gfx1250_sdpa_engine
{
hipError_t resolveCuSeqLenKernel();
hipError_t cuSeqLenToLengths(hipStream_t stream,
                             const int32_t* cuQ,
                             const int32_t* cuKv,
                             int32_t* outQ,
                             int32_t* outKv,
                             int64_t batch);
} // namespace hip_kernel_provider::gfx1250_sdpa_engine
