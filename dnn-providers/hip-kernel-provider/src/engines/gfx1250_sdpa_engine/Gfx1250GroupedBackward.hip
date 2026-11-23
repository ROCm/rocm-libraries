// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "GroupedBackwardLaunch.hpp"
#include <hip/hip_runtime.h>

namespace hip_kernel_provider::gfx1250_sdpa_engine::grouped_backward
{
namespace
{
constexpr int LANES = 32;
constexpr int THREADS = 128;
constexpr int ROWS_PER_BLOCK = THREADS / LANES;

// GEMM rows are [KV head, query token, query head within the group].
__device__ void queryCoords(const Geometry& g, int row, int queryBegin, int& token, int& head)
{
    const int group = g.heads / g.kvHeads;
    token = queryBegin + row / group % g.seq;
    head = row / (group * g.seq) * group + row % group;
}

__device__ int64_t offset(RowStrides s, int token, int head)
{
    return token * s.seq + head * s.head;
}

__global__ __launch_bounds__(THREADS) void packKernel(Geometry g,
                                                      int queryBegin,
                                                      const float* q,
                                                      const float* dout,
                                                      const float* o,
                                                      const float* lse,
                                                      float* packedQ,
                                                      float* packedDo,
                                                      float* delta)
{
    const int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / LANES;
    const int lane = threadIdx.x % LANES;
    if(row >= g.seq * g.heads)
        return;
    int token, head;
    queryCoords(g, row, queryBegin, token, head);
    const bool live = !isinf(lse[offset(g.lse, token, head)]);
    const auto qOffset = offset(g.q, token, head);
    const auto doOffset = offset(g.dout, token, head);
    const auto oOffset = offset(g.o, token, head);
    // Dead rows must not feed 0*NaN into the dK/dV reductions. Only dead Q
    // and dO are sanitized; nonfinite data on live rows are left unchanged.
    for(int d = lane; d < g.dqk; d += LANES)
        packedQ[row * g.dqk + d] = live ? q[qOffset + d] : 0.0F;
    float sum = 0.0F;
    for(int d = lane; d < g.dv; d += LANES)
    {
        const float grad = live ? dout[doOffset + d] : 0.0F;
        packedDo[row * g.dv + d] = grad;
        if(live)
            sum = fmaf(o[oOffset + d], grad, sum);
    }
    for(int bit = LANES / 2; bit; bit /= 2)
        sum += __shfl_xor(sum, bit, LANES);
    if(lane == 0)
        delta[row] = sum;
}

__global__ __launch_bounds__(THREADS) void derivativeKernel(Geometry g,
                                                            int queryBegin,
                                                            float* p,
                                                            float* ds,
                                                            const float* delta,
                                                            const float* lse)
{
    const int row = blockIdx.x;
    int token, head;
    queryCoords(g, row, queryBegin, token, head);
    const float norm = lse[offset(g.lse, token, head)];
    const bool live = !isinf(norm);
    const float d = delta[row];
    for(int col = threadIdx.x; col < g.cols; col += THREADS)
    {
        const int i = row * g.cols + col;
        const float probability = live ? expf(fmaf(g.scale, p[i], -norm)) : 0.0F;
        p[i] = probability;
        ds[i] = live ? probability * (ds[i] - d) : 0.0F;
    }
}

__global__ __launch_bounds__(THREADS) void scatterKernel(Geometry g,
                                                         int queryBegin,
                                                         const float* packedDq,
                                                         const float* lse,
                                                         float* dq)
{
    const int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / LANES;
    const int lane = threadIdx.x % LANES;
    if(row >= g.seq * g.heads)
        return;
    int token, head;
    queryCoords(g, row, queryBegin, token, head);
    // A zero dS row can still multiply a nonfinite K in the GEMM. It cannot
    // affect any other query row, and its final dQ must be exactly zero.
    const bool live = !isinf(lse[offset(g.lse, token, head)]);
    const auto dqOffset = offset(g.dq, token, head);
    for(int d = lane; d < g.dqk; d += LANES)
        dq[dqOffset + d] = live ? packedDq[row * g.dqk + d] : 0.0F;
}
} // namespace

hipError_t resolveKernels()
{
    const void* kernels[] = {reinterpret_cast<const void*>(packKernel),
                             reinterpret_cast<const void*>(derivativeKernel),
                             reinterpret_cast<const void*>(scatterKernel)};
    for(const void* kernel : kernels)
    {
        hipFuncAttributes attributes{};
        const auto status = hipFuncGetAttributes(&attributes, kernel);
        if(status != hipSuccess)
            return status;
    }
    return hipSuccess;
}

hipError_t pack(hipStream_t stream, const Geometry& g, int queryBegin, const float* q,
                const float* dout, const float* o, const float* lse, float* packedQ,
                float* packedDo, float* delta)
{
    packKernel<<<(g.rows() + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK, THREADS, 0, stream>>>(
        g, queryBegin, q, dout, o, lse, packedQ, packedDo, delta);
    return hipGetLastError();
}

hipError_t derivative(hipStream_t stream, const Geometry& g, int queryBegin, float* p, float* ds,
                      const float* delta, const float* lse)
{
    derivativeKernel<<<g.rows(), THREADS, 0, stream>>>(g, queryBegin, p, ds, delta, lse);
    return hipGetLastError();
}

hipError_t scatter(hipStream_t stream, const Geometry& g, int queryBegin, const float* packedDq,
                   const float* lse, float* dq)
{
    scatterKernel<<<(g.rows() + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK, THREADS, 0, stream>>>(
        g, queryBegin, packedDq, lse, dq);
    return hipGetLastError();
}
} // namespace hip_kernel_provider::gfx1250_sdpa_engine::grouped_backward
