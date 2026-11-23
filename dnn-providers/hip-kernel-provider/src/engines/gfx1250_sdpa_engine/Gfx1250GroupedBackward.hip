// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "GroupedBackwardLaunch.hpp"
#include <hip/hip_runtime.h>

namespace hip_kernel_provider::gfx1250_sdpa_engine::grouped_backward
{
namespace
{
constexpr int D = 64;
constexpr int LANES = 32;
constexpr int THREADS = 128;
constexpr int ROWS_PER_BLOCK = THREADS / LANES;

// GEMM rows are [KV head, query token, query head within the group].
__device__ void queryCoords(int row, int seq, int group, int& token, int& head)
{
    token = row / group % seq;
    head = row / (group * seq) * group + row % group;
}

__global__ __launch_bounds__(THREADS) void packKernel(const float* q,
                                                       const float* dout,
                                                       const float* o,
                                                       float* packedQ,
                                                       float* packedDo,
                                                       float* delta,
                                                       int rows, int seq, int heads, int group)
{
    const int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / LANES;
    const int lane = threadIdx.x % LANES;
    if(row >= rows)
        return;
    int token, head;
    queryCoords(row, seq, group, token, head);
    const int i = (token * heads + head) * D + lane;
    const int j = row * D + lane;
    const float g0 = dout[i];
    const float g1 = dout[i + LANES];
    packedQ[j] = q[i];
    packedQ[j + LANES] = q[i + LANES];
    packedDo[j] = g0;
    packedDo[j + LANES] = g1;
    float sum = fmaf(o[i + LANES], g1, o[i] * g0);
    for(int bit = LANES / 2; bit; bit /= 2)
        sum += __shfl_xor(sum, bit, LANES);
    if(lane == 0)
        delta[row] = sum;
}

__global__ __launch_bounds__(THREADS) void derivativeKernel(float* p,
                                                             float* ds,
                                                             const float* delta,
                                                             const float* lse,
                                                             int seq, int group, int cols,
                                                             float scale,
                                                             int64_t statsSeq, int64_t statsHead)
{
    const int row = blockIdx.x;
    int token, head;
    queryCoords(row, seq, group, token, head);
    const float norm = lse[token * statsSeq + head * statsHead];
    const float d = delta[row];
    for(int col = threadIdx.x; col < cols; col += THREADS)
    {
        const int i = row * cols + col;
        const float probability = expf(fmaf(scale, p[i], -norm));
        p[i] = probability;
        ds[i] = probability * (ds[i] - d);
    }
}

__global__ __launch_bounds__(THREADS) void derivativeTileKernel(
    Geometry g, ScoreTile tile, float* p, float* ds, const float* delta, const float* lse,
    const float* bias, float* dbias)
{
    const int row = blockIdx.x;
    int token, head;
    queryCoords(row, g.seq, g.heads / g.kvHeads, token, head);
    token += tile.queryBegin;
    const auto norm = lse[token * g.statsSeq + head * g.statsHead];
    const auto diagonal = static_cast<int64_t>(token) + tile.diagonalOffset;
    for(int col = threadIdx.x; col < g.cols; col += THREADS)
    {
        const int key = tile.keyBegin + col;
        const int i = row * g.cols + col;
        float probability = 0.0F;
        float grad = 0.0F;
        // A fully masked row may save -inf rather than a finite LSE. Do not
        // reconstruct its probabilities (nor multiply a masked dP by zero).
        if((tile.windowLeft == -1 || diagonal - key < tile.windowLeft)
           && (tile.windowRight == -1 || key - diagonal <= tile.windowRight)
           && norm != -INFINITY)
        {
            const float logit = bias == nullptr
                                    ? fmaf(g.scale, p[i], -norm)
                                    : fmaf(g.scale, p[i],
                                           bias[head * tile.biasHead + token * tile.biasSeq + key])
                                          - norm;
            probability = expf(logit);
            grad = probability * (ds[i] - delta[row]);
        }
        p[i] = probability;
        ds[i] = grad;
        if(dbias != nullptr && !tile.reduceDbias)
            dbias[head * tile.dbiasHead + token * tile.dbiasSeq + key] = grad;
    }
}

__global__ __launch_bounds__(THREADS) void reduceDbiasKernel(
    Geometry g, ScoreTile tile, const float* ds, float* dbias)
{
    const int token = blockIdx.x;
    const int group = g.heads / g.kvHeads;
    for(int col = threadIdx.x; col < g.cols; col += THREADS)
    {
        // Each output (query, key) is owned by exactly one tile and thread.
        float sum = 0.0F;
        for(int kv = 0; kv < g.kvHeads; ++kv)
            for(int h = 0; h < group; ++h)
                sum += ds[((kv * g.seq + token) * group + h) * g.cols + col];
        dbias[(tile.queryBegin + token) * tile.dbiasSeq + tile.keyBegin + col] = sum;
    }
}

__global__ __launch_bounds__(THREADS) void scatterKernel(const float* packedDq, float* dq,
                                                          int rows, int seq, int heads, int group)
{
    const int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / LANES;
    const int lane = threadIdx.x % LANES;
    if(row >= rows)
        return;
    int token, head;
    queryCoords(row, seq, group, token, head);
    const int i = (token * heads + head) * D + lane;
    const int j = row * D + lane;
    dq[i] = packedDq[j];
    dq[i + LANES] = packedDq[j + LANES];
}
} // namespace

hipError_t resolveKernels(bool useScoreTile, bool reduceDbias)
{
    hipFuncAttributes attributes{};
    auto status = hipFuncGetAttributes(&attributes, reinterpret_cast<const void*>(packKernel));
    if(status == hipSuccess)
        status = hipFuncGetAttributes(&attributes, useScoreTile
            ? reinterpret_cast<const void*>(derivativeTileKernel)
            : reinterpret_cast<const void*>(derivativeKernel));
    if(status == hipSuccess && reduceDbias)
        status = hipFuncGetAttributes(&attributes, reinterpret_cast<const void*>(reduceDbiasKernel));
    if(status == hipSuccess)
        status = hipFuncGetAttributes(&attributes, reinterpret_cast<const void*>(scatterKernel));
    return status;
}

hipError_t pack(hipStream_t stream, const Geometry& g, const float* q, const float* dout,
                const float* o, float* packedQ, float* packedDo, float* delta)
{
    packKernel<<<(g.rows() + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK, THREADS, 0, stream>>>(
        q, dout, o, packedQ, packedDo, delta, g.rows(), g.seq, g.heads, g.group());
    return hipGetLastError();
}

hipError_t derivative(hipStream_t stream, const Geometry& g, float* p, float* ds,
                      const float* delta, const float* lse)
{
    derivativeKernel<<<g.rows(), THREADS, 0, stream>>>(
        p, ds, delta, lse, g.seq, g.group(), g.cols, g.scale, g.statsSeq, g.statsHead);
    return hipGetLastError();
}

hipError_t derivativeTile(hipStream_t stream, const Geometry& g, const ScoreTile& tile,
                          float* p, float* ds, const float* delta, const float* lse,
                          const float* bias, float* dbias)
{
    derivativeTileKernel<<<g.rows(), THREADS, 0, stream>>>(g, tile, p, ds, delta, lse, bias, dbias);
    auto status = hipGetLastError();
    if(status == hipSuccess && tile.reduceDbias)
    {
        reduceDbiasKernel<<<g.seq, THREADS, 0, stream>>>(g, tile, ds, dbias);
        status = hipGetLastError();
    }
    return status;
}

hipError_t scatter(hipStream_t stream, const Geometry& g, const float* packedDq, float* dq)
{
    scatterKernel<<<(g.rows() + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK, THREADS, 0, stream>>>(
        packedDq, dq, g.rows(), g.seq, g.heads, g.group());
    return hipGetLastError();
}
} // namespace hip_kernel_provider::gfx1250_sdpa_engine::grouped_backward
