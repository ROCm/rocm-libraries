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

// Packed query rows are [batch, KV head, query token, query head within the group].
// Each kernel's Y dimension selects the batch; row here is within that batch.
__device__ void queryCoords(const Geometry& g, int row, int queryBegin, int& token, int& head)
{
    const int group = g.heads / g.kvHeads;
    token = queryBegin + row / group % g.seq;
    head = row / (group * g.seq) * group + row % group;
}

__device__ int64_t offset(RowStrides s, int batch, int token, int head)
{
    return batch * s.batch + token * s.seq + head * s.head;
}

__global__ __launch_bounds__(THREADS) void pointerKernel(int kvHeads,
                                                        int count,
                                                        GemmMatrices matrices,
                                                        float** pointers)
{
    const int i = blockIdx.x * THREADS + threadIdx.x;
    if(i >= count)
        return;
    const int batch = i / kvHeads;
    const int head = i % kvHeads;
    for(int slot = 0; slot < MatrixCount; ++slot)
    {
        const auto view = matrices.views[slot];
        pointers[slot * count + i] = view.data + batch * view.batch + head * view.head;
    }
}

template <bool ToPacked>
__device__ void copyKvRow(KvTransfer x, int64_t native, int packed, int width, int lane,
                          bool accumulate)
{
    for(int d = lane; d < width; d += LANES)
    {
        if constexpr(ToPacked)
            x.packed[packed + d] = x.native[native + d];
        else if(accumulate)
            x.native[native + d] += x.packed[packed + d];
        else
            x.native[native + d] = x.packed[packed + d];
    }
}

template <bool ToPacked>
__global__ __launch_bounds__(THREADS) void transferKvKernel(int cols,
                                                            int kvHeads,
                                                            int dqk,
                                                            int dv,
                                                            KvTransfer k,
                                                            KvTransfer v,
                                                            bool accumulate)
{
    const int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / LANES;
    if(row >= cols * kvHeads)
        return;
    const int lane = threadIdx.x % LANES;
    const int token = row % cols;
    const int head = row / cols;
    const int batch = blockIdx.y;
    const int packedRow = batch * (kvHeads * cols) + row;
    if(k.packed != nullptr)
        copyKvRow<ToPacked>(k, offset(k.strides, batch, token, head),
                            packedRow * dqk, dqk, lane, accumulate);
    if(v.packed != nullptr)
        copyKvRow<ToPacked>(v, offset(v.strides, batch, token, head),
                            packedRow * dv, dv, lane, accumulate);
}

template <bool ToPacked>
hipError_t transferKv(hipStream_t stream, const Geometry& g, KvTransfer k, KvTransfer v,
                      bool accumulate)
{
    const dim3 grid((g.cols * g.kvHeads + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK, g.batch);
    transferKvKernel<ToPacked><<<grid, THREADS, 0, stream>>>(
        g.cols, g.kvHeads, g.dqk, g.dv, k, v, accumulate);
    return hipGetLastError();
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
    const int batch = blockIdx.y;
    const int packedRow = batch * (g.seq * g.heads) + row;
    const bool live = !isinf(lse[offset(g.lse, batch, token, head)]);
    const auto qOffset = offset(g.q, batch, token, head);
    const auto doOffset = offset(g.dout, batch, token, head);
    const auto oOffset = offset(g.o, batch, token, head);
    // Dead rows must not feed 0*NaN into the dK/dV reductions. Only dead Q
    // and dO are sanitized; nonfinite data on live rows are left unchanged.
    for(int d = lane; d < g.dqk; d += LANES)
        packedQ[packedRow * g.dqk + d] = live ? q[qOffset + d] : 0.0F;
    float sum = 0.0F;
    for(int d = lane; d < g.dv; d += LANES)
    {
        const float grad = live ? dout[doOffset + d] : 0.0F;
        packedDo[packedRow * g.dv + d] = grad;
        if(live)
            sum = fmaf(o[oOffset + d], grad, sum);
    }
    for(int bit = LANES / 2; bit; bit /= 2)
        sum += __shfl_xor(sum, bit, LANES);
    if(lane == 0)
        delta[packedRow] = sum;
}

__global__ __launch_bounds__(THREADS) void derivativeKernel(Geometry g,
                                                            int queryBegin,
                                                            int keyBegin,
                                                            float* p,
                                                            float* ds,
                                                            const float* delta,
                                                            const float* lse,
                                                            const float* bias,
                                                            BiasStrides biasStrides)
{
    const int row = blockIdx.x;
    int token, head;
    queryCoords(g, row, queryBegin, token, head);
    const int batch = blockIdx.y;
    const int packedRow = batch * (g.seq * g.heads) + row;
    const float norm = lse[offset(g.lse, batch, token, head)];
    const bool live = !isinf(norm);
    const float d = delta[packedRow];
    const int64_t biasRowBase
        = bias != nullptr
              ? batch * biasStrides.batch + head * biasStrides.head + token * biasStrides.row
              : 0;
    for(int col = threadIdx.x; col < g.cols; col += THREADS)
    {
        const int i = packedRow * g.cols + col;
        float probability = 0.0F;
        if(live)
        {
            if(bias != nullptr)
            {
                const float bval = bias[biasRowBase + (keyBegin + col) * biasStrides.col];
                probability = expf(fmaf(g.scale, p[i], bval - norm));
            }
            else
            {
                probability = expf(fmaf(g.scale, p[i], -norm));
            }
        }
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
    const int batch = blockIdx.y;
    const int packedRow = batch * (g.seq * g.heads) + row;
    // A zero dS row can still multiply a nonfinite K in the GEMM. It cannot
    // affect any other query row, and its final dQ must be exactly zero.
    const bool live = !isinf(lse[offset(g.lse, batch, token, head)]);
    const auto dqOffset = offset(g.dq, batch, token, head);
    for(int d = lane; d < g.dqk; d += LANES)
        dq[dqOffset + d] = live ? packedDq[packedRow * g.dqk + d] : 0.0F;
}
} // namespace

hipError_t resolveKernels(bool usesPointers, bool packsKv)
{
    const void* kernels[] = {reinterpret_cast<const void*>(packKernel),
                             reinterpret_cast<const void*>(derivativeKernel),
                             reinterpret_cast<const void*>(scatterKernel),
                             usesPointers ? reinterpret_cast<const void*>(pointerKernel) : nullptr,
                             packsKv ? reinterpret_cast<const void*>(transferKvKernel<true>) : nullptr,
                             packsKv ? reinterpret_cast<const void*>(transferKvKernel<false>) : nullptr};
    for(const void* kernel : kernels)
    {
        if(kernel == nullptr)
            continue;
        hipFuncAttributes attributes{};
        const auto status = hipFuncGetAttributes(&attributes, kernel);
        if(status != hipSuccess)
            return status;
    }
    return hipSuccess;
}

hipError_t packKv(hipStream_t stream, const Geometry& g, KvTransfer k, KvTransfer v)
{
    return transferKv<true>(stream, g, k, v, false);
}

hipError_t scatterKv(hipStream_t stream, const Geometry& g, KvTransfer dk, KvTransfer dv,
                     bool accumulate)
{
    return transferKv<false>(stream, g, dk, dv, accumulate);
}

hipError_t buildPointers(hipStream_t stream, const Geometry& g, GemmMatrices matrices,
                         float** pointers)
{
    const int count = g.contractions();
    pointerKernel<<<(count + THREADS - 1) / THREADS, THREADS, 0, stream>>>(
        g.kvHeads, count, matrices, pointers);
    return hipGetLastError();
}

hipError_t pack(hipStream_t stream, const Geometry& g, int queryBegin, const float* q,
                const float* dout, const float* o, const float* lse, float* packedQ,
                float* packedDo, float* delta)
{
    const dim3 grid((g.rows() + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK, g.batch);
    packKernel<<<grid, THREADS, 0, stream>>>(
        g, queryBegin, q, dout, o, lse, packedQ, packedDo, delta);
    return hipGetLastError();
}

hipError_t derivative(hipStream_t stream, const Geometry& g, int queryBegin, int keyBegin,
                      float* p, float* ds, const float* delta, const float* lse,
                      const float* bias, BiasStrides biasStrides)
{
    derivativeKernel<<<dim3(g.rows(), g.batch), THREADS, 0, stream>>>(
        g, queryBegin, keyBegin, p, ds, delta, lse, bias, biasStrides);
    return hipGetLastError();
}

hipError_t scatter(hipStream_t stream, const Geometry& g, int queryBegin, const float* packedDq,
                   const float* lse, float* dq)
{
    const dim3 grid((g.rows() + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK, g.batch);
    scatterKernel<<<grid, THREADS, 0, stream>>>(
        g, queryBegin, packedDq, lse, dq);
    return hipGetLastError();
}
} // namespace hip_kernel_provider::gfx1250_sdpa_engine::grouped_backward

namespace hip_kernel_provider::gfx1250_sdpa_engine
{
namespace
{
__global__ void cuSeqLenToLengthsKernel(
    const int32_t* cuQ, const int32_t* cuKv, int32_t* outQ, int32_t* outKv, int64_t batch)
{
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if(i < batch)
    {
        if(cuQ != nullptr && outQ != nullptr)
        {
            outQ[i] = cuQ[i + 1] - cuQ[i];
        }
        if(cuKv != nullptr && outKv != nullptr)
        {
            outKv[i] = cuKv[i + 1] - cuKv[i];
        }
    }
}
} // namespace

hipError_t cuSeqLenToLengths(hipStream_t stream,
                             const int32_t* cuQ,
                             const int32_t* cuKv,
                             int32_t* outQ,
                             int32_t* outKv,
                             int64_t batch)
{
    if(batch <= 0 || ((cuQ == nullptr || outQ == nullptr) && (cuKv == nullptr || outKv == nullptr)))
    {
        return hipSuccess;
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((batch + kThreads - 1) / kThreads);
    cuSeqLenToLengthsKernel<<<blocks, kThreads, 0, stream>>>(cuQ, cuKv, outQ, outKv, batch);
    return hipGetLastError();
}
} // namespace hip_kernel_provider::gfx1250_sdpa_engine
