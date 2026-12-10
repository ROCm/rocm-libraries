// SPDX-License-Identifier: MIT
// Materialized FP32 SDPA for single-batch (B=1) gfx1250 cohorts.
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

namespace
{
constexpr unsigned Threads = 128;
constexpr unsigned Wave = 32;

template <bool Maximum>
__device__ float reduce(float value, float* partial)
{
    const unsigned lane = threadIdx.x % Wave;
    const unsigned wave = threadIdx.x / Wave;
    for(unsigned bit = Wave / 2; bit; bit /= 2)
    {
        const float peer = __shfl_xor(value, bit, Wave);
        value = Maximum ? fmaxf(value, peer) : value + peer;
    }
    if(lane == 0)
        partial[wave] = value;
    __syncthreads();
    float result = partial[0];
    for(unsigned i = 1; i < Threads / Wave; ++i)
        result = Maximum ? fmaxf(result, partial[i]) : result + partial[i];
    // Every thread must finish reading before the same scratch is reused for the sum.
    __syncthreads();
    return result;
}

template <unsigned Items>
__device__ void normalizeRow(float* lse,
                             float* scores,
                             int32_t seqQ,
                             int32_t cols,
                             float scale,
                             int64_t lseSeqStride,
                             int64_t lseHeadStride,
                             int64_t causal,
                             float* partial)
{
    // Each block owns a [head, query] score row.
    float weights[Items];
    const int32_t query = blockIdx.x % seqQ;
    const int32_t head = blockIdx.x / seqQ;
    const int32_t valid = causal > 0 ? min(cols, static_cast<int32_t>(query + causal)) : cols;
    float* row = scores + static_cast<int64_t>(blockIdx.x) * cols;
    float peak = -INFINITY;
#pragma unroll
    for(unsigned i = 0; i < Items; ++i)
    {
        const int32_t col = threadIdx.x + i * Threads;
        const float score = col < valid ? row[col] * scale : -INFINITY;
        weights[i] = score;
        peak = fmaxf(peak, score);
    }
    peak = reduce<true>(peak, partial);
    float sum = 0.0f;
#pragma unroll
    for(unsigned i = 0; i < Items; ++i)
    {
        const int32_t col = threadIdx.x + i * Threads;
        weights[i] = col < valid ? expf(weights[i] - peak) : 0.0f;
        sum += weights[i];
    }
    sum = reduce<false>(sum, partial);
    const float inverse = 1.0f / sum;
#pragma unroll
    for(unsigned i = 0; i < Items; ++i)
    {
        const int32_t col = threadIdx.x + i * Threads;
        if(col < cols)
            row[col] = col < valid ? weights[i] * inverse : 0.0f;
    }
    if(threadIdx.x == 0)
        lse[query * lseSeqStride + head * lseHeadStride] = peak + logf(sum);
}
} // namespace

extern "C" __global__ __launch_bounds__(Threads) void hkp_fp32_sdpa_workspace(const float* q,
                                                                              const float* k,
                                                                              const float* v,
                                                                              float* o,
                                                                              float* lse,
                                                                              float* scores,
                                                                              uint64_t* table,
                                                                              int32_t seqQ,
                                                                              int32_t numHeads,
                                                                              int32_t kvHeads,
                                                                              int32_t cols,
                                                                              int32_t phase,
                                                                              float scale,
                                                                              int64_t qHeadStride,
                                                                              int64_t kHeadStride,
                                                                              int64_t vHeadStride,
                                                                              int64_t oHeadStride,
                                                                              int64_t lseSeqStride,
                                                                              int64_t lseHeadStride,
                                                                              int64_t causal)
{
    if(phase == 0)
    {
        // Five contiguous tables for the two batched GEMMs, one entry per query head.
        for(int32_t h = threadIdx.x; h < numHeads; h += Threads)
        {
            const int32_t kvHead = h / (numHeads / kvHeads);
            table[0 * numHeads + h] = reinterpret_cast<uintptr_t>(q + h * qHeadStride);
            table[1 * numHeads + h] = reinterpret_cast<uintptr_t>(k + kvHead * kHeadStride);
            table[2 * numHeads + h] = reinterpret_cast<uintptr_t>(v + kvHead * vHeadStride);
            table[3 * numHeads + h] = reinterpret_cast<uintptr_t>(o + h * oHeadStride);
            table[4 * numHeads + h]
                = reinterpret_cast<uintptr_t>(scores + static_cast<int64_t>(h) * seqQ * cols);
        }
        return;
    }

    // Phase 1 uses [head, query, column] score storage; cols is the reachable KV length.
    __shared__ float partial[Threads / Wave];
    if(cols <= 257)
        normalizeRow<3>(
            lse, scores, seqQ, cols, scale, lseSeqStride, lseHeadStride, causal, partial);
    else
        normalizeRow<8>(
            lse, scores, seqQ, cols, scale, lseSeqStride, lseHeadStride, causal, partial);
}
