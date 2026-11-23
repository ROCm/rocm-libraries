// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "Fp32PrefixLaunch.hpp"
#include <hip/hip_runtime.h>
#include <cmath>

namespace hip_kernel_provider::gfx1250_sdpa_engine::fp32_prefix
{
namespace
{
// Four wave32 waves hold eight query rows and partition the visible prefix
// into 64-key slices. Only multi-slice rows require merge scratch.
constexpr int D = 128, KeyLanes = 16, TileQ = 8, Chunk = 64, TileK = 64;
constexpr int MaxQ = 640, MaxKV = 1024, MaxH = 16;
constexpr uint64_t MaxBytes = 8 * 1024 * 1024;

__host__ __device__ int smaller(int a, int b) { return a < b ? a : b; }
__host__ __device__ int visible(Shape p, int q) { return smaller(p.sk, q + 1); }
__host__ __device__ int splits(Shape p, int q) { return (visible(p, q) + Chunk - 1) / Chunk; }

// Rows completed by one slice write the destination directly. The surviving
// workspace is ragged: 2 states per row, then 3, etc., capped by physical KV.
__host__ __device__ int prefix(Shape p, int q)
{
    const int n = splits(p, q);
    if(n < 2) return 0;
    const int complete = n - 2;
    return Chunk * complete * (complete + 3) / 2 + (q - (n - 1) * Chunk) * n;
}
__host__ __device__ int states(Shape p)
{
    const int last = splits(p, p.sq - 1);
    return last == 1 ? 0 : prefix(p, p.sq - 1) + last;
}

__device__ float* partial(Shape p, Buffers t, int h, int q, int split)
{
    return t.ws + (h * states(p) + prefix(p, q) + split) * (D + 2);
}
__device__ int64_t index(Stride ld, int h, int s) { return h * ld.h + s * ld.s; }

template <bool Max>
__device__ float subgroup(float x, int width)
{
    for(int bit = width / 2; bit; bit /= 2) {
        const float y = __shfl_xor(x, bit, width);
        x = Max ? fmaxf(x, y) : x + y;
    }
    return x;
}

__global__ __launch_bounds__(D) void slice(Shape p, Buffers t)
{
    const int first = blockIdx.x * TileQ, h = blockIdx.y, split = blockIdx.z;
    const int start = split * Chunk, last = smaller(p.sq, first + TileQ) - 1;
    const int count = smaller(Chunk, visible(p, last) - start);
    if(count <= 0) return;  // Whole workgroup behind the causal diagonal.
    const int hk = h / (p.h / p.hk), d = threadIdx.x;
    const int r = d / KeyLanes, lane = d % KeyLanes;
    const int q = first + r;
    __shared__ float query[TileQ][D];
    // Transpose K to put keys in neighboring banks for the QK readers; the
    // extra column avoids aliasing banks when the producers load embedding lanes.
    __shared__ float key[D][TileK + 1];
    __shared__ float prob[TileQ][Chunk];
    __shared__ float peak[TileQ], denom[TileQ];
    for(int i = 0; i < TileQ; ++i)
        query[i][d] = first + i < p.sq ? t.q[index(p.q, h, first + i) + d] : 0.0f;

    for(int kbase = 0; kbase < Chunk; kbase += TileK) {
        if(kbase < count) {
            for(int j = 0; j < TileK; ++j) {
                const int k = kbase + j;
                key[d][j] = k < count ? t.k[index(p.k, hk, start + k) + d] : 0.0f;
            }
            __syncthreads();
            float acc[TileK / KeyLanes]{};
            #pragma unroll 4
            for(int c = 0; c < D; ++c) {
                const float x = query[r][c];
                #pragma unroll
                for(int j = 0; j < TileK / KeyLanes; ++j)
                    acc[j] = fmaf(x, key[c][lane + j * KeyLanes], acc[j]);
            }
            #pragma unroll
            for(int j = 0; j < TileK / KeyLanes; ++j) {
                const int k = kbase + lane + j * KeyLanes;
                prob[r][k] = (q < p.sq && k < count && start + k <= q) ? acc[j] * p.scale : -INFINITY;
            }
            __syncthreads();  // Protect K readers before the next reuse.
        } else {
            #pragma unroll
            for(int j = 0; j < TileK / KeyLanes; ++j)
                prob[r][kbase + lane + j * KeyLanes] = -INFINITY;
        }
    }

    float row_peak = -INFINITY, score[Chunk / KeyLanes];
    #pragma unroll
    for(int j = 0; j < Chunk / KeyLanes; ++j) {
        score[j] = prob[r][lane + j * KeyLanes];
        row_peak = fmaxf(row_peak, score[j]);
    }
    row_peak = subgroup<true>(row_peak, KeyLanes);
    float sum = 0.0f;
    #pragma unroll
    for(int j = 0; j < Chunk / KeyLanes; ++j) {
        // Treat a slice of only -inf logits as an identity for the normalizer.
        // A visible NaN still enters the sum; +inf makes inf-inf NaN as usual.
        score[j] = score[j] == -INFINITY ? 0.0f : expf(score[j] - row_peak);
        sum += score[j];
    }
    sum = subgroup<false>(sum, KeyLanes);
    const bool direct = splits(p, last) == 1;
    const float inv = sum == 0.0f ? 0.0f : 1.0f / sum;
    #pragma unroll
    for(int j = 0; j < Chunk / KeyLanes; ++j)
        prob[r][lane + j * KeyLanes] = score[j] * inv;
    if(lane == 0) {
        peak[r] = row_peak;
        denom[r] = sum;
    }
    __syncthreads();

    float acc[TileQ]{};
    const int common = smaller(count, visible(p, first) - start);
    #pragma unroll 2
    for(int k = 0; k < common; ++k) {
        const float val = t.v[index(p.v, hk, start + k) + d];
        #pragma unroll
        for(int i = 0; i < TileQ; ++i)
            acc[i] = fmaf(prob[i][k], val, acc[i]);
    }
    for(int k = common > 0 ? common : 0; k < count; ++k) {
        const float val = t.v[index(p.v, hk, start + k) + d];
        #pragma unroll
        for(int i = 0; i < TileQ; ++i) {
            // Do not multiply an invisible V by zero: 0 * NaN/Inf is NaN.
            // Conversely, a visible V participates even if its weight underflows.
            if(start + k <= first + i)
                acc[i] = fmaf(prob[i][k], val, acc[i]);
        }
    }
    #pragma unroll
    for(int i = 0; i < TileQ; ++i) {
        const int token = first + i;
        if(token >= p.sq) break;
        if(direct) {
            t.o[index(p.o, h, token) + d] = denom[i] == 0.0f ? NAN : acc[i];
            if(d == 0)
                t.lse[index(p.lse, h, token)] = denom[i] == 0.0f ? NAN : peak[i] + logf(denom[i]);
        } else {
            float* dst = partial(p, t, h, token, split);
            dst[d] = acc[i];
            if(d == 0) { dst[D] = peak[i]; dst[D + 1] = denom[i]; }
        }
    }
}

// Rare IEEE repair for a row whose partially normalized PV was nonfinite.
// A locally nonzero probability can round to zero after global normalization;
// preserving the sign of Inf, or 0*Inf -> NaN, then requires the global weight.
// This is also used for intermediate overflow on extraordinarily large V.
__device__ float replay(Shape p, Buffers t, int h, int q, int d, int count,
                        float top, float* weights, float* sums)
{
    const int hk = h / (p.h / p.hk);
    const float* query = t.q + index(p.q, h, q);
    float local_sum = 0.0f;
    for(int k = d; k < count; k += D) {
        const float* key = t.k + index(p.k, hk, k);
        float score = 0.0f;
        for(int c = 0; c < D; ++c) score = fmaf(query[c], key[c], score);
        const float weight = expf(score * p.scale - top);
        weights[k] = weight;
        local_sum += weight;
    }
    local_sum = subgroup<false>(local_sum, 32);
    if(d % 32 == 0) sums[d / 32] = local_sum;
    __syncthreads();
    const float sum = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    if(d == 0) t.lse[index(p.lse, h, q)] = top + logf(sum);
    const float inv = 1.0f / sum;
    float out = 0.0f;
    for(int k = 0; k < count; ++k)
        out = fmaf(weights[k] * inv, t.v[index(p.v, hk, k) + d], out);
    return out;
}

__global__ __launch_bounds__(D) void merge(Shape p, Buffers t)
{
    const int q = blockIdx.x + Chunk, h = blockIdx.y, d = threadIdx.x, n = splits(p, q);
    const float* base = partial(p, t, h, q, 0);
    __shared__ float weights[MaxQ], sums[D / 32], mix[(MaxQ + Chunk - 1) / Chunk], top, sum;
    if(d == 0) {
        top = -INFINITY;
        for(int i = 0; i < n; ++i) top = fmaxf(top, base[i * (D + 2) + D]);
        sum = 0.0f;
        for(int i = 0; i < n; ++i) {
            const float* s = base + i * (D + 2);
            mix[i] = s[D + 1] == 0.0f ? 0.0f : s[D + 1] * expf(s[D] - top);
            sum += mix[i];
        }
        if(sum != 0.0f && isfinite(sum)) {
            const float inv = 1.0f / sum;
            for(int i = 0; i < n; ++i) mix[i] *= inv;
        }
    }
    __syncthreads();
    if(sum == 0.0f || !isfinite(sum)) {
        t.o[index(p.o, h, q) + d] = NAN;
        if(d == 0) t.lse[index(p.lse, h, q)] = NAN;
        return;
    }
    float out = 0.0f;
    for(int i = 0; i < n; ++i)
        out = fmaf(mix[i], base[i * (D + 2) + d], out);
    if(__syncthreads_or(!isfinite(out)))
        out = replay(p, t, h, q, d, visible(p, q), top, weights, sums);
    else if(d == 0)
        t.lse[index(p.lse, h, q)] = top + logf(sum);
    t.o[index(p.o, h, q) + d] = out;
}

uint64_t workspace(Shape p)
{
    if(p.h < 1 || p.h > MaxH || p.sq < 1 || p.sq > MaxQ || p.sk < 1 || p.sk > MaxKV)
        return UINT64_MAX;
    const uint64_t bytes = uint64_t(p.h) * states(p) * (D + 2) * sizeof(float);
    return bytes <= MaxBytes ? bytes : UINT64_MAX;
}
} // namespace

uint64_t workspaceBytes(const Shape& shape)
{
    return workspace(shape);
}

hipError_t launch(const Shape& p, const Buffers& t, uint64_t bytes, hipStream_t stream)
{
    const uint64_t needed = workspace(p);
    if(needed == UINT64_MAX || bytes < needed || (needed != 0 && t.ws == nullptr))
    {
        return hipErrorInvalidValue;
    }
    const int n = splits(p, p.sq - 1);
    slice<<<dim3((p.sq + TileQ - 1) / TileQ, p.h, n), D, 0, stream>>>(p, t);
    const auto status = hipGetLastError();
    if(status != hipSuccess || n == 1)
    {
        return status;
    }
    merge<<<dim3(p.sq - Chunk, p.h), D, 0, stream>>>(p, t);
    return hipGetLastError();
}
} // namespace hip_kernel_provider::gfx1250_sdpa_engine::fp32_prefix
