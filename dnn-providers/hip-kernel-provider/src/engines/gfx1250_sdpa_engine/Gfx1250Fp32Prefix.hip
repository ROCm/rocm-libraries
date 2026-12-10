// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "Fp32PrefixLaunch.hpp"
#include <cmath>
#include <hip/hip_runtime.h>

namespace hip_kernel_provider::gfx1250_sdpa_engine::fp32_prefix
{
namespace
{
// Four wave32 waves hold eight query rows and partition the visible prefix
// into 64-key slices. Only multi-slice rows require merge scratch.
constexpr int D = 128, KeyLanes = 16, TileQ = 8, Chunk = 64, TileK = 64;
constexpr int MaxQ = 640, MaxKV = 1024, MaxH = 16;
constexpr uint64_t MaxBytes = 8 * 1024 * 1024;

__host__ __device__ int smaller(int a, int b)
{
    return a < b ? a : b;
}
__host__ __device__ int visible(Shape p, int q)
{
    return smaller(p.sk, q + 1);
}
__host__ __device__ int splits(Shape p, int q)
{
    return (visible(p, q) + Chunk - 1) / Chunk;
}

// Multi-slice rows stage the first numerator in O. All other slices use
// compact scratch, with two scalar metadata words for each first slice.
__host__ __device__ int prefix(Shape p, int q)
{
    const int n = splits(p, q);
    if(n < 2)
        return 0;
    const int complete = n - 2;
    return Chunk * complete * (complete + 3) / 2 + (q - (n - 1) * Chunk) * n;
}
__host__ __device__ int states(Shape p)
{
    const int last = splits(p, p.sq - 1);
    return last == 1 ? 0 : prefix(p, p.sq - 1) + last;
}

__host__ __device__ int multiRows(Shape p)
{
    return splits(p, p.sq - 1) > 1 ? p.sq - Chunk : 0;
}

__host__ __device__ int tailStates(Shape p)
{
    return states(p) - multiRows(p);
}

__device__ float* partial(Shape p, Buffers t, int h, int q, int split)
{
    return t.ws + (h * tailStates(p) + prefix(p, q) - (q - Chunk) + split - 1) * (D + 2);
}

__device__ float* firstMeta(Shape p, Buffers t, int h, int q)
{
    return t.ws + p.h * tailStates(p) * (D + 2) + 2 * (h * multiRows(p) + q - Chunk);
}
__device__ int64_t index(Stride ld, int h, int s)
{
    return h * ld.h + s * ld.s;
}

template <bool Max>
__device__ float subgroup(float x, int width)
{
    for(int bit = width / 2; bit; bit /= 2)
    {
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
    if(count <= 0)
        return; // Whole workgroup behind the causal diagonal.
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

    for(int kbase = 0; kbase < Chunk; kbase += TileK)
    {
        if(kbase < count)
        {
            for(int j = 0; j < TileK; ++j)
            {
                const int k = kbase + j;
                key[d][j] = k < count ? t.k[index(p.k, hk, start + k) + d] : 0.0f;
            }
            __syncthreads();
            float acc[TileK / KeyLanes]{};
#pragma unroll 4
            for(int c = 0; c < D; ++c)
            {
                const float x = query[r][c];
#pragma unroll
                for(int j = 0; j < TileK / KeyLanes; ++j)
                    acc[j] = fmaf(x, key[c][lane + j * KeyLanes], acc[j]);
            }
#pragma unroll
            for(int j = 0; j < TileK / KeyLanes; ++j)
            {
                const int k = kbase + lane + j * KeyLanes;
                prob[r][k]
                    = (q < p.sq && k < count && start + k <= q) ? acc[j] * p.scale : -INFINITY;
            }
            __syncthreads(); // Protect K readers before the next reuse.
        }
        else
        {
#pragma unroll
            for(int j = 0; j < TileK / KeyLanes; ++j)
                prob[r][kbase + lane + j * KeyLanes] = -INFINITY;
        }
    }

    float row_peak = -INFINITY, score[Chunk / KeyLanes];
#pragma unroll
    for(int j = 0; j < Chunk / KeyLanes; ++j)
    {
        score[j] = prob[r][lane + j * KeyLanes];
        row_peak = fmaxf(row_peak, score[j]);
    }
    row_peak = subgroup<true>(row_peak, KeyLanes);
    float sum = 0.0f;
#pragma unroll
    for(int j = 0; j < Chunk / KeyLanes; ++j)
    {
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
    if(lane == 0)
    {
        peak[r] = row_peak;
        denom[r] = sum;
    }
    __syncthreads();

    float acc[TileQ]{};
    const int common = smaller(count, visible(p, first) - start);
#pragma unroll 2
    for(int k = 0; k < common; ++k)
    {
        const float val = t.v[index(p.v, hk, start + k) + d];
#pragma unroll
        for(int i = 0; i < TileQ; ++i)
            acc[i] = fmaf(prob[i][k], val, acc[i]);
    }
    for(int k = common > 0 ? common : 0; k < count; ++k)
    {
        const float val = t.v[index(p.v, hk, start + k) + d];
#pragma unroll
        for(int i = 0; i < TileQ; ++i)
        {
            // Do not multiply an invisible V by zero: 0 * NaN/Inf is NaN.
            // Conversely, a visible V participates even if its weight underflows.
            if(start + k <= first + i)
                acc[i] = fmaf(prob[i][k], val, acc[i]);
        }
    }
#pragma unroll
    for(int i = 0; i < TileQ; ++i)
    {
        const int token = first + i;
        if(token >= p.sq)
            break;
        if(direct)
        {
            t.o[index(p.o, h, token) + d] = denom[i] == 0.0f ? NAN : acc[i];
            if(d == 0)
                t.lse[index(p.lse, h, token)] = denom[i] == 0.0f ? NAN : peak[i] + logf(denom[i]);
        }
        else if(split == 0)
        {
            t.o[index(p.o, h, token) + d] = acc[i];
            if(d == 0)
            {
                float* meta = firstMeta(p, t, h, token);
                meta[0] = peak[i];
                meta[1] = denom[i];
            }
        }
        else
        {
            float* dst = partial(p, t, h, token, split);
            dst[d] = acc[i];
            if(d == 0)
            {
                dst[D] = peak[i];
                dst[D + 1] = denom[i];
            }
        }
    }
}

// Rare IEEE repair for a row whose partially normalized PV was nonfinite.
// A locally nonzero probability can round to zero after global normalization;
// preserving the sign of Inf, or 0*Inf -> NaN, then requires the global weight.
// This is also used for intermediate overflow on extraordinarily large V.
__device__ float replay(
    Shape p, Buffers t, int h, int q, int d, int count, float top, float* weights, float* sums)
{
    const int hk = h / (p.h / p.hk);
    const float* query = t.q + index(p.q, h, q);
    float local_sum = 0.0f;
    for(int k = d; k < count; k += D)
    {
        const float* key = t.k + index(p.k, hk, k);
        float score = 0.0f;
        for(int c = 0; c < D; ++c)
            score = fmaf(query[c], key[c], score);
        const float weight = expf(score * p.scale - top);
        weights[k] = weight;
        local_sum += weight;
    }
    local_sum = subgroup<false>(local_sum, 32);
    if(d % 32 == 0)
        sums[d / 32] = local_sum;
    __syncthreads();
    const float sum = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    if(d == 0)
        t.lse[index(p.lse, h, q)] = top + logf(sum);
    const float inv = 1.0f / sum;
    float out = 0.0f;
    for(int k = 0; k < count; ++k)
        out = fmaf(weights[k] * inv, t.v[index(p.v, hk, k) + d], out);
    return out;
}

__global__ __launch_bounds__(D) void merge(Shape p, Buffers t)
{
    const int q = blockIdx.x + Chunk, h = blockIdx.y, d = threadIdx.x, n = splits(p, q);
    const float* base = partial(p, t, h, q, 1);
    const float* first = firstMeta(p, t, h, q);
    __shared__ float weights[MaxQ], sums[D / 32], mix[(MaxQ + Chunk - 1) / Chunk], top, sum;
    if(d == 0)
    {
        top = first[0];
        for(int i = 1; i < n; ++i)
            top = fmaxf(top, base[(i - 1) * (D + 2) + D]);
        mix[0] = first[1] == 0.0f ? 0.0f : first[1] * expf(first[0] - top);
        sum = mix[0];
        for(int i = 1; i < n; ++i)
        {
            const float* s = base + (i - 1) * (D + 2);
            mix[i] = s[D + 1] == 0.0f ? 0.0f : s[D + 1] * expf(s[D] - top);
            sum += mix[i];
        }
        if(sum != 0.0f && isfinite(sum))
        {
            const float inv = 1.0f / sum;
            for(int i = 0; i < n; ++i)
                mix[i] *= inv;
        }
    }
    __syncthreads();
    if(sum == 0.0f || !isfinite(sum))
    {
        t.o[index(p.o, h, q) + d] = NAN;
        if(d == 0)
            t.lse[index(p.lse, h, q)] = NAN;
        return;
    }
    const auto dst = index(p.o, h, q) + d;
    float out = fmaf(mix[0], t.o[dst], 0.0f);
    for(int i = 1; i < n; ++i)
        out = fmaf(mix[i], base[(i - 1) * (D + 2) + d], out);
    if(__syncthreads_or(!isfinite(out)))
        out = replay(p, t, h, q, d, visible(p, q), top, weights, sums);
    else if(d == 0)
        t.lse[index(p.lse, h, q)] = top + logf(sum);
    t.o[dst] = out;
}

// Like the AOTriton FP32 kernel, keep Q resident and carry m, l and an
// unnormalized PV accumulator across key tiles. Unlike split-prefix, nothing
// from a completed key tile goes to global memory.
constexpr int OnlineQ = 16, OnlineK = 64, OnlineH = 8, OnlineHk = 2;
constexpr int OnlineSq = 384, OnlineSk = 768;
using Float2 = float __attribute__((ext_vector_type(2)));
using Float8 = float __attribute__((ext_vector_type(8)));

__device__ Float8 matrixProduct(Float2 a, Float2 b, Float8 acc)
{
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_f32_16x16x4_f32(0, a, 0, b, 0, acc, false, false);
#else
    return acc;
#endif
}

__device__ float onlineExp(float centered)
{
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_exp2f(centered * 0x1.715476p+0f);
#else
    return expf(centered);
#endif
}

// Use scalar IEEE FP32 for exceptional magnitudes. In particular, a masked
// nonfinite V must not taint a matrix product via 0*V, while a visible V
// must still participate when its globally normalized weight rounds to zero.
__device__ bool needsScalar(float x)
{
    const uint32_t magnitude = __float_as_uint(x) & 0x7fffffff;
    return magnitude != 0 && magnitude - 0x2f800000u >= 0x20000000u; // [2^-32, 2^32)
}

__device__ Float2 loadPair(const float* x, int row, int head, int heads, int pair)
{
    return *reinterpret_cast<const Float2*>(x + (row * heads + head) * D + 2 * pair);
}

__device__ float workgroupSum(float x, float* waves, int d)
{
    x = subgroup<false>(x, 32);
    if(d % 32 == 0)
        waves[d / 32] = x;
    __syncthreads();
    return (waves[0] + waves[1]) + (waves[2] + waves[3]);
}

__device__ void onlineScalar(
    float scale, Buffers t, int first, int h, int hk, float* weights, float* waves, float* top)
{
    const int d = threadIdx.x;
    for(int q = first; q < first + OnlineQ; ++q)
    {
        const float* query = t.q + (q * OnlineH + h) * D;
        float peak = -INFINITY;
        for(int k = d; k <= q; k += D)
        {
            const float* key = t.k + (k * OnlineHk + hk) * D;
            float score = 0.0f;
            for(int c = 0; c < D; ++c)
                score = fmaf(query[c], key[c], score);
            weights[k] = score * scale;
            peak = fmaxf(peak, weights[k]);
        }
        peak = subgroup<true>(peak, 32);
        if(d % 32 == 0)
            waves[d / 32] = peak;
        __syncthreads();
        if(d == 0)
            *top = fmaxf(fmaxf(waves[0], waves[1]), fmaxf(waves[2], waves[3]));
        __syncthreads();
        const float maxScore = *top;
        float sum = 0.0f;
        for(int k = d; k <= q; k += D)
        {
            const float score = weights[k];
            const float weight = score == -INFINITY ? 0.0f : expf(score - maxScore);
            weights[k] = weight;
            sum += weight;
        }
        sum = workgroupSum(sum, waves, d);
        const float inv = 1.0f / sum;
        float out = 0.0f;
        if(sum == 0.0f || !isfinite(sum))
            out = NAN;
        else
        {
            // The exceptional path must use globally normalized weights.
            // Compensate the long scalar sum without feeding an Inf/NaN
            // through the compensation term.
            float error = 0.0f;
            for(int k = 0; k <= q; ++k)
            {
                const float v = t.v[(k * OnlineHk + hk) * D + d];
                const float weight = weights[k] * inv;
                const float term = fmaf(weight, v, -error);
                const float next = out + term;
                error = isfinite(next) ? (next - out) - term : 0.0f;
                out = next;
            }
        }
        t.o[(q * OnlineH + h) * D + d] = out;
        if(d == 0)
            t.lse[q * OnlineH + h] = sum == 0.0f || !isfinite(sum) ? NAN : maxScore + logf(sum);
        __syncthreads();
    }
}

__global__ __launch_bounds__(D) void online(float scale, Buffers t)
{
    // Run the longest prefixes first. Each of four wave32s computes a 16-key
    // QK fragment, then owns two 16-channel PV fragments.
    const int first = OnlineSq - (static_cast<int>(blockIdx.x) + 1) * OnlineQ;
    const int h = blockIdx.y, hk = h / (OnlineH / OnlineHk), d = threadIdx.x;
    const int wave = d / 32, col = d % 16, pair = (d / 16) % 2;
    const int accRow = pair * 8, normRow = d / 8, normLane = d % 8;
    __shared__ Float2 query[OnlineQ][D / 2];
    __shared__ Float2 kv[OnlineK][D / 2];
    __shared__ float prob[OnlineQ][OnlineK + 2];
    __shared__ float alpha[OnlineQ], denom[OnlineQ];
    __shared__ float weights[OnlineSq], waves[D / 32], top;
    bool scalar = false;
    for(int i = d; i < OnlineQ * (D / 2); i += D)
    {
        const int row = i / (D / 2), c = i % (D / 2);
        const Float2 x = loadPair(t.q, first + row, h, OnlineH, c);
        scalar |= needsScalar(x[0]) | needsScalar(x[1]);
        query[row][c ^ row] = x;
    }
    Float8 out0{}, out1{};
    float oldPeak = -INFINITY, sum = 0.0f, earliestPeak = -INFINITY;
    for(int base = 0; base < first + OnlineQ; base += OnlineK)
    {
        // Both tile sizes are multiples of 16; the last tile has whole WMMA
        // key fragments and never needs to fetch beyond this block's prefix.
        const int keys = smaller(OnlineK, first + OnlineQ - base);
        for(int i = d; i < keys * (D / 2); i += D)
        {
            const int row = i / (D / 2), c = i % (D / 2);
            const Float2 x = loadPair(t.k, base + row, hk, OnlineHk, c);
            scalar |= needsScalar(x[0]) | needsScalar(x[1]);
            kv[row][c ^ (row % 16)] = x;
        }
        __syncthreads();
        Float8 qk{};
        const int k = wave * 16 + col;
        if(wave * 16 < keys)
        {
#pragma unroll 8
            for(int e = 0; e < D / 2; e += 2)
                qk = matrixProduct(query[col][(e + pair) ^ col], kv[k][(e + pair) ^ col], qk);
        }
#pragma unroll
        for(int i = 0; i < 8; ++i)
            prob[accRow + i][k] = base + k <= first + accRow + i ? qk[i] * scale : -INFINITY;
        __syncthreads(); // QK consumers are finished with K; reuse the LDS for V.

        float logits[OnlineK / 8];
        float newPeak = oldPeak;
#pragma unroll
        for(int i = 0; i < OnlineK / 8; ++i)
        {
            logits[i] = prob[normRow][i * 8 + normLane];
            newPeak = fmaxf(newPeak, logits[i]);
        }
        newPeak = subgroup<true>(newPeak, 8);
        if(base == 0)
            earliestPeak = newPeak;
        scalar |= !isfinite(newPeak) || newPeak - earliestPeak > 16.0f;
        const float rescale = base == 0 ? 0.0f : onlineExp(oldPeak - newPeak);
        float tileSum = 0.0f;
#pragma unroll
        for(int i = 0; i < OnlineK / 8; ++i)
        {
            const float delta = logits[i] - newPeak;
            const bool visible = base + i * 8 + normLane <= first + normRow;
            scalar |= visible && (!isfinite(logits[i]) || delta < -32.0f);
            const float weight = visible ? onlineExp(delta) : 0.0f;
            prob[normRow][i * 8 + normLane] = weight;
            tileSum += weight;
        }
        sum = fmaf(sum, rescale, subgroup<false>(tileSum, 8));
        oldPeak = newPeak;
        if(normLane == 0)
            alpha[normRow] = rescale;
        for(int i = d; i < keys * (D / 2); i += D)
        {
            const int row = i / (D / 2), c = i % (D / 2);
            Float2 x = loadPair(t.v, base + row, hk, OnlineHk, c);
            const bool bad0 = needsScalar(x[0]), bad1 = needsScalar(x[1]);
            scalar |= bad0 | bad1;
            x[0] = bad0 ? 0.0f : x[0];
            x[1] = bad1 ? 0.0f : x[1];
            kv[row][c ^ ((row & 2) << 2)] = x;
        }
        __syncthreads();

#pragma unroll
        for(int i = 0; i < 8; ++i)
        {
            out0[i] *= alpha[accRow + i];
            out1[i] *= alpha[accRow + i];
        }
        const int channel = wave * 16 + col;
#pragma unroll 4
        for(int j = 0; j < keys; j += 4)
        {
            const int row = j + 2 * pair;
            const int swizzle = (row & 2) << 2;
            const Float2 w{prob[col][row], prob[col][row + 1]};
            const Float2 v0{kv[row][(channel / 2) ^ swizzle][channel % 2],
                            kv[row + 1][(channel / 2) ^ swizzle][channel % 2]};
            const Float2 v1{kv[row][(channel / 2 + 32) ^ swizzle][channel % 2],
                            kv[row + 1][(channel / 2 + 32) ^ swizzle][channel % 2]};
            out0 = matrixProduct(w, v0, out0);
            out1 = matrixProduct(w, v1, out1);
        }
        if(base + OnlineK < first + OnlineQ)
            __syncthreads();
    }

    scalar |= !(sum > 0.0f) || !isfinite(sum);
    if(normLane == 0)
        denom[normRow] = sum;
    if(__syncthreads_or(scalar))
    {
        onlineScalar(scale, t, first, h, hk, weights, waves, &top);
        return;
    }
#pragma unroll
    for(int i = 0; i < 8; ++i)
    {
        const int row = accRow + i, q = first + row;
        const float inv = 1.0f / denom[row];
        float* dst = t.o + (q * OnlineH + h) * D + wave * 16 + col;
        dst[0] = out0[i] * inv;
        dst[64] = out1[i] * inv;
    }
    if(normLane == 0)
        t.lse[(first + normRow) * OnlineH + h] = oldPeak + logf(sum);
}

bool packedBshd(Stride stride, int heads, int channels)
{
    return stride.h == channels && stride.s == int64_t(heads) * channels;
}

bool onlineShape(const Shape& p)
{
    return p.h == OnlineH && p.hk == OnlineHk && p.sq == OnlineSq && p.sk == OnlineSk
           && packedBshd(p.q, OnlineH, D) && packedBshd(p.k, OnlineHk, D)
           && packedBshd(p.v, OnlineHk, D) && packedBshd(p.o, OnlineH, D)
           && packedBshd(p.lse, OnlineH, 1) && std::isfinite(p.scale);
}

uint64_t workspace(Shape p)
{
    if(p.h < 1 || p.h > MaxH || p.sq < 1 || p.sq > MaxQ || p.sk < 1 || p.sk > MaxKV)
        return UINT64_MAX;
    const uint64_t bytes
        = uint64_t(p.h) * (tailStates(p) * (D + 2) + 2 * multiRows(p)) * sizeof(float);
    return bytes <= MaxBytes ? bytes : UINT64_MAX;
}
} // namespace

hipError_t resolveKernels(bool onlineSchedule)
{
    hipFuncAttributes attributes{};
    if(onlineSchedule)
    {
        return hipFuncGetAttributes(&attributes, reinterpret_cast<const void*>(online));
    }
    if(const auto status = hipFuncGetAttributes(&attributes, reinterpret_cast<const void*>(slice));
       status != hipSuccess)
    {
        return status;
    }
    return hipFuncGetAttributes(&attributes, reinterpret_cast<const void*>(merge));
}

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

uint64_t onlineWorkspaceBytes(const Shape& p)
{
    return onlineShape(p) ? 0 : UINT64_MAX;
}

hipError_t launchOnline(const Shape& p, const Buffers& t, uint64_t, hipStream_t stream)
{
    if(!onlineShape(p) || !t.q || !t.k || !t.v || !t.o || !t.lse
       || (reinterpret_cast<uintptr_t>(t.q) | reinterpret_cast<uintptr_t>(t.k)
           | reinterpret_cast<uintptr_t>(t.v))
                  % alignof(Float2)
              != 0)
        return hipErrorInvalidValue;
    online<<<dim3(OnlineSq / OnlineQ, OnlineH), D, 0, stream>>>(p.scale, t);
    return hipGetLastError();
}
} // namespace hip_kernel_provider::gfx1250_sdpa_engine::fp32_prefix
