// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Compile as a host+device object with a gfx1250-capable ROCm clang:
// hipcc --offload-arch=gfx1250 -O3 -std=c++17 -fPIC -fno-strict-aliasing -c Gfx1250SplitKv.hip -o Gfx1250SplitKv.o
// Link the object into the provider with the matching HIP runtime. No fast math.
#include <hip/hip_runtime.h>

#include "SplitKvLaunch.hpp"

namespace hip_kernel_provider::gfx1250_sdpa_engine::splitkv {
namespace {
constexpr int D = HEAD_DIM, R = 16, N = 32, VP = D + 16;
constexpr float LOG2E = 1.4426950408889634f, LN2 = 0.6931471805599453f;

using U8 = uint16_t __attribute__((ext_vector_type(8)));
using U16 = uint16_t __attribute__((ext_vector_type(16)));
using F8 = float __attribute__((ext_vector_type(8)));
using H8 = _Float16 __attribute__((ext_vector_type(8)));
using H16 = _Float16 __attribute__((ext_vector_type(16)));
using B8 = __bf16 __attribute__((ext_vector_type(8)));
using B16 = __bf16 __attribute__((ext_vector_type(16)));

__device__ __forceinline__ U8 read8(const uint16_t* p) {
    return *reinterpret_cast<const U8*>(p);
}
__device__ __forceinline__ U16 cat(U8 lo, U8 hi) {
    return __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7,
                                                     8, 9, 10, 11, 12, 13, 14, 15);
}
template<bool BF> __device__ __forceinline__ U8 narrow(F8 x) {
    if constexpr (BF)
        return __builtin_bit_cast(U8, __builtin_convertvector(x, B8));
    else
        return __builtin_bit_cast(U8, __builtin_convertvector(x, H8));
}
template<bool BF> __device__ __forceinline__ F8 mma(U16 a, U16 b, F8 c) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (BF)
        return __builtin_amdgcn_wmma_f32_16x16x32_bf16(
            false, __builtin_bit_cast(B16, a), false, __builtin_bit_cast(B16, b), 0, c, false, false);
    else
        return __builtin_amdgcn_wmma_f32_16x16x32_f16(
            false, __builtin_bit_cast(H16, a), false, __builtin_bit_cast(H16, b), 0, c, false, false);
#else
    return c;
#endif
}
template<bool BF> __device__ __forceinline__ U8 read_transpose(U8* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (BF)
        return __builtin_bit_cast(U8, __builtin_amdgcn_ds_load_tr16_b128_v8bf16(
            (__attribute__((address_space(3))) B8*)p));
    else {
        // The LDS intrinsic spells its FP16 storage type __fp16, whereas the
        // WMMA and RNE narrowing above use _Float16.
        using LdsH8 = __fp16 __attribute__((ext_vector_type(8)));
        return __builtin_bit_cast(U8, __builtin_amdgcn_ds_load_tr16_b128_v8f16(
            (__attribute__((address_space(3))) LdsH8*)p));
    }
#else
    return {};
#endif
}
__device__ __forceinline__ float e2(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_exp2f(x);
#else
    return exp2f(x);
#endif
}

// Max is in base-2 units inside the kernel. Sum and O are UNnormalized and are
// both relative to max. An empty item (including an empty split) is (-inf,0,0).
__device__ __forceinline__ float relative_weight(float m, float l, float top) {
    return l == 0.0f ? 0.0f : e2(m - top);
}
__device__ __forceinline__ float lse(float m, float l) {
    return l == 0.0f ? -INFINITY : fmaf(m, LN2, logf(l));
}
__device__ __forceinline__ int64_t row_slot(const Forward& p, int b, int h, int q, int s) {
    return (((int64_t)b * p.heads + h) * p.sq + q) * p.splits + s;
}

// One workgroup per (batch, KV head, tile of 16 packed query rows, KV split).
// Waves process disjoint 32-key tiles inside a split without block barriers in the
// loop. Each wave reuses K/V for all 16 query rows. V's wave-private LDS tile is
// recycled as the wave's FP32 partial when the last tile has been consumed.
union WaveLds {
    U8 v[N][VP / 8];
    struct {
        F8 o[R][D / 8];
        float m[R], l[R];
    } end;
};

template<bool BF, int W, bool Direct, bool Aligned>
__global__ __launch_bounds__(32 * W) void segments(Forward p, Buffers t) {
    __shared__ WaveLds shared[W];
    const int wi = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int low = lane % R, half = lane / R;
    const int g = p.heads / p.kv_heads, rows = g * p.sq;
    const int rt = blockIdx.x * R, b = blockIdx.y / p.kv_heads, kh = blockIdx.y % p.kv_heads;
    const int h = kh * g + (rt + low) / p.sq, q = (rt + low) % p.sq;
    const int tiles = (p.sk + N - 1) / N;
    // Partition the tile index range evenly, including non-power-of-two split
    // counts. The last key tile masks its tail before both K/V loads and softmax.
    const int split = blockIdx.z;
    const int first = Direct ? 0 : int((int64_t)split * tiles / p.splits);
    const int last = Direct ? tiles : int((int64_t)(split + 1) * tiles / p.splits);
    const uint16_t* kb = t.k + p.k.offset(b, kh, 0);
    const uint16_t* vb = t.v + p.v.offset(b, kh, 0);
    U16 qfrag[D / N] = {};
    if (rt + low < rows && first + wi < last) {
        const auto* qp = t.q + p.q.offset(b, h, q) + half * 8;
        #pragma unroll
        for (int d = 0; d < D / N; ++d)
            qfrag[d] = cat(read8(qp + d * N), read8(qp + d * N + 16));
    }

    float m = -INFINITY, l = 0.0f;
    F8 o[D / R] = {};
    const int trans_row = half * 8 + lane % 8;
    const int trans_col8 = (lane / 8) % 2;
    for (int tile = first + wi; tile < last; tile += W) {
        const int start = tile * N;
        // Coalesced b128 loads from the unmodified BHSD/BSHD tensor.
        #pragma unroll
        for (int i = 0; i < D / 8; ++i) {
            const int r = i * 2 + lane / (D / 8), c8 = lane % (D / 8);
            U8 val{};
            if (Aligned || start + r < p.sk)
                val = read8(vb + (start + r) * p.v.s + c8 * 8);
            shared[wi].v[r][c8] = val;
        }

        // QK^T in transposed orientation: lane%16 is the query, and the
        // two lane halves cover 8+8 keys per accumulator. Two are needed.
        F8 sa{}, sb{};
        const int akey = start + low, bkey = akey + R;
        #pragma unroll
        for (int d = 0; d < D / N; ++d) {
            const int col = d * N + half * 8;
            U16 ka{}, kk{};
            if (Aligned || akey < p.sk) {
                const auto* kp = kb + akey * p.k.s + col;
                ka = cat(read8(kp), read8(kp + 16));
            }
            if (Aligned || bkey < p.sk) {
                const auto* kp = kb + bkey * p.k.s + col;
                kk = cat(read8(kp), read8(kp + 16));
            }
            sa = mma<BF>(ka, qfrag[d], sa);
            sb = mma<BF>(kk, qfrag[d], sb);
        }
        const float scale2 = p.scale * LOG2E;
        float local_max = -INFINITY;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int key = start + half * 8 + i;
            sa[i] = (Aligned || key < p.sk) ? sa[i] * scale2 : -INFINITY;
            sb[i] = (Aligned || key + R < p.sk) ? sb[i] * scale2 : -INFINITY;
            local_max = fmaxf(local_max, fmaxf(sa[i], sb[i]));
        }
        const float top = fmaxf(m, fmaxf(local_max, __shfl_xor(local_max, 16, 32)));
        const float keep = relative_weight(m, l, top);
        float ps = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sa[i] = e2(sa[i] - top);
            sb[i] = e2(sb[i] - top);
            ps += sa[i] + sb[i];
        }
        l = fmaf(l, keep, ps + __shfl_xor(ps, 16, 32));
        m = top;
        const U16 pp = cat(narrow<BF>(sa), narrow<BF>(sb));
        // Cross-lane LDS transpose of each 8x8 subtile. GFX1250 K32
        // operand ordering interleaves the two 16-key groups just like pp.
        __syncwarp();
        #pragma unroll
        for (int d = 0; d < D / R; ++d) {
            const int c8 = d * 2 + trans_col8;
            const U16 vv = cat(read_transpose<BF>(&shared[wi].v[trans_row][c8]),
                               read_transpose<BF>(&shared[wi].v[trans_row + R][c8]));
            o[d] = mma<BF>(vv, pp, o[d] * keep);
        }
        __syncwarp();
    }

    if constexpr (W == 1) {
        if (rt + low >= rows) return;
        if constexpr (Direct) {
            if (!half) t.stats[p.stats.offset(b, h, q)] = lse(m, l);
            uint16_t* dst = t.o + p.o.offset(b, h, q) + half * 8;
            const float inv = l == 0.0f ? 0.0f : 1.0f / l;
            #pragma unroll
            for (int d = 0; d < D / R; ++d)
                *reinterpret_cast<U8*>(dst + d * R) = narrow<BF>(o[d] * inv);
        } else {
            const int64_t slot = row_slot(p, b, h, q, split);
            if (!half) {
                const int64_t ms = (int64_t)p.batch * p.heads * p.sq * p.splits * D + slot * 2;
                t.ws[ms] = m;
                t.ws[ms + 1] = l;
            }
            auto* dst = reinterpret_cast<F8*>(t.ws + slot * D);
            #pragma unroll
            for (int d = 0; d < D / R; ++d) dst[d * 2 + half] = o[d];
        }
    } else {
        if (!half) {
            shared[wi].end.m[low] = m;
            shared[wi].end.l[low] = l;
        }
        #pragma unroll
        for (int d = 0; d < D / R; ++d) shared[wi].end.o[low][d * 2 + half] = o[d];
        __syncthreads();
        // Each set of W*2 threads writes one packed query row, with neighboring
        // threads taking neighboring eight-channel vectors. Rows may be ragged.
        constexpr int C = W * 2;
        const int r = threadIdx.x / C, c = threadIdx.x % C;
        if (rt + r >= rows) return;
        const int oh = kh * g + (rt + r) / p.sq, oq = (rt + r) % p.sq;
        float top = -INFINITY, sum = 0.0f, a[W];
        #pragma unroll
        for (int w = 0; w < W; ++w) top = fmaxf(top, shared[w].end.m[r]);
        #pragma unroll
        for (int w = 0; w < W; ++w) {
            const float lw = shared[w].end.l[r];
            a[w] = relative_weight(shared[w].end.m[r], lw, top);
            sum = fmaf(a[w], lw, sum);
        }
        const float inv = sum == 0.0f ? 0.0f : 1.0f / sum;
        const int64_t slot = Direct ? 0 : row_slot(p, b, oh, oq, split);
        if (c == 0) {
            if constexpr (Direct) t.stats[p.stats.offset(b, oh, oq)] = lse(top, sum);
            else {
                const int64_t ms = (int64_t)p.batch * p.heads * p.sq * p.splits * D + slot * 2;
                t.ws[ms] = top;
                t.ws[ms + 1] = sum;
            }
        }
        #pragma unroll
        for (int d = c; d < D / 8; d += C) {
            F8 out{};
            #pragma unroll
            for (int w = 0; w < W; ++w) out += shared[w].end.o[r][d] * a[w];
            if constexpr (Direct)
                *reinterpret_cast<U8*>(t.o + p.o.offset(b, oh, oq) + d * 8) = narrow<BF>(out * inv);
            else
                reinterpret_cast<F8*>(t.ws + slot * D)[d] = out;
        }
    }
}

// Four rows per workgroup, one wave per row. Each lane reads one split's
// metadata, then broadcasts its rescale for the coalesced weighted-O fold.
template<bool BF>
__global__ void merge(Forward p, Buffers t) {
    const int64_t row = (int64_t)blockIdx.x * 4 + threadIdx.x / 32;
    const int64_t nrows = (int64_t)p.batch * p.heads * p.sq;
    if (row >= nrows) return;
    const int lane = threadIdx.x % 32;
    const float* in = t.ws + row * p.splits * D;
    const float* ms = t.ws + nrows * p.splits * D + row * p.splits * 2;
    const float m = lane < p.splits ? ms[lane * 2] : -INFINITY;
    const float l = lane < p.splits ? ms[lane * 2 + 1] : 0.0f;
    float top = m;
    #pragma unroll
    for (int x = 16; x; x /= 2) top = fmaxf(top, __shfl_xor(top, x, 32));
    const float a = relative_weight(m, l, top);
    float sum = a * l;
    #pragma unroll
    for (int x = 16; x; x /= 2) sum += __shfl_xor(sum, x, 32);
    const float inv = sum == 0.0f ? 0.0f : 1.0f / sum;
    const float aw = a * inv;
    float4 out{};
    for (int s = 0; s < p.splits; ++s) {
        const float w = __shfl(aw, s, 32);
        const auto u = reinterpret_cast<const float4*>(in + s * D)[lane];
        out.x = fmaf(w, u.x, out.x);
        out.y = fmaf(w, u.y, out.y);
        out.z = fmaf(w, u.z, out.z);
        out.w = fmaf(w, u.w, out.w);
    }
    const int q = row % p.sq, h = (row / p.sq) % p.heads, b = row / p.sq / p.heads;
    if (!lane) t.stats[p.stats.offset(b, h, q)] = lse(top, sum);
    using U4 = uint16_t __attribute__((ext_vector_type(4)));
    const F8 a8{out.x, out.y, out.z, out.w, 0.0f, 0.0f, 0.0f, 0.0f};
    const U8 r8 = narrow<BF>(a8);
    *reinterpret_cast<U4*>(t.o + p.o.offset(b, h, q) + lane * 4) =
        __builtin_shufflevector(r8, r8, 0, 1, 2, 3);
}

template<bool BF> hipError_t launch(Forward p, Buffers t, hipStream_t stream) {
    constexpr int W = 4;
    const dim3 grid((p.heads / p.kv_heads * p.sq + R - 1) / R, p.batch * p.kv_heads, p.splits);
    if (p.splits == 1) {
        segments<BF, W, true, true><<<grid, 32 * W, 0, stream>>>(p, t);
        return hipGetLastError();
    }
    segments<BF, W, false, true><<<grid, 32 * W, 0, stream>>>(p, t);
    if (auto status = hipGetLastError(); status != hipSuccess) return status;
    const int64_t nrows = (int64_t)p.batch * p.heads * p.sq;
    merge<BF><<<(nrows + 3) / 4, 128, 0, stream>>>(p, t);
    return hipGetLastError();
}
} // namespace

hipError_t launchForward(bool bf16, const Forward& shape, const Buffers& buffers, hipStream_t stream) {
    return bf16 ? launch<true>(shape, buffers, stream)
                : launch<false>(shape, buffers, stream);
}
} // namespace hip_kernel_provider::gfx1250_sdpa_engine::splitkv
