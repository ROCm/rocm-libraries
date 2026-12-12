// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Compile as a host+device object with a gfx1250-capable ROCm clang:
// hipcc --offload-arch=gfx1250 -O3 -std=c++17 -fPIC -fno-strict-aliasing -c Gfx1250SplitKv.hip -o Gfx1250SplitKv.o
// Link the object into the provider with the matching HIP runtime. No fast math.
#include <hip/hip_runtime.h>

#include "SplitKvLaunch.hpp"

namespace hip_kernel_provider::gfx1250_sdpa_engine::splitkv
{
namespace
{
constexpr int R = QUERY_TILE, N = 32;
constexpr float LOG2E = 1.4426950408889634f, LN2 = 0.6931471805599453f;

using U8 = uint16_t __attribute__((ext_vector_type(8)));
using U16 = uint16_t __attribute__((ext_vector_type(16)));
using F8 = float __attribute__((ext_vector_type(8)));
using H8 = _Float16 __attribute__((ext_vector_type(8)));
using H16 = _Float16 __attribute__((ext_vector_type(16)));
using B8 = __bf16 __attribute__((ext_vector_type(8)));
using B16 = __bf16 __attribute__((ext_vector_type(16)));

__device__ __forceinline__ U8 read8(const uint16_t* p)
{
    return *reinterpret_cast<const U8*>(p);
}
__device__ __forceinline__ U16 cat(U8 lo, U8 hi)
{
    return __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}
template <bool BF>
__device__ __forceinline__ U8 narrow(F8 x)
{
    if constexpr(BF)
        return __builtin_bit_cast(U8, __builtin_convertvector(x, B8));
    else
        return __builtin_bit_cast(U8, __builtin_convertvector(x, H8));
}
template <bool BF>
__device__ __forceinline__ F8 mma(U16 a, U16 b, F8 c)
{
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr(BF)
        return __builtin_amdgcn_wmma_f32_16x16x32_bf16(false,
                                                       __builtin_bit_cast(B16, a),
                                                       false,
                                                       __builtin_bit_cast(B16, b),
                                                       0,
                                                       c,
                                                       false,
                                                       false);
    else
        return __builtin_amdgcn_wmma_f32_16x16x32_f16(false,
                                                      __builtin_bit_cast(H16, a),
                                                      false,
                                                      __builtin_bit_cast(H16, b),
                                                      0,
                                                      c,
                                                      false,
                                                      false);
#else
    return c;
#endif
}
template <bool BF>
__device__ __forceinline__ U8 read_transpose(U8* p)
{
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr(BF)
        return __builtin_bit_cast(
            U8,
            __builtin_amdgcn_ds_load_tr16_b128_v8bf16((__attribute__((address_space(3))) B8*)p));
    else
    {
        // The LDS intrinsic spells its FP16 storage type __fp16, whereas the
        // WMMA and RNE narrowing above use _Float16.
        using LdsH8 = __fp16 __attribute__((ext_vector_type(8)));
        return __builtin_bit_cast(
            U8,
            __builtin_amdgcn_ds_load_tr16_b128_v8f16((__attribute__((address_space(3))) LdsH8*)p));
    }
#else
    return {};
#endif
}
__device__ __forceinline__ float e2(float x)
{
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_exp2f(x);
#else
    return exp2f(x);
#endif
}

// Max is in base-2 units inside the kernel. Sum and O are UNnormalized and are
// both relative to max. An empty item (including an empty split) is (-inf,0,0).
__device__ __forceinline__ float relative_weight(float m, float l, float top)
{
    return l == 0.0f ? 0.0f : e2(m - top);
}
__device__ __forceinline__ float lse(float m, float l)
{
    return l == 0.0f ? -INFINITY : fmaf(m, LN2, logf(l));
}
__device__ __forceinline__ int64_t row_slot(const Forward& p, int b, int h, int q, int s)
{
    return (((int64_t)b * p.heads + h) * p.sq + q) * p.splits + s;
}

struct KeyRange
{
    int begin, end;
    __device__ bool contains(int key) const
    {
        return begin <= key && key < end;
    }
};

// Union of the visible key intervals for consecutive live query rows. A row
// with no matching key gets the empty interval, including left-of-cache rows
// when Sq > Skv and the diagonal is bottom-right.
template <class Shape>
__device__ __forceinline__ KeyRange visible(const Shape& p, int sq, int sk, int q_min, int q_max)
{
    if(q_min >= sq || !sk)
        return {0, 0};
    const int offset = p.bottomRight ? sk - sq : 0;
    const int64_t lo = p.left < 0 ? 0 : (int64_t)q_min + offset - p.left;
    const int64_t hi = p.right < 0 ? sk : (int64_t)q_max + offset + p.right + 1;
    const int64_t begin = lo > 0 ? lo : 0, end = hi < sk ? hi : sk;
    return begin < end ? KeyRange{int(begin), int(end)} : KeyRange{0, 0};
}

__device__ __forceinline__ int64_t
    lookup_row(const Page& p, const int32_t* table, Stride stride, int b, int h, int key)
{
    const int entry = key / p.tokens;
    if(entry >= p.width)
        return -1;
    const int page = table[b * p.batchStride + entry * p.entryStride];
    return page >= 0 && page < p.count ? stride.offset(page, h, key - entry * p.tokens) : -1;
}

// One workgroup per (batch, KV head, tile of 16 packed query rows, KV split).
// Waves process disjoint 32-key tiles inside a split without block barriers in the
// loop. Each wave reuses K/V for all 16 query rows. V's wave-private LDS tile is
// recycled as the wave's FP32 partial when the last tile has been consumed.
template <int D>
union WaveLds
{
    U8 v[N][(D + 16) / 8];
    struct
    {
        F8 o[R][D / 8];
        float m[R], l[R];
    } end;
};

template <bool BF, int W, bool Direct, bool Aligned, bool Paged, int D, bool Masked = false>
__device__ __forceinline__ void segments_impl(const Forward& p,
                                              const Buffers& t,
                                              WaveLds<D> (&shared)[W],
                                              const PagedForward* paging = nullptr,
                                              const PagedBuffers* pages = nullptr)
{
    const int wi = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int low = lane % R, half = lane / R;
    const int g = p.heads / p.kvHeads, rows = g * p.sq;
    const int rt = blockIdx.x * R, b = blockIdx.y / p.kvHeads, kh = blockIdx.y % p.kvHeads;
    const int h = kh * g + (rt + low) / p.sq, q = (rt + low) % p.sq;
    int first_tile = 0, tiles = (p.sk + N - 1) / N;
    KeyRange row_keys{}, tile_keys{};
    if constexpr(Paged)
    {
        const int sq = pages->qLength[b * paging->qLengthStride];
        const int sk = pages->kvLength[b * paging->kvLengthStride];
        // Bad device lengths make the batch empty, without touching its cache
        // or Q. Valid zero lengths also produce empty rows.
        if(sq > 0 && sq <= p.sq && sk > 0 && sk <= p.sk)
        {
            const int tile_end = min(rt + R, rows) - 1;
            const bool one_head = rt / p.sq == tile_end / p.sq;
            const int q_min = one_head ? rt % p.sq : 0;
            const int q_max = one_head ? min(tile_end % p.sq, sq - 1) : sq - 1;
            tile_keys = visible(*paging, sq, sk, q_min, q_max);
            if(rt + low < rows)
                row_keys = visible(*paging, sq, sk, q, q);
        }
    }
    else if constexpr(Masked)
    {
        const int tile_end = min(rt + R, rows) - 1;
        const bool one_head = rt / p.sq == tile_end / p.sq;
        tile_keys = visible(
            p, p.sq, p.sk, one_head ? rt % p.sq : 0, one_head ? tile_end % p.sq : p.sq - 1);
        if(rt + low < rows)
            row_keys = visible(p, p.sq, p.sk, q, q);
    }
    if constexpr(Paged || Masked)
    {
        first_tile = tile_keys.begin / N;
        tiles = (tile_keys.end + N - 1) / N - first_tile;
    }
    // Partition the tile index range evenly, including non-power-of-two split
    // counts. The last key tile masks its tail before both K/V loads and softmax.
    const int split = blockIdx.z;
    const int first = first_tile + (Direct ? 0 : int((int64_t)split * tiles / p.splits));
    const int last = first_tile + (Direct ? tiles : int((int64_t)(split + 1) * tiles / p.splits));
    const uint16_t* kb = t.k;
    const uint16_t* vb = t.v;
    if constexpr(!Paged)
    {
        kb += p.k.offset(b, kh, 0);
        vb += p.v.offset(b, kh, 0);
    }
    U16 qfrag[D / N] = {};
    if(rt + low < rows && first + wi < last
       && (!(Paged || Masked) || row_keys.begin < row_keys.end))
    {
        const auto* qp = t.q + p.q.offset(b, h, q) + half * 8;
#pragma unroll
        for(int d = 0; d < D / N; ++d)
            qfrag[d] = cat(read8(qp + d * N), read8(qp + d * N + 16));
    }

    float m = -INFINITY, l = 0.0f;
    F8 o[D / R] = {};
    const int trans_row = half * 8 + lane % 8;
    const int trans_col8 = (lane / 8) % 2;
    for(int tile = first + wi; tile < last; tile += W)
    {
        const int start = tile * N;
        int64_t k_offset = -1, v_offset = -1;
        uint32_t live = 0;
        if constexpr(Paged)
        {
            // Resolve each logical key once per side, then broadcast offsets
            // within the wave. No cache address is formed with an invalid ID.
            const int key = start + lane;
            if(tile_keys.contains(key))
            {
                k_offset = lookup_row(paging->kPage, pages->kTable, p.k, b, kh, key);
                if(k_offset >= 0)
                    v_offset = lookup_row(paging->vPage, pages->vTable, p.v, b, kh, key);
                if(v_offset < 0)
                    k_offset = -1;
            }
            live = static_cast<uint32_t>(__ballot(k_offset >= 0));
            if(!live)
                continue;
        }
        // Coalesced b128 loads from the unmodified BHSD/BSHD tensor.
        bool nonfinite_v = false;
#pragma unroll
        for(int i = 0; i < D / 8; ++i)
        {
            const int vector = i * 32 + lane;
            const int r = vector / (D / 8), c8 = vector % (D / 8);
            U8 val{};
            if constexpr(Paged)
            {
                const int64_t offset = __shfl(v_offset, r, 32);
                if(offset >= 0)
                    val = read8(vb + offset + c8 * 8);
            }
            else if(Masked ? tile_keys.contains(start + r) : (Aligned || start + r < p.sk))
                val = read8(vb + (start + r) * p.v.s + c8 * 8);
            if constexpr(Paged || Masked)
            {
                constexpr uint16_t exponent = BF ? 0x7f80 : 0x7c00;
#pragma unroll
                for(int c = 0; c < 8; ++c)
                    nonfinite_v |= (val[c] & exponent) == exponent;
            }
            shared[wi].v[r][c8] = val;
        }

        // QK^T in transposed orientation: lane%16 is the query, and the
        // two lane halves cover 8+8 keys per accumulator. Two are needed.
        F8 sa{}, sb{};
        const int akey = start + low, bkey = akey + R;
        const uint16_t* ka_row = nullptr;
        const uint16_t* kb_row = nullptr;
        if constexpr(Paged)
        {
            const int64_t a_offset = __shfl(k_offset, low, 32);
            const int64_t b_offset = __shfl(k_offset, low + R, 32);
            if(a_offset >= 0)
                ka_row = kb + a_offset;
            if(b_offset >= 0)
                kb_row = kb + b_offset;
        }
#pragma unroll
        for(int d = 0; d < D / N; ++d)
        {
            const int col = d * N + half * 8;
            U16 ka{}, kk{};
            if constexpr(Paged)
            {
                if(ka_row)
                    ka = cat(read8(ka_row + col), read8(ka_row + col + 16));
                if(kb_row)
                    kk = cat(read8(kb_row + col), read8(kb_row + col + 16));
            }
            else if(Masked ? tile_keys.contains(akey) : (Aligned || akey < p.sk))
            {
                const auto* kp = kb + akey * p.k.s + col;
                ka = cat(read8(kp), read8(kp + 16));
            }
            if(!Paged && (Masked ? tile_keys.contains(bkey) : (Aligned || bkey < p.sk)))
            {
                const auto* kp = kb + bkey * p.k.s + col;
                kk = cat(read8(kp), read8(kp + 16));
            }
            sa = mma<BF>(ka, qfrag[d], sa);
            sb = mma<BF>(kk, qfrag[d], sb);
        }
        const float scale2 = p.scale * LOG2E;
        float local_max = -INFINITY;
#pragma unroll
        for(int i = 0; i < 8; ++i)
        {
            const int key = start + half * 8 + i;
            if constexpr(Paged)
            {
                const int r = half * 8 + i;
                const bool a_live = (live >> r) & 1u;
                const bool b_live = (live >> (r + R)) & 1u;
                sa[i] = a_live && row_keys.contains(key) ? sa[i] * scale2 : -INFINITY;
                sb[i] = b_live && row_keys.contains(key + R) ? sb[i] * scale2 : -INFINITY;
            }
            else if constexpr(Masked)
            {
                sa[i] = row_keys.contains(key) ? sa[i] * scale2 : -INFINITY;
                sb[i] = row_keys.contains(key + R) ? sb[i] * scale2 : -INFINITY;
            }
            else
            {
                sa[i] = (Aligned || key < p.sk) ? sa[i] * scale2 : -INFINITY;
                sb[i] = (Aligned || key + R < p.sk) ? sb[i] * scale2 : -INFINITY;
            }
            local_max = fmaxf(local_max, fmaxf(sa[i], sb[i]));
        }
        const float tile_max = fmaxf(local_max, __shfl_xor(local_max, 16, 32));
        const float top = fmaxf(m, tile_max);
        const float keep = relative_weight(m, l, top);
        float ps = 0.0f;
#pragma unroll
        for(int i = 0; i < 8; ++i)
        {
            // An empty row in this wave can have both score and top at -inf.
            if constexpr(Masked)
            {
                const int key = start + half * 8 + i;
                sa[i] = row_keys.contains(key) ? e2(sa[i] - top) : 0.0f;
                sb[i] = row_keys.contains(key + R) ? e2(sb[i] - top) : 0.0f;
            }
            else
            {
                sa[i] = Paged && top == -INFINITY ? 0.0f : e2(sa[i] - top);
                sb[i] = Paged && top == -INFINITY ? 0.0f : e2(sb[i] - top);
            }
            ps += sa[i] + sb[i];
        }
        l = fmaf(l, keep, ps + __shfl_xor(ps, 16, 32));
        m = top;
        const U16 pp = cat(narrow<BF>(sa), narrow<BF>(sb));
        // Cross-lane LDS transpose of each 8x8 subtile. GFX1250 K32
        // operand ordering interleaves the two 16-key groups just like pp.
        __syncwarp();
        if constexpr(Paged || Masked)
        {
            // WMMA would multiply a masked zero probability by NaN/Inf V.
            // Only exceptional tiles need a row-specific PV fold.
            if(__ballot(nonfinite_v))
            {
                const U8 pa = narrow<BF>(sa), pb = narrow<BF>(sb);
#pragma unroll
                for(int d = 0; d < D / R; ++d)
                    o[d] *= keep;
#pragma unroll 1
                for(int r = 0; r < N; ++r)
                {
                    const unsigned local = (r < R ? pa : pb)[r % 8];
                    const auto bits = uint16_t(__shfl(local, low + ((r / 8) % 2) * R, 32));
                    const float prob = BF ? float(__builtin_bit_cast(__bf16, bits))
                                          : float(__builtin_bit_cast(_Float16, bits));
                    if(row_keys.contains(start + r) && (!Paged || ((live >> r) & 1u)))
                    {
#pragma unroll
                        for(int d = 0; d < D / R; ++d)
                        {
                            const U8 raw = shared[wi].v[r][d * 2 + half];
                            const F8 values
                                = BF ? __builtin_convertvector(__builtin_bit_cast(B8, raw), F8)
                                     : __builtin_convertvector(__builtin_bit_cast(H8, raw), F8);
#pragma unroll
                            for(int c = 0; c < 8; ++c)
                                o[d][c] = fmaf(prob, values[c], o[d][c]);
                        }
                    }
                }
                __syncwarp();
                continue;
            }
        }
#pragma unroll
        for(int d = 0; d < D / R; ++d)
        {
            const int c8 = d * 2 + trans_col8;
            const U16 vv = cat(read_transpose<BF>(&shared[wi].v[trans_row][c8]),
                               read_transpose<BF>(&shared[wi].v[trans_row + R][c8]));
            const F8 next = mma<BF>(vv, pp, o[d] * keep);
            if(Masked ? (row_keys.begin < row_keys.end && row_keys.begin < start + N
                         && start < row_keys.end)
                      : (!Paged || tile_max != -INFINITY))
                o[d] = next;
        }
        __syncwarp();
    }

    if constexpr(W == 1)
    {
        if(rt + low >= rows)
            return;
        if constexpr(Direct)
        {
            if(!half && t.stats)
                t.stats[p.stats.offset(b, h, q)] = lse(m, l);
            uint16_t* dst = t.o + p.o.offset(b, h, q) + half * 8;
            const float inv = l == 0.0f ? 0.0f : 1.0f / l;
#pragma unroll
            for(int d = 0; d < D / R; ++d)
                *reinterpret_cast<U8*>(dst + d * R) = narrow<BF>(o[d] * inv);
        }
        else
        {
            const int64_t slot = row_slot(p, b, h, q, split);
            if(!half)
            {
                const int64_t ms = (int64_t)p.batch * p.heads * p.sq * p.splits * D + slot * 2;
                t.ws[ms] = m;
                t.ws[ms + 1] = l;
            }
            auto* dst = reinterpret_cast<F8*>(t.ws + slot * D);
            const float inv = l == 0.0f ? 0.0f : 1.0f / l;
#pragma unroll
            for(int d = 0; d < D / R; ++d)
                dst[d * 2 + half] = o[d] * inv;
        }
    }
    else
    {
        if(!half)
        {
            shared[wi].end.m[low] = m;
            shared[wi].end.l[low] = l;
        }
#pragma unroll
        for(int d = 0; d < D / R; ++d)
            shared[wi].end.o[low][d * 2 + half] = o[d];
        __syncthreads();
        // Each set of W*2 threads writes one packed query row, with neighboring
        // threads taking neighboring eight-channel vectors. Rows may be ragged.
        constexpr int C = W * 2;
        const int r = threadIdx.x / C, c = threadIdx.x % C;
        if(rt + r >= rows)
            return;
        const int oh = kh * g + (rt + r) / p.sq, oq = (rt + r) % p.sq;
        float top = -INFINITY, sum = 0.0f, a[W];
#pragma unroll
        for(int w = 0; w < W; ++w)
            top = fmaxf(top, shared[w].end.m[r]);
#pragma unroll
        for(int w = 0; w < W; ++w)
        {
            const float lw = shared[w].end.l[r];
            a[w] = relative_weight(shared[w].end.m[r], lw, top);
            sum = fmaf(a[w], lw, sum);
        }
        const float inv = sum == 0.0f ? 0.0f : 1.0f / sum;
        const int64_t slot = Direct ? 0 : row_slot(p, b, oh, oq, split);
        if(c == 0)
        {
            if constexpr(Direct)
            {
                if(t.stats)
                    t.stats[p.stats.offset(b, oh, oq)] = lse(top, sum);
            }
            else
            {
                const int64_t ms = (int64_t)p.batch * p.heads * p.sq * p.splits * D + slot * 2;
                t.ws[ms] = top;
                t.ws[ms + 1] = sum;
            }
        }
#pragma unroll
        for(int d = c; d < D / 8; d += C)
        {
            F8 out{};
// Normalize before adding wave numerators: their unscaled sum
// can overflow even when the attention result is finite.
#pragma unroll
            for(int w = 0; w < W; ++w)
                out += shared[w].end.o[r][d] * (a[w] * inv);
            if constexpr(Direct)
            {
                *reinterpret_cast<U8*>(t.o + p.o.offset(b, oh, oq) + d * 8) = narrow<BF>(out);
            }
            else
            {
                reinterpret_cast<F8*>(t.ws + slot * D)[d] = out;
            }
        }
    }
}

template <bool BF, int W, bool Direct, bool Aligned, int D, bool Masked>
__global__ __launch_bounds__(32 * W) void segments(Forward p, Buffers t)
{
    __shared__ WaveLds<D> shared[W];
    segments_impl<BF, W, Direct, Aligned, false, D, Masked>(p, t, shared);
}

template <bool BF, int W, bool Direct, int D>
__global__ __launch_bounds__(32 * W) void paged_segments(PagedForward p, PagedBuffers t)
{
    __shared__ WaveLds<D> shared[W];
    segments_impl<BF, W, Direct, false, true, D>(p.base, t.base, shared, &p, &t);
}

// Four rows per workgroup, one wave per row. Each lane reads one split's
// metadata, then broadcasts its rescale for the coalesced weighted-O fold.
template <bool BF, int D>
__global__ void merge(Forward p, Buffers t)
{
    const int64_t row = (int64_t)blockIdx.x * 4 + threadIdx.x / 32;
    const int64_t nrows = (int64_t)p.batch * p.heads * p.sq;
    if(row >= nrows)
        return;
    const int lane = threadIdx.x % 32;
    const float* in = t.ws + row * p.splits * D;
    const float* ms = t.ws + nrows * p.splits * D + row * p.splits * 2;
    const float m = lane < p.splits ? ms[lane * 2] : -INFINITY;
    const float l = lane < p.splits ? ms[lane * 2 + 1] : 0.0f;
    float top = m;
#pragma unroll
    for(int x = 16; x; x /= 2)
        top = fmaxf(top, __shfl_xor(top, x, 32));
    const float a = relative_weight(m, l, top);
    const float mass = a * l;
    float sum = mass;
#pragma unroll
    for(int x = 16; x; x /= 2)
        sum += __shfl_xor(sum, x, 32);
    const float inv = sum == 0.0f ? 0.0f : 1.0f / sum;
    const float aw = mass * inv;
    const int q = row % p.sq, h = (row / p.sq) % p.heads, b = row / p.sq / p.heads;
    if(!lane && t.stats)
        t.stats[p.stats.offset(b, h, q)] = lse(top, sum);
    using U4 = uint16_t __attribute__((ext_vector_type(4)));
#pragma unroll
    for(int chunk = 0; chunk < (D + 127) / 128; ++chunk)
    {
        const int col = chunk * 32 + lane;
        float4 out{};
        for(int s = 0; s < p.splits; ++s)
        {
            const float w = __shfl(aw, s, 32);
            if(col < D / 4)
            {
                const auto u = reinterpret_cast<const float4*>(in + s * D)[col];
                out.x = fmaf(w, u.x, out.x);
                out.y = fmaf(w, u.y, out.y);
                out.z = fmaf(w, u.z, out.z);
                out.w = fmaf(w, u.w, out.w);
            }
        }
        if(col < D / 4)
        {
            const F8 a8{out.x, out.y, out.z, out.w, 0.0f, 0.0f, 0.0f, 0.0f};
            const U8 r8 = narrow<BF>(a8);
            *reinterpret_cast<U4*>(t.o + p.o.offset(b, h, q) + col * 4)
                = __builtin_shufflevector(r8, r8, 0, 1, 2, 3);
        }
    }
}

template <bool BF, int D, bool Aligned, bool Masked>
hipError_t launch(Forward p, Buffers t, hipStream_t stream)
{
    constexpr int W = 4;
    const dim3 grid((p.heads / p.kvHeads * p.sq + R - 1) / R, p.batch * p.kvHeads, p.splits);
    if(p.splits == 1)
    {
        segments<BF, W, true, Aligned, D, Masked><<<grid, 32 * W, 0, stream>>>(p, t);
        return hipGetLastError();
    }
    segments<BF, W, false, Aligned, D, Masked><<<grid, 32 * W, 0, stream>>>(p, t);
    if(auto status = hipGetLastError(); status != hipSuccess)
        return status;
    const int64_t nrows = (int64_t)p.batch * p.heads * p.sq;
    merge<BF, D><<<(nrows + 3) / 4, 128, 0, stream>>>(p, t);
    return hipGetLastError();
}

template <bool BF, int D>
hipError_t launch_dense(Forward p, Buffers t, hipStream_t stream)
{
    if(p.left >= 0 || p.right >= 0)
        return launch<BF, D, false, true>(p, t, stream);
    if(p.sk % N == 0)
        return launch<BF, D, true, false>(p, t, stream);
    return launch<BF, D, false, false>(p, t, stream);
}

template <bool BF, int D>
hipError_t launch_paged(const PagedForward& shape, const PagedBuffers& buffers, hipStream_t stream)
{
    constexpr int W = 4;
    const Forward& p = shape.base;
    const dim3 grid((p.heads / p.kvHeads * p.sq + R - 1) / R, p.batch * p.kvHeads, p.splits);
    if(p.splits == 1)
    {
        paged_segments<BF, W, true, D><<<grid, 32 * W, 0, stream>>>(shape, buffers);
        return hipGetLastError();
    }
    paged_segments<BF, W, false, D><<<grid, 32 * W, 0, stream>>>(shape, buffers);
    if(auto status = hipGetLastError(); status != hipSuccess)
        return status;
    const int64_t nrows = (int64_t)p.batch * p.heads * p.sq;
    merge<BF, D><<<(nrows + 3) / 4, 128, 0, stream>>>(p, buffers.base);
    return hipGetLastError();
}

hipError_t resolveKernelPtr(const void* kernel)
{
    hipFuncAttributes attributes{};
    return hipFuncGetAttributes(&attributes, kernel);
}

template <bool BF, int D, bool Aligned, bool Masked>
hipError_t resolve_dense_variant(const Forward& p)
{
    constexpr int W = 4;
    if(p.splits == 1)
    {
        return resolveKernelPtr(
            reinterpret_cast<const void*>(segments<BF, W, true, Aligned, D, Masked>));
    }
    if(auto status = resolveKernelPtr(
           reinterpret_cast<const void*>(segments<BF, W, false, Aligned, D, Masked>));
       status != hipSuccess)
    {
        return status;
    }
    return resolveKernelPtr(reinterpret_cast<const void*>(merge<BF, D>));
}

template <bool BF, int D>
hipError_t resolve_dense(const Forward& p)
{
    if(p.left >= 0 || p.right >= 0)
        return resolve_dense_variant<BF, D, false, true>(p);
    if(p.sk % N == 0)
        return resolve_dense_variant<BF, D, true, false>(p);
    return resolve_dense_variant<BF, D, false, false>(p);
}

template <bool BF, int D>
hipError_t resolve_paged(const Forward& p)
{
    constexpr int W = 4;
    if(p.splits == 1)
    {
        return resolveKernelPtr(reinterpret_cast<const void*>(paged_segments<BF, W, true, D>));
    }
    if(auto status
       = resolveKernelPtr(reinterpret_cast<const void*>(paged_segments<BF, W, false, D>));
       status != hipSuccess)
    {
        return status;
    }
    return resolveKernelPtr(reinterpret_cast<const void*>(merge<BF, D>));
}
} // namespace

hipError_t resolveKernels(bool bf16, bool paged, const Forward& shape)
{
    switch(shape.dim)
    {
    case 64:
        if(paged)
        {
            return bf16 ? resolve_paged<true, 64>(shape) : resolve_paged<false, 64>(shape);
        }
        return bf16 ? resolve_dense<true, 64>(shape) : resolve_dense<false, 64>(shape);
    case HEAD_DIM:
        if(paged)
        {
            return bf16 ? resolve_paged<true, HEAD_DIM>(shape)
                        : resolve_paged<false, HEAD_DIM>(shape);
        }
        return bf16 ? resolve_dense<true, HEAD_DIM>(shape) : resolve_dense<false, HEAD_DIM>(shape);
    case 256:
        if(paged)
        {
            return bf16 ? resolve_paged<true, 256>(shape) : resolve_paged<false, 256>(shape);
        }
        return bf16 ? resolve_dense<true, 256>(shape) : resolve_dense<false, 256>(shape);
    default:
        return hipErrorInvalidValue;
    }
}

hipError_t
    launchForward(bool bf16, const Forward& shape, const Buffers& buffers, hipStream_t stream)
{
    switch(shape.dim)
    {
    case 64:
        return bf16 ? launch_dense<true, 64>(shape, buffers, stream)
                    : launch_dense<false, 64>(shape, buffers, stream);
    case HEAD_DIM:
        return bf16 ? launch_dense<true, HEAD_DIM>(shape, buffers, stream)
                    : launch_dense<false, HEAD_DIM>(shape, buffers, stream);
    case 256:
        return bf16 ? launch_dense<true, 256>(shape, buffers, stream)
                    : launch_dense<false, 256>(shape, buffers, stream);
    default:
        return hipErrorInvalidValue;
    }
}

hipError_t launchPagedForward(bool bf16,
                              const PagedForward& shape,
                              const PagedBuffers& buffers,
                              hipStream_t stream)
{
    switch(shape.base.dim)
    {
    case 64:
        return bf16 ? launch_paged<true, 64>(shape, buffers, stream)
                    : launch_paged<false, 64>(shape, buffers, stream);
    case HEAD_DIM:
        return bf16 ? launch_paged<true, HEAD_DIM>(shape, buffers, stream)
                    : launch_paged<false, HEAD_DIM>(shape, buffers, stream);
    case 256:
        return bf16 ? launch_paged<true, 256>(shape, buffers, stream)
                    : launch_paged<false, 256>(shape, buffers, stream);
    default:
        return hipErrorInvalidValue;
    }
}
} // namespace hip_kernel_provider::gfx1250_sdpa_engine::splitkv
