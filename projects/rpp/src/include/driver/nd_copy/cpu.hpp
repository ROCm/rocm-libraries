/*
MIT License

Copyright (c) 2019 - 2026 Advanced Micro Devices, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

/**
 * @file cpu.hpp
 * @brief HOST driver for moving and filling boxes of N-dimensional tensors.
 *
 * Copies along the destination's innermost axis, a whole run at a time where the source is
 * contiguous too. A transposing piece is instead walked in square tiles over the innermost
 * destination axis and the axis the source stores contiguously.
 */

#ifndef RPP_DRIVER_ND_COPY_CPU_HPP
#define RPP_DRIVER_ND_COPY_CPU_HPP

#include <immintrin.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "driver/core/cpu/iteration.hpp"
#include "driver/nd_copy/ops.hpp"

namespace rpp {

// Side of a tile of the transposing path.
template <typename E>
inline constexpr int kNdTile = sizeof(E) == 4 ? 8 : 16;

// dst[j * dstStride + i] = src[i * srcStride + j] for a full tile of 4-byte elements.
inline void nd_transpose8x8(const std::uint32_t* src, std::size_t srcStride, std::uint32_t* dst,
                            std::size_t dstStride) {
    __m256 r[8], t[8];
    for (int i = 0; i < 8; i++)
        r[i] = _mm256_loadu_ps(reinterpret_cast<const float*>(src + i * srcStride));
    for (int i = 0; i < 4; i++) {
        t[2 * i] = _mm256_unpacklo_ps(r[2 * i], r[2 * i + 1]);
        t[2 * i + 1] = _mm256_unpackhi_ps(r[2 * i], r[2 * i + 1]);
    }
    for (int i = 0; i < 2; i++) {
        r[4 * i] = _mm256_shuffle_ps(t[4 * i], t[4 * i + 2], 0x44);
        r[4 * i + 1] = _mm256_shuffle_ps(t[4 * i], t[4 * i + 2], 0xEE);
        r[4 * i + 2] = _mm256_shuffle_ps(t[4 * i + 1], t[4 * i + 3], 0x44);
        r[4 * i + 3] = _mm256_shuffle_ps(t[4 * i + 1], t[4 * i + 3], 0xEE);
    }
    for (int i = 0; i < 4; i++) {
        t[i] = _mm256_permute2f128_ps(r[i], r[i + 4], 0x20);
        t[i + 4] = _mm256_permute2f128_ps(r[i], r[i + 4], 0x31);
    }
    for (int i = 0; i < 8; i++)
        _mm256_storeu_ps(reinterpret_cast<float*>(dst + i * dstStride), t[i]);
}

// The outer axis along which a transposing piece's source is contiguous, or -1.
inline int nd_transposed_axis(const NdPiece& p) {
    if (p.step[kNdAxes - 1] == 1 || p.len[kNdAxes - 1] <= 1) return -1;
    for (int a = 0; a < kNdAxes - 1; a++)
        if (p.step[a] == 1 && p.len[a] > 1) return a;
    return -1;
}

// Copies a transposing piece tile by tile. t is its contiguous source axis.
template <typename E, int N>
void nd_copy_tiled(const E* src, E* dst, const NdCopyWindow<N>& w, const NdPiece& p, int t,
                   Rpp32u intraThreads) {
    constexpr int in = kNdAxes - 1, B = kNdTile<E>;
    int other[2], m = 0;
    for (int a = 0; a < in; a++)
        if (a != t) other[m++] = a;
    const int a0 = other[0], a1 = other[1];
    const int tiles = (p.len[t] + B - 1) / B;
    E* base = dst;
    for (int a = 0; a < kNdAxes; a++) base += p.at[a] * w.dstStride[a];

    for_each_row(p.len[a0] * p.len[a1] * tiles, intraThreads, [&](int r) {
        const int tile = r % tiles, c1 = r / tiles % p.len[a1], c0 = r / tiles / p.len[a1];
        const int i0 = tile * B, ni = std::min(B, p.len[t] - i0);
        const E* s = src + p.origin + c0 * p.step[a0] + c1 * p.step[a1] + i0;
        E* d = base + c0 * w.dstStride[a0] + c1 * w.dstStride[a1] + i0 * w.dstStride[t];
        for (int j0 = 0; j0 < p.len[in]; j0 += B) {
            const int nj = std::min(B, p.len[in] - j0);
            const E* sb = s + j0 * p.step[in];
            E* db = d + j0;
            if constexpr (sizeof(E) == 4) {
                if (ni == B && nj == B) {
                    nd_transpose8x8(sb, p.step[in], db, w.dstStride[t]);
                    continue;
                }
            }
            for (int i = 0; i < ni; i++)
                for (int j = 0; j < nj; j++) db[i * w.dstStride[t] + j] = sb[j * p.step[in] + i];
        }
    });
}

template <typename E, int N>
void nd_copy_rows(const E* const (&src)[N], E* dst, const NdCopyWindow<N>& w, E fill,
                  Rpp32u intraThreads) {
    constexpr int in = kNdAxes - 1;
    for_each_row(w.rows(), intraThreads, [&](int r) {
        const int c[in] = {r / (w.len[1] * w.len[2]), r / w.len[2] % w.len[1], r % w.len[2]};
        E* out = dst;
        for (int a = 0; a < in; a++) out += c[a] * w.dstStride[a];
        bool hit[N];
        for (int i = 0; i < N; i++) {
            const NdPiece& p = w.piece[i];
            hit[i] = p.len[in] > 0;
            for (int a = 0; a < in; a++)
                hit[i] = hit[i] && c[a] >= p.at[a] && c[a] < p.at[a] + p.len[a];
        }
        if constexpr (N == 1) {
            if (w.fill) {
                const int from = hit[0] ? w.piece[0].at[in] : w.len[in];
                const int to = hit[0] ? from + w.piece[0].len[in] : w.len[in];
                std::fill(out, out + from, fill);
                std::fill(out + to, out + w.len[in], fill);
            }
        }
        for (int i = 0; i < N; i++) {
            if (!hit[i]) continue;
            const NdPiece& p = w.piece[i];
            const E* s = src[i] + p.origin;
            for (int a = 0; a < in; a++) s += (c[a] - p.at[a]) * p.step[a];
            E* d = out + p.at[in];
            const std::size_t step = p.step[in];
            if (step == 1)
                std::memcpy(d, s, p.len[in] * sizeof(E));
            else
                for (int x = 0; x < p.len[in]; x++) d[x] = s[x * step];
        }
    });
}

// Runs every sample's window on elements of type E. src[i] and dst are the tensors' first elements,
// sample strides apart. fill is read only when a window fills.
template <typename E, int N>
RppStatus nd_copy_host_elements(const E* const (&src)[N], const std::size_t (&srcStride)[N], E* dst,
                                std::size_t dstStride, const NdCopyWindow<N>* windows, int n,
                                const E* fill, Handle& handle) {
    for_each_sample(handle, n, [&](int b) {
        NdCopyWindow<N> w = windows[b];
        nd_copy_fold(w);
        if (w.len[kNdAxes - 1] == 0) return;
        const E* in[N];
        for (int i = 0; i < N; i++) in[i] = src[i] + b * srcStride[i];
        E* out = dst + b * dstStride;
        const Rpp32u intraThreads = get_intra_image_threads(handle, n, w.rows());
        const int t = N == 1 && !w.fill ? nd_transposed_axis(w.piece[0]) : -1;
        if (t >= 0)
            nd_copy_tiled(in[0], out, w, w.piece[0], t,
                          get_intra_image_threads(handle, n, w.len[t]));
        else
            nd_copy_rows(in, out, w, w.fill ? *fill : E{}, intraThreads);
    });
    return RPP_SUCCESS;
}

// Runs the windows of a batch on tensors of T, moving the elements' bits unchanged. windows holds
// one per sample, src[i] belongs to piece i, and fill is read only when a window fills.
template <typename T, int N>
RppStatus nd_copy_host(const T* const (&src)[N], const NdDesc (&srcDesc)[N], T* dst,
                       const NdDesc& dstDesc, const NdCopyWindow<N>* windows, const T* fill,
                       Handle& handle) {
    using E = std::conditional_t<sizeof(T) == 1, std::uint8_t,
                                 std::conditional_t<sizeof(T) == 2, std::uint16_t, std::uint32_t>>;
    static_assert(sizeof(T) == sizeof(E), "unsupported element size");
    const E* in[N];
    std::size_t stride[N];
    for (int i = 0; i < N; i++) {
        in[i] = reinterpret_cast<const E*>(src[i]);
        stride[i] = srcDesc[i].nStride;
    }
    return nd_copy_host_elements(in, stride, reinterpret_cast<E*>(dst), dstDesc.nStride, windows,
                                 dstDesc.n, reinterpret_cast<const E*>(fill), handle);
}

}  // namespace rpp

#endif  // RPP_DRIVER_ND_COPY_CPU_HPP
