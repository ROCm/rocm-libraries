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
 * @brief HOST driver for element-wise operations on N-dimensional tensors.
 *
 * Runs the op along the innermost axis of each sample's window, broadcasting either source. A short
 * innermost axis is first merged with the ones around it where memory is contiguous.
 */

#ifndef RPP_DRIVER_ND_POINTWISE_CPU_HPP
#define RPP_DRIVER_ND_POINTWISE_CPU_HPP

#include <immintrin.h>

#include <type_traits>

#include "driver/core/cpu/iteration.hpp"
#include "driver/core/pixel_traits.hpp"

namespace rpp {

// Optional vector path of an ND op. A specialization sets enabled = true and kStep, and declares
// load(const T*), splat(T), apply(const Op&, registers...) and store(D*, register) over kStep
// elements. The scalar op handles row tails, so both must agree.
template <typename Op>
struct HostNdVec {
    static constexpr bool enabled = false;
};

// load, splat and store for a path that keeps T in its own width.
template <typename T>
struct HostNdRegs {
    static constexpr bool enabled = true;
    static constexpr int kStep = 32 / sizeof(T);
    static auto load(const T* p) {
        if constexpr (std::is_same_v<T, Rpp32f>)
            return _mm256_loadu_ps(p);
        else
            return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    }
    static auto splat(T v) {
        if constexpr (std::is_same_v<T, Rpp32f>)
            return _mm256_set1_ps(v);
        else if constexpr (sizeof(T) == 1)
            return _mm256_set1_epi8(static_cast<char>(v));
        else if constexpr (sizeof(T) == 2)
            return _mm256_set1_epi16(static_cast<short>(v));
        else
            return _mm256_set1_epi32(static_cast<int>(v));
    }
    static void store(Rpp32f* p, __m256 v) {
        _mm256_storeu_ps(p, v);
    }
    static void store(T* p, __m256i v) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), v);
    }
};

// One row of length elements. step[i] is 1, or 0 where source i repeats its single element. The op,
// pointers and steps are taken by value so the loops keep them in registers.
template <typename T, typename D, typename Op>
void nd_host_row(Op op, Srcs<T, 1> src, D* dst, int length) {
    int x = 0;
    if constexpr (HostNdVec<Op>::enabled) {
        using Vec = HostNdVec<Op>;
        for (; x <= length - Vec::kStep; x += Vec::kStep)
            Vec::store(dst + x, Vec::apply(op, Vec::load(src.p[0] + x)));
    }
    for (; x < length; x++) dst[x] = op(src.p[0][x]);
}

template <typename T, typename D, typename Op>
void nd_host_row(Op op, Srcs<T, 2> src, int step0, int step1, D* dst, int length) {
    const T *a = src.p[0], *b = src.p[1];
    int x = 0;
    if constexpr (HostNdVec<Op>::enabled) {
        using Vec = HostNdVec<Op>;
        if (length >= Vec::kStep) {
            const auto first0 = Vec::splat(a[0]), first1 = Vec::splat(b[0]);
            for (; x <= length - Vec::kStep; x += Vec::kStep) {
                const auto va = step0 ? Vec::load(a + x) : first0;
                const auto vb = step1 ? Vec::load(b + x) : first1;
                Vec::store(dst + x, Vec::apply(op, va, vb));
            }
        }
    }
    if (step0 && step1)
        for (; x < length; x++) dst[x] = op(a[x], b[x]);
    else
        for (; x < length; x++) dst[x] = op(a[x * step0], b[x * step1]);
}

// dst = op(src) or op(src1, src2) over every sample's window. batch.roi must be readable on the
// host. Nothing is written when two sources cannot be broadcast together.
template <typename T, typename D, int N, typename Op>
RppStatus nd_pointwise_host(Srcs<T, N> src, NdBatch<N> batch, D* dst, bool broadcast,
                            Handle& handle, const Op& op) {
    if constexpr (N == 2) RPP_RETURN_IF_ERROR(nd_check_rois(batch, broadcast));
    nd_fold(batch);
    return for_each_nd_sample(
        handle, batch, [&](int b, const NdWindow<N>& w, Rpp32u intraThreads) {
            const int length = w.len[kNdAxes - 1];
            if (length == 0) return;
            D* dstSample = dst + b * batch.dst.nStride;
            for_each_row(w.rows(), intraThreads, [&](int r) {
                Srcs<T, N> row = src;
                for (int i = 0; i < N; i++) row.p[i] += b * batch.src[i].nStride + w.src_row(i, r);
                D* out = dstSample + w.dst_row(batch.dst, r);
                if constexpr (N == 1)
                    nd_host_row(op, row, out, length);
                else
                    nd_host_row(op, row, static_cast<int>(w.step[0][kNdAxes - 1]),
                                static_cast<int>(w.step[1][kNdAxes - 1]), out, length);
            });
        });
}

}  // namespace rpp

#endif  // RPP_DRIVER_ND_POINTWISE_CPU_HPP
