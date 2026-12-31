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
*/

/**
 * @file cpu.hpp
 * @brief HOST driver for reductions over chosen axes of N-dimensional tensors.
 *
 * Walks a sample's rows once, accumulating stored values into one double per slot. A sample is
 * folded on one thread, so results do not depend on the thread count.
 */

#ifndef RPP_DRIVER_ND_REDUCE_CPU_HPP
#define RPP_DRIVER_ND_REDUCE_CPU_HPP

#include <immintrin.h>

#include <algorithm>
#include <type_traits>

#include "driver/nd_reduce/ops.hpp"

namespace rpp {

// Eight stored values as floats, with no intensity shift.
template <typename T>
inline __m256 nd_load8(const T* p) {
    if constexpr (std::is_same_v<T, Rpp32f>) {
        return _mm256_loadu_ps(p);
    } else if constexpr (std::is_same_v<T, Rpp16f>) {
        return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
    } else {
        const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
        return _mm256_cvtepi32_ps(std::is_same_v<T, Rpp8s> ? _mm256_cvtepi8_epi32(bytes)
                                                           : _mm256_cvtepu8_epi32(bytes));
    }
}

inline void nd_add_pd(double* acc, __m256 v) {
    _mm256_storeu_pd(
        acc, _mm256_add_pd(_mm256_loadu_pd(acc), _mm256_cvtps_pd(_mm256_castps256_ps128(v))));
    _mm256_storeu_pd(acc + 4, _mm256_add_pd(_mm256_loadu_pd(acc + 4),
                                            _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1))));
}

// Adds every element of the sample at src to acc[slot], or its squared deviation from center[slot]
// when Deviation is true.
template <bool Deviation, typename T>
void nd_reduce_host(const T* src, const NdRows& w, const float* center, double* acc) {
    const int length = w.len[kNdAxes - 1], period = w.period;
    auto term = [](float x, float c) { return Deviation ? (x - c) * (x - c) : x; };
    auto term8 = [](__m256 x, __m256 c) {
        if constexpr (!Deviation) return x;
        const __m256 d = _mm256_sub_ps(x, c);
        return _mm256_mul_ps(d, d);
    };
    for (int r = 0; r < w.rows(); r++) {
        const T* p = src + w.origin + w.offset(r, w.srcStride);
        const std::size_t slot = w.offset(r, w.slotStride);
        double* out = acc + slot;
        const float* mid = Deviation ? center + slot : nullptr;
        int x = 0;
        if (period <= kNdMaxPeriod && length >= 8 * period) {
            // Register k holds lanes 8k..8k+7 of a block of 8 * period elements.
            const int block = 8 * period;
            alignas(32) float lane[8 * kNdMaxPeriod];
            __m256 mids[kNdMaxPeriod], sums[kNdMaxPeriod];
            for (int i = 0; i < block; i++) lane[i] = Deviation ? mid[i % period] : 0.0f;
            for (int k = 0; k < period; k++) mids[k] = _mm256_load_ps(lane + 8 * k);
            while (x + block <= length) {
                for (int k = 0; k < period; k++) sums[k] = _mm256_setzero_ps();
                // Flushed before the float sums of byte values stop being exact.
                const int end = std::min(length - block, x + 255 * block);
                for (; x <= end; x += block)
                    for (int k = 0; k < period; k++)
                        sums[k] = _mm256_add_ps(sums[k], term8(nd_load8(p + x + 8 * k), mids[k]));
                for (int k = 0; k < period; k++) _mm256_store_ps(lane + 8 * k, sums[k]);
                for (int i = 0; i < block; i++) out[i % period] += lane[i];
            }
        } else if (period == length) {
            for (; x + 8 <= length; x += 8) {
                const __m256 c = Deviation ? _mm256_loadu_ps(mid + x) : _mm256_setzero_ps();
                nd_add_pd(out + x, term8(nd_load8(p + x), c));
            }
        }
        for (; x < length; x++) {
            const int s = x % period;
            out[s] += term(static_cast<float>(p[x]), Deviation ? mid[s] : 0.0f);
        }
    }
}

}  // namespace rpp

#endif  // RPP_DRIVER_ND_REDUCE_CPU_HPP
