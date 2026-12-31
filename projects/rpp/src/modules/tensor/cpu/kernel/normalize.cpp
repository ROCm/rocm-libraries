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

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include <vector>

#include "driver/core/cpu/iteration.hpp"
#include "driver/nd_reduce/cpu.hpp"
#include "host_tensor_executors.hpp"

namespace {

// Integer outputs round to nearest and saturate; float outputs are stored unclamped.
template <typename D>
inline D store1(float v) {
    if constexpr (std::is_integral_v<D>)
        v = std::nearbyintf(std::clamp(v, static_cast<float>(std::numeric_limits<D>::lowest()),
                                       static_cast<float>(std::numeric_limits<D>::max())));
    return static_cast<D>(v);
}

template <typename D>
inline void store8(D* p, __m256 v) {
    if constexpr (std::is_same_v<D, Rpp32f>) {
        _mm256_storeu_ps(p, v);
    } else if constexpr (std::is_same_v<D, Rpp16f>) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p),
                         _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
    } else {
        v = _mm256_min_ps(_mm256_max_ps(v, _mm256_set1_ps(std::numeric_limits<D>::lowest())),
                          _mm256_set1_ps(std::numeric_limits<D>::max()));
        const __m256i i = _mm256_cvtps_epi32(v);
        const __m128i words =
            _mm_packs_epi32(_mm256_castsi256_si128(i), _mm256_extracti128_si256(i, 1));
        const __m128i bytes = std::is_same_v<D, Rpp8s> ? _mm_packs_epi16(words, words)
                                                       : _mm_packus_epi16(words, words);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(p), bytes);
    }
}

// dst = (src - mean[slot]) * mul[slot] + shift over one row.
template <typename S, typename D>
void apply_row(const S* src, D* dst, std::ptrdiff_t dstStep, int length, int period,
               const float* mean, const float* mul, float shift) {
    const __m256 shift8 = _mm256_set1_ps(shift);
    auto apply8 = [&](int x, __m256 m, __m256 k) {
        store8(dst + x,
               _mm256_add_ps(_mm256_mul_ps(_mm256_sub_ps(rpp::nd_load8(src + x), m), k), shift8));
    };
    int x = 0;
    if (dstStep == 1 && period <= rpp::kNdMaxPeriod && length >= 8 * period) {
        const int block = 8 * period;
        alignas(32) float lane[8 * rpp::kNdMaxPeriod];
        __m256 means[rpp::kNdMaxPeriod], muls[rpp::kNdMaxPeriod];
        for (int i = 0; i < block; i++) lane[i] = mean[i % period];
        for (int k = 0; k < period; k++) means[k] = _mm256_load_ps(lane + 8 * k);
        for (int i = 0; i < block; i++) lane[i] = mul[i % period];
        for (int k = 0; k < period; k++) muls[k] = _mm256_load_ps(lane + 8 * k);
        for (; x + block <= length; x += block)
            for (int k = 0; k < period; k++) apply8(x + 8 * k, means[k], muls[k]);
    } else if (dstStep == 1 && period == length) {
        for (; x + 8 <= length; x += 8)
            apply8(x, _mm256_loadu_ps(mean + x), _mm256_loadu_ps(mul + x));
    }
    for (; x < length; x++) {
        const int s = x % period;
        dst[x * dstStep] = store1<D>((static_cast<float>(src[x]) - mean[s]) * mul[s] + shift);
    }
}

}  // namespace

template <typename S, typename D>
RppStatus normalize_host_tensor(S* srcPtr, RpptGenericDescPtr srcGenericDescPtr, D* dstPtr,
                                RpptGenericDescPtr dstGenericDescPtr, Rpp32u axisMask,
                                Rpp32f* meanTensor, Rpp32f* stdDevTensor, Rpp8u computeMeanStddev,
                                Rpp32f scale, Rpp32f shift, Rpp32u* roiTensor,
                                rpp::Handle& handle) {
    rpp::NdBatch<1> batch{};
    batch.src[0] = rpp::nd_desc(srcGenericDescPtr);
    batch.dst = rpp::nd_desc(dstGenericDescPtr);
    if (srcGenericDescPtr->layout != dstGenericDescPtr->layout)
        batch.dst = rpp::nd_packed_view(batch.dst);
    batch.roi[0] = roiTensor;

    const int n = batch.dst.n;
    std::vector<rpp::NdRows> rows(n);
    std::size_t slotStride = 0;
    for (int b = 0; b < n; b++) {
        rows[b] = rpp::nd_rows(batch.src[0], batch.dst, rpp::nd_window(batch, b), axisMask);
        slotStride = std::max(slotStride, static_cast<std::size_t>(rows[b].volume));
    }

    rpp::for_each_sample(handle, n, [&](int b) {
        const rpp::NdRows& w = rows[b];
        if (w.volume == 0 || w.rows() == 0 || w.len[rpp::kNdAxes - 1] == 0) return;
        const S* src = srcPtr + b * batch.src[0].nStride;
        D* dst = dstPtr + b * batch.dst.nStride;
        float* mean = meanTensor + b * slotStride;
        float* stdDev = stdDevTensor + b * slotStride;
        const double count = static_cast<double>(w.rows()) * w.len[rpp::kNdAxes - 1] / w.volume;

        std::vector<double> acc(w.volume);
        if (computeMeanStddev & 1) {
            rpp::nd_reduce_host<false>(src, w, nullptr, acc.data());
            for (int s = 0; s < w.volume; s++) mean[s] = static_cast<float>(acc[s] / count);
        }
        if (computeMeanStddev & 2) {
            std::fill(acc.begin(), acc.end(), 0.0);
            rpp::nd_reduce_host<true>(src, w, mean, acc.data());
            for (int s = 0; s < w.volume; s++)
                stdDev[s] = static_cast<float>(std::sqrt(acc[s] / count));
        }

        std::vector<float> mul(w.volume);
        for (int s = 0; s < w.volume; s++) mul[s] = stdDev[s] != 0.0f ? scale / stdDev[s] : 0.0f;
        const Rpp32u intraThreads = get_intra_image_threads(handle, n, w.rows());
        rpp::for_each_row(w.rows(), intraThreads, [&](int r) {
            const std::size_t slot = w.offset(r, w.slotStride);
            apply_row(src + w.origin + w.offset(r, w.srcStride), dst + w.offset(r, w.dstStride),
                      static_cast<std::ptrdiff_t>(w.dstStride[rpp::kNdAxes - 1]),
                      w.len[rpp::kNdAxes - 1], w.period, mean + slot, mul.data() + slot, shift);
        });
    });
    return RPP_SUCCESS;
}

#define RPP_INSTANTIATE_NORMALIZE(S, D)                                                            \
    template RppStatus normalize_host_tensor<S, D>(S*, RpptGenericDescPtr, D*, RpptGenericDescPtr, \
                                                   Rpp32u, Rpp32f*, Rpp32f*, Rpp8u, Rpp32f,        \
                                                   Rpp32f, Rpp32u*, rpp::Handle&);
RPP_INSTANTIATE_NORMALIZE(Rpp8u, Rpp8u)
RPP_INSTANTIATE_NORMALIZE(Rpp16f, Rpp16f)
RPP_INSTANTIATE_NORMALIZE(Rpp32f, Rpp32f)
RPP_INSTANTIATE_NORMALIZE(Rpp8s, Rpp8s)
RPP_INSTANTIATE_NORMALIZE(Rpp8u, Rpp32f)
RPP_INSTANTIATE_NORMALIZE(Rpp8s, Rpp32f)
