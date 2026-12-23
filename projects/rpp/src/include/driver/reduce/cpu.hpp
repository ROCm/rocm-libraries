/*
MIT License

Copyright (c) 2026 Advanced Micro Devices, Inc.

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
 * @brief HOST driver for per-image statistical reductions.
 *
 * Accumulates channel values across bands of ROI rows and merges partial results in a fixed
 * order. Selected operations can accumulate byte data directly.
 */

#ifndef RPP_DRIVER_REDUCE_CPU_HPP
#define RPP_DRIVER_REDUCE_CPU_HPP

#include <array>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "driver/core/cpu/iteration.hpp"
#include "driver/core/cpu/pixel_io.hpp"
#include "driver/core/cpu/vector_math.hpp"
#include "driver/reduce/ops.hpp"

namespace rpp {

/**
 * @brief Default tuning of the HOST reduce driver (reduce_host). Override it by specializing
 * HostReduceSchedule.
 *
 * Settings:
 * - kBandRows: rows folded into one partial.
 * - kByteRows: fold raw bytes instead of floats.
 */
struct HostReduceDefaultSchedule {
    /**
     * @brief Rows folded into one partial. Bands are fixed, so the result does not depend on the
     * thread count.
     */
    static constexpr int kBandRows = 16;
    /**
     * @brief Fold raw bytes, 32 per step, instead of widening to float.
     * @note Only for U8/I8 (the specialization must leave it false for other types), and only for
     * ops with one term whose fold is their combine (sum, min, max). Results are exact.
     */
    static constexpr bool kByteRows = false;
};

/**
 * @brief Schedule reduce_host uses for op Op on element type T.
 *
 * To override, specialize in the operator's kernel file, derive from HostReduceDefaultSchedule and
 * redeclare only what changes: kBandRows or kByteRows (typically sizeof(T) == 1).
 *
 * @tparam Op The reduce op.
 * @tparam T  Element type of the tensor.
 */
template <typename Op, typename T>
struct HostReduceSchedule : HostReduceDefaultSchedule {};

// Byte-path accumulators for stored U8/I8 values. Min and max keep 32 byte lanes; sums keep four
// 64-bit lanes of byte SADs, with I8 biased into U8 and the bias taken off at the end.
template <typename T, ReduceCombine K>
struct HostByteOps {
    static constexpr bool kSigned = std::is_same_v<T, Rpp8s>;
    static __m256i identity() {
        if constexpr (K == ReduceCombine::Sum) return _mm256_setzero_si256();
        if constexpr (K == ReduceCombine::Min) return _mm256_set1_epi8(kSigned ? 127 : -1);
        return _mm256_set1_epi8(kSigned ? -128 : 0);
    }
    static __m256i bias(__m256i x) {
        return kSigned ? _mm256_xor_si256(x, _mm256_set1_epi8(-128)) : x;
    }
    static __m256i combine(__m256i a, __m256i x) {
        if constexpr (K == ReduceCombine::Sum)
            return _mm256_add_epi64(a, _mm256_sad_epu8(bias(x), _mm256_setzero_si256()));
        if constexpr (K == ReduceCombine::Min)
            return kSigned ? _mm256_min_epi8(a, x) : _mm256_min_epu8(a, x);
        return kSigned ? _mm256_max_epi8(a, x) : _mm256_max_epu8(a, x);
    }
    // The merged value of lanes a, from bytes count bytes summed.
    static double value(__m256i a, std::int64_t count) {
        if constexpr (K == ReduceCombine::Sum) {
            alignas(32) std::int64_t l[4];
            _mm256_store_si256(reinterpret_cast<__m256i*>(l), a);
            return static_cast<double>(l[0] + l[1] + l[2] + l[3] - (kSigned ? 128 * count : 0));
        } else {
            a = combine(a, _mm256_permute2x128_si256(a, a, 1));
            a = combine(a, _mm256_srli_si256(a, 8));
            a = combine(a, _mm256_srli_si256(a, 4));
            a = combine(a, _mm256_srli_si256(a, 2));
            a = combine(a, _mm256_srli_si256(a, 1));
            return static_cast<T>(_mm256_cvtsi256_si32(a));
        }
    }
    // Lanes a and b merged into one set of lanes.
    static __m256i merge(__m256i a, __m256i b) {
        return K == ReduceCombine::Sum ? _mm256_add_epi64(a, b) : combine(a, b);
    }
};

// Byte-path PKD3: 96 bytes are three registers in which every byte position holds the same
// channel, (32 * k + i) % 3, so no step deinterleaves. Min and max fold position-wise and split the
// channels at the end. Sums widen each register to 16-bit lanes in place and add them
// position-wise; every 128 steps, before a signed 16-bit lane can overflow, a multiply-add with 0/1
// weights moves each channel's lanes into its 32-bit sums.
template <typename T, ReduceCombine K>
struct HostBytePkd3 {
    using B = HostByteOps<T, K>;
    static constexpr bool kSum = K == ReduceCombine::Sum;
    __m256i v[6];    // min/max: v[0..2] by position; sums: 16-bit lanes, [register][lo, hi]
    __m256i sum[3];  // sums: 32-bit lanes per channel
    __m256i weight[6][3];
    int steps = 0;
    std::int64_t count = 0;  // bytes of each channel summed

    HostBytePkd3() {
        for (__m256i& a : v) a = kSum ? _mm256_setzero_si256() : B::identity();
        if constexpr (kSum) {
            for (__m256i& a : sum) a = _mm256_setzero_si256();
            // Lane j of the lo (hi) half widened from 128-bit half h holds byte 16h + j (+ 8).
            for (int k = 0; k < 3; k++)
                for (int hi = 0; hi < 2; hi++)
                    for (int c = 0; c < 3; c++) {
                        alignas(32) Rpp16s w[16];
                        for (int h = 0; h < 2; h++)
                            for (int j = 0; j < 8; j++)
                                w[8 * h + j] = (32 * k + 16 * h + 8 * hi + j) % 3 == c;
                        weight[2 * k + hi][c] =
                            _mm256_load_si256(reinterpret_cast<const __m256i*>(w));
                    }
        }
    }
    void flush() {
        for (int r = 0; r < 6; r++) {
            for (int c = 0; c < 3; c++)
                sum[c] = _mm256_add_epi32(sum[c], _mm256_madd_epi16(v[r], weight[r][c]));
            v[r] = _mm256_setzero_si256();
        }
        steps = 0;
    }
    void fold(const T* p) {
        for (int k = 0; k < 3; k++) {
            const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32 * k));
            if constexpr (kSum) {
                const __m256i b = B::bias(x);
                v[2 * k] =
                    _mm256_add_epi16(v[2 * k], _mm256_unpacklo_epi8(b, _mm256_setzero_si256()));
                v[2 * k + 1] =
                    _mm256_add_epi16(v[2 * k + 1], _mm256_unpackhi_epi8(b, _mm256_setzero_si256()));
            } else {
                v[k] = B::combine(v[k], x);
            }
        }
        count += 32;
        if (kSum && ++steps == 128) flush();
    }
    void values(double* out) {
        if constexpr (kSum) {
            flush();
            for (int c = 0; c < 3; c++) {
                alignas(32) Rpp32s l[8];
                _mm256_store_si256(reinterpret_cast<__m256i*>(l), sum[c]);
                std::int64_t t = 0;
                for (Rpp32s e : l) t += e;
                out[c] = static_cast<double>(t - (B::kSigned ? 128 * count : 0));
            }
        } else {
            alignas(32) T l[96];
            for (int k = 0; k < 3; k++)
                _mm256_store_si256(reinterpret_cast<__m256i*>(l + 32 * k), v[k]);
            for (int c = 0; c < 3; c++) out[c] = reduce_identity<K>();
            for (int i = 0; i < 96; i++)
                out[i % 3] = reduce_combine<K>(out[i % 3], static_cast<double>(l[i]));
        }
    }
};

// reduce_band_host on raw bytes, for schedules with kByteRows.
template <typename T, int C, typename Op>
void reduce_band_bytes(const Op& op, T* s, std::ptrdiff_t hStride, std::ptrdiff_t cStride,
                       bool pkd3, int width, int rows, double* out) {
    static_assert(sizeof(T) == 1 && Op::kTerms == 1, "byte rows are for one-term U8/I8 ops");
    constexpr ReduceCombine kC = Op::kCombine;
    using B = HostByteOps<T, kC>;
    float tail[C];
    for (float& t : tail) t = reduce_identity<kC>();

    if (C == 3 && pkd3) {
        HostBytePkd3<T, kC> lanes;
        for (int y = 0; y < rows; y++) {
            T* row = s + y * hStride;
            int x = 0;
            for (; 3 * x + 96 <= 3 * width; x += 32) lanes.fold(row + 3 * x);
            for (; x < width; x++)
                for (int c = 0; c < C; c++)
                    op.fold(&tail[c], static_cast<float>(row[3 * x + c]), c);
        }
        lanes.values(out);
    } else {
        // The planes stream side by side, and U independent accumulators per plane keep
        // consecutive steps from waiting on each other.
        constexpr int U = C == 1 ? 4 : 2;
        __m256i lanes[C][U];
        for (auto& l : lanes)
            for (__m256i& a : l) a = B::identity();
        auto load = [](T* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); };
        const int aligned = width & ~31;
        for (int y = 0; y < rows; y++) {
            T* row = s + y * hStride;
            int x = 0;
            for (; x + 32 * U <= width; x += 32 * U)
                for (int u = 0; u < U; u++)
                    for (int c = 0; c < C; c++)
                        lanes[c][u] = B::combine(lanes[c][u], load(row + c * cStride + x + 32 * u));
            for (; x < aligned; x += 32)
                for (int c = 0; c < C; c++)
                    lanes[c][0] = B::combine(lanes[c][0], load(row + c * cStride + x));
            for (; x < width; x++)
                for (int c = 0; c < C; c++)
                    op.fold(&tail[c], static_cast<float>(row[c * cStride + x]), c);
        }
        for (int c = 0; c < C; c++) {
            for (int u = 1; u < U; u++) lanes[c][0] = B::merge(lanes[c][0], lanes[c][u]);
            out[c] = B::value(lanes[c][0], static_cast<std::int64_t>(aligned) * rows);
        }
    }
    for (int c = 0; c < C; c++) out[c] = reduce_combine<kC>(out[c], static_cast<double>(tail[c]));
}

// Folds rows rows of C channels from s into out[c * kTerms + k]. Vector steps fold into float
// lanes and the tails into float scalars; both merge in double at the end.
template <typename T, int C, typename Op>
void reduce_band_host(const Op& op, T* s, std::ptrdiff_t hStride, std::ptrdiff_t cStride, bool pkd3,
                      int width, int rows, double* out) {
    using IO = HostPixelIO<T>;
    constexpr int K = Op::kTerms;
    constexpr ReduceCombine kC = Op::kCombine;
    // HostPixelIO loads I8 shifted into the U8 range; ops fold stored values.
    constexpr float kOffset = PixelTraits<T>::kOffset;
    auto stored = [&](__m256 v) {
        if constexpr (kOffset != 0.0f) v = _mm256_sub_ps(v, _mm256_set1_ps(kOffset));
        return vfloat8{v};
    };

    vfloat8 lanes[C][K];
    float tail[C][K];
    for (int c = 0; c < C; c++)
        for (int k = 0; k < K; k++) {
            lanes[c][k] = vfloat8{_mm256_set1_ps(reduce_identity<kC>())};
            tail[c][k] = reduce_identity<kC>();
        }

    for (int y = 0; y < rows; y++) {
        T* row = s + y * hStride;
        if (C == 3 && pkd3) {
            constexpr int kRegs = IO::kStep3 / 24;  // registers per channel in one step
            int x = 0;
            for (; 3 * x + IO::kStep3 + IO::kOverread3 <= 3 * width; x += IO::kStep3 / 3) {
                __m256 p[3 * kRegs];
                IO::load_pkd3(row + 3 * x, p);
                for (int c = 0; c < C; c++)
                    for (int r = 0; r < kRegs; r++) op.fold(lanes[c], stored(p[c * kRegs + r]), c);
            }
            for (; x < width; x++)
                for (int c = 0; c < C; c++) op.fold(tail[c], static_cast<float>(row[3 * x + c]), c);
        } else {
            // The planes stream side by side.
            constexpr int kRegs = IO::kStep / 8;
            int x = 0;
            for (; x + IO::kStep <= width; x += IO::kStep)
                for (int c = 0; c < C; c++) {
                    __m256 p[kRegs];
                    IO::load(row + c * cStride + x, p);
                    for (int r = 0; r < kRegs; r++) op.fold(lanes[c], stored(p[r]), c);
                }
            for (; x < width; x++)
                for (int c = 0; c < C; c++)
                    op.fold(tail[c], static_cast<float>(row[c * cStride + x]), c);
        }
    }

    for (int c = 0; c < C; c++)
        for (int k = 0; k < K; k++) {
            alignas(32) float l[8];
            _mm256_store_ps(l, lanes[c][k].v);
            double v = tail[c][k];
            for (float f : l) v = reduce_combine<kC>(v, static_cast<double>(f));
            out[c * K + k] = v;
        }
}

template <int C, typename T, typename Out, typename MakeOp>
RppStatus reduce_host_channels(T* src, RpptDescPtr srcDesc, Out* dst, RpptROIPtr roiTensor,
                               RpptRoiType roiType, Handle& handle, const MakeOp& makeOp) {
    using Op = decltype(makeOp(0));
    using Schedule = HostReduceSchedule<Op, T>;
    constexpr int CK = C * Op::kTerms;
    constexpr ReduceCombine kC = Op::kCombine;
    const bool pkd3 = C == 3 && srcDesc->layout == RpptLayout::NHWC;
    const std::ptrdiff_t hStride = srcDesc->strides.hStride, cStride = srcDesc->strides.cStride;

    return for_each_image(
        handle, srcDesc, srcDesc, roiTensor, roiType,
        [&](int b, const RpptROI& roi, Rpp32u intraThreads) {
            const Op op = makeOp(b);
            const int width = roi.xywhROI.roiWidth, height = roi.xywhROI.roiHeight;
            T* image = src + b * srcDesc->strides.nStride + roi.xywhROI.xy.y * hStride +
                       roi.xywhROI.xy.x * (pkd3 ? 3 : 1);
            const int bands = (height + Schedule::kBandRows - 1) / Schedule::kBandRows;
            std::vector<std::array<double, CK>> partials(bands);
            for_each_row(bands, intraThreads, [&](int i) {
                const int y = i * Schedule::kBandRows;
                const int rows = std::min(Schedule::kBandRows, height - y);
                if constexpr (Schedule::kByteRows)
                    reduce_band_bytes<T, C>(op, image + y * hStride, hStride, cStride, pkd3, width,
                                            rows, partials[i].data());
                else
                    reduce_band_host<T, C>(op, image + y * hStride, hStride, cStride, pkd3, width,
                                           rows, partials[i].data());
            });
            // Bands merge in order.
            double acc[CK];
            for (double& a : acc) a = reduce_identity<kC>();
            for (const auto& p : partials)
                for (int j = 0; j < CK; j++) acc[j] = reduce_combine<kC>(acc[j], p[j]);
            op.template finish<C>(acc, static_cast<double>(width) * height,
                                  dst + b * reduce_results_per_image(C));
        });
}

// Reduces each image b's ROI with makeOp(b) and writes its results to dst + b * (c == 3 ? 4 : 1).
template <typename T, typename Out, typename MakeOp>
RppStatus reduce_host(T* src, RpptDescPtr srcDesc, Out* dst, RpptROIPtr roiTensor,
                      RpptRoiType roiType, Handle& handle, const MakeOp& makeOp) {
    if (srcDesc->c == 3)
        return reduce_host_channels<3>(src, srcDesc, dst, roiTensor, roiType, handle, makeOp);
    return reduce_host_channels<1>(src, srcDesc, dst, roiTensor, roiType, handle, makeOp);
}

}  // namespace rpp

#endif  // RPP_DRIVER_REDUCE_CPU_HPP
