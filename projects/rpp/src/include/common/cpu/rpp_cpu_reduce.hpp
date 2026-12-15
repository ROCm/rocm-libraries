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

#ifndef RPP_CPU_REDUCE_HPP
#define RPP_CPU_REDUCE_HPP

#include <array>
#include <vector>

#include "rpp_cpu_pointwise.hpp"
#include "rpp_reduce_ops.hpp"

namespace rpp {

// Folds one ROI row of C channels into row[c * kTerms + k]. Vector steps fold into float lanes,
// which hold at most a row's share of elements, so 8-bit sums stay exact; the lanes and the scalar
// tail then merge in double.
template <typename T, int C, typename Op>
void reduce_row_host(const Op& op, T* s, std::ptrdiff_t cStride, bool pkd3, int width,
                     double* row) {
    using IO = HostPixelIO<T>;
    constexpr int K = Op::kTerms;
    constexpr ReduceCombine kC = Op::kCombine;
    // HostPixelIO loads I8 shifted into the U8 range; ops fold stored values.
    constexpr float kOffset = PixelTraits<T>::kOffset;
    // PKD3 loads read up to 5 elements past their step.
    constexpr int kSlack = 8;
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

    if (C == 3 && pkd3) {
        constexpr int kRegs = IO::kStep3 / 24;  // registers per channel in one step
        int x = 0;
        for (; 3 * x + IO::kStep3 + kSlack <= 3 * width; x += IO::kStep3 / 3) {
            __m256 p[3 * kRegs];
            IO::load_pkd3(s + 3 * x, p);
            for (int c = 0; c < C; c++)
                for (int r = 0; r < kRegs; r++) op.fold(lanes[c], stored(p[c * kRegs + r]), c);
        }
        for (; x < width; x++)
            for (int c = 0; c < C; c++) op.fold(tail[c], static_cast<float>(s[3 * x + c]), c);
    } else {
        constexpr int kRegs = IO::kStep / 8;
        for (int c = 0; c < C; c++) {
            T* plane = s + c * cStride;
            int x = 0;
            for (; x + IO::kStep <= width; x += IO::kStep) {
                __m256 p[kRegs];
                IO::load(plane + x, p);
                for (int r = 0; r < kRegs; r++) op.fold(lanes[c], stored(p[r]), c);
            }
            for (; x < width; x++) op.fold(tail[c], static_cast<float>(plane[x]), c);
        }
    }

    for (int c = 0; c < C; c++)
        for (int k = 0; k < K; k++) {
            alignas(32) float l[8];
            _mm256_store_ps(l, lanes[c][k].v);
            double v = tail[c][k];
            for (float f : l) v = reduce_combine<kC>(v, static_cast<double>(f));
            row[c * K + k] = v;
        }
}

template <int C, typename T, typename Out, typename MakeOp>
RppStatus reduce_host_channels(T* src, RpptDescPtr srcDesc, Out* dst, RpptROIPtr roiTensor,
                               RpptRoiType roiType, Handle& handle, const MakeOp& makeOp) {
    using Op = decltype(makeOp(0));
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
            // Rows merge in row order, so the result does not depend on the thread count.
            std::vector<std::array<double, CK>> rows(height);
            for_each_row(height, intraThreads, [&](int y) {
                reduce_row_host<T, C>(op, image + y * hStride, cStride, pkd3, width,
                                      rows[y].data());
            });
            double acc[CK];
            for (double& a : acc) a = reduce_identity<kC>();
            for (const auto& row : rows)
                for (int j = 0; j < CK; j++) acc[j] = reduce_combine<kC>(acc[j], row[j]);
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

#endif  // RPP_CPU_REDUCE_HPP
