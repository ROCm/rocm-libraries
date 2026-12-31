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

#include "tensor/op/histogram_equalize.hpp"

#include <vector>

#include "driver/pixelwise/cpu.hpp"
#include "driver/pointwise/cpu.hpp"
#include "host_tensor_executors.hpp"

namespace rpp {

template <>
struct HostByteLut<EqualizeGray> : std::true_type {};

}  // namespace rpp

RppStatus histogram_equalize_host_tensor(Rpp8u* srcPtr, RpptDescPtr srcDescPtr, Rpp8u* dstPtr,
                                         RpptDescPtr dstDescPtr, RpptROIPtr roiTensorPtrSrc,
                                         RpptRoiType roiType, rpp::Handle& handle) {
    const bool rgb = srcDescPtr->c == 3;
    const rpp::PlaneSteps step = rpp::plane_steps(srcDescPtr);
    std::vector<float> luts(static_cast<std::size_t>(dstDescPtr->n) * rpp::kHistogramBins);

    const RppStatus counted = rpp::for_each_image(
        handle, srcDescPtr, dstDescPtr, roiTensorPtrSrc, roiType,
        [&](int b, const RpptROI& roi, Rpp32u intraThreads) {
            const Rpp8u* image = srcPtr + b * srcDescPtr->strides.nStride +
                                 roi.xywhROI.xy.y * step.h + roi.xywhROI.xy.x * step.w;
            const int width = roi.xywhROI.roiWidth, height = roi.xywhROI.roiHeight;
            unsigned int hist[rpp::kHistogramBins] = {};
#pragma omp parallel for num_threads(intraThreads) if (intraThreads > 1) \
    reduction(+ : hist[ : rpp::kHistogramBins])
            for (int y = 0; y < height; y++) {
                const Rpp8u* row = image + y * step.h;
                if (rgb)
                    for (int x = 0; x < width; x++) {
                        const Rpp8u* p = row + x * step.w;
                        hist[static_cast<int>(
                            rpp::luma_byte<float>(p[0], p[step.c], p[2 * step.c]))]++;
                    }
                else
                    for (int x = 0; x < width; x++) hist[row[x]]++;
            }
            rpp::equalize_table(hist, luts.data() + b * rpp::kHistogramBins);
        });
    RPP_RETURN_IF_ERROR(counted);

    if (rgb)
        return rpp::pixelwise_host(srcPtr, srcDescPtr, dstPtr, dstDescPtr, roiTensorPtrSrc, roiType,
                                   handle, rpp::EqualizeParams<rpp::EqualizeRgb>{luts.data()});
    return rpp::pointwise_host(srcPtr, srcDescPtr, dstPtr, dstDescPtr, roiTensorPtrSrc, roiType,
                               handle, rpp::EqualizeParams<rpp::EqualizeGray>{luts.data()});
}
