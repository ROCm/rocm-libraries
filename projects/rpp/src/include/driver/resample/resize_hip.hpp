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
 * @file driver/resample/resize_hip.hpp
 * @brief Shared HIP body of the resize operators.
 *
 * Runs interpolations with a fixed tap count on the sampler driver and filters that widen with the
 * resize ratio on the resample driver.
 */

#ifndef RPP_DRIVER_RESAMPLE_RESIZE_HIP_HPP
#define RPP_DRIVER_RESAMPLE_RESIZE_HIP_HPP

#include "driver/resample/hip.hpp"
#include "driver/sampler/hip.hpp"

namespace rpp {

// Four pixels fill a word-sized store and share their y taps.
template <typename Interp>
struct HipSamplerSchedule<ScaleMaps, Interp> : HipBlockShape<16, 16> {
    static constexpr int kPixelsPerThread = 4;
};

// Sixteen taps a pixel leave no registers for more pixels.
template <>
struct HipSamplerSchedule<ScaleMaps, CubicInterp> : HipBlockShape<16, 16> {
    static constexpr int kPixelsPerThread = 1;
};

// Resizes each image's ROI to dstImgSizes, flipped left to right where mirror (may be null) is
// set, and passes each channel through makeValue(b). Edge texels repeat outside the ROI.
template <typename S, typename D, typename MakeValue>
RppStatus resize_hip(S* src, RpptDescPtr srcDesc, D* dst, RpptDescPtr dstDesc,
                     const RpptImagePatch* dstImgSizes, const Rpp32u* mirror,
                     RpptInterpolationType interpolationType, RpptROIPtr roi, RpptRoiType roiType,
                     Handle& handle, MakeValue makeValue) {
    const SizeExtent extent = size_extent(dstImgSizes, dstDesc);
    if (ScaledFilter::supports(interpolationType))
        return resample_hip(ScaledFilter{interpolationType}, src, srcDesc, dst, dstDesc, extent,
                            mirror, roi, roiType, handle, makeValue);
    return with_interp<NearestInterp, BilinearInterp, CubicInterp>(
        interpolationType, [&](auto interp) {
            return sampler_hip<BorderMode::Replicate>(interp, src, srcDesc, dst, dstDesc, extent,
                                                      roi, roiType, handle,
                                                      ScaleMaps{extent, mirror}, makeValue);
        });
}

}  // namespace rpp

#endif  // RPP_DRIVER_RESAMPLE_RESIZE_HIP_HPP
