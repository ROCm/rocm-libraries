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
 * @file roi_copy.hpp
 * @brief Copy map of crop, flip and crop_mirror_normalize.
 */

#ifndef RPP_DRIVER_COPY_MAPS_ROI_COPY_HPP
#define RPP_DRIVER_COPY_MAPS_ROI_COPY_HPP

#include "driver/copy/ops.hpp"

namespace rpp {

// The ROI of image b, mirrored per image when the flags are given: crop, flip and
// crop_mirror_normalize.
struct RoiCopyMap {
    const RpptROI* roi;
    RpptRoiType roiType;
    const Rpp32u* horizontal;  // per image, or null for never
    const Rpp32u* vertical;    // per image, or null for never
    CopyDims dims;

    struct Image : CopyImage {
        RoiRect r;
        int b;
        bool h, v;
        RPP_HOST_DEVICE CopyRow<1> row(int y) const {
            // A mirrored span narrower than the ROI still starts from the ROI's far edge.
            return {
                {{0, width, 0, b, r.y + (v ? r.h - 1 - y : y), h ? r.x + r.w - width : r.x, h}}};
        }
    };
    RPP_HOST_DEVICE Image operator()(int b) const {
        Image m;
        m.r = roi_rect(roi, b, roiType, dims.srcW, dims.srcH);
        m.width = copy_min(m.r.w, dims.dstW);
        m.height = copy_min(m.r.h, dims.dstH);
        m.b = b;
        m.h = horizontal && horizontal[b];
        m.v = vertical && vertical[b];
        return m;
    }
};

}  // namespace rpp

#endif  // RPP_DRIVER_COPY_MAPS_ROI_COPY_HPP
