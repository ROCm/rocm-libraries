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
 * @file roi.hpp
 * @brief The ROI rule every shared driver follows, on HOST and HIP.
 */

#ifndef RPP_DRIVER_CORE_ROI_HPP
#define RPP_DRIVER_CORE_ROI_HPP

#include "rppdefs.h"

namespace rpp {

struct RoiRect {
    int x, y, w, h;
};

// ROI b of tensor, or the whole w x h image when tensor is null, in XYWH and clipped to the image.
// An ROI outside the image is empty.
RPP_HOST_DEVICE inline RoiRect roi_rect(const RpptROI* tensor, int b, RpptRoiType type, int w,
                                        int h) {
    if (!tensor) return {0, 0, w, h};
    const RpptROI* r = tensor + b;
    int x0 = r->xywhROI.xy.x, y0 = r->xywhROI.xy.y, x1, y1;
    if (type == RpptRoiType::LTRB) {
        x1 = r->ltrbROI.rb.x + 1;
        y1 = r->ltrbROI.rb.y + 1;
    } else {
        x1 = x0 + r->xywhROI.roiWidth;
        y1 = y0 + r->xywhROI.roiHeight;
    }
    x0 = x0 < 0 ? 0 : x0;
    y0 = y0 < 0 ? 0 : y0;
    x1 = x1 > w ? w : x1;
    y1 = y1 > h ? h : y1;
    return {x0, y0, x1 > x0 ? x1 - x0 : 0, y1 > y0 ? y1 - y0 : 0};
}

struct RoiBox {
    int x, y, z, w, h, d;
};

// The 3D form of roi_rect: ROI b of tensor, or the whole w x h x d volume when tensor is null, in
// XYZWHD and clipped to the volume.
RPP_HOST_DEVICE inline RoiBox roi_box(const RpptROI3D* tensor, int b, RpptRoi3DType type, int w,
                                      int h, int d) {
    if (!tensor) return {0, 0, 0, w, h, d};
    const RpptROI3D* r = tensor + b;
    int x0 = r->xyzwhdROI.xyz.x, y0 = r->xyzwhdROI.xyz.y, z0 = r->xyzwhdROI.xyz.z, x1, y1, z1;
    if (type == RpptRoi3DType::LTFRBB) {
        x1 = r->ltfrbbROI.rbb.x + 1;
        y1 = r->ltfrbbROI.rbb.y + 1;
        z1 = r->ltfrbbROI.rbb.z + 1;
    } else {
        x1 = x0 + r->xyzwhdROI.roiWidth;
        y1 = y0 + r->xyzwhdROI.roiHeight;
        z1 = z0 + r->xyzwhdROI.roiDepth;
    }
    x0 = x0 < 0 ? 0 : x0;
    y0 = y0 < 0 ? 0 : y0;
    z0 = z0 < 0 ? 0 : z0;
    x1 = x1 > w ? w : x1;
    y1 = y1 > h ? h : y1;
    z1 = z1 > d ? d : z1;
    return {x0, y0, z0, x1 > x0 ? x1 - x0 : 0, y1 > y0 ? y1 - y0 : 0, z1 > z0 ? z1 - z0 : 0};
}

}  // namespace rpp

#endif  // RPP_DRIVER_CORE_ROI_HPP
