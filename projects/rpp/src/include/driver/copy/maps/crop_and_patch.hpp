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
 * @file crop_and_patch.hpp
 * @brief Copy map of crop_and_patch.
 */

#ifndef RPP_DRIVER_COPY_MAPS_CROP_AND_PATCH_HPP
#define RPP_DRIVER_COPY_MAPS_CROP_AND_PATCH_HPP

#include "driver/copy/ops.hpp"

namespace rpp {

// crop_and_patch: dstRoi of the second source, with cropRoi of the first laid over it at the patch
// origin (the patch size is the crop's).
struct PatchCopyMap {
    const RpptROI* dstRoi;
    const RpptROI* cropRoi;
    const RpptROI* patchRoi;
    RpptRoiType roiType;
    CopyDims dims;

    struct Image : CopyImage {
        RoiRect base, crop;
        int px, py, b;
        // The base left of the patch, the patch, and the base right of it.
        RPP_HOST_DEVICE CopyRow<3> row(int y) const {
            const bool patched = y >= py && y < py + crop.h && px < width;
            const int x0 = patched ? px : width,
                      x1 = patched ? px + copy_min(crop.w, width - px) : width;
            return {{{0, x0, 1, b, base.y + y, base.x, false},
                     {x0, x1 - x0, 0, b, crop.y + y - py, crop.x, false},
                     {x1, width - x1, 1, b, base.y + y, base.x + x1, false}}};
        }
    };
    RPP_HOST_DEVICE Image operator()(int b) const {
        Image m;
        m.base = roi_rect(dstRoi, b, roiType, dims.srcW, dims.srcH);
        m.crop = roi_rect(cropRoi, b, roiType, dims.srcW, dims.srcH);
        const RoiRect p = roi_rect(patchRoi, b, roiType, dims.dstW, dims.dstH);
        m.px = p.x;
        m.py = p.y;
        m.width = copy_min(m.base.w, dims.dstW);
        m.height = copy_min(m.base.h, dims.dstH);
        m.b = b;
        return m;
    }
};

}  // namespace rpp

#endif  // RPP_DRIVER_COPY_MAPS_CROP_AND_PATCH_HPP
