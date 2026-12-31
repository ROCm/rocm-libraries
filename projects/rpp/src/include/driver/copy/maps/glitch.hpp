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
 * @file glitch.hpp
 * @brief Copy map of glitch.
 */

#ifndef RPP_DRIVER_COPY_MAPS_GLITCH_HPP
#define RPP_DRIVER_COPY_MAPS_GLITCH_HPP

#include "driver/copy/ops.hpp"

namespace rpp {

// The ROI of image b with each channel read at its own offset. A pixel whose shifted source leaves
// the ROI keeps the unshifted one, so a row is the unshifted span overlaid, per channel, with the
// columns whose source is inside. A 1-channel image uses the R offset.
struct GlitchMap {
    const RpptROI* roi;
    RpptRoiType roiType;
    const RpptChannelOffsets* offsets;  // per image
    int channels;
    CopyDims dims;

    struct Image : CopyImage {
        RoiRect r;
        int b, channels;
        RpptChannelOffsets o;
        RPP_HOST_DEVICE CopySpan shifted(int y, int c, RpptPoint2D off) const {
            const int x0 = off.x < 0 ? -off.x : 0;
            const int x1 = copy_min(width, r.w - off.x);
            const int sy = y + off.y;
            const bool shown = c < channels && sy >= 0 && sy < r.h;
            return {x0, shown ? x1 - x0 : 0, 0, b, r.y + sy, r.x + x0 + off.x, false, c};
        }
        RPP_HOST_DEVICE CopyRow<4, true> row(int y) const {
            return {{{0, width, 0, b, r.y + y, r.x, false},
                     shifted(y, 0, o.r),
                     shifted(y, 1, o.g),
                     shifted(y, 2, o.b)}};
        }
    };
    RPP_HOST_DEVICE Image operator()(int b) const {
        Image m;
        m.r = roi_rect(roi, b, roiType, dims.srcW, dims.srcH);
        m.width = copy_min(m.r.w, dims.dstW);
        m.height = copy_min(m.r.h, dims.dstH);
        m.b = b;
        m.channels = channels;
        m.o = offsets[b];
        return m;
    }
};

}  // namespace rpp

#endif  // RPP_DRIVER_COPY_MAPS_GLITCH_HPP
