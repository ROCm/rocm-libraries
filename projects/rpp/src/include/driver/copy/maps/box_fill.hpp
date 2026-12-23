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
 * @file box_fill.hpp
 * @brief Copy map of erase, cutout_dropout, coarse_dropout and grid_dropout.
 */

#ifndef RPP_DRIVER_COPY_MAPS_BOX_FILL_HPP
#define RPP_DRIVER_COPY_MAPS_BOX_FILL_HPP

#include "driver/copy/ops.hpp"

namespace rpp {

// erase, cutout_dropout, coarse_dropout and grid_dropout: the ROI, with boxes in source
// coordinates (LTRB, inclusive) filled with a colour per box or with black. Box k of image b is
// boxes[b * stride + k], k < min(counts[b], stride), and its colour is
// colors[(b * stride + k) * channels + c].
template <typename D>
struct BoxFillMap {
    const RpptROI* roi;
    RpptRoiType roiType;
    const RpptRoiLtrb* boxes;
    const Rpp32u* counts;  // null for stride boxes in every image
    int stride;
    const D* colors;  // null for black
    int channels;
    CopyDims dims;

    struct Image : CopyImage {
        RoiRect r;
        int b, count, channels;
        const RpptRoiLtrb* boxes;
        const D* colors;
        RPP_HOST_DEVICE CopyRow<1> row(int y) const {
            return {{{0, width, 0, b, r.y + y, r.x, false}}};
        }
        RPP_HOST_DEVICE int fill_count() const {
            return count;
        }
        // Last box first, so the first box wins where boxes overlap.
        RPP_HOST_DEVICE FillRect<D> fill(int k) const {
            k = count - 1 - k;
            const RpptRoiLtrb box = boxes[k];
            FillRect<D> f =
                window_rect<D>(r, width, height, box.lt.x, box.lt.y, box.rb.x + 1, box.rb.y + 1);
            // A fixed trip count keeps the colour in registers on the GPU.
            for (int c = 0; c < 3; c++)
                f.color[c] =
                    colors && c < channels ? colors[k * channels + c] : zero_intensity<D>();
            return f;
        }
    };
    RPP_HOST_DEVICE Image operator()(int b) const {
        Image m;
        m.r = roi_rect(roi, b, roiType, dims.srcW, dims.srcH);
        m.width = copy_min(m.r.w, dims.dstW);
        m.height = copy_min(m.r.h, dims.dstH);
        m.b = b;
        m.count = counts ? copy_min(static_cast<int>(counts[b]), stride) : stride;
        m.channels = channels;
        m.boxes = boxes + b * stride;
        m.colors = colors ? colors + b * stride * channels : nullptr;
        return m;
    }
};

}  // namespace rpp

#endif  // RPP_DRIVER_COPY_MAPS_BOX_FILL_HPP
