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
 * @file random_erase.hpp
 * @brief Copy map of random_erase.
 */

#ifndef RPP_DRIVER_COPY_MAPS_RANDOM_ERASE_HPP
#define RPP_DRIVER_COPY_MAPS_RANDOM_ERASE_HPP

#include "driver/copy/ops.hpp"

namespace rpp {

// random_erase: the ROI, with one box per image (LTRB, inclusive, source coordinates) filled from
// the caller's 255 x 255 noise buffer of `channels` interleaved values. Source pixel (x, y) of
// image b takes tile pixel (x % kTile, (y + b) % kTile), so each image reads different rows.
template <typename D>
struct TileFillMap {
    static constexpr int kTile = 255;
    const RpptROI* roi;
    RpptRoiType roiType;
    const RpptRoiLtrb* boxes;
    const D* tile;
    int channels;
    CopyDims dims;

    // One fill per piece of the shown box that reads the tile without wrapping: the box is cut
    // where the tile wraps, into nx x ny pieces.
    struct Image : CopyImage {
        RoiRect r;
        int b, channels, x0, y0, x1, y1, nx, ny;  // the shown box, in source coordinates
        const D* tile;
        RPP_HOST_DEVICE CopyRow<1> row(int y) const {
            return {{{0, width, 0, b, r.y + y, r.x, false}}};
        }
        RPP_HOST_DEVICE int fill_count() const {
            return nx * ny;
        }
        RPP_HOST_DEVICE FillRect<D> fill(int k) const {
            // Piece column i starts at the box edge or at a wrap; tile phase of y is y + b.
            const int i = k % nx, j = k / nx;
            const int px0 = i ? (x0 / kTile + i) * kTile : x0;
            const int py0 = j ? ((y0 + b) / kTile + j) * kTile - b : y0;
            const int px1 = copy_min((px0 / kTile + 1) * kTile, x1);
            const int py1 = copy_min(((py0 + b) / kTile + 1) * kTile - b, y1);
            FillRect<D> f = window_rect<D>(r, width, height, px0, py0, px1, py1);
            f.p = tile + ((py0 + b) % kTile * kTile + px0 % kTile) * channels;
            f.step = channels;
            f.rowStep = kTile * channels;
            return f;
        }
    };
    RPP_HOST_DEVICE Image operator()(int b) const {
        Image m;
        m.r = roi_rect(roi, b, roiType, dims.srcW, dims.srcH);
        m.width = copy_min(m.r.w, dims.dstW);
        m.height = copy_min(m.r.h, dims.dstH);
        m.b = b;
        m.channels = channels;
        m.tile = tile;
        const RpptRoiLtrb box = boxes[b];
        // The part of the box the window shows.
        m.x0 = box.lt.x > m.r.x ? box.lt.x : m.r.x;
        m.y0 = box.lt.y > m.r.y ? box.lt.y : m.r.y;
        m.x1 = copy_min(box.rb.x + 1, m.r.x + m.width);
        m.y1 = copy_min(box.rb.y + 1, m.r.y + m.height);
        const bool shown = m.x1 > m.x0 && m.y1 > m.y0;
        m.nx = shown ? (m.x1 - 1) / kTile - m.x0 / kTile + 1 : 0;
        m.ny = shown ? (m.y1 - 1 + b) / kTile - (m.y0 + b) / kTile + 1 : 0;
        return m;
    }
};

}  // namespace rpp

#endif  // RPP_DRIVER_COPY_MAPS_RANDOM_ERASE_HPP
