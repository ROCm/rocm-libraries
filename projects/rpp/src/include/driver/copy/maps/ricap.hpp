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
 * @file ricap.hpp
 * @brief Copy map of ricap.
 */

#ifndef RPP_DRIVER_COPY_MAPS_RICAP_HPP
#define RPP_DRIVER_COPY_MAPS_RICAP_HPP

#include "driver/copy/ops.hpp"

namespace rpp {

// ricap: a 2x2 mosaic. Region k is crop[k] of image permutation[4 * b + k]; the regions' origins
// follow from crop[0]'s size.
struct RicapCopyMap {
    RoiRect crop[4];
    const Rpp32u* permutation;
    CopyDims dims;

    struct Image : CopyImage {
        RoiRect crop[4];
        int image[4];
        RPP_HOST_DEVICE CopyRow<4> row(int y) const {
            CopyRow<4> row;
            for (int k = 0; k < 4; k++) {
                const int ox = k & 1 ? crop[0].w : 0, oy = k & 2 ? crop[0].h : 0;
                const bool in = y >= oy && y < oy + crop[k].h;
                row.span[k] = {ox,
                               in ? copy_min(crop[k].w, width - ox) : 0,
                               0,
                               image[k],
                               crop[k].y + y - oy,
                               crop[k].x,
                               false};
            }
            return row;
        }
    };
    RPP_HOST_DEVICE Image operator()(int b) const {
        Image m;
        for (int k = 0; k < 4; k++) {
            m.crop[k] = crop[k];
            m.image[k] = permutation[4 * b + k];
        }
        int w = 0, h = 0;
        for (int k = 0; k < 4; k++) {
            const int x1 = (k & 1 ? crop[0].w : 0) + crop[k].w;
            const int y1 = (k & 2 ? crop[0].h : 0) + crop[k].h;
            w = x1 > w ? x1 : w;
            h = y1 > h ? y1 : h;
        }
        m.width = copy_min(w, dims.dstW);
        m.height = copy_min(h, dims.dstH);
        return m;
    }
};

}  // namespace rpp

#endif  // RPP_DRIVER_COPY_MAPS_RICAP_HPP
