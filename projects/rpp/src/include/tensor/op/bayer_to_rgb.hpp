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

/**
 * @file bayer_to_rgb.hpp
 * @brief The bilinear demosaic of one Bayer site, shared by HOST and HIP.
 *
 * Every pattern is RGGB shifted by 0 or 1 in x and y. Each row holds one of R or B (its "own"
 * colour, on alternate columns, green on the others) and the neighbouring rows hold the opposite
 * one. A missing colour is the mean of its nearest samples.
 */

#ifndef RPP_TENSOR_OP_BAYER_TO_RGB_HPP
#define RPP_TENSOR_OP_BAYER_TO_RGB_HPP

#include "driver/core/roi.hpp"

namespace rpp {

// Parity, relative to the ROI origin, of the rows and columns that hold R.
struct BayerPhase {
    int redRow, redCol;

    // Whether ROI-local row y is a red one, and the column parity of its own colour.
    RPP_HOST_DEVICE bool red_row(int y) const {
        return (y & 1) == redRow;
    }
    RPP_HOST_DEVICE int own_column(int y) const {
        return red_row(y) ? redCol : 1 - redCol;
    }
};

inline BayerPhase bayer_phase(RpptBayerPattern pattern) {
    switch (pattern) {
        case RpptBayerPattern_BGGR:
            return {1, 1};
        case RpptBayerPattern_GRBG:
            return {0, 1};
        case RpptBayerPattern_GBRG:
            return {1, 0};
        default:
            return {0, 0};
    }
}

// s[r][k] is the sample r - 1 rows and k - 1 columns from the site. pick(a, b) gives a on the row's
// own-colour columns and b on its green ones.
template <typename V, typename Pick>
RPP_HOST_DEVICE inline void demosaic(const V (&s)[3][3], const Pick& pick, V& own, V& green,
                                     V& opposite) {
    const V centre = s[1][1];
    const V horizontal = (s[1][0] + s[1][2]) * 0.5f, vertical = (s[0][1] + s[2][1]) * 0.5f;
    const V diagonal = (s[0][0] + s[0][2] + s[2][0] + s[2][2]) * 0.25f;
    own = pick(centre, horizontal);
    green = pick((horizontal + vertical) * 0.5f, centre);
    opposite = pick(diagonal, vertical);
}

// Demosaicing needs a 2x2 neighbourhood in every ROI. rois must be readable on the host.
inline RppStatus bayer_check_rois(const RpptROI* rois, RpptRoiType type, int n, int w, int h) {
    for (int b = 0; b < n; b++) {
        const RoiRect r = roi_rect(rois, b, type, w, h);
        if (r.w < 2 || r.h < 2) return RPP_ERROR_INVALID_ARGUMENTS;
    }
    return RPP_SUCCESS;
}

}  // namespace rpp

#endif  // RPP_TENSOR_OP_BAYER_TO_RGB_HPP
