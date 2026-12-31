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
 * @file concat.hpp
 * @brief The windows of concat: two sources end to end along one axis.
 */

#ifndef RPP_DRIVER_ND_COPY_MAPS_CONCAT_HPP
#define RPP_DRIVER_ND_COPY_MAPS_CONCAT_HPP

#include <algorithm>
#include <vector>

#include "driver/nd_copy/ops.hpp"

namespace rpp {

// axis counts from the first non-batch axis. roi[i] holds begin[rank], length[rank] of source i for
// every sample, or is null for the whole tensor, in host memory. Returns
// RPP_ERROR_INVALID_DIM_LENGTHS, leaving windows partly built, when the sources' ROI lengths differ
// on another axis.
inline RppStatus concat_windows(const NdDesc (&src)[2], const NdDesc& dst, int axis,
                                const Rpp32u* const (&roi)[2],
                                std::vector<NdCopyWindow<2>>& windows) {
    const int rank = dst.rank, lead = kNdAxes - rank;
    windows.assign(dst.n, nd_copy_window<2>(dst));
    for (int b = 0; b < dst.n; b++) {
        NdCopyWindow<2>& w = windows[b];
        for (int a = 0; a < kNdAxes; a++) {
            const bool joined = a == lead + axis;
            int length[2] = {1, 1};
            for (int i = 0; i < 2; i++) {
                NdPiece& p = w.piece[i];
                long long first = 0, count = src[i].dims[a];
                if (roi[i] && a >= lead) {
                    const Rpp32u* r = roi[i] + b * 2 * rank + a - lead;
                    first = std::min<long long>(r[0], count);
                    count = std::min<long long>(r[rank], count - first);
                }
                length[i] = static_cast<int>(count);
                p.step[a] = a == kNdAxes - 1 ? 1 : src[i].strides[a];
                p.origin += first * p.step[a];
            }
            if (!joined && length[0] != length[1]) return RPP_ERROR_INVALID_DIM_LENGTHS;
            const int out = dst.dims[a];
            w.len[a] = std::min(joined ? length[0] + length[1] : length[0], out);
            const int at1 = joined ? std::min(length[0], out) : 0;
            w.piece[0].len[a] = std::min(length[0], out);
            w.piece[1].at[a] = at1;
            w.piece[1].len[a] = std::min(length[1], out - at1);
        }
    }
    return RPP_SUCCESS;
}

}  // namespace rpp

#endif  // RPP_DRIVER_ND_COPY_MAPS_CONCAT_HPP
