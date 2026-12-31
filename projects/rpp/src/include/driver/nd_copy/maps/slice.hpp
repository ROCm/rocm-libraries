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
 * @file slice.hpp
 * @brief The windows of slice: a box of each sample at anchor, written at the dst origin.
 */

#ifndef RPP_DRIVER_ND_COPY_MAPS_SLICE_HPP
#define RPP_DRIVER_ND_COPY_MAPS_SLICE_HPP

#include <algorithm>
#include <vector>

#include "driver/nd_copy/ops.hpp"

namespace rpp {

// anchor and shape hold rank values per sample, roi the begin[rank], length[rank] of its valid
// source region (null for the whole tensor), all in host memory. With padding, the rest of each dst
// sample takes the fill value; without, only the part of the slice inside the ROI is written.
inline std::vector<NdCopyWindow<1>> slice_windows(const NdDesc& src, const NdDesc& dst,
                                                  const Rpp32s* anchor, const Rpp32s* shape,
                                                  const Rpp32u* roi, bool padding) {
    const int rank = src.rank, lead = kNdAxes - rank;
    std::vector<NdCopyWindow<1>> windows(dst.n);
    for (int b = 0; b < dst.n; b++) {
        NdCopyWindow<1>& w = windows[b] = nd_copy_window<1>(dst);
        NdPiece& p = w.piece[0];
        w.fill = padding;
        for (int a = 0; a < kNdAxes; a++) {
            long long begin = 0, extent = 1, lo = 0, hi = 1, out = dst.dims[a];
            if (a >= lead) {
                const int k = b * rank + a - lead;
                begin = anchor[k];
                extent = shape[k];
                hi = src.dims[a];
                if (roi) {
                    const Rpp32u* r = roi + b * 2 * rank + a - lead;
                    lo = r[0];
                    hi = std::min<long long>(hi, lo + r[rank]);
                }
            }
            const long long first = std::max(begin, lo);
            const long long last = std::min({begin + extent, hi, begin + out});
            p.at[a] = static_cast<int>(first - begin);
            p.len[a] = static_cast<int>(std::max(0LL, last - first));
            p.step[a] = src.strides[a];
            if (a == kNdAxes - 1) p.step[a] = 1;
            if (p.len[a] > 0) p.origin += first * p.step[a];
            w.len[a] = padding ? static_cast<int>(out)
                               : static_cast<int>(std::max(0LL, std::min(extent, out)));
        }
    }
    return windows;
}

}  // namespace rpp

#endif  // RPP_DRIVER_ND_COPY_MAPS_SLICE_HPP
