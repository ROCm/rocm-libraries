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
 * @file transpose.hpp
 * @brief The windows of transpose: dst axis k reads source axis perm[k].
 */

#ifndef RPP_DRIVER_ND_COPY_MAPS_TRANSPOSE_HPP
#define RPP_DRIVER_ND_COPY_MAPS_TRANSPOSE_HPP

#include <algorithm>
#include <vector>

#include "driver/nd_copy/ops.hpp"

namespace rpp {

// perm holds one entry per non-batch axis, roi the begin[rank], length[rank] of every source sample
// (null for the whole tensor), both in host memory. Returns RPP_ERROR_INVALID_ARGUMENTS when perm
// is not a permutation.
inline RppStatus transpose_windows(const NdDesc& src, const NdDesc& dst, const Rpp32u* perm,
                                   const Rpp32u* roi, std::vector<NdCopyWindow<1>>& windows) {
    const int rank = src.rank, lead = kNdAxes - rank;
    unsigned seen = 0;
    for (int k = 0; k < rank; k++) {
        if (perm[k] >= static_cast<Rpp32u>(rank) || (seen & (1u << perm[k])))
            return RPP_ERROR_INVALID_ARGUMENTS;
        seen |= 1u << perm[k];
    }
    windows.assign(dst.n, nd_copy_window<1>(dst));
    for (int b = 0; b < dst.n; b++) {
        NdCopyWindow<1>& w = windows[b];
        NdPiece& p = w.piece[0];
        for (int a = 0; a < kNdAxes; a++) {
            long long first = 0, count = 1;
            std::size_t step = 0;
            if (a >= lead) {
                const int s = perm[a - lead];
                count = src.dims[lead + s];
                step = s == rank - 1 ? 1 : src.strides[lead + s];
                if (roi) {
                    const Rpp32u* r = roi + b * 2 * rank + s;
                    first = std::min<long long>(r[0], count);
                    count = std::min<long long>(r[rank], count - first);
                }
            }
            w.len[a] = p.len[a] = static_cast<int>(std::min<long long>(count, dst.dims[a]));
            p.step[a] = step;
            p.origin += first * step;
        }
    }
    return RPP_SUCCESS;
}

}  // namespace rpp

#endif  // RPP_DRIVER_ND_COPY_MAPS_TRANSPOSE_HPP
