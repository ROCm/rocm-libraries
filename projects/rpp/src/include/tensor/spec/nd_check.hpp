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
 * @file nd_check.hpp
 * @brief Shape rules of the element-wise ND operators.
 */

#ifndef RPP_ND_CHECK_HPP
#define RPP_ND_CHECK_HPP

#include "dispatch/op_spec.hpp"

namespace rpp {

// 1 to 4 axes per sample, with a contiguous innermost one.
inline bool nd_shape_ok(const RpptGenericDesc* d) {
    return d->numDims >= 2 && d->numDims <= RPPT_MAX_DIMS && d->strides[d->numDims - 1] == 1;
}

inline RppStatus nd_unary_check(const RpptGenericDesc* src, const RpptGenericDesc* dst) {
    if (!nd_shape_ok(src)) return RPP_ERROR_INVALID_SRC_DIMS;
    if (!nd_shape_ok(dst) || dst->numDims != src->numDims) return RPP_ERROR_INVALID_DST_DIMS;
    return RPP_SUCCESS;
}

// dst has the larger source rank. Without broadcasting, all three shapes must match and the ROIs be
// both given or both null.
inline RppStatus nd_binary_check(const RpptGenericDesc* src1, const RpptGenericDesc* src2,
                                 const RpptGenericDesc* dst, RpptBroadcastMode broadcastMode,
                                 const Rpp32u* roi1, const Rpp32u* roi2) {
    if (!nd_shape_ok(src1) || !nd_shape_ok(src2)) return RPP_ERROR_INVALID_SRC_DIMS;
    const auto rank = src1->numDims > src2->numDims ? src1->numDims : src2->numDims;
    if (!nd_shape_ok(dst) || dst->numDims != rank) return RPP_ERROR_INVALID_DST_DIMS;
    if (broadcastMode != RpptBroadcastMode::RPP_BROADCAST_DISABLE) return RPP_SUCCESS;
    if (src1->numDims != src2->numDims) return RPP_ERROR_INVALID_ARGUMENTS;
    for (Rpp32u i = 0; i < src1->numDims; i++)
        if (src1->dims[i] != src2->dims[i] || src1->dims[i] != dst->dims[i])
            return RPP_ERROR_INVALID_ARGUMENTS;
    if ((roi1 == nullptr) != (roi2 == nullptr)) return RPP_ERROR_INVALID_ARGUMENTS;
    return RPP_SUCCESS;
}

}  // namespace rpp

#endif  // RPP_ND_CHECK_HPP
