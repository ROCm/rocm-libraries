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

#ifndef RPP_NORMALIZE_SPEC_HPP
#define RPP_NORMALIZE_SPEC_HPP

#include "nd_check.hpp"

namespace rpp {

struct NormalizeSpec {
    static constexpr auto supported = configs(
        config(src(DTypes{U8, F16, F32, I8}, NumDims{2, 3, 4, 5}), dst(kSameDType, kSameNumDims)),
        config(src(DTypes{U8, I8}, NumDims{2, 3, 4, 5}), dst(DTypes{F32}, kSameNumDims)));

    // The layouts match, or a packed 3-axis source is written planar.
    static RppStatus check(const DescView* d, RpptGenericDescPtr srcDesc,
                           RpptGenericDescPtr dstDesc) {
        if (!nd_shape_ok(srcDesc)) return RPP_ERROR_INVALID_SRC_DIMS;
        if (!nd_shape_ok(dstDesc)) return RPP_ERROR_INVALID_DST_DIMS;
        if (d[0].layout != d[1].layout && !(d[0].layout == RpptLayout::NHWC &&
                                            d[1].layout == RpptLayout::NCHW && d[0].numDims == 4))
            return RPP_ERROR_LAYOUT_MISMATCH;
        return RPP_SUCCESS;
    }
};

}  // namespace rpp

#endif  // RPP_NORMALIZE_SPEC_HPP
