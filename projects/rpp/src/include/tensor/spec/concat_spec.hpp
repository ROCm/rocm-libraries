/*
MIT License

Copyright (c) 2026 Advanced Micro Devices, Inc.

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

#ifndef RPP_CONCAT_SPEC_HPP
#define RPP_CONCAT_SPEC_HPP

#include "dispatch/op_spec.hpp"

namespace rpp {

struct ConcatSpec {
    // Roles: src1, src2, dst.
    static constexpr auto supported =
        configs(config(src(DTypes{U8, F16, F32, I8}, NumDims{2, 3, 4, 5}), src(kSameDType),
                       dst(kSameDType, kSameLayout, kSameNumDims)));

    static RppStatus check(const DescView* d, Rpp32u axisMask, RpptGenericDescPtr src1Desc,
                           RpptGenericDescPtr src2Desc) {
        if (d[0].numDims != d[1].numDims) return RPP_ERROR_INVALID_SRC_DIMS;
        // axisMask counts from the first non-batch axis, dims from the batch axis.
        if (axisMask >= d[0].numDims - 1) return RPP_ERROR_INVALID_AXIS;
        for (Rpp32u i = 1; i < d[0].numDims; i++)
            if (i != axisMask + 1 && src1Desc->dims[i] != src2Desc->dims[i])
                return RPP_ERROR_INVALID_DIM_LENGTHS;
        return RPP_SUCCESS;
    }
};

}  // namespace rpp

#endif  // RPP_CONCAT_SPEC_HPP
