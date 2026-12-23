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

#ifndef RPP_BILATERAL_FILTER_SPEC_HPP
#define RPP_BILATERAL_FILTER_SPEC_HPP

#include "dispatch/op_spec.hpp"

namespace rpp {

struct BilateralFilterSpec {
    static constexpr auto supported =
        configs(config(src(DTypes{U8, F16, F32, I8}, Layouts{NCHW, NHWC}, Channels{1, 3}),
                       dst(kSameDType, Layouts{NCHW, NHWC}, kSameChannels)));

    // Both standard deviations divide in an exponent; the tensors are host-readable on both
    // backends.
    static RppStatus check(const DescView* d, Rpp32u kernelSize, RpptImageBorderType borderType,
                           const Rpp32f* stdDevSpaceTensor, const Rpp32f* stdDevRangeTensor) {
        if (kernelSize != 3 && kernelSize != 5 && kernelSize != 7 && kernelSize != 9)
            return RPP_ERROR_INVALID_ARGUMENTS;
        if (borderType != RpptImageBorderType::REPLICATE) return RPP_ERROR_NOT_IMPLEMENTED;
        for (Rpp32u i = 0; i < d[0].n; i++)
            if (!(stdDevSpaceTensor[i] > 0.0f) || !(stdDevRangeTensor[i] > 0.0f))
                return RPP_ERROR_INVALID_ARGUMENTS;
        return RPP_SUCCESS;
    }
};

}  // namespace rpp

#endif  // RPP_BILATERAL_FILTER_SPEC_HPP
