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

#ifndef RPP_TENSOR_ARITHMETIC_SPEC_HPP
#define RPP_TENSOR_ARITHMETIC_SPEC_HPP

#include "nd_check.hpp"

namespace rpp {

// tensor_add_tensor, tensor_subtract_tensor and tensor_multiply_tensor.
struct TensorArithmeticSpec {
    static constexpr auto supported = configs(config(
        src(DTypes{U8, I8, U16, I16, U32, I32, F16, F32}), src(kSameDType), dst(kSameDType)));

    static RppStatus check(const DescView*, RpptGenericDescPtr src1, RpptGenericDescPtr src2,
                           RpptGenericDescPtr dst, RpptBroadcastMode broadcastMode,
                           const Rpp32u* roi1, const Rpp32u* roi2) {
        return nd_binary_check(src1, src2, dst, broadcastMode, roi1, roi2);
    }
};

}  // namespace rpp

#endif  // RPP_TENSOR_ARITHMETIC_SPEC_HPP
