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

#ifndef RPP_TENSOR_BITWISE_SPEC_HPP
#define RPP_TENSOR_BITWISE_SPEC_HPP

#include "rpp_op_spec.hpp"

namespace rpp {

// tensor_and_tensor, tensor_or_tensor and tensor_xor_tensor.
struct TensorBitwiseSpec {
    static constexpr auto supported =
        configs(config(src(DTypes{U8, I8, U16, I16, U32, I32}), src(kSameDType), dst(kSameDType)));

    // Without broadcasting, all three shapes must match and the ROIs be both given or both null.
    static RppStatus check(const DescView*, RpptGenericDescPtr src1, RpptGenericDescPtr src2,
                           RpptGenericDescPtr dst, RpptBroadcastMode broadcastMode,
                           const Rpp32u* roi1, const Rpp32u* roi2) {
        if (broadcastMode != RpptBroadcastMode::RPP_BROADCAST_DISABLE) return RPP_SUCCESS;
        if (src1->numDims != src2->numDims || src1->numDims != dst->numDims)
            return RPP_ERROR_INVALID_ARGUMENTS;
        for (Rpp32u i = 0; i < src1->numDims; i++)
            if (src1->dims[i] != src2->dims[i] || src1->dims[i] != dst->dims[i])
                return RPP_ERROR_INVALID_ARGUMENTS;
        if ((roi1 == nullptr) != (roi2 == nullptr)) return RPP_ERROR_INVALID_ARGUMENTS;
        return RPP_SUCCESS;
    }
};

}  // namespace rpp

#endif  // RPP_TENSOR_BITWISE_SPEC_HPP
