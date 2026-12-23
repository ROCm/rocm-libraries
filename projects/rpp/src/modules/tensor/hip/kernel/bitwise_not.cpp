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

#include "driver/pointwise/hip.hpp"
#include "hip_tensor_executors.hpp"

namespace {

// dst = ~src on U8 values, which is 255 - src.
struct BitwiseNotHipOp {
    __device__ float4 operator()(float4 x) const {
        return 255.0f - x;
    }
};

struct BitwiseNotHipParams {
    __device__ BitwiseNotHipOp operator()(int) const {
        return {};
    }
};

}  // namespace

RppStatus hip_exec_bitwise_not_tensor(Rpp8u* srcPtr, RpptDescPtr srcDescPtr, Rpp8u* dstPtr,
                                      RpptDescPtr dstDescPtr, RpptROIPtr roiTensorPtrSrc,
                                      RpptRoiType roiType, rpp::Handle& handle) {
    return rpp::pointwise_hip(srcPtr, srcDescPtr, dstPtr, dstDescPtr, roiTensorPtrSrc, roiType,
                              handle, BitwiseNotHipParams{});
}
