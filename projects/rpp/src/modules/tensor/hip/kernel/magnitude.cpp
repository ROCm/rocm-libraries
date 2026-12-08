/*
MIT License

Copyright (c) 2019 - 2025 Advanced Micro Devices, Inc.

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

#include "hip_tensor_executors.hpp"
#include "magnitude_op.hpp"
#include "rpp_hip_pointwise.hpp"

namespace {

// dst = sqrt(src1^2 + src2^2) in T's working range.
struct MagnitudeHipOp {
    __device__ float4 operator()(float4 a, float4 b) const {
        const float4 s = a * a + b * b;
        return make_float4(sqrtf(s.x), sqrtf(s.y), sqrtf(s.z), sqrtf(s.w));
    }
};

struct MagnitudeHipParams {
    __device__ MagnitudeHipOp operator()(int) const {
        return {};
    }
};

}  // namespace

template <typename T>
RppStatus hip_exec_magnitude_tensor(T* srcPtr1, T* srcPtr2, RpptDescPtr srcDescPtr, T* dstPtr,
                                    RpptDescPtr dstDescPtr, RpptROIPtr roiTensorPtrSrc,
                                    RpptRoiType roiType, rpp::Handle& handle) {
    return rpp::pointwise_hip(srcPtr1, srcPtr2, srcDescPtr, dstPtr, dstDescPtr, roiTensorPtrSrc,
                              roiType, handle, MagnitudeHipParams{});
}

template RppStatus hip_exec_magnitude_tensor(Rpp8u*, Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr,
                                             RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_magnitude_tensor(half*, half*, RpptDescPtr, half*, RpptDescPtr,
                                             RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_magnitude_tensor(Rpp32f*, Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr,
                                             RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_magnitude_tensor(Rpp8s*, Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr,
                                             RpptROIPtr, RpptRoiType, rpp::Handle&);
