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

#include "blend_op.hpp"
#include "hip_tensor_executors.hpp"
#include "rpp_hip_pointwise.hpp"

namespace {

// dst = (src1 - src2) * alpha + src2; the I8 offsets cancel.
struct BlendHipOp {
    float alpha;
    __device__ float4 operator()(float4 a, float4 b) const {
        return (a - b) * alpha + b;
    }
};

struct BlendHipParams {
    const Rpp32f* alpha;
    __device__ BlendHipOp operator()(int b) const {
        return {alpha[b]};
    }
};

}  // namespace

template <typename T>
RppStatus hip_exec_blend_tensor(T* srcPtr1, T* srcPtr2, RpptDescPtr srcDescPtr, T* dstPtr,
                                RpptDescPtr dstDescPtr, Rpp32f* alphaTensor,
                                RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                rpp::Handle& handle) {
    return rpp::pointwise_hip(srcPtr1, srcPtr2, srcDescPtr, dstPtr, dstDescPtr, roiTensorPtrSrc,
                              roiType, handle, BlendHipParams{alphaTensor});
}

template RppStatus hip_exec_blend_tensor(Rpp8u*, Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr, Rpp32f*,
                                         RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_blend_tensor(half*, half*, RpptDescPtr, half*, RpptDescPtr, Rpp32f*,
                                         RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_blend_tensor(Rpp32f*, Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr,
                                         Rpp32f*, RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_blend_tensor(Rpp8s*, Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr, Rpp32f*,
                                         RpptROIPtr, RpptRoiType, rpp::Handle&);
