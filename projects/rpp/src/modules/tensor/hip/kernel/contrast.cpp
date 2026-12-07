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

#include "contrast_op.hpp"
#include "hip_tensor_executors.hpp"
#include "rpp_hip_pointwise.hpp"

namespace {

// dst = (src - center) * factor + center in T's working range; center is already scaled to it.
template <typename T>
struct ContrastHipOp {
    float factor, center;
    __device__ float4 operator()(float4 x) const {
        return (x - center) * factor + center;
    }
};

// Builds image b's op on the device from the per-image parameter tensors.
template <typename T>
struct ContrastHipParams {
    const Rpp32f* factor;
    const Rpp32f* center;
    __device__ ContrastHipOp<T> operator()(int b) const {
        return {factor[b], center[b] * rpp::intensity_scale<T>()};
    }
};

}  // namespace

template <typename T>
RppStatus hip_exec_contrast_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                   RpptDescPtr dstDescPtr, Rpp32f* contrastFactorTensor,
                                   Rpp32f* contrastCenterTensor, RpptROIPtr roiTensorPtrSrc,
                                   RpptRoiType roiType, rpp::Handle& handle) {
    return rpp::pointwise_hip(srcPtr, srcDescPtr, dstPtr, dstDescPtr, roiTensorPtrSrc, roiType,
                              handle,
                              ContrastHipParams<T>{contrastFactorTensor, contrastCenterTensor});
}

template RppStatus hip_exec_contrast_tensor(Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr, Rpp32f*,
                                            Rpp32f*, RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_contrast_tensor(half*, RpptDescPtr, half*, RpptDescPtr, Rpp32f*,
                                            Rpp32f*, RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_contrast_tensor(Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr, Rpp32f*,
                                            Rpp32f*, RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_contrast_tensor(Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr, Rpp32f*,
                                            Rpp32f*, RpptROIPtr, RpptRoiType, rpp::Handle&);
