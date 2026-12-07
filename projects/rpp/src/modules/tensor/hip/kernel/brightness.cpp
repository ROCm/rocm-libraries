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

#include "brightness_op.hpp"
#include "hip_tensor_executors.hpp"
#include "rpp_hip_pointwise.hpp"

namespace {

// dst = alpha * src + beta in T's working range; beta is already scaled to it.
template <typename T>
struct BrightnessHipOp {
    float alpha, beta;
    __device__ float4 operator()(float4 x) const {
        return x * alpha + beta;
    }
};

// Builds image b's op on the device from the per-image parameter tensors.
template <typename T>
struct BrightnessHipParams {
    const Rpp32f* alpha;
    const Rpp32f* beta;
    __device__ BrightnessHipOp<T> operator()(int b) const {
        return {alpha[b], beta[b] * rpp::intensity_scale<T>()};
    }
};

}  // namespace

template <typename T>
RppStatus hip_exec_brightness_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                     RpptDescPtr dstDescPtr, Rpp32f* alphaTensor,
                                     Rpp32f* betaTensor, RpptROIPtr roiTensorPtrSrc,
                                     RpptRoiType roiType, rpp::Handle& handle) {
    return rpp::pointwise_hip(srcPtr, srcDescPtr, dstPtr, dstDescPtr, roiTensorPtrSrc, roiType,
                              handle, BrightnessHipParams<T>{alphaTensor, betaTensor});
}

template RppStatus hip_exec_brightness_tensor(Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr, Rpp32f*,
                                              Rpp32f*, RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_brightness_tensor(half*, RpptDescPtr, half*, RpptDescPtr, Rpp32f*,
                                              Rpp32f*, RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_brightness_tensor(Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr, Rpp32f*,
                                              Rpp32f*, RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_brightness_tensor(Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr, Rpp32f*,
                                              Rpp32f*, RpptROIPtr, RpptRoiType, rpp::Handle&);
