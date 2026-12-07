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
SOFTWARE.
*/

#include "color_twist_op.hpp"
#include "hip_tensor_executors.hpp"
#include "rpp_hip_pixelwise.hpp"
#include "rpp_hip_rgb_hsv_conversion.hpp"

namespace {

// Hue and saturation in HSV, then x * brightness + contrast, all in T's working range.
struct ColorTwistHipOp {
    float hue, sat, brightness, contrast;
    __device__ void operator()(float4& r, float4& g, float4& b) const {
        rpp::hsv_adjust(r, g, b, hue, sat);
        r = r * brightness + contrast;
        g = g * brightness + contrast;
        b = b * brightness + contrast;
    }
};

// Builds image b's op on the device from the per-image parameter tensors.
template <typename T>
struct ColorTwistHipParams {
    const Rpp32f* brightness;
    const Rpp32f* contrast;
    const Rpp32f* hue;
    const Rpp32f* saturation;
    __device__ ColorTwistHipOp operator()(int b) const {
        return {rpp::hue_sextants(hue[b]), saturation[b], brightness[b],
                contrast[b] * rpp::intensity_scale<T>()};
    }
};

}  // namespace

template <typename T>
RppStatus hip_exec_color_twist_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                      RpptDescPtr dstDescPtr, Rpp32f* brightnessTensor,
                                      Rpp32f* contrastTensor, Rpp32f* hueTensor,
                                      Rpp32f* saturationTensor, RpptROIPtr roiTensorPtrSrc,
                                      RpptRoiType roiType, rpp::Handle& handle) {
    return rpp::pixelwise_hip(
        srcPtr, srcDescPtr, dstPtr, dstDescPtr, roiTensorPtrSrc, roiType, handle,
        ColorTwistHipParams<T>{brightnessTensor, contrastTensor, hueTensor, saturationTensor});
}

template RppStatus hip_exec_color_twist_tensor(Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr, Rpp32f*,
                                               Rpp32f*, Rpp32f*, Rpp32f*, RpptROIPtr, RpptRoiType,
                                               rpp::Handle&);
template RppStatus hip_exec_color_twist_tensor(half*, RpptDescPtr, half*, RpptDescPtr, Rpp32f*,
                                               Rpp32f*, Rpp32f*, Rpp32f*, RpptROIPtr, RpptRoiType,
                                               rpp::Handle&);
template RppStatus hip_exec_color_twist_tensor(Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr, Rpp32f*,
                                               Rpp32f*, Rpp32f*, Rpp32f*, RpptROIPtr, RpptRoiType,
                                               rpp::Handle&);
template RppStatus hip_exec_color_twist_tensor(Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr, Rpp32f*,
                                               Rpp32f*, Rpp32f*, Rpp32f*, RpptROIPtr, RpptRoiType,
                                               rpp::Handle&);
