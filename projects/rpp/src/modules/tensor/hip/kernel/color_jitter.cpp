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

#include "driver/pixelwise/color_jitter_matrix.hpp"
#include "driver/pixelwise/hip.hpp"
#include "driver/pointwise/hip.hpp"
#include "hip_tensor_executors.hpp"

namespace {

// dst = m * rgb + bias in T's working range.
struct ColorJitterHipOp {
    float m[9], bias;
    __device__ void operator()(float4& r, float4& g, float4& b) const {
        const float4 r0 = r, g0 = g, b0 = b;
        r = r0 * m[0] + g0 * m[1] + b0 * m[2] + bias;
        g = r0 * m[3] + g0 * m[4] + b0 * m[5] + bias;
        b = r0 * m[6] + g0 * m[7] + b0 * m[8] + bias;
    }
};

// One channel: every hue/saturation row sums to 1, so only contrast and brightness remain.
struct ColorJitterGreyHipOp {
    float scale, bias;
    __device__ float4 operator()(float4 x) const {
        return x * scale + bias;
    }
};

// Build image b's op on the device from the per-image parameter tensors.
template <typename T>
struct ColorJitterHipParams {
    const Rpp32f *brightness, *contrast, *hue, *saturation;
    __device__ ColorJitterHipOp operator()(int b) const {
        ColorJitterHipOp op;
        rpp::color_jitter_matrix(contrast[b], hue[b], saturation[b], op.m);
        op.bias = brightness[b] * rpp::PixelTraits<T>::kMax;
        return op;
    }
};
template <typename T>
struct ColorJitterGreyHipParams {
    const Rpp32f *brightness, *contrast;
    __device__ ColorJitterGreyHipOp operator()(int b) const {
        return {contrast[b] + 1.0f, brightness[b] * rpp::PixelTraits<T>::kMax};
    }
};

}  // namespace

template <typename T>
RppStatus hip_exec_color_jitter_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                       RpptDescPtr dstDescPtr, Rpp32f* brightnessTensor,
                                       Rpp32f* contrastTensor, Rpp32f* hueTensor,
                                       Rpp32f* saturationTensor, RpptROIPtr roiTensorPtrSrc,
                                       RpptRoiType roiType, rpp::Handle& handle) {
    if (srcDescPtr->c == 1)
        return rpp::pointwise_hip(srcPtr, srcDescPtr, dstPtr, dstDescPtr, roiTensorPtrSrc, roiType,
                                  handle,
                                  ColorJitterGreyHipParams<T>{brightnessTensor, contrastTensor});
    return rpp::pixelwise_hip(
        srcPtr, srcDescPtr, dstPtr, dstDescPtr, roiTensorPtrSrc, roiType, handle,
        ColorJitterHipParams<T>{brightnessTensor, contrastTensor, hueTensor, saturationTensor});
}

template RppStatus hip_exec_color_jitter_tensor(Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr, Rpp32f*,
                                                Rpp32f*, Rpp32f*, Rpp32f*, RpptROIPtr, RpptRoiType,
                                                rpp::Handle&);
template RppStatus hip_exec_color_jitter_tensor(half*, RpptDescPtr, half*, RpptDescPtr, Rpp32f*,
                                                Rpp32f*, Rpp32f*, Rpp32f*, RpptROIPtr, RpptRoiType,
                                                rpp::Handle&);
template RppStatus hip_exec_color_jitter_tensor(Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr, Rpp32f*,
                                                Rpp32f*, Rpp32f*, Rpp32f*, RpptROIPtr, RpptRoiType,
                                                rpp::Handle&);
template RppStatus hip_exec_color_jitter_tensor(Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr, Rpp32f*,
                                                Rpp32f*, Rpp32f*, Rpp32f*, RpptROIPtr, RpptRoiType,
                                                rpp::Handle&);
