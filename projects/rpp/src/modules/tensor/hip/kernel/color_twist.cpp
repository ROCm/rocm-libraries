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

// Rotates hue by `hue` sextants and scales saturation in [0, 1] RGB, then applies
// x * gain + bias back in T's working range.
struct ColorTwistHipOp {
    float toUnit, hue, sat, gain, bias;
    __device__ void pixel(float& r, float& g, float& b) const {
        r *= toUnit;
        g *= toUnit;
        b *= toUnit;
        float h, s, v, add = 0.0f;
        rgb_to_hsv_hip(&r, &g, &b, h, s, v, add);
        h += hue + add;
        if (h >= 6.0f) h -= 6.0f;
        if (h < 0.0f) h += 6.0f;
        s = fmaxf(0.0f, fminf(1.0f, s * sat));
        hsv_to_rgb_hip(h, s, v, &r, &g, &b);
        r = fmaf(r, gain, bias);
        g = fmaf(g, gain, bias);
        b = fmaf(b, gain, bias);
    }
    __device__ void operator()(float4& r, float4& g, float4& b) const {
        pixel(r.x, g.x, b.x);
        pixel(r.y, g.y, b.y);
        pixel(r.z, g.z, b.z);
        pixel(r.w, g.w, b.w);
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
        constexpr float kMax = rpp::PixelTraits<T>::kMax;
        float degrees = fmodf(hue[b], 360.0f);
        if (degrees < 0.0f) degrees += 360.0f;
        return {1.0f / kMax, degrees * (6.0f / 360.0f), saturation[b], brightness[b] * kMax,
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
