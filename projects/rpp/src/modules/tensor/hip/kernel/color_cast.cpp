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

#include "color_cast_op.hpp"
#include "hip_tensor_executors.hpp"
#include "rpp_hip_pixelwise.hpp"

namespace {

// Each channel moves toward its cast constant: (x - c) * alpha + c, with c in T's working range.
struct ColorCastHipOp {
    float alpha, r, g, b;
    __device__ void operator()(float4& vr, float4& vg, float4& vb) const {
        vr = (vr - r) * alpha + r;
        vg = (vg - g) * alpha + g;
        vb = (vb - b) * alpha + b;
    }
};

// Builds image b's op on the device from the per-image parameter tensors.
template <typename T>
struct ColorCastHipParams {
    const RpptRGB* rgb;
    const Rpp32f* alpha;
    __device__ ColorCastHipOp operator()(int b) const {
        const float s = rpp::intensity_scale<T>();
        const RpptRGB c = rgb[b];
        return {alpha[b], c.R * s, c.G * s, c.B * s};
    }
};

}  // namespace

template <typename T>
RppStatus hip_exec_color_cast_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                     RpptDescPtr dstDescPtr, RpptRGB* rgbTensor,
                                     Rpp32f* alphaTensor, RpptROIPtr roiTensorPtrSrc,
                                     RpptRoiType roiType, rpp::Handle& handle) {
    return rpp::pixelwise_hip(srcPtr, srcDescPtr, dstPtr, dstDescPtr, roiTensorPtrSrc, roiType,
                              handle, ColorCastHipParams<T>{rgbTensor, alphaTensor});
}

template RppStatus hip_exec_color_cast_tensor(Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr, RpptRGB*,
                                              Rpp32f*, RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_color_cast_tensor(half*, RpptDescPtr, half*, RpptDescPtr, RpptRGB*,
                                              Rpp32f*, RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_color_cast_tensor(Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr, RpptRGB*,
                                              Rpp32f*, RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_color_cast_tensor(Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr, RpptRGB*,
                                              Rpp32f*, RpptROIPtr, RpptRoiType, rpp::Handle&);
