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
#include "driver/pixelwise/cpu.hpp"
#include "driver/pointwise/cpu.hpp"
#include "host_tensor_executors.hpp"

namespace {

// dst = m * rgb + bias in T's working range.
struct ColorJitterOp {
    float m[9], bias;
    template <typename V>
    void operator()(V& r, V& g, V& b) const {
        const V r0 = r, g0 = g, b0 = b;
        r = r0 * m[0] + g0 * m[1] + b0 * m[2] + bias;
        g = r0 * m[3] + g0 * m[4] + b0 * m[5] + bias;
        b = r0 * m[6] + g0 * m[7] + b0 * m[8] + bias;
    }
};

// One channel: every hue/saturation row sums to 1, so only contrast and brightness remain.
struct ColorJitterGreyOp {
    float scale, bias;
    float operator()(float x) const {
        return x * scale + bias;
    }
    rpp::vfloat8 operator()(rpp::vfloat8 x) const {
        return x * scale + bias;
    }
};

}  // namespace

template <typename T>
RppStatus color_jitter_host_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                   RpptDescPtr dstDescPtr, Rpp32f* brightnessTensor,
                                   Rpp32f* contrastTensor, Rpp32f* hueTensor,
                                   Rpp32f* saturationTensor, RpptROIPtr roiTensorPtrSrc,
                                   RpptRoiType roiType, rpp::Handle& handle) {
    constexpr float kMax = rpp::PixelTraits<T>::kMax;
    if (srcDescPtr->c == 1)
        return rpp::pointwise_host(srcPtr, srcDescPtr, dstPtr, dstDescPtr, roiTensorPtrSrc, roiType,
                                   handle, [&](Rpp32u b) {
                                       return ColorJitterGreyOp{contrastTensor[b] + 1.0f,
                                                                brightnessTensor[b] * kMax};
                                   });
    return rpp::pixelwise_host(
        srcPtr, srcDescPtr, dstPtr, dstDescPtr, roiTensorPtrSrc, roiType, handle, [&](Rpp32u b) {
            ColorJitterOp op;
            rpp::color_jitter_matrix(contrastTensor[b], hueTensor[b], saturationTensor[b], op.m);
            op.bias = brightnessTensor[b] * kMax;
            return op;
        });
}

template RppStatus color_jitter_host_tensor(Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr, Rpp32f*,
                                            Rpp32f*, Rpp32f*, Rpp32f*, RpptROIPtr, RpptRoiType,
                                            rpp::Handle&);
template RppStatus color_jitter_host_tensor(Rpp16f*, RpptDescPtr, Rpp16f*, RpptDescPtr, Rpp32f*,
                                            Rpp32f*, Rpp32f*, Rpp32f*, RpptROIPtr, RpptRoiType,
                                            rpp::Handle&);
template RppStatus color_jitter_host_tensor(Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr, Rpp32f*,
                                            Rpp32f*, Rpp32f*, Rpp32f*, RpptROIPtr, RpptRoiType,
                                            rpp::Handle&);
template RppStatus color_jitter_host_tensor(Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr, Rpp32f*,
                                            Rpp32f*, Rpp32f*, Rpp32f*, RpptROIPtr, RpptRoiType,
                                            rpp::Handle&);
