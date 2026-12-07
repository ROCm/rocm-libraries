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

#include "color_temperature_op.hpp"
#include "hip_tensor_executors.hpp"
#include "rpp_hip_pixelwise.hpp"

namespace {

// Red rises and blue falls by the adjustment, in T's working range.
struct ColorTemperatureHipOp {
    float adjustment;
    __device__ void operator()(float4& r, float4&, float4& b) const {
        r = r + adjustment;
        b = b - adjustment;
    }
};

// Builds image b's op on the device from the per-image parameter tensor.
template <typename T>
struct ColorTemperatureHipParams {
    const Rpp32s* adjustment;
    __device__ ColorTemperatureHipOp operator()(int b) const {
        return {adjustment[b] * rpp::intensity_scale<T>()};
    }
};

}  // namespace

template <typename T>
RppStatus hip_exec_color_temperature_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                            RpptDescPtr dstDescPtr, Rpp32s* adjustmentValueTensor,
                                            RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                            rpp::Handle& handle) {
    return rpp::pixelwise_hip(srcPtr, srcDescPtr, dstPtr, dstDescPtr, roiTensorPtrSrc, roiType,
                              handle, ColorTemperatureHipParams<T>{adjustmentValueTensor});
}

template RppStatus hip_exec_color_temperature_tensor(Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr,
                                                     Rpp32s*, RpptROIPtr, RpptRoiType,
                                                     rpp::Handle&);
template RppStatus hip_exec_color_temperature_tensor(half*, RpptDescPtr, half*, RpptDescPtr,
                                                     Rpp32s*, RpptROIPtr, RpptRoiType,
                                                     rpp::Handle&);
template RppStatus hip_exec_color_temperature_tensor(Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr,
                                                     Rpp32s*, RpptROIPtr, RpptRoiType,
                                                     rpp::Handle&);
template RppStatus hip_exec_color_temperature_tensor(Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr,
                                                     Rpp32s*, RpptROIPtr, RpptRoiType,
                                                     rpp::Handle&);
