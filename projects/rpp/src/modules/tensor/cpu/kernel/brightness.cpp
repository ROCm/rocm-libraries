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
#include "host_tensor_executors.hpp"
#include "rpp_cpu_pointwise.hpp"

namespace {

// dst = alpha * src + beta in T's working range; beta is already scaled to it.
template <typename T>
struct BrightnessOp {
    float alpha, beta;
    float operator()(float x) const {
        return x * alpha + beta;
    }
    rpp::vfloat8 operator()(rpp::vfloat8 x) const {
        return x * alpha + beta;
    }
};

}  // namespace

template <typename T>
RppStatus brightness_host_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                 RpptDescPtr dstDescPtr, Rpp32f* alphaTensor, Rpp32f* betaTensor,
                                 RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                 rpp::Handle& handle) {
    return rpp::pointwise_host(
        srcPtr, srcDescPtr, dstPtr, dstDescPtr, roiTensorPtrSrc, roiType, handle, [&](Rpp32u b) {
            return BrightnessOp<T>{alphaTensor[b], betaTensor[b] * rpp::intensity_scale<T>()};
        });
}

template RppStatus brightness_host_tensor(Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr, Rpp32f*,
                                          Rpp32f*, RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus brightness_host_tensor(Rpp16f*, RpptDescPtr, Rpp16f*, RpptDescPtr, Rpp32f*,
                                          Rpp32f*, RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus brightness_host_tensor(Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr, Rpp32f*,
                                          Rpp32f*, RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus brightness_host_tensor(Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr, Rpp32f*,
                                          Rpp32f*, RpptROIPtr, RpptRoiType, rpp::Handle&);
