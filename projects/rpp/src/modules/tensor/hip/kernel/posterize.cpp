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

#include "hip_tensor_executors.hpp"
#include "posterize_op.hpp"
#include "rpp_hip_pointwise.hpp"

namespace {

// floor((min(x, hi) * scale + bias)) * unscale keeps the top levelBits bits of the 8-bit intensity.
struct PosterizeHipOp {
    float hi, scale, bias, unscale;
    __device__ float4 operator()(float4 x) const {
        return rpp::vfloor(rpp::vmin(x, hi) * scale + bias) * unscale;
    }
};

// Builds image b's op on the device from the per-image levelBits tensor.
template <typename T>
struct PosterizeHipParams {
    const Rpp8u* levelBits;
    __device__ PosterizeHipOp operator()(int b) const {
        const float step = static_cast<float>(1 << (8 - levelBits[b]));
        const float toU8 = 1.0f / rpp::intensity_scale<T>();
        return {rpp::PixelTraits<T>::kMax, toU8 / step, 0.5f / step, step / toU8};
    }
};

}  // namespace

template <typename T>
RppStatus hip_exec_posterize_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                    RpptDescPtr dstDescPtr, Rpp8u* posterizeLevelBits,
                                    RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                    rpp::Handle& handle) {
    return rpp::pointwise_hip(srcPtr, srcDescPtr, dstPtr, dstDescPtr, roiTensorPtrSrc, roiType,
                              handle, PosterizeHipParams<T>{posterizeLevelBits});
}

template RppStatus hip_exec_posterize_tensor(Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr, Rpp8u*,
                                             RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_posterize_tensor(half*, RpptDescPtr, half*, RpptDescPtr, Rpp8u*,
                                             RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_posterize_tensor(Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr, Rpp8u*,
                                             RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_posterize_tensor(Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr, Rpp8u*,
                                             RpptROIPtr, RpptRoiType, rpp::Handle&);
