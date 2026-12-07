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

#include "gamma_correction_op.hpp"
#include "hip_tensor_executors.hpp"
#include "rpp_hip_pointwise.hpp"

namespace {

// dst = (src / hi)^gamma * hi, with src clamped to T's working range [0, hi].
template <typename T>
struct GammaCorrectionHipOp {
    float gamma;
    __device__ float4 operator()(float4 x) const {
        constexpr float hi = rpp::PixelTraits<T>::kMax;
        return rpp::vpow(rpp::vmax(rpp::vmin(x, hi), 0.0f) * (1.0f / hi), gamma) * hi;
    }
};

// Builds image b's op on the device from the per-image gamma tensor.
template <typename T>
struct GammaCorrectionHipParams {
    const Rpp32f* gamma;
    __device__ GammaCorrectionHipOp<T> operator()(int b) const {
        return {gamma[b]};
    }
};

}  // namespace

namespace rpp {

// powf per pixel is costly; U8/I8 look up a table instead.
template <typename T>
struct HipByteLut<GammaCorrectionHipParams<T>> : std::true_type {};

}  // namespace rpp

template <typename T>
RppStatus hip_exec_gamma_correction_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                           RpptDescPtr dstDescPtr, Rpp32f* gammaTensor,
                                           RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                           rpp::Handle& handle) {
    return rpp::pointwise_hip(srcPtr, srcDescPtr, dstPtr, dstDescPtr, roiTensorPtrSrc, roiType,
                              handle, GammaCorrectionHipParams<T>{gammaTensor});
}

template RppStatus hip_exec_gamma_correction_tensor(Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr,
                                                    Rpp32f*, RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_gamma_correction_tensor(half*, RpptDescPtr, half*, RpptDescPtr, Rpp32f*,
                                                    RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_gamma_correction_tensor(Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr,
                                                    Rpp32f*, RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_gamma_correction_tensor(Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr,
                                                    Rpp32f*, RpptROIPtr, RpptRoiType, rpp::Handle&);
