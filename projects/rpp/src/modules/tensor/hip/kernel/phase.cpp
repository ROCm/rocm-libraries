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

#include "hip_tensor_executors.hpp"
#include "phase_op.hpp"
#include "rpp_hip_pointwise.hpp"

namespace {

// dst = (2 / pi) * atan2(src1, src2), scaled to T's working range.
template <typename T>
struct PhaseHipOp {
    static constexpr float kScale = 0.63661977236758134f * rpp::PixelTraits<T>::kMax;
    __device__ float4 operator()(float4 a, float4 b) const {
        return make_float4(atan2f(a.x, b.x), atan2f(a.y, b.y), atan2f(a.z, b.z), atan2f(a.w, b.w)) *
               kScale;
    }
};

template <typename T>
struct PhaseHipParams {
    __device__ PhaseHipOp<T> operator()(int) const {
        return {};
    }
};

}  // namespace

template <typename T>
RppStatus hip_exec_phase_tensor(T* srcPtr1, T* srcPtr2, RpptDescPtr srcDescPtr, T* dstPtr,
                                RpptDescPtr dstDescPtr, RpptROIPtr roiTensorPtrSrc,
                                RpptRoiType roiType, rpp::Handle& handle) {
    return rpp::pointwise_hip(srcPtr1, srcPtr2, srcDescPtr, dstPtr, dstDescPtr, roiTensorPtrSrc,
                              roiType, handle, PhaseHipParams<T>{});
}

template RppStatus hip_exec_phase_tensor(Rpp8u*, Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr,
                                         RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_phase_tensor(half*, half*, RpptDescPtr, half*, RpptDescPtr, RpptROIPtr,
                                         RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_phase_tensor(Rpp32f*, Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr,
                                         RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_phase_tensor(Rpp8s*, Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr,
                                         RpptROIPtr, RpptRoiType, rpp::Handle&);
