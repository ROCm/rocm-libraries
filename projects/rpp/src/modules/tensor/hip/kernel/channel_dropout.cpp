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

#include "driver/pixelwise/hip.hpp"
#include "driver/pointwise/hip.hpp"
#include "hip_tensor_executors.hpp"

namespace {

// Keeps channel c where keep[c] is set and blacks it out otherwise.
template <int C>
struct ChannelDropoutHipOp {
    bool keep[C];
    __device__ float4 operator()(float4 x) const {
        // Lane by lane: a ?: on whole float4s makes the compiler go through scratch memory.
        const bool k = keep[0];
        return make_float4(k ? x.x : 0.0f, k ? x.y : 0.0f, k ? x.z : 0.0f, k ? x.w : 0.0f);
    }
    template <typename T>
    __device__ void operator()(T& r, T& g, T& b) const {
        const T black = rpp::zero_intensity<T>();
        r = keep[0] ? r : black;
        g = keep[1] ? g : black;
        b = keep[2] ? b : black;
    }
};

// Builds image b's op on the device from the dropout tensor, which has C entries per image.
template <int C>
struct ChannelDropoutHipParams {
    const Rpp8u* dropout;
    __device__ ChannelDropoutHipOp<C> operator()(int b) const {
        ChannelDropoutHipOp<C> op;
        for (int c = 0; c < C; c++) op.keep[c] = dropout[b * C + c] != 0;
        return op;
    }
};

}  // namespace

// Kept channels are copied as they are, including floats outside [0, 1].
template <>
struct rpp::StoresUnclamped<ChannelDropoutHipOp<1>> : std::true_type {};
template <>
struct rpp::HipOpOnStoredValues<ChannelDropoutHipOp<3>> : std::true_type {};

template <typename T>
RppStatus hip_exec_channel_dropout_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                          RpptDescPtr dstDescPtr, Rpp8u* dropoutTensor,
                                          RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                          rpp::Handle& handle) {
    if (srcDescPtr->c == 1)
        return rpp::pointwise_hip(srcPtr, srcDescPtr, dstPtr, dstDescPtr, roiTensorPtrSrc, roiType,
                                  handle, ChannelDropoutHipParams<1>{dropoutTensor});
    return rpp::pixelwise_hip(srcPtr, srcDescPtr, dstPtr, dstDescPtr, roiTensorPtrSrc, roiType,
                              handle, ChannelDropoutHipParams<3>{dropoutTensor});
}

template RppStatus hip_exec_channel_dropout_tensor(Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr, Rpp8u*,
                                                   RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_channel_dropout_tensor(half*, RpptDescPtr, half*, RpptDescPtr, Rpp8u*,
                                                   RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_channel_dropout_tensor(Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr,
                                                   Rpp8u*, RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_channel_dropout_tensor(Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr, Rpp8u*,
                                                   RpptROIPtr, RpptRoiType, rpp::Handle&);
