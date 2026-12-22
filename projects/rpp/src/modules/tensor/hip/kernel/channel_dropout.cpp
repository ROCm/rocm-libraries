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
#include "rpp_hip_pixelwise.hpp"
#include "rpp_hip_pointwise.hpp"

namespace {

// Keeps channel c where keep[c] is set and blacks it out otherwise. One-channel images use keep[0].
struct ChannelDropoutHipOp {
    bool keep[3];
    __device__ float4 operator()(float4 x) const {
        return keep[0] ? x : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __device__ void operator()(float4& r, float4& g, float4& b) const {
        const float4 black = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        r = keep[0] ? r : black;
        g = keep[1] ? g : black;
        b = keep[2] ? b : black;
    }
};

// Builds image b's op on the device from the dropout tensor, which has one entry per channel.
struct ChannelDropoutHipParams {
    const Rpp8u* dropout;
    int channels;
    __device__ ChannelDropoutHipOp operator()(int b) const {
        const Rpp8u* d = dropout + b * channels;
        if (channels == 1) return {{d[0] != 0, false, false}};
        return {{d[0] != 0, d[1] != 0, d[2] != 0}};
    }
};

}  // namespace

// Kept channels are copied as they are, including floats outside [0, 1].
template <>
struct rpp::NoClamp<ChannelDropoutHipOp> : std::true_type {};

template <typename T>
RppStatus hip_exec_channel_dropout_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                          RpptDescPtr dstDescPtr, Rpp8u* dropoutTensor,
                                          RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                          rpp::Handle& handle) {
    const ChannelDropoutHipParams params{dropoutTensor, static_cast<int>(srcDescPtr->c)};
    if (srcDescPtr->c == 1)
        return rpp::pointwise_hip(srcPtr, srcDescPtr, dstPtr, dstDescPtr, roiTensorPtrSrc, roiType,
                                  handle, params);
    return rpp::pixelwise_hip(srcPtr, srcDescPtr, dstPtr, dstDescPtr, roiTensorPtrSrc, roiType,
                              handle, params);
}

template RppStatus hip_exec_channel_dropout_tensor(Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr, Rpp8u*,
                                                   RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_channel_dropout_tensor(half*, RpptDescPtr, half*, RpptDescPtr, Rpp8u*,
                                                   RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_channel_dropout_tensor(Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr,
                                                   Rpp8u*, RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_channel_dropout_tensor(Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr, Rpp8u*,
                                                   RpptROIPtr, RpptRoiType, rpp::Handle&);
