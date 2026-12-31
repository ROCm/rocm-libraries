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
*/

#include "tensor/op/color_to_greyscale.hpp"

#include "driver/pixelwise/hip.hpp"
#include "hip_tensor_executors.hpp"

template <typename T>
RppStatus hip_exec_color_to_greyscale_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                             RpptDescPtr dstDescPtr, const Rpp32f* channelWeights,
                                             rpp::Handle& handle) {
    return rpp::pixelwise_hip(
        srcPtr, srcDescPtr, dstPtr, dstDescPtr, nullptr, RpptRoiType::XYWH, handle,
        rpp::ToGreyscaleParams{{channelWeights[0], channelWeights[1], channelWeights[2]}});
}

template RppStatus hip_exec_color_to_greyscale_tensor<Rpp8u>(Rpp8u*, RpptDescPtr, Rpp8u*,
                                                             RpptDescPtr, const Rpp32f*,
                                                             rpp::Handle&);
template RppStatus hip_exec_color_to_greyscale_tensor<half>(half*, RpptDescPtr, half*, RpptDescPtr,
                                                            const Rpp32f*, rpp::Handle&);
template RppStatus hip_exec_color_to_greyscale_tensor<Rpp32f>(Rpp32f*, RpptDescPtr, Rpp32f*,
                                                              RpptDescPtr, const Rpp32f*,
                                                              rpp::Handle&);
template RppStatus hip_exec_color_to_greyscale_tensor<Rpp8s>(Rpp8s*, RpptDescPtr, Rpp8s*,
                                                             RpptDescPtr, const Rpp32f*,
                                                             rpp::Handle&);
