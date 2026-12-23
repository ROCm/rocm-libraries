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

#include "driver/pixelwise/hip.hpp"
#include "hip_tensor_executors.hpp"

namespace {

// Output channel i takes source channel p[i]; out-of-range entries are clamped to 2.
struct ChannelPermuteHipOp {
    Rpp32u p[3];
    template <typename T>
    __device__ void operator()(T& r, T& g, T& b) const {
        const T c[3] = {r, g, b};
        r = c[p[0]];
        g = c[p[1]];
        b = c[p[2]];
    }
};

// Builds image b's op on the device from the permutation tensor.
struct ChannelPermuteHipParams {
    const Rpp32u* permutation;
    __device__ ChannelPermuteHipOp operator()(int b) const {
        const Rpp32u* p = permutation + b * 3;
        return {{min(p[0], 2u), min(p[1], 2u), min(p[2], 2u)}};
    }
};

}  // namespace

template <>
struct rpp::HipOpOnStoredValues<ChannelPermuteHipOp> : std::true_type {};

template <typename T>
RppStatus hip_exec_channel_permute_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                          RpptDescPtr dstDescPtr, Rpp32u* permutationTensor,
                                          rpp::Handle& handle) {
    return rpp::pixelwise_hip(srcPtr, srcDescPtr, dstPtr, dstDescPtr, nullptr, RpptRoiType::XYWH,
                              handle, ChannelPermuteHipParams{permutationTensor});
}

template RppStatus hip_exec_channel_permute_tensor(Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr,
                                                   Rpp32u*, rpp::Handle&);
template RppStatus hip_exec_channel_permute_tensor(half*, RpptDescPtr, half*, RpptDescPtr, Rpp32u*,
                                                   rpp::Handle&);
template RppStatus hip_exec_channel_permute_tensor(Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr,
                                                   Rpp32u*, rpp::Handle&);
template RppStatus hip_exec_channel_permute_tensor(Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr,
                                                   Rpp32u*, rpp::Handle&);
