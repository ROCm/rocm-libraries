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

// dst = src, used for the PKD3 <-> PLN3 toggle.
struct CopyHipOp {
    template <typename T>
    __device__ void operator()(T&, T&, T&) const {}
};

struct CopyHipParams {
    __device__ CopyHipOp operator()(int) const {
        return {};
    }
};

}  // namespace

template <>
struct rpp::HipOpOnStoredValues<CopyHipOp> : std::true_type {};

template <typename T>
RppStatus hip_exec_copy_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr, RpptDescPtr dstDescPtr,
                               rpp::Handle& handle) {
    if (srcDescPtr->c == 1 || srcDescPtr->layout == dstDescPtr->layout) {
        RPP_HIP_RETURN_IF_ERROR(
            hipMemcpyAsync(dstPtr, srcPtr, dstDescPtr->n * dstDescPtr->strides.nStride * sizeof(T),
                           hipMemcpyDeviceToDevice, handle.GetStream()));
        return RPP_SUCCESS;
    }
    return rpp::pixelwise_hip(srcPtr, srcDescPtr, dstPtr, dstDescPtr, nullptr, RpptRoiType::XYWH,
                              handle, CopyHipParams{});
}

template RppStatus hip_exec_copy_tensor(Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr, rpp::Handle&);
template RppStatus hip_exec_copy_tensor(half*, RpptDescPtr, half*, RpptDescPtr, rpp::Handle&);
template RppStatus hip_exec_copy_tensor(Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr, rpp::Handle&);
template RppStatus hip_exec_copy_tensor(Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr, rpp::Handle&);
