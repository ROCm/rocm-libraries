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

#include "driver/pixelwise/cpu.hpp"
#include "host_tensor_executors.hpp"

namespace {

// dst = src, used for the PKD3 <-> PLN3 toggle.
struct CopyOp {
    template <typename V>
    void operator()(V&, V&, V&) const {}
};

}  // namespace

// Values are copied as they are, including floats outside [0, 1].
template <>
struct rpp::StoresUnclamped<CopyOp> : std::true_type {};

template <>
struct rpp::HostBytePixelOp<CopyOp> {
    static constexpr bool enabled = true;
    static void apply(const CopyOp&, __m256i&, __m256i&, __m256i&) {}
};

template <typename T>
RppStatus copy_host_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr, RpptDescPtr dstDescPtr,
                           rpp::Handle& handle) {
    if (srcDescPtr->c == 1 || srcDescPtr->layout == dstDescPtr->layout) {
        omp_set_dynamic(0);
#pragma omp parallel for num_threads(handle.GetNumThreads())
        for (int b = 0; b < static_cast<int>(dstDescPtr->n); b++)
            memcpy(dstPtr + b * dstDescPtr->strides.nStride,
                   srcPtr + b * srcDescPtr->strides.nStride,
                   dstDescPtr->strides.nStride * sizeof(T));
        return RPP_SUCCESS;
    }
    return rpp::pixelwise_host(srcPtr, srcDescPtr, dstPtr, dstDescPtr, nullptr, RpptRoiType::XYWH,
                               handle, [](Rpp32u) { return CopyOp{}; });
}

template RppStatus copy_host_tensor(Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr, rpp::Handle&);
template RppStatus copy_host_tensor(Rpp16f*, RpptDescPtr, Rpp16f*, RpptDescPtr, rpp::Handle&);
template RppStatus copy_host_tensor(Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr, rpp::Handle&);
template RppStatus copy_host_tensor(Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr, rpp::Handle&);
