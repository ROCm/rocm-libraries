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
SOFTWARE.
*/

#include "driver/stencil/cpu.hpp"
#include "host_tensor_executors.hpp"

template <typename T>
RppStatus bilateral_filter_host_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                       RpptDescPtr dstDescPtr, Rpp32f* stdDevSpaceTensor,
                                       Rpp32f* stdDevRangeTensor, Rpp32u kernelSize,
                                       RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                       rpp::Handle& handle) {
    const int k = static_cast<int>(kernelSize);
    return rpp::stencil_host(
        srcPtr, srcDescPtr, dstPtr, dstDescPtr, k, roiTensorPtrSrc, roiType, handle, [&](Rpp32u b) {
            rpp::BilateralOp op{k, rpp::bilateral_range_scale(stdDevRangeTensor[b]), {}};
            rpp::gaussian_weights(k, stdDevSpaceTensor[b], op.g);
            return op;
        });
}

template RppStatus bilateral_filter_host_tensor(Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr, Rpp32f*,
                                                Rpp32f*, Rpp32u, RpptROIPtr, RpptRoiType,
                                                rpp::Handle&);
template RppStatus bilateral_filter_host_tensor(Rpp16f*, RpptDescPtr, Rpp16f*, RpptDescPtr, Rpp32f*,
                                                Rpp32f*, Rpp32u, RpptROIPtr, RpptRoiType,
                                                rpp::Handle&);
template RppStatus bilateral_filter_host_tensor(Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr, Rpp32f*,
                                                Rpp32f*, Rpp32u, RpptROIPtr, RpptRoiType,
                                                rpp::Handle&);
template RppStatus bilateral_filter_host_tensor(Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr, Rpp32f*,
                                                Rpp32f*, Rpp32u, RpptROIPtr, RpptRoiType,
                                                rpp::Handle&);
