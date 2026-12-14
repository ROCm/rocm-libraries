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

#include "rppt_tensor_morphological_operations.h"

#include "host_tensor_executors.hpp"
#include "rpp_dispatch.hpp"
#include "rppdefs.h"
#include "rppt_validate.hpp"
#include "spec/morphology_spec.hpp"

#ifdef GPU_SUPPORT
#include "hip_tensor_executors.hpp"
#endif  // GPU_SUPPORT

/******************** erode ********************/

RppStatus rppt_erode(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                     RpptDescPtr dstDescPtr, Rpp32u kernelSize, RpptROIPtr roiTensorPtrSrc,
                     RpptRoiType roiType, rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(
        rpp::validate<rpp::MorphologySpec>(views, handle.GetBatchSize(), kernelSize));
    return rpp::dispatch_dtypes<rpp::MorphologySpec>(views, [&](auto s, auto d) {
        using T = typename decltype(s)::type;
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                RppLayoutParams layoutParams = get_layout_params(srcDescPtr->layout, srcDescPtr->c);
                if constexpr (std::is_same_v<T, Rpp8u> || std::is_same_v<T, Rpp8s>)
                    return erode_char_host_tensor(src, srcDescPtr, dst, dstDescPtr, kernelSize,
                                                  roiTensorPtrSrc, roiType, layoutParams, handle);
                else
                    return erode_float_host_tensor(src, srcDescPtr, dst, dstDescPtr, kernelSize,
                                                   roiTensorPtrSrc, roiType, layoutParams, handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_erode_tensor(rpp::hip_ptr(src), srcDescPtr,
                                                          rpp::hip_ptr(dst), dstDescPtr, kernelSize,
                                                          roiTensorPtrSrc, roiType, handle));
            });
    });
}

RppStatus rppt_erode_host(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                          RpptDescPtr dstDescPtr, Rpp32u kernelSize, RpptROIPtr roiTensorPtrSrc,
                          RpptRoiType roiType, rppHandle_t rppHandle) {
    return rppt_erode(srcPtr, srcDescPtr, dstPtr, dstDescPtr, kernelSize, roiTensorPtrSrc, roiType,
                      rppHandle, RPP_HOST_BACKEND);
}

/******************** dilate ********************/

RppStatus rppt_dilate(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                      RpptDescPtr dstDescPtr, Rpp32u kernelSize, RpptROIPtr roiTensorPtrSrc,
                      RpptRoiType roiType, rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(
        rpp::validate<rpp::MorphologySpec>(views, handle.GetBatchSize(), kernelSize));
    return rpp::dispatch_dtypes<rpp::MorphologySpec>(views, [&](auto s, auto d) {
        using T = typename decltype(s)::type;
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                RppLayoutParams layoutParams = get_layout_params(srcDescPtr->layout, srcDescPtr->c);
                if constexpr (std::is_same_v<T, Rpp8u> || std::is_same_v<T, Rpp8s>)
                    return dilate_char_host_tensor(src, srcDescPtr, dst, dstDescPtr, kernelSize,
                                                   roiTensorPtrSrc, roiType, layoutParams, handle);
                else
                    return dilate_float_host_tensor(src, srcDescPtr, dst, dstDescPtr, kernelSize,
                                                    roiTensorPtrSrc, roiType, layoutParams, handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_dilate_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr, kernelSize,
                    roiTensorPtrSrc, roiType, handle));
            });
    });
}

RppStatus rppt_dilate_host(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                           RpptDescPtr dstDescPtr, Rpp32u kernelSize, RpptROIPtr roiTensorPtrSrc,
                           RpptRoiType roiType, rppHandle_t rppHandle) {
    return rppt_dilate(srcPtr, srcDescPtr, dstPtr, dstDescPtr, kernelSize, roiTensorPtrSrc, roiType,
                       rppHandle, RPP_HOST_BACKEND);
}
