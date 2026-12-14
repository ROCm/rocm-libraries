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

#include "rppt_tensor_filter_augmentations.h"

#include "host_tensor_executors.hpp"
#include "rpp_dispatch.hpp"
#include "rppdefs.h"
#include "rppt_tensor_data_exchange_operations.h"
#include "rppt_validate.hpp"
#include "spec/bilateral_filter_spec.hpp"
#include "spec/box_filter_spec.hpp"
#include "spec/emboss_spec.hpp"
#include "spec/gaussian_filter_spec.hpp"
#include "spec/median_filter_spec.hpp"
#include "spec/prewitt_filter_spec.hpp"
#include "spec/sobel_filter_spec.hpp"

#ifdef GPU_SUPPORT
#include "hip_tensor_executors.hpp"
#endif  // GPU_SUPPORT

/******************** box_filter ********************/

RppStatus rppt_box_filter(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                          RpptDescPtr dstDescPtr, Rpp32u kernelSize, RpptImageBorderType borderType,
                          RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType, rppHandle_t rppHandle,
                          RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(
        rpp::validate<rpp::BoxFilterSpec>(views, handle.GetBatchSize(), borderType));
    return rpp::dispatch_dtypes<rpp::BoxFilterSpec>(views, [&](auto s, auto d) {
        using T = typename decltype(s)::type;
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                RppLayoutParams layoutParams = get_layout_params(srcDescPtr->layout, srcDescPtr->c);
                if constexpr (std::is_same_v<T, Rpp8u> || std::is_same_v<T, Rpp8s>)
                    return box_filter_char_host_tensor(src, srcDescPtr, dst, dstDescPtr, kernelSize,
                                                       roiTensorPtrSrc, roiType, layoutParams,
                                                       handle);
                else
                    return box_filter_float_host_tensor(src, srcDescPtr, dst, dstDescPtr,
                                                        kernelSize, roiTensorPtrSrc, roiType,
                                                        layoutParams, handle);
            },
            [&] {
                if (kernelSize != 3 && kernelSize != 5 && kernelSize != 7 && kernelSize != 9)
                    return RPP_ERROR_NOT_IMPLEMENTED;
                return RPP_HIP_CALL(hip_exec_box_filter_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr, kernelSize,
                    roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** median_filter ********************/

RppStatus rppt_median_filter(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                             RpptDescPtr dstDescPtr, Rpp32u kernelSize,
                             RpptImageBorderType borderType, RpptROIPtr roiTensorPtrSrc,
                             RpptRoiType roiType, rppHandle_t rppHandle,
                             RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(
        rpp::validate<rpp::MedianFilterSpec>(views, handle.GetBatchSize(), kernelSize, borderType));
    return rpp::dispatch_dtypes<rpp::MedianFilterSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return median_filter_generic_host_tensor(
                    src, srcDescPtr, dst, dstDescPtr, kernelSize, roiTensorPtrSrc, roiType,
                    get_layout_params(srcDescPtr->layout, srcDescPtr->c), handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_median_filter_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr, kernelSize,
                    roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** gaussian_filter ********************/

RppStatus rppt_gaussian_filter(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                               RpptDescPtr dstDescPtr, Rpp32f* stdDevTensor, Rpp32u kernelSize,
                               RpptImageBorderType borderType, RpptROIPtr roiTensorPtrSrc,
                               RpptRoiType roiType, rppHandle_t rppHandle,
                               RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::GaussianFilterSpec>(views, handle.GetBatchSize(),
                                                               kernelSize, borderType));
    return rpp::dispatch_dtypes<rpp::GaussianFilterSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return gaussian_filter_host_tensor(
                    src, srcDescPtr, dst, dstDescPtr, stdDevTensor, kernelSize, roiTensorPtrSrc,
                    roiType, get_layout_params(srcDescPtr->layout, srcDescPtr->c), handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_gaussian_filter_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr, stdDevTensor,
                    kernelSize, roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** sobel_filter ********************/

#ifdef GPU_SUPPORT
// A 3-channel source goes through greyscale into a stream-ordered temporary laid out like dst.
template <typename T>
static RppStatus sobel_filter_hip(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, T* dst,
                                  RpptDescPtr dstDescPtr, Rpp32u sobelType, Rpp32u kernelSize,
                                  RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                  rppHandle_t rppHandle, rpp::Handle& handle) {
    RpptDescPtr inputDesc = srcDescPtr;
    void* tempPtr = nullptr;
    if (srcDescPtr->c == 3) {
        size_t dataSize = dstDescPtr->strides.nStride * dstDescPtr->n * sizeof(T);
        RPP_HIP_RETURN_IF_ERROR(hipMallocAsync(&tempPtr, dataSize, handle.GetStream()));

        RppStatus errorStatus =
            rppt_color_to_greyscale(srcPtr, srcDescPtr, tempPtr, dstDescPtr,
                                    RpptSubpixelLayout::RGBtype, rppHandle, RPP_HIP_BACKEND);
        if (errorStatus != RPP_SUCCESS) {
            // Ignore hipFree status to preserve the root cause of the error
            (void)hipFreeAsync(tempPtr, handle.GetStream());
            return errorStatus;
        }
        inputDesc = dstDescPtr;
        srcPtr = tempPtr;
    }

    RppStatus status = hip_exec_sobel_filter_tensor(
        rpp::hip_ptr(rpp::tensor_ptr(srcPtr, inputDesc, rpp::type_tag<T>{})), inputDesc,
        rpp::hip_ptr(dst), dstDescPtr, sobelType, kernelSize, roiTensorPtrSrc, roiType, handle);

    if (tempPtr != nullptr) {
        hipError_t freeErr = hipFreeAsync(tempPtr, handle.GetStream());
        if (status == RPP_SUCCESS && freeErr != hipSuccess) return RPP_ERROR_HIP_RUNTIME;
    }
    return status;
}
#endif  // GPU_SUPPORT

RppStatus rppt_sobel_filter(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                            RpptDescPtr dstDescPtr, Rpp32u sobelType, Rpp32u kernelSize,
                            RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType, rppHandle_t rppHandle,
                            RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(
        rpp::validate<rpp::SobelFilterSpec>(views, handle.GetBatchSize(), sobelType, kernelSize));
    return rpp::dispatch_dtypes<rpp::SobelFilterSpec>(views, [&](auto s, auto d) {
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                // A 3-channel source goes through greyscale into scratch laid out like dst.
                RppPtr_t inputPtr = srcPtr;
                RpptDescPtr inputDesc = srcDescPtr;
                if (srcDescPtr->c == 3) {
                    inputPtr = handle.GetInitHandle()->mem.mcpu.scratchBufferHost;
                    RPP_RETURN_IF_ERROR(rppt_color_to_greyscale(
                        srcPtr, srcDescPtr, inputPtr, dstDescPtr, RpptSubpixelLayout::RGBtype,
                        rppHandle, RPP_HOST_BACKEND));
                    inputDesc = dstDescPtr;
                }
                return sobel_filter_host_tensor(rpp::tensor_ptr(inputPtr, inputDesc, s), inputDesc,
                                                dst, dstDescPtr, sobelType, kernelSize,
                                                roiTensorPtrSrc, roiType, handle);
            },
            [&] {
                return RPP_HIP_CALL(sobel_filter_hip(srcPtr, srcDescPtr, dst, dstDescPtr, sobelType,
                                                     kernelSize, roiTensorPtrSrc, roiType,
                                                     rppHandle, handle));
            });
    });
}

/******************** emboss ********************/

RppStatus rppt_emboss(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                      RpptDescPtr dstDescPtr, Rpp32f* strength, Rpp32u kernelSize,
                      RpptImageBorderType borderType, RpptROIPtr roiTensorPtrSrc,
                      RpptRoiType roiType, rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(
        rpp::validate<rpp::EmbossSpec>(views, handle.GetBatchSize(), kernelSize, borderType));
    return rpp::dispatch_dtypes<rpp::EmbossSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return emboss_host_tensor(
                    src, srcDescPtr, dst, dstDescPtr, strength, kernelSize, roiTensorPtrSrc,
                    roiType, get_layout_params(srcDescPtr->layout, srcDescPtr->c), handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_emboss_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr, strength,
                    kernelSize, roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** bilateral_filter ********************/

RppStatus rppt_bilateral_filter(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                                RpptDescPtr dstDescPtr, Rpp32f* stdDevSpaceTensor,
                                Rpp32f* stdDevRangeTensor, Rpp32u kernelSize,
                                RpptImageBorderType borderType, RpptROIPtr roiTensorPtrSrc,
                                RpptRoiType roiType, rppHandle_t rppHandle,
                                RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(
        rpp::validate<rpp::BilateralFilterSpec>(views, handle.GetBatchSize(), kernelSize,
                                                borderType, stdDevSpaceTensor, stdDevRangeTensor));
    return rpp::dispatch_dtypes<rpp::BilateralFilterSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return bilateral_filter_host_tensor(
                    src, srcDescPtr, dst, dstDescPtr, stdDevSpaceTensor, stdDevRangeTensor,
                    kernelSize, roiTensorPtrSrc, roiType,
                    get_layout_params(srcDescPtr->layout, srcDescPtr->c), handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_bilateral_filter_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr, stdDevSpaceTensor,
                    stdDevRangeTensor, kernelSize, roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** prewitt_filter ********************/

RppStatus rppt_prewitt_filter(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                              RpptDescPtr dstDescPtr, Rpp32u prewittType,
                              RpptImageBorderType borderType, RpptROIPtr roiTensorPtrSrc,
                              RpptRoiType roiType, rppHandle_t rppHandle,
                              RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::PrewittFilterSpec>(views, handle.GetBatchSize(),
                                                              prewittType, borderType));
    return rpp::dispatch_dtypes<rpp::PrewittFilterSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return prewitt_filter_host_tensor(
                    src, srcDescPtr, dst, dstDescPtr, prewittType, roiTensorPtrSrc, roiType,
                    get_layout_params(srcDescPtr->layout, srcDescPtr->c), handle);
            },
            [&] { return RPP_ERROR_NOT_IMPLEMENTED; });
    });
}
