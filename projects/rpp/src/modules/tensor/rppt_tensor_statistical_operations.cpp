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

#include "rppt_tensor_statistical_operations.h"

#include <type_traits>

#include "host_tensor_executors.hpp"
#include "rpp_dispatch.hpp"
#include "rppdefs.h"
#include "rppt_validate.hpp"
#include "spec/normalize_spec.hpp"
#include "spec/reduction_spec.hpp"
#include "spec/tensor_min_max_spec.hpp"
#include "spec/threshold_spec.hpp"

#ifdef GPU_SUPPORT
#include "hip_tensor_executors.hpp"
#endif  // GPU_SUPPORT

/******************** tensor_sum ********************/

RppStatus rppt_tensor_sum(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t tensorSumArr,
                          Rpp32u tensorSumArrLength, RpptROIPtr roiTensorPtrSrc,
                          RpptRoiType roiType, rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::ReductionSpec>(
        views, handle.GetBatchSize(), tensorSumArrLength, roiTensorPtrSrc, roiType));
    return rpp::dispatch_dtypes<rpp::ReductionSpec>(views, [&](auto s) {
        using T = typename decltype(s)::type;
        using Sum =
            std::conditional_t<std::is_same_v<T, Rpp8u>, Rpp64u,
                               std::conditional_t<std::is_same_v<T, Rpp8s>, Rpp64s, Rpp32f>>;
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* sumArr = static_cast<Sum*>(tensorSumArr);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return tensor_sum_host(src, srcDescPtr, sumArr, roiTensorPtrSrc, roiType,
                                       get_layout_params(srcDescPtr->layout, srcDescPtr->c));
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_tensor_sum(rpp::hip_ptr(src), srcDescPtr, sumArr,
                                                        roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** tensor_min ********************/

RppStatus rppt_tensor_min(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t minArr,
                          Rpp32u minArrLength, RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                          rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr)};
    RPP_RETURN_IF_ERROR(
        rpp::validate<rpp::TensorMinMaxSpec>(views, handle.GetBatchSize(), minArrLength));
    return rpp::dispatch_dtypes<rpp::TensorMinMaxSpec>(views, [&](auto s) {
        using T = typename decltype(s)::type;
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = static_cast<T*>(minArr);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return tensor_min_host(src, srcDescPtr, dst, minArrLength, roiTensorPtrSrc, roiType,
                                       get_layout_params(srcDescPtr->layout, srcDescPtr->c));
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_tensor_min(rpp::hip_ptr(src), srcDescPtr,
                                                        rpp::hip_ptr(dst), roiTensorPtrSrc, roiType,
                                                        handle));
            });
    });
}

/******************** tensor_max ********************/

RppStatus rppt_tensor_max(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t maxArr,
                          Rpp32u maxArrLength, RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                          rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr)};
    RPP_RETURN_IF_ERROR(
        rpp::validate<rpp::TensorMinMaxSpec>(views, handle.GetBatchSize(), maxArrLength));
    return rpp::dispatch_dtypes<rpp::TensorMinMaxSpec>(views, [&](auto s) {
        using T = typename decltype(s)::type;
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = static_cast<T*>(maxArr);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return tensor_max_host(src, srcDescPtr, dst, maxArrLength, roiTensorPtrSrc, roiType,
                                       get_layout_params(srcDescPtr->layout, srcDescPtr->c));
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_tensor_max(rpp::hip_ptr(src), srcDescPtr,
                                                        rpp::hip_ptr(dst), roiTensorPtrSrc, roiType,
                                                        handle));
            });
    });
}

/******************** normalize_ND ********************/

RppStatus rppt_normalize(RppPtr_t srcPtr, RpptGenericDescPtr srcGenericDescPtr, RppPtr_t dstPtr,
                         RpptGenericDescPtr dstGenericDescPtr, Rpp32u axisMask, Rpp32f* meanTensor,
                         Rpp32f* stdDevTensor, Rpp8u computeMeanStddev, Rpp32f scale, Rpp32f shift,
                         Rpp32u* roiTensor, rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcGenericDescPtr), rpp::view(dstGenericDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::NormalizeSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::NormalizeSpec>(views, [&](auto s, auto d) {
        using T = typename decltype(s)::type;
        auto* src = rpp::tensor_ptr(srcPtr, srcGenericDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstGenericDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                RppLayoutParams layoutParams;
                Rpp32u tensorDim = srcGenericDescPtr->numDims - 1;
                if (tensorDim == 3 && (srcGenericDescPtr->layout == RpptLayout::NHWC))
                    layoutParams =
                        get_layout_params(srcGenericDescPtr->layout, srcGenericDescPtr->dims[3]);
                else if ((srcGenericDescPtr->layout == RpptLayout::NCDHW) &&
                         (dstGenericDescPtr->layout == RpptLayout::NCDHW))
                    layoutParams =
                        get_layout_params(srcGenericDescPtr->layout, srcGenericDescPtr->dims[1]);
                else if ((srcGenericDescPtr->layout == RpptLayout::NDHWC) &&
                         (dstGenericDescPtr->layout == RpptLayout::NDHWC))
                    layoutParams =
                        get_layout_params(srcGenericDescPtr->layout, srcGenericDescPtr->dims[4]);
                else if (tensorDim == 2 && (srcGenericDescPtr->layout == RpptLayout::NHWC))
                    layoutParams =
                        get_layout_params(srcGenericDescPtr->layout, srcGenericDescPtr->dims[2]);

                if constexpr (std::is_same_v<T, Rpp32f>)
                    return normalize_host_tensor(src, srcGenericDescPtr, dst, dstGenericDescPtr,
                                                 axisMask, meanTensor, stdDevTensor,
                                                 computeMeanStddev, scale, shift, roiTensor,
                                                 layoutParams, handle);
                else if constexpr (std::is_same_v<T, Rpp8s>)  // the HOST I8 kernel writes Rpp8u
                    return normalize_generic_host_tensor(
                        src, srcGenericDescPtr, reinterpret_cast<Rpp8u*>(dst), dstGenericDescPtr,
                        axisMask, meanTensor, stdDevTensor, computeMeanStddev, scale, shift,
                        roiTensor, layoutParams, handle);
                else
                    return normalize_generic_host_tensor(src, srcGenericDescPtr, dst,
                                                         dstGenericDescPtr, axisMask, meanTensor,
                                                         stdDevTensor, computeMeanStddev, scale,
                                                         shift, roiTensor, layoutParams, handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_normalize_tensor(
                    rpp::hip_ptr(src), srcGenericDescPtr, rpp::hip_ptr(dst), dstGenericDescPtr,
                    axisMask, meanTensor, stdDevTensor, computeMeanStddev, scale, shift, roiTensor,
                    handle));
            });
    });
}

/******************** tensor_mean ********************/

RppStatus rppt_tensor_mean(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t tensorMeanArr,
                           Rpp32u tensorMeanArrLength, RpptROIPtr roiTensorPtrSrc,
                           RpptRoiType roiType, rppHandle_t rppHandle,
                           RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::ReductionSpec>(
        views, handle.GetBatchSize(), tensorMeanArrLength, roiTensorPtrSrc, roiType));
    return rpp::dispatch_dtypes<rpp::ReductionSpec>(views, [&](auto s) {
        using T = typename decltype(s)::type;
        using Acc [[maybe_unused]] =
            std::conditional_t<std::is_same_v<T, Rpp8u>, Rpp32u,
                               std::conditional_t<std::is_same_v<T, Rpp8s>, Rpp32s, float>>;
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* meanArr = static_cast<Rpp32f*>(tensorMeanArr);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return tensor_mean_host(src, srcDescPtr, meanArr, roiTensorPtrSrc, roiType,
                                        get_layout_params(srcDescPtr->layout, srcDescPtr->c),
                                        handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_tensor_mean<rpp::hip_type_t<T>, Acc>(
                    rpp::hip_ptr(src), srcDescPtr, meanArr, roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** tensor_stddev ********************/

RppStatus rppt_tensor_stddev(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t tensorStddevArr,
                             Rpp32u tensorStddevArrLength, Rpp32f* meanTensor,
                             RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType, rppHandle_t rppHandle,
                             RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::ReductionSpec>(
        views, handle.GetBatchSize(), tensorStddevArrLength, roiTensorPtrSrc, roiType));
    return rpp::dispatch_dtypes<rpp::ReductionSpec>(views, [&](auto s) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* stddevArr = static_cast<Rpp32f*>(tensorStddevArr);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return tensor_stddev_host(
                    src, srcDescPtr, stddevArr, meanTensor, roiTensorPtrSrc, roiType,
                    get_layout_params(srcDescPtr->layout, srcDescPtr->c), handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_tensor_stddev(rpp::hip_ptr(src), srcDescPtr, stddevArr,
                                                           meanTensor, roiTensorPtrSrc, roiType,
                                                           handle));
            });
    });
}

/******************** threshold ********************/

RppStatus rppt_threshold(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                         RpptDescPtr dstDescPtr, Rpp32f* minTensor, Rpp32f* maxTensor,
                         RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType, rppHandle_t rppHandle,
                         RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::ThresholdSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::ThresholdSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return threshold_host_tensor(src, srcDescPtr, dst, dstDescPtr, minTensor, maxTensor,
                                             roiTensorPtrSrc, roiType, handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_threshold_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr, minTensor,
                    maxTensor, roiTensorPtrSrc, roiType, handle));
            });
    });
}
