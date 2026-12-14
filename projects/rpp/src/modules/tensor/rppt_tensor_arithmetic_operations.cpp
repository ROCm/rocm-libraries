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

#include "rppt_tensor_arithmetic_operations.h"

#include "host_tensor_executors.hpp"
#include "rpp_dispatch.hpp"
#include "rppdefs.h"
#include "rppt_validate.hpp"
#include "spec/magnitude_spec.hpp"

#ifdef GPU_SUPPORT
#include "hip_tensor_executors.hpp"
#endif  // GPU_SUPPORT

/******************** fused_multiply_add_scalar ********************/

RppStatus rppt_fused_multiply_add_scalar(RppPtr_t srcPtr, RpptGenericDescPtr srcGenericDescPtr,
                                         RppPtr_t dstPtr, RpptGenericDescPtr dstGenericDescPtr,
                                         Rpp32f* mulTensor, Rpp32f* addTensor,
                                         RpptROI3DPtr roiGenericPtrSrc, RpptRoi3DType roiType,
                                         rppHandle_t rppHandle, RppBackend executionBackend) {
    if (srcGenericDescPtr->dataType != RpptDataType::F32) return RPP_ERROR_INVALID_SRC_DATATYPE;
    if (dstGenericDescPtr->dataType != RpptDataType::F32) return RPP_ERROR_INVALID_DST_DATATYPE;
    if ((srcGenericDescPtr->layout != RpptLayout::NCDHW) &&
        (srcGenericDescPtr->layout != RpptLayout::NDHWC))
        return RPP_ERROR_INVALID_SRC_LAYOUT;
    if ((dstGenericDescPtr->layout != RpptLayout::NCDHW) &&
        (dstGenericDescPtr->layout != RpptLayout::NDHWC))
        return RPP_ERROR_INVALID_DST_LAYOUT;
    if (srcGenericDescPtr->layout != dstGenericDescPtr->layout) return RPP_ERROR_INVALID_ARGUMENTS;
    rpp::Handle& handle = rpp::deref(rppHandle);
    [[maybe_unused]] RppBackend handleBackend = handle.GetBackend();

    if (executionBackend == RppBackend::RPP_HOST_BACKEND) {
        RppLayoutParams layoutParams;
        if ((srcGenericDescPtr->layout == RpptLayout::NCDHW) &&
            (dstGenericDescPtr->layout == RpptLayout::NCDHW))
            layoutParams = get_layout_params(srcGenericDescPtr->layout, srcGenericDescPtr->dims[1]);
        else if ((srcGenericDescPtr->layout == RpptLayout::NDHWC) &&
                 (dstGenericDescPtr->layout == RpptLayout::NDHWC))
            layoutParams = get_layout_params(srcGenericDescPtr->layout, srcGenericDescPtr->dims[4]);

        return fused_multiply_add_scalar_host_tensor(
            reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(srcPtr) +
                                      srcGenericDescPtr->offsetInBytes),
            srcGenericDescPtr,
            reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(dstPtr) +
                                      dstGenericDescPtr->offsetInBytes),
            dstGenericDescPtr, mulTensor, addTensor, roiGenericPtrSrc, roiType, layoutParams,
            handle);
    }
#ifdef GPU_SUPPORT
    else if ((handleBackend == RppBackend::RPP_HIP_BACKEND) &&
             (executionBackend == RppBackend::RPP_HIP_BACKEND)) {
        return hip_exec_fused_multiply_add_scalar_tensor(
            reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(srcPtr) +
                                      srcGenericDescPtr->offsetInBytes),
            srcGenericDescPtr,
            reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(dstPtr) +
                                      dstGenericDescPtr->offsetInBytes),
            dstGenericDescPtr, roiGenericPtrSrc, mulTensor, addTensor, roiType, handle);
    }
#endif
    return RPP_ERROR_INCOMPATIBLE_BACKEND;
}

/******************** add_scalar ********************/

RppStatus rppt_add_scalar(RppPtr_t srcPtr, RpptGenericDescPtr srcGenericDescPtr, RppPtr_t dstPtr,
                          RpptGenericDescPtr dstGenericDescPtr, Rpp32f* addTensor,
                          RpptROI3DPtr roiGenericPtrSrc, RpptRoi3DType roiType,
                          rppHandle_t rppHandle, RppBackend executionBackend) {
    if (srcGenericDescPtr->dataType != RpptDataType::F32) return RPP_ERROR_INVALID_SRC_DATATYPE;
    if (dstGenericDescPtr->dataType != RpptDataType::F32) return RPP_ERROR_INVALID_DST_DATATYPE;
    if ((srcGenericDescPtr->layout != RpptLayout::NCDHW) &&
        (srcGenericDescPtr->layout != RpptLayout::NDHWC))
        return RPP_ERROR_INVALID_SRC_LAYOUT;
    if ((dstGenericDescPtr->layout != RpptLayout::NCDHW) &&
        (dstGenericDescPtr->layout != RpptLayout::NDHWC))
        return RPP_ERROR_INVALID_DST_LAYOUT;
    if (srcGenericDescPtr->layout != dstGenericDescPtr->layout) return RPP_ERROR_INVALID_ARGUMENTS;
    rpp::Handle& handle = rpp::deref(rppHandle);
    [[maybe_unused]] RppBackend handleBackend = handle.GetBackend();

    if (executionBackend == RppBackend::RPP_HOST_BACKEND) {
        RppLayoutParams layoutParams;
        if ((srcGenericDescPtr->layout == RpptLayout::NCDHW) &&
            (dstGenericDescPtr->layout == RpptLayout::NCDHW))
            layoutParams = get_layout_params(srcGenericDescPtr->layout, srcGenericDescPtr->dims[1]);
        else if ((srcGenericDescPtr->layout == RpptLayout::NDHWC) &&
                 (dstGenericDescPtr->layout == RpptLayout::NDHWC))
            layoutParams = get_layout_params(srcGenericDescPtr->layout, srcGenericDescPtr->dims[4]);

        return add_scalar_host_tensor(reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(srcPtr) +
                                                                srcGenericDescPtr->offsetInBytes),
                                      srcGenericDescPtr,
                                      reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(dstPtr) +
                                                                dstGenericDescPtr->offsetInBytes),
                                      dstGenericDescPtr, addTensor, roiGenericPtrSrc, roiType,
                                      layoutParams, handle);
    }
#ifdef GPU_SUPPORT
    else if ((handleBackend == RppBackend::RPP_HIP_BACKEND) &&
             (executionBackend == RppBackend::RPP_HIP_BACKEND)) {
        return hip_exec_add_scalar_tensor(
            reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(srcPtr) +
                                      srcGenericDescPtr->offsetInBytes),
            srcGenericDescPtr,
            reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(dstPtr) +
                                      dstGenericDescPtr->offsetInBytes),
            dstGenericDescPtr, roiGenericPtrSrc, addTensor, roiType, handle);
    }
#endif
    return RPP_ERROR_INCOMPATIBLE_BACKEND;
}

/******************** subtract_scalar ********************/

RppStatus rppt_subtract_scalar(RppPtr_t srcPtr, RpptGenericDescPtr srcGenericDescPtr,
                               RppPtr_t dstPtr, RpptGenericDescPtr dstGenericDescPtr,
                               Rpp32f* subtractTensor, RpptROI3DPtr roiGenericPtrSrc,
                               RpptRoi3DType roiType, rppHandle_t rppHandle,
                               RppBackend executionBackend) {
    if (srcGenericDescPtr->dataType != RpptDataType::F32) return RPP_ERROR_INVALID_SRC_DATATYPE;
    if (dstGenericDescPtr->dataType != RpptDataType::F32) return RPP_ERROR_INVALID_DST_DATATYPE;
    if ((srcGenericDescPtr->layout != RpptLayout::NCDHW) &&
        (srcGenericDescPtr->layout != RpptLayout::NDHWC))
        return RPP_ERROR_INVALID_SRC_LAYOUT;
    if ((dstGenericDescPtr->layout != RpptLayout::NCDHW) &&
        (dstGenericDescPtr->layout != RpptLayout::NDHWC))
        return RPP_ERROR_INVALID_DST_LAYOUT;
    if (srcGenericDescPtr->layout != dstGenericDescPtr->layout) return RPP_ERROR_INVALID_ARGUMENTS;
    rpp::Handle& handle = rpp::deref(rppHandle);
    [[maybe_unused]] RppBackend handleBackend = handle.GetBackend();

    if (executionBackend == RppBackend::RPP_HOST_BACKEND) {
        RppLayoutParams layoutParams;
        if ((srcGenericDescPtr->layout == RpptLayout::NCDHW) &&
            (dstGenericDescPtr->layout == RpptLayout::NCDHW))
            layoutParams = get_layout_params(srcGenericDescPtr->layout, srcGenericDescPtr->dims[1]);
        else if ((srcGenericDescPtr->layout == RpptLayout::NDHWC) &&
                 (dstGenericDescPtr->layout == RpptLayout::NDHWC))
            layoutParams = get_layout_params(srcGenericDescPtr->layout, srcGenericDescPtr->dims[4]);

        return subtract_scalar_host_tensor(
            reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(srcPtr) +
                                      srcGenericDescPtr->offsetInBytes),
            srcGenericDescPtr,
            reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(dstPtr) +
                                      dstGenericDescPtr->offsetInBytes),
            dstGenericDescPtr, subtractTensor, roiGenericPtrSrc, roiType, layoutParams, handle);
    }
#ifdef GPU_SUPPORT
    else if ((handleBackend == RppBackend::RPP_HIP_BACKEND) &&
             (executionBackend == RppBackend::RPP_HIP_BACKEND)) {
        return hip_exec_subtract_scalar_tensor(
            reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(srcPtr) +
                                      srcGenericDescPtr->offsetInBytes),
            srcGenericDescPtr,
            reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(dstPtr) +
                                      dstGenericDescPtr->offsetInBytes),
            dstGenericDescPtr, roiGenericPtrSrc, subtractTensor, roiType, handle);
    }
#endif
    return RPP_ERROR_INCOMPATIBLE_BACKEND;
}

/******************** multiply_scalar ********************/

RppStatus rppt_multiply_scalar(RppPtr_t srcPtr, RpptGenericDescPtr srcGenericDescPtr,
                               RppPtr_t dstPtr, RpptGenericDescPtr dstGenericDescPtr,
                               Rpp32f* mulTensor, RpptROI3DPtr roiGenericPtrSrc,
                               RpptRoi3DType roiType, rppHandle_t rppHandle,
                               RppBackend executionBackend) {
    if (srcGenericDescPtr->dataType != RpptDataType::F32) return RPP_ERROR_INVALID_SRC_DATATYPE;
    if (dstGenericDescPtr->dataType != RpptDataType::F32) return RPP_ERROR_INVALID_DST_DATATYPE;
    if ((srcGenericDescPtr->layout != RpptLayout::NCDHW) &&
        (srcGenericDescPtr->layout != RpptLayout::NDHWC))
        return RPP_ERROR_INVALID_SRC_LAYOUT;
    if ((dstGenericDescPtr->layout != RpptLayout::NCDHW) &&
        (dstGenericDescPtr->layout != RpptLayout::NDHWC))
        return RPP_ERROR_INVALID_DST_LAYOUT;
    if (srcGenericDescPtr->layout != dstGenericDescPtr->layout) return RPP_ERROR_INVALID_ARGUMENTS;
    rpp::Handle& handle = rpp::deref(rppHandle);
    [[maybe_unused]] RppBackend handleBackend = handle.GetBackend();

    if (executionBackend == RppBackend::RPP_HOST_BACKEND) {
        RppLayoutParams layoutParams;
        if ((srcGenericDescPtr->layout == RpptLayout::NCDHW) &&
            (dstGenericDescPtr->layout == RpptLayout::NCDHW))
            layoutParams = get_layout_params(srcGenericDescPtr->layout, srcGenericDescPtr->dims[1]);
        else if ((srcGenericDescPtr->layout == RpptLayout::NDHWC) &&
                 (dstGenericDescPtr->layout == RpptLayout::NDHWC))
            layoutParams = get_layout_params(srcGenericDescPtr->layout, srcGenericDescPtr->dims[4]);

        return multiply_scalar_host_tensor(
            reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(srcPtr) +
                                      srcGenericDescPtr->offsetInBytes),
            srcGenericDescPtr,
            reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(dstPtr) +
                                      dstGenericDescPtr->offsetInBytes),
            dstGenericDescPtr, mulTensor, roiGenericPtrSrc, roiType, layoutParams, handle);
    }
#ifdef GPU_SUPPORT
    else if ((handleBackend == RppBackend::RPP_HIP_BACKEND) &&
             (executionBackend == RppBackend::RPP_HIP_BACKEND)) {
        return hip_exec_multiply_scalar_tensor(
            reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(srcPtr) +
                                      srcGenericDescPtr->offsetInBytes),
            srcGenericDescPtr,
            reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(dstPtr) +
                                      dstGenericDescPtr->offsetInBytes),
            dstGenericDescPtr, roiGenericPtrSrc, mulTensor, roiType, handle);
    }
#endif
    return RPP_ERROR_INCOMPATIBLE_BACKEND;
}

/******************** magnitude ********************/

RppStatus rppt_magnitude(RppPtr_t srcPtr1, RppPtr_t srcPtr2, RpptDescPtr srcDescPtr,
                         RppPtr_t dstPtr, RpptDescPtr dstDescPtr, RpptROIPtr roiTensorPtrSrc,
                         RpptRoiType roiType, rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::MagnitudeSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::MagnitudeSpec>(views, [&](auto s, auto d) {
        auto* src1 = rpp::tensor_ptr(srcPtr1, srcDescPtr, s);
        auto* src2 = rpp::tensor_ptr(srcPtr2, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return magnitude_host_tensor(src1, src2, srcDescPtr, dst, dstDescPtr,
                                             roiTensorPtrSrc, roiType, handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_magnitude_tensor(
                    rpp::hip_ptr(src1), rpp::hip_ptr(src2), srcDescPtr, rpp::hip_ptr(dst),
                    dstDescPtr, roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** log ********************/

RppStatus rppt_log(RppPtr_t srcPtr, RpptGenericDescPtr srcGenericDescPtr, RppPtr_t dstPtr,
                   RpptGenericDescPtr dstGenericDescPtr, Rpp32u* roiTensor, rppHandle_t rppHandle,
                   RppBackend executionBackend) {
    // Supported datatype combinations are u8->f32, i8->f32, f16->f16 and f32->f32. Validate both
    // descriptors up front, so that an unsupported source type reports
    // RPP_ERROR_INVALID_SRC_DATATYPE instead of the RPP_ERROR_INVALID_DST_DATATYPE the dispatch
    // fallthrough below would otherwise return.
    if ((srcGenericDescPtr->dataType != RpptDataType::U8) &&
        (srcGenericDescPtr->dataType != RpptDataType::I8) &&
        (srcGenericDescPtr->dataType != RpptDataType::F16) &&
        (srcGenericDescPtr->dataType != RpptDataType::F32))
        return RPP_ERROR_INVALID_SRC_DATATYPE;
    RpptDataType expectedDstDataType =
        (srcGenericDescPtr->dataType == RpptDataType::F16) ? RpptDataType::F16 : RpptDataType::F32;
    if (dstGenericDescPtr->dataType != expectedDstDataType) return RPP_ERROR_INVALID_DST_DATATYPE;
    rpp::Handle& handle = rpp::deref(rppHandle);
    [[maybe_unused]] RppBackend handleBackend = handle.GetBackend();

    if (executionBackend == RppBackend::RPP_HOST_BACKEND) {
        if ((srcGenericDescPtr->dataType == RpptDataType::U8) &&
            (dstGenericDescPtr->dataType == RpptDataType::F32)) {
            return log_generic_host_tensor(
                static_cast<Rpp8u*>(srcPtr) + srcGenericDescPtr->offsetInBytes, srcGenericDescPtr,
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, roiTensor, handle);
        } else if ((srcGenericDescPtr->dataType == RpptDataType::F16) &&
                   (dstGenericDescPtr->dataType == RpptDataType::F16)) {
            return log_generic_host_tensor(
                reinterpret_cast<Rpp16f*>(static_cast<Rpp8u*>(srcPtr) +
                                          srcGenericDescPtr->offsetInBytes),
                srcGenericDescPtr,
                reinterpret_cast<Rpp16f*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, roiTensor, handle);
        } else if ((srcGenericDescPtr->dataType == RpptDataType::F32) &&
                   (dstGenericDescPtr->dataType == RpptDataType::F32)) {
            return log_generic_host_tensor(
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(srcPtr) +
                                          srcGenericDescPtr->offsetInBytes),
                srcGenericDescPtr,
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, roiTensor, handle);
        } else if ((srcGenericDescPtr->dataType == RpptDataType::I8) &&
                   (dstGenericDescPtr->dataType == RpptDataType::F32)) {
            return log_generic_host_tensor(
                static_cast<Rpp8s*>(srcPtr) + srcGenericDescPtr->offsetInBytes, srcGenericDescPtr,
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8s*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, roiTensor, handle);
        } else {
            return RPP_ERROR_INVALID_DST_DATATYPE;
        }
    }
#ifdef GPU_SUPPORT
    else if ((handleBackend == RppBackend::RPP_HIP_BACKEND) &&
             (executionBackend == RppBackend::RPP_HIP_BACKEND)) {
        if ((srcGenericDescPtr->dataType == RpptDataType::U8) &&
            (dstGenericDescPtr->dataType == RpptDataType::F32)) {
            return hip_exec_log_generic_tensor(
                static_cast<Rpp8u*>(srcPtr) + srcGenericDescPtr->offsetInBytes, srcGenericDescPtr,
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, roiTensor, handle);
        } else if ((srcGenericDescPtr->dataType == RpptDataType::F16) &&
                   (dstGenericDescPtr->dataType == RpptDataType::F16)) {
            return hip_exec_log_generic_tensor(
                reinterpret_cast<half*>(static_cast<Rpp8u*>(srcPtr) +
                                        srcGenericDescPtr->offsetInBytes),
                srcGenericDescPtr,
                reinterpret_cast<half*>(static_cast<Rpp8u*>(dstPtr) +
                                        dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, roiTensor, handle);
        } else if ((srcGenericDescPtr->dataType == RpptDataType::F32) &&
                   (dstGenericDescPtr->dataType == RpptDataType::F32)) {
            return hip_exec_log_generic_tensor(
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(srcPtr) +
                                          srcGenericDescPtr->offsetInBytes),
                srcGenericDescPtr,
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, roiTensor, handle);
        } else if ((srcGenericDescPtr->dataType == RpptDataType::I8) &&
                   (dstGenericDescPtr->dataType == RpptDataType::F32)) {
            return hip_exec_log_generic_tensor(
                static_cast<Rpp8s*>(srcPtr) + srcGenericDescPtr->offsetInBytes, srcGenericDescPtr,
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8s*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, roiTensor, handle);
        } else {
            return RPP_ERROR_INVALID_DST_DATATYPE;
        }
    }
#endif
    return RPP_ERROR_INCOMPATIBLE_BACKEND;
}

/******************** log1p ********************/

RppStatus rppt_log1p(RppPtr_t srcPtr, RpptGenericDescPtr srcGenericDescPtr, RppPtr_t dstPtr,
                     RpptGenericDescPtr dstGenericDescPtr, Rpp32u* roiTensor, rppHandle_t rppHandle,
                     RppBackend executionBackend) {
    if (srcGenericDescPtr->dataType != RpptDataType::I16) return RPP_ERROR_INVALID_SRC_DATATYPE;
    if (dstGenericDescPtr->dataType != RpptDataType::F32) return RPP_ERROR_INVALID_DST_DATATYPE;
    rpp::Handle& handle = rpp::deref(rppHandle);
    [[maybe_unused]] RppBackend handleBackend = handle.GetBackend();

    if (executionBackend == RppBackend::RPP_HOST_BACKEND) {
        return log1p_host_tensor(static_cast<Rpp16s*>(srcPtr) + srcGenericDescPtr->offsetInBytes,
                                 srcGenericDescPtr,
                                 reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(dstPtr) +
                                                           dstGenericDescPtr->offsetInBytes),
                                 dstGenericDescPtr, roiTensor, handle);
    }
#ifdef GPU_SUPPORT
    else if ((handleBackend == RppBackend::RPP_HIP_BACKEND) &&
             (executionBackend == RppBackend::RPP_HIP_BACKEND)) {
        return hip_exec_log1p_i16_f32_tensor(
            static_cast<Rpp16s*>(srcPtr) + srcGenericDescPtr->offsetInBytes, srcGenericDescPtr,
            reinterpret_cast<Rpp32f*>(static_cast<Rpp16s*>(dstPtr) +
                                      dstGenericDescPtr->offsetInBytes),
            dstGenericDescPtr, roiTensor, handle);
    }
#endif
    return RPP_ERROR_INCOMPATIBLE_BACKEND;
}

/******************** tensor_add_tensor ********************/

RppStatus rppt_tensor_add_tensor(RppPtr_t srcPtr1, RppPtr_t srcPtr2,
                                 RpptGenericDescPtr srcPtr1GenericDescPtr,
                                 RpptGenericDescPtr srcPtr2GenericDescPtr, RppPtr_t dstPtr,
                                 RpptGenericDescPtr dstGenericDescPtr,
                                 RpptBroadcastMode broadcastMode, Rpp32u* roiTensorSrc1,
                                 Rpp32u* roiTensorSrc2, rppHandle_t rppHandle,
                                 RppBackend executionBackend) {
    if (srcPtr1GenericDescPtr->dataType != srcPtr2GenericDescPtr->dataType)
        return RPP_ERROR_INVALID_SRC_DATATYPE;
    if (srcPtr1GenericDescPtr->dataType != dstGenericDescPtr->dataType)
        return RPP_ERROR_INVALID_SRC_OR_DST_DATATYPE;

    if (executionBackend == RppBackend::RPP_HOST_BACKEND) {
        if ((srcPtr1GenericDescPtr->dataType == RpptDataType::F32) &&
            (dstGenericDescPtr->dataType == RpptDataType::F32)) {
            return tensor_binary_op_dispatch_host_tensor(
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_ADD, broadcastMode, roiTensorSrc1, roiTensorSrc2,
                rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::U8) &&
                   (dstGenericDescPtr->dataType == RpptDataType::U8)) {
            return tensor_binary_bitwise_op_dispatch_int_host_tensor(
                static_cast<Rpp8u*>(srcPtr1) + srcPtr1GenericDescPtr->offsetInBytes,
                static_cast<Rpp8u*>(srcPtr2) + srcPtr2GenericDescPtr->offsetInBytes,
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                static_cast<Rpp8u*>(dstPtr) + dstGenericDescPtr->offsetInBytes, dstGenericDescPtr,
                RPP_TENSOR_OP_ADD, broadcastMode, roiTensorSrc1, roiTensorSrc2,
                rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::I8) &&
                   (dstGenericDescPtr->dataType == RpptDataType::I8)) {
            return tensor_binary_bitwise_op_dispatch_int_host_tensor(
                static_cast<Rpp8s*>(srcPtr1) + srcPtr1GenericDescPtr->offsetInBytes,
                static_cast<Rpp8s*>(srcPtr2) + srcPtr2GenericDescPtr->offsetInBytes,
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                static_cast<Rpp8s*>(dstPtr) + dstGenericDescPtr->offsetInBytes, dstGenericDescPtr,
                RPP_TENSOR_OP_ADD, broadcastMode, roiTensorSrc1, roiTensorSrc2,
                rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::U16) &&
                   (dstGenericDescPtr->dataType == RpptDataType::U16)) {
            return tensor_binary_bitwise_op_dispatch_int_host_tensor(
                reinterpret_cast<Rpp16u*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp16u*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp16u*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_ADD, broadcastMode, roiTensorSrc1, roiTensorSrc2,
                rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::I16) &&
                   (dstGenericDescPtr->dataType == RpptDataType::I16)) {
            return tensor_binary_bitwise_op_dispatch_int_host_tensor(
                reinterpret_cast<Rpp16s*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp16s*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp16s*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_ADD, broadcastMode, roiTensorSrc1, roiTensorSrc2,
                rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::U32) &&
                   (dstGenericDescPtr->dataType == RpptDataType::U32)) {
            return tensor_binary_bitwise_op_dispatch_int_host_tensor(
                reinterpret_cast<Rpp32u*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp32u*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp32u*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_ADD, broadcastMode, roiTensorSrc1, roiTensorSrc2,
                rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::I32) &&
                   (dstGenericDescPtr->dataType == RpptDataType::I32)) {
            return tensor_binary_bitwise_op_dispatch_int_host_tensor(
                reinterpret_cast<Rpp32s*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp32s*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp32s*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_ADD, broadcastMode, roiTensorSrc1, roiTensorSrc2,
                rpp::deref(rppHandle));
        } else {
            return RPP_ERROR_INVALID_SRC_OR_DST_DATATYPE;
        }
    }
#ifdef GPU_SUPPORT
    else if (executionBackend == RppBackend::RPP_HIP_BACKEND) {
        if ((srcPtr1GenericDescPtr->dataType == RpptDataType::U8) &&
            (dstGenericDescPtr->dataType == RpptDataType::U8)) {
            return tensor_binary_arithmetic_op_dispatch_gpu_tensor(
                static_cast<Rpp8u*>(srcPtr1) + srcPtr1GenericDescPtr->offsetInBytes,
                static_cast<Rpp8u*>(srcPtr2) + srcPtr2GenericDescPtr->offsetInBytes,
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                static_cast<Rpp8u*>(dstPtr) + dstGenericDescPtr->offsetInBytes, dstGenericDescPtr,
                RPP_TENSOR_OP_ADD, broadcastMode, roiTensorSrc1, roiTensorSrc2,
                rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::I8) &&
                   (dstGenericDescPtr->dataType == RpptDataType::I8)) {
            return tensor_binary_arithmetic_op_dispatch_gpu_tensor(
                static_cast<Rpp8s*>(srcPtr1) + srcPtr1GenericDescPtr->offsetInBytes,
                static_cast<Rpp8s*>(srcPtr2) + srcPtr2GenericDescPtr->offsetInBytes,
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                static_cast<Rpp8s*>(dstPtr) + dstGenericDescPtr->offsetInBytes, dstGenericDescPtr,
                RPP_TENSOR_OP_ADD, broadcastMode, roiTensorSrc1, roiTensorSrc2,
                rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::U16) &&
                   (dstGenericDescPtr->dataType == RpptDataType::U16)) {
            return tensor_binary_arithmetic_op_dispatch_gpu_tensor(
                reinterpret_cast<Rpp16u*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp16u*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp16u*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_ADD, broadcastMode, roiTensorSrc1, roiTensorSrc2,
                rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::I16) &&
                   (dstGenericDescPtr->dataType == RpptDataType::I16)) {
            return tensor_binary_arithmetic_op_dispatch_gpu_tensor(
                reinterpret_cast<Rpp16s*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp16s*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp16s*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_ADD, broadcastMode, roiTensorSrc1, roiTensorSrc2,
                rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::U32) &&
                   (dstGenericDescPtr->dataType == RpptDataType::U32)) {
            return tensor_binary_arithmetic_op_dispatch_gpu_tensor(
                reinterpret_cast<Rpp32u*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp32u*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp32u*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_ADD, broadcastMode, roiTensorSrc1, roiTensorSrc2,
                rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::I32) &&
                   (dstGenericDescPtr->dataType == RpptDataType::I32)) {
            return tensor_binary_arithmetic_op_dispatch_gpu_tensor(
                reinterpret_cast<Rpp32s*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp32s*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp32s*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_ADD, broadcastMode, roiTensorSrc1, roiTensorSrc2,
                rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::F32) &&
                   (dstGenericDescPtr->dataType == RpptDataType::F32)) {
            return tensor_binary_arithmetic_op_dispatch_gpu_tensor(
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_ADD, broadcastMode, roiTensorSrc1, roiTensorSrc2,
                rpp::deref(rppHandle));
        } else {
            return RPP_ERROR_INVALID_SRC_OR_DST_DATATYPE;
        }
    }
#endif
    return RPP_ERROR_INCOMPATIBLE_BACKEND;
}

/******************** tensor_subtract_tensor ********************/

RppStatus rppt_tensor_subtract_tensor(RppPtr_t srcPtr1, RppPtr_t srcPtr2,
                                      RpptGenericDescPtr srcPtr1GenericDescPtr,
                                      RpptGenericDescPtr srcPtr2GenericDescPtr, RppPtr_t dstPtr,
                                      RpptGenericDescPtr dstGenericDescPtr,
                                      RpptBroadcastMode broadcastMode, Rpp32u* roiTensorSrc1,
                                      Rpp32u* roiTensorSrc2, rppHandle_t rppHandle,
                                      RppBackend executionBackend) {
    if (srcPtr1GenericDescPtr->dataType != srcPtr2GenericDescPtr->dataType)
        return RPP_ERROR_INVALID_SRC_DATATYPE;
    if (srcPtr1GenericDescPtr->dataType != dstGenericDescPtr->dataType)
        return RPP_ERROR_INVALID_SRC_OR_DST_DATATYPE;

    if (executionBackend == RppBackend::RPP_HOST_BACKEND) {
        if ((srcPtr1GenericDescPtr->dataType == RpptDataType::F32) &&
            (dstGenericDescPtr->dataType == RpptDataType::F32)) {
            return tensor_binary_op_dispatch_host_tensor(
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_SUBTRACT, broadcastMode, roiTensorSrc1,
                roiTensorSrc2, rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::U8) &&
                   (dstGenericDescPtr->dataType == RpptDataType::U8)) {
            return tensor_binary_bitwise_op_dispatch_int_host_tensor(
                static_cast<Rpp8u*>(srcPtr1) + srcPtr1GenericDescPtr->offsetInBytes,
                static_cast<Rpp8u*>(srcPtr2) + srcPtr2GenericDescPtr->offsetInBytes,
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                static_cast<Rpp8u*>(dstPtr) + dstGenericDescPtr->offsetInBytes, dstGenericDescPtr,
                RPP_TENSOR_OP_SUBTRACT, broadcastMode, roiTensorSrc1, roiTensorSrc2,
                rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::I8) &&
                   (dstGenericDescPtr->dataType == RpptDataType::I8)) {
            return tensor_binary_bitwise_op_dispatch_int_host_tensor(
                static_cast<Rpp8s*>(srcPtr1) + srcPtr1GenericDescPtr->offsetInBytes,
                static_cast<Rpp8s*>(srcPtr2) + srcPtr2GenericDescPtr->offsetInBytes,
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                static_cast<Rpp8s*>(dstPtr) + dstGenericDescPtr->offsetInBytes, dstGenericDescPtr,
                RPP_TENSOR_OP_SUBTRACT, broadcastMode, roiTensorSrc1, roiTensorSrc2,
                rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::U16) &&
                   (dstGenericDescPtr->dataType == RpptDataType::U16)) {
            return tensor_binary_bitwise_op_dispatch_int_host_tensor(
                reinterpret_cast<Rpp16u*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp16u*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp16u*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_SUBTRACT, broadcastMode, roiTensorSrc1,
                roiTensorSrc2, rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::I16) &&
                   (dstGenericDescPtr->dataType == RpptDataType::I16)) {
            return tensor_binary_bitwise_op_dispatch_int_host_tensor(
                reinterpret_cast<Rpp16s*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp16s*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp16s*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_SUBTRACT, broadcastMode, roiTensorSrc1,
                roiTensorSrc2, rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::U32) &&
                   (dstGenericDescPtr->dataType == RpptDataType::U32)) {
            return tensor_binary_bitwise_op_dispatch_int_host_tensor(
                reinterpret_cast<Rpp32u*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp32u*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp32u*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_SUBTRACT, broadcastMode, roiTensorSrc1,
                roiTensorSrc2, rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::I32) &&
                   (dstGenericDescPtr->dataType == RpptDataType::I32)) {
            return tensor_binary_bitwise_op_dispatch_int_host_tensor(
                reinterpret_cast<Rpp32s*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp32s*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp32s*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_SUBTRACT, broadcastMode, roiTensorSrc1,
                roiTensorSrc2, rpp::deref(rppHandle));
        } else {
            return RPP_ERROR_INVALID_SRC_OR_DST_DATATYPE;
        }
    }
#ifdef GPU_SUPPORT
    else if (executionBackend == RppBackend::RPP_HIP_BACKEND) {
        if ((srcPtr1GenericDescPtr->dataType == RpptDataType::U8) &&
            (dstGenericDescPtr->dataType == RpptDataType::U8)) {
            return tensor_binary_arithmetic_op_dispatch_gpu_tensor(
                static_cast<Rpp8u*>(srcPtr1) + srcPtr1GenericDescPtr->offsetInBytes,
                static_cast<Rpp8u*>(srcPtr2) + srcPtr2GenericDescPtr->offsetInBytes,
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                static_cast<Rpp8u*>(dstPtr) + dstGenericDescPtr->offsetInBytes, dstGenericDescPtr,
                RPP_TENSOR_OP_SUBTRACT, broadcastMode, roiTensorSrc1, roiTensorSrc2,
                rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::I8) &&
                   (dstGenericDescPtr->dataType == RpptDataType::I8)) {
            return tensor_binary_arithmetic_op_dispatch_gpu_tensor(
                static_cast<Rpp8s*>(srcPtr1) + srcPtr1GenericDescPtr->offsetInBytes,
                static_cast<Rpp8s*>(srcPtr2) + srcPtr2GenericDescPtr->offsetInBytes,
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                static_cast<Rpp8s*>(dstPtr) + dstGenericDescPtr->offsetInBytes, dstGenericDescPtr,
                RPP_TENSOR_OP_SUBTRACT, broadcastMode, roiTensorSrc1, roiTensorSrc2,
                rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::U16) &&
                   (dstGenericDescPtr->dataType == RpptDataType::U16)) {
            return tensor_binary_arithmetic_op_dispatch_gpu_tensor(
                reinterpret_cast<Rpp16u*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp16u*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp16u*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_SUBTRACT, broadcastMode, roiTensorSrc1,
                roiTensorSrc2, rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::I16) &&
                   (dstGenericDescPtr->dataType == RpptDataType::I16)) {
            return tensor_binary_arithmetic_op_dispatch_gpu_tensor(
                reinterpret_cast<Rpp16s*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp16s*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp16s*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_SUBTRACT, broadcastMode, roiTensorSrc1,
                roiTensorSrc2, rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::U32) &&
                   (dstGenericDescPtr->dataType == RpptDataType::U32)) {
            return tensor_binary_arithmetic_op_dispatch_gpu_tensor(
                reinterpret_cast<Rpp32u*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp32u*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp32u*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_SUBTRACT, broadcastMode, roiTensorSrc1,
                roiTensorSrc2, rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::I32) &&
                   (dstGenericDescPtr->dataType == RpptDataType::I32)) {
            return tensor_binary_arithmetic_op_dispatch_gpu_tensor(
                reinterpret_cast<Rpp32s*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp32s*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp32s*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_SUBTRACT, broadcastMode, roiTensorSrc1,
                roiTensorSrc2, rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::F32) &&
                   (dstGenericDescPtr->dataType == RpptDataType::F32)) {
            return tensor_binary_arithmetic_op_dispatch_gpu_tensor(
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_SUBTRACT, broadcastMode, roiTensorSrc1,
                roiTensorSrc2, rpp::deref(rppHandle));
        } else {
            return RPP_ERROR_INVALID_SRC_OR_DST_DATATYPE;
        }
    }
#endif
    return RPP_ERROR_INCOMPATIBLE_BACKEND;
}

/******************** tensor_multiply_tensor ********************/

RppStatus rppt_tensor_multiply_tensor(RppPtr_t srcPtr1, RppPtr_t srcPtr2,
                                      RpptGenericDescPtr srcPtr1GenericDescPtr,
                                      RpptGenericDescPtr srcPtr2GenericDescPtr, RppPtr_t dstPtr,
                                      RpptGenericDescPtr dstGenericDescPtr,
                                      RpptBroadcastMode broadcastMode, Rpp32u* roiTensorSrc1,
                                      Rpp32u* roiTensorSrc2, rppHandle_t rppHandle,
                                      RppBackend executionBackend) {
    if (srcPtr1GenericDescPtr->dataType != srcPtr2GenericDescPtr->dataType)
        return RPP_ERROR_INVALID_SRC_DATATYPE;
    if (srcPtr1GenericDescPtr->dataType != dstGenericDescPtr->dataType)
        return RPP_ERROR_INVALID_SRC_OR_DST_DATATYPE;

    if (executionBackend == RppBackend::RPP_HOST_BACKEND) {
        if ((srcPtr1GenericDescPtr->dataType == RpptDataType::F32) &&
            (dstGenericDescPtr->dataType == RpptDataType::F32)) {
            return tensor_binary_op_dispatch_host_tensor(
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_MULTIPLY, broadcastMode, roiTensorSrc1,
                roiTensorSrc2, rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::U8) &&
                   (dstGenericDescPtr->dataType == RpptDataType::U8)) {
            return tensor_binary_bitwise_op_dispatch_int_host_tensor(
                static_cast<Rpp8u*>(srcPtr1) + srcPtr1GenericDescPtr->offsetInBytes,
                static_cast<Rpp8u*>(srcPtr2) + srcPtr2GenericDescPtr->offsetInBytes,
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                static_cast<Rpp8u*>(dstPtr) + dstGenericDescPtr->offsetInBytes, dstGenericDescPtr,
                RPP_TENSOR_OP_MULTIPLY, broadcastMode, roiTensorSrc1, roiTensorSrc2,
                rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::I8) &&
                   (dstGenericDescPtr->dataType == RpptDataType::I8)) {
            return tensor_binary_bitwise_op_dispatch_int_host_tensor(
                static_cast<Rpp8s*>(srcPtr1) + srcPtr1GenericDescPtr->offsetInBytes,
                static_cast<Rpp8s*>(srcPtr2) + srcPtr2GenericDescPtr->offsetInBytes,
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                static_cast<Rpp8s*>(dstPtr) + dstGenericDescPtr->offsetInBytes, dstGenericDescPtr,
                RPP_TENSOR_OP_MULTIPLY, broadcastMode, roiTensorSrc1, roiTensorSrc2,
                rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::U16) &&
                   (dstGenericDescPtr->dataType == RpptDataType::U16)) {
            return tensor_binary_bitwise_op_dispatch_int_host_tensor(
                reinterpret_cast<Rpp16u*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp16u*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp16u*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_MULTIPLY, broadcastMode, roiTensorSrc1,
                roiTensorSrc2, rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::I16) &&
                   (dstGenericDescPtr->dataType == RpptDataType::I16)) {
            return tensor_binary_bitwise_op_dispatch_int_host_tensor(
                reinterpret_cast<Rpp16s*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp16s*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp16s*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_MULTIPLY, broadcastMode, roiTensorSrc1,
                roiTensorSrc2, rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::U32) &&
                   (dstGenericDescPtr->dataType == RpptDataType::U32)) {
            return tensor_binary_bitwise_op_dispatch_int_host_tensor(
                reinterpret_cast<Rpp32u*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp32u*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp32u*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_MULTIPLY, broadcastMode, roiTensorSrc1,
                roiTensorSrc2, rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::I32) &&
                   (dstGenericDescPtr->dataType == RpptDataType::I32)) {
            return tensor_binary_bitwise_op_dispatch_int_host_tensor(
                reinterpret_cast<Rpp32s*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp32s*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp32s*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_MULTIPLY, broadcastMode, roiTensorSrc1,
                roiTensorSrc2, rpp::deref(rppHandle));
        } else {
            return RPP_ERROR_INVALID_SRC_OR_DST_DATATYPE;
        }
    }
#ifdef GPU_SUPPORT
    else if (executionBackend == RppBackend::RPP_HIP_BACKEND) {
        if ((srcPtr1GenericDescPtr->dataType == RpptDataType::U8) &&
            (dstGenericDescPtr->dataType == RpptDataType::U8)) {
            return tensor_binary_arithmetic_op_dispatch_gpu_tensor(
                static_cast<Rpp8u*>(srcPtr1) + srcPtr1GenericDescPtr->offsetInBytes,
                static_cast<Rpp8u*>(srcPtr2) + srcPtr2GenericDescPtr->offsetInBytes,
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                static_cast<Rpp8u*>(dstPtr) + dstGenericDescPtr->offsetInBytes, dstGenericDescPtr,
                RPP_TENSOR_OP_MULTIPLY, broadcastMode, roiTensorSrc1, roiTensorSrc2,
                rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::I8) &&
                   (dstGenericDescPtr->dataType == RpptDataType::I8)) {
            return tensor_binary_arithmetic_op_dispatch_gpu_tensor(
                static_cast<Rpp8s*>(srcPtr1) + srcPtr1GenericDescPtr->offsetInBytes,
                static_cast<Rpp8s*>(srcPtr2) + srcPtr2GenericDescPtr->offsetInBytes,
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                static_cast<Rpp8s*>(dstPtr) + dstGenericDescPtr->offsetInBytes, dstGenericDescPtr,
                RPP_TENSOR_OP_MULTIPLY, broadcastMode, roiTensorSrc1, roiTensorSrc2,
                rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::U16) &&
                   (dstGenericDescPtr->dataType == RpptDataType::U16)) {
            return tensor_binary_arithmetic_op_dispatch_gpu_tensor(
                reinterpret_cast<Rpp16u*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp16u*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp16u*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_MULTIPLY, broadcastMode, roiTensorSrc1,
                roiTensorSrc2, rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::I16) &&
                   (dstGenericDescPtr->dataType == RpptDataType::I16)) {
            return tensor_binary_arithmetic_op_dispatch_gpu_tensor(
                reinterpret_cast<Rpp16s*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp16s*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp16s*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_MULTIPLY, broadcastMode, roiTensorSrc1,
                roiTensorSrc2, rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::U32) &&
                   (dstGenericDescPtr->dataType == RpptDataType::U32)) {
            return tensor_binary_arithmetic_op_dispatch_gpu_tensor(
                reinterpret_cast<Rpp32u*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp32u*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp32u*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_MULTIPLY, broadcastMode, roiTensorSrc1,
                roiTensorSrc2, rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::I32) &&
                   (dstGenericDescPtr->dataType == RpptDataType::I32)) {
            return tensor_binary_arithmetic_op_dispatch_gpu_tensor(
                reinterpret_cast<Rpp32s*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp32s*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp32s*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_MULTIPLY, broadcastMode, roiTensorSrc1,
                roiTensorSrc2, rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::F32) &&
                   (dstGenericDescPtr->dataType == RpptDataType::F32)) {
            return tensor_binary_arithmetic_op_dispatch_gpu_tensor(
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_MULTIPLY, broadcastMode, roiTensorSrc1,
                roiTensorSrc2, rpp::deref(rppHandle));
        } else {
            return RPP_ERROR_INVALID_SRC_OR_DST_DATATYPE;
        }
    }
#endif
    return RPP_ERROR_INCOMPATIBLE_BACKEND;
}

/******************** tensor_divide_tensor ********************/

RppStatus rppt_tensor_divide_tensor(RppPtr_t srcPtr1, RppPtr_t srcPtr2,
                                    RpptGenericDescPtr srcPtr1GenericDescPtr,
                                    RpptGenericDescPtr srcPtr2GenericDescPtr, RppPtr_t dstPtr,
                                    RpptGenericDescPtr dstGenericDescPtr,
                                    RpptBroadcastMode broadcastMode, Rpp32u* roiTensorSrc1,
                                    Rpp32u* roiTensorSrc2, rppHandle_t rppHandle,
                                    RppBackend executionBackend) {
    if (srcPtr1GenericDescPtr->dataType != srcPtr2GenericDescPtr->dataType)
        return RPP_ERROR_INVALID_SRC_DATATYPE;

    if (executionBackend == RppBackend::RPP_HOST_BACKEND) {
        if ((srcPtr1GenericDescPtr->dataType == RpptDataType::F32) &&
            (dstGenericDescPtr->dataType == RpptDataType::F32)) {
            return tensor_binary_op_dispatch_host_tensor(
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_DIVIDE, broadcastMode, roiTensorSrc1,
                roiTensorSrc2, rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::U8) &&
                   (dstGenericDescPtr->dataType == RpptDataType::F32)) {
            return tensor_binary_bitwise_op_dispatch_int_host_tensor(
                static_cast<Rpp8u*>(srcPtr1) + srcPtr1GenericDescPtr->offsetInBytes,
                static_cast<Rpp8u*>(srcPtr2) + srcPtr2GenericDescPtr->offsetInBytes,
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_DIVIDE, broadcastMode, roiTensorSrc1,
                roiTensorSrc2, rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::I8) &&
                   (dstGenericDescPtr->dataType == RpptDataType::F32)) {
            return tensor_binary_bitwise_op_dispatch_int_host_tensor(
                static_cast<Rpp8s*>(srcPtr1) + srcPtr1GenericDescPtr->offsetInBytes,
                static_cast<Rpp8s*>(srcPtr2) + srcPtr2GenericDescPtr->offsetInBytes,
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_DIVIDE, broadcastMode, roiTensorSrc1,
                roiTensorSrc2, rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::U16) &&
                   (dstGenericDescPtr->dataType == RpptDataType::F32)) {
            return tensor_binary_bitwise_op_dispatch_int_host_tensor(
                reinterpret_cast<Rpp16u*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp16u*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_DIVIDE, broadcastMode, roiTensorSrc1,
                roiTensorSrc2, rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::I16) &&
                   (dstGenericDescPtr->dataType == RpptDataType::F32)) {
            return tensor_binary_bitwise_op_dispatch_int_host_tensor(
                reinterpret_cast<Rpp16s*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp16s*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_DIVIDE, broadcastMode, roiTensorSrc1,
                roiTensorSrc2, rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::U32) &&
                   (dstGenericDescPtr->dataType == RpptDataType::F32)) {
            return tensor_binary_bitwise_op_dispatch_int_host_tensor(
                reinterpret_cast<Rpp32u*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp32u*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_DIVIDE, broadcastMode, roiTensorSrc1,
                roiTensorSrc2, rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::I32) &&
                   (dstGenericDescPtr->dataType == RpptDataType::F32)) {
            return tensor_binary_bitwise_op_dispatch_int_host_tensor(
                reinterpret_cast<Rpp32s*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp32s*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_DIVIDE, broadcastMode, roiTensorSrc1,
                roiTensorSrc2, rpp::deref(rppHandle));
        } else {
            return RPP_ERROR_INVALID_SRC_OR_DST_DATATYPE;
        }
    }
#ifdef GPU_SUPPORT
    else if (executionBackend == RppBackend::RPP_HIP_BACKEND) {
        if ((srcPtr1GenericDescPtr->dataType == RpptDataType::U8) &&
            (dstGenericDescPtr->dataType == RpptDataType::F32)) {
            return tensor_binary_arithmetic_op_dispatch_gpu_tensor(
                static_cast<Rpp8u*>(srcPtr1) + srcPtr1GenericDescPtr->offsetInBytes,
                static_cast<Rpp8u*>(srcPtr2) + srcPtr2GenericDescPtr->offsetInBytes,
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_DIVIDE, broadcastMode, roiTensorSrc1,
                roiTensorSrc2, rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::I8) &&
                   (dstGenericDescPtr->dataType == RpptDataType::F32)) {
            return tensor_binary_arithmetic_op_dispatch_gpu_tensor(
                static_cast<Rpp8s*>(srcPtr1) + srcPtr1GenericDescPtr->offsetInBytes,
                static_cast<Rpp8s*>(srcPtr2) + srcPtr2GenericDescPtr->offsetInBytes,
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_DIVIDE, broadcastMode, roiTensorSrc1,
                roiTensorSrc2, rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::U16) &&
                   (dstGenericDescPtr->dataType == RpptDataType::F32)) {
            return tensor_binary_arithmetic_op_dispatch_gpu_tensor(
                reinterpret_cast<Rpp16u*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp16u*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_DIVIDE, broadcastMode, roiTensorSrc1,
                roiTensorSrc2, rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::I16) &&
                   (dstGenericDescPtr->dataType == RpptDataType::F32)) {
            return tensor_binary_arithmetic_op_dispatch_gpu_tensor(
                reinterpret_cast<Rpp16s*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp16s*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_DIVIDE, broadcastMode, roiTensorSrc1,
                roiTensorSrc2, rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::U32) &&
                   (dstGenericDescPtr->dataType == RpptDataType::F32)) {
            return tensor_binary_arithmetic_op_dispatch_gpu_tensor(
                reinterpret_cast<Rpp32u*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp32u*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_DIVIDE, broadcastMode, roiTensorSrc1,
                roiTensorSrc2, rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::I32) &&
                   (dstGenericDescPtr->dataType == RpptDataType::F32)) {
            return tensor_binary_arithmetic_op_dispatch_gpu_tensor(
                reinterpret_cast<Rpp32s*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp32s*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_DIVIDE, broadcastMode, roiTensorSrc1,
                roiTensorSrc2, rpp::deref(rppHandle));
        } else if ((srcPtr1GenericDescPtr->dataType == RpptDataType::F32) &&
                   (dstGenericDescPtr->dataType == RpptDataType::F32)) {
            return tensor_binary_arithmetic_op_dispatch_gpu_tensor(
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(srcPtr1) +
                                          srcPtr1GenericDescPtr->offsetInBytes),
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(srcPtr2) +
                                          srcPtr2GenericDescPtr->offsetInBytes),
                srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
                reinterpret_cast<Rpp32f*>(static_cast<Rpp8u*>(dstPtr) +
                                          dstGenericDescPtr->offsetInBytes),
                dstGenericDescPtr, RPP_TENSOR_OP_DIVIDE, broadcastMode, roiTensorSrc1,
                roiTensorSrc2, rpp::deref(rppHandle));
        } else {
            return RPP_ERROR_INVALID_SRC_OR_DST_DATATYPE;
        }
    }
#endif
    return RPP_ERROR_INCOMPATIBLE_BACKEND;
}
