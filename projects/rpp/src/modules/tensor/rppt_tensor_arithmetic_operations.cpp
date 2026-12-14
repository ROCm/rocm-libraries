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
#include "spec/arithmetic_scalar_spec.hpp"
#include "spec/log1p_spec.hpp"
#include "spec/log_spec.hpp"
#include "spec/magnitude_spec.hpp"
#include "spec/tensor_arithmetic_spec.hpp"
#include "spec/tensor_divide_tensor_spec.hpp"

#ifdef GPU_SUPPORT
#include "hip_tensor_executors.hpp"
#endif  // GPU_SUPPORT

namespace {

// HOST layout params of a voxel scalar op, from the channel dim of its layout.
RppLayoutParams scalar_layout_params(RpptGenericDescPtr descPtr) {
    return get_layout_params(descPtr->layout, descPtr->layout == RpptLayout::NCDHW
                                                  ? descPtr->dims[1]
                                                  : descPtr->dims[4]);
}

// tensor_add_tensor, tensor_subtract_tensor, tensor_multiply_tensor and tensor_divide_tensor.
template <typename Spec>
RppStatus tensor_arithmetic(RppPtr_t srcPtr1, RppPtr_t srcPtr2,
                            RpptGenericDescPtr srcPtr1GenericDescPtr,
                            RpptGenericDescPtr srcPtr2GenericDescPtr, RppPtr_t dstPtr,
                            RpptGenericDescPtr dstGenericDescPtr, RpptOp op,
                            RpptBroadcastMode broadcastMode, Rpp32u* roiTensorSrc1,
                            Rpp32u* roiTensorSrc2, rppHandle_t rppHandle,
                            RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcPtr1GenericDescPtr),
                                   rpp::view(srcPtr2GenericDescPtr), rpp::view(dstGenericDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<Spec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<Spec>(views, [&](auto a, auto b, auto c) {
        auto* src1 = rpp::tensor_ptr(srcPtr1, srcPtr1GenericDescPtr, a);
        auto* src2 = rpp::tensor_ptr(srcPtr2, srcPtr2GenericDescPtr, b);
        auto* dst = rpp::tensor_ptr(dstPtr, dstGenericDescPtr, c);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                if constexpr (std::is_same_v<typename decltype(a)::type, Rpp32f>)
                    return tensor_binary_op_dispatch_host_tensor(
                        src1, src2, srcPtr1GenericDescPtr, srcPtr2GenericDescPtr, dst,
                        dstGenericDescPtr, op, broadcastMode, roiTensorSrc1, roiTensorSrc2, handle);
                else
                    return tensor_binary_bitwise_op_dispatch_int_host_tensor(
                        src1, src2, srcPtr1GenericDescPtr, srcPtr2GenericDescPtr, dst,
                        dstGenericDescPtr, op, broadcastMode, roiTensorSrc1, roiTensorSrc2, handle);
            },
            [&] {
                return RPP_HIP_CALL(tensor_binary_arithmetic_op_dispatch_gpu_tensor(
                    src1, src2, srcPtr1GenericDescPtr, srcPtr2GenericDescPtr, dst,
                    dstGenericDescPtr, op, broadcastMode, roiTensorSrc1, roiTensorSrc2, handle));
            });
    });
}

}  // namespace

/******************** fused_multiply_add_scalar ********************/

RppStatus rppt_fused_multiply_add_scalar(RppPtr_t srcPtr, RpptGenericDescPtr srcGenericDescPtr,
                                         RppPtr_t dstPtr, RpptGenericDescPtr dstGenericDescPtr,
                                         Rpp32f* mulTensor, Rpp32f* addTensor,
                                         RpptROI3DPtr roiGenericPtrSrc, RpptRoi3DType roiType,
                                         rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcGenericDescPtr), rpp::view(dstGenericDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::ArithmeticScalarSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::ArithmeticScalarSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcGenericDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstGenericDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return fused_multiply_add_scalar_host_tensor(
                    src, srcGenericDescPtr, dst, dstGenericDescPtr, mulTensor, addTensor,
                    roiGenericPtrSrc, roiType, scalar_layout_params(srcGenericDescPtr), handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_fused_multiply_add_scalar_tensor(
                    src, srcGenericDescPtr, dst, dstGenericDescPtr, roiGenericPtrSrc, mulTensor,
                    addTensor, roiType, handle));
            });
    });
}

/******************** add_scalar ********************/

RppStatus rppt_add_scalar(RppPtr_t srcPtr, RpptGenericDescPtr srcGenericDescPtr, RppPtr_t dstPtr,
                          RpptGenericDescPtr dstGenericDescPtr, Rpp32f* addTensor,
                          RpptROI3DPtr roiGenericPtrSrc, RpptRoi3DType roiType,
                          rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcGenericDescPtr), rpp::view(dstGenericDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::ArithmeticScalarSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::ArithmeticScalarSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcGenericDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstGenericDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return add_scalar_host_tensor(src, srcGenericDescPtr, dst, dstGenericDescPtr,
                                              addTensor, roiGenericPtrSrc, roiType,
                                              scalar_layout_params(srcGenericDescPtr), handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_add_scalar_tensor(src, srcGenericDescPtr, dst,
                                                               dstGenericDescPtr, roiGenericPtrSrc,
                                                               addTensor, roiType, handle));
            });
    });
}

/******************** subtract_scalar ********************/

RppStatus rppt_subtract_scalar(RppPtr_t srcPtr, RpptGenericDescPtr srcGenericDescPtr,
                               RppPtr_t dstPtr, RpptGenericDescPtr dstGenericDescPtr,
                               Rpp32f* subtractTensor, RpptROI3DPtr roiGenericPtrSrc,
                               RpptRoi3DType roiType, rppHandle_t rppHandle,
                               RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcGenericDescPtr), rpp::view(dstGenericDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::ArithmeticScalarSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::ArithmeticScalarSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcGenericDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstGenericDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return subtract_scalar_host_tensor(src, srcGenericDescPtr, dst, dstGenericDescPtr,
                                                   subtractTensor, roiGenericPtrSrc, roiType,
                                                   scalar_layout_params(srcGenericDescPtr), handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_subtract_scalar_tensor(
                    src, srcGenericDescPtr, dst, dstGenericDescPtr, roiGenericPtrSrc,
                    subtractTensor, roiType, handle));
            });
    });
}

/******************** multiply_scalar ********************/

RppStatus rppt_multiply_scalar(RppPtr_t srcPtr, RpptGenericDescPtr srcGenericDescPtr,
                               RppPtr_t dstPtr, RpptGenericDescPtr dstGenericDescPtr,
                               Rpp32f* mulTensor, RpptROI3DPtr roiGenericPtrSrc,
                               RpptRoi3DType roiType, rppHandle_t rppHandle,
                               RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcGenericDescPtr), rpp::view(dstGenericDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::ArithmeticScalarSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::ArithmeticScalarSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcGenericDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstGenericDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return multiply_scalar_host_tensor(src, srcGenericDescPtr, dst, dstGenericDescPtr,
                                                   mulTensor, roiGenericPtrSrc, roiType,
                                                   scalar_layout_params(srcGenericDescPtr), handle);
            },
            [&] {
                return RPP_HIP_CALL(
                    hip_exec_multiply_scalar_tensor(src, srcGenericDescPtr, dst, dstGenericDescPtr,
                                                    roiGenericPtrSrc, mulTensor, roiType, handle));
            });
    });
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
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcGenericDescPtr), rpp::view(dstGenericDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::LogSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::LogSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcGenericDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstGenericDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return log_generic_host_tensor(src, srcGenericDescPtr, dst, dstGenericDescPtr,
                                               roiTensor, handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_log_generic_tensor(
                    rpp::hip_ptr(src), srcGenericDescPtr, rpp::hip_ptr(dst), dstGenericDescPtr,
                    roiTensor, handle));
            });
    });
}

/******************** log1p ********************/

RppStatus rppt_log1p(RppPtr_t srcPtr, RpptGenericDescPtr srcGenericDescPtr, RppPtr_t dstPtr,
                     RpptGenericDescPtr dstGenericDescPtr, Rpp32u* roiTensor, rppHandle_t rppHandle,
                     RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcGenericDescPtr), rpp::view(dstGenericDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::Log1pSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::Log1pSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcGenericDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstGenericDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return log1p_host_tensor(src, srcGenericDescPtr, dst, dstGenericDescPtr, roiTensor,
                                         handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_log1p_i16_f32_tensor(
                    src, srcGenericDescPtr, dst, dstGenericDescPtr, roiTensor, handle));
            });
    });
}

/******************** tensor_add_tensor ********************/

RppStatus rppt_tensor_add_tensor(RppPtr_t srcPtr1, RppPtr_t srcPtr2,
                                 RpptGenericDescPtr srcPtr1GenericDescPtr,
                                 RpptGenericDescPtr srcPtr2GenericDescPtr, RppPtr_t dstPtr,
                                 RpptGenericDescPtr dstGenericDescPtr,
                                 RpptBroadcastMode broadcastMode, Rpp32u* roiTensorSrc1,
                                 Rpp32u* roiTensorSrc2, rppHandle_t rppHandle,
                                 RppBackend executionBackend) {
    return tensor_arithmetic<rpp::TensorArithmeticSpec>(
        srcPtr1, srcPtr2, srcPtr1GenericDescPtr, srcPtr2GenericDescPtr, dstPtr, dstGenericDescPtr,
        RPP_TENSOR_OP_ADD, broadcastMode, roiTensorSrc1, roiTensorSrc2, rppHandle,
        executionBackend);
}

/******************** tensor_subtract_tensor ********************/

RppStatus rppt_tensor_subtract_tensor(RppPtr_t srcPtr1, RppPtr_t srcPtr2,
                                      RpptGenericDescPtr srcPtr1GenericDescPtr,
                                      RpptGenericDescPtr srcPtr2GenericDescPtr, RppPtr_t dstPtr,
                                      RpptGenericDescPtr dstGenericDescPtr,
                                      RpptBroadcastMode broadcastMode, Rpp32u* roiTensorSrc1,
                                      Rpp32u* roiTensorSrc2, rppHandle_t rppHandle,
                                      RppBackend executionBackend) {
    return tensor_arithmetic<rpp::TensorArithmeticSpec>(
        srcPtr1, srcPtr2, srcPtr1GenericDescPtr, srcPtr2GenericDescPtr, dstPtr, dstGenericDescPtr,
        RPP_TENSOR_OP_SUBTRACT, broadcastMode, roiTensorSrc1, roiTensorSrc2, rppHandle,
        executionBackend);
}

/******************** tensor_multiply_tensor ********************/

RppStatus rppt_tensor_multiply_tensor(RppPtr_t srcPtr1, RppPtr_t srcPtr2,
                                      RpptGenericDescPtr srcPtr1GenericDescPtr,
                                      RpptGenericDescPtr srcPtr2GenericDescPtr, RppPtr_t dstPtr,
                                      RpptGenericDescPtr dstGenericDescPtr,
                                      RpptBroadcastMode broadcastMode, Rpp32u* roiTensorSrc1,
                                      Rpp32u* roiTensorSrc2, rppHandle_t rppHandle,
                                      RppBackend executionBackend) {
    return tensor_arithmetic<rpp::TensorArithmeticSpec>(
        srcPtr1, srcPtr2, srcPtr1GenericDescPtr, srcPtr2GenericDescPtr, dstPtr, dstGenericDescPtr,
        RPP_TENSOR_OP_MULTIPLY, broadcastMode, roiTensorSrc1, roiTensorSrc2, rppHandle,
        executionBackend);
}

/******************** tensor_divide_tensor ********************/

RppStatus rppt_tensor_divide_tensor(RppPtr_t srcPtr1, RppPtr_t srcPtr2,
                                    RpptGenericDescPtr srcPtr1GenericDescPtr,
                                    RpptGenericDescPtr srcPtr2GenericDescPtr, RppPtr_t dstPtr,
                                    RpptGenericDescPtr dstGenericDescPtr,
                                    RpptBroadcastMode broadcastMode, Rpp32u* roiTensorSrc1,
                                    Rpp32u* roiTensorSrc2, rppHandle_t rppHandle,
                                    RppBackend executionBackend) {
    return tensor_arithmetic<rpp::TensorDivideTensorSpec>(
        srcPtr1, srcPtr2, srcPtr1GenericDescPtr, srcPtr2GenericDescPtr, dstPtr, dstGenericDescPtr,
        RPP_TENSOR_OP_DIVIDE, broadcastMode, roiTensorSrc1, roiTensorSrc2, rppHandle,
        executionBackend);
}
