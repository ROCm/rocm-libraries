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

#include "rppt_tensor_bitwise_operations.h"

#include "host_tensor_executors.hpp"
#include "rpp_dispatch.hpp"
#include "rppdefs.h"
#include "spec/bitwise_binary_spec.hpp"
#include "spec/bitwise_not_spec.hpp"
#include "spec/tensor_bitwise_spec.hpp"

#ifdef GPU_SUPPORT
#include "hip_tensor_executors.hpp"
#endif  // GPU_SUPPORT

namespace {

// rppt_bitwise_and, rppt_bitwise_or and rppt_bitwise_xor.
RppStatus bitwise_binary(RppPtr_t srcPtr1, RppPtr_t srcPtr2, RpptDescPtr srcDescPtr,
                         RppPtr_t dstPtr, RpptDescPtr dstDescPtr, RpptBitwiseOp op,
                         RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType, rppHandle_t rppHandle,
                         RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::BitwiseBinarySpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::BitwiseBinarySpec>(views, [&](auto s, auto d) {
        auto* src1 = rpp::tensor_ptr(srcPtr1, srcDescPtr, s);
        auto* src2 = rpp::tensor_ptr(srcPtr2, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return bitwise_binary_host_tensor(src1, src2, srcDescPtr, dst, dstDescPtr, op,
                                                  roiTensorPtrSrc, roiType, handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_bitwise_binary_tensor(
                    src1, src2, srcDescPtr, dst, dstDescPtr, op, roiTensorPtrSrc, roiType, handle));
            });
    });
}

// rppt_tensor_and_tensor, rppt_tensor_or_tensor and rppt_tensor_xor_tensor. Signed types run on
// the unsigned kernels of the same width.
RppStatus tensor_bitwise(RppPtr_t srcPtr1, RppPtr_t srcPtr2,
                         RpptGenericDescPtr srcPtr1GenericDescPtr,
                         RpptGenericDescPtr srcPtr2GenericDescPtr, RppPtr_t dstPtr,
                         RpptGenericDescPtr dstGenericDescPtr, RpptBitwiseOp op,
                         RpptBroadcastMode broadcastMode, Rpp32u* roiTensorSrc1,
                         Rpp32u* roiTensorSrc2, rppHandle_t rppHandle,
                         RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcPtr1GenericDescPtr),
                                   rpp::view(srcPtr2GenericDescPtr), rpp::view(dstGenericDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::TensorBitwiseSpec>(
        views, handle.GetBatchSize(), srcPtr1GenericDescPtr, srcPtr2GenericDescPtr,
        dstGenericDescPtr, broadcastMode, roiTensorSrc1, roiTensorSrc2));
    return rpp::dispatch_dtypes<rpp::TensorBitwiseSpec>(views, [&](auto a, auto, auto) {
        const rpp::type_tag<std::make_unsigned_t<typename decltype(a)::type>> u;
        auto* src1 = rpp::tensor_ptr(srcPtr1, srcPtr1GenericDescPtr, u);
        auto* src2 = rpp::tensor_ptr(srcPtr2, srcPtr2GenericDescPtr, u);
        auto* dst = rpp::tensor_ptr(dstPtr, dstGenericDescPtr, u);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return tensor_binary_bitwise_op_dispatch_host_tensor(
                    src1, src2, srcPtr1GenericDescPtr, srcPtr2GenericDescPtr, dst,
                    dstGenericDescPtr, op, broadcastMode, roiTensorSrc1, roiTensorSrc2, handle);
            },
            [&] {
                return RPP_HIP_CALL(tensor_binary_bitwise_op_dispatch_gpu_tensor(
                    src1, src2, srcPtr1GenericDescPtr, srcPtr2GenericDescPtr, dst,
                    dstGenericDescPtr, op, broadcastMode, roiTensorSrc1, roiTensorSrc2, handle));
            });
    });
}

}  // namespace

/******************** bitwise AND ********************/

RppStatus rppt_bitwise_and(RppPtr_t srcPtr1, RppPtr_t srcPtr2, RpptDescPtr srcDescPtr,
                           RppPtr_t dstPtr, RpptDescPtr dstDescPtr, RpptROIPtr roiTensorPtrSrc,
                           RpptRoiType roiType, rppHandle_t rppHandle,
                           RppBackend executionBackend) {
    return bitwise_binary(srcPtr1, srcPtr2, srcDescPtr, dstPtr, dstDescPtr, RPP_TENSOR_OP_AND,
                          roiTensorPtrSrc, roiType, rppHandle, executionBackend);
}

/******************** bitwise XOR ********************/

RppStatus rppt_bitwise_xor(RppPtr_t srcPtr1, RppPtr_t srcPtr2, RpptDescPtr srcDescPtr,
                           RppPtr_t dstPtr, RpptDescPtr dstDescPtr, RpptROIPtr roiTensorPtrSrc,
                           RpptRoiType roiType, rppHandle_t rppHandle,
                           RppBackend executionBackend) {
    return bitwise_binary(srcPtr1, srcPtr2, srcDescPtr, dstPtr, dstDescPtr, RPP_TENSOR_OP_XOR,
                          roiTensorPtrSrc, roiType, rppHandle, executionBackend);
}

/******************** bitwise OR ********************/

RppStatus rppt_bitwise_or(RppPtr_t srcPtr1, RppPtr_t srcPtr2, RpptDescPtr srcDescPtr,
                          RppPtr_t dstPtr, RpptDescPtr dstDescPtr, RpptROIPtr roiTensorPtrSrc,
                          RpptRoiType roiType, rppHandle_t rppHandle, RppBackend executionBackend) {
    return bitwise_binary(srcPtr1, srcPtr2, srcDescPtr, dstPtr, dstDescPtr, RPP_TENSOR_OP_OR,
                          roiTensorPtrSrc, roiType, rppHandle, executionBackend);
}

/******************** bitwise NOT ********************/

RppStatus rppt_bitwise_not(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                           RpptDescPtr dstDescPtr, RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                           rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::BitwiseNotSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::BitwiseNotSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return bitwise_not_host_tensor(src, srcDescPtr, dst, dstDescPtr, roiTensorPtrSrc,
                                               roiType, handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_bitwise_not_tensor(src, srcDescPtr, dst, dstDescPtr,
                                                                roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** tensor AND tensor ********************/

RppStatus rppt_tensor_and_tensor(RppPtr_t srcPtr1, RppPtr_t srcPtr2,
                                 RpptGenericDescPtr srcPtr1GenericDescPtr,
                                 RpptGenericDescPtr srcPtr2GenericDescPtr, RppPtr_t dstPtr,
                                 RpptGenericDescPtr dstGenericDescPtr,
                                 RpptBroadcastMode broadcastMode, Rpp32u* roiTensorSrc1,
                                 Rpp32u* roiTensorSrc2, rppHandle_t rppHandle,
                                 RppBackend executionBackend) {
    return tensor_bitwise(srcPtr1, srcPtr2, srcPtr1GenericDescPtr, srcPtr2GenericDescPtr, dstPtr,
                          dstGenericDescPtr, RPP_TENSOR_OP_AND, broadcastMode, roiTensorSrc1,
                          roiTensorSrc2, rppHandle, executionBackend);
}

/******************** tensor OR tensor ********************/

RppStatus rppt_tensor_or_tensor(RppPtr_t srcPtr1, RppPtr_t srcPtr2,
                                RpptGenericDescPtr srcPtr1GenericDescPtr,
                                RpptGenericDescPtr srcPtr2GenericDescPtr, RppPtr_t dstPtr,
                                RpptGenericDescPtr dstGenericDescPtr,
                                RpptBroadcastMode broadcastMode, Rpp32u* roiTensorSrc1,
                                Rpp32u* roiTensorSrc2, rppHandle_t rppHandle,
                                RppBackend executionBackend) {
    return tensor_bitwise(srcPtr1, srcPtr2, srcPtr1GenericDescPtr, srcPtr2GenericDescPtr, dstPtr,
                          dstGenericDescPtr, RPP_TENSOR_OP_OR, broadcastMode, roiTensorSrc1,
                          roiTensorSrc2, rppHandle, executionBackend);
}

/******************** tensor XOR tensor ********************/

RppStatus rppt_tensor_xor_tensor(RppPtr_t srcPtr1, RppPtr_t srcPtr2,
                                 RpptGenericDescPtr srcPtr1GenericDescPtr,
                                 RpptGenericDescPtr srcPtr2GenericDescPtr, RppPtr_t dstPtr,
                                 RpptGenericDescPtr dstGenericDescPtr,
                                 RpptBroadcastMode broadcastMode, Rpp32u* roiTensorSrc1,
                                 Rpp32u* roiTensorSrc2, rppHandle_t rppHandle,
                                 RppBackend executionBackend) {
    return tensor_bitwise(srcPtr1, srcPtr2, srcPtr1GenericDescPtr, srcPtr2GenericDescPtr, dstPtr,
                          dstGenericDescPtr, RPP_TENSOR_OP_XOR, broadcastMode, roiTensorSrc1,
                          roiTensorSrc2, rppHandle, executionBackend);
}
