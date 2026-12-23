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

#ifndef RPPT_TENSOR_BITWISE_OPERATIONS_H
#define RPPT_TENSOR_BITWISE_OPERATIONS_H

#include "rpp.h"
#include "rppdefs.h"
#ifdef __cplusplus
extern "C" {
#endif

/*!
 * \file
 * \brief RPPT Tensor Operations - Bitwise Operations.
 * \defgroup group_rppt_tensor_bitwise_operations RPPT Tensor Operations - Bitwise Operations.
 * \brief RPPT Tensor Operations - Bitwise Operations.
 */

/*! \addtogroup group_rppt_tensor_bitwise_operations
 * @{
 */

// clang-format off
/*! @brief Bitwise AND: element-wise bitwise AND of two batches of 1- or 3-channel U8 images.
 *
 * @f[ \mathrm{dst} = \mathrm{src_1} \mathbin{\&} \mathrm{src_2} @f]
 *
 * @details Value range: U8 0 to 255.
 *
 * @image html img150x150.png Sample Input1
 * @image html img150x150_2.png Sample Input2
 * @image html bitwise_operations_bitwise_and_img150x150.png Sample Output
 *
 * @par Supported configurations
 * | Property | Values                 | src vs dst                          |
 * |----------|------------------------|-------------------------------------|
 * | dtypes   | U8                     | equal                               |
 * | layouts  | NCHW, NHWC             | may differ if c = 3 (PKD3 <-> PLN3) |
 * | channels | 1, 3                   | equal                               |
 * | batch    | 1 <= n <= handle batch | equal                               |
 *
 * @post The caller's ROI buffer is not modified.
 *
 * @param[in] srcPtr1 first source tensor; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] srcPtr2 second source tensor, same shape as @p srcPtr1; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] srcDescPtr descriptor of both source tensors (offsetInBytes >= 0)
 * @param[out] dstPtr destination tensor; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] dstDescPtr destination tensor descriptor (offsetInBytes >= 0)
 * @param[in] roiTensorPtrSrc per-image source ROI, n x 4, in the format given by @p roiType; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] roiType RpptRoiType::XYWH (x, y, width, height) or RpptRoiType::LTRB (left, top, right, bottom)
 * @param[in] rppHandle handle created with @ref rppCreate
 * @param[in] executionBackend RppBackend::RPP_HOST_BACKEND or RppBackend::RPP_HIP_BACKEND
 * @return @ref RppStatus
 * @retval RPP_SUCCESS Successful completion.
 * @retval RPP_ERROR_INVALID_SRC_DATATYPE src dtype is not U8.
 * @retval RPP_ERROR_INVALID_DST_DATATYPE dst dtype is not U8.
 * @retval RPP_ERROR_INVALID_SRC_LAYOUT src layout is not NCHW or NHWC.
 * @retval RPP_ERROR_INVALID_DST_LAYOUT dst layout is not NCHW or NHWC.
 * @retval RPP_ERROR_INVALID_SRC_CHANNELS src channel count is not 1 or 3.
 * @retval RPP_ERROR_INVALID_DST_CHANNELS dst channel count differs from src.
 * @retval RPP_ERROR_INVALID_ARGUMENTS src and dst batch sizes differ, or n is 0 or larger than the handle batch size.
 * @retval RPP_ERROR_INCOMPATIBLE_BACKEND @p executionBackend is HIP but the handle is not, or the library was built without HIP.
 */
// clang-format on
RppStatus rppt_bitwise_and(RppPtr_t srcPtr1, RppPtr_t srcPtr2, RpptDescPtr srcDescPtr,
                           RppPtr_t dstPtr, RpptDescPtr dstDescPtr, RpptROIPtr roiTensorPtrSrc,
                           RpptRoiType roiType, rppHandle_t rppHandle, RppBackend executionBackend);

// clang-format off
/*! @brief Bitwise XOR: element-wise bitwise XOR of two batches of 1- or 3-channel U8 images.
 *
 * @f[ \mathrm{dst} = \mathrm{src_1} \oplus \mathrm{src_2} @f]
 *
 * @details Value range: U8 0 to 255.
 *
 * @image html img150x150.png Sample Input1
 * @image html img150x150_2.png Sample Input2
 * @image html bitwise_operations_bitwise_xor_img150x150.png Sample Output
 *
 * @par Supported configurations
 * | Property | Values                 | src vs dst                          |
 * |----------|------------------------|-------------------------------------|
 * | dtypes   | U8                     | equal                               |
 * | layouts  | NCHW, NHWC             | may differ if c = 3 (PKD3 <-> PLN3) |
 * | channels | 1, 3                   | equal                               |
 * | batch    | 1 <= n <= handle batch | equal                               |
 *
 * @post The caller's ROI buffer is not modified.
 *
 * @param[in] srcPtr1 first source tensor; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] srcPtr2 second source tensor, same shape as @p srcPtr1; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] srcDescPtr descriptor of both source tensors (offsetInBytes >= 0)
 * @param[out] dstPtr destination tensor; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] dstDescPtr destination tensor descriptor (offsetInBytes >= 0)
 * @param[in] roiTensorPtrSrc per-image source ROI, n x 4, in the format given by @p roiType; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] roiType RpptRoiType::XYWH (x, y, width, height) or RpptRoiType::LTRB (left, top, right, bottom)
 * @param[in] rppHandle handle created with @ref rppCreate
 * @param[in] executionBackend RppBackend::RPP_HOST_BACKEND or RppBackend::RPP_HIP_BACKEND
 * @return @ref RppStatus
 * @retval RPP_SUCCESS Successful completion.
 * @retval RPP_ERROR_INVALID_SRC_DATATYPE src dtype is not U8.
 * @retval RPP_ERROR_INVALID_DST_DATATYPE dst dtype is not U8.
 * @retval RPP_ERROR_INVALID_SRC_LAYOUT src layout is not NCHW or NHWC.
 * @retval RPP_ERROR_INVALID_DST_LAYOUT dst layout is not NCHW or NHWC.
 * @retval RPP_ERROR_INVALID_SRC_CHANNELS src channel count is not 1 or 3.
 * @retval RPP_ERROR_INVALID_DST_CHANNELS dst channel count differs from src.
 * @retval RPP_ERROR_INVALID_ARGUMENTS src and dst batch sizes differ, or n is 0 or larger than the handle batch size.
 * @retval RPP_ERROR_INCOMPATIBLE_BACKEND @p executionBackend is HIP but the handle is not, or the library was built without HIP.
 */
// clang-format on
RppStatus rppt_bitwise_xor(RppPtr_t srcPtr1, RppPtr_t srcPtr2, RpptDescPtr srcDescPtr,
                           RppPtr_t dstPtr, RpptDescPtr dstDescPtr, RpptROIPtr roiTensorPtrSrc,
                           RpptRoiType roiType, rppHandle_t rppHandle, RppBackend executionBackend);

// clang-format off
/*! @brief Bitwise OR: element-wise bitwise OR of two batches of 1- or 3-channel U8 images.
 *
 * @f[ \mathrm{dst} = \mathrm{src_1} \mathbin{|} \mathrm{src_2} @f]
 *
 * @details Value range: U8 0 to 255.
 *
 * @image html img150x150.png Sample Input1
 * @image html img150x150_2.png Sample Input2
 * @image html bitwise_operations_bitwise_or_img150x150.png Sample Output
 *
 * @par Supported configurations
 * | Property | Values                 | src vs dst                          |
 * |----------|------------------------|-------------------------------------|
 * | dtypes   | U8                     | equal                               |
 * | layouts  | NCHW, NHWC             | may differ if c = 3 (PKD3 <-> PLN3) |
 * | channels | 1, 3                   | equal                               |
 * | batch    | 1 <= n <= handle batch | equal                               |
 *
 * @post The caller's ROI buffer is not modified.
 *
 * @param[in] srcPtr1 first source tensor; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] srcPtr2 second source tensor, same shape as @p srcPtr1; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] srcDescPtr descriptor of both source tensors (offsetInBytes >= 0)
 * @param[out] dstPtr destination tensor; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] dstDescPtr destination tensor descriptor (offsetInBytes >= 0)
 * @param[in] roiTensorPtrSrc per-image source ROI, n x 4, in the format given by @p roiType; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] roiType RpptRoiType::XYWH (x, y, width, height) or RpptRoiType::LTRB (left, top, right, bottom)
 * @param[in] rppHandle handle created with @ref rppCreate
 * @param[in] executionBackend RppBackend::RPP_HOST_BACKEND or RppBackend::RPP_HIP_BACKEND
 * @return @ref RppStatus
 * @retval RPP_SUCCESS Successful completion.
 * @retval RPP_ERROR_INVALID_SRC_DATATYPE src dtype is not U8.
 * @retval RPP_ERROR_INVALID_DST_DATATYPE dst dtype is not U8.
 * @retval RPP_ERROR_INVALID_SRC_LAYOUT src layout is not NCHW or NHWC.
 * @retval RPP_ERROR_INVALID_DST_LAYOUT dst layout is not NCHW or NHWC.
 * @retval RPP_ERROR_INVALID_SRC_CHANNELS src channel count is not 1 or 3.
 * @retval RPP_ERROR_INVALID_DST_CHANNELS dst channel count differs from src.
 * @retval RPP_ERROR_INVALID_ARGUMENTS src and dst batch sizes differ, or n is 0 or larger than the handle batch size.
 * @retval RPP_ERROR_INCOMPATIBLE_BACKEND @p executionBackend is HIP but the handle is not, or the library was built without HIP.
 */
// clang-format on
RppStatus rppt_bitwise_or(RppPtr_t srcPtr1, RppPtr_t srcPtr2, RpptDescPtr srcDescPtr,
                          RppPtr_t dstPtr, RpptDescPtr dstDescPtr, RpptROIPtr roiTensorPtrSrc,
                          RpptRoiType roiType, rppHandle_t rppHandle, RppBackend executionBackend);

// clang-format off
/*! @brief Bitwise NOT: element-wise bitwise NOT of a batch of 1- or 3-channel U8 images.
 *
 * @f[ \mathrm{dst} = \mathord{\sim}\,\mathrm{src} = 255 - \mathrm{src} @f]
 *
 * @details Value range: U8 0 to 255.
 *
 * @image html img150x150.png Sample Input
 * @image html bitwise_operations_bitwise_not_img150x150.png Sample Output
 *
 * @par Supported configurations
 * | Property | Values                 | src vs dst                          |
 * |----------|------------------------|-------------------------------------|
 * | dtypes   | U8                     | equal                               |
 * | layouts  | NCHW, NHWC             | may differ if c = 3 (PKD3 <-> PLN3) |
 * | channels | 1, 3                   | equal                               |
 * | batch    | 1 <= n <= handle batch | equal                               |
 *
 * @post The caller's ROI buffer is not modified.
 *
 * @param[in] srcPtr source tensor; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] srcDescPtr source tensor descriptor (offsetInBytes >= 0)
 * @param[out] dstPtr destination tensor; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] dstDescPtr destination tensor descriptor (offsetInBytes >= 0)
 * @param[in] roiTensorPtrSrc per-image source ROI, n x 4, in the format given by @p roiType; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] roiType RpptRoiType::XYWH (x, y, width, height) or RpptRoiType::LTRB (left, top, right, bottom)
 * @param[in] rppHandle handle created with @ref rppCreate
 * @param[in] executionBackend RppBackend::RPP_HOST_BACKEND or RppBackend::RPP_HIP_BACKEND
 * @return @ref RppStatus
 * @retval RPP_SUCCESS Successful completion.
 * @retval RPP_ERROR_INVALID_SRC_DATATYPE src dtype is not U8.
 * @retval RPP_ERROR_INVALID_DST_DATATYPE dst dtype is not U8.
 * @retval RPP_ERROR_INVALID_SRC_LAYOUT src layout is not NCHW or NHWC.
 * @retval RPP_ERROR_INVALID_DST_LAYOUT dst layout is not NCHW or NHWC.
 * @retval RPP_ERROR_INVALID_SRC_CHANNELS src channel count is not 1 or 3.
 * @retval RPP_ERROR_INVALID_DST_CHANNELS dst channel count differs from src.
 * @retval RPP_ERROR_INVALID_ARGUMENTS src and dst batch sizes differ, or n is 0 or larger than the handle batch size.
 * @retval RPP_ERROR_INCOMPATIBLE_BACKEND @p executionBackend is HIP but the handle is not, or the library was built without HIP.
 */
// clang-format on
RppStatus rppt_bitwise_not(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                           RpptDescPtr dstDescPtr, RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                           rppHandle_t rppHandle, RppBackend executionBackend);

// clang-format off
/*! @brief Tensor and tensor: element-wise bitwise AND of two N-dimensional tensors, with broadcasting.
 *
 * @f[ \mathrm{dst} = \mathrm{src_1} \,\&\, \mathrm{src_2} @f]
 *
 * @details Operates on the stored bits. Elements are taken as stored, with no intensity shift. A sample has 1 to 4 axes and its innermost stride is 1; outer strides may be padded. A ROI holds begin[rank] then length[rank] per sample, in host or device memory for the HIP backend, and is clipped to the tensor. The result is written at the dst origin. On every axis the two ROI lengths must be equal or one of them 1, which broadcasts that source; a source with fewer axes is aligned to the trailing ones.
 *
 * @par Supported configurations
 * | Property | Values                          |
 * |----------|---------------------------------|
 * | dtypes   | U8, I8, U16, I16, U32, I32      |
 * | dst      | same as src                     |
 * | batch    | 1 <= n <= handle batch          |
 *
 * @param[in] srcPtr1 first source tensor; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] srcPtr2 second source tensor; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] srcGenericDescPtr1 first source descriptor
 * @param[in] srcGenericDescPtr2 second source descriptor
 * @param[out] dstPtr destination tensor; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] dstGenericDescPtr destination descriptor, with the higher of the source ranks
 * @param[in] broadcastMode RPP_BROADCAST_ENABLE, or RPP_BROADCAST_DISABLE when both sources have the same shape and ROI lengths
 * @param[in] roiTensor1 per-sample ROI of srcPtr1, or null for the whole tensor (both or neither when broadcasting is disabled)
 * @param[in] roiTensor2 per-sample ROI of srcPtr2, or null for the whole tensor
 * @param[in] rppHandle handle created with @ref rppCreate
 * @param[in] executionBackend RppBackend::RPP_HOST_BACKEND or RppBackend::RPP_HIP_BACKEND
 * @return @ref RppStatus
 * @retval RPP_SUCCESS Successful completion.
 * @retval RPP_ERROR_INVALID_SRC_DATATYPE src dtype is not supported.
 * @retval RPP_ERROR_INVALID_SRC_DIMS a source rank or innermost stride is not supported.
 * @retval RPP_ERROR_INVALID_DST_DIMS the dst rank or innermost stride is wrong.
 * @retval RPP_ERROR_INVALID_DIM_LENGTHS the ROI lengths cannot be broadcast together, or differ with broadcasting disabled.
 * @retval RPP_ERROR_INCOMPATIBLE_BACKEND @p executionBackend is HIP but the handle is not, or the library was built without HIP.
 */
// clang-format on
RppStatus rppt_tensor_and_tensor(RppPtr_t srcPtr1, RppPtr_t srcPtr2,
                                 RpptGenericDescPtr srcGenericDescPtr1,
                                 RpptGenericDescPtr srcGenericDescPtr2, RppPtr_t dstPtr,
                                 RpptGenericDescPtr dstGenericDescPtr,
                                 RpptBroadcastMode broadcastMode, Rpp32u* roiTensor1,
                                 Rpp32u* roiTensor2, rppHandle_t rppHandle,
                                 RppBackend executionBackend);

// clang-format off
/*! @brief Tensor or tensor: element-wise bitwise OR of two N-dimensional tensors, with broadcasting.
 *
 * @f[ \mathrm{dst} = \mathrm{src_1} \,|\, \mathrm{src_2} @f]
 *
 * @details Operates on the stored bits. Elements are taken as stored, with no intensity shift. A sample has 1 to 4 axes and its innermost stride is 1; outer strides may be padded. A ROI holds begin[rank] then length[rank] per sample, in host or device memory for the HIP backend, and is clipped to the tensor. The result is written at the dst origin. On every axis the two ROI lengths must be equal or one of them 1, which broadcasts that source; a source with fewer axes is aligned to the trailing ones.
 *
 * @par Supported configurations
 * | Property | Values                          |
 * |----------|---------------------------------|
 * | dtypes   | U8, I8, U16, I16, U32, I32      |
 * | dst      | same as src                     |
 * | batch    | 1 <= n <= handle batch          |
 *
 * @param[in] srcPtr1 first source tensor; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] srcPtr2 second source tensor; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] srcGenericDescPtr1 first source descriptor
 * @param[in] srcGenericDescPtr2 second source descriptor
 * @param[out] dstPtr destination tensor; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] dstGenericDescPtr destination descriptor, with the higher of the source ranks
 * @param[in] broadcastMode RPP_BROADCAST_ENABLE, or RPP_BROADCAST_DISABLE when both sources have the same shape and ROI lengths
 * @param[in] roiTensor1 per-sample ROI of srcPtr1, or null for the whole tensor (both or neither when broadcasting is disabled)
 * @param[in] roiTensor2 per-sample ROI of srcPtr2, or null for the whole tensor
 * @param[in] rppHandle handle created with @ref rppCreate
 * @param[in] executionBackend RppBackend::RPP_HOST_BACKEND or RppBackend::RPP_HIP_BACKEND
 * @return @ref RppStatus
 * @retval RPP_SUCCESS Successful completion.
 * @retval RPP_ERROR_INVALID_SRC_DATATYPE src dtype is not supported.
 * @retval RPP_ERROR_INVALID_SRC_DIMS a source rank or innermost stride is not supported.
 * @retval RPP_ERROR_INVALID_DST_DIMS the dst rank or innermost stride is wrong.
 * @retval RPP_ERROR_INVALID_DIM_LENGTHS the ROI lengths cannot be broadcast together, or differ with broadcasting disabled.
 * @retval RPP_ERROR_INCOMPATIBLE_BACKEND @p executionBackend is HIP but the handle is not, or the library was built without HIP.
 */
// clang-format on
RppStatus rppt_tensor_or_tensor(RppPtr_t srcPtr1, RppPtr_t srcPtr2,
                                RpptGenericDescPtr srcGenericDescPtr1,
                                RpptGenericDescPtr srcGenericDescPtr2, RppPtr_t dstPtr,
                                RpptGenericDescPtr dstGenericDescPtr,
                                RpptBroadcastMode broadcastMode, Rpp32u* roiTensor1,
                                Rpp32u* roiTensor2, rppHandle_t rppHandle,
                                RppBackend executionBackend);

// clang-format off
/*! @brief Tensor xor tensor: element-wise bitwise XOR of two N-dimensional tensors, with broadcasting.
 *
 * @f[ \mathrm{dst} = \mathrm{src_1} \oplus \mathrm{src_2} @f]
 *
 * @details Operates on the stored bits. Elements are taken as stored, with no intensity shift. A sample has 1 to 4 axes and its innermost stride is 1; outer strides may be padded. A ROI holds begin[rank] then length[rank] per sample, in host or device memory for the HIP backend, and is clipped to the tensor. The result is written at the dst origin. On every axis the two ROI lengths must be equal or one of them 1, which broadcasts that source; a source with fewer axes is aligned to the trailing ones.
 *
 * @par Supported configurations
 * | Property | Values                          |
 * |----------|---------------------------------|
 * | dtypes   | U8, I8, U16, I16, U32, I32      |
 * | dst      | same as src                     |
 * | batch    | 1 <= n <= handle batch          |
 *
 * @param[in] srcPtr1 first source tensor; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] srcPtr2 second source tensor; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] srcGenericDescPtr1 first source descriptor
 * @param[in] srcGenericDescPtr2 second source descriptor
 * @param[out] dstPtr destination tensor; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] dstGenericDescPtr destination descriptor, with the higher of the source ranks
 * @param[in] broadcastMode RPP_BROADCAST_ENABLE, or RPP_BROADCAST_DISABLE when both sources have the same shape and ROI lengths
 * @param[in] roiTensor1 per-sample ROI of srcPtr1, or null for the whole tensor (both or neither when broadcasting is disabled)
 * @param[in] roiTensor2 per-sample ROI of srcPtr2, or null for the whole tensor
 * @param[in] rppHandle handle created with @ref rppCreate
 * @param[in] executionBackend RppBackend::RPP_HOST_BACKEND or RppBackend::RPP_HIP_BACKEND
 * @return @ref RppStatus
 * @retval RPP_SUCCESS Successful completion.
 * @retval RPP_ERROR_INVALID_SRC_DATATYPE src dtype is not supported.
 * @retval RPP_ERROR_INVALID_SRC_DIMS a source rank or innermost stride is not supported.
 * @retval RPP_ERROR_INVALID_DST_DIMS the dst rank or innermost stride is wrong.
 * @retval RPP_ERROR_INVALID_DIM_LENGTHS the ROI lengths cannot be broadcast together, or differ with broadcasting disabled.
 * @retval RPP_ERROR_INCOMPATIBLE_BACKEND @p executionBackend is HIP but the handle is not, or the library was built without HIP.
 */
// clang-format on
RppStatus rppt_tensor_xor_tensor(RppPtr_t srcPtr1, RppPtr_t srcPtr2,
                                 RpptGenericDescPtr srcGenericDescPtr1,
                                 RpptGenericDescPtr srcGenericDescPtr2, RppPtr_t dstPtr,
                                 RpptGenericDescPtr dstGenericDescPtr,
                                 RpptBroadcastMode broadcastMode, Rpp32u* roiTensor1,
                                 Rpp32u* roiTensor2, rppHandle_t rppHandle,
                                 RppBackend executionBackend);
/*! @}
 */

#ifdef __cplusplus
}
#endif
#endif  // RPPT_TENSOR_BITWISE_OPERATIONS_H
