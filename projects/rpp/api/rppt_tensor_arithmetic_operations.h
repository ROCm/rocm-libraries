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

#ifndef RPPT_TENSOR_ARITHMETIC_OPERATIONS_H
#define RPPT_TENSOR_ARITHMETIC_OPERATIONS_H

#include "rpp.h"
#include "rppdefs.h"
#ifdef __cplusplus
extern "C" {
#endif

/*!
 * \file
 * \brief RPPT Tensor Operations - Arithmetic Operations.
 * \defgroup group_rppt_tensor_arithmetic_operations RPPT Tensor Operations - Arithmetic Operations.
 * \brief RPPT Tensor Operations - Arithmetic Operations.
 */

/*! \addtogroup group_rppt_tensor_arithmetic_operations
 * @{
 */

/*! \brief Fused multiply add scalar augmentation on HIP/HOST backend
 * \details This function performs the fmadd operation on a batch of 4D tensors.
 *          It multiplies each element of the source tensor by a corresponding element in the
 * 'mulTensor', adds a corresponding element from the 'addTensor', and stores the result in the
 * destination tensor. Support added for f32 -> f32 dataype.
 * \image html input150x150x4.gif "Sample Input"
 * \image html arithmetic_operations_fused_multiply_add_scalar_150x150x4.gif "Sample Output"
 * \param [in] srcPtr source tensor in HIP memory (for HIP backend) or HOST memory
 * (for HOST backend) \param[in] srcGenericDescPtr source tensor descriptor \param[out] dstPtr
 * destination tensor in HIP memory (for HIP backend) or HOST memory (for HOST backend) \param[in]
 * dstGenericDescPtr destination tensor descriptor \param[in] mulTensor mul values for fmadd
 * calculation (1D tensor in pinned / HIP memory (for HIP backend) or HOST memory (for HOST
 * backend), of batchSize Rpp32f values) \param[in] addTensor add values for fmadd calculation (1D
 * tensor in pinned / HIP memory (for HIP backend) or HOST memory (for HOST backend), of batchSize
 * Rpp32f values) \param[in] roiGenericPtrSrc ROI data for each image in source tensor (tensor of
 * batchSize RpptRoiGeneric values) \param[in] roiType ROI type used (RpptRoi3DType::XYZWHD or
 * RpptRoi3DType::LTFRBB) \param [in] rppHandle RPP HIP/HOST handle created with <tt>\ref
 * rppCreate()</tt> \return A <tt> \ref RppStatus</tt> enumeration. \retval RPP_SUCCESS Successful
 * completion. \retval RPP_ERROR* Unsuccessful completion.
 */
RppStatus rppt_fused_multiply_add_scalar(RppPtr_t srcPtr, RpptGenericDescPtr srcGenericDescPtr,
                                         RppPtr_t dstPtr, RpptGenericDescPtr dstGenericDescPtr,
                                         Rpp32f* mulTensor, Rpp32f* addTensor,
                                         RpptROI3DPtr roiGenericPtrSrc, RpptRoi3DType roiType,
                                         rppHandle_t rppHandle, RppBackend executionBackend);

/*! \brief Add scalar augmentation on HIP/HOST backend
 * \details This function performs the addition operation on a batch of 4D tensors.
 *          It adds a corresponding element from the 'addTensor' to source tensor, and stores the
 * result in the destination tensor. Support added for f32 -> f32 dataype.
 * \image html input150x150x4.gif "Sample Input"
 * \image html arithmetic_operations_add_scalar_150x150x4.gif "Sample Output"
 * \param [in] srcPtr source tensor in HIP memory (for HIP backend) or HOST memory
 * (for HOST backend) \param[in] srcGenericDescPtr source tensor descriptor \param[out] dstPtr
 * destination tensor in HIP memory (for HIP backend) or HOST memory (for HOST backend) \param[in]
 * dstGenericDescPtr destination tensor descriptor \param[in] addTensor add values for used for
 * addition (1D tensor in pinned / HIP memory (for HIP backend) or HOST memory (for HOST backend),
 * of batchSize Rpp32f values) \param[in] roiGenericPtrSrc ROI data for each image in source tensor
 * (tensor of batchSize RpptRoiGeneric values) \param[in] roiType ROI type used
 * (RpptRoi3DType::XYZWHD or RpptRoi3DType::LTFRBB) \param [in] rppHandle RPP HIP/HOST handle
 * created with <tt>\ref rppCreate()</tt> \return A <tt> \ref RppStatus</tt> enumeration. \retval
 * RPP_SUCCESS Successful completion. \retval RPP_ERROR* Unsuccessful completion.
 */
RppStatus rppt_add_scalar(RppPtr_t srcPtr, RpptGenericDescPtr srcGenericDescPtr, RppPtr_t dstPtr,
                          RpptGenericDescPtr dstGenericDescPtr, Rpp32f* addTensor,
                          RpptROI3DPtr roiGenericPtrSrc, RpptRoi3DType roiType,
                          rppHandle_t rppHandle, RppBackend executionBackend);

/*! \brief Subtract scalar augmentation on HIP/HOST backend
 * \details This function performs the subtraction operation on a batch of 4D tensors.
 *          It takes a corresponding element from 'subtractTensor' and subtracts it from source
 * tensor. Result is stored in the destination tensor. Support added for f32 -> f32 dataype.
 * \image html input150x150x4.gif "Sample Input"
 * \image html arithmetic_operations_subtract_scalar_150x150x4.gif "Sample Output"
 * \param [in] srcPtr source tensor in HIP memory (for HIP backend) or HOST memory
 * (for HOST backend) \param [in] srcGenericDescPtr source tensor descriptor \param [out] dstPtr
 * destination tensor in HIP memory (for HIP backend) or HOST memory (for HOST backend) \param [in]
 * dstGenericDescPtr destination tensor descriptor \param[in] subtractTensor subtract values for
 * used for subtraction (1D tensor in pinned / HIP memory (for HIP backend) or HOST memory (for HOST
 * backend), of batchSize Rpp32f values) \param[in] roiGenericPtrSrc ROI data for each image in
 * source tensor (tensor of batchSize RpptRoiGeneric values) \param[in] roiType ROI type used
 * (RpptRoi3DType::XYZWHD or RpptRoi3DType::LTFRBB) \param [in] rppHandle RPP HIP/HOST handle
 * created with <tt>\ref rppCreate()</tt> \return A <tt> \ref RppStatus</tt> enumeration. \retval
 * RPP_SUCCESS Successful completion. \retval RPP_ERROR* Unsuccessful completion.
 */
RppStatus rppt_subtract_scalar(RppPtr_t srcPtr, RpptGenericDescPtr srcGenericDescPtr,
                               RppPtr_t dstPtr, RpptGenericDescPtr dstGenericDescPtr,
                               Rpp32f* subtractTensor, RpptROI3DPtr roiGenericPtrSrc,
                               RpptRoi3DType roiType, rppHandle_t rppHandle,
                               RppBackend executionBackend);

/*! \brief Multiply scalar augmentation on HIP/HOST backend
 * \details This function performs the multiplication operation on a batch of 4D tensors.
 *          It takes a corresponding element from 'multiplyTensor' and multiplies it with source
 * tensor. Result is stored in the destination tensor. Support added for f32 -> f32 dataype.
 * \image html input150x150x4.gif "Sample Input"
 * \image html arithmetic_operations_multiply_scalar_150x150x4.gif "Sample Output"
 * \param [in] srcPtr source tensor in HIP memory (for HIP backend) or HOST memory
 * (for HOST backend) \param[in] srcGenericDescPtr source tensor descriptor \param[out] dstPtr
 * destination tensor in HIP memory (for HIP backend) or HOST memory (for HOST backend) \param[in]
 * dstGenericDescPtr destination tensor descriptor \param[in] mulTensor multiplier values for used
 * for multiplication (1D tensor in pinned / HIP memory (for HIP backend) or HOST memory (for HOST
 * backend), of batchSize Rpp32f values) \param[in] roiGenericPtrSrc ROI data for each image in
 * source tensor (tensor of batchSize RpptRoiGeneric values) \param[in] roiType ROI type used
 * (RpptRoi3DType::XYZWHD or RpptRoi3DType::LTFRBB) \param [in] rppHandle RPP HIP/HOST handle
 * created with <tt>\ref rppCreate()</tt> \return A <tt> \ref RppStatus</tt> enumeration. \retval
 * RPP_SUCCESS Successful completion. \retval RPP_ERROR* Unsuccessful completion.
 */
RppStatus rppt_multiply_scalar(RppPtr_t srcPtr, RpptGenericDescPtr srcGenericDescPtr,
                               RppPtr_t dstPtr, RpptGenericDescPtr dstGenericDescPtr,
                               Rpp32f* mulTensor, RpptROI3DPtr roiGenericPtrSrc,
                               RpptRoi3DType roiType, rppHandle_t rppHandle,
                               RppBackend executionBackend);

// clang-format off
/*! @brief Magnitude: element-wise Euclidean magnitude of two batches of 1- or 3-channel images.
 *
 * @f[ \mathrm{dst} = \mathrm{clamp}\left(\sqrt{\mathrm{src_1}^2 + \mathrm{src_2}^2}\right) @f]
 *
 * @details Computed in the 0-255 range for U8 and I8 (I8 values are offset by +128 first) and in 0-1 for F16/F32. Value ranges: U8 0 to 255, F16/F32 0 to 1, I8 -128 to 127; dst has the same range as src.
 *
 * @image html img150x150.png Sample Input1
 * @image html img150x150_2.png Sample Input2
 * @image html arithmetic_operations_magnitude_img150x150.png Sample Output
 *
 * @par Supported configurations
 * | Property | Values                 | src vs dst                          |
 * |----------|------------------------|-------------------------------------|
 * | dtypes   | U8, F16, F32, I8       | equal                               |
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
 * @retval RPP_ERROR_INVALID_SRC_DATATYPE src dtype is not supported.
 * @retval RPP_ERROR_INVALID_DST_DATATYPE dst dtype is not supported.
 * @retval RPP_ERROR_INVALID_SRC_OR_DST_DATATYPE dst dtype is supported but differs from src.
 * @retval RPP_ERROR_INVALID_SRC_LAYOUT src layout is not NCHW or NHWC.
 * @retval RPP_ERROR_INVALID_DST_LAYOUT dst layout is not NCHW or NHWC.
 * @retval RPP_ERROR_INVALID_SRC_CHANNELS src channel count is not 1 or 3.
 * @retval RPP_ERROR_INVALID_DST_CHANNELS dst channel count differs from src.
 * @retval RPP_ERROR_INVALID_ARGUMENTS src and dst batch sizes differ, or n is 0 or larger than the handle batch size.
 * @retval RPP_ERROR_INCOMPATIBLE_BACKEND @p executionBackend is HIP but the handle is not, or the library was built without HIP.
 */
// clang-format on
RppStatus rppt_magnitude(RppPtr_t srcPtr1, RppPtr_t srcPtr2, RpptDescPtr srcDescPtr,
                         RppPtr_t dstPtr, RpptDescPtr dstDescPtr, RpptROIPtr roiTensorPtrSrc,
                         RpptRoiType roiType, rppHandle_t rppHandle, RppBackend executionBackend);

/*! \brief Logarithm operation on HIP/HOST backend
 * \details Computes Log to base e(natural log) of the input for a given ND Tensor.
 *          Supports u8->f32, i8->f32, f16->f16 and f32->f32 datatypes.
 *          Uses Absolute of input for log computation and uses nextafter() if input is 0 to avoid
 * undefined result. \param [in] srcPtr source tensor in HIP memory (for HIP backend) or HOST memory
 * (for HOST backend) \param [in] srcGenericDescPtr source tensor descriptor \param [out] dstPtr
 * destination tensor in HIP memory (for HIP backend) or HOST memory (for HOST backend) \param [in]
 * dstGenericDescPtr destination tensor descriptor \param [in] roiTensor values to represent
 * dimensions of input tensor (tensor in pinned / HIP memory (for HIP backend) or HOST memory (for
 * HOST backend)) \param [in] rppHandle RPP HIP/HOST handle created with <tt>\ref rppCreate()</tt>
 * \return A <tt> \ref RppStatus</tt> enumeration.
 * \retval RPP_SUCCESS Successful completion.
 * \retval RPP_ERROR* Unsuccessful completion.
 */
RppStatus rppt_log(RppPtr_t srcPtr, RpptGenericDescPtr srcGenericDescPtr, RppPtr_t dstPtr,
                   RpptGenericDescPtr dstGenericDescPtr, Rpp32u* roiTensor, rppHandle_t rppHandle,
                   RppBackend executionBackend);

/*! \brief Log1p operation on HIP/HOST backend
 * \details Computes Log1p i.e (log(1 + x)) of the input for a given ND Tensor.
 *          Supports i16->f32 datatype.
 *          Uses Absolute of input for log1p computation to avoid undefined result.
 * \param [in] srcPtr source tensor in HIP memory (for HIP backend) or HOST memory (for HOST
 * backend) \param [in] srcGenericDescPtr source tensor descriptor \param [out] dstPtr destination
 * tensor in HIP memory (for HIP backend) or HOST memory (for HOST backend) \param [in]
 * dstGenericDescPtr destination tensor descriptor \param [in] roiTensor values to represent
 * dimensions of input tensor (tensor in pinned / HIP memory (for HIP backend) or HOST memory (for
 * HOST backend)) \param [in] rppHandle RPP HIP/HOST handle created with <tt>\ref rppCreate()</tt>
 * \return A <tt> \ref RppStatus</tt> enumeration.
 * \retval RPP_SUCCESS Successful completion.
 * \retval RPP_ERROR* Unsuccessful completion.
 */
RppStatus rppt_log1p(RppPtr_t srcPtr, RpptGenericDescPtr srcGenericDescPtr, RppPtr_t dstPtr,
                     RpptGenericDescPtr dstGenericDescPtr, Rpp32u* roiTensor, rppHandle_t rppHandle,
                     RppBackend executionBackend);

/*! \brief Tensor Add Tensor operation on HIP/HOST backend with tensor broadcasting support
 * \details Performs element-wise addition of two N-dimensional tensors.
 *          For every axis, the two input tensors must either have the same length or one of them
 * must be 1. DISABLE_BROADCAST can be chosen as broadcastMode only when every sample in the batch
 * has identical dimensions. \param [in] srcPtr1 source1 tensor in HIP memory (for HIP backend) or
 * HOST memory (for HOST backend) \param [in] srcPtr2 source2 tensor in HIP memory (for HIP backend)
 * or HOST memory (for HOST backend) \param [in] srcGenericDescPtr1 source1 tensor descriptor \param
 * [in] srcGenericDescPtr2 source2 tensor descriptor \param [out] dstPtr destination tensor in HIP
 * memory (for HIP backend) or HOST memory (for HOST backend) \param [in] dstGenericDescPtr
 * destination tensor descriptor \param [in] broadcastMode enum to represent broadcasting mode is
 * disabled or not, can be set based on input tensor shape \param [in] roiTensor1 values to
 * represent dimensions of first input tensor \param [in] roiTensor2 values to represent dimensions
 * of second input tensor \param [in] rppHandle RPP HIP/HOST handle created with <tt>\ref
 * rppCreate()</tt> \param [in] executionBackend Backend type (RPP_HOST_BACKEND or RPP_HIP_BACKEND)
 * \return A <tt> \ref RppStatus</tt> enumeration.
 * \retval RPP_SUCCESS Successful completion.
 * \retval RPP_ERROR* Unsuccessful completion.
 */
RppStatus rppt_tensor_add_tensor(RppPtr_t srcPtr1, RppPtr_t srcPtr2,
                                 RpptGenericDescPtr srcGenericDescPtr1,
                                 RpptGenericDescPtr srcGenericDescPtr2, RppPtr_t dstPtr,
                                 RpptGenericDescPtr dstGenericDescPtr,
                                 RpptBroadcastMode broadcastMode, Rpp32u* roiTensor1,
                                 Rpp32u* roiTensor2, rppHandle_t rppHandle,
                                 RppBackend executionBackend);

/*! \brief Tensor Subtract Tensor operation on HIP/HOST backend with tensor broadcasting support
 * \details Performs element-wise subtraction of two N-dimensional tensors.
 *          For every axis, the two input tensors must either have the same length or one of them
 * must be 1. DISABLE_BROADCAST can be chosen as broadcastMode only when every sample in the batch
 * has identical dimensions. \param [in] srcPtr1 source1 tensor in HIP memory (for HIP backend) or
 * HOST memory (for HOST backend) \param [in] srcPtr2 source2 tensor in HIP memory (for HIP backend)
 * or HOST memory (for HOST backend) \param [in] srcGenericDescPtr1 source1 tensor descriptor \param
 * [in] srcGenericDescPtr2 source2 tensor descriptor \param [out] dstPtr destination tensor in HIP
 * memory (for HIP backend) or HOST memory (for HOST backend) \param [in] dstGenericDescPtr
 * destination tensor descriptor \param [in] broadcastMode enum to represent broadcasting mode is
 * disabled or not, can be set based on input tensor shape \param [in] roiTensor1 values to
 * represent dimensions of first input tensor \param [in] roiTensor2 values to represent dimensions
 * of second input tensor \param [in] rppHandle RPP HIP/HOST handle created with <tt>\ref
 * rppCreate()</tt> \param [in] executionBackend Backend type (RPP_HOST_BACKEND or RPP_HIP_BACKEND)
 * \return A <tt> \ref RppStatus</tt> enumeration.
 * \retval RPP_SUCCESS Successful completion.
 * \retval RPP_ERROR* Unsuccessful completion.
 */
RppStatus rppt_tensor_subtract_tensor(RppPtr_t srcPtr1, RppPtr_t srcPtr2,
                                      RpptGenericDescPtr srcGenericDescPtr1,
                                      RpptGenericDescPtr srcGenericDescPtr2, RppPtr_t dstPtr,
                                      RpptGenericDescPtr dstGenericDescPtr,
                                      RpptBroadcastMode broadcastMode, Rpp32u* roiTensor1,
                                      Rpp32u* roiTensor2, rppHandle_t rppHandle,
                                      RppBackend executionBackend);

/*! \brief Tensor Multiply Tensor operation on HIP/HOST backend with tensor broadcasting support
 * \details Performs element-wise multiplication of two N-dimensional tensors.
 *          For every axis, the two input tensors must either have the same length or one of them
 * must be 1. DISABLE_BROADCAST can be chosen as broadcastMode only when every sample in the batch
 * has identical dimensions. \param [in] srcPtr1 source1 tensor in HIP memory (for HIP backend) or
 * HOST memory (for HOST backend) \param [in] srcPtr2 source2 tensor in HIP memory (for HIP backend)
 * or HOST memory (for HOST backend) \param [in] srcGenericDescPtr1 source1 tensor descriptor \param
 * [in] srcGenericDescPtr2 source2 tensor descriptor \param [out] dstPtr destination tensor in HIP
 * memory (for HIP backend) or HOST memory (for HOST backend) \param [in] dstGenericDescPtr
 * destination tensor descriptor \param [in] broadcastMode enum to represent broadcasting mode is
 * disabled or not, can be set based on input tensor shape \param [in] roiTensor1 values to
 * represent dimensions of first input tensor \param [in] roiTensor2 values to represent dimensions
 * of second input tensor \param [in] rppHandle RPP HIP/HOST handle created with <tt>\ref
 * rppCreate()</tt> \param [in] executionBackend Backend type (RPP_HOST_BACKEND or RPP_HIP_BACKEND)
 * \return A <tt> \ref RppStatus</tt> enumeration.
 * \retval RPP_SUCCESS Successful completion.
 * \retval RPP_ERROR* Unsuccessful completion.
 */
RppStatus rppt_tensor_multiply_tensor(RppPtr_t srcPtr1, RppPtr_t srcPtr2,
                                      RpptGenericDescPtr srcGenericDescPtr1,
                                      RpptGenericDescPtr srcGenericDescPtr2, RppPtr_t dstPtr,
                                      RpptGenericDescPtr dstGenericDescPtr,
                                      RpptBroadcastMode broadcastMode, Rpp32u* roiTensor1,
                                      Rpp32u* roiTensor2, rppHandle_t rppHandle,
                                      RppBackend executionBackend);

/*! \brief Tensor Divide Tensor operation on HIP/HOST backend with tensor broadcasting support
 * \details Performs element-wise division of two N-dimensional tensors.
 *          For every axis, the two input tensors must either have the same length or one of them
 * must be 1. DISABLE_BROADCAST can be chosen as broadcastMode only when every sample in the batch
 * has identical dimensions. \param [in] srcPtr1 source1 tensor in HIP memory (for HIP backend) or
 * HOST memory (for HOST backend) \param [in] srcPtr2 source2 tensor in HIP memory (for HIP backend)
 * or HOST memory (for HOST backend) \param [in] srcGenericDescPtr1 source1 tensor descriptor \param
 * [in] srcGenericDescPtr2 source2 tensor descriptor \param [out] dstPtr destination tensor in HIP
 * memory (for HIP backend) or HOST memory (for HOST backend) \param [in] dstGenericDescPtr
 * destination tensor descriptor \param [in] broadcastMode enum to represent broadcasting mode is
 * disabled or not, can be set based on input tensor shape \param [in] roiTensor1 values to
 * represent dimensions of first input tensor \param [in] roiTensor2 values to represent dimensions
 * of second input tensor \param [in] rppHandle RPP HIP/HOST handle created with <tt>\ref
 * rppCreate()</tt> \param [in] executionBackend Backend type (RPP_HOST_BACKEND or RPP_HIP_BACKEND)
 * \return A <tt> \ref RppStatus</tt> enumeration.
 * \retval RPP_SUCCESS Successful completion.
 * \retval RPP_ERROR* Unsuccessful completion.
 */
RppStatus rppt_tensor_divide_tensor(RppPtr_t srcPtr1, RppPtr_t srcPtr2,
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
#endif  // RPPT_TENSOR_ARITHMETIC_OPERATIONS_H
