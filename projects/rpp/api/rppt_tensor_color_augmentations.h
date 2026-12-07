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

#ifndef RPPT_TENSOR_COLOR_AUGMENTATIONS_H
#define RPPT_TENSOR_COLOR_AUGMENTATIONS_H

#include "rpp.h"
#include "rppdefs.h"
#ifdef __cplusplus
extern "C" {
#endif

/*!
 * \file
 * \brief RPPT Tensor Operations - Color Augmentations.
 * \defgroup group_rppt_tensor_color_augmentations RPPT Tensor Operations - Color Augmentations.
 * \brief RPPT Tensor Operations - Color Augmentations.
 */

/*! \addtogroup group_rppt_tensor_color_augmentations
 * @{
 */

// clang-format off
/*! \brief Brightness augmentation on HIP/HOST backend: dst = clamp(alpha * src + beta)
 * \details Changes the brightness of a batch of RGB (3 channel) / greyscale (1 channel) images.
 * beta is in 0-255 units for every dtype; it is scaled by 1/255 for F16/F32.
 * - srcPtr depth ranges - Rpp8u (0 to 255), Rpp16f (0 to 1), Rpp32f (0 to 1), Rpp8s (-128 to 127).
 * - dstPtr depth ranges - Will be same depth as srcPtr.
 * \image html img150x150.png Sample Input
 * \image html color_augmentations_brightness_img150x150.png Sample Output
 * \pre dtypes: U8, F16, F32, I8; src == dst.
 * \pre layouts: NCHW, NHWC; PKD3 <-> PLN3 toggles when c = 3.
 * \pre channels: 1, 3; src == dst.
 * \pre batch: 1 <= n <= handle batch size; src == dst.
 * \post The caller's ROI buffer is not modified.
 * \param [in] srcPtr source tensor in HIP memory (for HIP backend) or HOST memory (for HOST backend)
 * \param [in] srcDescPtr source tensor descriptor (offsetInBytes >= 0)
 * \param [out] dstPtr destination tensor in HIP memory (for HIP backend) or HOST memory (for HOST backend)
 * \param [in] dstDescPtr destination tensor descriptor (offsetInBytes >= 0)
 * \param [in] alphaTensor alpha values (1D tensor in pinned / HIP memory (for HIP backend) or HOST memory (for HOST backend), of size n, with 0 <= alpha <= 20 for each image)
 * \param [in] betaTensor beta values (1D tensor in pinned / HIP memory (for HIP backend) or HOST memory (for HOST backend), of size n, with 0 <= beta <= 255 for each image)
 * \param [in] roiTensorPtrSrc ROI data in HIP memory (for HIP backend) or HOST memory (for HOST backend), for each image in source tensor (2D tensor of size n * 4, in either format - XYWH(xy.x, xy.y, roiWidth, roiHeight) or LTRB(lt.x, lt.y, rb.x, rb.y))
 * \param [in] roiType ROI type used (RpptRoiType::XYWH or RpptRoiType::LTRB)
 * \param [in] rppHandle RPP HIP/HOST handle created with <tt>\ref rppCreate()</tt>
 * \param [in] executionBackend backend for execution (RppBackend::RPP_HOST_BACKEND or RppBackend::RPP_HIP_BACKEND)
 * \return A <tt> \ref RppStatus</tt> enumeration.
 * \retval RPP_SUCCESS Successful completion.
 * \retval RPP_ERROR_INVALID_SRC_DATATYPE src dtype is not supported.
 * \retval RPP_ERROR_INVALID_DST_DATATYPE dst dtype is not supported.
 * \retval RPP_ERROR_INVALID_SRC_OR_DST_DATATYPE dst dtype is supported but differs from src.
 * \retval RPP_ERROR_INVALID_SRC_LAYOUT src layout is not NCHW or NHWC.
 * \retval RPP_ERROR_INVALID_DST_LAYOUT dst layout is not NCHW or NHWC.
 * \retval RPP_ERROR_INVALID_SRC_CHANNELS src channel count is not 1 or 3.
 * \retval RPP_ERROR_INVALID_DST_CHANNELS dst channel count differs from src.
 * \retval RPP_ERROR_INVALID_ARGUMENTS src and dst batch sizes differ, or n is 0 or larger than the handle batch size.
 * \retval RPP_ERROR_INCOMPATIBLE_BACKEND executionBackend is HIP but the handle is not, or the library was built without HIP.
 */
// clang-format on
RppStatus rppt_brightness(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                          RpptDescPtr dstDescPtr, Rpp32f* alphaTensor, Rpp32f* betaTensor,
                          RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType, rppHandle_t rppHandle,
                          RppBackend executionBackend);

// clang-format off
/*! \brief Gamma correction augmentation on HIP/HOST backend: dst = (src / max)^gamma * max, with max the top of the depth range.
 * \details Applies a power-law tone curve to a batch of RGB (3 channel) / greyscale (1 channel) images.
 * - srcPtr depth ranges - Rpp8u (0 to 255), Rpp16f (0 to 1), Rpp32f (0 to 1), Rpp8s (-128 to 127).
 * - dstPtr depth ranges - Will be same depth as srcPtr.
 * \image html img150x150.png Sample Input
 * \image html color_augmentations_gamma_correction_img150x150.png Sample Output
 * \pre dtypes: U8, F16, F32, I8; src == dst.
 * \pre layouts: NCHW, NHWC; PKD3 <-> PLN3 toggles when c = 3.
 * \pre channels: 1, 3; src == dst.
 * \pre batch: 1 <= n <= handle batch size; src == dst.
 * \post The caller's ROI buffer is not modified.
 * \param [in] srcPtr source tensor in HIP memory (for HIP backend) or HOST memory (for HOST backend)
 * \param [in] srcDescPtr source tensor descriptor (offsetInBytes >= 0)
 * \param [out] dstPtr destination tensor in HIP memory (for HIP backend) or HOST memory (for HOST backend)
 * \param [in] dstDescPtr destination tensor descriptor (offsetInBytes >= 0)
 * \param [in] gammaTensor gamma values (1D tensor in pinned / HIP memory (for HIP backend) or HOST memory (for HOST backend), of size n, with gamma >= 0 for each image)
 * \param [in] roiTensorPtrSrc ROI data in HIP memory (for HIP backend) or HOST memory (for HOST backend), for each image in source tensor (2D tensor of size n * 4, in either format - XYWH(xy.x, xy.y, roiWidth, roiHeight) or LTRB(lt.x, lt.y, rb.x, rb.y))
 * \param [in] roiType ROI type used (RpptRoiType::XYWH or RpptRoiType::LTRB)
 * \param [in] rppHandle RPP HIP/HOST handle created with <tt>\ref rppCreate()</tt>
 * \param [in] executionBackend backend for execution (RppBackend::RPP_HOST_BACKEND or RppBackend::RPP_HIP_BACKEND)
 * \return A <tt> \ref RppStatus</tt> enumeration.
 * \retval RPP_SUCCESS Successful completion.
 * \retval RPP_ERROR_INVALID_SRC_DATATYPE src dtype is not supported.
 * \retval RPP_ERROR_INVALID_DST_DATATYPE dst dtype is not supported.
 * \retval RPP_ERROR_INVALID_SRC_OR_DST_DATATYPE dst dtype is supported but differs from src.
 * \retval RPP_ERROR_INVALID_SRC_LAYOUT src layout is not NCHW or NHWC.
 * \retval RPP_ERROR_INVALID_DST_LAYOUT dst layout is not NCHW or NHWC.
 * \retval RPP_ERROR_INVALID_SRC_CHANNELS src channel count is not 1 or 3.
 * \retval RPP_ERROR_INVALID_DST_CHANNELS dst channel count differs from src.
 * \retval RPP_ERROR_INVALID_ARGUMENTS src and dst batch sizes differ, or n is 0 or larger than the handle batch size.
 * \retval RPP_ERROR_INCOMPATIBLE_BACKEND executionBackend is HIP but the handle is not, or the library was built without HIP.
 */
// clang-format on
RppStatus rppt_gamma_correction(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                                RpptDescPtr dstDescPtr, Rpp32f* gammaTensor,
                                RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                rppHandle_t rppHandle, RppBackend executionBackend);

/*! \brief Blend augmentation on HIP/HOST backend for a NCHW/NHWC layout tensor
 * \details The blend augmentation performs an alpha-blending operation for a batch of RGB(3
 * channel) / greyscale(1 channel) images with an NHWC/NCHW tensor layout.<br>
 * - srcPtr depth ranges - Rpp8u (0 to 255), Rpp16f (0 to 1), Rpp32f (0 to 1), Rpp8s (-128 to 127).
 * - dstPtr depth ranges - Will be same depth as srcPtr.
 * \image html img150x150.png Sample Input1
 * \image html img150x150_2.png Sample Input2
 * \image html color_augmentations_blend_img150x150.png Sample Output
 * \param [in] srcPtr1 source1 tensor in HIP memory (for HIP backend) or HOST memory (for HOST
 * backend) \param [in] srcPtr2 source2 tensor in HIP memory (for HIP backend) or HOST memory (for
 * HOST backend) \param [in] srcDescPtr source tensor descriptor (Restrictions - numDims = 4,
 * offsetInBytes >= 0, dataType = U8/F16/F32/I8, layout = NCHW/NHWC, c = 1/3) \param [out] dstPtr
 * destination tensor in HIP memory (for HIP backend) or HOST memory (for HOST backend) \param [in]
 * dstDescPtr destination tensor descriptor (Restrictions - numDims = 4, offsetInBytes >= 0,
 * dataType = U8/F16/F32/I8, layout = NCHW/NHWC, c = same as that of srcDescPtr) \param [in]
 * alphaTensor alpha values for alpha-blending (1D tensor in pinned / HIP memory (for HIP backend)
 * or HOST memory (for HOST backend), of size batchSize with the transparency factor transparency
 * factor 0 <= alpha <= 1 for each image in batch) \param [in] roiTensorPtrSrc ROI data in HIP
 * memory (for HIP backend) or HOST memory (for HOST backend), for each image in source tensor (2D
 * tensor of size batchSize * 4, in either format - XYWH(xy.x, xy.y, roiWidth, roiHeight) or
 * LTRB(lt.x, lt.y, rb.x, rb.y)) \param [in] roiType ROI type used (RpptRoiType::XYWH or
 * RpptRoiType::LTRB) \param [in] rppHandle RPP HIP/HOST handle created with <tt>\ref
 * rppCreate()</tt> \param [in] executionBackend backend for execution (RppBackend::RPP_HOST_BACKEND
 * or RppBackend::RPP_HIP_BACKEND) \return A <tt> \ref RppStatus</tt> enumeration. \retval
 * RPP_SUCCESS Successful completion. \retval RPP_ERROR* Unsuccessful completion.
 */
RppStatus rppt_blend(RppPtr_t srcPtr1, RppPtr_t srcPtr2, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                     RpptDescPtr dstDescPtr, Rpp32f* alphaTensor, RpptROIPtr roiTensorPtrSrc,
                     RpptRoiType roiType, rppHandle_t rppHandle, RppBackend executionBackend);

/*! \brief Hue augmentation on HIP/HOST backend for a NCHW/NHWC layout tensor
 * \details The Hue augmentation does a modification of hue on a batch of RGB(3 channel) images with
 * an NHWC/NCHW tensor layout.<br>
 * - srcPtr depth ranges - Rpp8u (0 to 255), Rpp16f (0 to 1), Rpp32f (0 to 1), Rpp8s (-128 to 127).
 * - dstPtr depth ranges - Will be same depth as srcPtr.
 * \image html img150x150.png Sample Input
 * \image html color_augmentations_hue_img150x150.png Sample Output
 * \param [in] srcPtr source tensor in HIP memory (for HIP backend) or HOST memory (for HOST
 * backend) \param [in] srcDescPtr source tensor descriptor (Restrictions - numDims = 4,
 * offsetInBytes >= 0, dataType = U8/F16/F32/I8, layout = NCHW/NHWC, c = 3) \param [out] dstPtr
 * destination tensor in HIP memory (for HIP backend) or HOST memory (for HOST backend) \param [in]
 * dstDescPtr destination tensor descriptor (Restrictions - numDims = 4, offsetInBytes >= 0,
 * dataType = U8/F16/F32/I8, layout = NCHW/NHWC, c = 3) \param [in] hueTensor hue modification
 * parameter for hue calculation (1D tensor in pinned / HIP memory (for HIP backend) or HOST memory
 * (for HOST backend), of size batchSize with 0 <= hueTensor[i] <= 359 for each image in batch)
 * \param [in] roiTensorPtrSrc ROI data in HIP memory (for HIP backend) or HOST memory (for HOST
 * backend), for each image in source tensor (2D tensor of size batchSize * 4, in either format -
 * XYWH(xy.x, xy.y, roiWidth, roiHeight) or LTRB(lt.x, lt.y, rb.x, rb.y)) \param [in] roiType ROI
 * type used (RpptRoiType::XYWH or RpptRoiType::LTRB) \param [in] rppHandle RPP HIP/HOST handle
 * created with <tt>\ref rppCreate()</tt> \param [in] executionBackend backend for execution
 * (RppBackend::RPP_HOST_BACKEND or RppBackend::RPP_HIP_BACKEND) \return A <tt> \ref RppStatus</tt>
 * enumeration. \retval RPP_SUCCESS Successful completion. \retval RPP_ERROR* Unsuccessful
 * completion.
 */
RppStatus rppt_hue(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr, RpptDescPtr dstDescPtr,
                   Rpp32f* hueTensor, RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                   rppHandle_t rppHandle, RppBackend executionBackend);

/*! \brief Saturation augmentation on HIP/HOST backend for a NCHW/NHWC layout tensor
 * \details The Saturation augmentation does a modification of saturation on a batch of RGB(3
 * channel) images with an NHWC/NCHW tensor layout.<br>
 * - srcPtr depth ranges - Rpp8u (0 to 255), Rpp16f (0 to 1), Rpp32f (0 to 1), Rpp8s (-128 to 127).
 * - dstPtr depth ranges - Will be same depth as srcPtr.
 * \image html img150x150.png Sample Input
 * \image html color_augmentations_saturation_img150x150.png Sample Output
 * \param [in] srcPtr source tensor in HIP memory (for HIP backend) or HOST memory (for HOST
 * backend) \param [in] srcDescPtr source tensor descriptor (Restrictions - numDims = 4,
 * offsetInBytes >= 0, dataType = U8/F16/F32/I8, layout = NCHW/NHWC, c = 3) \param [out] dstPtr
 * destination tensor in HIP memory (for HIP backend) or HOST memory (for HOST backend) \param [in]
 * dstDescPtr destination tensor descriptor (Restrictions - numDims = 4, offsetInBytes >= 0,
 * dataType = U8/F16/F32/I8, layout = NCHW/NHWC, c = 3) \param [in] saturationTensor saturation
 * modification parameter for saturation calculation (1D tensor in pinned / HIP memory (for HIP
 * backend) or HOST memory (for HOST backend), of size batchSize with saturationTensor[i] >= 0 for
 * each image in batch) \param [in] roiTensorPtrSrc ROI data in HIP memory (for HIP backend) or HOST
 * memory (for HOST backend), for each image in source tensor (2D tensor of size batchSize * 4, in
 * either format - XYWH(xy.x, xy.y, roiWidth, roiHeight) or LTRB(lt.x, lt.y, rb.x, rb.y)) \param
 * [in] roiType ROI type used (RpptRoiType::XYWH or RpptRoiType::LTRB) \param [in] rppHandle RPP
 * HIP/HOST handle created with <tt>\ref rppCreate()</tt> \param [in] executionBackend backend for
 * execution (RppBackend::RPP_HOST_BACKEND or RppBackend::RPP_HIP_BACKEND) \return A <tt> \ref
 * RppStatus</tt> enumeration. \retval RPP_SUCCESS Successful completion. \retval RPP_ERROR*
 * Unsuccessful completion.
 */
RppStatus rppt_saturation(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                          RpptDescPtr dstDescPtr, Rpp32f* saturationTensor,
                          RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType, rppHandle_t rppHandle,
                          RppBackend executionBackend);

/*! \brief Color Twist augmentation on HIP/HOST backend for a NCHW/NHWC layout tensor
 * \details The color twist augmentation does a fused modification of brightness, contrast, hue and
 * saturation on a batch of RGB(3 channel) / greyscale(1 channel) images with an NHWC/NCHW tensor
 * layout.<br>
 * - srcPtr depth ranges - Rpp8u (0 to 255), Rpp16f (0 to 1), Rpp32f (0 to 1), Rpp8s (-128 to 127).
 * - dstPtr depth ranges - Will be same depth as srcPtr.
 * \image html img150x150.png Sample Input
 * \image html color_augmentations_color_twist_img150x150.png Sample Output
 * \param [in] srcPtr source tensor in HIP memory (for HIP backend) or HOST memory (for HOST
 * backend) \param [in] srcDescPtr source tensor descriptor (Restrictions - numDims = 4,
 * offsetInBytes >= 0, dataType = U8/F16/F32/I8, layout = NCHW/NHWC, c = 1/3) \param [out] dstPtr
 * destination tensor in HIP memory (for HIP backend) or HOST memory (for HOST backend) \param [in]
 * dstDescPtr destination tensor descriptor (Restrictions - numDims = 4, offsetInBytes >= 0,
 * dataType = U8/F16/F32/I8, layout = NCHW/NHWC, c = same as that of srcDescPtr) \param [in]
 * brightnessTensor brightness modification parameter for color_twist calculation (1D tensor in
 * pinned / HIP memory (for HIP backend) or HOST memory (for HOST backend), of size batchSize with 0
 * < brightnessTensor[i] <= 20 for each image in batch) \param [in] contrastTensor contrast
 * modification parameter for color_twist calculation (1D tensor in pinned / HIP memory (for HIP
 * backend) or HOST memory (for HOST backend), of size batchSize with 0 < contrastTensor[i] <= 255
 * for each image in batch) \param [in] hueTensor hue modification parameter for color_twist
 * calculation (1D tensor in pinned / HIP memory (for HIP backend) or HOST memory (for HOST
 * backend), of size batchSize with 0 <= hueTensor[i] <= 359 for each image in batch) \param [in]
 * saturationTensor saturation modification parameter for color_twist calculation (1D tensor in
 * pinned / HIP memory (for HIP backend) or HOST memory (for HOST backend), of size batchSize with
 * saturationTensor[i] >= 0 for each image in batch) \param [in] roiTensorPtrSrc ROI data in HIP
 * memory (for HIP backend) or HOST memory (for HOST backend), for each image in source tensor (2D
 * tensor of size batchSize * 4, in either format - XYWH(xy.x, xy.y, roiWidth, roiHeight) or
 * LTRB(lt.x, lt.y, rb.x, rb.y)) \param [in] roiType ROI type used (RpptRoiType::XYWH or
 * RpptRoiType::LTRB) \param [in] rppHandle RPP HIP/HOST handle created with <tt>\ref
 * rppCreate()</tt> \param [in] executionBackend backend for execution (RppBackend::RPP_HOST_BACKEND
 * or RppBackend::RPP_HIP_BACKEND) \return A <tt> \ref RppStatus</tt> enumeration. \retval
 * RPP_SUCCESS Successful completion. \retval RPP_ERROR* Unsuccessful completion.
 */
RppStatus rppt_color_twist(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                           RpptDescPtr dstDescPtr, Rpp32f* brightnessTensor, Rpp32f* contrastTensor,
                           Rpp32f* hueTensor, Rpp32f* saturationTensor, RpptROIPtr roiTensorPtrSrc,
                           RpptRoiType roiType, rppHandle_t rppHandle, RppBackend executionBackend);

/*! \brief Color Jitter augmentation on HOST backend for a NCHW/NHWC layout tensor
 * \details The color jitter augmentation does a fused modification of brightness, contrast, hue and
 * saturation on a batch of RGB(3 channel) / greyscale(1 channel) images with an NHWC/NCHW tensor
 * layout.<br>
 * - srcPtr depth ranges - Rpp8u (0 to 255), Rpp16f (0 to 1), Rpp32f (0 to 1), Rpp8s (-128 to 127).
 * - dstPtr depth ranges - Will be same depth as srcPtr.
 * \image html img150x150.png Sample Input
 * \image html color_augmentations_color_jitter_img150x150.png Sample Output
 * \param [in] srcPtr source tensor in HOST memory
 * \param [in] srcDescPtr source tensor descriptor (Restrictions - numDims = 4, offsetInBytes >= 0,
 * dataType = U8/F16/F32/I8, layout = NCHW/NHWC, c = 1/3) \param [out] dstPtr destination tensor in
 * HOST memory \param [in] dstDescPtr destination tensor descriptor (Restrictions - numDims = 4,
 * offsetInBytes >= 0, dataType = U8/F16/F32/I8, layout = NCHW/NHWC, c = same as that of srcDescPtr)
 * \param [in] brightnessTensor brightness modification parameter for color_jitter calculation (1D
 * tensor in HOST memory, of size batchSize with 0 < brightnessTensor[i] <= 20 for each image in
 * batch) \param [in] contrastTensor contrast modification parameter for color_jitter calculation
 * (1D tensor in HOST memory, of size batchSize with 0 < contrastTensor[i] <= 255 for each image in
 * batch) \param [in] hueTensor hue modification parameter for color_jitter calculation (1D tensor
 * in HOST memory, of size batchSize with 0 <= hueTensor[i] <= 359 for each image in batch) \param
 * [in] saturationTensor saturation modification parameter for color_jitter calculation (1D tensor
 * in HOST memory, of size batchSize with saturationTensor[i] >= 0 for each image in batch) \param
 * [in] roiTensorPtrSrc ROI data in HOST memory, for each image in source tensor (2D tensor of size
 * batchSize * 4, in either format - XYWH(xy.x, xy.y, roiWidth, roiHeight) or LTRB(lt.x, lt.y, rb.x,
 * rb.y)) \param [in] roiType ROI type used (RpptRoiType::XYWH or RpptRoiType::LTRB) \param [in]
 * rppHandle RPP HOST handle created with <tt>\ref rppCreate()</tt> \param [in] executionBackend
 * backend for execution (RppBackend::RPP_HOST_BACKEND or RppBackend::RPP_HIP_BACKEND) \return A
 * <tt> \ref RppStatus</tt> enumeration. \retval RPP_SUCCESS Successful completion. \retval
 * RPP_ERROR* Unsuccessful completion.
 */
RppStatus rppt_color_jitter(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                            RpptDescPtr dstDescPtr, Rpp32f* brightnessTensor,
                            Rpp32f* contrastTensor, Rpp32f* hueTensor, Rpp32f* saturationTensor,
                            RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType, rppHandle_t rppHandle,
                            RppBackend executionBackend);

/*! \brief Color Cast augmentation on HIP/HOST backend for a NCHW/NHWC layout tensor
 * \details The color cast augmentation does an alpha-blending operation between srcPtr and constant
 * R/G/B values taken as input, on a batch of RGB(3 channel) / greyscale(1 channel) images with an
 * NHWC/NCHW tensor layout.<br>
 * - srcPtr depth ranges - Rpp8u (0 to 255), Rpp16f (0 to 1), Rpp32f (0 to 1), Rpp8s (-128 to 127).
 * - dstPtr depth ranges - Will be same depth as srcPtr.
 * \image html img150x150.png Sample Input
 * \image html color_augmentations_color_cast_img150x150.png Sample Output
 * \param [in] srcPtr source tensor in HIP memory (for HIP backend) or HOST memory (for HOST
 * backend) \param [in] srcDescPtr source tensor descriptor (Restrictions - numDims = 4,
 * offsetInBytes >= 0, dataType = U8/F16/F32/I8, layout = NCHW/NHWC, c = 1/3) \param [out] dstPtr
 * destination tensor in HIP memory (for HIP backend) or HOST memory (for HOST backend) \param [in]
 * dstDescPtr destination tensor descriptor (Restrictions - numDims = 4, offsetInBytes >= 0,
 * dataType = U8/F16/F32/I8, layout = NCHW/NHWC, c = same as that of srcDescPtr) \param [in]
 * rgbTensor R/G/B values for color casting calculation (2D tensor in pinned / HIP memory (for HIP
 * backend) or HOST memory (for HOST backend), of size sizeof(RpptRGB) * batchSize with 0 <=
 * rgbTensor[n].<R/G/B> <= 255 for each image in batch) \param [in] alphaTensor alpha values for
 * color casting calculation (1D tensor in pinned / HIP memory (for HIP backend) or HOST memory (for
 * HOST backend), of size sizeof(Rpp32f) * batchSize with alphaTensor[i] >= 0 for each image in
 * batch) \param [in] roiTensorPtrSrc ROI data in HIP memory (for HIP backend) or HOST memory (for
 * HOST backend), for each image in source tensor (2D tensor of size batchSize * 4, in either format
 * - XYWH(xy.x, xy.y, roiWidth, roiHeight) or LTRB(lt.x, lt.y, rb.x, rb.y)) \param [in] roiType ROI
 * type used (RpptRoiType::XYWH or RpptRoiType::LTRB) \param [in] rppHandle RPP HIP/HOST handle
 * created with <tt>\ref rppCreate()</tt> \param [in] executionBackend backend for execution
 * (RppBackend::RPP_HOST_BACKEND or RppBackend::RPP_HIP_BACKEND) \return A <tt> \ref RppStatus</tt>
 * enumeration. \retval RPP_SUCCESS Successful completion. \retval RPP_ERROR* Unsuccessful
 * completion.
 */
RppStatus rppt_color_cast(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                          RpptDescPtr dstDescPtr, RpptRGB* rgbTensor, Rpp32f* alphaTensor,
                          RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType, rppHandle_t rppHandle,
                          RppBackend executionBackend);

// clang-format off
/*! \brief Exposure augmentation on HIP/HOST backend: dst = src * 2^exposureFactor.
 * \details Changes the exposure of a batch of RGB (3 channel) / greyscale (1 channel) images, in stops.
 * - srcPtr depth ranges - Rpp8u (0 to 255), Rpp16f (0 to 1), Rpp32f (0 to 1), Rpp8s (-128 to 127).
 * - dstPtr depth ranges - Will be same depth as srcPtr.
 * \image html img150x150.png Sample Input
 * \image html color_augmentations_exposure_img150x150.png Sample Output
 * \pre dtypes: U8, F16, F32, I8; src == dst.
 * \pre layouts: NCHW, NHWC; PKD3 <-> PLN3 toggles when c = 3.
 * \pre channels: 1, 3; src == dst.
 * \pre batch: 1 <= n <= handle batch size; src == dst.
 * \post The caller's ROI buffer is not modified.
 * \param [in] srcPtr source tensor in HIP memory (for HIP backend) or HOST memory (for HOST backend)
 * \param [in] srcDescPtr source tensor descriptor (offsetInBytes >= 0)
 * \param [out] dstPtr destination tensor in HIP memory (for HIP backend) or HOST memory (for HOST backend)
 * \param [in] dstDescPtr destination tensor descriptor (offsetInBytes >= 0)
 * \param [in] exposureFactorTensor exposure factor values (1D tensor in pinned / HIP memory (for HIP backend) or HOST memory (for HOST backend), of size n, with exposureFactor >= 0 for each image)
 * \param [in] roiTensorPtrSrc ROI data in HIP memory (for HIP backend) or HOST memory (for HOST backend), for each image in source tensor (2D tensor of size n * 4, in either format - XYWH(xy.x, xy.y, roiWidth, roiHeight) or LTRB(lt.x, lt.y, rb.x, rb.y))
 * \param [in] roiType ROI type used (RpptRoiType::XYWH or RpptRoiType::LTRB)
 * \param [in] rppHandle RPP HIP/HOST handle created with <tt>\ref rppCreate()</tt>
 * \param [in] executionBackend backend for execution (RppBackend::RPP_HOST_BACKEND or RppBackend::RPP_HIP_BACKEND)
 * \return A <tt> \ref RppStatus</tt> enumeration.
 * \retval RPP_SUCCESS Successful completion.
 * \retval RPP_ERROR_INVALID_SRC_DATATYPE src dtype is not supported.
 * \retval RPP_ERROR_INVALID_DST_DATATYPE dst dtype is not supported.
 * \retval RPP_ERROR_INVALID_SRC_OR_DST_DATATYPE dst dtype is supported but differs from src.
 * \retval RPP_ERROR_INVALID_SRC_LAYOUT src layout is not NCHW or NHWC.
 * \retval RPP_ERROR_INVALID_DST_LAYOUT dst layout is not NCHW or NHWC.
 * \retval RPP_ERROR_INVALID_SRC_CHANNELS src channel count is not 1 or 3.
 * \retval RPP_ERROR_INVALID_DST_CHANNELS dst channel count differs from src.
 * \retval RPP_ERROR_INVALID_ARGUMENTS src and dst batch sizes differ, or n is 0 or larger than the handle batch size.
 * \retval RPP_ERROR_INCOMPATIBLE_BACKEND executionBackend is HIP but the handle is not, or the library was built without HIP.
 */
// clang-format on
RppStatus rppt_exposure(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                        RpptDescPtr dstDescPtr, Rpp32f* exposureFactorTensor,
                        RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType, rppHandle_t rppHandle,
                        RppBackend executionBackend);

// clang-format off
/*! \brief Contrast augmentation on HIP/HOST backend: dst = (src - contrastCenter) * contrastFactor + contrastCenter.
 * \details Adjusts the contrast of a batch of RGB (3 channel) / greyscale (1 channel) images about a per-image center.
 * - srcPtr depth ranges - Rpp8u (0 to 255), Rpp16f (0 to 1), Rpp32f (0 to 1), Rpp8s (-128 to 127).
 * - dstPtr depth ranges - Will be same depth as srcPtr.
 * \image html img150x150.png Sample Input
 * \image html color_augmentations_contrast_img150x150.png Sample Output
 * \pre dtypes: U8, F16, F32, I8; src == dst.
 * \pre layouts: NCHW, NHWC; PKD3 <-> PLN3 toggles when c = 3.
 * \pre channels: 1, 3; src == dst.
 * \pre batch: 1 <= n <= handle batch size; src == dst.
 * \post The caller's ROI buffer is not modified.
 * \param [in] srcPtr source tensor in HIP memory (for HIP backend) or HOST memory (for HOST backend)
 * \param [in] srcDescPtr source tensor descriptor (offsetInBytes >= 0)
 * \param [out] dstPtr destination tensor in HIP memory (for HIP backend) or HOST memory (for HOST backend)
 * \param [in] dstDescPtr destination tensor descriptor (offsetInBytes >= 0)
 * \param [in] contrastFactorTensor contrast factor values (1D tensor in pinned / HIP memory (for HIP backend) or HOST memory (for HOST backend), of size n, with contrastFactor > 0 for each image)
 * \param [in] contrastCenterTensor contrast center values in 0-255 units for every dtype (1D tensor in pinned / HIP memory (for HIP backend) or HOST memory (for HOST backend), of size n)
 * \param [in] roiTensorPtrSrc ROI data in HIP memory (for HIP backend) or HOST memory (for HOST backend), for each image in source tensor (2D tensor of size n * 4, in either format - XYWH(xy.x, xy.y, roiWidth, roiHeight) or LTRB(lt.x, lt.y, rb.x, rb.y))
 * \param [in] roiType ROI type used (RpptRoiType::XYWH or RpptRoiType::LTRB)
 * \param [in] rppHandle RPP HIP/HOST handle created with <tt>\ref rppCreate()</tt>
 * \param [in] executionBackend backend for execution (RppBackend::RPP_HOST_BACKEND or RppBackend::RPP_HIP_BACKEND)
 * \return A <tt> \ref RppStatus</tt> enumeration.
 * \retval RPP_SUCCESS Successful completion.
 * \retval RPP_ERROR_INVALID_SRC_DATATYPE src dtype is not supported.
 * \retval RPP_ERROR_INVALID_DST_DATATYPE dst dtype is not supported.
 * \retval RPP_ERROR_INVALID_SRC_OR_DST_DATATYPE dst dtype is supported but differs from src.
 * \retval RPP_ERROR_INVALID_SRC_LAYOUT src layout is not NCHW or NHWC.
 * \retval RPP_ERROR_INVALID_DST_LAYOUT dst layout is not NCHW or NHWC.
 * \retval RPP_ERROR_INVALID_SRC_CHANNELS src channel count is not 1 or 3.
 * \retval RPP_ERROR_INVALID_DST_CHANNELS dst channel count differs from src.
 * \retval RPP_ERROR_INVALID_ARGUMENTS src and dst batch sizes differ, or n is 0 or larger than the handle batch size.
 * \retval RPP_ERROR_INCOMPATIBLE_BACKEND executionBackend is HIP but the handle is not, or the library was built without HIP.
 */
// clang-format on
RppStatus rppt_contrast(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                        RpptDescPtr dstDescPtr, Rpp32f* contrastFactorTensor,
                        Rpp32f* contrastCenterTensor, RpptROIPtr roiTensorPtrSrc,
                        RpptRoiType roiType, rppHandle_t rppHandle, RppBackend executionBackend);

/*! \brief Look Up Table augmentation on HIP/HOST backend for a NCHW/NHWC layout tensor
 * \details The lut augmentation provides support for a look-up-table based modification of a batch
 * of RGB(3 channel) / greyscale(1 channel) images with an NHWC/NCHW tensor layout.<br>
 * - srcPtr depth ranges - Rpp8u (0 to 255), Rpp16f (0 to 1), Rpp32f (0 to 1), Rpp8s (-128 to 127).
 * - dstPtr depth ranges - Will be same depth as srcPtr.
 * \image html img150x150.png Sample Input
 * \image html color_augmentations_lut_img150x150.png Sample Output
 * \param [in] srcPtr source tensor in HIP memory (for HIP backend) or HOST memory (for HOST
 * backend) \param [in] srcDescPtr source tensor descriptor (Restrictions - numDims = 4,
 * offsetInBytes >= 0, dataType = U8/F16/F32/I8, layout = NCHW/NHWC, c = 1/3) \param [out] dstPtr
 * destination tensor in HIP memory (for HIP backend) or HOST memory (for HOST backend) \param [in]
 * dstDescPtr destination tensor descriptor (Restrictions - numDims = 4, offsetInBytes >= 0,
 * dataType = U8/F16/F32/I8, layout = NCHW/NHWC, c = same as that of srcDescPtr) \param [in] lutPtr
 * lut Array in pinned / HOST memory (for HIP backend) or HOST memory (for HOST backend), containing
 * a single integer look up table of length 65536, to be used for all images in the batch \param
 * [in] roiTensorPtrSrc ROI data in HIP memory (for HIP backend) or HOST memory (for HOST backend),
 * for each image in source tensor (2D tensor of size batchSize * 4, in either format - XYWH(xy.x,
 * xy.y, roiWidth, roiHeight) or LTRB(lt.x, lt.y, rb.x, rb.y)) \param [in] roiType ROI type used
 * (RpptRoiType::XYWH or RpptRoiType::LTRB) \param [in] rppHandle RPP HIP/HOST handle created with
 * <tt>\ref rppCreate()</tt> \param [in] executionBackend backend for execution
 * (RppBackend::RPP_HOST_BACKEND or RppBackend::RPP_HIP_BACKEND) \return A <tt> \ref RppStatus</tt>
 * enumeration. \retval RPP_SUCCESS Successful completion. \retval RPP_ERROR* Unsuccessful
 * completion.
 */
RppStatus rppt_lut(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr, RpptDescPtr dstDescPtr,
                   RppPtr_t lutPtr, RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                   rppHandle_t rppHandle, RppBackend executionBackend);

/*! \brief Color Temperature augmentation on HIP/HOST backend for a NCHW/NHWC layout tensor
 * \details The color temperature augmentation does a image temperature adjustment operation, taking
 * a pixel adjustment value as argument for each image in a batch of RGB(3 channel) with an
 * NHWC/NCHW tensor layout.<br>
 * - srcPtr depth ranges - Rpp8u (0 to 255), Rpp16f (0 to 1), Rpp32f (0 to 1), Rpp8s (-128 to 127).
 * - dstPtr depth ranges - Will be same depth as srcPtr.
 * \image html img150x150.png Sample Input
 * \image html color_augmentations_color_temperature_img150x150.png Sample Output
 * \param [in] srcPtr source tensor in HIP memory (for HIP backend) or HOST memory (for HOST
 * backend) \param [in] srcDescPtr source tensor descriptor (Restrictions - numDims = 4,
 * offsetInBytes >= 0, dataType = U8/F16/F32/I8, layout = NCHW/NHWC, c = 1/3) \param [out] dstPtr
 * destination tensor in HIP memory (for HIP backend) or HOST memory (for HOST backend) \param [in]
 * dstDescPtr destination tensor descriptor (Restrictions - numDims = 4, offsetInBytes >= 0,
 * dataType = U8/F16/F32/I8, layout = NCHW/NHWC, c = same as that of srcDescPtr) \param [in]
 * adjustmentValueTensor adjustment values for color temperature calculation (1D tensor in pinned /
 * HIP memory (for HIP backend) or HOST memory (for HOST backend), of size batchSize with -100 <=
 * adjustmentValueTensor[i] >= 100 for each image in batch) \param [in] roiTensorPtrSrc ROI data in
 * HIP memory (for HIP backend) or HOST memory (for HOST backend), for each image in source tensor
 * (2D tensor of size batchSize * 4, in either format - XYWH(xy.x, xy.y, roiWidth, roiHeight) or
 * LTRB(lt.x, lt.y, rb.x, rb.y)) \param [in] roiType ROI type used (RpptRoiType::XYWH or
 * RpptRoiType::LTRB) \param [in] rppHandle RPP HIP/HOST handle created with <tt>\ref
 * rppCreate()</tt> \param [in] executionBackend backend for execution (RppBackend::RPP_HOST_BACKEND
 * or RppBackend::RPP_HIP_BACKEND) \return A <tt> \ref RppStatus</tt> enumeration. \retval
 * RPP_SUCCESS Successful completion. \retval RPP_ERROR* Unsuccessful completion.
 */
RppStatus rppt_color_temperature(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                                 RpptDescPtr dstDescPtr, Rpp32s* adjustmentValueTensor,
                                 RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                 rppHandle_t rppHandle, RppBackend executionBackend);

/*! \brief Histogram Equalize augmentation on HIP/HOST backend for a NCHW/NHWC layout tensor
 * \details The histogram equalize augmentation performs histogram equalization on a batch of RGB(3
 * channel) / greyscale(1 channel) images with an NHWC/NCHW tensor layout.<br> For RGB images,
 * equalization is performed on the luminance (Y) channel in YCbCr color space, preserving
 * chrominance information.<br>
 * - srcPtr depth ranges - Rpp8u (0 to 255).
 * - dstPtr depth ranges - Rpp8u (0 to 255).
 * \image html img150x150.png Sample Input
 * \image html color_augmentations_histogram_equalize_img150x150.png Sample Output
 * \param [in] srcPtr source tensor in HIP memory (for HIP backend) or HOST memory (for HOST
 * backend) \param [in] srcDescPtr source tensor descriptor (Restrictions - numDims = 4,
 * offsetInBytes >= 0, dataType = U8, layout = NCHW/NHWC, c = 1/3) \param [out] dstPtr destination
 * tensor in HIP memory (for HIP backend) or HOST memory (for HOST backend) \param [in] dstDescPtr
 * destination tensor descriptor (Restrictions - numDims = 4, offsetInBytes >= 0, dataType = U8,
 * layout = NCHW/NHWC, c = same as that of srcDescPtr) \param [in] roiTensorPtrSrc ROI data in HIP
 * memory (for HIP backend) or HOST memory (for HOST backend), for each image in source tensor (2D
 * tensor of size batchSize * 4, in either format - XYWH(xy.x, xy.y, roiWidth, roiHeight) or
 * LTRB(lt.x, lt.y, rb.x, rb.y)) \param [in] roiType ROI type used (RpptRoiType::XYWH or
 * RpptRoiType::LTRB) \param [in] rppHandle RPP HIP/HOST handle created with <tt>\ref
 * rppCreate()</tt> \param [in] executionBackend backend for execution (RppBackend::RPP_HOST_BACKEND
 * or RppBackend::RPP_HIP_BACKEND) \return A <tt> \ref RppStatus</tt> enumeration. \retval
 * RPP_SUCCESS Successful completion. \retval RPP_ERROR* Unsuccessful completion.
 */
RppStatus rppt_histogram_equalize(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                                  RpptDescPtr dstDescPtr, RpptROIPtr roiTensorPtrSrc,
                                  RpptRoiType roiType, rppHandle_t rppHandle,
                                  RppBackend executionBackend);

/*! \brief Tone Map augmentation on HOST backend for a NCHW/NHWC layout tensor
 * \details The tone map augmentation performs Reinhard global tone mapping on a batch of RGB(3
 * channel) images with an NHWC/NCHW tensor layout.<br>
 * The algorithm computes pixel luminance using Rec.709 coefficients (L = 0.2126*R + 0.7152*G +
 * 0.0722*B), applies the Reinhard operator (L_mapped = L / (1 + L)) to compress the dynamic range,
 * and scales the RGB channels accordingly.<br>
 * - srcPtr depth ranges - Rpp8u (0 to 255), Rpp16f (0 to 1), Rpp32f (0 to 1), Rpp8s (-128 to 127).
 * - dstPtr depth ranges - Will be same depth as srcPtr.
 * \param [in] srcPtr source tensor in HOST memory
 * \param [in] srcDescPtr source tensor descriptor (Restrictions - numDims = 4,
 * offsetInBytes >= 0, dataType = U8/F16/F32/I8, layout = NCHW/NHWC, c = 1/3)
 * \param [out] dstPtr destination tensor in HOST memory
 * \param [in] dstDescPtr destination tensor descriptor (Restrictions - numDims = 4,
 * offsetInBytes >= 0, dataType = U8/F16/F32/I8, layout = NCHW/NHWC, c = same as that of srcDescPtr)
 * \param [in] gammaTensor gamma values for tone map gamma correction (1D tensor in HOST memory,
 * of size batchSize with gammaTensor[i] >= 0 for each image in batch)
 * \param [in] roiTensorPtrSrc ROI data in HOST memory, for each image in source tensor (2D
 * tensor of size batchSize * 4, in either format - XYWH(xy.x, xy.y, roiWidth, roiHeight) or
 * LTRB(lt.x, lt.y, rb.x, rb.y))
 * \param [in] roiType ROI type used (RpptRoiType::XYWH or RpptRoiType::LTRB)
 * \param [in] rppHandle RPP HOST handle created with <tt>\ref rppCreate()</tt>
 * \param [in] executionBackend backend for execution (RppBackend::RPP_HOST_BACKEND)
 * \return A <tt> \ref RppStatus</tt> enumeration.
 * \retval RPP_SUCCESS Successful completion.
 * \retval RPP_ERROR* Unsuccessful completion.
 */
RppStatus rppt_tone_map(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                        RpptDescPtr dstDescPtr, Rpp32f* gammaTensor, RpptROIPtr roiTensorPtrSrc,
                        RpptRoiType roiType, rppHandle_t rppHandle, RppBackend executionBackend);

/*! @}
 */

#ifdef __cplusplus
}
#endif
#endif  // RPPT_TENSOR_COLOR_AUGMENTATIONS_H
