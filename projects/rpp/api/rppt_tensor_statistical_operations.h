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

#ifndef RPPT_TENSOR_STATISTICAL_OPERATIONS_H
#define RPPT_TENSOR_STATISTICAL_OPERATIONS_H

#include "rpp.h"
#include "rppdefs.h"
#ifdef __cplusplus
extern "C" {
#endif

/*!
 * \file
 * \brief RPPT Tensor Operations - Statistical Operations.
 * \defgroup group_rppt_tensor_statistical_operations RPPT Tensor Operations - Statistical
 * Operations. \brief RPPT Tensor Operations - Statistical Operations.
 */

/*! \addtogroup group_rppt_tensor_statistical_operations
 * @{
 */

/*! \brief Tensor sum operation on HIP/HOST backend for a NCHW/NHWC layout tensor
 * \details The tensor sum is a reduction operation that finds the channel-wise (R sum / G sum / B
 * sum) and total sum for each image in a batch of RGB(3 channel) / greyscale(1 channel) images with
 * an NHWC/NCHW tensor layout.<br>
 * - srcPtr depth ranges - Rpp8u (0 to 255), Rpp16f (0 to 1), Rpp32f (0 to 1), Rpp8s (-128 to 127).
 * - dstPtr depth ranges - Will be same depth as srcPtr.
 * \param [in] srcPtr source tensor in HIP memory (for HIP backend) or HOST memory (for HOST
 * backend) \param [in] srcDescPtr source tensor descriptor (Restrictions - numDims = 4,
 * offsetInBytes >= 0, dataType = U8/F16/F32/I8, layout = NCHW/NHWC, c = 1/3) \param [out]
 * tensorSumArr destination array in HIP memory (for HIP backend) or HOST memory (for HOST backend)
 * \param [in] tensorSumArrLength length of provided destination array (Restrictions - if
 * srcDescPtr->c == 1 then tensorSumArrLength >= srcDescPtr->n, and if srcDescPtr->c == 3 then
 * tensorSumArrLength >= srcDescPtr->n * 4) \param [in] roiTensorPtrSrc ROI data in HIP memory (for
 * HIP backend) or HOST memory (for HOST backend), for each image in source tensor (2D tensor of
 * size batchSize * 4, in either format - XYWH(xy.x, xy.y, roiWidth, roiHeight) or LTRB(lt.x, lt.y,
 * rb.x, rb.y)) | (Restrictions - roiTensorPtrSrc[i].xywhROI.roiWidth <= 3840 and
 * roiTensorPtrSrc[i].xywhROI.roiHeight <= 2160) \param [in] roiType ROI type used
 * (RpptRoiType::XYWH or RpptRoiType::LTRB) \param [in] rppHandle RPP HIP/HOST handle created with
 * <tt>\ref rppCreate()</tt> \param [in] executionBackend execution backend to run the operation on
 * (RppBackend::RPP_HOST_BACKEND or RppBackend::RPP_HIP_BACKEND) \return A <tt> \ref RppStatus</tt>
 * enumeration. \retval RPP_SUCCESS Successful completion. \retval RPP_ERROR* Unsuccessful
 * completion.
 */
RppStatus rppt_tensor_sum(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t tensorSumArr,
                          Rpp32u tensorSumArrLength, RpptROIPtr roiTensorPtrSrc,
                          RpptRoiType roiType, rppHandle_t rppHandle, RppBackend executionBackend);

/*! \brief Tensor min operation on HIP/HOST backend for a NCHW/NHWC layout tensor
 * \details The tensor min is a reduction operation that finds the channel-wise (R min / G min / B
 * min) and overall min for each image in a batch of RGB(3 channel) / greyscale(1 channel) images
 * with an NHWC/NCHW tensor layout.<br>
 * - srcPtr depth ranges - Rpp8u (0 to 255), Rpp16f (0 to 1), Rpp32f (0 to 1), Rpp8s (-128 to 127).
 * - dstPtr depth ranges - Will be same depth as srcPtr.
 * \param [in] srcPtr source tensor in HIP memory (for HIP backend) or HOST memory (for HOST
 * backend) \param [in] srcDescPtr source tensor descriptor (Restrictions - numDims = 4,
 * offsetInBytes >= 0, dataType = U8/F16/F32/I8, layout = NCHW/NHWC, c = 1/3) \param [out] minArr
 * destination array in HIP memory (for HIP backend) or HOST memory (for HOST backend) \param [in]
 * minArrLength length of provided destination array (Restrictions - if srcDescPtr->c == 1 then
 * minArrLength >= srcDescPtr->n, and if srcDescPtr->c == 3 then minArrLength >= srcDescPtr->n * 4)
 * \param [in] roiTensorPtrSrc ROI data in HIP memory (for HIP backend) or HOST memory (for HOST
 * backend), for each image in source tensor (2D tensor of size batchSize * 4, in either format -
 * XYWH(xy.x, xy.y, roiWidth, roiHeight) or LTRB(lt.x, lt.y, rb.x, rb.y)) | (Restrictions -
 * roiTensorPtrSrc[i].xywhROI.roiWidth <= 3840 and roiTensorPtrSrc[i].xywhROI.roiHeight <= 2160)
 * \param [in] roiType ROI type used (RpptRoiType::XYWH or RpptRoiType::LTRB)
 * \param [in] rppHandle RPP HIP/HOST handle created with <tt>\ref rppCreate()</tt>
 * \param [in] executionBackend execution backend to run the operation on
 * (RppBackend::RPP_HOST_BACKEND or RppBackend::RPP_HIP_BACKEND) \return A <tt> \ref RppStatus</tt>
 * enumeration. \retval RPP_SUCCESS Successful completion. \retval RPP_ERROR* Unsuccessful
 * completion.
 */
RppStatus rppt_tensor_min(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t minArr,
                          Rpp32u minArrLength, RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                          rppHandle_t rppHandle, RppBackend executionBackend);

/*! \brief Tensor max operation on HIP/HOST backend for a NCHW/NHWC layout tensor
 * \details The tensor max is a reduction operation that finds the channel-wise (R max / G max / B
 * max) and overall max for each image in a batch of RGB(3 channel) / greyscale(1 channel) images
 * with an NHWC/NCHW tensor layout.<br>
 * - srcPtr depth ranges - Rpp8u (0 to 255), Rpp16f (0 to 1), Rpp32f (0 to 1), Rpp8s (-128 to 127).
 * - dstPtr depth ranges - Will be same depth as srcPtr.
 * \param [in] srcPtr source tensor in HIP memory (for HIP backend) or HOST memory (for HOST
 * backend) \param [in] srcDescPtr source tensor descriptor (Restrictions - numDims = 4,
 * offsetInBytes >= 0, dataType = U8/F16/F32/I8, layout = NCHW/NHWC, c = 1/3) \param [out] maxArr
 * destination array in HIP memory (for HIP backend) or HOST memory (for HOST backend) \param [in]
 * maxArrLength length of provided destination array (Restrictions - if srcDescPtr->c == 1 then
 * maxArrLength >= srcDescPtr->n, and if srcDescPtr->c == 3 then maxArrLength >= srcDescPtr->n * 4)
 * \param [in] roiTensorPtrSrc ROI data in HIP memory (for HIP backend) or HOST memory (for HOST
 * backend), for each image in source tensor (2D tensor of size batchSize * 4, in either format -
 * XYWH(xy.x, xy.y, roiWidth, roiHeight) or LTRB(lt.x, lt.y, rb.x, rb.y)) | (Restrictions -
 * roiTensorPtrSrc[i].xywhROI.roiWidth <= 3840 and roiTensorPtrSrc[i].xywhROI.roiHeight <= 2160)
 * \param [in] roiType ROI type used (RpptRoiType::XYWH or RpptRoiType::LTRB)
 * \param [in] rppHandle RPP HIP/HOST handle created with <tt>\ref rppCreate()</tt>
 * \param [in] executionBackend execution backend to run the operation on
 * (RppBackend::RPP_HOST_BACKEND or RppBackend::RPP_HIP_BACKEND) \return A <tt> \ref RppStatus</tt>
 * enumeration. \retval RPP_SUCCESS Successful completion. \retval RPP_ERROR* Unsuccessful
 * completion.
 */
RppStatus rppt_tensor_max(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t maxArr,
                          Rpp32u maxArrLength, RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                          rppHandle_t rppHandle, RppBackend executionBackend);

/*! \brief Normalize Generic augmentation on HIP/HOST backend
 * \details Normalizes the input generic ND buffer by removing the mean and dividing by the standard
 * deviation for a given ND Tensor. Supports u8->u8, i8->i8, f16->f16 and f32->f32 datatypes. Also
 * has toggle variant(NHWC->NCHW) support for 3D. \param [in] srcPtr source tensor in HIP memory
 * (for HIP backend) or HOST memory (for HOST backend) \param [in] srcGenericDescPtr source tensor
 * descriptor \param [out] dstPtr destination tensor in HIP memory (for HIP backend) or HOST memory
 * (for HOST backend) \param [in] dstGenericDescPtr destination tensor descriptor \param [in]
 * axisMask axis along which normalization needs to be done \param [in] meanTensor values to be
 * subtracted from input (in pinned / HIP memory (for HIP backend) or HOST memory (for HOST
 * backend)) \param [in] stdDevTensor standard deviation values to scale the input (in pinned / HIP
 * memory (for HIP backend) or HOST memory (for HOST backend)). meanTensor and stdDevTensor each
 * hold one parameter block per sample in every computeMeanStddev mode: batchSize * maxParamVolume
 * floats, where maxParamVolume is the largest per-sample count of non-reduced elements (the
 * product of the ROI lengths along the axes not in axisMask) across the batch. Sample i reads its
 * parameters from offset i * maxParamVolume. \param [in] computeMeanStddev flag to
 * represent internal computation of mean, stddev (Wherein 0th bit used to represent computeMean and
 * 1st bit for computeStddev, 0- Externally provided) \param [in] scale value to be multiplied with
 * data after subtracting from mean \param [in] shift value to be added finally \param [in]
 * roiTensor values to represent dimensions of input tensor (in pinned / HIP memory (for HIP
 * backend) or HOST memory (for HOST backend)) \param [in] rppHandle RPP HIP/HOST handle created
 * with <tt>\ref rppCreate()</tt> \param [in] executionBackend execution backend to run the
 * operation on (RppBackend::RPP_HOST_BACKEND or RppBackend::RPP_HIP_BACKEND) \return A <tt> \ref
 * RppStatus</tt> enumeration. \retval RPP_SUCCESS Successful completion. \retval RPP_ERROR*
 * Unsuccessful completion.
 */
RppStatus rppt_normalize(RppPtr_t srcPtr, RpptGenericDescPtr srcGenericDescPtr, RppPtr_t dstPtr,
                         RpptGenericDescPtr dstGenericDescPtr, Rpp32u axisMask, Rpp32f* meanTensor,
                         Rpp32f* stdDevTensor, Rpp8u computeMeanStddev, Rpp32f scale, Rpp32f shift,
                         Rpp32u* roiTensor, rppHandle_t rppHandle, RppBackend executionBackend);

/*! \brief Tensor mean operation on HIP/HOST backend for a NCHW/NHWC layout tensor
 * \details The tensor mean is a reduction operation that finds the channel-wise (R mean / G mean /
 * B mean) and total mean for each image in a batch of RGB(3 channel) / greyscale(1 channel) images
 * with an NHWC/NCHW tensor layout.<br>
 * - srcPtr depth ranges - Rpp8u (0 to 255), Rpp16f (0 to 1), Rpp32f (0 to 1), Rpp8s (-128 to 127).
 * - dstPtr depth ranges - Will be same depth as srcPtr.
 * \param [in] srcPtr source tensor in HIP memory (for HIP backend) or HOST memory (for HOST
 * backend) \param [in] srcDescPtr source tensor descriptor (Restrictions - numDims = 4,
 * offsetInBytes >= 0, dataType = U8/F16/F32/I8, layout = NCHW/NHWC, c = 1/3) \param [out]
 * tensorMeanArr destination array in HIP memory (for HIP backend) or HOST memory (for HOST backend)
 * \param [in] tensorMeanArrLength length of provided destination array (Restrictions - if
 * srcDescPtr->c == 1 then tensorMeanArrLength = srcDescPtr->n, and if srcDescPtr->c == 3 then
 * tensorMeanArrLength = srcDescPtr->n * 4) \param [in] roiTensorPtrSrc ROI data in HIP memory (for
 * HIP backend) or HOST memory (for HOST backend), for each image in source tensor (2D tensor of
 * size batchSize * 4, in either format - XYWH(xy.x, xy.y, roiWidth, roiHeight) or LTRB(lt.x, lt.y,
 * rb.x, rb.y)) | (Restrictions - roiTensorPtrSrc[i].xywhROI.roiWidth <= 3840 and
 * roiTensorPtrSrc[i].xywhROI.roiHeight <= 2160) \param [in] roiType ROI type used
 * (RpptRoiType::XYWH or RpptRoiType::LTRB) \param [in] rppHandle RPP HIP/HOST handle created with
 * <tt>\ref rppCreate()</tt> \param [in] executionBackend execution backend to run the operation on
 * (RppBackend::RPP_HOST_BACKEND or RppBackend::RPP_HIP_BACKEND) \return A <tt> \ref RppStatus</tt>
 * enumeration. \retval RPP_SUCCESS Successful completion. \retval RPP_ERROR* Unsuccessful
 * completion.
 */
RppStatus rppt_tensor_mean(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t tensorMeanArr,
                           Rpp32u tensorMeanArrLength, RpptROIPtr roiTensorPtrSrc,
                           RpptRoiType roiType, rppHandle_t rppHandle, RppBackend executionBackend);

/*! \brief Tensor stddev operation on HIP/HOST backend for a NCHW/NHWC layout tensor
 * \details The tensor stddev is a reduction operation that finds the channel-wise (R stddev / G
 * stddev / B stddev) and total standard deviation for each image with respect to meanTensor
 * passed.<br>
 * - srcPtr depth ranges - Rpp8u (0 to 255), Rpp16f (0 to 1), Rpp32f (0 to 1), Rpp8s (-128 to 127).
 * - dstPtr - Rpp32f standard deviations in the units of srcPtr's range, e.g. 0 to 1 for Rpp16f
 *   and Rpp32f.
 * \param [in] srcPtr source tensor in HIP memory (for HIP backend) or HOST memory (for HOST
 * backend) \param [in] srcDescPtr source tensor descriptor (Restrictions - numDims = 4,
 * offsetInBytes >= 0, dataType = U8/F16/F32/I8, layout = NCHW/NHWC, c = 1/3) \param [out]
 * tensorStddevArr destination array in HIP memory (for HIP backend) or HOST memory (for HOST
 * backend) \param [in] tensorStddevArrLength length of provided destination array (Restrictions -
 * if srcDescPtr->c == 1 then tensorStddevArrLength = srcDescPtr->n, and if srcDescPtr->c == 3 then
 * tensorStddevArrLength = srcDescPtr->n * 4) \param [in] meanTensor mean values for stddev
 * calculation (1D tensor in pinned / HIP memory (for HIP backend) or HOST memory (for HOST
 * backend), in the layout tensor_mean writes: batchSize * 4 in format (MeanR, MeanG, MeanB,
 * MeanImage) for c = 3, one mean per image for c = 1) \param [in] roiTensorPtrSrc ROI data in HIP
 * memory (for HIP backend) or HOST memory (for HOST backend), for each image in source tensor (2D
 * tensor of size batchSize * 4, in either format
 * - XYWH(xy.x, xy.y, roiWidth, roiHeight) or LTRB(lt.x, lt.y, rb.x, rb.y)) | (Restrictions -
 * roiTensorPtrSrc[i].xywhROI.roiWidth <= 3840 and roiTensorPtrSrc[i].xywhROI.roiHeight <= 2160)
 * \param [in] roiType ROI type used (RpptRoiType::XYWH or RpptRoiType::LTRB)
 * \param [in] rppHandle RPP HIP/HOST handle created with <tt>\ref rppCreate()</tt>
 * \param [in] executionBackend execution backend to run the operation on
 * (RppBackend::RPP_HOST_BACKEND or RppBackend::RPP_HIP_BACKEND) \return A <tt> \ref RppStatus</tt>
 * enumeration. \retval RPP_SUCCESS Successful completion. \retval RPP_ERROR* Unsuccessful
 * completion.
 */
RppStatus rppt_tensor_stddev(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t tensorStddevArr,
                             Rpp32u tensorStddevArrLength, Rpp32f* meanTensor,
                             RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType, rppHandle_t rppHandle,
                             RppBackend executionBackend);

// clang-format off
/*! @brief Threshold: turns a batch of 1- or 3-channel images into a black/white mask.
 *
 * @f[ \mathrm{dst}(x, y, \cdot) = \begin{cases} \mathrm{white} & \text{if } \mathrm{min}_c \le \mathrm{src}(x, y, c) \le \mathrm{max}_c \text{ for every channel } c \\ \mathrm{black} & \text{otherwise} \end{cases} @f]
 *
 * @details The test is per pixel, so every channel of a dst pixel gets the same value. The cutoffs
 * are in the dtype's own units; white/black are 255/0 for U8, 127/-128 for I8 and 1/0 for F16/F32.
 * A pixel is never white when a cutoff pair has min > max.
 *
 * @image html img150x150.png Sample Input
 * @image html statistical_operations_threshold_img150x150.png Sample Output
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
 * @param[in] srcPtr source tensor; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] srcDescPtr source tensor descriptor (offsetInBytes >= 0)
 * @param[out] dstPtr destination tensor; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] dstDescPtr destination tensor descriptor (offsetInBytes >= 0)
 * @param[in] minTensor per-image, per-channel lower cutoff, size n * c, in src units (U8 0 to 255, F16/F32 0 to 1, I8 -128 to 127); pinned or HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] maxTensor per-image, per-channel upper cutoff, size n * c, in src units; pinned or HIP memory for the HIP backend, HOST memory for the HOST backend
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
RppStatus rppt_threshold(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                         RpptDescPtr dstDescPtr, Rpp32f* minTensor, Rpp32f* maxTensor,
                         RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType, rppHandle_t rppHandle,
                         RppBackend executionBackend);

/*! @}
 */

#ifdef __cplusplus
}
#endif
#endif  // RPPT_TENSOR_STATISTICAL_OPERATIONS_H
