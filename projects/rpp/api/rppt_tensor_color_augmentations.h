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
/*! @brief Brightness: scales and offsets every value of a batch of 1- or 3-channel images.
 *
 * @f[ \mathrm{dst} = \mathrm{clamp}(\alpha \cdot \mathrm{src} + \beta) @f]
 *
 * @details @p betaTensor is in 0-255 units for every dtype; it is scaled by 1/255 for F16/F32.
 * Value ranges: U8 0 to 255, F16/F32 0 to 1, I8 -128 to 127; dst has the same range as src.
 *
 * @image html img150x150.png Sample Input
 * @image html color_augmentations_brightness_img150x150.png Sample Output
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
 * @param[in] alphaTensor per-image alpha, size n, @f$0 \le \alpha \le 20@f$; pinned or HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] betaTensor per-image beta, size n, @f$0 \le \beta \le 255@f$; pinned or HIP memory for the HIP backend, HOST memory for the HOST backend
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
RppStatus rppt_brightness(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                          RpptDescPtr dstDescPtr, Rpp32f* alphaTensor, Rpp32f* betaTensor,
                          RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType, rppHandle_t rppHandle,
                          RppBackend executionBackend);

// clang-format off
/*! @brief Gamma correction: applies a power-law tone curve to a batch of 1- or 3-channel images.
 *
 * @f[ \mathrm{dst} = \mathrm{max} \cdot \left(\frac{\mathrm{src}}{\mathrm{max}}\right)^{\gamma} @f]
 *
 * @details max is the top of the depth range.
 * Value ranges: U8 0 to 255, F16/F32 0 to 1, I8 -128 to 127; dst has the same range as src.
 *
 * @image html img150x150.png Sample Input
 * @image html color_augmentations_gamma_correction_img150x150.png Sample Output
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
 * @param[in] gammaTensor per-image gamma, size n, @f$\gamma \ge 0@f$; pinned or HIP memory for the HIP backend, HOST memory for the HOST backend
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
RppStatus rppt_gamma_correction(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                                RpptDescPtr dstDescPtr, Rpp32f* gammaTensor,
                                RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                rppHandle_t rppHandle, RppBackend executionBackend);

// clang-format off
/*! @brief Blend: per-image alpha blend of two batches of 1- or 3-channel images.
 *
 * @f[ \mathrm{dst} = \mathrm{clamp}(\alpha \cdot \mathrm{src_1} + (1 - \alpha) \cdot \mathrm{src_2}) @f]
 *
 * @details Value ranges: U8 0 to 255, F16/F32 0 to 1, I8 -128 to 127; dst has the same range as src.
 *
 * @image html img150x150.png Sample Input1
 * @image html img150x150_2.png Sample Input2
 * @image html color_augmentations_blend_img150x150.png Sample Output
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
 * @param[in] alphaTensor per-image alpha, size n, @f$0 \le \alpha \le 1@f$; pinned or HIP memory for the HIP backend, HOST memory for the HOST backend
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
RppStatus rppt_blend(RppPtr_t srcPtr1, RppPtr_t srcPtr2, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                     RpptDescPtr dstDescPtr, Rpp32f* alphaTensor, RpptROIPtr roiTensorPtrSrc,
                     RpptRoiType roiType, rppHandle_t rppHandle, RppBackend executionBackend);

// clang-format off
/*! @brief Hue: rotates the hue of every pixel of a batch of 3-channel images.
 *
 * @f[ (h, s, v) = \mathrm{hsv}(\mathrm{src}), \quad \mathrm{dst} = \mathrm{rgb}(h + \theta, s, v) @f]
 *
 * @details @p hueTensor is in degrees, taken modulo 360. Saturation and value are unchanged.
 * Value ranges: U8 0 to 255, F16/F32 0 to 1, I8 -128 to 127; dst has the same range as src.
 *
 * @image html img150x150.png Sample Input
 * @image html color_augmentations_hue_img150x150.png Sample Output
 *
 * @par Supported configurations
 * | Property | Values                 | src vs dst                 |
 * |----------|------------------------|----------------------------|
 * | dtypes   | U8, F16, F32, I8       | equal                      |
 * | layouts  | NCHW, NHWC             | may differ (PKD3 <-> PLN3) |
 * | channels | 3                      | equal                      |
 * | batch    | 1 <= n <= handle batch | equal                      |
 *
 * @post The caller's ROI buffer is not modified.
 *
 * @param[in] srcPtr source tensor; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] srcDescPtr source tensor descriptor (offsetInBytes >= 0)
 * @param[out] dstPtr destination tensor; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] dstDescPtr destination tensor descriptor (offsetInBytes >= 0)
 * @param[in] hueTensor per-image hue rotation @f$\theta@f$ in degrees, size n, @f$0 \le \theta \le 359@f$; pinned or HIP memory for the HIP backend, HOST memory for the HOST backend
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
 * @retval RPP_ERROR_INVALID_SRC_CHANNELS src channel count is not 3.
 * @retval RPP_ERROR_INVALID_DST_CHANNELS dst channel count differs from src.
 * @retval RPP_ERROR_INVALID_ARGUMENTS src and dst batch sizes differ, or n is 0 or larger than the handle batch size.
 * @retval RPP_ERROR_INCOMPATIBLE_BACKEND @p executionBackend is HIP but the handle is not, or the library was built without HIP.
 */
// clang-format on
RppStatus rppt_hue(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr, RpptDescPtr dstDescPtr,
                   Rpp32f* hueTensor, RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                   rppHandle_t rppHandle, RppBackend executionBackend);

// clang-format off
/*! @brief Saturation: scales the saturation of every pixel of a batch of 3-channel images.
 *
 * @f[ (h, s, v) = \mathrm{hsv}(\mathrm{src}), \quad \mathrm{dst} = \mathrm{rgb}(h, \mathrm{clamp}(s \cdot \sigma, 0, 1), v) @f]
 *
 * @details Hue and value are unchanged, so grey pixels are unchanged.
 * Value ranges: U8 0 to 255, F16/F32 0 to 1, I8 -128 to 127; dst has the same range as src.
 *
 * @image html img150x150.png Sample Input
 * @image html color_augmentations_saturation_img150x150.png Sample Output
 *
 * @par Supported configurations
 * | Property | Values                 | src vs dst                 |
 * |----------|------------------------|----------------------------|
 * | dtypes   | U8, F16, F32, I8       | equal                      |
 * | layouts  | NCHW, NHWC             | may differ (PKD3 <-> PLN3) |
 * | channels | 3                      | equal                      |
 * | batch    | 1 <= n <= handle batch | equal                      |
 *
 * @post The caller's ROI buffer is not modified.
 *
 * @param[in] srcPtr source tensor; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] srcDescPtr source tensor descriptor (offsetInBytes >= 0)
 * @param[out] dstPtr destination tensor; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] dstDescPtr destination tensor descriptor (offsetInBytes >= 0)
 * @param[in] saturationTensor per-image saturation factor @f$\sigma@f$, size n, @f$\sigma \ge 0@f$; pinned or HIP memory for the HIP backend, HOST memory for the HOST backend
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
 * @retval RPP_ERROR_INVALID_SRC_CHANNELS src channel count is not 3.
 * @retval RPP_ERROR_INVALID_DST_CHANNELS dst channel count differs from src.
 * @retval RPP_ERROR_INVALID_ARGUMENTS src and dst batch sizes differ, or n is 0 or larger than the handle batch size.
 * @retval RPP_ERROR_INCOMPATIBLE_BACKEND @p executionBackend is HIP but the handle is not, or the library was built without HIP.
 */
// clang-format on
RppStatus rppt_saturation(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                          RpptDescPtr dstDescPtr, Rpp32f* saturationTensor,
                          RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType, rppHandle_t rppHandle,
                          RppBackend executionBackend);

// clang-format off
/*! @brief Color twist: rotates hue, scales saturation, then scales and offsets every pixel of a batch of 3-channel images.
 *
 * @f[ (h, s, v) = \mathrm{hsv}(\mathrm{src}), \quad \mathrm{dst} = \mathrm{clamp}(\beta \cdot \mathrm{rgb}(h + \theta, \mathrm{clamp}(s \cdot \sigma, 0, 1), v) + \gamma) @f]
 *
 * @details src is normalized to [0, 1] before the HSV conversion; @f$\beta@f$ scales the normalized result
 * and @p contrastTensor (@f$\gamma@f$) is in 0-255 units for every dtype. @p hueTensor is in degrees, taken modulo 360.
 * Value ranges: U8 0 to 255, F16/F32 0 to 1, I8 -128 to 127; dst has the same range as src.
 *
 * @image html img150x150.png Sample Input
 * @image html color_augmentations_color_twist_img150x150.png Sample Output
 *
 * @par Supported configurations
 * | Property | Values                 | src vs dst                 |
 * |----------|------------------------|----------------------------|
 * | dtypes   | U8, F16, F32, I8       | equal                      |
 * | layouts  | NCHW, NHWC             | may differ (PKD3 <-> PLN3) |
 * | channels | 3                      | equal                      |
 * | batch    | 1 <= n <= handle batch | equal                      |
 *
 * @post The caller's ROI buffer is not modified.
 *
 * @param[in] srcPtr source tensor; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] srcDescPtr source tensor descriptor (offsetInBytes >= 0)
 * @param[out] dstPtr destination tensor; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] dstDescPtr destination tensor descriptor (offsetInBytes >= 0)
 * @param[in] brightnessTensor per-image @f$\beta@f$, size n, @f$0 < \beta \le 20@f$; pinned or HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] contrastTensor per-image @f$\gamma@f$, size n, @f$0 < \gamma \le 255@f$; pinned or HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] hueTensor per-image hue rotation @f$\theta@f$ in degrees, size n, @f$0 \le \theta \le 359@f$; pinned or HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] saturationTensor per-image saturation factor @f$\sigma@f$, size n, @f$\sigma \ge 0@f$; pinned or HIP memory for the HIP backend, HOST memory for the HOST backend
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
 * @retval RPP_ERROR_INVALID_SRC_CHANNELS src channel count is not 3.
 * @retval RPP_ERROR_INVALID_DST_CHANNELS dst channel count differs from src.
 * @retval RPP_ERROR_INVALID_ARGUMENTS src and dst batch sizes differ, or n is 0 or larger than the handle batch size.
 * @retval RPP_ERROR_INCOMPATIBLE_BACKEND @p executionBackend is HIP but the handle is not, or the library was built without HIP.
 */
// clang-format on
RppStatus rppt_color_twist(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                           RpptDescPtr dstDescPtr, Rpp32f* brightnessTensor, Rpp32f* contrastTensor,
                           Rpp32f* hueTensor, Rpp32f* saturationTensor, RpptROIPtr roiTensorPtrSrc,
                           RpptRoiType roiType, rppHandle_t rppHandle, RppBackend executionBackend);

// clang-format off
/*! @brief Color jitter: rotates hue, scales saturation and contrast, and offsets brightness of every pixel of a batch of 1- or 3-channel images, as one color matrix.
 *
 * @f[ \mathrm{dst} = (c + 1) \left(L + \sigma\cos\theta\,(I - L) + \sigma\sin\theta\,R\right) \mathrm{src} + \beta @f]
 *
 * @details @f$L@f$ is the Rec.601 luma matrix (every row 0.299, 0.587, 0.114) and @f$R@f$ Haeberli's hue rotation generator.
 * @f$\beta@f$ is in [0, 1] intensity units for every dtype (1 is full scale). For 1-channel images only contrast and brightness apply.
 * Value ranges: U8 0 to 255, F16/F32 0 to 1, I8 -128 to 127; dst has the same range as src.
 *
 * @image html img150x150.png Sample Input
 * @image html color_augmentations_color_jitter_img150x150.png Sample Output
 *
 * @par Supported configurations
 * | Property | Values                 | src vs dst                 |
 * |----------|------------------------|----------------------------|
 * | dtypes   | U8, F16, F32, I8       | equal                      |
 * | layouts  | NCHW, NHWC             | may differ (PKD3 <-> PLN3) |
 * | channels | 1, 3                   | equal                      |
 * | batch    | 1 <= n <= handle batch | equal                      |
 *
 * @post The caller's ROI buffer is not modified.
 *
 * @param[in] srcPtr source tensor; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] srcDescPtr source tensor descriptor (offsetInBytes >= 0)
 * @param[out] dstPtr destination tensor; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] dstDescPtr destination tensor descriptor (offsetInBytes >= 0)
 * @param[in] brightnessTensor per-image brightness offset @f$\beta@f$, size n; 0 leaves the image unchanged; pinned or HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] contrastTensor per-image contrast @f$c@f$, size n, @f$c \ge -1@f$; 0 leaves the image unchanged; pinned or HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] hueTensor per-image hue rotation @f$\theta@f$ in degrees, size n, @f$0 \le \theta \le 359@f$; pinned or HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] saturationTensor per-image saturation factor @f$\sigma@f$, size n, @f$\sigma \ge 0@f$; 1 leaves the image unchanged; pinned or HIP memory for the HIP backend, HOST memory for the HOST backend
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
RppStatus rppt_color_jitter(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                            RpptDescPtr dstDescPtr, Rpp32f* brightnessTensor,
                            Rpp32f* contrastTensor, Rpp32f* hueTensor, Rpp32f* saturationTensor,
                            RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType, rppHandle_t rppHandle,
                            RppBackend executionBackend);

// clang-format off
/*! @brief Color cast: blends every pixel of a batch of 3-channel images toward a per-image RGB color.
 *
 * @f[ \mathrm{dst}_c = \mathrm{clamp}((\mathrm{src}_c - \mathrm{rgb}_c) \cdot \alpha + \mathrm{rgb}_c), \quad c \in \{R, G, B\} @f]
 *
 * @details @p rgbTensor is in 0-255 units for every dtype; it is scaled by 1/255 for F16/F32.
 * Channel 0 is R, so alpha = 1 leaves the image unchanged and alpha = 0 fills it with the color.
 * Value ranges: U8 0 to 255, F16/F32 0 to 1, I8 -128 to 127; dst has the same range as src.
 *
 * @image html img150x150.png Sample Input
 * @image html color_augmentations_color_cast_img150x150.png Sample Output
 *
 * @par Supported configurations
 * | Property | Values                 | src vs dst                 |
 * |----------|------------------------|----------------------------|
 * | dtypes   | U8, F16, F32, I8       | equal                      |
 * | layouts  | NCHW, NHWC             | may differ (PKD3 <-> PLN3) |
 * | channels | 3                      | equal                      |
 * | batch    | 1 <= n <= handle batch | equal                      |
 *
 * @post The caller's ROI buffer is not modified.
 *
 * @param[in] srcPtr source tensor; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] srcDescPtr source tensor descriptor (offsetInBytes >= 0)
 * @param[out] dstPtr destination tensor; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] dstDescPtr destination tensor descriptor (offsetInBytes >= 0)
 * @param[in] rgbTensor per-image cast color, size n, @f$0 \le R, G, B \le 255@f$; pinned or HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] alphaTensor per-image alpha, size n, @f$\alpha \ge 0@f$; pinned or HIP memory for the HIP backend, HOST memory for the HOST backend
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
 * @retval RPP_ERROR_INVALID_SRC_CHANNELS src channel count is not 3.
 * @retval RPP_ERROR_INVALID_DST_CHANNELS dst channel count differs from src.
 * @retval RPP_ERROR_INVALID_ARGUMENTS src and dst batch sizes differ, or n is 0 or larger than the handle batch size.
 * @retval RPP_ERROR_INCOMPATIBLE_BACKEND @p executionBackend is HIP but the handle is not, or the library was built without HIP.
 */
// clang-format on
RppStatus rppt_color_cast(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                          RpptDescPtr dstDescPtr, RpptRGB* rgbTensor, Rpp32f* alphaTensor,
                          RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType, rppHandle_t rppHandle,
                          RppBackend executionBackend);

// clang-format off
/*! @brief Exposure: changes the exposure of a batch of 1- or 3-channel images, in stops.
 *
 * @f[ \mathrm{dst} = \mathrm{src} \cdot 2^{\,\mathrm{exposureFactor}} @f]
 *
 * @details Each stop doubles (or halves) the value.
 * Value ranges: U8 0 to 255, F16/F32 0 to 1, I8 -128 to 127; dst has the same range as src.
 *
 * @image html img150x150.png Sample Input
 * @image html color_augmentations_exposure_img150x150.png Sample Output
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
 * @param[in] exposureFactorTensor per-image exposure factor, size n, @f$\mathrm{exposureFactor} \ge 0@f$; pinned or HIP memory for the HIP backend, HOST memory for the HOST backend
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
RppStatus rppt_exposure(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                        RpptDescPtr dstDescPtr, Rpp32f* exposureFactorTensor,
                        RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType, rppHandle_t rppHandle,
                        RppBackend executionBackend);

// clang-format off
/*! @brief Contrast: scales a batch of 1- or 3-channel images about a per-image center.
 *
 * @f[ \mathrm{dst} = (\mathrm{src} - \mathrm{center}) \cdot \mathrm{factor} + \mathrm{center} @f]
 *
 * @details @p contrastCenterTensor is in 0-255 units for every dtype.
 * Value ranges: U8 0 to 255, F16/F32 0 to 1, I8 -128 to 127; dst has the same range as src.
 *
 * @image html img150x150.png Sample Input
 * @image html color_augmentations_contrast_img150x150.png Sample Output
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
 * @param[in] contrastFactorTensor per-image contrast factor, size n, @f$\mathrm{factor} > 0@f$; pinned or HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] contrastCenterTensor per-image contrast center in 0-255 units, size n; pinned or HIP memory for the HIP backend, HOST memory for the HOST backend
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
RppStatus rppt_contrast(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                        RpptDescPtr dstDescPtr, Rpp32f* contrastFactorTensor,
                        Rpp32f* contrastCenterTensor, RpptROIPtr roiTensorPtrSrc,
                        RpptRoiType roiType, rppHandle_t rppHandle, RppBackend executionBackend);

// clang-format off
/*! @brief Look-up table: replaces every value of a batch of 1- or 3-channel U8/I8 images with its table entry.
 *
 * @f[ \mathrm{dst} = \mathrm{lut}[\mathrm{src}] \quad (\mathrm{lut}[\mathrm{src} + 128] \text{ for I8}) @f]
 *
 * @details One table is shared by every image of the batch, and its entries are written as they
 * are, with no clamp. The table has dst's dtype; only its first 256 entries are read.
 *
 * @image html img150x150.png Sample Input
 * @image html color_augmentations_lut_img150x150.png Sample Output
 *
 * @par Supported configurations
 * | Property | Values                                 | src vs dst                          |
 * |----------|----------------------------------------|-------------------------------------|
 * | dtypes   | U8 -> U8, F16 or F32; I8 -> I8         | as listed                           |
 * | layouts  | NCHW, NHWC                             | may differ if c = 3 (PKD3 <-> PLN3) |
 * | channels | 1, 3                                   | equal                               |
 * | batch    | 1 <= n <= handle batch                 | equal                               |
 *
 * @post The caller's ROI buffer is not modified.
 *
 * @param[in] srcPtr source tensor; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] srcDescPtr source tensor descriptor (offsetInBytes >= 0)
 * @param[out] dstPtr destination tensor; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] dstDescPtr destination tensor descriptor (offsetInBytes >= 0)
 * @param[in] lutPtr look-up table of dst's dtype, at least 256 entries; pinned memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] roiTensorPtrSrc per-image source ROI, n x 4, in the format given by @p roiType; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] roiType RpptRoiType::XYWH (x, y, width, height) or RpptRoiType::LTRB (left, top, right, bottom)
 * @param[in] rppHandle handle created with @ref rppCreate
 * @param[in] executionBackend RppBackend::RPP_HOST_BACKEND or RppBackend::RPP_HIP_BACKEND
 * @return @ref RppStatus
 * @retval RPP_SUCCESS Successful completion.
 * @retval RPP_ERROR_INVALID_SRC_DATATYPE src dtype is not U8 or I8.
 * @retval RPP_ERROR_INVALID_DST_DATATYPE dst dtype is not supported for the src dtype.
 * @retval RPP_ERROR_INVALID_SRC_LAYOUT src layout is not NCHW or NHWC.
 * @retval RPP_ERROR_INVALID_DST_LAYOUT dst layout is not NCHW or NHWC.
 * @retval RPP_ERROR_INVALID_SRC_CHANNELS src channel count is not 1 or 3.
 * @retval RPP_ERROR_INVALID_DST_CHANNELS dst channel count differs from src.
 * @retval RPP_ERROR_INVALID_ARGUMENTS src and dst batch sizes differ, or n is 0 or larger than the handle batch size.
 * @retval RPP_ERROR_INCOMPATIBLE_BACKEND @p executionBackend is HIP but the handle is not, or the library was built without HIP.
 */
// clang-format on
RppStatus rppt_lut(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr, RpptDescPtr dstDescPtr,
                   RppPtr_t lutPtr, RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                   rppHandle_t rppHandle, RppBackend executionBackend);

// clang-format off
/*! @brief Color temperature: raises red and lowers blue by the same amount in every pixel of a batch of 3-channel images.
 *
 * @f[ \mathrm{dst}_R = \mathrm{clamp}(\mathrm{src}_R + a), \quad \mathrm{dst}_G = \mathrm{src}_G, \quad \mathrm{dst}_B = \mathrm{clamp}(\mathrm{src}_B - a) @f]
 *
 * @details @p adjustmentValueTensor (@f$a@f$) is in 0-255 units for every dtype: a positive value warms the image, a negative one cools it.
 * Value ranges: U8 0 to 255, F16/F32 0 to 1, I8 -128 to 127; dst has the same range as src.
 *
 * @image html img150x150.png Sample Input
 * @image html color_augmentations_color_temperature_img150x150.png Sample Output
 *
 * @par Supported configurations
 * | Property | Values                 | src vs dst                 |
 * |----------|------------------------|----------------------------|
 * | dtypes   | U8, F16, F32, I8       | equal                      |
 * | layouts  | NCHW, NHWC             | may differ (PKD3 <-> PLN3) |
 * | channels | 3                      | equal                      |
 * | batch    | 1 <= n <= handle batch | equal                      |
 *
 * @post The caller's ROI buffer is not modified.
 *
 * @param[in] srcPtr source tensor; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] srcDescPtr source tensor descriptor (offsetInBytes >= 0)
 * @param[out] dstPtr destination tensor; HIP memory for the HIP backend, HOST memory for the HOST backend
 * @param[in] dstDescPtr destination tensor descriptor (offsetInBytes >= 0)
 * @param[in] adjustmentValueTensor per-image adjustment @f$a@f$, size n, @f$-100 \le a \le 100@f$; pinned or HIP memory for the HIP backend, HOST memory for the HOST backend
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
 * @retval RPP_ERROR_INVALID_SRC_CHANNELS src channel count is not 3.
 * @retval RPP_ERROR_INVALID_DST_CHANNELS dst channel count differs from src.
 * @retval RPP_ERROR_INVALID_ARGUMENTS src and dst batch sizes differ, or n is 0 or larger than the handle batch size.
 * @retval RPP_ERROR_INCOMPATIBLE_BACKEND @p executionBackend is HIP but the handle is not, or the library was built without HIP.
 */
// clang-format on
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
