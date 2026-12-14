/*
MIT License

Copyright (c) 2019 - 2026 Advanced Micro Devices, Inc.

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

#ifndef RPPT_FEATURE_OPERATIONS_H
#define RPPT_FEATURE_OPERATIONS_H

#include "rpp.h"
#include "rppdefs.h"

#ifdef __cplusplus
extern "C" {
#endif

/*! \brief FAST corner detection on HIP/HOST backend for a NHW/NCHW/NHWC layout tensor
 * \details The FAST (Features from Accelerated Segment Test) corner detector runs for a batch
 * of images with an NHW/NCHW/NHWC tensor layout. For color images (NCHW/NHWC with c=3),
 * internally converts to grayscale using luminosity formula (0.299*R + 0.587*G + 0.114*B).
 *
 * Features from Accelerated Segment Test (FAST):
 * - Tests pixels in a Bresenham circle around each candidate pixel
 * - A pixel is a corner if N contiguous pixels are all brighter or darker than candidate by
 * threshold
 * - Non-maximum suppression removes adjacent detections
 *
 * - srcPtr depth: Rpp8u (0 to 255) only, matching OpenCV FAST requirements
 * - Keypoints returned with x, y coordinates, scale (octave level), angle (0 for FAST), response
 *
 * \param [in] srcPtr source tensor in HIP/HOST memory
 * \param [in] srcDescPtr source tensor descriptor (numDims = 3 or 4, dataType = U8 only, layout =
 * NHW/NCHW/NHWC, c = 1 or 3) \param [out] keypointsPtr output keypoints tensor (flat array of
 * RpptKeypoint) \param [out] numKeypointsPtr output number of keypoints per image (array of size
 * batchSize) \param [in] maxKeypointsPerImage maximum keypoints to detect per image \param [in]
 * threshold FAST corner threshold (1D tensor of size batchSize) \param [in] nonmaxSuppression
 * enable non-maximum suppression (0 = disabled, 1 = enabled) \param [in] fastType FAST detector
 * type (RPPT_FAST_TYPE_9_16 default, TYPE_7_12, TYPE_5_8) \param [in] roiTensorPtrSrc ROI data for
 * each image (batchSize * 4) \param [in] roiType ROI type (RpptRoiType::XYWH or RpptRoiType::LTRB)
 * \param [in] rppHandle RPP HIP/HOST handle
 * \param [in] executionBackend backend for execution (RPP_HOST_BACKEND or RPP_HIP_BACKEND)
 * \return A <tt>\ref RppStatus</tt> enumeration.
 * \retval RPP_SUCCESS Successful completion.
 * \retval RPP_ERROR* Unsuccessful completion.
 */
RppStatus rppt_fast_corner_detector(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t keypointsPtr,
                                    Rpp32u* numKeypointsPtr, Rpp32u maxKeypointsPerImage,
                                    Rpp32f* threshold, Rpp32u nonmaxSuppression,
                                    RpptFastType fastType, RpptROIPtr roiTensorPtrSrc,
                                    RpptRoiType roiType, rppHandle_t rppHandle,
                                    RppBackend executionBackend);

/*! \brief Harris corner response map on HIP/HOST backend for a NHW/NCHW/NHWC layout tensor
 * \details Computes the Harris corner response for every pixel in the image, outputting a
 * response map of the same size as the input. Equivalent to OpenCV's cornerHarris().
 *
 * Harris Response Calculation:
 * - Computes image gradients Ix, Iy using Sobel operator
 * - Structure tensor: M = [Ix², IxIy; IxIy, Iy²] with Gaussian weighting
 * - Harris response: R = det(M) - k * trace(M)^2
 *
 * - srcPtr depth: Rpp8u (0 to 255) only, matching OpenCV requirements
 * - For color images (c=3), internally converts to grayscale
 * - dstPtr is always Rpp32f regardless of input type
 *
 * \param [in] srcPtr source tensor in HIP/HOST memory
 * \param [in] srcDescPtr source tensor descriptor (numDims = 3 or 4, dataType = U8 only, layout =
 * NHW/NCHW/NHWC, c = 1 or 3) \param [out] dstPtr output Harris response map (Rpp32f, same spatial
 * dims as src) \param [in] dstDescPtr destination tensor descriptor (dataType = F32, layout = NHW)
 * \param [in] blockSize neighborhood size for structure tensor (3, 5, or 7)
 * \param [in] kSize Sobel kernel size (1, 3, 5, or 7)
 * \param [in] k Harris detector free parameter (1D tensor of size batchSize, typical: 0.04-0.06)
 * \param [in] roiTensorPtrSrc ROI data for each image (batchSize * 4)
 * \param [in] roiType ROI type (RpptRoiType::XYWH or RpptRoiType::LTRB)
 * \param [in] rppHandle RPP HIP/HOST handle
 * \param [in] executionBackend backend for execution (RPP_HOST_BACKEND or RPP_HIP_BACKEND)
 * \return A <tt>\ref RppStatus</tt> enumeration.
 * \retval RPP_SUCCESS Successful completion.
 * \retval RPP_ERROR* Unsuccessful completion.
 */
RppStatus rppt_harris_corner_response(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                                      RpptDescPtr dstDescPtr, Rpp32u blockSize, Rpp32u kSize,
                                      Rpp32f* k, RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                      rppHandle_t rppHandle, RppBackend executionBackend);

/*! \brief ORB feature detection on HIP/HOST backend for a NHW/NCHW/NHWC layout tensor
 * \details The ORB (Oriented FAST and Rotated BRIEF) feature detector runs for a batch of
 * grayscale images. This is a complete pipeline that performs:
 * 1. Multi-scale image pyramid construction
 * 2. FAST corner detection at each scale
 * 3. Harris corner response for ranking (optional based on scoreType)
 * 4. Orientation assignment via intensity centroid
 * 5. BRIEF descriptor computation with rotation compensation
 *
 * - srcPtr depth: Rpp8u (0 to 255) only, matching OpenCV ORB requirements
 * - For color images (c=3), internally converts to grayscale
 * - Output: keypoints (x, y, scale, angle, response) + descriptors (256-bit binary)
 *
 * \param [in] srcPtr source tensor in HIP/HOST memory
 * \param [in] srcDescPtr source tensor descriptor (numDims = 3 or 4, dataType = U8 only, layout =
 * NHW/NCHW/NHWC, c = 1 or 3) \param [out] keypointsPtr output keypoints tensor (flat array of
 * RpptKeypoint) \param [out] descriptorsPtr output descriptors tensor (32 bytes per keypoint)
 * \param [out] numKeypointsPtr output number of keypoints per image (array of size batchSize)
 * \param [in] nFeatures maximum number of features to retain per image
 * \param [in] fastThreshold FAST corner threshold (1D tensor of size batchSize)
 * \param [in] nLevels number of pyramid levels for scale invariance
 * \param [in] scaleFactor scale factor between pyramid levels (typical: 1.2)
 * \param [in] edgeThreshold border size where features are not detected
 * \param [in] patchSize size of the patch used for BRIEF descriptor
 * \param [in] scoreType keypoint ranking method (RPPT_ORB_HARRIS_SCORE or RPPT_ORB_FAST_SCORE)
 * \param [in] roiTensorPtrSrc ROI data for each image (batchSize * 4)
 * \param [in] roiType ROI type (RpptRoiType::XYWH or RpptRoiType::LTRB)
 * \param [in] rppHandle RPP HIP/HOST handle
 * \param [in] executionBackend backend for execution (RPP_HOST_BACKEND or RPP_HIP_BACKEND)
 * \return A <tt>\ref RppStatus</tt> enumeration.
 * \retval RPP_SUCCESS Successful completion.
 * \retval RPP_ERROR* Unsuccessful completion.
 */
RppStatus rppt_orb_feature_detector(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t keypointsPtr,
                                    RppPtr_t descriptorsPtr, Rpp32u* numKeypointsPtr,
                                    Rpp32u nFeatures, Rpp32f* fastThreshold, Rpp32u nLevels,
                                    Rpp32f scaleFactor, Rpp32u edgeThreshold, Rpp32u patchSize,
                                    RpptOrbScoreType scoreType, RpptROIPtr roiTensorPtrSrc,
                                    RpptRoiType roiType, rppHandle_t rppHandle,
                                    RppBackend executionBackend);

/*! \brief Compute ORB descriptors for given keypoints on HIP/HOST backend
 * \details Computes 256-bit ORB descriptors for a given set of keypoints. Useful when
 * keypoints are detected separately and only descriptors are needed.
 *
 * ORB Descriptor:
 * - 256-bit binary descriptor (32 bytes)
 * - Rotation-aware: Uses keypoint orientation to rotate sampling pattern
 * - Based on BRIEF but with rotation compensation
 * - srcPtr depth: Rpp8u (0 to 255) only, matching OpenCV requirements
 * - For color images (c=3), internally converts to grayscale
 *
 * \param [in] srcPtr source tensor in HIP/HOST memory
 * \param [in] srcDescPtr source tensor descriptor (dataType = U8 only, layout = NHW/NCHW/NHWC, c =
 * 1 or 3) \param [in] keypointsPtr input keypoints (must have valid x, y, angle fields) \param [in]
 * numKeypointsPtr number of keypoints per image (array of size batchSize) \param [out]
 * descriptorsPtr output descriptors tensor (32 bytes per keypoint) \param [in] patchSize size of
 * the patch used for BRIEF descriptor (typical: 31) \param [in] roiTensorPtrSrc ROI data for each
 * image \param [in] roiType ROI type (RpptRoiType::XYWH or RpptRoiType::LTRB) \param [in] rppHandle
 * RPP HIP/HOST handle \param [in] executionBackend backend for execution (RPP_HOST_BACKEND or
 * RPP_HIP_BACKEND) \return A <tt>\ref RppStatus</tt> enumeration. \retval RPP_SUCCESS Successful
 * completion. \retval RPP_ERROR* Unsuccessful completion.
 */
RppStatus rppt_compute_orb_descriptors(RppPtr_t srcPtr, RpptDescPtr srcDescPtr,
                                       RppPtr_t keypointsPtr, Rpp32u* numKeypointsPtr,
                                       Rpp32u maxKeypoints, RppPtr_t descriptorsPtr,
                                       Rpp32u patchSize, RpptROIPtr roiTensorPtrSrc,
                                       RpptRoiType roiType, rppHandle_t rppHandle,
                                       RppBackend executionBackend);

#ifdef __cplusplus
}
#endif

#endif  // RPPT_FEATURE_OPERATIONS_H
