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

#include "rppdefs.h"
#include "rppt_feature_operations.h"
#include "handle.hpp"
#include "host_feature_executors.hpp"
#ifdef GPU_SUPPORT
#include "hip_feature_executors.hpp"
#endif

RppStatus rppt_fast_corner_detector(RppPtr_t srcPtr,
                                    RpptDescPtr srcDescPtr,
                                    RppPtr_t keypointsPtr,
                                    Rpp32u *numKeypointsPtr,
                                    Rpp32u maxKeypointsPerImage,
                                    Rpp32f *threshold,
                                    Rpp32u nonmaxSuppression,
                                    RpptFastType fastType,
                                    RpptROIPtr roiTensorPtrSrc,
                                    RpptRoiType roiType,
                                    rppHandle_t rppHandle,
                                    RppBackend executionBackend)
{
    // Only U8 datatype supported (matching OpenCV)
    if (srcDescPtr->dataType != RpptDataType::U8)
        return RPP_ERROR_INVALID_SRC_DATATYPE;

    rpp::Handle &handle = rpp::deref(rppHandle);
    [[maybe_unused]] RppBackend handleBackend = handle.GetBackend();

    if (executionBackend == RppBackend::RPP_HOST_BACKEND)
    {
        return fast_corner_host_tensor(static_cast<Rpp8u *>(srcPtr),
                                       srcDescPtr,
                                       static_cast<RpptKeypoint *>(keypointsPtr),
                                       numKeypointsPtr,
                                       maxKeypointsPerImage,
                                       threshold,
                                       nonmaxSuppression,
                                       fastType,
                                       roiTensorPtrSrc,
                                       roiType,
                                       handle);
    }
#ifdef GPU_SUPPORT
    else if ((handleBackend == RppBackend::RPP_HIP_BACKEND) &&
             (executionBackend == RppBackend::RPP_HIP_BACKEND))
    {
        return hip_exec_fast_corner_tensor(static_cast<Rpp8u *>(srcPtr),
                                           srcDescPtr,
                                           static_cast<RpptKeypoint *>(keypointsPtr),
                                           numKeypointsPtr,
                                           maxKeypointsPerImage,
                                           threshold,
                                           nonmaxSuppression,
                                           fastType,
                                           roiTensorPtrSrc,
                                           roiType,
                                           handle);
    }
#endif

    return RPP_ERROR_INCOMPATIBLE_BACKEND;
}

RppStatus rppt_harris_corner_response(RppPtr_t srcPtr,
                                      RpptDescPtr srcDescPtr,
                                      RppPtr_t dstPtr,
                                      RpptDescPtr dstDescPtr,
                                      Rpp32u blockSize,
                                      Rpp32u kSize,
                                      Rpp32f *k,
                                      RpptROIPtr roiTensorPtrSrc,
                                      RpptRoiType roiType,
                                      rppHandle_t rppHandle,
                                      RppBackend executionBackend)
{
    // Only U8 datatype supported (matching OpenCV)
    if (srcDescPtr->dataType != RpptDataType::U8)
        return RPP_ERROR_INVALID_SRC_DATATYPE;

    if (dstDescPtr->dataType != RpptDataType::F32)
        return RPP_ERROR_INVALID_DST_DATATYPE;

    rpp::Handle &handle = rpp::deref(rppHandle);
    [[maybe_unused]] RppBackend handleBackend = handle.GetBackend();

    if (executionBackend == RppBackend::RPP_HOST_BACKEND)
    {
        return harris_response_host_tensor(static_cast<Rpp8u *>(srcPtr),
                                           srcDescPtr,
                                           static_cast<Rpp32f *>(dstPtr),
                                           dstDescPtr,
                                           blockSize,
                                           kSize,
                                           k,
                                           roiTensorPtrSrc,
                                           roiType,
                                           handle);
    }
#ifdef GPU_SUPPORT
    else if ((handleBackend == RppBackend::RPP_HIP_BACKEND) &&
             (executionBackend == RppBackend::RPP_HIP_BACKEND))
    {
        return hip_exec_harris_response_tensor(static_cast<Rpp8u *>(srcPtr),
                                               srcDescPtr,
                                               static_cast<Rpp32f *>(dstPtr),
                                               dstDescPtr,
                                               blockSize,
                                               kSize,
                                               k,
                                               roiTensorPtrSrc,
                                               roiType,
                                               handle);
    }
#endif

    return RPP_ERROR_INCOMPATIBLE_BACKEND;
}

RppStatus rppt_orb_feature_detector(RppPtr_t srcPtr,
                                    RpptDescPtr srcDescPtr,
                                    RppPtr_t keypointsPtr,
                                    RppPtr_t descriptorsPtr,
                                    Rpp32u *numKeypointsPtr,
                                    Rpp32u nFeatures,
                                    Rpp32f *fastThreshold,
                                    Rpp32u nLevels,
                                    Rpp32f scaleFactor,
                                    Rpp32u edgeThreshold,
                                    Rpp32u patchSize,
                                    RpptOrbScoreType scoreType,
                                    RpptROIPtr roiTensorPtrSrc,
                                    RpptRoiType roiType,
                                    rppHandle_t rppHandle,
                                    RppBackend executionBackend)
{
    // Only U8 datatype supported (matching OpenCV)
    if (srcDescPtr->dataType != RpptDataType::U8)
        return RPP_ERROR_INVALID_SRC_DATATYPE;

    rpp::Handle &handle = rpp::deref(rppHandle);
    [[maybe_unused]] RppBackend handleBackend = handle.GetBackend();

    if (executionBackend == RppBackend::RPP_HOST_BACKEND)
    {
        return orb_detector_host_tensor(static_cast<Rpp8u *>(srcPtr),
                                        srcDescPtr,
                                        static_cast<RpptKeypoint *>(keypointsPtr),
                                        static_cast<Rpp8u *>(descriptorsPtr),
                                        numKeypointsPtr,
                                        nFeatures,
                                        fastThreshold,
                                        nLevels,
                                        scaleFactor,
                                        edgeThreshold,
                                        patchSize,
                                        scoreType,
                                        roiTensorPtrSrc,
                                        roiType,
                                        handle);
    }
#ifdef GPU_SUPPORT
    else if ((handleBackend == RppBackend::RPP_HIP_BACKEND) &&
             (executionBackend == RppBackend::RPP_HIP_BACKEND))
    {
        return hip_exec_orb_detector_tensor(static_cast<Rpp8u *>(srcPtr),
                                            srcDescPtr,
                                            static_cast<RpptKeypoint *>(keypointsPtr),
                                            static_cast<Rpp8u *>(descriptorsPtr),
                                            numKeypointsPtr,
                                            nFeatures,
                                            fastThreshold,
                                            nLevels,
                                            scaleFactor,
                                            edgeThreshold,
                                            patchSize,
                                            scoreType,
                                            roiTensorPtrSrc,
                                            roiType,
                                            handle);
    }
#endif

    return RPP_ERROR_INCOMPATIBLE_BACKEND;
}

RppStatus rppt_compute_orb_descriptors(RppPtr_t srcPtr,
                                       RpptDescPtr srcDescPtr,
                                       RppPtr_t keypointsPtr,
                                       Rpp32u *numKeypointsPtr,
                                       RppPtr_t descriptorsPtr,
                                       Rpp32u patchSize,
                                       RpptROIPtr roiTensorPtrSrc,
                                       RpptRoiType roiType,
                                       rppHandle_t rppHandle,
                                       RppBackend executionBackend)
{
    // Only U8 datatype supported (matching OpenCV)
    if (srcDescPtr->dataType != RpptDataType::U8)
        return RPP_ERROR_INVALID_SRC_DATATYPE;

    rpp::Handle &handle = rpp::deref(rppHandle);
    [[maybe_unused]] RppBackend handleBackend = handle.GetBackend();

    if (executionBackend == RppBackend::RPP_HOST_BACKEND)
    {
        return orb_descriptor_host_tensor(static_cast<Rpp8u *>(srcPtr),
                                          srcDescPtr,
                                          static_cast<RpptKeypoint *>(keypointsPtr),
                                          numKeypointsPtr,
                                          static_cast<Rpp8u *>(descriptorsPtr),
                                          patchSize,
                                          roiTensorPtrSrc,
                                          roiType,
                                          handle);
    }
#ifdef GPU_SUPPORT
    else if ((handleBackend == RppBackend::RPP_HIP_BACKEND) &&
             (executionBackend == RppBackend::RPP_HIP_BACKEND))
    {
        return hip_exec_orb_descriptor_tensor(static_cast<Rpp8u *>(srcPtr),
                                              srcDescPtr,
                                              static_cast<RpptKeypoint *>(keypointsPtr),
                                              numKeypointsPtr,
                                              static_cast<Rpp8u *>(descriptorsPtr),
                                              patchSize,
                                              roiTensorPtrSrc,
                                              roiType,
                                              handle);
    }
#endif

    return RPP_ERROR_INCOMPATIBLE_BACKEND;
}
