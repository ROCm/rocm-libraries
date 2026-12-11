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

#ifndef HIP_FEATURE_EXECUTORS_HPP
#define HIP_FEATURE_EXECUTORS_HPP

#include <hip/hip_runtime.h>
#include "rpp_hip_load_store.hpp"

#ifdef GPU_SUPPORT

// FAST corner detection - HIP launcher
RppStatus hip_exec_fast_corner_tensor(Rpp8u *srcPtr,
                                      RpptDescPtr srcDescPtr,
                                      RpptKeypoint *keypointsPtr,
                                      Rpp32u *numKeypointsPtr,
                                      Rpp32u maxKeypointsPerImage,
                                      Rpp32f *threshold,
                                      Rpp32u nonmaxSuppression,
                                      RpptFastType fastType,
                                      RpptROIPtr roiTensorPtrSrc,
                                      RpptRoiType roiType,
                                      rpp::Handle &handle);

// Harris corner response - HIP launcher
RppStatus hip_exec_harris_response_tensor(Rpp8u *srcPtr,
                                          RpptDescPtr srcDescPtr,
                                          Rpp32f *dstPtr,
                                          RpptDescPtr dstDescPtr,
                                          Rpp32u blockSize,
                                          Rpp32u kSize,
                                          Rpp32f *k,
                                          RpptROIPtr roiTensorPtrSrc,
                                          RpptRoiType roiType,
                                          rpp::Handle &handle);

// Feature orientation - HIP launcher
RppStatus hip_exec_feature_orientation_tensor(Rpp8u *srcPtr,
                                              RpptDescPtr srcDescPtr,
                                              RpptKeypoint *keypointsPtr,
                                              Rpp32u *numKeypointsPtr,
                                              Rpp32u patchRadius,
                                              RpptROIPtr roiTensorPtrSrc,
                                              RpptRoiType roiType,
                                              rpp::Handle &handle);

// ORB detector (full pipeline) - HIP launcher
RppStatus hip_exec_orb_detector_tensor(Rpp8u *srcPtr,
                                       RpptDescPtr srcDescPtr,
                                       RpptKeypoint *keypointsPtr,
                                       Rpp8u *descriptorsPtr,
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
                                       rpp::Handle &handle);

// ORB descriptor computation - HIP launcher
RppStatus hip_exec_orb_descriptor_tensor(Rpp8u *srcPtr,
                                         RpptDescPtr srcDescPtr,
                                         RpptKeypoint *keypointsPtr,
                                         Rpp32u *numKeypointsPtr,
                                         Rpp8u *descriptorsPtr,
                                         Rpp32u patchSize,
                                         RpptROIPtr roiTensorPtrSrc,
                                         RpptRoiType roiType,
                                         rpp::Handle &handle);

#endif // GPU_SUPPORT

#endif // HIP_FEATURE_EXECUTORS_HPP
