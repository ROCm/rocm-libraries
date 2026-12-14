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

#include "host_feature_executors.hpp"

// Dense Harris response (full image output)
template <typename T>
RppStatus harris_response_host_tensor(T* srcPtr, RpptDescPtr srcDescPtr, Rpp32f* dstPtr,
                                      RpptDescPtr dstDescPtr, Rpp32u blockSize, Rpp32u kSize,
                                      Rpp32f* k, RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                      rpp::Handle& handle) {
    // TODO: Implement dense Harris corner response
    return RPP_ERROR_NOT_IMPLEMENTED;
}

// Sparse Harris response at keypoint locations
template <typename T>
RppStatus harris_response_at_keypoints_host_tensor(T* srcPtr, RpptDescPtr srcDescPtr,
                                                   RpptKeypoint* keypointsPtr,
                                                   Rpp32u* numKeypointsPtr, Rpp32u maxKeypoints,
                                                   Rpp32u blockSize, Rpp32f k,
                                                   RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                                   rpp::Handle& handle) {
    // TODO: Implement Harris corner response at keypoint locations
    return RPP_ERROR_NOT_IMPLEMENTED;
}

// Explicit template instantiations - dense
template RppStatus harris_response_host_tensor<Rpp8u>(Rpp8u*, RpptDescPtr, Rpp32f*, RpptDescPtr,
                                                      Rpp32u, Rpp32u, Rpp32f*, RpptROIPtr,
                                                      RpptRoiType, rpp::Handle&);
template RppStatus harris_response_host_tensor<Rpp16f>(Rpp16f*, RpptDescPtr, Rpp32f*, RpptDescPtr,
                                                       Rpp32u, Rpp32u, Rpp32f*, RpptROIPtr,
                                                       RpptRoiType, rpp::Handle&);
template RppStatus harris_response_host_tensor<Rpp32f>(Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr,
                                                       Rpp32u, Rpp32u, Rpp32f*, RpptROIPtr,
                                                       RpptRoiType, rpp::Handle&);
template RppStatus harris_response_host_tensor<Rpp8s>(Rpp8s*, RpptDescPtr, Rpp32f*, RpptDescPtr,
                                                      Rpp32u, Rpp32u, Rpp32f*, RpptROIPtr,
                                                      RpptRoiType, rpp::Handle&);

// Explicit template instantiations - sparse (at keypoints)
template RppStatus harris_response_at_keypoints_host_tensor<Rpp8u>(Rpp8u*, RpptDescPtr,
                                                                   RpptKeypoint*, Rpp32u*, Rpp32u,
                                                                   Rpp32u, Rpp32f, RpptROIPtr,
                                                                   RpptRoiType, rpp::Handle&);
template RppStatus harris_response_at_keypoints_host_tensor<Rpp16f>(Rpp16f*, RpptDescPtr,
                                                                    RpptKeypoint*, Rpp32u*, Rpp32u,
                                                                    Rpp32u, Rpp32f, RpptROIPtr,
                                                                    RpptRoiType, rpp::Handle&);
template RppStatus harris_response_at_keypoints_host_tensor<Rpp32f>(Rpp32f*, RpptDescPtr,
                                                                    RpptKeypoint*, Rpp32u*, Rpp32u,
                                                                    Rpp32u, Rpp32f, RpptROIPtr,
                                                                    RpptRoiType, rpp::Handle&);
template RppStatus harris_response_at_keypoints_host_tensor<Rpp8s>(Rpp8s*, RpptDescPtr,
                                                                   RpptKeypoint*, Rpp32u*, Rpp32u,
                                                                   Rpp32u, Rpp32f, RpptROIPtr,
                                                                   RpptRoiType, rpp::Handle&);
