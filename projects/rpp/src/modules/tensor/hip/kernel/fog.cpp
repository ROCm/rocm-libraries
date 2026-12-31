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

#include "driver/spatial/hip.hpp"
#include "driver/spatial/ops.hpp"
#include "hip_tensor_executors.hpp"

template <typename T>
RppStatus hip_exec_fog_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr, RpptDescPtr dstDescPtr,
                              const Rpp32f* masks, const Rpp32f* intensityFactor,
                              const Rpp32f* grayFactor, Rpp32u seed, RpptROIPtr roiTensorPtrSrc,
                              RpptRoiType roiType, rpp::Handle& handle) {
    constexpr std::size_t kMaskElements = rpp::FogParams::kMaskW * rpp::FogParams::kMaskH;
    const Rpp32f* deviceMasks = handle.DeviceConstant(masks, 2 * kMaskElements);
    if (!deviceMasks) return RPP_ERROR_NOT_ENOUGH_MEMORY;
    const rpp::FogParams params{deviceMasks,
                                intensityFactor,
                                grayFactor,
                                seed,
                                static_cast<int>(srcDescPtr->w),
                                static_cast<int>(srcDescPtr->h),
                                rpp::intensity_scale<T>()};
    return rpp::spatial_hip(rpp::Srcs<T, 1>{{srcPtr}}, srcDescPtr, dstPtr, dstDescPtr,
                            roiTensorPtrSrc, roiType, handle, params);
}

template RppStatus hip_exec_fog_tensor(Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr, const Rpp32f*,
                                       const Rpp32f*, const Rpp32f*, Rpp32u, RpptROIPtr,
                                       RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_fog_tensor(half*, RpptDescPtr, half*, RpptDescPtr, const Rpp32f*,
                                       const Rpp32f*, const Rpp32f*, Rpp32u, RpptROIPtr,
                                       RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_fog_tensor(Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr, const Rpp32f*,
                                       const Rpp32f*, const Rpp32f*, Rpp32u, RpptROIPtr,
                                       RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_fog_tensor(Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr, const Rpp32f*,
                                       const Rpp32f*, const Rpp32f*, Rpp32u, RpptROIPtr,
                                       RpptRoiType, rpp::Handle&);
