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
RppStatus hip_exec_rain_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr, RpptDescPtr dstDescPtr,
                               Rpp32f rainPercentage, Rpp32u rainWidth, Rpp32u rainHeight,
                               Rpp32f slantAngle, const Rpp32f* alpha, Rpp32u seed,
                               RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                               rpp::Handle& handle) {
    const int width = srcDescPtr->w, height = srcDescPtr->h;
    // One layer for the batch: drops are 200 of 255 intensity units.
    const std::vector<float> layer =
        rpp::rain_layer(width, height, rainPercentage, rainWidth, rainHeight, slantAngle,
                        200.0f * rpp::intensity_scale<T>(), seed);
    RPP_RETURN_IF_ERROR(handle.EnsureAudioScratchBuffer(layer.size()));
    Rpp32f* deviceLayer = handle.GetInitHandle()->mem.mgpu.scratchBufferHip.floatmem;
    // A copy from pageable memory has read it all by the time the call returns.
    RPP_HIP_RETURN_IF_ERROR(hipMemcpyAsync(deviceLayer, layer.data(), layer.size() * sizeof(float),
                                           hipMemcpyHostToDevice, handle.GetStream()));
    return rpp::spatial_hip(rpp::Srcs<T, 1>{{srcPtr}}, srcDescPtr, dstPtr, dstDescPtr,
                            roiTensorPtrSrc, roiType, handle,
                            rpp::RainParams{deviceLayer, width, height, alpha});
}

template RppStatus hip_exec_rain_tensor(Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr, Rpp32f, Rpp32u,
                                        Rpp32u, Rpp32f, const Rpp32f*, Rpp32u, RpptROIPtr,
                                        RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_rain_tensor(half*, RpptDescPtr, half*, RpptDescPtr, Rpp32f, Rpp32u,
                                        Rpp32u, Rpp32f, const Rpp32f*, Rpp32u, RpptROIPtr,
                                        RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_rain_tensor(Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr, Rpp32f, Rpp32u,
                                        Rpp32u, Rpp32f, const Rpp32f*, Rpp32u, RpptROIPtr,
                                        RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_rain_tensor(Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr, Rpp32f, Rpp32u,
                                        Rpp32u, Rpp32f, const Rpp32f*, Rpp32u, RpptROIPtr,
                                        RpptRoiType, rpp::Handle&);
