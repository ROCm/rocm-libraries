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

#include <vector>

#include "driver/core/hip/stage.hpp"
#include "driver/spatial/hip.hpp"
#include "driver/spatial/ops.hpp"
#include "hip_tensor_executors.hpp"
#include "spatter_mask.hpp"

template <typename T>
RppStatus hip_exec_spatter_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                  RpptDescPtr dstDescPtr, RpptRGB spatterColor, Rpp32u seed,
                                  RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                  rpp::Handle& handle) {
    const int n = srcDescPtr->n, width = srcDescPtr->w, height = srcDescPtr->h;
    // Only a larger image can have a ROI the masks do not cover.
    if (width > rpp::SpatterParams::kMaskW || height > rpp::SpatterParams::kMaskH) {
        std::vector<RpptROI> rois;
        if (roiTensorPtrSrc)
            RPP_RETURN_IF_ERROR(rpp::read_on_host(handle, roiTensorPtrSrc, n, rois));
        if (!rpp::spatter_rois_fit(roiTensorPtrSrc ? rois.data() : nullptr, roiType, n, width,
                                   height))
            return RPP_ERROR_HIGH_SRC_DIMENSION;
    }
    constexpr std::size_t kElements = rpp::SpatterParams::kMaskW * rpp::SpatterParams::kMaskH;
    const Rpp32f* mask = handle.DeviceConstant(spatterMask, kElements);
    const Rpp32f* inverse = handle.DeviceConstant(spatterMaskInv, kElements);
    if (!mask || !inverse) return RPP_ERROR_NOT_ENOUGH_MEMORY;
    const rpp::SpatterParams params = rpp::spatter_params(
        mask, inverse, spatterColor, srcDescPtr->c, rpp::intensity_scale<T>(), seed);
    return rpp::spatial_hip(rpp::Srcs<T, 1>{{srcPtr}}, srcDescPtr, dstPtr, dstDescPtr,
                            roiTensorPtrSrc, roiType, handle, params);
}

template RppStatus hip_exec_spatter_tensor(Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr, RpptRGB,
                                           Rpp32u, RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_spatter_tensor(half*, RpptDescPtr, half*, RpptDescPtr, RpptRGB, Rpp32u,
                                           RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_spatter_tensor(Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr, RpptRGB,
                                           Rpp32u, RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_spatter_tensor(Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr, RpptRGB,
                                           Rpp32u, RpptROIPtr, RpptRoiType, rpp::Handle&);
