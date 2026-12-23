/*
MIT License

Copyright (c) 2026 Advanced Micro Devices, Inc.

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

#include "driver/resample/cpu.hpp"
#include "host_tensor_executors.hpp"

template <typename S, typename D>
RppStatus resize_mirror_normalize_host_tensor(S* srcPtr, RpptDescPtr srcDescPtr, D* dstPtr,
                                              RpptDescPtr dstDescPtr, RpptImagePatchPtr dstImgSizes,
                                              Rpp32f* meanTensor, Rpp32f* stdDevTensor,
                                              Rpp32u* mirrorTensor,
                                              RpptInterpolationType interpolationType,
                                              RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                              rpp::Handle& handle) {
    return rpp::resample_host(
        srcPtr, srcDescPtr, dstPtr, dstDescPtr, roiTensorPtrSrc, roiType, handle,
        rpp::ResizeTaps{rpp::size_extent(dstImgSizes, dstDescPtr), mirrorTensor, interpolationType},
        rpp::StandardizeParams{meanTensor, stdDevTensor, static_cast<int>(srcDescPtr->c),
                               rpp::intensity_scale<S>()});
}

#define RPP_RMN_HOST(S, D)                                                              \
    template RppStatus resize_mirror_normalize_host_tensor(                             \
        S*, RpptDescPtr, D*, RpptDescPtr, RpptImagePatchPtr, Rpp32f*, Rpp32f*, Rpp32u*, \
        RpptInterpolationType, RpptROIPtr, RpptRoiType, rpp::Handle&);
RPP_RMN_HOST(Rpp8u, Rpp8u)
RPP_RMN_HOST(Rpp8u, Rpp16f)
RPP_RMN_HOST(Rpp8u, Rpp32f)
RPP_RMN_HOST(Rpp16f, Rpp16f)
RPP_RMN_HOST(Rpp32f, Rpp32f)
RPP_RMN_HOST(Rpp8s, Rpp8s)
#undef RPP_RMN_HOST
