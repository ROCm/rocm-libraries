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

#include "driver/copy/cpu.hpp"
#include "driver/copy/maps/roi_copy.hpp"
#include "driver/core/normalize_ops.hpp"
#include "host_tensor_executors.hpp"

template <typename S, typename D>
RppStatus crop_mirror_normalize_host_tensor(S* srcPtr, RpptDescPtr srcDescPtr, D* dstPtr,
                                            RpptDescPtr dstDescPtr, Rpp32f* offsetTensor,
                                            Rpp32f* multiplierTensor, Rpp32u* mirrorTensor,
                                            RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                            rpp::Handle& handle) {
    const rpp::RoiCopyMap map{roiTensorPtrSrc, roiType, mirrorTensor, nullptr,
                              rpp::copy_dims(srcDescPtr, dstDescPtr)};
    const rpp::NormalizeParams value{multiplierTensor, offsetTensor,
                                     static_cast<int>(srcDescPtr->c), rpp::intensity_scale<S>()};
    return rpp::copy_host(rpp::Srcs<S, 1>{{srcPtr}}, srcDescPtr, dstPtr, dstDescPtr, handle, map,
                          value);
}

#define RPP_CMN_HOST(S, D)                                                                      \
    template RppStatus crop_mirror_normalize_host_tensor(S*, RpptDescPtr, D*, RpptDescPtr,      \
                                                         Rpp32f*, Rpp32f*, Rpp32u*, RpptROIPtr, \
                                                         RpptRoiType, rpp::Handle&);
RPP_CMN_HOST(Rpp8u, Rpp8u)
RPP_CMN_HOST(Rpp8u, Rpp16f)
RPP_CMN_HOST(Rpp8u, Rpp32f)
RPP_CMN_HOST(Rpp16f, Rpp16f)
RPP_CMN_HOST(Rpp32f, Rpp32f)
RPP_CMN_HOST(Rpp8s, Rpp8s)
#undef RPP_CMN_HOST
