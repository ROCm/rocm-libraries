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

#include "driver/copy/maps/crop_and_patch.hpp"

#include "driver/copy/cpu.hpp"
#include "host_tensor_executors.hpp"

template <typename T>
RppStatus crop_and_patch_host_tensor(T* srcPtr1, T* srcPtr2, RpptDescPtr srcDescPtr, T* dstPtr,
                                     RpptDescPtr dstDescPtr, RpptROIPtr roiTensorPtrDst,
                                     RpptROIPtr cropRoiTensor, RpptROIPtr patchRoiTensor,
                                     RpptRoiType roiType, rpp::Handle& handle) {
    const rpp::PatchCopyMap map{roiTensorPtrDst, cropRoiTensor, patchRoiTensor, roiType,
                                rpp::copy_dims(srcDescPtr, dstDescPtr)};
    return rpp::copy_host(rpp::Srcs<T, 2>{{srcPtr1, srcPtr2}}, srcDescPtr, dstPtr, dstDescPtr,
                          handle, map, rpp::SameOp<rpp::CopyValue>{});
}

#define RPP_CROP_AND_PATCH_HOST(T)                                                                 \
    template RppStatus crop_and_patch_host_tensor(T*, T*, RpptDescPtr, T*, RpptDescPtr,            \
                                                  RpptROIPtr, RpptROIPtr, RpptROIPtr, RpptRoiType, \
                                                  rpp::Handle&);
RPP_CROP_AND_PATCH_HOST(Rpp8u)
RPP_CROP_AND_PATCH_HOST(Rpp16f)
RPP_CROP_AND_PATCH_HOST(Rpp32f)
RPP_CROP_AND_PATCH_HOST(Rpp8s)
#undef RPP_CROP_AND_PATCH_HOST
