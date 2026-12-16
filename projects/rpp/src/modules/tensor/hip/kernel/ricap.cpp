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

#include "hip_tensor_executors.hpp"
#include "rpp_hip_copy.hpp"

// permutationTensor is in host memory; it is staged into the scratch buffer on the stream.
template <typename T>
RppStatus hip_exec_ricap_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                RpptDescPtr dstDescPtr, Rpp32u* permutationTensor,
                                RpptROIPtr roiPtrInputCropRegion, RpptRoiType roiType,
                                rpp::Handle& handle) {
    Rpp32u* permutation =
        reinterpret_cast<Rpp32u*>(handle.GetInitHandle()->mem.mgpu.scratchBufferHip.floatmem);
    RPP_HIP_RETURN_IF_ERROR(hipMemcpyAsync(permutation, permutationTensor,
                                           sizeof(Rpp32u) * 4 * dstDescPtr->n,
                                           hipMemcpyHostToDevice, handle.GetStream()));
    rpp::RicapCopyMap map{{}, permutation, rpp::copy_dims(srcDescPtr, dstDescPtr)};
    for (int k = 0; k < 4; k++)
        map.crop[k] =
            rpp::roi_rect(roiPtrInputCropRegion, k, roiType, map.dims.srcW, map.dims.srcH);
    return rpp::copy_hip(rpp::Srcs<T, 1>{{srcPtr}}, srcDescPtr, dstPtr, dstDescPtr, handle, map,
                         rpp::SameOp<rpp::CopyValue>{});
}

template RppStatus hip_exec_ricap_tensor(Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr, Rpp32u*,
                                         RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_ricap_tensor(half*, RpptDescPtr, half*, RpptDescPtr, Rpp32u*,
                                         RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_ricap_tensor(Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr, Rpp32u*,
                                         RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_ricap_tensor(Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr, Rpp32u*,
                                         RpptROIPtr, RpptRoiType, rpp::Handle&);
