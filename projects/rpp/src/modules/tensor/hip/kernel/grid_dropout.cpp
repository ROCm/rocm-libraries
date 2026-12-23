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

#include "driver/copy/hip.hpp"
#include "driver/copy/maps/box_fill.hpp"
#include "driver/core/hip/stage.hpp"
#include "hip_tensor_executors.hpp"

// The holes are the boxes themselves; maxHoleW and maxHoleH are not needed.
template <typename T>
RppStatus hip_exec_grid_dropout_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                       RpptDescPtr dstDescPtr, RpptRoiLtrb* anchorBoxInfoTensor,
                                       Rpp32u boxesInEachImage, Rpp32u, Rpp32u,
                                       RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                       rpp::Handle& handle) {
    const int n = static_cast<int>(dstDescPtr->n), stride = static_cast<int>(boxesInEachImage);
    rpp::ScratchStage stage(handle);
    const rpp::BoxFillMap<T> map{stage.device(roiTensorPtrSrc, n),
                                 roiType,
                                 stage.device(anchorBoxInfoTensor, n * stride),
                                 nullptr,
                                 stride,
                                 nullptr,
                                 static_cast<int>(srcDescPtr->c),
                                 rpp::copy_dims(srcDescPtr, dstDescPtr)};
    RPP_RETURN_IF_ERROR(stage.status());
    return rpp::copy_hip(rpp::Srcs<T, 1>{{srcPtr}}, srcDescPtr, dstPtr, dstDescPtr, handle, map,
                         rpp::SameOp<rpp::CopyValue>{});
}

template RppStatus hip_exec_grid_dropout_tensor(Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr,
                                                RpptRoiLtrb*, Rpp32u, Rpp32u, Rpp32u, RpptROIPtr,
                                                RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_grid_dropout_tensor(half*, RpptDescPtr, half*, RpptDescPtr,
                                                RpptRoiLtrb*, Rpp32u, Rpp32u, Rpp32u, RpptROIPtr,
                                                RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_grid_dropout_tensor(Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr,
                                                RpptRoiLtrb*, Rpp32u, Rpp32u, Rpp32u, RpptROIPtr,
                                                RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_grid_dropout_tensor(Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr,
                                                RpptRoiLtrb*, Rpp32u, Rpp32u, Rpp32u, RpptROIPtr,
                                                RpptRoiType, rpp::Handle&);
