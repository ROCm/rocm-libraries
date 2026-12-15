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
#include "rpp_hip_reduce.hpp"

template <typename T>
RppStatus hip_exec_tensor_stddev(T* srcPtr, RpptDescPtr srcDescPtr, Rpp32f* tensorStddevArr,
                                 Rpp32f* meanTensor, RpptROIPtr roiTensorPtrSrc,
                                 RpptRoiType roiType, rpp::Handle& handle) {
    // F16/F32 results are in 8-bit units.
    const float scale = sizeof(T) == 1 ? 1.0f : 255.0f;
    return rpp::reduce_hip(srcPtr, srcDescPtr, tensorStddevArr, roiTensorPtrSrc, roiType, handle,
                           rpp::StddevParams{meanTensor, static_cast<int>(srcDescPtr->c), scale});
}

template RppStatus hip_exec_tensor_stddev(Rpp8u*, RpptDescPtr, Rpp32f*, Rpp32f*, RpptROIPtr,
                                          RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_tensor_stddev(half*, RpptDescPtr, Rpp32f*, Rpp32f*, RpptROIPtr,
                                          RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_tensor_stddev(Rpp32f*, RpptDescPtr, Rpp32f*, Rpp32f*, RpptROIPtr,
                                          RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_tensor_stddev(Rpp8s*, RpptDescPtr, Rpp32f*, Rpp32f*, RpptROIPtr,
                                          RpptRoiType, rpp::Handle&);
