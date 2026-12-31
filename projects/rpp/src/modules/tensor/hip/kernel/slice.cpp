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

#include "driver/nd_copy/maps/slice.hpp"

#include <vector>

#include "driver/nd_copy/hip.hpp"
#include "hip_tensor_executors.hpp"

template <typename T>
RppStatus hip_exec_slice_tensor(T* srcPtr, RpptGenericDescPtr srcGenericDescPtr, T* dstPtr,
                                RpptGenericDescPtr dstGenericDescPtr, Rpp32s* anchorTensor,
                                Rpp32s* shapeTensor, T* fillValue, bool enablePadding,
                                Rpp32u* roiTensor, rpp::Handle& handle) {
    const rpp::NdDesc src = rpp::nd_desc(srcGenericDescPtr), dst = rpp::nd_desc(dstGenericDescPtr);
    const std::size_t count = static_cast<std::size_t>(dst.n) * src.rank;
    std::vector<Rpp32s> anchor, shape;
    std::vector<Rpp32u> roi;
    RPP_RETURN_IF_ERROR(rpp::read_on_host(handle, anchorTensor, count, anchor));
    RPP_RETURN_IF_ERROR(rpp::read_on_host(handle, shapeTensor, count, shape));
    if (roiTensor) RPP_RETURN_IF_ERROR(rpp::read_on_host(handle, roiTensor, count * 2, roi));
    auto windows = rpp::slice_windows(src, dst, anchor.data(), shape.data(),
                                      roiTensor ? roi.data() : nullptr, enablePadding);
    return rpp::nd_copy_hip<T, 1>({srcPtr}, {src}, dstPtr, dst, windows, fillValue, handle);
}

template RppStatus hip_exec_slice_tensor<Rpp32f>(Rpp32f*, RpptGenericDescPtr, Rpp32f*,
                                                 RpptGenericDescPtr, Rpp32s*, Rpp32s*, Rpp32f*,
                                                 bool, Rpp32u*, rpp::Handle&);
template RppStatus hip_exec_slice_tensor<Rpp8u>(Rpp8u*, RpptGenericDescPtr, Rpp8u*,
                                                RpptGenericDescPtr, Rpp32s*, Rpp32s*, Rpp8u*, bool,
                                                Rpp32u*, rpp::Handle&);
