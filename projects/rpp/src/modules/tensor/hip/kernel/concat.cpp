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

#include "driver/nd_copy/maps/concat.hpp"

#include <vector>

#include "driver/nd_copy/hip.hpp"
#include "hip_tensor_executors.hpp"

template <typename T>
RppStatus hip_exec_concat_tensor(T* srcPtr1, RpptGenericDescPtr srcPtr1GenericDescPtr, T* srcPtr2,
                                 RpptGenericDescPtr srcPtr2GenericDescPtr, T* dstPtr,
                                 RpptGenericDescPtr dstGenericDescPtr, Rpp32u axis,
                                 Rpp32u* srcPtr1roiTensor, Rpp32u* srcPtr2roiTensor,
                                 rpp::Handle& handle) {
    const rpp::NdDesc src[2] = {rpp::nd_desc(srcPtr1GenericDescPtr),
                                rpp::nd_desc(srcPtr2GenericDescPtr)};
    const rpp::NdDesc dst = rpp::nd_desc(dstGenericDescPtr);
    const std::size_t count = static_cast<std::size_t>(dst.n) * 2 * dst.rank;
    std::vector<Rpp32u> roi1, roi2;
    if (srcPtr1roiTensor)
        RPP_RETURN_IF_ERROR(rpp::read_on_host(handle, srcPtr1roiTensor, count, roi1));
    if (srcPtr2roiTensor)
        RPP_RETURN_IF_ERROR(rpp::read_on_host(handle, srcPtr2roiTensor, count, roi2));
    std::vector<rpp::NdCopyWindow<2>> windows;
    RPP_RETURN_IF_ERROR(rpp::concat_windows(
        src, dst, static_cast<int>(axis),
        {srcPtr1roiTensor ? roi1.data() : nullptr, srcPtr2roiTensor ? roi2.data() : nullptr},
        windows));
    return rpp::nd_copy_hip<T, 2>({srcPtr1, srcPtr2}, src, dstPtr, dst, windows, nullptr, handle);
}

template RppStatus hip_exec_concat_tensor<Rpp8u>(Rpp8u*, RpptGenericDescPtr, Rpp8u*,
                                                 RpptGenericDescPtr, Rpp8u*, RpptGenericDescPtr,
                                                 Rpp32u, Rpp32u*, Rpp32u*, rpp::Handle&);
template RppStatus hip_exec_concat_tensor<half>(half*, RpptGenericDescPtr, half*,
                                                RpptGenericDescPtr, half*, RpptGenericDescPtr,
                                                Rpp32u, Rpp32u*, Rpp32u*, rpp::Handle&);
template RppStatus hip_exec_concat_tensor<Rpp32f>(Rpp32f*, RpptGenericDescPtr, Rpp32f*,
                                                  RpptGenericDescPtr, Rpp32f*, RpptGenericDescPtr,
                                                  Rpp32u, Rpp32u*, Rpp32u*, rpp::Handle&);
template RppStatus hip_exec_concat_tensor<Rpp8s>(Rpp8s*, RpptGenericDescPtr, Rpp8s*,
                                                 RpptGenericDescPtr, Rpp8s*, RpptGenericDescPtr,
                                                 Rpp32u, Rpp32u*, Rpp32u*, rpp::Handle&);
