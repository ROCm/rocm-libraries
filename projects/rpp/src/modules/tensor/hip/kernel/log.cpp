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

#include "driver/nd_pointwise/hip.hpp"
#include "driver/nd_pointwise/ops.hpp"
#include "hip_tensor_executors.hpp"

template <typename T, typename U>
RppStatus hip_exec_log_generic_tensor(T* srcPtr, RpptGenericDescPtr srcGenericDescPtr, U* dstPtr,
                                      RpptGenericDescPtr dstGenericDescPtr, uint* roiTensor,
                                      rpp::Handle& handle) {
    const rpp::NdBatch<1> batch{
        {rpp::nd_desc(srcGenericDescPtr)}, rpp::nd_desc(dstGenericDescPtr), {roiTensor}};
    return rpp::nd_pointwise_hip(rpp::Srcs<T, 1>{{srcPtr}}, batch, dstPtr, false, handle,
                                 rpp::NdLog<T, U>{});
}

template RppStatus hip_exec_log_generic_tensor(Rpp8u*, RpptGenericDescPtr, Rpp32f*,
                                               RpptGenericDescPtr, uint*, rpp::Handle&);
template RppStatus hip_exec_log_generic_tensor(Rpp8s*, RpptGenericDescPtr, Rpp32f*,
                                               RpptGenericDescPtr, uint*, rpp::Handle&);
template RppStatus hip_exec_log_generic_tensor(half*, RpptGenericDescPtr, half*,
                                               RpptGenericDescPtr, uint*, rpp::Handle&);
template RppStatus hip_exec_log_generic_tensor(Rpp32f*, RpptGenericDescPtr, Rpp32f*,
                                               RpptGenericDescPtr, uint*, rpp::Handle&);
