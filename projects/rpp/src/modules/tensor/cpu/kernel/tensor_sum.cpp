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

#include "driver/reduce/cpu.hpp"
#include "host_tensor_executors.hpp"

namespace rpp {

// U8/I8 rows sum with byte SADs.
template <typename Out, typename T>
struct HostReduceSchedule<SumReduce<Out>, T> : HostReduceDefaultSchedule {
    static constexpr bool kByteRows = sizeof(T) == 1;
};

}  // namespace rpp

template <typename T, typename Out>
RppStatus tensor_sum_host(T* srcPtr, RpptDescPtr srcDescPtr, Out* tensorSumArr,
                          RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType, rpp::Handle& handle) {
    return rpp::reduce_host(srcPtr, srcDescPtr, tensorSumArr, roiTensorPtrSrc, roiType, handle,
                            rpp::SameOp<rpp::SumReduce<Out>>{});
}

template RppStatus tensor_sum_host(Rpp8u*, RpptDescPtr, Rpp64u*, RpptROIPtr, RpptRoiType,
                                   rpp::Handle&);
template RppStatus tensor_sum_host(Rpp16f*, RpptDescPtr, Rpp32f*, RpptROIPtr, RpptRoiType,
                                   rpp::Handle&);
template RppStatus tensor_sum_host(Rpp32f*, RpptDescPtr, Rpp32f*, RpptROIPtr, RpptRoiType,
                                   rpp::Handle&);
template RppStatus tensor_sum_host(Rpp8s*, RpptDescPtr, Rpp64s*, RpptROIPtr, RpptRoiType,
                                   rpp::Handle&);
