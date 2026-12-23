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

template <typename T, typename D>
RppStatus hip_exec_tensor_arithmetic_tensor(T* srcPtr1, T* srcPtr2,
                                            RpptGenericDescPtr srcPtr1GenericDescPtr,
                                            RpptGenericDescPtr srcPtr2GenericDescPtr, D* dstPtr,
                                            RpptGenericDescPtr dstGenericDescPtr, RpptOp op,
                                            RpptBroadcastMode broadcastMode, Rpp32u* roiTensor1,
                                            Rpp32u* roiTensor2, rpp::Handle& handle) {
    const rpp::NdBatch<2> batch{
        {rpp::nd_desc(srcPtr1GenericDescPtr), rpp::nd_desc(srcPtr2GenericDescPtr)},
        rpp::nd_desc(dstGenericDescPtr),
        {roiTensor1, roiTensor2}};
    auto run = [&](auto valueOp) {
        return rpp::nd_pointwise_hip(rpp::Srcs<T, 2>{{srcPtr1, srcPtr2}}, batch, dstPtr,
                                     broadcastMode == RPP_BROADCAST_ENABLE, handle, valueOp);
    };
    // add, subtract and multiply keep the type; divide writes F32.
    if constexpr (std::is_same_v<T, D>) {
        if (op == RPP_TENSOR_OP_ADD) return run(rpp::NdAdd<T>{});
        if (op == RPP_TENSOR_OP_SUBTRACT) return run(rpp::NdSubtract<T>{});
        if (op == RPP_TENSOR_OP_MULTIPLY) return run(rpp::NdMultiply<T>{});
    }
    if constexpr (std::is_same_v<D, Rpp32f>) {
        if (op == RPP_TENSOR_OP_DIVIDE) return run(rpp::NdDivide<T>{});
    }
    return RPP_ERROR_NOT_IMPLEMENTED;
}

#define INSTANTIATE(T, D)                                                              \
    template RppStatus hip_exec_tensor_arithmetic_tensor(                              \
        T*, T*, RpptGenericDescPtr, RpptGenericDescPtr, D*, RpptGenericDescPtr, RpptOp, \
        RpptBroadcastMode, Rpp32u*, Rpp32u*, rpp::Handle&);
INSTANTIATE(Rpp8u, Rpp8u)
INSTANTIATE(Rpp8s, Rpp8s)
INSTANTIATE(Rpp16u, Rpp16u)
INSTANTIATE(Rpp16s, Rpp16s)
INSTANTIATE(Rpp32u, Rpp32u)
INSTANTIATE(Rpp32s, Rpp32s)
INSTANTIATE(half, half)
INSTANTIATE(Rpp32f, Rpp32f)
INSTANTIATE(Rpp8u, Rpp32f)
INSTANTIATE(Rpp8s, Rpp32f)
INSTANTIATE(Rpp16u, Rpp32f)
INSTANTIATE(Rpp16s, Rpp32f)
INSTANTIATE(Rpp32u, Rpp32f)
INSTANTIATE(Rpp32s, Rpp32f)
INSTANTIATE(half, Rpp32f)
#undef INSTANTIATE
