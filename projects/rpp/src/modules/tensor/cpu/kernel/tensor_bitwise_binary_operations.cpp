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

#include "driver/nd_pointwise/cpu.hpp"
#include "driver/nd_pointwise/ops.hpp"
#include "host_tensor_executors.hpp"

template <typename T>
struct rpp::HostNdVec<rpp::NdAnd<T>> : rpp::HostNdRegs<T> {
    static __m256i apply(const rpp::NdAnd<T>&, __m256i a, __m256i b) {
        return _mm256_and_si256(a, b);
    }
};

template <typename T>
struct rpp::HostNdVec<rpp::NdOr<T>> : rpp::HostNdRegs<T> {
    static __m256i apply(const rpp::NdOr<T>&, __m256i a, __m256i b) {
        return _mm256_or_si256(a, b);
    }
};

template <typename T>
struct rpp::HostNdVec<rpp::NdXor<T>> : rpp::HostNdRegs<T> {
    static __m256i apply(const rpp::NdXor<T>&, __m256i a, __m256i b) {
        return _mm256_xor_si256(a, b);
    }
};

template <typename T>
RppStatus tensor_bitwise_host_tensor(T* srcPtr1, T* srcPtr2,
                                     RpptGenericDescPtr srcPtr1GenericDescPtr,
                                     RpptGenericDescPtr srcPtr2GenericDescPtr, T* dstPtr,
                                     RpptGenericDescPtr dstGenericDescPtr, RpptBitwiseOp op,
                                     RpptBroadcastMode broadcastMode, Rpp32u* roiTensor1,
                                     Rpp32u* roiTensor2, rpp::Handle& handle) {
    const rpp::NdBatch<2> batch{
        {rpp::nd_desc(srcPtr1GenericDescPtr), rpp::nd_desc(srcPtr2GenericDescPtr)},
        rpp::nd_desc(dstGenericDescPtr),
        {roiTensor1, roiTensor2}};
    auto run = [&](auto valueOp) {
        return rpp::nd_pointwise_host(rpp::Srcs<T, 2>{{srcPtr1, srcPtr2}}, batch, dstPtr,
                                      broadcastMode == RPP_BROADCAST_ENABLE, handle, valueOp);
    };
    switch (op) {
        case RPP_TENSOR_OP_AND:
            return run(rpp::NdAnd<T>{});
        case RPP_TENSOR_OP_OR:
            return run(rpp::NdOr<T>{});
        case RPP_TENSOR_OP_XOR:
            return run(rpp::NdXor<T>{});
    }
    return RPP_ERROR_INVALID_ARGUMENTS;
}

#define INSTANTIATE(T)                                                                        \
    template RppStatus tensor_bitwise_host_tensor(                                            \
        T*, T*, RpptGenericDescPtr, RpptGenericDescPtr, T*, RpptGenericDescPtr, RpptBitwiseOp, \
        RpptBroadcastMode, Rpp32u*, Rpp32u*, rpp::Handle&);
INSTANTIATE(Rpp8u)
INSTANTIATE(Rpp16u)
INSTANTIATE(Rpp32u)
#undef INSTANTIATE
