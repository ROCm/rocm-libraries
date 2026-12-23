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

// 8- and 16-bit sums and differences saturate natively; F32 needs no saturation. Other cases run
// the scalar op.
template <typename T>
constexpr bool kSaturatingRegs = std::is_integral_v<T> && sizeof(T) <= 2;

template <typename T>
struct AddRegs : rpp::HostNdRegs<T> {
    static __m256i apply(const rpp::NdAdd<T>&, __m256i a, __m256i b) {
        if constexpr (std::is_same_v<T, Rpp8u>)
            return _mm256_adds_epu8(a, b);
        else if constexpr (std::is_same_v<T, Rpp8s>)
            return _mm256_adds_epi8(a, b);
        else if constexpr (std::is_same_v<T, Rpp16u>)
            return _mm256_adds_epu16(a, b);
        else
            return _mm256_adds_epi16(a, b);
    }
    static __m256 apply(const rpp::NdAdd<T>&, __m256 a, __m256 b) {
        return _mm256_add_ps(a, b);
    }
};

template <typename T>
struct SubtractRegs : rpp::HostNdRegs<T> {
    static __m256i apply(const rpp::NdSubtract<T>&, __m256i a, __m256i b) {
        if constexpr (std::is_same_v<T, Rpp8u>)
            return _mm256_subs_epu8(a, b);
        else if constexpr (std::is_same_v<T, Rpp8s>)
            return _mm256_subs_epi8(a, b);
        else if constexpr (std::is_same_v<T, Rpp16u>)
            return _mm256_subs_epu16(a, b);
        else
            return _mm256_subs_epi16(a, b);
    }
    static __m256 apply(const rpp::NdSubtract<T>&, __m256 a, __m256 b) {
        return _mm256_sub_ps(a, b);
    }
};

template <typename T>
struct NoRegs {
    static constexpr bool enabled = false;
};

template <typename T>
struct rpp::HostNdVec<rpp::NdAdd<T>>
    : std::conditional_t<kSaturatingRegs<T> || std::is_same_v<T, Rpp32f>, AddRegs<T>, NoRegs<T>> {};

template <typename T>
struct rpp::HostNdVec<rpp::NdSubtract<T>>
    : std::conditional_t<kSaturatingRegs<T> || std::is_same_v<T, Rpp32f>, SubtractRegs<T>,
                         NoRegs<T>> {};

template <>
struct rpp::HostNdVec<rpp::NdMultiply<Rpp32f>> : rpp::HostNdRegs<Rpp32f> {
    static __m256 apply(const rpp::NdMultiply<Rpp32f>&, __m256 a, __m256 b) {
        return _mm256_mul_ps(a, b);
    }
};

template <>
struct rpp::HostNdVec<rpp::NdDivide<Rpp32f>> : rpp::HostNdRegs<Rpp32f> {
    static __m256 apply(const rpp::NdDivide<Rpp32f>&, __m256 a, __m256 b) {
        const __m256 zero = _mm256_cmp_ps(b, _mm256_setzero_ps(), _CMP_EQ_OQ);
        return _mm256_andnot_ps(zero, _mm256_div_ps(a, b));
    }
};

template <typename T, typename D>
RppStatus tensor_arithmetic_host_tensor(T* srcPtr1, T* srcPtr2,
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
        return rpp::nd_pointwise_host(rpp::Srcs<T, 2>{{srcPtr1, srcPtr2}}, batch, dstPtr,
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
    template RppStatus tensor_arithmetic_host_tensor(                                  \
        T*, T*, RpptGenericDescPtr, RpptGenericDescPtr, D*, RpptGenericDescPtr, RpptOp, \
        RpptBroadcastMode, Rpp32u*, Rpp32u*, rpp::Handle&);
INSTANTIATE(Rpp8u, Rpp8u)
INSTANTIATE(Rpp8s, Rpp8s)
INSTANTIATE(Rpp16u, Rpp16u)
INSTANTIATE(Rpp16s, Rpp16s)
INSTANTIATE(Rpp32u, Rpp32u)
INSTANTIATE(Rpp32s, Rpp32s)
INSTANTIATE(Rpp16f, Rpp16f)
INSTANTIATE(Rpp32f, Rpp32f)
INSTANTIATE(Rpp8u, Rpp32f)
INSTANTIATE(Rpp8s, Rpp32f)
INSTANTIATE(Rpp16u, Rpp32f)
INSTANTIATE(Rpp16s, Rpp32f)
INSTANTIATE(Rpp32u, Rpp32f)
INSTANTIATE(Rpp32s, Rpp32f)
INSTANTIATE(Rpp16f, Rpp32f)
#undef INSTANTIATE
