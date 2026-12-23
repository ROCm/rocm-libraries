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
#include "rpp_cpu_simd_math.hpp"

namespace {

// log(|x|) on 8 lanes, matching rpp::NdLog.
__m256 log_abs(__m256 x) {
    const __m256 v = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), x);
    const __m256 zero = _mm256_cmp_ps(v, _mm256_setzero_ps(), _CMP_EQ_OQ);
    return _mm256_blendv_ps(log_ps(v), _mm256_set1_ps(rpp::kLogOfZero), zero);
}

}  // namespace

// F32 output only; F16 runs the scalar op.
template <typename T>
struct rpp::HostNdVec<rpp::NdLog<T, Rpp32f>> {
    static constexpr bool enabled = true;
    static constexpr int kStep = 8;
    static __m256 load(const T* p) {
        if constexpr (std::is_same_v<T, Rpp32f>) {
            return _mm256_loadu_ps(p);
        } else {
            const __m128i x = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
            if constexpr (std::is_same_v<T, Rpp8u>)
                return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(x));
            else
                return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(x));
        }
    }
    static __m256 apply(const rpp::NdLog<T, Rpp32f>&, __m256 x) {
        return log_abs(x);
    }
    static void store(Rpp32f* p, __m256 v) {
        _mm256_storeu_ps(p, v);
    }
};

template <typename T, typename D>
RppStatus log_generic_host_tensor(T* srcPtr, RpptGenericDescPtr srcGenericDescPtr, D* dstPtr,
                                  RpptGenericDescPtr dstGenericDescPtr, Rpp32u* roiTensor,
                                  rpp::Handle& handle) {
    const rpp::NdBatch<1> batch{
        {rpp::nd_desc(srcGenericDescPtr)}, rpp::nd_desc(dstGenericDescPtr), {roiTensor}};
    return rpp::nd_pointwise_host(rpp::Srcs<T, 1>{{srcPtr}}, batch, dstPtr, false, handle,
                                  rpp::NdLog<T, D>{});
}

template RppStatus log_generic_host_tensor(Rpp8u*, RpptGenericDescPtr, Rpp32f*, RpptGenericDescPtr,
                                           Rpp32u*, rpp::Handle&);
template RppStatus log_generic_host_tensor(Rpp8s*, RpptGenericDescPtr, Rpp32f*, RpptGenericDescPtr,
                                           Rpp32u*, rpp::Handle&);
template RppStatus log_generic_host_tensor(Rpp16f*, RpptGenericDescPtr, Rpp16f*,
                                           RpptGenericDescPtr, Rpp32u*, rpp::Handle&);
template RppStatus log_generic_host_tensor(Rpp32f*, RpptGenericDescPtr, Rpp32f*,
                                           RpptGenericDescPtr, Rpp32u*, rpp::Handle&);
