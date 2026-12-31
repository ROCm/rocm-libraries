/*
MIT License

Copyright (c) 2026 Advanced Micro Devices, Inc.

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

/**
 * @file vector_math.hpp
 * @brief Eight-lane floating-point arithmetic for HOST kernels.
 *
 * Provides SIMD overloads of scalar math functions and constructs vectors
 * of consecutive pixel coordinates for position-dependent operations.
 */

#ifndef RPP_DRIVER_CORE_CPU_VECTOR_MATH_HPP
#define RPP_DRIVER_CORE_CPU_VECTOR_MATH_HPP

#include <cmath>

#include "driver/core/kernel_math.hpp"
#include "rpp_cpu_common.hpp"

#if !__AVX2__
#error "driver/core/cpu/vector_math.hpp needs AVX2 (native, or emulated through SIMDE)"
#endif

namespace rpp {

// Eight float lanes, so op functors can be written once as scalar-looking code.
struct vfloat8 {
    __m256 v;
};
inline vfloat8 operator+(vfloat8 a, vfloat8 b) {
    return {_mm256_add_ps(a.v, b.v)};
}
inline vfloat8 operator-(vfloat8 a, vfloat8 b) {
    return {_mm256_sub_ps(a.v, b.v)};
}
inline vfloat8 operator*(vfloat8 a, vfloat8 b) {
    return {_mm256_mul_ps(a.v, b.v)};
}
inline vfloat8 operator+(vfloat8 a, float b) {
    return a + vfloat8{_mm256_set1_ps(b)};
}
inline vfloat8 operator-(vfloat8 a, float b) {
    return a - vfloat8{_mm256_set1_ps(b)};
}
inline vfloat8 operator*(vfloat8 a, float b) {
    return a * vfloat8{_mm256_set1_ps(b)};
}
inline vfloat8 operator-(float a, vfloat8 b) {
    return vfloat8{_mm256_set1_ps(a)} - b;
}

// Vector overloads of driver/core/kernel_math.hpp.
inline vfloat8 operator+(float a, vfloat8 b) {
    return vfloat8{_mm256_set1_ps(a)} + b;
}
inline vfloat8 operator*(float a, vfloat8 b) {
    return vfloat8{_mm256_set1_ps(a)} * b;
}
inline vfloat8 operator/(vfloat8 a, vfloat8 b) {
    return {_mm256_div_ps(a.v, b.v)};
}
inline vfloat8 wmin(vfloat8 a, vfloat8 b) {
    return {_mm256_min_ps(a.v, b.v)};
}
inline vfloat8 wmax(vfloat8 a, vfloat8 b) {
    return {_mm256_max_ps(a.v, b.v)};
}
inline vfloat8 wmin(vfloat8 a, float b) {
    return {_mm256_min_ps(a.v, _mm256_set1_ps(b))};
}
inline vfloat8 wmax(vfloat8 a, float b) {
    return {_mm256_max_ps(a.v, _mm256_set1_ps(b))};
}
inline vfloat8 wrint(vfloat8 x) {
    return {_mm256_round_ps(x.v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)};
}
inline vfloat8 wfloor(vfloat8 x) {
    return {_mm256_floor_ps(x.v)};
}
// p[i] per lane, i truncated to an index.
inline vfloat8 load_at(const float* p, vfloat8 i) {
    return {_mm256_i32gather_ps(p, _mm256_cvttps_epi32(i.v), 4)};
}
inline vfloat8 wabs(vfloat8 x) {
    return {_mm256_andnot_ps(_mm256_set1_ps(-0.0f), x.v)};
}
inline vfloat8 wsqrt(vfloat8 x) {
    return {_mm256_sqrt_ps(x.v)};
}
// e^x by the Cephes polynomial, within a few ulp. x is limited to the range whose result is a
// normal float, so very negative x gives about 1e-38 rather than 0.
inline vfloat8 wexp(vfloat8 a) {
    __m256 x = _mm256_min_ps(_mm256_max_ps(a.v, _mm256_set1_ps(-87.3f)), _mm256_set1_ps(88.0f));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504089f)),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    x = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
    x = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), x);
    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
    for (float c : {1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f, 1.6666665459e-1f,
                    5.0000001201e-1f, 1.0f, 1.0f})
        y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(c));
    const __m256i exponent = _mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127));
    return {_mm256_mul_ps(y, _mm256_castsi256_ps(_mm256_slli_epi32(exponent, 23)))};
}

// Math beyond + - * for op functors, overloaded for float (scalar tails) and vfloat8.
inline float vfloor(float x) {
    return std::floor(x);
}
inline vfloat8 vfloor(vfloat8 x) {
    return {_mm256_floor_ps(x.v)};
}
inline float vmin(float x, float hi) {
    return std::fmin(x, hi);
}
inline vfloat8 vmin(vfloat8 x, float hi) {
    return {_mm256_min_ps(x.v, _mm256_set1_ps(hi))};
}
inline float vmax(float x, float lo) {
    return std::fmax(x, lo);
}
inline vfloat8 vmax(vfloat8 x, float lo) {
    return {_mm256_max_ps(x.v, _mm256_set1_ps(lo))};
}
inline vfloat8 vfma(vfloat8 x, float a, float b) {
    return {_mm256_fmadd_ps(x.v, _mm256_set1_ps(a), _mm256_set1_ps(b))};
}
// x^g for x >= 0, lane by lane through std::pow.
inline float vpow(float x, float g) {
    return std::pow(x, g);
}
inline vfloat8 vpow(vfloat8 x, float g) {
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, x.v);
    for (float& l : lanes) l = std::pow(l, g);
    return {_mm256_load_ps(lanes)};
}
// a where x >= t, else b.
inline float vselect_ge(float x, float t, float a, float b) {
    return x >= t ? a : b;
}
inline vfloat8 vselect_ge(vfloat8 x, float t, vfloat8 a, vfloat8 b) {
    return {_mm256_blendv_ps(b.v, a.v, _mm256_cmp_ps(x.v, _mm256_set1_ps(t), _CMP_GE_OQ))};
}

// a where x < t, else b.
inline vfloat8 vselect_lt(vfloat8 x, float t, vfloat8 a, vfloat8 b) {
    return {_mm256_blendv_ps(b.v, a.v, _mm256_cmp_ps(x.v, _mm256_set1_ps(t), _CMP_LT_OQ))};
}

template <>
struct Lanes<vfloat8> {
    static constexpr int kWidth = 8;
    static vfloat8 splat(float v) {
        return {_mm256_set1_ps(v)};
    }
    static vfloat8 x(int x) {
        return {_mm256_add_ps(_mm256_set1_ps(static_cast<float>(x)),
                              _mm256_setr_ps(0, 1, 2, 3, 4, 5, 6, 7))};
    }
    static vfloat8 load(const float* p) {
        return {_mm256_loadu_ps(p)};
    }
};

}  // namespace rpp

#endif  // RPP_DRIVER_CORE_CPU_VECTOR_MATH_HPP
