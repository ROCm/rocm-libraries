// Copyright (c) 2017-2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#ifndef ROCRAND_NORMAL_H_
#define ROCRAND_NORMAL_H_

/** \rocrand_internal \addtogroup rocranddevice
 *
 *  @{
 */

#include "rocrand/rocrand_lfsr113.h"
#include "rocrand/rocrand_mrg31k3p.h"
#include "rocrand/rocrand_mrg32k3a.h"
#include "rocrand/rocrand_mtgp32.h"
#include "rocrand/rocrand_philox4x32_10.h"
#include "rocrand/rocrand_scrambled_sobol32.h"
#include "rocrand/rocrand_scrambled_sobol64.h"
#include "rocrand/rocrand_sobol32.h"
#include "rocrand/rocrand_sobol64.h"
#include "rocrand/rocrand_threefry2x32_20.h"
#include "rocrand/rocrand_threefry2x64_20.h"
#include "rocrand/rocrand_threefry4x32_20.h"
#include "rocrand/rocrand_threefry4x64_20.h"
#include "rocrand/rocrand_xorwow.h"

#include "rocrand/rocrand_uniform.h"

#include <hip/hip_runtime.h>

#include <math.h>

namespace rocrand_device
{
namespace detail
{

__forceinline__ __device__ __host__
float2 box_muller(unsigned int x, unsigned int y)
{
    float2 result;
    float  u = fmaf(x, ROCRAND_2POW32_INV, ROCRAND_2POW32_INV);
    float  v = fmaf(y, ROCRAND_2POW32_INV_2PI, ROCRAND_2POW32_INV_2PI);

#if defined(ROCRAND_DETAIL_GFX950_EXACT_FAST_PATH) && !defined(ROCRAND_PRECISE_BOX_MULLER)
    float s;
    float sn, cs;
    #if defined(ROCRAND_FAST_INEXACT_BOX_MULLER) || defined(ROCRAND_FAST_INEXACT_BOX_MULLER_SINCOSF)
    {
        // Opt-in ROCRAND_FAST_INEXACT_BOX_MULLER: NOT the bits of the generic code. The raw
        // v_log_f32 and v_sqrt_f32 with no correction steps, s = sqrt(-2 ln 2 * log2(u)) with
        // one rounded constant.
        const float l2 = __builtin_amdgcn_logf(u);
        #if defined(ROCRAND_FAST_INEXACT_BOX_MULLER_SINCOSF)
        // ROCRAND_FAST_INEXACT_BOX_MULLER_SINCOSF (implies ROCRAND_FAST_INEXACT_BOX_MULLER): sin and
        // cos as the generic code computes them (__sincosf(v)), so the outputs are bit for bit those
        // of the reference patch (sqrt_raw(-1.3862943611198906f * log2_raw(u)) times
        // __sincosf(v)): within 2 ulp / 4.8e-7 of the generic code's result.
        __sincosf(v, &sn, &cs);
        #else
        // v_sin_f32 / v_cos_f32 take their argument in turns, so they get (y + 1) * 2^-32 directly
        // instead of 2 pi (y + 1) * 2^-32 times 1 / (2 pi). Checked on all 2^32 x and all 2^32 y
        // (three partners each): within 2.9e-6 of the generic code's result, never a different
        // sign, zero or non-finite value, and on average closer than the generic code to the
        // formula evaluated exactly.
        const float t = fmaf(y, ROCRAND_2POW32_INV, ROCRAND_2POW32_INV);
        static_cast<void>(v); // not used on this path
        sn = __builtin_amdgcn_sinf(t);
        cs = __builtin_amdgcn_cosf(t);
        #endif
        s = __builtin_amdgcn_sqrtf(-1.3862943611198906f * l2);
    }
    #else
    {
        #pragma clang fp contract(off)
        // logf(u) as the device library expands it, less its denormal-input scaling and its
        // non-finite select: u = (x + 1) * 2^-32 lies in [2^-32, 1], always normal and finite.
        const float l2 = __builtin_amdgcn_logf(u);
        // sin and cos issued while the log is in flight (inside the priority window when
        // ROCRAND_BOX_MULLER_SETPRIO is defined)
        __sincosf(v, &sn, &cs);
        // -2 folded into ln2's hi/lo parts: a power of two, so every step is the original
        // times -2 exactly (no overflow or underflow in this range); only a zero's sign
        // can differ (u == 1 gives +0 here, -0 before), and sqrt keeps it a zero.
        const float ln2_hi = -2.0f * __int_as_float(0x3f317217);
        const float ln2_lo = -2.0f * __int_as_float(0x3377d1cf);
        // The library's round(lr + round(l2*lo + (l2*hi - lr))), lr = round(l2*hi), equals
        // round(l2*hi + round(l2*lo)) bit for bit for every float l2 in [-32, -4.7e-10]
        // (exhaustive check), the range v_log_f32 gives for u here;
        // l2 == 0 (u == 1) gives a zero either way.
        const float le = l2 * ln2_lo;
        // sqrtf(q) as the compiler expands it (v_sqrt_f32 and the one-ulp fma correction),
        // less its small-input scaling and its zero/inf class select: q = -2 ln u is in
        // {+-0} U [1.1e-7, 44.4], where both are no-ops (checked for q = +-0 by hand).
        const float q  = fmaf(l2, ln2_hi, le);
        const float r  = __builtin_amdgcn_sqrtf(q);
        const int   ri = __float_as_int(r);
        const float sm = __int_as_float(ri - 1);
        const float sp = __int_as_float(ri + 1);
        const float rm = fmaf(-sm, r, q);
        // e = sp*r - q is -rp exactly (the same rounding, mirrored), and +0 where rp is a zero.
        const float e = fmaf(sp, r, -q);
        // The same selection as integer adds on the bits: rm <= 0 and rp > 0 exclude each other
        // (sm*r < sp*r), so s = sm + [!(0 >= rm)] + [rp > 0]. [rp > 0] is e's sign bit (e is never
        // NaN or -0: sp is finite for every r here, including r = +-0); rm is NaN for r = +-0
        // (sm = r - 1 is a NaN pattern), where !(0 >= rm) is true and s = r.
        const unsigned int c1 = (0.0f >= rm) ? 0u : 1u;
        s = __int_as_float((int)((unsigned int)(ri - 1) + (__float_as_uint(e) >> 31) + c1));
    }
    #endif
    result.x = sn * s;
    // cs * s as an fma with a -0 addend: the same bits as the product (-0 is the additive
    // identity, the sign of a zero product included), but not an fmul, so the compiler
    // does not pair it with sn * s into one packed v_pk_mul_f32 (slower here). The -0 comes
    // from v_sad_u8 (0 + 0x80000000) so that it is not folded back into an fmul; it is
    // loop-invariant and computed once.
    result.y = fmaf(cs, s, __uint_as_float(__builtin_amdgcn_sad_u8(0u, 0u, 0x80000000u)));
    #if defined(ROCRAND_BOX_MULLER_SETPRIO)
    // Opt-in (not in the default build): rocrand_normal raised the priority before the
    // XORWOW steps; set it back to 0 before returning.
    __builtin_amdgcn_s_setprio(0);
    #endif
#elif defined(__HIP_DEVICE_COMPILE__)
    float s = sqrtf(-2.0f * logf(u));
    __sincosf(v, &result.x, &result.y);
    result.x *= s;
    result.y *= s;
#else
    float s  = sqrtf(-2.0f * logf(u));
    result.x = sinf(v) * s;
    result.y = cosf(v) * s;
#endif
    return result;
}

__forceinline__ __device__ __host__
float2 box_muller(unsigned long long v)
{
    unsigned int x = static_cast<unsigned int>(v);
    unsigned int y = static_cast<unsigned int>(v >> 32);

    return box_muller(x, y);
}

__forceinline__ __device__ __host__
double2 box_muller_double(uint4 v)
{
    double2                result;
    unsigned long long int v1
        = (unsigned long long int)v.x ^ ((unsigned long long int)v.y << (53 - 32));
    double u = fma(static_cast<double>(v1), ROCRAND_2POW53_INV_DOUBLE, ROCRAND_2POW53_INV_DOUBLE);
    unsigned long long int v2
        = (unsigned long long int)v.z ^ ((unsigned long long int)v.w << (53 - 32));
    double w = fma(static_cast<double>(v2),
                   ROCRAND_2POW53_INV_DOUBLE * 2.0,
                   ROCRAND_2POW53_INV_DOUBLE * 2.0);
    double s = sqrt(-2.0 * log(u));
#ifdef __HIP_DEVICE_COMPILE__
    sincospi(w, &result.x, &result.y);
    result.x *= s;
    result.y *= s;
#else
    result.x = sin(w * ROCRAND_PI_DOUBLE) * s;
    result.y = cos(w * ROCRAND_PI_DOUBLE) * s;
#endif
    return result;
}

__forceinline__ __device__ __host__
double2 box_muller_double(ulonglong2 v)
{
    unsigned int x = static_cast<unsigned int>(v.x);
    unsigned int y = static_cast<unsigned int>(v.x >> 32);
    unsigned int z = static_cast<unsigned int>(v.y);
    unsigned int w = static_cast<unsigned int>(v.y >> 32);

    return box_muller_double(make_uint4(x, y, z, w));
}

__forceinline__ __device__ __host__
__half2 box_muller_half(unsigned short x, unsigned short y)
{
#if defined(ROCRAND_HALF_MATH_SUPPORTED)
    __half u = __float2half(fmaf(x, ROCRAND_2POW16_INV, ROCRAND_2POW16_INV));
    __half v = __float2half(fmaf(y, ROCRAND_2POW16_INV_2PI, ROCRAND_2POW16_INV_2PI));
    __half s = hsqrt(__hmul(__float2half(-2.0f), hlog(u)));
    return __half2{__hmul(hsin(v), s), __hmul(hcos(v), s)};
#else
    float2 r;
    float  u = fmaf(x, ROCRAND_2POW16_INV, ROCRAND_2POW16_INV);
    float  v = fmaf(y, ROCRAND_2POW16_INV_2PI, ROCRAND_2POW16_INV_2PI);
    float  s = sqrtf(-2.0f * logf(u));
    #ifdef __HIP_DEVICE_COMPILE__
    __sincosf(v, &r.x, &r.y);
    r.x *= s;
    r.y *= s;
    #else
    r.x = sinf(v) * s;
    r.y = cosf(v) * s;
    #endif
    return __half2{__float2half(r.x), __float2half(r.y)};
#endif
}

template<typename state_type>
__forceinline__ __device__ __host__
float2 mrg_box_muller(unsigned int x, unsigned int y)
{
    float2 result;
    float  u = rocrand_device::detail::mrg_uniform_distribution<state_type>(x);
    float  v = rocrand_device::detail::mrg_uniform_distribution<state_type>(y) * ROCRAND_2PI;
    float  s = sqrtf(-2.0f * logf(u));
#ifdef __HIP_DEVICE_COMPILE__
    __sincosf(v, &result.x, &result.y);
    result.x *= s;
    result.y *= s;
#else
    result.x = sinf(v) * s;
    result.y = cosf(v) * s;
#endif
    return result;
}

template<typename state_type>
__forceinline__ __device__ __host__
double2 mrg_box_muller_double(unsigned int x, unsigned int y)
{
    double2 result;
    double  u = rocrand_device::detail::mrg_uniform_distribution<state_type>(x);
    double  v = rocrand_device::detail::mrg_uniform_distribution<state_type>(y) * 2.0;
    double  s = sqrt(-2.0 * log(u));
#ifdef __HIP_DEVICE_COMPILE__
    sincospi(v, &result.x, &result.y);
    result.x *= s;
    result.y *= s;
#else
    result.x = sin(v * ROCRAND_PI_DOUBLE) * s;
    result.y = cos(v * ROCRAND_PI_DOUBLE) * s;
#endif
    return result;
}

__forceinline__ __device__ __host__
float roc_f_erfinv(float x)
{
    float tt1, tt2, lnx, sgn;
    sgn = (x < 0.0f) ? -1.0f : 1.0f;

    x   = (1.0f - x) * (1.0f + x);
    lnx = logf(x);

#ifdef __HIP_DEVICE_COMPILE__
    if(isnan(lnx))
#else
    if(std::isnan(lnx))
#endif
        return 1.0f;
#ifdef __HIP_DEVICE_COMPILE__
    else if(isinf(lnx))
#else
    else if(std::isinf(lnx))
#endif
        return 0.0f;

    tt1 = 2.0f / (ROCRAND_PI * 0.147f) + 0.5f * lnx;
    tt2 = 1.0f / (0.147f) * lnx;

    return (sgn * sqrtf(-tt1 + sqrtf(tt1 * tt1 - tt2)));
}

__forceinline__ __device__ __host__
double roc_d_erfinv(double x)
{
    double tt1, tt2, lnx, sgn;
    sgn = (x < 0.0) ? -1.0 : 1.0;

    x   = (1.0 - x) * (1.0 + x);
    lnx = log(x);

#ifdef __HIP_DEVICE_COMPILE__
    if(isnan(lnx))
#else
    if(std::isnan(lnx))
#endif
        return 1.0;
#ifdef __HIP_DEVICE_COMPILE__
    else if(isinf(lnx))
#else
    else if(std::isinf(lnx))
#endif
        return 0.0;

    tt1 = 2.0 / (ROCRAND_PI_DOUBLE * 0.147) + 0.5 * lnx;
    tt2 = 1.0 / (0.147) * lnx;

    return (sgn * sqrt(-tt1 + sqrt(tt1 * tt1 - tt2)));
}

__forceinline__ __device__ __host__
float normal_distribution(unsigned int x)
{
    float p = ::rocrand_device::detail::uniform_distribution(x);
    float v = ROCRAND_SQRT2 * ::rocrand_device::detail::roc_f_erfinv(2.0f * p - 1.0f);
    return v;
}

__forceinline__ __device__ __host__
float normal_distribution(unsigned long long int x)
{
    float p = ::rocrand_device::detail::uniform_distribution(x);
    float v = ROCRAND_SQRT2 * ::rocrand_device::detail::roc_f_erfinv(2.0f * p - 1.0f);
    return v;
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
/// \brief Square root using the hardware instruction (v_sqrt_f32, about 1 ulp) instead of the
///   correctly rounded, denormal-safe sequence that sqrtf() expands to by default.
__forceinline__ __device__
float fast_sqrtf(float x)
{
    #if defined(__has_builtin) && __has_builtin(__builtin_amdgcn_sqrtf)
    return __builtin_amdgcn_sqrtf(x);
    #else
    return sqrtf(x);
    #endif
}

/// \brief Natural logarithm using the hardware instruction (v_log_f32 computes log2, about 1 ulp)
///   instead of the full-precision, denormal-safe sequence that logf() expands to by default.
__forceinline__ __device__
float fast_logf(float x)
{
    #if defined(__has_builtin) && __has_builtin(__builtin_amdgcn_logf)
    return __builtin_amdgcn_logf(x) * 0.693147180559945f; // log2(x) * ln(2)
    #else
    return __logf(x);
    #endif
}
#endif

/// \brief Faster variant of normal_distribution(unsigned int), used only by the MTGP32 device API.
///
/// Computes the same formula as roc_f_erfinv(): Winitzki's closed-form approximation of erfinv
/// (the constant 0.147), whose result differs from the exact erfinv by up to about 2e-3
/// (relative). On AMD GPUs the logarithm and square roots use the hardware instructions
/// (v_log_f32, v_sqrt_f32, about 1 ulp) instead of the full-precision, denormal-safe library
/// sequences. Measured over all 2^32 inputs, results differ from normal_distribution() by at
/// most a few ulp when |result| >= 1. Closer to 0 the difference grows, up to about 1e-3 when
/// |result| < 0.01, because the formula subtracts two nearly equal numbers there and both
/// versions are limited by float rounding.
/// The denormal handling of the library functions and the NaN check of roc_f_erfinv() are not
/// needed here: w = (1 - u)(1 + u) with |u| <= 1 is never NaN and is either 0 or >= 2^-23.
/// The host API keeps using normal_distribution().
__forceinline__ __device__ __host__
float normal_distribution_fast(unsigned int x)
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    const float p   = ::rocrand_device::detail::uniform_distribution(x);
    const float u   = 2.0f * p - 1.0f;
    const float sgn = (u < 0.0f) ? -1.0f : 1.0f;
    const float w   = (1.0f - u) * (1.0f + u);
    const float lnx = fast_logf(w);
    const float tt1 = 2.0f / (ROCRAND_PI * 0.147f) + 0.5f * lnx;
    const float tt2 = 1.0f / (0.147f) * lnx;
    const float v   = ROCRAND_SQRT2 * (sgn * fast_sqrtf(-tt1 + fast_sqrtf(tt1 * tt1 - tt2)));
    // w == 0 (u == +-1) gives lnx == -inf; return 0 in that case, as roc_f_erfinv() does,
    // using a select instead of a branch.
    return isinf(lnx) ? 0.0f : v;
#else
    return ::rocrand_device::detail::normal_distribution(x);
#endif
}

__forceinline__ __device__ __host__
float2 normal_distribution2(unsigned int v1, unsigned int v2)
{
    return ::rocrand_device::detail::box_muller(v1, v2);
}

__forceinline__ __device__ __host__
float2 normal_distribution2(uint2 v)
{
    return ::rocrand_device::detail::box_muller(v.x, v.y);
}

__forceinline__ __device__ __host__
float2 normal_distribution2(unsigned long long v)
{
    return ::rocrand_device::detail::box_muller(v);
}

__forceinline__ __device__ __host__
float4 normal_distribution4(uint4 v)
{
    float2 r1 = ::rocrand_device::detail::box_muller(v.x, v.y);
    float2 r2 = ::rocrand_device::detail::box_muller(v.z, v.w);
    return float4{r1.x, r1.y, r2.x, r2.y};
}

__forceinline__ __device__ __host__
float4 normal_distribution4(longlong2 v)
{
    float2 r1 = ::rocrand_device::detail::box_muller(v.x);
    float2 r2 = ::rocrand_device::detail::box_muller(v.y);
    return float4{r1.x, r1.y, r2.x, r2.y};
}

__forceinline__ __device__ __host__
float4 normal_distribution4(unsigned long long v1, unsigned long long v2)
{
    float2 r1 = ::rocrand_device::detail::box_muller(v1);
    float2 r2 = ::rocrand_device::detail::box_muller(v2);
    return float4{r1.x, r1.y, r2.x, r2.y};
}

__forceinline__ __device__ __host__
double normal_distribution_double(unsigned int x)
{
    double p = ::rocrand_device::detail::uniform_distribution_double(x);
    double v = ROCRAND_SQRT2 * ::rocrand_device::detail::roc_d_erfinv(2.0 * p - 1.0);
    return v;
}

__forceinline__ __device__ __host__
double normal_distribution_double(unsigned long long int x)
{
    double p = ::rocrand_device::detail::uniform_distribution_double(x);
    double v = ROCRAND_SQRT2 * ::rocrand_device::detail::roc_d_erfinv(2.0 * p - 1.0);
    return v;
}

__forceinline__ __device__ __host__
double2 normal_distribution_double2(uint4 v)
{
    return ::rocrand_device::detail::box_muller_double(v);
}

__forceinline__ __device__ __host__
double2 normal_distribution_double2(ulonglong2 v)
{
    return ::rocrand_device::detail::box_muller_double(v);
}

__forceinline__ __device__ __host__
__half2 normal_distribution_half2(unsigned int v)
{
    return ::rocrand_device::detail::box_muller_half(static_cast<unsigned short>(v),
                                                     static_cast<unsigned short>(v >> 16));
}

__forceinline__ __device__ __host__
__half2 normal_distribution_half2(unsigned long long v)
{
    return ::rocrand_device::detail::box_muller_half(static_cast<unsigned short>(v),
                                                     static_cast<unsigned short>(v >> 32));
}

template<typename state_type>
__forceinline__ __device__ __host__
float2 mrg_normal_distribution2(unsigned int v1, unsigned int v2)
{
    return ::rocrand_device::detail::mrg_box_muller<state_type>(v1, v2);
}

template<typename state_type>
__forceinline__ __device__ __host__
double2 mrg_normal_distribution_double2(unsigned int v1, unsigned int v2)
{
    return ::rocrand_device::detail::mrg_box_muller_double<state_type>(v1, v2);
}

template<typename state_type>
__forceinline__ __device__ __host__
__half2 mrg_normal_distribution_half2(unsigned int v)
{
    v = rocrand_device::detail::mrg_uniform_distribution_uint<state_type>(v);
    return ::rocrand_device::detail::box_muller_half(static_cast<unsigned short>(v),
                                                     static_cast<unsigned short>(v >> 16));
}

} // end namespace detail
} // end namespace rocrand_device

/**
 * \brief Returns a normally distributed \p float value.
 *
 * Generates and returns a normally distributed \p float value using Philox
 * generator in \p state, and increments position of the generator by one.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 * The function uses the Box-Muller transform method to generate two normally distributed
 * values, returns first of them, and saves the second to be returned on the next call.
 *
 * \param state Pointer to a state to use
 *
 * \return Normally distributed \p float value
 */
#ifndef ROCRAND_DETAIL_BM_NOT_IN_STATE
__forceinline__ __device__ __host__
float rocrand_normal(rocrand_state_philox4x32_10* state)
{
    typedef rocrand_device::detail::engine_boxmuller_helper<rocrand_state_philox4x32_10> bm_helper;

    if(bm_helper::has_float(state))
    {
        return bm_helper::get_float(state);
    }

    auto state1 = rocrand(state);
    auto state2 = rocrand(state);

    float2 r = rocrand_device::detail::normal_distribution2(state1, state2);
    bm_helper::save_float(state, r.y);
    return r.x;
}
#endif // ROCRAND_DETAIL_BM_NOT_IN_STATE

/**
 * \brief Returns two normally distributed \p float values.
 *
 * Generates and returns two normally distributed \p float values using Philox
 * generator in \p state, and increments position of the generator by two.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 * The function uses the Box-Muller transform method to generate two normally
 * distributed values, and returns both of them.
 *
 * \param state Pointer to a state to use
 *
 * \return Two normally distributed \p float value as \p float2
 */
__forceinline__ __device__ __host__
float2 rocrand_normal2(rocrand_state_philox4x32_10* state)
{
    auto state1 = rocrand(state);
    auto state2 = rocrand(state);

    return rocrand_device::detail::normal_distribution2(state1, state2);
}

/**
 * \brief Returns four normally distributed \p float values.
 *
 * Generates and returns four normally distributed \p float values using Philox
 * generator in \p state, and increments position of the generator by four.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 * The function uses the Box-Muller transform method to generate four normally
 * distributed values, and returns them.
 *
 * \param state Pointer to a state to use
 *
 * \return Four normally distributed \p float value as \p float4
 */
__forceinline__ __device__ __host__
float4 rocrand_normal4(rocrand_state_philox4x32_10* state)
{
    return rocrand_device::detail::normal_distribution4(rocrand4(state));
}

/**
 * \brief Returns a normally distributed \p double value.
 *
 * Generates and returns a normally distributed \p double value using Philox
 * generator in \p state, and increments position of the generator by two.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 * The function uses the Box-Muller transform method to generate two normally distributed
 * values, returns first of them, and saves the second to be returned on the next call.
 *
 * \param state Pointer to a state to use
 *
 * \return Normally distributed \p double value
 */
#ifndef ROCRAND_DETAIL_BM_NOT_IN_STATE
__forceinline__ __device__ __host__
double rocrand_normal_double(rocrand_state_philox4x32_10* state)
{
    typedef rocrand_device::detail::engine_boxmuller_helper<rocrand_state_philox4x32_10> bm_helper;

    if(bm_helper::has_double(state))
    {
        return bm_helper::get_double(state);
    }
    double2 r = rocrand_device::detail::normal_distribution_double2(rocrand4(state));
    bm_helper::save_double(state, r.y);
    return r.x;
}
#endif // ROCRAND_DETAIL_BM_NOT_IN_STATE

/**
 * \brief Returns two normally distributed \p double values.
 *
 * Generates and returns two normally distributed \p double values using Philox
 * generator in \p state, and increments position of the generator by four.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 * The function uses the Box-Muller transform method to generate two normally
 * distributed values, and returns both of them.
 *
 * \param state Pointer to a state to use
 *
 * \return Two normally distributed \p double values as \p double2
 */
__forceinline__ __device__ __host__
double2 rocrand_normal_double2(rocrand_state_philox4x32_10* state)
{
    return rocrand_device::detail::normal_distribution_double2(rocrand4(state));
}

/**
 * \brief Returns four normally distributed \p double values.
 *
 * Generates and returns four normally distributed \p double values using Philox
 * generator in \p state, and increments position of the generator by eight.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 * The function uses the Box-Muller transform method to generate four normally
 * distributed values, and returns them.
 *
 * \param state Pointer to a state to use
 *
 * \return Four normally distributed \p double values as \p double4
 */
__forceinline__ __device__ __host__
double4 rocrand_normal_double4(rocrand_state_philox4x32_10* state)
{
    double2 r1, r2;
    r1 = rocrand_device::detail::normal_distribution_double2(rocrand4(state));
    r2 = rocrand_device::detail::normal_distribution_double2(rocrand4(state));
    return double4{r1.x, r1.y, r2.x, r2.y};
}

/**
 * \brief Returns a normally distributed \p float value.
 *
 * Generates and returns a normally distributed \p float value using MRG31k3p
 * generator in \p state, and increments position of the generator by one.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 * The function uses the Box-Muller transform method to generate two normally distributed
 * values, returns first of them, and saves the second to be returned on the next call.
 *
 * \param state Pointer to a state to use
 *
 * \return Normally distributed \p float value
 */
#ifndef ROCRAND_DETAIL_BM_NOT_IN_STATE
__forceinline__ __device__ __host__
float rocrand_normal(rocrand_state_mrg31k3p* state)
{
    typedef rocrand_device::detail::engine_boxmuller_helper<rocrand_state_mrg31k3p> bm_helper;

    if(bm_helper::has_float(state))
    {
        return bm_helper::get_float(state);
    }

    auto state1 = state->next();
    auto state2 = state->next();

    float2 r
        = rocrand_device::detail::mrg_normal_distribution2<rocrand_state_mrg31k3p>(state1, state2);
    bm_helper::save_float(state, r.y);
    return r.x;
}
#endif // ROCRAND_DETAIL_BM_NOT_IN_STATE

/**
 * \brief Returns two normally distributed \p float values.
 *
 * Generates and returns two normally distributed \p float values using MRG31k3p
 * generator in \p state, and increments position of the generator by two.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 * The function uses the Box-Muller transform method to generate two normally
 * distributed values, and returns both of them.
 *
 * \param state Pointer to a state to use
 *
 * \return Two normally distributed \p float value as \p float2
 */
__forceinline__ __device__ __host__
float2 rocrand_normal2(rocrand_state_mrg31k3p* state)
{
    auto state1 = state->next();
    auto state2 = state->next();

    return rocrand_device::detail::mrg_normal_distribution2<rocrand_state_mrg31k3p>(state1, state2);
}

/**
 * \brief Returns a normally distributed \p double value.
 *
 * Generates and returns a normally distributed \p double value using MRG31k3p
 * generator in \p state, and increments position of the generator by one.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 * The function uses the Box-Muller transform method to generate two normally distributed
 * values, returns first of them, and saves the second to be returned on the next call.
 *
 * \param state Pointer to a state to use
 *
 * \return Normally distributed \p double value
 */
#ifndef ROCRAND_DETAIL_BM_NOT_IN_STATE
__forceinline__ __device__ __host__
double rocrand_normal_double(rocrand_state_mrg31k3p* state)
{
    typedef rocrand_device::detail::engine_boxmuller_helper<rocrand_state_mrg31k3p> bm_helper;

    if(bm_helper::has_double(state))
    {
        return bm_helper::get_double(state);
    }

    auto state1 = state->next();
    auto state2 = state->next();

    double2 r
        = rocrand_device::detail::mrg_normal_distribution_double2<rocrand_state_mrg31k3p>(state1,
                                                                                          state2);
    bm_helper::save_double(state, r.y);
    return r.x;
}
#endif // ROCRAND_DETAIL_BM_NOT_IN_STATE

/**
 * \brief Returns two normally distributed \p double values.
 *
 * Generates and returns two normally distributed \p double values using MRG31k3p
 * generator in \p state, and increments position of the generator by two.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 * The function uses the Box-Muller transform method to generate two normally
 * distributed values, and returns both of them.
 *
 * \param state Pointer to a state to use
 *
 * \return Two normally distributed \p double value as \p double2
 */
__forceinline__ __device__ __host__
double2 rocrand_normal_double2(rocrand_state_mrg31k3p* state)
{
    auto state1 = state->next();
    auto state2 = state->next();

    return rocrand_device::detail::mrg_normal_distribution_double2<rocrand_state_mrg31k3p>(state1,
                                                                                           state2);
}

/**
 * \brief Returns a normally distributed \p float value.
 *
 * Generates and returns a normally distributed \p float value using MRG32k3a
 * generator in \p state, and increments position of the generator by one.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 * The function uses the Box-Muller transform method to generate two normally distributed
 * values, returns first of them, and saves the second to be returned on the next call.
 *
 * \param state Pointer to a state to use
 *
 * \return Normally distributed \p float value
 */
#ifndef ROCRAND_DETAIL_BM_NOT_IN_STATE
__forceinline__ __device__ __host__
float rocrand_normal(rocrand_state_mrg32k3a* state)
{
    typedef rocrand_device::detail::engine_boxmuller_helper<rocrand_state_mrg32k3a> bm_helper;

    if(bm_helper::has_float(state))
    {
        return bm_helper::get_float(state);
    }

    auto state1 = state->next();
    auto state2 = state->next();

    float2 r
        = rocrand_device::detail::mrg_normal_distribution2<rocrand_state_mrg32k3a>(state1, state2);
    bm_helper::save_float(state, r.y);
    return r.x;
}
#endif // ROCRAND_DETAIL_BM_NOT_IN_STATE

/**
 * \brief Returns two normally distributed \p float values.
 *
 * Generates and returns two normally distributed \p float values using MRG32k3a
 * generator in \p state, and increments position of the generator by two.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 * The function uses the Box-Muller transform method to generate two normally
 * distributed values, and returns both of them.
 *
 * \param state Pointer to a state to use
 *
 * \return Two normally distributed \p float value as \p float2
 */
__forceinline__ __device__ __host__
float2 rocrand_normal2(rocrand_state_mrg32k3a* state)
{
    auto state1 = state->next();
    auto state2 = state->next();

    return rocrand_device::detail::mrg_normal_distribution2<rocrand_state_mrg32k3a>(state1, state2);
}

/**
 * \brief Returns a normally distributed \p double value.
 *
 * Generates and returns a normally distributed \p double value using MRG32k3a
 * generator in \p state, and increments position of the generator by one.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 * The function uses the Box-Muller transform method to generate two normally distributed
 * values, returns first of them, and saves the second to be returned on the next call.
 *
 * \param state Pointer to a state to use
 *
 * \return Normally distributed \p double value
 */
#ifndef ROCRAND_DETAIL_BM_NOT_IN_STATE
__forceinline__ __device__ __host__
double rocrand_normal_double(rocrand_state_mrg32k3a* state)
{
    typedef rocrand_device::detail::engine_boxmuller_helper<rocrand_state_mrg32k3a> bm_helper;

    if(bm_helper::has_double(state))
    {
        return bm_helper::get_double(state);
    }

    auto state1 = state->next();
    auto state2 = state->next();

    double2 r
        = rocrand_device::detail::mrg_normal_distribution_double2<rocrand_state_mrg32k3a>(state1,
                                                                                          state2);
    bm_helper::save_double(state, r.y);
    return r.x;
}
#endif // ROCRAND_DETAIL_BM_NOT_IN_STATE

/**
 * \brief Returns two normally distributed \p double values.
 *
 * Generates and returns two normally distributed \p double values using MRG32k3a
 * generator in \p state, and increments position of the generator by two.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 * The function uses the Box-Muller transform method to generate two normally
 * distributed values, and returns both of them.
 *
 * \param state Pointer to a state to use
 *
 * \return Two normally distributed \p double value as \p double2
 */
__forceinline__ __device__ __host__
double2 rocrand_normal_double2(rocrand_state_mrg32k3a* state)
{
    auto state1 = state->next();
    auto state2 = state->next();

    return rocrand_device::detail::mrg_normal_distribution_double2<rocrand_state_mrg32k3a>(state1,
                                                                                           state2);
}

/**
 * \brief Returns a normally distributed \p float value.
 *
 * Generates and returns a normally distributed \p float value using XORWOW
 * generator in \p state, and increments position of the generator by one.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 * The function uses the Box-Muller transform method to generate two normally distributed
 * values, returns first of them, and saves the second to be returned on the next call.
 *
 * \param state Pointer to a state to use
 *
 * \return Normally distributed \p float value
 */
#ifndef ROCRAND_DETAIL_BM_NOT_IN_STATE
__forceinline__ __device__ __host__
float rocrand_normal(rocrand_state_xorwow* state)
{
    typedef rocrand_device::detail::engine_boxmuller_helper<rocrand_state_xorwow> bm_helper;

    if(bm_helper::has_float(state))
    {
        return bm_helper::get_float(state);
    }
    #if defined(ROCRAND_DETAIL_GFX950_EXACT_FAST_PATH)
    unsigned int state1, state2;
        #if defined(ROCRAND_BOX_MULLER_SETPRIO) && !defined(ROCRAND_PRECISE_BOX_MULLER)
    // Opt-in: priority 1 to break the TRANS convoy; box_muller sets it back to 0.
    __builtin_amdgcn_s_setprio(1);
        #endif
    state->next2(state1, state2);
    #else
    auto state1 = rocrand(state);
    auto state2 = rocrand(state);
    #endif
    float2 r = rocrand_device::detail::normal_distribution2(state1, state2);
    bm_helper::save_float(state, r.y);
    return r.x;
}
#endif // ROCRAND_DETAIL_BM_NOT_IN_STATE

/**
 * \brief Returns two normally distributed \p float values.
 *
 * Generates and returns two normally distributed \p float values using XORWOW
 * generator in \p state, and increments position of the generator by two.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 * The function uses the Box-Muller transform method to generate two normally
 * distributed values, and returns both of them.
 *
 * \param state Pointer to a state to use
 *
 * \return Two normally distributed \p float values as \p float2
 */
__forceinline__ __device__ __host__
float2 rocrand_normal2(rocrand_state_xorwow* state)
{
#if defined(ROCRAND_DETAIL_GFX950_EXACT_FAST_PATH)
    unsigned int state1, state2;
    state->next2(state1, state2);
    #if defined(ROCRAND_BOX_MULLER_SETPRIO) && !defined(ROCRAND_PRECISE_BOX_MULLER)
    // Opt-in: the XORWOW steps (integer work) at the caller's priority, the Box-Muller
    // transform (transcendental work) at priority 1, so that a wave holding transcendental
    // work is picked first and overlaps with other waves' generator steps; box_muller sets
    // the priority back to 0.
    __builtin_amdgcn_s_setprio(1);
    #endif
#else
    auto state1 = rocrand(state);
    auto state2 = rocrand(state);
#endif
    return rocrand_device::detail::normal_distribution2(state1, state2);
}

/**
 * \brief Returns a normally distributed \p double value.
 *
 * Generates and returns a normally distributed \p double value using XORWOW
 * generator in \p state, and increments position of the generator by two.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 * The function uses the Box-Muller transform method to generate two normally distributed
 * values, returns first of them, and saves the second to be returned on the next call.
 *
 * \param state Pointer to a state to use
 *
 * \return Normally distributed \p double value
 */
#ifndef ROCRAND_DETAIL_BM_NOT_IN_STATE
__forceinline__ __device__ __host__
double rocrand_normal_double(rocrand_state_xorwow* state)
{
    typedef rocrand_device::detail::engine_boxmuller_helper<rocrand_state_xorwow> bm_helper;

    if(bm_helper::has_double(state))
    {
        return bm_helper::get_double(state);
    }

    auto state1 = rocrand(state);
    auto state2 = rocrand(state);
    auto state3 = rocrand(state);
    auto state4 = rocrand(state);

    double2 r = rocrand_device::detail::normal_distribution_double2(
        uint4{state1, state2, state3, state4});
    bm_helper::save_double(state, r.y);
    return r.x;
}
#endif // ROCRAND_DETAIL_BM_NOT_IN_STATE

/**
 * \brief Returns two normally distributed \p double values.
 *
 * Generates and returns two normally distributed \p double values using XORWOW
 * generator in \p state, and increments position of the generator by four.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 * The function uses the Box-Muller transform method to generate two normally
 * distributed values, and returns both of them.
 *
 * \param state Pointer to a state to use
 *
 * \return Two normally distributed \p double value as \p double2
 */
__forceinline__ __device__ __host__
double2 rocrand_normal_double2(rocrand_state_xorwow* state)
{
    auto state1 = rocrand(state);
    auto state2 = rocrand(state);
    auto state3 = rocrand(state);
    auto state4 = rocrand(state);

    return rocrand_device::detail::normal_distribution_double2(
        uint4{state1, state2, state3, state4});
}

/**
 * \brief Returns a normally distributed \p float value.
 *
 * Generates and returns a normally distributed \p float value using MTGP32
 * generator in \p state, and increments position of the generator by one.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 * On AMD GPUs the inverse-CDF transform uses hardware \c log and \c sqrt instructions.
 *
 * \param state Pointer to a state to use
 *
 * \return Normally distributed \p float value
 */
__forceinline__ __device__
float rocrand_normal(rocrand_state_mtgp32* state)
{
    return rocrand_device::detail::normal_distribution_fast(rocrand(state));
}

/**
 * \brief Returns two normally distributed \p float values.
 *
 * Generates and returns two normally distributed \p float values using MTGP32
 * generator in \p state, and increments position of the generator by two.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 * The function uses the Box-Muller transform method to generate two normally
 * distributed values, and returns both of them.
 *
 * \param state Pointer to a state to use
 *
 * \return Two normally distributed \p float values as \p float2
 */
__forceinline__ __device__
float2 rocrand_normal2(rocrand_state_mtgp32* state)
{
    auto state1 = rocrand(state);
    auto state2 = rocrand(state);
    return rocrand_device::detail::normal_distribution2(state1, state2);
}

/**
 * \brief Returns a normally distributed \p double value.
 *
 * Generates and returns a normally distributed \p double value using MTGP32
 * generator in \p state, and increments position of the generator by one.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 *
 * \param state Pointer to a state to use
 *
 * \return Normally distributed \p double value
 */
__forceinline__ __device__
double rocrand_normal_double(rocrand_state_mtgp32* state)
{
    return rocrand_device::detail::normal_distribution_double(rocrand(state));
}

/**
 * \brief Returns two normally distributed \p double values.
 *
 * Generates and returns two normally distributed \p double values using MTGP32
 * generator in \p state, and increments position of the generator by four.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 * The function uses the Box-Muller transform method to generate two normally
 * distributed values, and returns both of them.
 *
 * \param state Pointer to a state to use
 *
 * \return Two normally distributed \p double value as \p double2
 */
__forceinline__ __device__
double2 rocrand_normal_double2(rocrand_state_mtgp32* state)
{
    auto state1 = rocrand(state);
    auto state2 = rocrand(state);
    auto state3 = rocrand(state);
    auto state4 = rocrand(state);

    return rocrand_device::detail::normal_distribution_double2(
        uint4{state1, state2, state3, state4});
}

/**
 * \brief Returns a normally distributed \p float value.
 *
 * Generates and returns a normally distributed \p float value using SOBOL32
 * generator in \p state, and increments position of the generator by one.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 *
 * \param state Pointer to a state to use
 *
 * \return Normally distributed \p float value
 */
__forceinline__ __device__ __host__
float rocrand_normal(rocrand_state_sobol32* state)
{
    return rocrand_device::detail::normal_distribution(rocrand(state));
}

/**
 * \brief Returns a normally distributed \p double value.
 *
 * Generates and returns a normally distributed \p double value using SOBOL32
 * generator in \p state, and increments position of the generator by one.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 *
 * \param state Pointer to a state to use
 *
 * \return Normally distributed \p double value
 */
__forceinline__ __device__ __host__
double rocrand_normal_double(rocrand_state_sobol32* state)
{
    return rocrand_device::detail::normal_distribution_double(rocrand(state));
}

/**
 * \brief Returns a normally distributed \p float value.
 *
 * Generates and returns a normally distributed \p float value using SCRAMBLED_SOBOL32
 * generator in \p state, and increments position of the generator by one.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 *
 * \param state Pointer to a state to use
 *
 * \return Normally distributed \p float value
 */
__forceinline__ __device__ __host__
float rocrand_normal(rocrand_state_scrambled_sobol32* state)
{
    return rocrand_device::detail::normal_distribution(rocrand(state));
}

/**
 * \brief Returns a normally distributed \p double value.
 *
 * Generates and returns a normally distributed \p double value using SCRAMBLED_SOBOL32
 * generator in \p state, and increments position of the generator by one.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 *
 * \param state Pointer to a state to use
 *
 * \return Normally distributed \p double value
 */
__forceinline__ __device__ __host__
double rocrand_normal_double(rocrand_state_scrambled_sobol32* state)
{
    return rocrand_device::detail::normal_distribution_double(rocrand(state));
}

/**
 * \brief Returns a normally distributed \p float value.
 *
 * Generates and returns a normally distributed \p float value using SOBOL64
 * generator in \p state, and increments position of the generator by one.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 *
 * \param state Pointer to a state to use
 *
 * \return Normally distributed \p float value
 */
__forceinline__ __device__ __host__
float rocrand_normal(rocrand_state_sobol64* state)
{
    return rocrand_device::detail::normal_distribution(rocrand(state));
}

/**
 * \brief Returns a normally distributed \p double value.
 *
 * Generates and returns a normally distributed \p double value using SOBOL64
 * generator in \p state, and increments position of the generator by one.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 *
 * \param state Pointer to a state to use
 *
 * \return Normally distributed \p double value
 */
__forceinline__ __device__ __host__
double rocrand_normal_double(rocrand_state_sobol64* state)
{
    return rocrand_device::detail::normal_distribution_double(rocrand(state));
}

/**
 * \brief Returns a normally distributed \p float value.
 *
 * Generates and returns a normally distributed \p float value using SCRAMBLED_SOBOL64
 * generator in \p state, and increments position of the generator by one.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 *
 * \param state Pointer to a state to use
 *
 * \return Normally distributed \p float value
 */
__forceinline__ __device__ __host__
float rocrand_normal(rocrand_state_scrambled_sobol64* state)
{
    return rocrand_device::detail::normal_distribution(rocrand(state));
}

/**
 * \brief Returns a normally distributed \p double value.
 *
 * Generates and returns a normally distributed \p double value using SCRAMBLED_SOBOL64
 * generator in \p state, and increments position of the generator by one.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 *
 * \param state Pointer to a state to use
 *
 * \return Normally distributed \p double value
 */
__forceinline__ __device__ __host__
double rocrand_normal_double(rocrand_state_scrambled_sobol64* state)
{
    return rocrand_device::detail::normal_distribution_double(rocrand(state));
}

/**
 * \brief Returns a normally distributed \p float value.
 *
 * Generates and returns a normally distributed \p float value using LFSR113
 * generator in \p state, and increments position of the generator by one.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 *
 * \param state Pointer to a state to use
 *
 * \return Normally distributed \p float value
 */
__forceinline__ __device__ __host__
float rocrand_normal(rocrand_state_lfsr113* state)
{
    return rocrand_device::detail::normal_distribution(rocrand(state));
}

/**
 * \brief Returns two normally distributed \p float values.
 *
 * Generates and returns two normally distributed \p float values using LFSR113
 * generator in \p state, and increments position of the generator by two.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 * The function uses the Box-Muller transform method to generate two normally
 * distributed values, and returns both of them.
 *
 * \param state Pointer to a state to use
 *
 * \return Two normally distributed \p float value as \p float2
 */
__forceinline__ __device__ __host__
float2 rocrand_normal2(rocrand_state_lfsr113* state)
{
    auto state1 = rocrand(state);
    auto state2 = rocrand(state);

    return rocrand_device::detail::normal_distribution2(state1, state2);
}

/**
 * \brief Returns a normally distributed \p double value.
 *
 * Generates and returns a normally distributed \p double value using LFSR113
 * generator in \p state, and increments position of the generator by one.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 *
 * \param state Pointer to a state to use
 *
 * \return Normally distributed \p double value
 */
__forceinline__ __device__ __host__
double rocrand_normal_double(rocrand_state_lfsr113* state)
{
    return rocrand_device::detail::normal_distribution_double(rocrand(state));
}

/**
 * \brief Returns two normally distributed \p double values.
 *
 * Generates and returns two normally distributed \p double values using LFSR113
 * generator in \p state, and increments position of the generator by two.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 * The function uses the Box-Muller transform method to generate two normally
 * distributed values, and returns both of them.
 *
 * \param state Pointer to a state to use
 *
 * \return Two normally distributed \p double value as \p double2
 */
__forceinline__ __device__ __host__
double2 rocrand_normal_double2(rocrand_state_lfsr113* state)
{
    auto state1 = rocrand(state);
    auto state2 = rocrand(state);
    auto state3 = rocrand(state);
    auto state4 = rocrand(state);

    return rocrand_device::detail::normal_distribution_double2(
        uint4{state1, state2, state3, state4});
}

/**
 * \brief Returns a normally distributed \p double value.
 *
 * Generates and returns a normally distributed \p float value using ThreeFry
 * generator in \p state, and increments position of the generator by one.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 *
 * \param state Pointer to a state to use
 *
 * \return Normally distributed \p float value
 */
__forceinline__ __device__ __host__
float rocrand_normal(rocrand_state_threefry2x32_20* state)
{
    return rocrand_device::detail::normal_distribution(rocrand(state));
}

/**
 * \brief Returns two normally distributed \p float values.
 *
 * Generates and returns two normally distributed \p float values using ThreeFry
 * generator in \p state, and increments position of the generator by two.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 * The function uses the Box-Muller transform method to generate two normally
 * distributed values, and returns both of them.
 *
 * \param state Pointer to a state to use
 *
 * \return Two normally distributed \p float value as \p float2
 */
__forceinline__ __device__ __host__
float2 rocrand_normal2(rocrand_state_threefry2x32_20* state)
{
    return rocrand_device::detail::normal_distribution2(rocrand2(state));
}

/**
 * \brief Returns a normally distributed \p double value.
 *
 * Generates and returns a normally distributed \p double value using ThreeFry
 * generator in \p state, and increments position of the generator by one.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 *
 * \param state Pointer to a state to use
 *
 * \return Normally distributed \p double value
 */
__forceinline__ __device__ __host__
double rocrand_normal_double(rocrand_state_threefry2x32_20* state)
{
    return rocrand_device::detail::normal_distribution_double(rocrand(state));
}

/**
 * \brief Returns two normally distributed \p double values.
 *
 * Generates and returns two normally distributed \p double values using ThreeFry
 * generator in \p state, and increments position of the generator by four.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 * The function uses the Box-Muller transform method to generate two normally
 * distributed values, and returns both of them.
 *
 * \param state Pointer to a state to use
 *
 * \return Two normally distributed \p double value as \p double2
 */
__forceinline__ __device__ __host__
double2 rocrand_normal_double2(rocrand_state_threefry2x32_20* state)
{
    auto state1 = rocrand2(state);
    auto state2 = rocrand2(state);

    return rocrand_device::detail::normal_distribution_double2(
        uint4{state1.x, state1.y, state2.x, state2.y});
}

/**
 * \brief Returns a normally distributed \p double value.
 *
 * Generates and returns a normally distributed \p float value using ThreeFry
 * generator in \p state, and increments position of the generator by one.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 *
 * \param state Pointer to a state to use
 *
 * \return Normally distributed \p float value
 */
__forceinline__ __device__ __host__
float rocrand_normal(rocrand_state_threefry2x64_20* state)
{
    return rocrand_device::detail::normal_distribution(rocrand(state));
}

/**
 * \brief Returns two normally distributed \p float values.
 *
 * Generates and returns two normally distributed \p float values using ThreeFry
 * generator in \p state, and increments position of the generator by one.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 * The function uses the Box-Muller transform method to generate two normally
 * distributed values, and returns both of them.
 *
 * \param state Pointer to a state to use
 *
 * \return Two normally distributed \p float value as \p float2
 */
__forceinline__ __device__ __host__
float2 rocrand_normal2(rocrand_state_threefry2x64_20* state)
{
    return rocrand_device::detail::normal_distribution2(rocrand(state));
}

/**
 * \brief Returns a normally distributed \p double value.
 *
 * Generates and returns a normally distributed \p double value using ThreeFry
 * generator in \p state, and increments position of the generator by one.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 *
 * \param state Pointer to a state to use
 *
 * \return Normally distributed \p double value
 */
__forceinline__ __device__ __host__
double rocrand_normal_double(rocrand_state_threefry2x64_20* state)
{
    return rocrand_device::detail::normal_distribution_double(rocrand(state));
}

/**
 * \brief Returns two normally distributed \p double values.
 *
 * Generates and returns two normally distributed \p double values using ThreeFry
 * generator in \p state, and increments position of the generator by two.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 * The function uses the Box-Muller transform method to generate two normally
 * distributed values, and returns both of them.
 *
 * \param state Pointer to a state to use
 *
 * \return Two normally distributed \p double value as \p double2
 */
__forceinline__ __device__ __host__
double2 rocrand_normal_double2(rocrand_state_threefry2x64_20* state)
{
    return rocrand_device::detail::normal_distribution_double2(rocrand2(state));
}

/**
 * \brief Returns a normally distributed \p double value.
 *
 * Generates and returns a normally distributed \p float value using ThreeFry
 * generator in \p state, and increments position of the generator by one.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 *
 * \param state Pointer to a state to use
 *
 * \return Normally distributed \p float value
 */
__forceinline__ __device__ __host__
float rocrand_normal(rocrand_state_threefry4x32_20* state)
{
    return rocrand_device::detail::normal_distribution(rocrand(state));
}

/**
 * \brief Returns two normally distributed \p float values.
 *
 * Generates and returns two normally distributed \p float values using ThreeFry
 * generator in \p state, and increments position of the generator by two.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 * The function uses the Box-Muller transform method to generate two normally
 * distributed values, and returns both of them.
 *
 * \param state Pointer to a state to use
 *
 * \return Two normally distributed \p float value as \p float2
 */
__forceinline__ __device__ __host__
float2 rocrand_normal2(rocrand_state_threefry4x32_20* state)
{
    auto state1 = rocrand(state);
    auto state2 = rocrand(state);

    return rocrand_device::detail::normal_distribution2(state1, state2);
}

/**
 * \brief Returns a normally distributed \p double value.
 *
 * Generates and returns a normally distributed \p double value using ThreeFry
 * generator in \p state, and increments position of the generator by one.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 *
 * \param state Pointer to a state to use
 *
 * \return Normally distributed \p double value
 */
__forceinline__ __device__ __host__
double rocrand_normal_double(rocrand_state_threefry4x32_20* state)
{
    return rocrand_device::detail::normal_distribution_double(rocrand(state));
}

/**
 * \brief Returns two normally distributed \p double values.
 *
 * Generates and returns two normally distributed \p double values using ThreeFry
 * generator in \p state, and increments position of the generator by four.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 * The function uses the Box-Muller transform method to generate two normally
 * distributed values, and returns both of them.
 *
 * \param state Pointer to a state to use
 *
 * \return Two normally distributed \p double value as \p double2
 */
__forceinline__ __device__ __host__
double2 rocrand_normal_double2(rocrand_state_threefry4x32_20* state)
{
    return rocrand_device::detail::normal_distribution_double2(rocrand4(state));
}

/**
 * \brief Returns a normally distributed \p double value.
 *
 * Generates and returns a normally distributed \p float value using ThreeFry
 * generator in \p state, and increments position of the generator by one.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 *
 * \param state Pointer to a state to use
 *
 * \return Normally distributed \p float value
 */
__forceinline__ __device__ __host__
float rocrand_normal(rocrand_state_threefry4x64_20* state)
{
    return rocrand_device::detail::normal_distribution(rocrand(state));
}

/**
 * \brief Returns two normally distributed \p float values.
 *
 * Generates and returns two normally distributed \p float values using ThreeFry
 * generator in \p state, and increments position of the generator by two.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 * The function uses the Box-Muller transform method to generate two normally
 * distributed values, and returns both of them.
 *
 * \param state Pointer to a state to use
 *
 * \return Two normally distributed \p float value as \p float2
 */
__forceinline__ __device__ __host__
float2 rocrand_normal2(rocrand_state_threefry4x64_20* state)
{
    auto state1 = rocrand(state);
    auto state2 = rocrand(state);

    return rocrand_device::detail::normal_distribution2(state1, state2);
}

/**
 * \brief Returns a normally distributed \p double value.
 *
 * Generates and returns a normally distributed \p double value using ThreeFry
 * generator in \p state, and increments position of the generator by one.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 *
 * \param state Pointer to a state to use
 *
 * \return Normally distributed \p double value
 */
__forceinline__ __device__ __host__
double rocrand_normal_double(rocrand_state_threefry4x64_20* state)
{
    return rocrand_device::detail::normal_distribution_double(rocrand(state));
}

/**
 * \brief Returns two normally distributed \p double values.
 *
 * Generates and returns two normally distributed \p double values using ThreeFry
 * generator in \p state, and increments position of the generator by two.
 * Used normal distribution has mean value equal to 0.0f, and standard deviation
 * equal to 1.0f.
 * The function uses the Box-Muller transform method to generate two normally
 * distributed values, and returns both of them.
 *
 * \param state Pointer to a state to use
 *
 * \return Two normally distributed \p double value as \p double2
 */
__forceinline__ __device__ __host__
double2 rocrand_normal_double2(rocrand_state_threefry4x64_20* state)
{
    auto state1 = rocrand(state);
    auto state2 = rocrand(state);

    return rocrand_device::detail::normal_distribution_double2(ulonglong2{state1, state2});
}

/** @} */ // end of group rocranddevice

#endif // ROCRAND_NORMAL_H_
