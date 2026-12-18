// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

/**
 * @file Int64.hpp
 * @brief Forwarding functions for int64_t type to enable uniform unqualified calls.
 *
 * Introduced in hipdnn_data_sdk 0.3.0.
 *
 * This header provides forwarding functions that delegate to std:: implementations
 * or exact/saturating integer implementations for int64_t type. This enables code using
 * `using namespace hipdnn_data_sdk::types` to work uniformly with int64_t and other types.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace hipdnn_data_sdk::types
{

namespace detail
{

template <typename T>
inline constexpr bool IS_SIGNED_INT64_V
    = std::is_integral_v<T> && std::is_signed_v<T> && sizeof(T) == sizeof(int64_t);

inline int64_t saturatingDoubleToInt64(double val)
{
    if(std::isnan(val))
    {
        return 0;
    }
    // static_cast<double>(INT64_MAX) rounds up to 2^63 = 9223372036854775808.0,
    // which is out of range for int64_t. Comparing against 2^63 avoids float-cast-overflow UB.
    if(val >= 9223372036854775808.0)
    {
        return std::numeric_limits<int64_t>::max();
    }
    if(val <= -9223372036854775808.0)
    {
        return std::numeric_limits<int64_t>::min();
    }
    return static_cast<int64_t>(val);
}

inline int64_t saturatingFmaInt64(int64_t x, int64_t y, int64_t z)
{
    // Exact 128-bit signed multiply-add via portable 32-bit half-word arithmetic.
    const uint64_t ux = (x < 0) ? (0ULL - static_cast<uint64_t>(x)) : static_cast<uint64_t>(x);
    const uint64_t uy = (y < 0) ? (0ULL - static_cast<uint64_t>(y)) : static_cast<uint64_t>(y);
    const bool prodNeg = (x != 0 && y != 0) && ((x < 0) != (y < 0));

    const uint64_t x0 = ux & 0xFFFFFFFFULL;
    const uint64_t x1 = ux >> 32;
    const uint64_t y0 = uy & 0xFFFFFFFFULL;
    const uint64_t y1 = uy >> 32;

    const uint64_t p00 = x0 * y0;
    const uint64_t p01 = x0 * y1;
    const uint64_t p10 = x1 * y0;
    const uint64_t p11 = x1 * y1;

    const uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
    const uint64_t pLo = (p00 & 0xFFFFFFFFULL) | ((mid & 0xFFFFFFFFULL) << 32);
    const uint64_t pHi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);

    // Convert product to two's complement 128-bit (hi, lo); |x * y| <= 2^126.
    uint64_t hi = pHi;
    uint64_t lo = pLo;
    if(prodNeg)
    {
        lo = 0ULL - lo;
        hi = 0ULL - hi - (lo != 0ULL ? 1ULL : 0ULL);
    }

    // Sign-extend z to 128-bit and add; |x * y + z| <= 2^126 + 2^63 < 2^127 - 1.
    const auto zLo = static_cast<uint64_t>(z);
    const uint64_t zHi = (z < 0) ? ~0ULL : 0ULL;
    const uint64_t sumLo = lo + zLo;
    const uint64_t carry = (sumLo < lo) ? 1ULL : 0ULL;
    const uint64_t sumHi = hi + zHi + carry;

    const bool sumNeg = (sumHi >> 63) != 0ULL;
    if(!sumNeg)
    {
        if(sumHi == 0ULL && (sumLo >> 63) == 0ULL)
        {
            return static_cast<int64_t>(sumLo);
        }
        return std::numeric_limits<int64_t>::max();
    }

    if(sumHi == ~0ULL && (sumLo >> 63) == 1ULL)
    {
        return static_cast<int64_t>(sumLo);
    }
    return std::numeric_limits<int64_t>::min();
}

} // namespace detail

// ============================================================================
// Forwarding functions for 64-bit signed integers (int64_t / long long)
// ============================================================================
// All overloads are SFINAE-constrained to signed 64-bit integral arguments
// (covering both long and long long on LP64) so mixed floating-point/integer
// calls (e.g. pow(2.0, -23)) resolve unambiguously to the floating-point overloads.
// ============================================================================

// Basic math functions

/// Introduced in hipdnn_data_sdk 0.3.0.
/// Returns the absolute value of x.
/// @note abs(INT64_MIN) returns INT64_MIN (the input unchanged), since its magnitude
/// (2^63) cannot be represented in int64_t. The negation is computed in unsigned
/// arithmetic, so no signed overflow occurs.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT64_V<T>, int> = 0>
inline int64_t abs(T x)
{
    const auto val = static_cast<int64_t>(x);
    if(val >= 0)
    {
        return val;
    }
    return static_cast<int64_t>(0ULL - static_cast<uint64_t>(val));
}

/// Introduced in hipdnn_data_sdk 0.3.0.
/// Returns the absolute value of x, delegating to abs(x).
/// @note fabs(INT64_MIN) returns INT64_MIN, matching abs() without signed overflow.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT64_V<T>, int> = 0>
inline int64_t fabs(T x)
{
    return abs(static_cast<int64_t>(x));
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT64_V<T>, int> = 0>
inline bool isnan([[maybe_unused]] T x)
{
    return false;
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT64_V<T>, int> = 0>
inline bool isinf([[maybe_unused]] T x)
{
    return false;
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT64_V<T>, int> = 0>
inline bool signbit(T x)
{
    return static_cast<int64_t>(x) < 0;
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT64_V<T>, int> = 0>
inline bool isfinite([[maybe_unused]] T x)
{
    return true;
}

/// Introduced in hipdnn_data_sdk 0.3.0.
/// Returns a value with the magnitude of x and the sign of y.
/// @note Because |INT64_MIN| (2^63) cannot be represented as a positive int64_t,
/// copysign(INT64_MIN, y >= 0) saturates to INT64_MAX, while copysign(INT64_MIN, y < 0)
/// returns INT64_MIN without signed overflow.
template <typename T,
          typename U,
          std::enable_if_t<detail::IS_SIGNED_INT64_V<T> && detail::IS_SIGNED_INT64_V<U>, int> = 0>
inline int64_t copysign(T x, U y)
{
    const auto xVal = static_cast<int64_t>(x);
    const auto yVal = static_cast<int64_t>(y);
    const uint64_t mag
        = xVal < 0 ? (0ULL - static_cast<uint64_t>(xVal)) : static_cast<uint64_t>(xVal);
    if(yVal < 0)
    {
        return static_cast<int64_t>(0ULL - mag);
    }
    constexpr auto K_MAX_MAG = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    return mag > K_MAX_MAG ? std::numeric_limits<int64_t>::max() : static_cast<int64_t>(mag);
}

// Min/max functions

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T,
          typename U,
          std::enable_if_t<detail::IS_SIGNED_INT64_V<T> && detail::IS_SIGNED_INT64_V<U>, int> = 0>
inline int64_t max(T a, U b)
{
    return std::max(static_cast<int64_t>(a), static_cast<int64_t>(b));
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T,
          typename U,
          std::enable_if_t<detail::IS_SIGNED_INT64_V<T> && detail::IS_SIGNED_INT64_V<U>, int> = 0>
inline int64_t min(T a, U b)
{
    return std::min(static_cast<int64_t>(a), static_cast<int64_t>(b));
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T,
          typename U,
          std::enable_if_t<detail::IS_SIGNED_INT64_V<T> && detail::IS_SIGNED_INT64_V<U>, int> = 0>
inline int64_t fmax(T a, U b)
{
    return std::max(static_cast<int64_t>(a), static_cast<int64_t>(b));
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T,
          typename U,
          std::enable_if_t<detail::IS_SIGNED_INT64_V<T> && detail::IS_SIGNED_INT64_V<U>, int> = 0>
inline int64_t fmin(T a, U b)
{
    return std::min(static_cast<int64_t>(a), static_cast<int64_t>(b));
}

// Rounding functions

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT64_V<T>, int> = 0>
inline int64_t floor(T x)
{
    return static_cast<int64_t>(x);
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT64_V<T>, int> = 0>
inline int64_t ceil(T x)
{
    return static_cast<int64_t>(x);
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT64_V<T>, int> = 0>
inline int64_t round(T x)
{
    return static_cast<int64_t>(x);
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT64_V<T>, int> = 0>
inline int64_t trunc(T x)
{
    return static_cast<int64_t>(x);
}

// Exponential and logarithmic functions

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT64_V<T>, int> = 0>
inline int64_t exp(T x)
{
    return detail::saturatingDoubleToInt64(std::exp(static_cast<double>(x)));
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT64_V<T>, int> = 0>
inline int64_t exp2(T x)
{
    return detail::saturatingDoubleToInt64(std::exp2(static_cast<double>(x)));
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT64_V<T>, int> = 0>
inline int64_t log(T x)
{
    const auto val = static_cast<int64_t>(x);
    if(val < 0)
    {
        return 0;
    }
    if(val == 0)
    {
        return std::numeric_limits<int64_t>::min();
    }
    return detail::saturatingDoubleToInt64(std::log(static_cast<double>(val)));
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT64_V<T>, int> = 0>
inline int64_t log2(T x)
{
    const auto val = static_cast<int64_t>(x);
    if(val < 0)
    {
        return 0;
    }
    if(val == 0)
    {
        return std::numeric_limits<int64_t>::min();
    }
    return detail::saturatingDoubleToInt64(std::log2(static_cast<double>(val)));
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT64_V<T>, int> = 0>
inline int64_t log10(T x)
{
    const auto val = static_cast<int64_t>(x);
    if(val < 0)
    {
        return 0;
    }
    if(val == 0)
    {
        return std::numeric_limits<int64_t>::min();
    }
    return detail::saturatingDoubleToInt64(std::log10(static_cast<double>(val)));
}

// Power functions

/// Introduced in hipdnn_data_sdk 0.3.0.
/// Returns the integer square root of x, truncated toward zero.
/// @note A negative x has no real square root and int64_t has no NaN, so sqrt(x < 0)
/// returns 0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT64_V<T>, int> = 0>
inline int64_t sqrt(T x)
{
    const auto val = static_cast<int64_t>(x);
    if(val <= 0)
    {
        return 0;
    }
    const auto ux = static_cast<uint64_t>(val);
    auto r = static_cast<uint64_t>(std::sqrt(static_cast<double>(val)));
    while(r > 0 && r > ux / r)
    {
        --r;
    }
    while((r + 1) <= ux / (r + 1))
    {
        ++r;
    }
    return static_cast<int64_t>(r);
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT64_V<T>, int> = 0>
inline int64_t rsqrt(T x)
{
    const auto val = static_cast<int64_t>(x);
    if(val < 0)
    {
        return 0;
    }
    if(val == 0)
    {
        return std::numeric_limits<int64_t>::max();
    }
    return detail::saturatingDoubleToInt64(1.0 / std::sqrt(static_cast<double>(val)));
}

/// Introduced in hipdnn_data_sdk 0.3.0.
/// Exact integer exponentiation by squaring, saturating to [INT64_MIN, INT64_MAX].
template <typename T,
          typename U,
          std::enable_if_t<detail::IS_SIGNED_INT64_V<T> && detail::IS_SIGNED_INT64_V<U>, int> = 0>
inline int64_t pow(T x, U y)
{
    const auto xVal = static_cast<int64_t>(x);
    const auto yVal = static_cast<int64_t>(y);
    if(yVal == 0)
    {
        return 1;
    }
    constexpr int64_t K_MIN = std::numeric_limits<int64_t>::min();
    constexpr int64_t K_MAX = std::numeric_limits<int64_t>::max();
    if(yVal < 0)
    {
        if(xVal == 0)
        {
            return K_MAX;
        }
        if(xVal == 1)
        {
            return 1;
        }
        if(xVal == -1)
        {
            return (yVal % 2 == 0) ? 1 : -1;
        }
        return 0;
    }
    if(xVal == 0)
    {
        return 0;
    }
    if(xVal == 1)
    {
        return 1;
    }
    if(xVal == -1)
    {
        return (yVal % 2 == 0) ? 1 : -1;
    }

    const bool neg = (xVal < 0) && ((static_cast<uint64_t>(yVal) & 1ULL) != 0ULL);
    const uint64_t limit
        = neg ? (static_cast<uint64_t>(K_MAX) + 1ULL) : static_cast<uint64_t>(K_MAX);
    uint64_t base = (xVal < 0) ? (0ULL - static_cast<uint64_t>(xVal)) : static_cast<uint64_t>(xVal);
    auto exp = static_cast<uint64_t>(yVal);
    uint64_t acc = 1;

    while(exp > 0)
    {
        if((exp & 1ULL) != 0ULL)
        {
            if(acc > limit / base)
            {
                return neg ? K_MIN : K_MAX;
            }
            acc *= base;
        }
        exp >>= 1;
        if(exp > 0)
        {
            if(base > limit / base)
            {
                return neg ? K_MIN : K_MAX;
            }
            base *= base;
        }
    }

    if(neg)
    {
        return static_cast<int64_t>(0ULL - acc);
    }
    return static_cast<int64_t>(acc);
}

// Trigonometric functions

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT64_V<T>, int> = 0>
inline int64_t sin(T x)
{
    return detail::saturatingDoubleToInt64(std::sin(static_cast<double>(x)));
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT64_V<T>, int> = 0>
inline int64_t cos(T x)
{
    return detail::saturatingDoubleToInt64(std::cos(static_cast<double>(x)));
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT64_V<T>, int> = 0>
inline int64_t tan(T x)
{
    return detail::saturatingDoubleToInt64(std::tan(static_cast<double>(x)));
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT64_V<T>, int> = 0>
inline int64_t asin(T x)
{
    const auto val = static_cast<int64_t>(x);
    if(val < -1 || val > 1)
    {
        return 0;
    }
    return detail::saturatingDoubleToInt64(std::asin(static_cast<double>(val)));
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT64_V<T>, int> = 0>
inline int64_t acos(T x)
{
    const auto val = static_cast<int64_t>(x);
    if(val < -1 || val > 1)
    {
        return 0;
    }
    return detail::saturatingDoubleToInt64(std::acos(static_cast<double>(val)));
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT64_V<T>, int> = 0>
inline int64_t atan(T x)
{
    return detail::saturatingDoubleToInt64(std::atan(static_cast<double>(x)));
}

// Hyperbolic functions

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT64_V<T>, int> = 0>
inline int64_t sinh(T x)
{
    return detail::saturatingDoubleToInt64(std::sinh(static_cast<double>(x)));
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT64_V<T>, int> = 0>
inline int64_t cosh(T x)
{
    return detail::saturatingDoubleToInt64(std::cosh(static_cast<double>(x)));
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT64_V<T>, int> = 0>
inline int64_t tanh(T x)
{
    return detail::saturatingDoubleToInt64(std::tanh(static_cast<double>(x)));
}

// Error function

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT64_V<T>, int> = 0>
inline int64_t erf(T x)
{
    return detail::saturatingDoubleToInt64(std::erf(static_cast<double>(x)));
}

// Floating-point manipulation

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T,
          typename U,
          std::enable_if_t<detail::IS_SIGNED_INT64_V<T> && detail::IS_SIGNED_INT64_V<U>, int> = 0>
inline int64_t fmod(T x, U y)
{
    const auto xVal = static_cast<int64_t>(x);
    const auto yVal = static_cast<int64_t>(y);
    if(yVal == 0)
    {
        return 0;
    }
    if(xVal == std::numeric_limits<int64_t>::min() && yVal == -1)
    {
        return 0;
    }
    return xVal % yVal;
}

// Fused multiply-add

/// Introduced in hipdnn_data_sdk 0.3.0.
/// Exact integer multiply-add (x * y + z), saturating to [INT64_MIN, INT64_MAX].
template <typename T,
          typename U,
          typename V,
          std::enable_if_t<detail::IS_SIGNED_INT64_V<T> && detail::IS_SIGNED_INT64_V<U>
                               && detail::IS_SIGNED_INT64_V<V>,
                           int>
          = 0>
inline int64_t fma(T x, U y, V z)
{
    return detail::saturatingFmaInt64(
        static_cast<int64_t>(x), static_cast<int64_t>(y), static_cast<int64_t>(z));
}

} // namespace hipdnn_data_sdk::types
