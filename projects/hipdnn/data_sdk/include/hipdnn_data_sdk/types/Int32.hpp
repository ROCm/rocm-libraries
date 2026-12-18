// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

/**
 * @file Int32.hpp
 * @brief Forwarding functions for int32_t type to enable uniform unqualified calls.
 *
 * This header provides forwarding functions that delegate to std:: implementations
 * or exact/saturating integer implementations for int32_t type. This enables code using
 * `using namespace hipdnn_data_sdk::types` to work uniformly with int32_t and other types.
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
inline constexpr bool IS_SIGNED_INT32_V
    = std::is_integral_v<T> && std::is_signed_v<T> && sizeof(T) == sizeof(int32_t);

inline int32_t saturatingDoubleToInt32(double val)
{
    if(std::isnan(val))
    {
        return 0;
    }
    if(val >= 2147483647.0)
    {
        return std::numeric_limits<int32_t>::max();
    }
    if(val <= -2147483648.0)
    {
        return std::numeric_limits<int32_t>::min();
    }
    return static_cast<int32_t>(val);
}

} // namespace detail

// ============================================================================
// Forwarding functions for 32-bit signed integers (int32_t)
// ============================================================================
// All overloads are SFINAE-constrained to signed 32-bit integral arguments
// so mixed floating-point/integer calls (e.g. pow(2.0, -23)) resolve
// unambiguously to the floating-point overloads.
// ============================================================================

// Basic math functions

/// Returns the absolute value of x.
/// @note abs(INT32_MIN) returns INT32_MIN (the input unchanged), since its magnitude
/// (2^31) cannot be represented in int32_t. The negation is computed in unsigned
/// arithmetic, so no signed overflow occurs.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT32_V<T>, int> = 0>
inline int32_t abs(T x)
{
    const auto val = static_cast<int32_t>(x);
    if(val >= 0)
    {
        return val;
    }
    return static_cast<int32_t>(0u - static_cast<uint32_t>(val));
}

/// Introduced in hipdnn_data_sdk 0.3.0.
/// Returns the absolute value of x, delegating to abs(x).
/// @note fabs(INT32_MIN) returns INT32_MIN, matching abs() without signed overflow.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT32_V<T>, int> = 0>
inline int32_t fabs(T x)
{
    return abs(static_cast<int32_t>(x));
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT32_V<T>, int> = 0>
inline bool isnan([[maybe_unused]] T x)
{
    return false;
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT32_V<T>, int> = 0>
inline bool isinf([[maybe_unused]] T x)
{
    return false;
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT32_V<T>, int> = 0>
inline bool signbit(T x)
{
    return static_cast<int32_t>(x) < 0;
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT32_V<T>, int> = 0>
inline bool isfinite([[maybe_unused]] T x)
{
    return true;
}

/// Introduced in hipdnn_data_sdk 0.3.0.
/// Returns a value with the magnitude of x and the sign of y.
/// @note Because |INT32_MIN| (2^31) cannot be represented as a positive int32_t,
/// copysign(INT32_MIN, y >= 0) saturates to INT32_MAX, while copysign(INT32_MIN, y < 0)
/// returns INT32_MIN without signed overflow.
template <typename T,
          typename U,
          std::enable_if_t<detail::IS_SIGNED_INT32_V<T> && detail::IS_SIGNED_INT32_V<U>, int> = 0>
inline int32_t copysign(T x, U y)
{
    const auto xVal = static_cast<int32_t>(x);
    const auto yVal = static_cast<int32_t>(y);
    const uint32_t mag
        = xVal < 0 ? (0u - static_cast<uint32_t>(xVal)) : static_cast<uint32_t>(xVal);
    if(yVal < 0)
    {
        return static_cast<int32_t>(0u - mag);
    }
    constexpr auto K_MAX_MAG = static_cast<uint32_t>(std::numeric_limits<int32_t>::max());
    return mag > K_MAX_MAG ? std::numeric_limits<int32_t>::max() : static_cast<int32_t>(mag);
}

// Min/max functions
template <typename T,
          typename U,
          std::enable_if_t<detail::IS_SIGNED_INT32_V<T> && detail::IS_SIGNED_INT32_V<U>, int> = 0>
inline int32_t max(T a, U b)
{
    return std::max(static_cast<int32_t>(a), static_cast<int32_t>(b));
}

template <typename T,
          typename U,
          std::enable_if_t<detail::IS_SIGNED_INT32_V<T> && detail::IS_SIGNED_INT32_V<U>, int> = 0>
inline int32_t min(T a, U b)
{
    return std::min(static_cast<int32_t>(a), static_cast<int32_t>(b));
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T,
          typename U,
          std::enable_if_t<detail::IS_SIGNED_INT32_V<T> && detail::IS_SIGNED_INT32_V<U>, int> = 0>
inline int32_t fmax(T a, U b)
{
    return std::max(static_cast<int32_t>(a), static_cast<int32_t>(b));
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T,
          typename U,
          std::enable_if_t<detail::IS_SIGNED_INT32_V<T> && detail::IS_SIGNED_INT32_V<U>, int> = 0>
inline int32_t fmin(T a, U b)
{
    return std::min(static_cast<int32_t>(a), static_cast<int32_t>(b));
}

// Rounding functions

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT32_V<T>, int> = 0>
inline int32_t floor(T x)
{
    return static_cast<int32_t>(x);
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT32_V<T>, int> = 0>
inline int32_t ceil(T x)
{
    return static_cast<int32_t>(x);
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT32_V<T>, int> = 0>
inline int32_t round(T x)
{
    return static_cast<int32_t>(x);
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT32_V<T>, int> = 0>
inline int32_t trunc(T x)
{
    return static_cast<int32_t>(x);
}

// Exponential and logarithmic functions

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT32_V<T>, int> = 0>
inline int32_t exp(T x)
{
    return detail::saturatingDoubleToInt32(std::exp(static_cast<double>(x)));
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT32_V<T>, int> = 0>
inline int32_t exp2(T x)
{
    return detail::saturatingDoubleToInt32(std::exp2(static_cast<double>(x)));
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT32_V<T>, int> = 0>
inline int32_t log(T x)
{
    const auto val = static_cast<int32_t>(x);
    if(val < 0)
    {
        return 0;
    }
    if(val == 0)
    {
        return std::numeric_limits<int32_t>::min();
    }
    return detail::saturatingDoubleToInt32(std::log(static_cast<double>(val)));
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT32_V<T>, int> = 0>
inline int32_t log2(T x)
{
    const auto val = static_cast<int32_t>(x);
    if(val < 0)
    {
        return 0;
    }
    if(val == 0)
    {
        return std::numeric_limits<int32_t>::min();
    }
    return detail::saturatingDoubleToInt32(std::log2(static_cast<double>(val)));
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT32_V<T>, int> = 0>
inline int32_t log10(T x)
{
    const auto val = static_cast<int32_t>(x);
    if(val < 0)
    {
        return 0;
    }
    if(val == 0)
    {
        return std::numeric_limits<int32_t>::min();
    }
    return detail::saturatingDoubleToInt32(std::log10(static_cast<double>(val)));
}

// Power functions

/// Returns the integer square root of x, truncated toward zero.
/// @note A negative x has no real square root and int32_t has no NaN, so sqrt(x < 0)
/// returns 0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT32_V<T>, int> = 0>
inline int32_t sqrt(T x)
{
    const auto val = static_cast<int32_t>(x);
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
    return static_cast<int32_t>(r);
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT32_V<T>, int> = 0>
inline int32_t rsqrt(T x)
{
    const auto val = static_cast<int32_t>(x);
    if(val < 0)
    {
        return 0;
    }
    if(val == 0)
    {
        return std::numeric_limits<int32_t>::max();
    }
    return detail::saturatingDoubleToInt32(1.0 / std::sqrt(static_cast<double>(val)));
}

/// Introduced in hipdnn_data_sdk 0.3.0.
/// Exact integer exponentiation by squaring, saturating to [INT32_MIN, INT32_MAX].
template <typename T,
          typename U,
          std::enable_if_t<detail::IS_SIGNED_INT32_V<T> && detail::IS_SIGNED_INT32_V<U>, int> = 0>
inline int32_t pow(T x, U y)
{
    const auto xVal = static_cast<int32_t>(x);
    const auto yVal = static_cast<int32_t>(y);
    if(yVal == 0)
    {
        return 1;
    }
    constexpr int32_t K_MIN = std::numeric_limits<int32_t>::min();
    constexpr int32_t K_MAX = std::numeric_limits<int32_t>::max();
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

    const bool neg = (xVal < 0) && ((static_cast<uint32_t>(yVal) & 1u) != 0u);
    const uint64_t limit
        = neg ? (static_cast<uint64_t>(K_MAX) + 1ULL) : static_cast<uint64_t>(K_MAX);
    uint64_t base = (xVal < 0) ? static_cast<uint64_t>(0u - static_cast<uint32_t>(xVal))
                               : static_cast<uint64_t>(xVal);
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
        return static_cast<int32_t>(0u - static_cast<uint32_t>(acc));
    }
    return static_cast<int32_t>(acc);
}

// Trigonometric functions

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT32_V<T>, int> = 0>
inline int32_t sin(T x)
{
    return detail::saturatingDoubleToInt32(std::sin(static_cast<double>(x)));
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT32_V<T>, int> = 0>
inline int32_t cos(T x)
{
    return detail::saturatingDoubleToInt32(std::cos(static_cast<double>(x)));
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT32_V<T>, int> = 0>
inline int32_t tan(T x)
{
    return detail::saturatingDoubleToInt32(std::tan(static_cast<double>(x)));
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT32_V<T>, int> = 0>
inline int32_t asin(T x)
{
    const auto val = static_cast<int32_t>(x);
    if(val < -1 || val > 1)
    {
        return 0;
    }
    return detail::saturatingDoubleToInt32(std::asin(static_cast<double>(val)));
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT32_V<T>, int> = 0>
inline int32_t acos(T x)
{
    const auto val = static_cast<int32_t>(x);
    if(val < -1 || val > 1)
    {
        return 0;
    }
    return detail::saturatingDoubleToInt32(std::acos(static_cast<double>(val)));
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT32_V<T>, int> = 0>
inline int32_t atan(T x)
{
    return detail::saturatingDoubleToInt32(std::atan(static_cast<double>(x)));
}

// Hyperbolic functions

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT32_V<T>, int> = 0>
inline int32_t sinh(T x)
{
    return detail::saturatingDoubleToInt32(std::sinh(static_cast<double>(x)));
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT32_V<T>, int> = 0>
inline int32_t cosh(T x)
{
    return detail::saturatingDoubleToInt32(std::cosh(static_cast<double>(x)));
}

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT32_V<T>, int> = 0>
inline int32_t tanh(T x)
{
    return detail::saturatingDoubleToInt32(std::tanh(static_cast<double>(x)));
}

// Error function

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T, std::enable_if_t<detail::IS_SIGNED_INT32_V<T>, int> = 0>
inline int32_t erf(T x)
{
    return detail::saturatingDoubleToInt32(std::erf(static_cast<double>(x)));
}

// Floating-point manipulation

/// Introduced in hipdnn_data_sdk 0.3.0.
template <typename T,
          typename U,
          std::enable_if_t<detail::IS_SIGNED_INT32_V<T> && detail::IS_SIGNED_INT32_V<U>, int> = 0>
inline int32_t fmod(T x, U y)
{
    const auto xVal = static_cast<int32_t>(x);
    const auto yVal = static_cast<int32_t>(y);
    if(yVal == 0)
    {
        return 0;
    }
    if(xVal == std::numeric_limits<int32_t>::min() && yVal == -1)
    {
        return 0;
    }
    return xVal % yVal;
}

// Fused multiply-add

/// Introduced in hipdnn_data_sdk 0.3.0.
/// Exact integer multiply-add (x * y + z), saturating to [INT32_MIN, INT32_MAX].
template <typename T,
          typename U,
          typename V,
          std::enable_if_t<detail::IS_SIGNED_INT32_V<T> && detail::IS_SIGNED_INT32_V<U>
                               && detail::IS_SIGNED_INT32_V<V>,
                           int>
          = 0>
inline int32_t fma(T x, U y, V z)
{
    const int64_t prod
        = static_cast<int64_t>(x) * static_cast<int64_t>(y) + static_cast<int64_t>(z);
    constexpr auto K_MIN = static_cast<int64_t>(std::numeric_limits<int32_t>::min());
    constexpr auto K_MAX = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    if(prod >= K_MAX)
    {
        return std::numeric_limits<int32_t>::max();
    }
    if(prod <= K_MIN)
    {
        return std::numeric_limits<int32_t>::min();
    }
    return static_cast<int32_t>(prod);
}

} // namespace hipdnn_data_sdk::types
