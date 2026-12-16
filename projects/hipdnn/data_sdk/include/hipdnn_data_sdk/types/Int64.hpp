// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

/**
 * @file Int64.hpp
 * @brief Forwarding functions for int64_t type to enable uniform unqualified calls.
 *
 * This header provides forwarding functions that delegate to std:: implementations
 * for int64_t type. This enables code using `using namespace hipdnn_data_sdk::types`
 * to work uniformly with int64_t and other types.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace hipdnn_data_sdk::types
{

// ============================================================================
// Forwarding functions for int64_t
// ============================================================================

// Basic math functions
/// Returns the absolute value of x.
/// @note abs(INT64_MIN) returns INT64_MIN (the input unchanged), since its magnitude
/// (2^63) cannot be represented in int64_t. The negation is computed in unsigned
/// arithmetic, so no signed overflow occurs.
inline int64_t abs(int64_t x)
{
    if(x >= 0)
    {
        return x;
    }
    return static_cast<int64_t>(0llu - static_cast<uint64_t>(x));
}
inline int64_t fabs(int64_t x)
{
    return std::abs(x);
}
inline bool isnan([[maybe_unused]] int64_t x)
{
    return false;
}
inline bool isinf([[maybe_unused]] int64_t x)
{
    return false;
}
inline bool signbit(int64_t x)
{
    return std::signbit(x);
}
inline bool isfinite([[maybe_unused]] int64_t x)
{
    return true;
}
inline int64_t copysign(int64_t x, int64_t y)
{
    return std::signbit(y) ? -std::abs(x) : std::abs(x);
}

// Min/max functions
inline int64_t max(int64_t a, int64_t b)
{
    return std::max(a, b);
}
inline int64_t min(int64_t a, int64_t b)
{
    return std::min(a, b);
}
inline int64_t fmax(int64_t a, int64_t b)
{
    return std::max(a, b);
}
inline int64_t fmin(int64_t a, int64_t b)
{
    return std::min(a, b);
}

// Rounding functions
inline int64_t floor(int64_t x)
{
    return x;
}
inline int64_t ceil(int64_t x)
{
    return x;
}
inline int64_t round(int64_t x)
{
    return x;
}
inline int64_t trunc(int64_t x)
{
    return x;
}

// Exponential and logarithmic functions
inline int64_t exp(int64_t x)
{
    return static_cast<int64_t>(std::exp(x));
}
inline int64_t exp2(int64_t x)
{
    return static_cast<int64_t>(std::exp2(x));
}
inline int64_t log(int64_t x)
{
    return static_cast<int64_t>(std::log(x));
}
inline int64_t log2(int64_t x)
{
    return static_cast<int64_t>(std::log2(x));
}
inline int64_t log10(int64_t x)
{
    return static_cast<int64_t>(std::log10(x));
}

// Power functions
/// Returns the integer square root of x, truncated toward zero.
/// @note A negative x has no real square root and int32_t has no NaN, so sqrt(x < 0)
/// returns 0.
inline int64_t sqrt(int64_t x)
{
    if(x < 0)
    {
        return 0;
    }
    return static_cast<int64_t>(std::sqrt(x));
}
inline int64_t rsqrt(int64_t x)
{
    return static_cast<int64_t>(1.0 / std::sqrt(x));
}
inline int64_t pow(int64_t x, int64_t y)
{
    return static_cast<int64_t>(std::pow(x, y));
}

// Trigonometric functions
inline int64_t sin(int64_t x)
{
    return static_cast<int64_t>(std::sin(x));
}
inline int64_t cos(int64_t x)
{
    return static_cast<int64_t>(std::cos(x));
}
inline int64_t tan(int64_t x)
{
    return static_cast<int64_t>(std::tan(x));
}
inline int64_t asin(int64_t x)
{
    return static_cast<int64_t>(std::asin(x));
}
inline int64_t acos(int64_t x)
{
    return static_cast<int64_t>(std::acos(x));
}
inline int64_t atan(int64_t x)
{
    return static_cast<int64_t>(std::atan(x));
}

// Hyperbolic functions
inline int64_t sinh(int64_t x)
{
    return static_cast<int64_t>(std::sinh(x));
}
inline int64_t cosh(int64_t x)
{
    return static_cast<int64_t>(std::cosh(x));
}
inline int64_t tanh(int64_t x)
{
    return static_cast<int64_t>(std::tanh(x));
}

// Error function
inline int64_t erf(int64_t x)
{
    return static_cast<int64_t>(std::erf(x));
}

// Floating-point manipulation
inline int64_t fmod(int64_t x, int64_t y)
{
    return static_cast<int64_t>(std::fmod(x, y));
}

// Fused multiply-add
inline int64_t fma(int64_t x, int64_t y, int64_t z)
{
    return x * y + z;
}

} // namespace hipdnn_data_sdk::types
