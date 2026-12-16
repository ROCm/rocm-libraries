// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

/**
 * @file Int32.hpp
 * @brief Forwarding functions for int32_t type to enable uniform unqualified calls.
 *
 * This header provides forwarding functions that delegate to std:: implementations
 * for int32_t type. This enables code using `using namespace hipdnn_data_sdk::types`
 * to work uniformly with int32_t and other types.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace hipdnn_data_sdk::types
{

// ============================================================================
// Forwarding functions for int32_t
// ============================================================================

// Basic math functions
/// Returns the absolute value of x.
/// @note abs(INT32_MIN) returns INT32_MIN (the input unchanged), since its magnitude
/// (2^31) cannot be represented in int32_t. The negation is computed in unsigned
/// arithmetic, so no signed overflow occurs.
inline int32_t abs(int32_t x)
{
    if(x >= 0)
    {
        return x;
    }
    return static_cast<int32_t>(0u - static_cast<uint32_t>(x));
}
inline int32_t fabs(int32_t x)
{
    return std::abs(x);
}
inline bool isnan([[maybe_unused]] int32_t x)
{
    return false;
}
inline bool isinf([[maybe_unused]] int32_t x)
{
    return false;
}
inline bool signbit(int32_t x)
{
    return std::signbit(x);
}
inline bool isfinite([[maybe_unused]] int32_t x)
{
    return true;
}
inline int32_t copysign(int32_t x, int32_t y)
{
    return std::signbit(y) ? -std::abs(x) : std::abs(x);
}

// Min/max functions
inline int32_t max(int32_t a, int32_t b)
{
    return std::max(a, b);
}
inline int32_t min(int32_t a, int32_t b)
{
    return std::min(a, b);
}
inline int32_t fmax(int32_t a, int32_t b)
{
    return std::max(a, b);
}
inline int32_t fmin(int32_t a, int32_t b)
{
    return std::min(a, b);
}

// Rounding functions
inline int32_t floor(int32_t x)
{
    return x;
}
inline int32_t ceil(int32_t x)
{
    return x;
}
inline int32_t round(int32_t x)
{
    return x;
}
inline int32_t trunc(int32_t x)
{
    return x;
}

// Exponential and logarithmic functions
inline int32_t exp(int32_t x)
{
    return static_cast<int32_t>(std::exp(x));
}
inline int32_t exp2(int32_t x)
{
    return static_cast<int32_t>(std::exp2(x));
}
inline int32_t log(int32_t x)
{
    return static_cast<int32_t>(std::log(x));
}
inline int32_t log2(int32_t x)
{
    return static_cast<int32_t>(std::log2(x));
}
inline int32_t log10(int32_t x)
{
    return static_cast<int32_t>(std::log10(x));
}

// Power functions
/// Returns the integer square root of x, truncated toward zero.
/// @note A negative x has no real square root and int32_t has no NaN, so sqrt(x < 0)
/// returns 0.
inline int32_t sqrt(int32_t x)
{
    if(x < 0)
    {
        return 0;
    }
    return static_cast<int32_t>(std::sqrt(x));
}
inline int32_t rsqrt(int32_t x)
{
    return static_cast<int32_t>(1.0 / std::sqrt(x));
}
inline int32_t pow(int32_t x, int32_t y)
{
    return static_cast<int32_t>(std::pow(x, y));
}

// Trigonometric functions
inline int32_t sin(int32_t x)
{
    return static_cast<int32_t>(std::sin(x));
}
inline int32_t cos(int32_t x)
{
    return static_cast<int32_t>(std::cos(x));
}
inline int32_t tan(int32_t x)
{
    return static_cast<int32_t>(std::tan(x));
}
inline int32_t asin(int32_t x)
{
    return static_cast<int32_t>(std::asin(x));
}
inline int32_t acos(int32_t x)
{
    return static_cast<int32_t>(std::acos(x));
}
inline int32_t atan(int32_t x)
{
    return static_cast<int32_t>(std::atan(x));
}

// Hyperbolic functions
inline int32_t sinh(int32_t x)
{
    return static_cast<int32_t>(std::sinh(x));
}
inline int32_t cosh(int32_t x)
{
    return static_cast<int32_t>(std::cosh(x));
}
inline int32_t tanh(int32_t x)
{
    return static_cast<int32_t>(std::tanh(x));
}

// Error function
inline int32_t erf(int32_t x)
{
    return static_cast<int32_t>(std::erf(x));
}

// Floating-point manipulation
inline int32_t fmod(int32_t x, int32_t y)
{
    return static_cast<int32_t>(std::fmod(x, y));
}

// Fused multiply-add
inline int32_t fma(int32_t x, int32_t y, int32_t z)
{
    return x * y + z;
}

} // namespace hipdnn_data_sdk::types
