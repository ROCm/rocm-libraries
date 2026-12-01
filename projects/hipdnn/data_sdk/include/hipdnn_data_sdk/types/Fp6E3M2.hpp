// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <ostream>
#include <type_traits>

namespace hipdnn_data_sdk::types
{

// NOLINTBEGIN(readability-identifier-naming) - lowercase to match type definitions
enum class Bfloat16RoundingMode;
template <Bfloat16RoundingMode>
struct bfloat16_t;
struct half;
// NOLINTEND(readability-identifier-naming)

namespace detail
{

/// Sign bit mask (bit 5)
constexpr uint8_t FP6_E3M2_SIGN_MASK = 0x20;

/// Exponent field mask (bits 2-4)
constexpr uint8_t FP6_E3M2_EXP_MASK = 0x1C;

/// Mantissa field mask (bits 0-1)
constexpr uint8_t FP6_E3M2_MANT_MASK = 0x03;

/// Absolute value mask (bits 0-4)
constexpr uint8_t FP6_E3M2_ABS_MASK = 0x1F;

/// Exponent bias for E3M2
constexpr int FP6_E3M2_EXP_BIAS = 3;

/// Number of exponent bits
constexpr int FP6_E3M2_EXP_BITS = 3;

/// Number of mantissa bits
constexpr int FP6_E3M2_MANT_BITS = 2;

/// Positive zero
constexpr uint8_t FP6_E3M2_POS_ZERO = 0x00;

/// Negative zero
constexpr uint8_t FP6_E3M2_NEG_ZERO = 0x20;

/// Minimum positive subnormal: 0.0625
constexpr uint8_t FP6_E3M2_DENORM_MIN = 0x01;

/// Minimum positive normal: 0.25
constexpr uint8_t FP6_E3M2_MIN_NORMAL = 0x04;

/// Maximum positive value: 28.0
constexpr uint8_t FP6_E3M2_MAX = 0x1F;

/// Maximum negative value (lowest): -28.0
constexpr uint8_t FP6_E3M2_LOWEST = 0x3F;

/// Epsilon: smallest difference at 1.0 = 0.25
constexpr uint8_t FP6_E3M2_EPSILON = 0x04;

/// Round error (0.5) - maximum rounding error
constexpr uint8_t FP6_E3M2_ROUND_ERROR = 0x08;

/// Rounding threshold for round-to-nearest-even (midpoint of 21-bit remainder)
constexpr uint32_t FP6_E3M2_ROUND_THRESHOLD = 0x100000;

// NOLINTNEXTLINE(readability-identifier-naming)
inline uint8_t float_to_fp6_e3m2_bits(float f) noexcept
{
    if(std::isnan(f))
    {
        // Per OCP MX Specification v1.0, conversion from NaN is implementation-defined.
        // This implementation returns zero.
        return FP6_E3M2_POS_ZERO;
    }

    if(std::isinf(f))
    {
        return std::signbit(f) ? FP6_E3M2_LOWEST : FP6_E3M2_MAX;
    }

    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(float));

    const uint32_t sign = (bits >> 26) & FP6_E3M2_SIGN_MASK;
    const uint32_t fp32Exp = (bits >> 23) & 0xFF;
    int32_t exp = static_cast<int32_t>(fp32Exp) - 127 + FP6_E3M2_EXP_BIAS;
    uint32_t mant = bits & 0x007FFFFF;

    if(exp > 7)
    {
        return static_cast<uint8_t>(sign | FP6_E3M2_ABS_MASK);
    }

    if(fp32Exp == 0 && mant == 0)
    {
        return static_cast<uint8_t>(sign);
    }

    if(exp <= 0)
    {
        mant |= 0x00800000;
        const auto shift = static_cast<uint32_t>(1 - exp + 21);
        if(shift > 24)
        {
            return static_cast<uint8_t>(sign);
        }

        const uint32_t halfPoint = 1u << (shift - 1);
        const uint32_t remainder = mant & ((1u << shift) - 1);
        mant >>= shift;

        if(remainder > halfPoint || (remainder == halfPoint && ((mant & 1) != 0)))
        {
            mant++;
            if(mant > FP6_E3M2_MANT_MASK)
            {
                return static_cast<uint8_t>(sign | FP6_E3M2_MIN_NORMAL);
            }
        }

        return static_cast<uint8_t>(sign | (mant & FP6_E3M2_MANT_MASK));
    }

    uint32_t fp6Mant = (mant >> 21) & FP6_E3M2_MANT_MASK;
    const uint32_t remainder = mant & 0x001FFFFF;

    if(remainder > FP6_E3M2_ROUND_THRESHOLD
       || (remainder == FP6_E3M2_ROUND_THRESHOLD && ((fp6Mant & 1) != 0)))
    {
        fp6Mant++;
        if(fp6Mant > 3)
        {
            fp6Mant = 0;
            exp++;
            if(exp > 7)
            {
                return static_cast<uint8_t>(sign | FP6_E3M2_ABS_MASK);
            }
        }
    }

    return static_cast<uint8_t>(sign | (static_cast<uint32_t>(exp) << 2) | fp6Mant);
}

// NOLINTNEXTLINE(readability-identifier-naming)
inline float fp6_e3m2_bits_to_float(uint8_t bits) noexcept
{
    // clang-format off
    static constexpr std::array<float, 64> TABLE = {
        0.0f,    0.0625f, 0.125f,  0.1875f,  // exp=0 (subnormal)
        0.25f,   0.3125f, 0.375f,  0.4375f,  // exp=1
        0.5f,    0.625f,  0.75f,   0.875f,   // exp=2
        1.0f,    1.25f,   1.5f,    1.75f,    // exp=3
        2.0f,    2.5f,    3.0f,    3.5f,     // exp=4
        4.0f,    5.0f,    6.0f,    7.0f,     // exp=5
        8.0f,    10.0f,   12.0f,   14.0f,    // exp=6
        16.0f,   20.0f,   24.0f,   28.0f,    // exp=7
        -0.0f,   -0.0625f, -0.125f, -0.1875f, // exp=0 (subnormal)
        -0.25f,  -0.3125f, -0.375f, -0.4375f, // exp=1
        -0.5f,   -0.625f,  -0.75f,  -0.875f,  // exp=2
        -1.0f,   -1.25f,   -1.5f,   -1.75f,   // exp=3
        -2.0f,   -2.5f,    -3.0f,   -3.5f,    // exp=4
        -4.0f,   -5.0f,    -6.0f,   -7.0f,    // exp=5
        -8.0f,   -10.0f,   -12.0f,  -14.0f,   // exp=6
        -16.0f,  -20.0f,   -24.0f,  -28.0f    // exp=7
    };
    // clang-format on
    return TABLE[bits & 0x3F];
}

} // namespace detail

/**
 * @brief Custom storage-only FP6 E3M2 type for hipDNN
 *
 * This type provides a portable FP6 E3M2 (1 sign, 3 exponent, 2 mantissa) implementation
 * that does not require the __HIPCC__ macro. Uses MX (Microscaling) scale format per
 * OCP Microscaling Formats (MX) Specification v1.0.
 *
 * This is a STORAGE-ONLY type intended for data representation and conversion,
 * not direct computation. Arithmetic operations and comparisons are
 * intentionally not provided. For computation, explicitly convert to float.
 *
 * E3M2 Format Properties:
 * - Binary layout: 1 sign bit (bit 5), 3 exponent bits (bits 2-4), 2 mantissa bits (bits 0-1)
 * - Exponent bias: 3
 * - No infinity representation
 * - No NaN representation
 * - Subnormals supported
 *
 * Range: -28.0 to +28.0
 * Rounding: roundTiesToEven (IEEE 754 default)
 * Overflow: Saturates to ±28.0 (maximum magnitude)
 * Underflow: Values with magnitude below 0.03125 round to zero
 */
// NOLINTNEXTLINE(readability-identifier-naming) - lowercase for consistency
struct fp6_e3m2
{
    /// Raw bit representation of the FP6 E3M2 value.
    uint8_t data;

    constexpr fp6_e3m2() noexcept
        : data(0)
    {
    }

    fp6_e3m2(const fp6_e3m2&) = default;
    fp6_e3m2(fp6_e3m2&&) noexcept = default;
    fp6_e3m2& operator=(const fp6_e3m2&) = default;
    fp6_e3m2& operator=(fp6_e3m2&&) noexcept = default;

    explicit fp6_e3m2(float f) noexcept
        : data(detail::float_to_fp6_e3m2_bits(f))
    {
    }

    explicit fp6_e3m2(double d) noexcept
        : fp6_e3m2(static_cast<float>(d))
    {
    }

    template <typename T, typename = std::enable_if_t<std::is_integral_v<T>>>
    explicit fp6_e3m2(T value) noexcept
        : fp6_e3m2(static_cast<float>(value))
    {
    }

    template <Bfloat16RoundingMode M>
    inline explicit fp6_e3m2(bfloat16_t<M> b) noexcept;
    inline explicit fp6_e3m2(half h) noexcept;

    // NOLINTNEXTLINE(readability-identifier-naming)
    static constexpr fp6_e3m2 from_bits(uint8_t bits) noexcept
    {
        fp6_e3m2 val;
        val.data = bits & 0x3F;
        return val;
    }

    explicit operator float() const noexcept
    {
        return detail::fp6_e3m2_bits_to_float(data);
    }

    explicit operator double() const noexcept
    {
        return static_cast<double>(detail::fp6_e3m2_bits_to_float(data));
    }

    fp6_e3m2 operator-() const noexcept
    {
        return from_bits(data ^ detail::FP6_E3M2_SIGN_MASK);
    }

    fp6_e3m2 operator+() const noexcept
    {
        return *this;
    }

    friend std::ostream& operator<<(std::ostream& os, fp6_e3m2 val)
    {
        return os << static_cast<float>(val);
    }
};

static_assert(sizeof(fp6_e3m2) == sizeof(uint8_t), "fp6_e3m2 must be 1 byte");
static_assert(std::is_trivially_copyable_v<fp6_e3m2>, "fp6_e3m2 must be trivially copyable");
static_assert(std::is_standard_layout_v<fp6_e3m2>, "fp6_e3m2 must be standard layout");
static_assert(std::is_default_constructible_v<fp6_e3m2>, "fp6_e3m2 must be default constructible");
static_assert(std::is_copy_constructible_v<fp6_e3m2>, "fp6_e3m2 must be copy constructible");
static_assert(std::is_move_constructible_v<fp6_e3m2>, "fp6_e3m2 must be move constructible");

// NOLINTNEXTLINE(readability-identifier-naming)
inline fp6_e3m2 operator""_e3m2(long double val)
{
    return fp6_e3m2(static_cast<float>(val));
}

inline bool isnan(fp6_e3m2 /*x*/)
{
    return false;
}

inline bool isinf(fp6_e3m2 /*x*/)
{
    return false;
}

inline bool signbit(fp6_e3m2 x)
{
    return (x.data & detail::FP6_E3M2_SIGN_MASK) != 0;
}

inline bool isfinite(fp6_e3m2 /*x*/)
{
    return true;
}

/**
 * @brief Packed storage type for 2 FP6 E3M2 values in 16 bits
 *
 * This type provides packed storage for FP6 E3M2 values,
 * storing 2 values per 16-bit word.
 *
 * Storage Model:
 * - Bits 0-5: lo element
 * - Bits 6-11: hi element
 * - Bits 12-15: unused (padding)
 *
 * This is a STORAGE-ONLY type. For value operations, access individual
 * elements via lo() and hi() methods.
 */
// NOLINTNEXTLINE(readability-identifier-naming) - lowercase for consistency
struct fp6x2_e3m2
{
    /// Raw bit representation storing 2 packed FP6 values.
    /// Bits 0-5 = lo element, Bits 6-11 = hi element, Bits 12-15 = unused.
    uint16_t data;

    constexpr fp6x2_e3m2() noexcept
        : data(0)
    {
    }

    fp6x2_e3m2(const fp6x2_e3m2&) = default;
    fp6x2_e3m2(fp6x2_e3m2&&) noexcept = default;
    fp6x2_e3m2& operator=(const fp6x2_e3m2&) = default;
    fp6x2_e3m2& operator=(fp6x2_e3m2&&) noexcept = default;

    constexpr explicit fp6x2_e3m2(fp6_e3m2 lo) noexcept
        : data(lo.data & 0x3F)
    {
    }

    constexpr fp6x2_e3m2(fp6_e3m2 lo, fp6_e3m2 hi) noexcept
        : data(static_cast<uint16_t>((lo.data & 0x3F) | ((hi.data & 0x3F) << 6)))
    {
    }

    constexpr fp6_e3m2 lo() const noexcept
    {
        return fp6_e3m2::from_bits(static_cast<uint8_t>(data & 0x3F));
    }

    constexpr fp6_e3m2 hi() const noexcept
    {
        return fp6_e3m2::from_bits(static_cast<uint8_t>((data >> 6) & 0x3F));
    }
};

static_assert(sizeof(fp6x2_e3m2) == sizeof(uint16_t), "fp6x2_e3m2 must be 2 bytes");
static_assert(std::is_trivially_copyable_v<fp6x2_e3m2>, "fp6x2_e3m2 must be trivially copyable");
static_assert(std::is_standard_layout_v<fp6x2_e3m2>, "fp6x2_e3m2 must be standard layout");

/**
 * @brief Packed storage type for 4 FP6 E3M2 values in 3 bytes (24 bits)
 *
 * This type provides efficient packed storage for FP6 E3M2 values,
 * storing 4 values in exactly 3 bytes with no padding.
 *
 * Storage Model (24 bits total):
 * - data[0] bits 0-5: element 0 (lo of lo_pair)
 * - data[0] bits 6-7 + data[1] bits 0-3: element 1 (hi of lo_pair)
 * - data[1] bits 4-7 + data[2] bits 0-1: element 2 (lo of hi_pair)
 * - data[2] bits 2-7: element 3 (hi of hi_pair)
 *
 * This is a STORAGE-ONLY type. For value operations, access pairs
 * via lo_pair() and hi_pair() methods.
 */
// NOLINTNEXTLINE(readability-identifier-naming) - lowercase for consistency
struct fp6x4_e3m2
{
    /// Raw bit representation storing 4 packed FP6 values in 3 bytes.
    std::array<uint8_t, 3> data;

    constexpr fp6x4_e3m2() noexcept
        : data{{0, 0, 0}}
    {
    }

    fp6x4_e3m2(const fp6x4_e3m2&) = default;
    fp6x4_e3m2(fp6x4_e3m2&&) noexcept = default;
    fp6x4_e3m2& operator=(const fp6x4_e3m2&) = default;
    fp6x4_e3m2& operator=(fp6x4_e3m2&&) noexcept = default;

    constexpr fp6x4_e3m2(fp6x2_e3m2 loPair, fp6x2_e3m2 hiPair) noexcept
        : data{{static_cast<uint8_t>(loPair.data),
                static_cast<uint8_t>((loPair.data >> 8) | (hiPair.data << 4)),
                static_cast<uint8_t>(hiPair.data >> 4)}}
    {
    }

    // NOLINTNEXTLINE(readability-identifier-naming)
    constexpr fp6x2_e3m2 lo_pair() const noexcept
    {
        fp6x2_e3m2 result;
        result.data = static_cast<uint16_t>(data[0] | ((data[1] & 0x0F) << 8));
        return result;
    }

    // NOLINTNEXTLINE(readability-identifier-naming)
    constexpr fp6x2_e3m2 hi_pair() const noexcept
    {
        fp6x2_e3m2 result;
        result.data = static_cast<uint16_t>((data[1] >> 4) | (data[2] << 4));
        return result;
    }
};

static_assert(sizeof(fp6x4_e3m2) == 3, "fp6x4_e3m2 must be 3 bytes");
static_assert(std::is_trivially_copyable_v<fp6x4_e3m2>, "fp6x4_e3m2 must be trivially copyable");
static_assert(std::is_standard_layout_v<fp6x4_e3m2>, "fp6x4_e3m2 must be standard layout");

} // namespace hipdnn_data_sdk::types

// NOLINTBEGIN(readability-identifier-naming) - standard library names must match exactly
template <>
class std::numeric_limits<hipdnn_data_sdk::types::fp6_e3m2>
{
public:
    static constexpr bool is_specialized = true;
    static constexpr bool is_signed = true;
    static constexpr bool is_integer = false;
    static constexpr bool is_exact = false;
    static constexpr bool has_infinity = false;
    static constexpr bool has_quiet_NaN = false;
    static constexpr bool has_signaling_NaN = false;
    static constexpr std::float_denorm_style has_denorm = std::denorm_present;
    static constexpr bool has_denorm_loss = false;
    static constexpr std::float_round_style round_style = std::round_to_nearest;
    static constexpr bool is_iec559 = false;
    static constexpr bool is_bounded = true;
    static constexpr bool is_modulo = false;
    static constexpr int digits = 3; // 2 mantissa + 1 implicit
    static constexpr int digits10 = 0;
    static constexpr int max_digits10 = 2;
    static constexpr int radix = 2;
    static constexpr int min_exponent = -1; // 2^(min_exponent-1) = 2^-2 = 0.25 = min()
    static constexpr int min_exponent10 = 0;
    static constexpr int max_exponent = 5; // 2^(max_exponent-1) * 1.75 = 28.0 = max()
    static constexpr int max_exponent10 = 1;
    static constexpr bool traps = false;
    static constexpr bool tinyness_before = false;

    static constexpr hipdnn_data_sdk::types::fp6_e3m2 min() noexcept
    {
        return hipdnn_data_sdk::types::fp6_e3m2::from_bits(
            hipdnn_data_sdk::types::detail::FP6_E3M2_MIN_NORMAL);
    }

    static constexpr hipdnn_data_sdk::types::fp6_e3m2 lowest() noexcept
    {
        return hipdnn_data_sdk::types::fp6_e3m2::from_bits(
            hipdnn_data_sdk::types::detail::FP6_E3M2_LOWEST);
    }

    static constexpr hipdnn_data_sdk::types::fp6_e3m2 max() noexcept
    {
        return hipdnn_data_sdk::types::fp6_e3m2::from_bits(
            hipdnn_data_sdk::types::detail::FP6_E3M2_MAX);
    }

    static constexpr hipdnn_data_sdk::types::fp6_e3m2 epsilon() noexcept
    {
        return hipdnn_data_sdk::types::fp6_e3m2::from_bits(
            hipdnn_data_sdk::types::detail::FP6_E3M2_EPSILON);
    }

    static constexpr hipdnn_data_sdk::types::fp6_e3m2 round_error() noexcept
    {
        return hipdnn_data_sdk::types::fp6_e3m2::from_bits(
            hipdnn_data_sdk::types::detail::FP6_E3M2_ROUND_ERROR);
    }

    static constexpr hipdnn_data_sdk::types::fp6_e3m2 infinity() noexcept
    {
        // Infinity: returns max (no infinity in E3M2)
        return max();
    }

    static constexpr hipdnn_data_sdk::types::fp6_e3m2 quiet_NaN() noexcept
    {
        // E3M2 has no NaN representation. Returns zero for consistency
        // with float-to-E3M2 conversion behavior.
        return hipdnn_data_sdk::types::fp6_e3m2::from_bits(
            hipdnn_data_sdk::types::detail::FP6_E3M2_POS_ZERO);
    }

    static constexpr hipdnn_data_sdk::types::fp6_e3m2 signaling_NaN() noexcept
    {
        // E3M2 has no NaN representation. Returns zero for consistency
        // with float-to-E3M2 conversion behavior.
        return hipdnn_data_sdk::types::fp6_e3m2::from_bits(
            hipdnn_data_sdk::types::detail::FP6_E3M2_POS_ZERO);
    }

    static constexpr hipdnn_data_sdk::types::fp6_e3m2 denorm_min() noexcept
    {
        return hipdnn_data_sdk::types::fp6_e3m2::from_bits(
            hipdnn_data_sdk::types::detail::FP6_E3M2_DENORM_MIN);
    }
};
// NOLINTEND(readability-identifier-naming)
