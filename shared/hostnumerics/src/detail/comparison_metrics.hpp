// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <bit>
#include <cstdint>
#include <type_traits>

#include "comparison_common.hpp"

namespace roc::hostnumerics::detail {
inline double valueMagnitude(const ComparisonValue& value) {
    return value.complex ? std::hypot(value.real, value.imaginary) : std::abs(value.real);
}
uint64_t orderedFloatingEncoding(uint64_t raw, uint32_t bitCount);
double mixedRealDifference(double observed, double expected, double integerRemainder);
int spacingExponent(double value);

template <typename Left, typename Right>
bool integralValuesEqual(Left left, Right right) {
    static_assert(std::is_integral_v<Left> && std::is_integral_v<Right>);
    if constexpr (std::is_signed_v<Left>) {
        if (left < 0) {
            if constexpr (!std::is_signed_v<Right>) return false;
        }
    }
    if constexpr (std::is_signed_v<Right>) {
        if (right < 0) {
            if constexpr (!std::is_signed_v<Left>) return false;
        }
    }
    if constexpr (std::is_signed_v<Left> == std::is_signed_v<Right>)
        return left == right;
    else {
        // Negative mixed-sign values were rejected above; compare the nonnegative magnitudes.
        // NOLINTNEXTLINE(bugprone-signed-char-misuse)
        return static_cast<uintmax_t>(left) == static_cast<uintmax_t>(right);
    }
}

struct ExactRealEvidence {
    ComponentResult component;
    long double observedMagnitude = 0.0L;
    long double expectedMagnitude = 0.0L;
    long double difference = 0.0L;
    double ulpDistance = 0.0;
};

double relativeSpacingDistance(double difference, int exponent, int mantissaBits);
double encodedUlpDistance(double exact, double approximation, ScalarType type);
double ulpDistanceForType(double exact, double approximation, ScalarType type,
                          UlpComparisonMode mode);

template <typename Expected, typename Observed>
double integerUlpDistance(Expected expected, Observed observed, double difference,
                          const ComparisonOptions& options) {
    if (difference == 0 || !std::isfinite(difference)) return difference;
    const auto type = *options.ulpType;
    const auto category = scalarTypeInfo(type).category;
    if (isIntegralCategory(category)) return difference;
    if (options.ulpMode == UlpComparisonMode::RelativeSpacing || type == ScalarType::E8M0 ||
        type == ScalarType::E8M0Zero) {
        int exponent;
        if constexpr (std::is_integral_v<Expected>)
            exponent =
                expected == 0
                    ? 0
                    : static_cast<int>(std::bit_width(unsignedIntegralMagnitude(expected) - 1));
        else
            exponent = spacingExponent(expected);
        return relativeSpacingDistance(difference, exponent, ulpMantissaBits(type));
    }
    const auto source = [type](auto value) {
        if constexpr (std::is_integral_v<decltype(value)> &&
                      std::numeric_limits<decltype(value)>::digits >
                          std::numeric_limits<double>::digits) {
            if (type != ScalarType::Float64 && type != ScalarType::ComplexFloat64)
                return roundIntegerToOddDouble(value);
        }
        return static_cast<double>(value);
    };
    return detail::encodedUlpDistance(source(expected), source(observed), type);
}
}  // namespace roc::hostnumerics::detail
