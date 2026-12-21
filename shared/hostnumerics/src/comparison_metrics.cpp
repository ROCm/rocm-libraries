// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "detail/comparison_metrics.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include <roc/hostnumerics/comparison.hpp>
#include <roc/hostnumerics/detail/small_float.hpp>
#include <roc/hostnumerics/scalar_type.hpp>

namespace roc::hostnumerics {
namespace {
// Shifts beyond this range scale every nonzero finite double difference to zero or infinity.
constexpr int64_t maxSpacingShift = 4096;

double scaleBySpacing(double difference, int64_t shift) {
    return std::ldexp(difference,
                      static_cast<int>(std::clamp(shift, -maxSpacingShift, maxSpacingShift)));
}

uint64_t orderedFloatingEncoding(uint64_t raw, uint64_t sign) {
    // Reverse the ordering of negative magnitudes and map both zeros to the same key.
    return (raw & sign) != 0 ? sign - (raw & ~sign) : raw | sign;
}

// Complex types use the encoding of each component.
template <ScalarType Type, ScalarType Component = scalarComponentType(Type)>
uint64_t orderedEncoding(double value) {
    if constexpr (Component == ScalarType::Float32) {
        return orderedFloatingEncoding(std::bit_cast<uint32_t>(static_cast<float>(value)),
                                       uint64_t{1} << 31);
    } else if constexpr (Component == ScalarType::Float64) {
        return orderedFloatingEncoding(std::bit_cast<uint64_t>(value), uint64_t{1} << 63);
    } else {
        constexpr auto format = detail::smallFloatFormat<Component>();
        const auto raw = detail::encodeSmallFloat<Component>(value, false, false);
        if constexpr (format.signMask == 0)
            return raw;
        else
            return orderedFloatingEncoding(raw, format.signMask);
    }
}
}  // namespace

int ulpMantissaBits(ScalarType type) {
    return scalarTypeInfo(type).mantissaBits;
}

double ulpDistance(double exact, double approximation, int mantissaBits) {
    if (exact == approximation) return 0.0;
    if (!std::isfinite(exact) || !std::isfinite(approximation))
        return std::numeric_limits<double>::infinity();

    // Halve both inputs when their difference overflows; both are then large enough
    // that multiplying by 0.5 is exact.
    double difference = std::abs(exact - approximation);
    int64_t shift = static_cast<int64_t>(mantissaBits) - detail::spacingExponent(exact);
    if (!std::isfinite(difference)) {
        difference = std::abs(0.5 * exact - 0.5 * approximation);
        ++shift;
    }
    return scaleBySpacing(difference, shift);
}

double encodedUlpDistance(double exact, double approximation, ScalarType type) {
    if (!isConcreteScalarType(type)) {
        throw std::runtime_error(
            "Invalid ScalarType: " + std::to_string(static_cast<unsigned>(type)) + ".");
    }
    if (exact == approximation) return 0.0;
    if (!std::isfinite(exact) || !std::isfinite(approximation))
        return std::numeric_limits<double>::infinity();

    return visitScalarType(type, [&]<typename Tag>() {
        constexpr ScalarType scalar = Tag::type;
        if constexpr (detail::isIntegralCategory(scalarTypeInfo(scalar).category)) {
            return std::abs(exact - approximation);
        } else if constexpr (scalar == ScalarType::E8M0 || scalar == ScalarType::E8M0Zero) {
            return ulpDistance(exact, approximation, ulpMantissaBits(scalar));
        } else {
            if constexpr (!scalarTypeInfo(scalar).isSigned) {
                if (exact < 0.0 || approximation < 0.0)
                    return std::numeric_limits<double>::infinity();
            }
            const uint64_t a = orderedEncoding<scalar>(exact);
            const uint64_t b = orderedEncoding<scalar>(approximation);
            return static_cast<double>(a >= b ? a - b : b - a);
        }
    });
}

namespace detail {
namespace {
// The rounding error of a + b is exact when the larger addend is subtracted first.
double additionRoundoff(double a, double b, double sum) {
    return std::abs(a) >= std::abs(b) ? (a - sum) + b : (b - sum) + a;
}
}  // namespace

double mixedRealDifference(double observed, double expected, double integerRemainder) {
    const double high = observed - expected;
    if (integerRemainder == 0.0 || !std::isfinite(high)) return std::abs(high);
    const double error = additionRoundoff(observed, -expected, high);
    if (error == 0.0) return std::abs(high + integerRemainder);

    const double correction = error + integerRemainder;
    const double result = high + correction;
    // If adding the correction lands exactly halfway, its remaining low bits break the tie.
    const double tail = additionRoundoff(error, integerRemainder, correction);
    const double halfway = additionRoundoff(high, correction, result);
    if ((tail > 0.0 && halfway > 0.0) || (tail < 0.0 && halfway < 0.0)) {
        const double neighbor = result + 2.0 * halfway;
        if (neighbor - result == 2.0 * halfway) return std::abs(neighbor);
    }
    return std::abs(result);
}

int spacingExponent(double value) {
    int exponent = 0;
    const double mantissa = std::frexp(value, &exponent);
    return std::abs(mantissa) == 0.5 ? exponent - 1 : exponent;
}

double relativeSpacingDistance(double difference, int exponent, int mantissaBits) {
    return scaleBySpacing(difference, static_cast<int64_t>(mantissaBits) - exponent);
}

double ulpDistanceForType(double exact, double approximation, ScalarType type,
                          UlpComparisonMode mode) {
    if (isIntegralCategory(scalarTypeInfo(type).category)) return std::abs(exact - approximation);
    if (mode == UlpComparisonMode::EncodedDistance)
        return encodedUlpDistance(exact, approximation, type);
    return ulpDistance(exact, approximation, ulpMantissaBits(type));
}
}  // namespace detail
}  // namespace roc::hostnumerics
