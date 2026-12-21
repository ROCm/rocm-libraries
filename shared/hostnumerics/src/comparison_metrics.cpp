// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "detail/comparison_metrics.hpp"

#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "detail/small_float_dispatch.hpp"

namespace roc::hostnumerics::detail {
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
    if (difference == 0.0) return 0.0;
    const double ulpSize = std::ldexp(1.0, exponent - mantissaBits);
    return ulpSize == 0.0 ? std::numeric_limits<double>::infinity() : difference / ulpSize;
}

uint64_t orderedFloatingEncoding(uint64_t raw, uint32_t bitCount) {
    if (bitCount == 0 || bitCount > 64)
        throw std::runtime_error("Floating encoding width must be in [1, 64].");
    const uint64_t mask =
        bitCount == 64 ? std::numeric_limits<uint64_t>::max() : (uint64_t{1} << bitCount) - 1;
    const uint64_t sign = uint64_t{1} << (bitCount - 1);
    raw &= mask;
    return (raw & sign) != 0 ? (~raw + 1) & mask : raw | sign;
}

double encodedUlpDistance(double exact, double approximation, ScalarType type) {
    if (type == ScalarType::E8M0 || type == ScalarType::E8M0Zero)
        return ulpDistance(exact, approximation, ulpMantissaBits(type));
    if (exact == approximation) return 0.0;
    if (!std::isfinite(exact) || !std::isfinite(approximation))
        return std::numeric_limits<double>::infinity();

    uint64_t exactEncoding = 0;
    uint64_t approximationEncoding = 0;
    switch (type) {
        case ScalarType::Float32:
        case ScalarType::ComplexFloat32:
            exactEncoding =
                orderedFloatingEncoding(std::bit_cast<uint32_t>(static_cast<float>(exact)), 32);
            approximationEncoding = orderedFloatingEncoding(
                std::bit_cast<uint32_t>(static_cast<float>(approximation)), 32);
            break;
        case ScalarType::Float64:
        case ScalarType::ComplexFloat64:
            exactEncoding = orderedFloatingEncoding(std::bit_cast<uint64_t>(exact), 64);
            approximationEncoding =
                orderedFloatingEncoding(std::bit_cast<uint64_t>(approximation), 64);
            break;
        case ScalarType::Float16:
        case ScalarType::BFloat16:
        case ScalarType::Float8E4M3:
        case ScalarType::Float8E5M2:
        case ScalarType::Float8E4M3Fnuz:
        case ScalarType::Float8E5M2Fnuz:
        case ScalarType::Float6E2M3:
        case ScalarType::Float6E3M2:
        case ScalarType::Float4E2M1:
        case ScalarType::E5M3:
        case ScalarType::E4M3: {
            const SmallFloatFormat format = smallFloatFormatOf(type);
            const uint32_t bits = smallFloatCodeBits(format);
            const uint64_t exactRaw = encodeSmallFloatCode(type, exact);
            const uint64_t approximationRaw = encodeSmallFloatCode(type, approximation);
            exactEncoding =
                format.signMask != 0 ? orderedFloatingEncoding(exactRaw, bits) : exactRaw;
            approximationEncoding = format.signMask != 0
                                        ? orderedFloatingEncoding(approximationRaw, bits)
                                        : approximationRaw;
            break;
        }
        case ScalarType::Boolean:
        case ScalarType::UInt8:
        case ScalarType::Int8:
        case ScalarType::UInt16:
        case ScalarType::Int16:
        case ScalarType::UInt32:
        case ScalarType::Int32:
        case ScalarType::UInt64:
        case ScalarType::Int64:
        case ScalarType::Int4:
        case ScalarType::UInt4:
            return std::abs(exact - approximation);
        default:
            throw std::runtime_error("Invalid scalar type for ULP distance.");
    }

    return static_cast<double>(exactEncoding >= approximationEncoding
                                   ? exactEncoding - approximationEncoding
                                   : approximationEncoding - exactEncoding);
}

double ulpDistanceForType(double exact, double approximation, ScalarType type,
                          UlpComparisonMode mode) {
    const auto category = scalarTypeInfo(type).category;
    if (isIntegralCategory(category)) return std::abs(exact - approximation);
    if (mode == UlpComparisonMode::EncodedDistance)
        return detail::encodedUlpDistance(exact, approximation, type);
    return ulpDistance(exact, approximation, ulpMantissaBits(type));
}
}  // namespace roc::hostnumerics::detail
