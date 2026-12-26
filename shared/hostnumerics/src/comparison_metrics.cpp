// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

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
constexpr bool isIntegralCategory(ScalarCategory category) {
    return category == ScalarCategory::Boolean || category == ScalarCategory::SignedInteger ||
           category == ScalarCategory::UnsignedInteger;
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
    int exponent = 0;
    const double fraction = std::frexp(exact, &exponent);
    if (std::abs(fraction) == 0.5) --exponent;

    // Halve both inputs when their difference overflows; both are then large enough
    // that multiplying by 0.5 is exact. Scale directly by 2^(mantissaBits - exponent)
    // so extreme steps neither overflow to infinity nor underflow to zero.
    double difference = std::abs(exact - approximation);
    int64_t shift = static_cast<int64_t>(mantissaBits) - exponent;
    if (!std::isfinite(difference)) {
        difference = std::abs(0.5 * exact - 0.5 * approximation);
        ++shift;
    }
    constexpr int64_t maxShift = 4096;
    return std::ldexp(difference, static_cast<int>(std::clamp(shift, -maxShift, maxShift)));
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
        if constexpr (isIntegralCategory(scalarTypeInfo(scalar).category)) {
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
}  // namespace roc::hostnumerics
