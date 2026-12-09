// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

#include <roc/hostnumerics/comparison.hpp>
#include <roc/hostnumerics/detail/small_float.hpp>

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

template <ScalarType Type>
uint64_t orderedEncoding(double value) {
    if constexpr (Type == ScalarType::Float32 || Type == ScalarType::ComplexFloat32) {
        return orderedFloatingEncoding(std::bit_cast<uint32_t>(static_cast<float>(value)),
                                       uint64_t{1} << 31);
    } else if constexpr (Type == ScalarType::Float64 || Type == ScalarType::ComplexFloat64) {
        return orderedFloatingEncoding(std::bit_cast<uint64_t>(value), uint64_t{1} << 63);
    } else {
        constexpr auto format = detail::smallFloatFormat<Type>();
        const auto raw = detail::encodeSmallFloat<Type>(value, false, false);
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
    const double ulpSize = std::ldexp(1.0, exponent - mantissaBits);
    return ulpSize == 0.0 ? std::numeric_limits<double>::infinity()
                          : std::abs(exact - approximation) / ulpSize;
}

double encodedUlpDistance(double exact, double approximation, ScalarType type) {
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
            const uint64_t a = orderedEncoding<scalar>(exact);
            const uint64_t b = orderedEncoding<scalar>(approximation);
            return static_cast<double>(a >= b ? a - b : b - a);
        }
    });
}
}  // namespace roc::hostnumerics
