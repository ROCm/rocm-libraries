// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <bit>
#include <cstdint>
#include <stdexcept>

#include <roc/hostnumerics/detail/small_float.hpp>
#include <roc/hostnumerics/scalar_type.hpp>

namespace roc::hostnumerics::detail {
// Small floating-point codecs for code that holds a ScalarType value at run time,
// such as generation tables and comparison metrics. Each function throws
// std::runtime_error for a type that isSmallFloat rejects.
template <typename Function>
decltype(auto) visitSmallFloatType(ScalarType type, Function&& function) {
    using Result = decltype(function.template operator()<ScalarType::Float8E4M3>());
    return visitScalarType(type, [&]<typename Tag>() -> Result {
        if constexpr (isSmallFloat(Tag::type))
            return function.template operator()<Tag::type>();
        else
            throw std::runtime_error("ScalarType is not a small floating-point format.");
    });
}

inline SmallFloatFormat smallFloatFormatOf(ScalarType type) {
    return visitSmallFloatType(type, []<ScalarType Type>() { return smallFloatFormat<Type>(); });
}

// Bits in a code, including the sign bit of a signed format.
inline uint32_t smallFloatCodeBits(const SmallFloatFormat& format) {
    return static_cast<uint32_t>(std::popcount(format.magnitudeMask)) +
           (format.signMask != 0 ? 1U : 0U);
}

inline float decodeSmallFloatCode(ScalarType type, uint32_t code) {
    return visitSmallFloatType(type,
                               [&]<ScalarType Type>() { return decodeSmallFloat<Type>(code); });
}

// Rounds to nearest even with the format's default overflow handling.
inline uint32_t encodeSmallFloatCode(ScalarType type, double value) {
    return visitSmallFloatType(
        type, [&]<ScalarType Type>() { return encodeSmallFloat<Type>(value, false, false); });
}
}  // namespace roc::hostnumerics::detail
