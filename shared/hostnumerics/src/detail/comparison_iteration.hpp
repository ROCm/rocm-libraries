// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>

#include "comparison_common.hpp"
#include "prepared_scalar_storage.hpp"

namespace roc::hostnumerics::detail {
template <typename Tag>
auto loadComparisonScalar(std::span<const std::byte> storage, ptrdiff_t offset) {
    constexpr auto type = Tag::type;
    constexpr auto category = scalarTypeInfo(type).category;
    if constexpr (type == ScalarType::Boolean)
        return preparedDecodeScalarKnown<Tag, bool>(storage, offset);
    else if constexpr (type == ScalarType::Int4)
        return preparedDecodeScalarKnown<Tag, int64_t>(storage, offset);
    else if constexpr (category == ScalarCategory::SignedInteger ||
                       category == ScalarCategory::UnsignedInteger || type == ScalarType::Float32)
        return preparedDecodeScalarKnown<Tag, typename Tag::Storage>(storage, offset);
    else if constexpr (category == ScalarCategory::Complex)
        return preparedDecodeScalarKnown<Tag, std::complex<double>>(storage, offset);
    else
        return preparedDecodeScalarKnown<Tag, double>(storage, offset);
}

template <typename Tag>
ComparisonValue loadComparisonValueKnown(std::span<const std::byte> storage, ptrdiff_t offset) {
    return typedComparisonValue(loadComparisonScalar<Tag>(storage, offset));
}

template <typename Tag, typename Value>
bool isUnwrittenSentinelValue(const Value& value) {
    constexpr auto& info = scalarTypeInfo(Tag::type);
    if constexpr (info.category == ScalarCategory::FloatingPoint)
        return info.supportsInfinity ? std::isinf(value) : std::isnan(value);
    else if constexpr (info.category == ScalarCategory::Complex)
        return std::isinf(value.real()) && std::isinf(value.imag());
    else if constexpr (info.category == ScalarCategory::SignedInteger)
        return static_cast<double>(value) == -std::ldexp(1.0, info.storageBits - 1);
    else if constexpr (info.category == ScalarCategory::UnsignedInteger)
        return static_cast<double>(value) == std::ldexp(1.0, info.storageBits) - 1.0;
    else
        return false;
}

void validateSentinelRange(ScalarType type, std::span<const std::byte> storage, size_t firstElement,
                           size_t elementCount);

}  // namespace roc::hostnumerics::detail
