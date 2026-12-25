// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>

#include <roc/hostnumerics/comparison.hpp>
#include <roc/hostnumerics/scalar_storage.hpp>
#include <roc/hostnumerics/scalar_type.hpp>

#include "prepared_scalar_storage.hpp"

namespace roc::hostnumerics::detail {
template <typename T>
ComparisonValue typedComparisonValue(const T& value) {
    if constexpr (isComplexScalar<T>)
        return {static_cast<double>(value.real()), static_cast<double>(value.imag()), true};
    else
        return {static_cast<double>(value), 0.0, false};
}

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
        return preparedDecodeScalarKnown<Tag, ScalarCode<Tag>>(storage, offset);
    else if constexpr (category == ScalarCategory::Complex)
        return preparedDecodeScalarKnown<Tag, std::complex<double>>(storage, offset);
    else
        return preparedDecodeScalarKnown<Tag, double>(storage, offset);
}

template <typename Tag>
ComparisonValue loadComparisonValueKnown(std::span<const std::byte> storage, ptrdiff_t offset) {
    return typedComparisonValue(loadComparisonScalar<Tag>(storage, offset));
}
}  // namespace roc::hostnumerics::detail
