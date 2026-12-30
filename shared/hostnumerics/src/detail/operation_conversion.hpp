// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <span>

#include <roc/hostnumerics/tensor.hpp>

#include "prepared_scalar_storage.hpp"

namespace roc::hostnumerics::detail {
// Arithmetic and generation truncate and wrap integer results, except for
// packed integers which saturate. Explicit tensor conversions supply their own policy.
inline constexpr ScalarConversionOptions operationLoadOptions() {
    return {IntegerRounding::TowardZero, IntegerOverflow::ModuloWrap};
}

inline constexpr ScalarConversionOptions operationStoreOptions(ScalarType destination) {
    if (destination == ScalarType::Int4 || destination == ScalarType::UInt4)
        return {IntegerRounding::TowardZero, IntegerOverflow::Saturate};
    return operationLoadOptions();
}

template <typename Tag, NativeScalar Source>
ScalarCode<Tag> encodeOperationScalar(
    Source value, const ScalarConversionOptions& options = operationStoreOptions(Tag::type)) {
    // Check integer domains and the sign of unsigned scales. Arithmetic
    // permits floating-point overflow, including finite Float64 to Float32.
    constexpr auto info = scalarTypeInfo(Tag::type);
    if constexpr (info.category == ScalarCategory::SignedInteger ||
                  info.category == ScalarCategory::UnsignedInteger ||
                  (info.category == ScalarCategory::FloatingPoint && !info.isSigned))
        return encodeTensorScalarCode<Tag>(value, options);
    else
        return encodeScalarCode<Tag>(value, options);
}

template <typename Tag, NativeScalar Target>
Target loadOperationScalar(std::span<const std::byte> storage, ptrdiff_t offset) {
    return decodeScalarCode<Tag, Target>(preparedReadCode<Tag>(storage, offset),
                                         operationLoadOptions());
}

template <typename Tag, NativeScalar Source>
void storeOperationScalar(
    std::span<std::byte> storage, ptrdiff_t offset, Source value,
    const ScalarConversionOptions& options = operationStoreOptions(Tag::type)) {
    preparedWriteCode<Tag>(storage, offset, encodeOperationScalar<Tag>(value, options));
}
}  // namespace roc::hostnumerics::detail
