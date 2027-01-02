// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <span>
#include <type_traits>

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
Target decodeOperationScalar(ScalarCode<Tag> code) {
    constexpr auto options = operationLoadOptions();
    if constexpr (std::is_integral_v<Target> && !std::is_same_v<Target, bool> &&
                  scalarTypeInfo(Tag::type).category == ScalarCategory::FloatingPoint) {
        // Modulo wrapping requires a finite input. Decode the floating value
        // exactly, then use the same checked conversion as a Tensor store.
        const auto value = decodeScalarCode<Tag, double>(code, options);
        return encodeTensorScalarCode<ScalarTag<nativeScalarType<Target>>>(value, options);
    } else {
        return decodeScalarCode<Tag, Target>(code, options);
    }
}

template <typename Tag, NativeScalar Target>
Target loadOperationScalar(std::span<const std::byte> storage, ptrdiff_t offset) {
    return decodeOperationScalar<Tag, Target>(preparedReadCode<Tag>(storage, offset));
}

template <typename Tag, NativeScalar Source>
void storeOperationScalar(
    std::span<std::byte> storage, ptrdiff_t offset, Source value,
    const ScalarConversionOptions& options = operationStoreOptions(Tag::type)) {
    preparedWriteCode<Tag>(storage, offset, encodeOperationScalar<Tag>(value, options));
}
}  // namespace roc::hostnumerics::detail
