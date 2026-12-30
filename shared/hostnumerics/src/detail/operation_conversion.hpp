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
ScalarCode<Tag> encodeOperationScalar(Source value) {
    constexpr auto options = operationStoreOptions(Tag::type);
    // Unsigned scales require a sign check before rounding. Arithmetic stores
    // allow floating-point overflow, including finite Float64 to Float32.
    if constexpr (Tag::type == ScalarType::E4M3 || Tag::type == ScalarType::E5M3 ||
                  Tag::type == ScalarType::E8M0)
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
void storeOperationScalar(std::span<std::byte> storage, ptrdiff_t offset, Source value) {
    preparedWriteCode<Tag>(storage, offset, encodeOperationScalar<Tag>(value));
}
}  // namespace roc::hostnumerics::detail
