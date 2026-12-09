// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <string>
#include <variant>

#include <roc/hostnumerics/expected.hpp>
#include <roc/hostnumerics/layout.hpp>
#include <roc/hostnumerics/scalar_type.hpp>

namespace roc::hostnumerics {
// Minimum backing bytes needed to reach the last element, including leading
// and interior padding. A layout with zero elements requires zero bytes.
size_t storageBytesForLayout(ScalarType type, const Layout& layout);

namespace detail {
enum class StorageError {
    InvalidScalarType,
    BeforeStorageBase,
    SizeOverflow,
    ByteCountOverflow,
};

using StorageFailure = std::variant<StorageError, LayoutFailure>;
std::string message(const StorageFailure& failure);

Expected<size_t, StorageFailure> getStorageBytesForLayout(ScalarType type,
                                                          const Layout& layout) noexcept;
}  // namespace detail
}  // namespace roc::hostnumerics
