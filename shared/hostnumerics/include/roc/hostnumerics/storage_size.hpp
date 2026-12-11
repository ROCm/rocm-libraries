// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>

#include <roc/hostnumerics/expected.hpp>
#include <roc/hostnumerics/layout.hpp>
#include <roc/hostnumerics/scalar_type.hpp>

namespace roc::hostnumerics {
// Minimum backing bytes needed to reach the last element, including leading
// and interior padding. A layout with zero elements requires zero bytes.
size_t storageBytesForLayout(ScalarType type, const Layout& layout);

namespace detail {
// Checked storage geometry shared by throwing factories and product translators.
enum class StorageError {
    InvalidScalarType,
    BeforeStorageBase,
    SizeOverflow,
    ByteCountOverflow,
};

inline constexpr std::string_view message(StorageError error) noexcept {
    switch (error) {
        case StorageError::InvalidScalarType:
            return "Invalid Tensor scalar type.";
        case StorageError::BeforeStorageBase:
            return "Tensor layout addresses before the storage base.";
        case StorageError::SizeOverflow:
            return "Tensor storage size overflow.";
        case StorageError::ByteCountOverflow:
            return "Tensor storage byte count overflow.";
    }
    return "Unknown StorageError failure.";
}

struct StorageFailure {
    std::variant<StorageError, LayoutFailure> cause;
    StorageFailure(StorageError error) noexcept : cause(error) {}
    StorageFailure(LayoutFailure error) noexcept : cause(error) {}
};
inline std::string message(const StorageFailure& failure) {
    return std::visit(
        [](const auto& error) -> std::string {
            if constexpr (std::is_same_v<std::decay_t<decltype(error)>, LayoutFailure>)
                return error.message();
            else
                return std::string(message(error));
        },
        failure.cause);
}

Expected<size_t, StorageFailure> getStorageBytesForLayout(ScalarType type,
                                                          const Layout& layout) noexcept;
}  // namespace detail
}  // namespace roc::hostnumerics
