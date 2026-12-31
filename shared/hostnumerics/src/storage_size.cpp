// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <variant>

#include <roc/hostnumerics/storage_size.hpp>

namespace roc::hostnumerics {
std::string detail::message(const StorageFailure& failure) {
    if (const auto* layoutFailure = std::get_if<LayoutFailure>(&failure))
        return layoutFailure->message();
    switch (std::get<StorageError>(failure)) {
        case StorageError::InvalidScalarType:
            return "Invalid Tensor scalar type.";
        case StorageError::BeforeStorageBase:
            return "Tensor layout addresses before the storage base.";
        case StorageError::SizeOverflow:
            return "Tensor storage size overflow.";
        case StorageError::ByteCountOverflow:
            return "Tensor storage byte count overflow.";
    }
    return "Unknown Tensor storage error.";
}

detail::Expected<size_t, detail::StorageFailure> detail::getStorageBytesForLayout(
    ScalarType type, const Layout& layout) noexcept {
    if (!isConcreteScalarType(type)) {
        return detail::Unexpected(detail::StorageFailure(detail::StorageError::InvalidScalarType));
    }
    const auto bounds = layout.getElementBounds();
    if (!bounds) return detail::Unexpected(detail::StorageFailure(bounds.error()));
    if (!*bounds) return 0;
    const auto [lower, upper] = **bounds;
    if (lower < 0) {
        return detail::Unexpected(detail::StorageFailure(detail::StorageError::BeforeStorageBase));
    }
    const uint64_t bits = scalarTypeInfo(type).storageBits;
    const uint64_t elementCount = static_cast<uint64_t>(upper) + 1;
    if (elementCount > std::numeric_limits<uint64_t>::max() / bits) {
        return detail::Unexpected(detail::StorageFailure(detail::StorageError::SizeOverflow));
    }
    const uint64_t totalBits = elementCount * bits;
    const uint64_t bytes = totalBits / 8 + static_cast<uint64_t>(totalBits % 8 != 0);
    if (bytes > std::numeric_limits<size_t>::max()) {
        return detail::Unexpected(detail::StorageFailure(detail::StorageError::ByteCountOverflow));
    }
    return static_cast<size_t>(bytes);
}

size_t storageBytesForLayout(ScalarType type, const Layout& layout) {
    const auto result = detail::getStorageBytesForLayout(type, layout);
    if (!result) throw std::runtime_error(detail::message(result.error()));
    return *result;
}
}  // namespace roc::hostnumerics
