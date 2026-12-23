// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <variant>

#include <roc/hostnumerics/storage_size.hpp>

#include "detail/layout_analysis.hpp"

namespace roc::hostnumerics {
bool detail::hasProvablyDistinctElementOffsets(const Layout& layout) noexcept {
    if (layout.shape().elementCount() == 0) return true;

    // Every non-singleton axis at least doubles the nonempty element count,
    // which Shape guarantees fits in size_t. Rank itself can be arbitrarily large.
    struct Dimension {
        uint64_t stride;
        size_t extent;
    };
    std::array<Dimension, std::numeric_limits<size_t>::digits> dimensions;
    size_t count = 0;
    for (size_t dimension = 0; dimension < layout.shape().rank(); ++dimension) {
        const size_t extent = layout.shape()[dimension];
        if (extent <= 1) continue;

        const uint64_t stride = strideMagnitude(layout.strides()[dimension]);
        if (stride == 0) return false;
        dimensions[count++] = {stride, extent};
    }
    auto active = std::span(dimensions).first(count);
    std::ranges::sort(active, {}, &Dimension::stride);

    uint64_t addressedSpan = 1;
    for (const auto& [stride, extent] : active) {
        if (stride < addressedSpan) return false;
        const uint64_t additionalExtent = static_cast<uint64_t>(extent - 1);
        if (additionalExtent > (std::numeric_limits<uint64_t>::max() - addressedSpan) / stride)
            return false;
        addressedSpan += additionalExtent * stride;
    }
    return true;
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
