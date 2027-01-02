// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>

#include <roc/hostnumerics/layout.hpp>

namespace roc::hostnumerics::detail {
// Whether source extents broadcast to destination extents under NumPy rules.
inline bool canBroadcastTo(std::span<const size_t> source,
                           std::span<const size_t> destination) noexcept {
    if (source.size() > destination.size()) return false;
    const size_t leading = destination.size() - source.size();
    for (size_t axis = 0; axis < source.size(); ++axis)
        if (source[axis] != 1 && source[axis] != destination[leading + axis]) return false;
    return true;
}

// Throwing form of Layout::getElementBounds.
inline std::optional<ElementOffsetBounds> elementBounds(const Layout& layout) {
    const auto result = layout.getElementBounds();
    if (!result) throw std::runtime_error(result.error().message());
    return *result;
}

inline uint64_t strideMagnitude(ptrdiff_t stride) noexcept {
    if (stride >= 0) return static_cast<uint64_t>(stride);
    return static_cast<uint64_t>(-(stride + 1)) + 1;
}

// A sufficient condition for distinct coordinates to address distinct
// elements: ordered by stride magnitude, each stride exceeds the span the
// smaller strides can reach. False does not prove that offsets overlap.
bool hasProvablyDistinctElementOffsets(const Layout& layout) noexcept;
}  // namespace roc::hostnumerics::detail
