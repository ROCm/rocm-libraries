// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include <roc/hostnumerics/layout.hpp>

namespace roc::hostnumerics::detail {
inline Shape projectWithoutAxis(const Shape& shape, size_t excluded) {
    std::vector<size_t> extents;
    extents.reserve(shape.rank());
    for (size_t axis = 0; axis < shape.rank(); ++axis)
        if (axis != excluded) extents.push_back(shape[axis]);
    return Shape(std::move(extents));
}

// A slice origin has coordinate zero on the selected axis. Its projected coordinates
// omit that axis. Both buffers are borrowed and reused throughout the traversal.
template <typename Function>
void forEachAxisSlice(const Shape& projectedShape, size_t axis, Function&& function) {
    assert(axis <= projectedShape.rank());
    std::vector<size_t> origin(projectedShape.rank() + 1);
    projectedShape.forEachCoordinateLastDimensionFastest([&](std::span<const size_t> projected) {
        std::ranges::copy(projected.first(axis), origin.begin());
        std::ranges::copy(projected.subspan(axis), std::span(origin).subspan(axis + 1).begin());
        function(std::span<const size_t>(origin), projected);
    });
}

// Tensor construction validates the layout's element bounds and storage once. Unsigned
// arithmetic avoids signed intermediate overflow, including zero-stride axes
// with extents greater than PTRDIFF_MAX. The resulting address is representable
// and nonnegative for coordinates in that validated tensor.
inline ptrdiff_t preparedElementOffset(const Layout& layout,
                                       std::span<const size_t> indices) noexcept {
    assert(indices.size() == layout.shape().rank());
    using Unsigned = std::make_unsigned_t<ptrdiff_t>;
    Unsigned offset = static_cast<Unsigned>(layout.offset());
    const auto strides = layout.strides();
    for (size_t axis = 0; axis < indices.size(); ++axis) {
        assert(indices[axis] < layout.shape().dimensions()[axis]);
        offset += static_cast<Unsigned>(indices[axis]) * static_cast<Unsigned>(strides[axis]);
    }
    assert(offset <= static_cast<Unsigned>(std::numeric_limits<ptrdiff_t>::max()));
    return static_cast<ptrdiff_t>(offset);
}

struct StridedOffsets {
    ptrdiff_t base;
    ptrdiff_t stride;

    // As in preparedElementOffset, the caller supplies an index in a validated tensor.
    ptrdiff_t operator[](size_t index) const noexcept {
        using Unsigned = std::make_unsigned_t<ptrdiff_t>;
        const Unsigned offset = static_cast<Unsigned>(base) +
                                static_cast<Unsigned>(index) * static_cast<Unsigned>(stride);
        assert(offset <= static_cast<Unsigned>(std::numeric_limits<ptrdiff_t>::max()));
        return static_cast<ptrdiff_t>(offset);
    }
};

inline StridedOffsets offsetsAlongAxis(const Layout& layout, std::span<const size_t> origin,
                                       size_t axis) noexcept {
    assert(axis < origin.size());
    assert(origin[axis] == 0);
    return {preparedElementOffset(layout, origin), layout.strides()[axis]};
}
}  // namespace roc::hostnumerics::detail
