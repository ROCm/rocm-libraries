// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cassert>
#include <limits>
#include <numeric>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include <roc/hostnumerics/layout.hpp>

namespace roc::hostnumerics::detail {
inline std::vector<size_t> validatedIndexOrder(size_t rank, std::span<const size_t> order) {
    if (order.size() != rank)
        throw std::runtime_error("Tensor index order rank does not match shape rank.");
    const Permutation permutation(order);
    return std::vector<size_t>(permutation.begin(), permutation.end());
}

// Internal iteration stores validated axis orders as plain vectors.
inline std::vector<size_t> axesOf(const Permutation& order) {
    return std::vector<size_t>(order.begin(), order.end());
}

inline std::vector<size_t> ascendingIndexOrder(size_t rank) {
    std::vector<size_t> axes(rank);
    std::iota(axes.begin(), axes.end(), size_t{0});
    return axes;
}

inline std::vector<size_t> reverseIndexOrder(size_t rank) {
    std::vector<size_t> axes(rank);
    for (size_t i = 0; i < rank; ++i) axes[i] = rank - 1 - i;
    return axes;
}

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

// Built at an invocation boundary. Subsequent methods require a valid index or
// coordinate from this plan's range and correctly sized output spans. These
// preconditions come from the operation's validated loop bounds.
class IndexIteration {
   public:
    explicit IndexIteration(const Shape& shape, std::span<const size_t> order)
        : m_extents(shape.dimensions().begin(), shape.dimensions().end()),
          m_axes(validatedIndexOrder(shape.rank(), order)),
          m_count(shape.elementCount()) {}

    size_t count() const {
        return m_count;
    }
    std::span<const size_t> axes() const {
        return m_axes;
    }

    void coordinates(size_t index, std::span<size_t> result) const noexcept {
        assert(result.size() == m_extents.size());
        assert(index < m_count);
        for (auto axis = m_axes.rbegin(); axis != m_axes.rend(); ++axis) {
            result[*axis] = index % m_extents[*axis];
            index /= m_extents[*axis];
        }
    }

    size_t linearIndex(std::span<const size_t> indices) const noexcept {
        assert(validCoordinates(indices));
        size_t result = 0;
        for (size_t axis : m_axes) result = result * m_extents[axis] + indices[axis];
        return result;
    }

    bool advance(std::span<size_t> indices) const noexcept {
        assert(validCoordinates(indices));
        for (auto axis = m_axes.rbegin(); axis != m_axes.rend(); ++axis) {
            if (++indices[*axis] < m_extents[*axis]) return true;
            indices[*axis] = 0;
        }
        return false;
    }

   private:
    bool validCoordinates(std::span<const size_t> indices) const noexcept {
        if (indices.size() != m_extents.size() || m_count == 0) return false;
        for (size_t axis = 0; axis < indices.size(); ++axis)
            if (indices[axis] >= m_extents[axis]) return false;
        return true;
    }

    std::vector<size_t> m_extents;
    std::vector<size_t> m_axes;
    size_t m_count;
};

// Tensor construction validates elementBounds and storage once. Unsigned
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
