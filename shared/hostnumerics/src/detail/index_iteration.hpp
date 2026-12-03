// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cassert>
#include <limits>
#include <numeric>
#include <roc/hostnumerics/layout.hpp>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace roc::hostnumerics::detail {
inline std::vector<size_t> validatedIndexOrder(size_t rank, std::span<const size_t> order) {
    if (order.size() != rank)
        throw std::runtime_error("Tensor index order rank does not match shape rank.");
    const Permutation permutation(order);
    return std::vector<size_t>(permutation.begin(), permutation.end());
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
}  // namespace roc::hostnumerics::detail
