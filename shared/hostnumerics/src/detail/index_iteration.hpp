// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cassert>
#include <cstddef>
#include <limits>
#include <span>
#include <type_traits>

#include <roc/hostnumerics/layout.hpp>

namespace roc::hostnumerics::detail {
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
