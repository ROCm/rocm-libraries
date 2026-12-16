// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>

#include <roc/hostnumerics/shape.hpp>

#include "checked_arithmetic.hpp"

namespace roc::hostnumerics::detail {
// The caller validates the rank and axis before constructing the block geometry.
struct ScaleBlocking {
    size_t blockAxis;
    size_t freeExtent;
    size_t blockCount;

    ScaleBlocking(const Shape& shape, size_t axis, size_t size)
        : blockAxis(axis),
          freeExtent(shape[1 - axis]),
          blockCount(detail::ceilDivide(shape[axis], size)) {}

    Shape mxScaleShape() const {
        return blockAxis == 0 ? Shape{freeExtent, blockCount} : Shape{blockCount, freeExtent};
    }
};
}  // namespace roc::hostnumerics::detail
