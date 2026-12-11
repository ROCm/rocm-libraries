// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstddef>
#include <utility>

#include <roc/hostnumerics/shape.hpp>

#include "checked_arithmetic.hpp"

namespace roc::hostnumerics::detail {
// The caller validates the rank and axis before constructing the block geometry.
struct ScaleBlocking {
    size_t blockAxis;
    size_t blockSize;
    size_t blockedExtent;
    size_t freeExtent;
    size_t blockCount;
    size_t scaleCount;

    ScaleBlocking(const Shape& shape, size_t axis, size_t size)
        : blockAxis(axis),
          blockSize(size),
          blockedExtent(shape[axis]),
          freeExtent(shape[1 - axis]),
          blockCount(detail::ceilDivide(blockedExtent, blockSize)),
          scaleCount(
              detail::checkedMultiply(blockCount, freeExtent, "Block scale count overflow.")) {}

    std::pair<size_t, size_t> blockAndFreeCoordinate(size_t scaleIndexValue) const {
        if (blockAxis == 0) return {scaleIndexValue % blockCount, scaleIndexValue / blockCount};
        return {scaleIndexValue / freeExtent, scaleIndexValue % freeExtent};
    }

    std::pair<size_t, size_t> coordinates(size_t alongBlockAxis, size_t freeCoordinate) const {
        if (blockAxis == 0) return {alongBlockAxis, freeCoordinate};
        return {freeCoordinate, alongBlockAxis};
    }

    std::pair<size_t, size_t> dataCoordinates(size_t block, size_t freeCoordinate,
                                              size_t offsetInBlock) const {
        return coordinates(block * blockSize + offsetInBlock, freeCoordinate);
    }

    size_t blockElementCount(size_t block) const {
        return std::min(blockSize, blockedExtent - block * blockSize);
    }

    Shape scaleShape() const {
        if (blockAxis == 0) return Shape{blockCount, freeExtent};
        return Shape{freeExtent, blockCount};
    }

    Shape mxScaleShape() const {
        return blockAxis == 0 ? Shape{freeExtent, blockCount} : Shape{blockCount, freeExtent};
    }
};
}  // namespace roc::hostnumerics::detail
