// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <optional>

#include <roc/hostnumerics/tensor.hpp>

namespace roc::hostnumerics {
struct MxTensor {
    // Packed values and their natural block scales. For a data coordinate
    // (row, column), the scale coordinate is (column, row / blockSize) when
    // blockAxis is 0, or (column / blockSize, row) when blockAxis is 1.
    Tensor data;
    Tensor scales;
    size_t blockAxis;
    size_t blockSize;

    // Allocate both tensors for independently supplied values and scales. Data has
    // strides {1, leadingDimension} and includes padding through its final column.
    // A missing leading dimension uses the row count.
    // Both buffers start with zero bits (E8M0 code zero is its smallest scale).
    static MxTensor allocate(Shape shape, ScalarType dataType, ScalarType scaleType,
                             std::optional<ptrdiff_t> leadingDimension, size_t blockAxis,
                             size_t blockSize);
};
}  // namespace roc::hostnumerics
