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
    // Both buffers start with zero bits. Data and E4M3, E5M3 and E8M0Zero scales
    // decode them as zero; E8M0 decodes them as 2^-127, its smallest scale.
    // A partial final block has its own scale. For example, shape [3, 2] with
    // leading dimension 5, block axis 0 and block size 2 has five bytes of
    // Float4E2M1 data and scale shape [2, 2]. MxTutorial in mx_storage_test.cpp
    // fills such an operand.
    //
    // Data types Float4E2M1, Float6E2M3, Float6E3M2, Float8E4M3 and Float8E5M2
    // accept E8M0 or E8M0Zero scales; Float4E2M1 also accepts E4M3 or E5M3.
    // Throws std::runtime_error if the shape is not rank two, blockAxis exceeds
    // 1, blockSize is zero, the leading dimension is less than the row count,
    // the type pair is unsupported, or the storage size overflows.
    static MxTensor allocate(Shape shape, ScalarType dataType, ScalarType scaleType,
                             std::optional<ptrdiff_t> leadingDimension, size_t blockAxis,
                             size_t blockSize);
};
}  // namespace roc::hostnumerics
