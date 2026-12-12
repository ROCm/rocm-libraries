// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <optional>

#include <roc/hostnumerics/tensor.hpp>

namespace roc::hostnumerics {
// Decode a rank-two matrix of integer or floating-point codes of at most eight bits.
// Consecutive blockSize elements along blockAxis share one scale. The scale matrix has
// the same axes as data, with the blocked extent rounded up to a count of blocks.
// Optional zero points use the data type and broadcast to the scale shape.
//
// Compute (value - zeroPoint) * scale in Float32 (default zero point 0). Scales are
// floating-point values of at most 32 bits. The result has compact columns and is
// rounded to Float16, BFloat16 or Float32 at the store. Throws std::runtime_error for
// any other rank, axis, block size, type or scale shape.
//
// For example, UInt4 data [[0, 7, 15]] with block axis 1, block size 2, scales [[2, 0.5]]
// and zero point 8 decodes to [[-16, -2, 3.5]]. BlockDequantizationTutorial in
// block_dequantization_test.cpp checks this example.
[[nodiscard]] Tensor dequantizeBlocks(const Tensor& data, const Tensor& scales, size_t blockAxis,
                                      size_t blockSize, ScalarType outputType,
                                      const std::optional<Tensor>& zeroPoints = std::nullopt);
}  // namespace roc::hostnumerics
