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
// rounded to Float16, BFloat16 or Float32 at the store.
[[nodiscard]] Tensor dequantizeBlocks(const Tensor& data, const Tensor& scales, size_t blockAxis,
                                      size_t blockSize, ScalarType outputType,
                                      const std::optional<Tensor>& zeroPoints = std::nullopt);
}  // namespace roc::hostnumerics
