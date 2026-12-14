// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <optional>

#include <roc/hostnumerics/tensor.hpp>

namespace roc::hostnumerics {
// Decode a rank-two matrix of integer or floating-point codes of at most eight bits.
// Blocks of up to blockSize consecutive elements along blockAxis share one scale.
// The scale shape matches the data shape except on blockAxis, where the extent is
// ceil(dataExtent / blockSize). Optional zero points must have the same ScalarType
// as data and a shape broadcastable to scales.shape().
//
// Compute (value - zeroPoint) * scale in Float32 (default zero point 0). Scales are
// floating-point values of at most 32 bits. The result has compact columns and is
// stored as Float16, BFloat16 or Float32. Throws std::runtime_error for
// any other rank, axis, block size, type or scale shape.
//
// For example, UInt4 data [[0, 7, 15]] with block axis 1 and block size 2 uses scales
// of shape [1, ceil(3 / 2)] = [1, 2]. Scales [[2, 0.5]] and a UInt4 zero point of 8
// give [[-16, -2, 3.5]].
[[nodiscard]] Tensor dequantizeBlocks(const Tensor& data, const Tensor& scales, size_t blockAxis,
                                      size_t blockSize, ScalarType outputType,
                                      const std::optional<Tensor>& zeroPoints = std::nullopt);
}  // namespace roc::hostnumerics
