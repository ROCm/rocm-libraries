// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <bit>
#include <cstdint>
#include <optional>
#include <span>
#include <type_traits>
#include <vector>

#include "runtime_tensor_io.hpp"

namespace roc::hostnumerics::detail {
inline bool requiresInputQuantization(ScalarType storageType,
                                      const std::optional<ScalarType>& computeType,
                                      ScalarType arithmeticType) {
    // An unscaled operand only needs rounding for a distinct intermediate type.
    return computeType && *computeType != storageType && *computeType != arithmeticType;
}

inline bool requiresGemmOperandTransform(ScalarType storageType,
                                         std::optional<ScalarType> computeType,
                                         ScalarType arithmeticType, std::span<const Tensor> scales,
                                         MathMode mode) {
    return !scales.empty() || mode != MathMode::Default ||
           requiresInputQuantization(storageType, computeType, arithmeticType);
}

template <typename Accumulator>
class GemmOperandReader {
   public:
    GemmOperandReader(const Tensor& operand, std::optional<ScalarType> computeType,
                      std::span<const Tensor> scales, bool conjugate, MathMode mode)
        : m_block(operand),
          m_quantize(computeType),
          m_conjugate(conjugate),
          m_mode(mode),
          m_transform(conjugate ||
                      requiresGemmOperandTransform(operand.type(), computeType,
                                                   nativeScalarType<Accumulator>, scales, mode)) {
        m_scales.reserve(scales.size());
        for (const Tensor& scale : scales)
            m_scales.emplace_back(scale.broadcastTo(operand.shape()));
    }

    template <typename Multiply>
    void loadBlock(size_t rowBase, size_t columnBase, size_t rows, size_t columns,
                   std::span<Accumulator> destination, const Multiply& multiply) const {
        // Both paths decode a tile once. The caller already provides its scratch space.
        m_block.load(rowBase, columnBase, rows, columns, destination);
        if (!m_transform) return;
        for (size_t row = 0; row < rows; ++row)
            for (size_t column = 0; column < columns; ++column) {
                auto& value = destination[row * columns + column];
                value = transform(value, rowBase + row, columnBase + column, multiply);
            }
    }

   private:
    // The accumulator's multiplication policy applies to each scale, in order.
    // Even when compute and storage types match, scaling can require rounding again.
    template <typename Multiply>
    Accumulator transform(Accumulator value, size_t row, size_t column,
                          const Multiply& multiply) const {
        value = conjugateIfNeeded(value, m_conjugate);
        for (const auto& scale : m_scales) value = multiply(value, scale(row, column));
        value = m_quantize(value);
        if constexpr (std::is_same_v<Accumulator, float>) {
            if (m_mode == MathMode::XFloat32)
                value = std::bit_cast<float>(std::bit_cast<uint32_t>(value) & 0xffffe000U);
        }
        return value;
    }

    RuntimeMatrixBlockReader<Accumulator> m_block;
    RuntimeQuantizer<Accumulator> m_quantize;
    std::vector<RuntimeMatrixReader<Accumulator>> m_scales;
    bool m_conjugate;
    MathMode m_mode;
    bool m_transform;
};
}  // namespace roc::hostnumerics::detail
