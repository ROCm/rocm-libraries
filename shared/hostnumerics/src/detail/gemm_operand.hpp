// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <bit>
#include <cstdint>
#include <optional>
#include <span>
#include <type_traits>
#include <vector>

#include <roc/hostnumerics/operation_types.hpp>

#include "reference_arithmetic.hpp"
#include "runtime_tensor_io.hpp"

namespace roc::hostnumerics::detail {
inline bool requiresGemmOperandTransform(ScalarType storageType,
                                         std::optional<ScalarType> computeType,
                                         ScalarType arithmeticType, std::span<const Tensor> scales,
                                         MathMode mode) {
    // Unscaled inputs only need rounding for a distinct intermediate type.
    return !scales.empty() || mode != MathMode::Default ||
           (computeType && *computeType != storageType && *computeType != arithmeticType);
}

template <typename Accumulator>
class GemmOperandReader {
   public:
    GemmOperandReader(const Tensor& operand, std::optional<ScalarType> computeType,
                      std::span<const Tensor> scales, bool conjugate, MathMode mode);

    template <typename Multiply>
    void loadBlock(size_t rowBase, size_t columnBase, size_t rows, size_t columns,
                   std::span<Accumulator> destination, const Multiply& multiply) const {
        m_decode(m_operand, rowBase, columnBase, rows, columns, destination);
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

    using DecodeBlock = void (*)(const Tensor&, size_t, size_t, size_t, size_t,
                                 std::span<Accumulator>);
    Tensor m_operand;
    DecodeBlock m_decode;
    RuntimeQuantizer<Accumulator> m_quantize;
    std::vector<RuntimeMatrixReader<Accumulator>> m_scales;
    bool m_conjugate;
    MathMode m_mode;
    bool m_transform;
};
}  // namespace roc::hostnumerics::detail
