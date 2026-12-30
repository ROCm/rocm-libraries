// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <array>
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
    explicit GemmOperandReader(const Tensor& operand,
                               std::optional<ScalarType> computeType = std::nullopt,
                               std::span<const Tensor> scales = {}, bool conjugate = false,
                               MathMode mode = MathMode::Default);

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
        if constexpr (isComplexScalar<Accumulator>) {
            // A real compute type guarantees a real operand and real factors.
            // Complex multiplication would introduce 0 * infinity in the imaginary part.
            if (m_realCompute) {
                auto real = value.real();
                for (const auto& scale : m_scales) real *= scale(row, column).real();
                return m_quantize(Accumulator{real});
            }
        }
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
    bool m_realCompute;
    MathMode m_mode;
    bool m_transform;
};

inline constexpr size_t reductionBlockElements = 64;
inline constexpr size_t minimumDotWorkPerThread = 16'384;

// A selected output needs one row and one column. Decode each block once
// and keep the caller's arithmetic in reduction order.
template <typename T, typename Multiply, typename Add>
T gemmDotProduct(const GemmOperandReader<T>& a, const GemmOperandReader<T>& b, size_t row,
                 size_t column, size_t begin, size_t end, const Multiply& multiply,
                 const Add& add) {
    T sum = T(0);
    std::array<T, reductionBlockElements> left, right;
    while (begin < end) {
        const size_t count = std::min(reductionBlockElements, end - begin);
        const std::span<T> aBlock(left.data(), count);
        const std::span<T> bBlock(right.data(), count);
        a.loadBlock(row, begin, 1, count, aBlock, multiply);
        b.loadBlock(begin, column, count, 1, bBlock, multiply);
        for (size_t k = 0; k < count; ++k) {
            const T product = multiply(aBlock[k], bBlock[k]);
            sum = add(sum, product);
        }
        begin += count;
    }
    return sum;
}
}  // namespace roc::hostnumerics::detail
