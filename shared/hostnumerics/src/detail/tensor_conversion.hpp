// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <optional>
#include <span>

#include <roc/hostnumerics/tensor.hpp>

#include "index_iteration.hpp"

namespace roc::hostnumerics::detail {
using CopyConvertedRangeFunction = void (*)(std::span<const std::byte>, StridedOffsets,
                                            std::span<std::byte>, StridedOffsets, size_t,
                                            const ScalarConversionOptions&);

// Canonical implementation plan for elementwise Tensor copies and conversions.
// Tensor owns the public NumPy-like allocation API; internal consumers may execute
// independent plan blocks in parallel without reimplementing traversal or codecs.
class TensorConversion {
   public:
    TensorConversion(const Tensor& source, Tensor destination,
                     const ScalarConversionOptions& options);

    size_t elementCount() const;
    size_t blockCount() const;
    bool canParallelize() const;

    // Blocks may execute concurrently only when canParallelize() is true.
    void copyBlock(size_t block) const;
    void copyAll() const;

   private:
    enum class Traversal {
        Linear,
        TiledMatrix,
        General,
    };

    Tensor m_source;
    Tensor m_destination;
    ScalarConversionOptions m_options;
    CopyConvertedRangeFunction m_copyRange = nullptr;
    Traversal m_traversal = Traversal::General;
    std::optional<Permutation> m_indexOrder;
    bool m_sourceFirstDimensionFastest = false;
    size_t m_blockCount = 0;
    size_t m_tileExtent = 0;
};
}  // namespace roc::hostnumerics::detail
