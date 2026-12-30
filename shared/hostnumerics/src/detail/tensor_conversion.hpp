// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <span>

#include <roc/hostnumerics/permutation.hpp>
#include <roc/hostnumerics/tensor.hpp>

namespace roc::hostnumerics::detail {
// Copies or converts encoded elements between two layouts, one block at a time.
class TensorConversion {
   public:
    TensorConversion(const Tensor& source, Tensor destination,
                     const ScalarConversionOptions& options);

    void copyAll() const;

   private:
    void copyBlock(size_t block) const;

    using CopyRangeFunction = void (*)(std::span<const std::byte> sourceStorage,
                                       ptrdiff_t sourceOffset, ptrdiff_t sourceStride,
                                       std::span<std::byte> destinationStorage,
                                       ptrdiff_t destinationOffset, ptrdiff_t destinationStride,
                                       size_t count, const ScalarConversionOptions& options);

    enum class Traversal {
        Linear,
        TiledMatrix,
        General,
    };

    Tensor m_source;
    Tensor m_destination;
    ScalarConversionOptions m_options;
    CopyRangeFunction m_copyRange = nullptr;
    Traversal m_traversal = Traversal::General;
    Permutation m_indexOrder = Permutation::identity(0);
    bool m_sourceFirstDimensionFastest = false;
    size_t m_blockCount = 0;
    size_t m_tileExtent = 0;
};
}  // namespace roc::hostnumerics::detail
