// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <optional>
#include <span>
#include <utility>

#include <roc/hostnumerics/structured_sparsity.hpp>

namespace roc::hostnumerics::detail {
struct StructuredSparsityPlan {
    StructuredSparsityPlan(Tensor inputTensor, StructuredSparsityPattern sparsityPattern,
                           Permutation order, StructuredSparsityOutputOptions outputs);

    bool isTwoOfFour() const {
        return pattern.groupSize == 4 && pattern.retainedElements == 2;
    }

    void validateDestinations(const StructuredSparseTensor& outputs) const;
    std::pair<size_t, size_t> sliceBounds(StructuredSparsitySliceRange range) const;

    Tensor input;
    StructuredSparsityPattern pattern;
    Permutation indexOrder;
    Shape compressedShape;
    std::optional<Shape> metadataShape;
    size_t groupsPerLine;
    size_t lineCount;
    int positionSetCount = 1;
};

void selectRandomPositions(size_t groupSize, int positionSetCount, size_t rank,
                           std::span<size_t> positions);
}  // namespace roc::hostnumerics::detail
