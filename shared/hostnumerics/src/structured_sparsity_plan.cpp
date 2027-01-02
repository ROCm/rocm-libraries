// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "detail/structured_sparsity_plan.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "detail/reference_validation.hpp"

namespace roc::hostnumerics::detail {
namespace {
// indexedUniformInteger numbers sets with an int. Check the count before
// generating any positions, even if the tensor has no lines.
int countPositionSets(size_t groupSize, size_t retained) {
    const size_t steps = std::min(retained, groupSize - retained);
    if (steps == 0) return 1;

    constexpr auto maximum = std::numeric_limits<int>::max();
    uint64_t count = 1;
    for (size_t i = 1; i <= steps; ++i) {
        // After the first step both factors are bounded by INT_MAX.
        count = count * (groupSize - i + 1) / i;
        if (count > maximum)
            throw std::runtime_error("Structured sparsity has too many retained-position sets.");
    }
    return static_cast<int>(count);
}
}  // namespace

void selectRandomPositions(size_t groupSize, int positionSetCount, size_t rank,
                           std::span<size_t> positions) {
    // Sets are ordered by their largest differing position. Of the C(m,n)
    // remaining sets, the first C(m-1,n) omit position m-1.
    uint64_t count = static_cast<uint64_t>(positionSetCount);
    size_t needed = positions.size();
    for (size_t m = groupSize; needed > 1; --m) {
        const uint64_t withoutLast = count * (m - needed) / m;
        if (rank < withoutLast) {
            count = withoutLast;
        } else {
            positions[--needed] = m - 1;
            rank -= withoutLast;
            count -= withoutLast;
        }
    }
    positions[0] = rank;
}

StructuredSparsityPlan::StructuredSparsityPlan(Tensor inputTensor,
                                               StructuredSparsityPattern sparsityPattern,
                                               Permutation order,
                                               StructuredSparsityOutputOptions outputs)
    : input(std::move(inputTensor)),
      pattern(std::move(sparsityPattern)),
      indexOrder(std::move(order)) {
    validateShapeOrder(indexOrder, input.shape().rank());
    const Shape& inputShape = input.shape();
    if (inputShape.rank() == 0)
        throw std::runtime_error("Structured sparsity requires a rank-one or higher tensor.");
    if (pattern.axis >= inputShape.rank())
        throw std::runtime_error("Structured sparsity axis exceeds tensor rank.");
    if (pattern.groupSize == 0)
        throw std::runtime_error("Structured sparsity group size must be nonzero.");
    if (pattern.retainedElements == 0 || pattern.retainedElements > pattern.groupSize)
        throw std::runtime_error(
            "Structured sparsity retained-element count must be in [1, group size].");
    if (outputs.retainedIndices && pattern.groupSize > 256)
        throw std::runtime_error(
            "Structured sparsity UInt8 retained indices require group size at most 256.");
    if (inputShape[pattern.axis] % pattern.groupSize != 0)
        throw std::runtime_error(
            "Structured sparsity axis extent must be divisible by group size.");
    const ScalarType inputType = input.type();
    if (inputType == ScalarType::E4M3 || inputType == ScalarType::E5M3 ||
        inputType == ScalarType::E8M0 || inputType == ScalarType::E8M0Zero)
        throw std::runtime_error("Structured sparsity input has an unsupported scalar type.");

    std::vector<size_t> compressedDimensions(inputShape.dimensions().begin(),
                                             inputShape.dimensions().end());
    groupsPerLine = inputShape[pattern.axis] / pattern.groupSize;
    // Each group retains at most its original extent.
    compressedDimensions[pattern.axis] = groupsPerLine * pattern.retainedElements;
    compressedShape = Shape(std::move(compressedDimensions));

    if (outputs.twoOfFourMetadata) {
        if (!isTwoOfFour())
            throw std::runtime_error(
                "Two-of-four metadata output requires a two-of-four sparsity pattern.");
        std::vector<size_t> metadataDimensions(inputShape.dimensions().begin(),
                                               inputShape.dimensions().end());
        metadataDimensions[pattern.axis] = (groupsPerLine + 1) / 2;
        metadataShape.emplace(std::move(metadataDimensions));
    }

    lineCount = input.elementCount() == 0 ? 0 : input.elementCount() / inputShape[pattern.axis];
    if (auto* fixed = std::get_if<FixedStructuredSparsitySelection>(&pattern.selection)) {
        auto& positions = fixed->positions;
        if (positions.size() != pattern.retainedElements)
            throw std::runtime_error(
                "Structured sparsity fixed-position count does not match retained elements.");
        std::sort(positions.begin(), positions.end());
        if (std::adjacent_find(positions.begin(), positions.end()) != positions.end())
            throw std::runtime_error("Structured sparsity fixed positions must be unique.");
        if (positions.back() >= pattern.groupSize)
            throw std::runtime_error("Structured sparsity fixed position exceeds group size.");
    } else {
        positionSetCount = countPositionSets(pattern.groupSize, pattern.retainedElements);
    }
}

void StructuredSparsityPlan::validateDestinations(const StructuredSparseTensor& outputs) const {
    const auto& [pruned, compressed, retainedIndices, twoOfFourMetadata] = outputs;
    if (pruned.type() != input.type() || compressed.type() != input.type())
        throw std::runtime_error(
            "Structured sparsity input, pruned, and compressed scalar types must match.");
    if (pruned.shape() != input.shape())
        throw std::runtime_error("Structured sparsity pruned tensor shape mismatch.");
    if (compressed.shape() != compressedShape)
        throw std::runtime_error("Structured sparsity compressed tensor shape mismatch.");
    if (retainedIndices) {
        if (retainedIndices->type() != ScalarType::UInt8)
            throw std::runtime_error("Structured sparsity retained indices must use UInt8.");
        if (retainedIndices->shape() != compressedShape)
            throw std::runtime_error("Structured sparsity retained-index tensor shape mismatch.");
    }
    if (twoOfFourMetadata) {
        if (twoOfFourMetadata->type() != ScalarType::UInt8)
            throw std::runtime_error("Two-of-four metadata output must use UInt8.");
        if (twoOfFourMetadata->shape() != *metadataShape)
            throw std::runtime_error("Structured sparsity two-of-four metadata shape mismatch.");
    }
    const bool inputPrunedOverlap = tensorStorageRangesOverlap(input, pruned);
    const bool exactInPlace =
        input.rawEncodedBackingStorage().data() == pruned.rawEncodedBackingStorage().data() &&
        input.layout() == pruned.layout();
    if (inputPrunedOverlap && !exactInPlace)
        throw std::runtime_error(
            "In-place structured sparsity requires identical input and pruned layouts.");
    rejectOverlappingTensorStorage(
        input, compressed, "Structured sparsity compressed output overlaps the input storage.");
    rejectOverlappingTensorStorage(
        pruned, compressed, "Structured sparsity compressed output overlaps the pruned storage.");
    if (retainedIndices) {
        rejectOverlappingTensorStorage(
            input, *retainedIndices,
            "Structured sparsity retained indices overlap the input storage.");
        rejectOverlappingTensorStorage(
            pruned, *retainedIndices,
            "Structured sparsity retained indices overlap the pruned storage.");
        rejectOverlappingTensorStorage(
            compressed, *retainedIndices,
            "Structured sparsity retained indices overlap the compressed storage.");
    }
    if (twoOfFourMetadata) {
        rejectOverlappingTensorStorage(input, *twoOfFourMetadata,
                                       "Structured sparsity metadata overlaps the input storage.");
        rejectOverlappingTensorStorage(pruned, *twoOfFourMetadata,
                                       "Structured sparsity metadata overlaps the pruned storage.");
        rejectOverlappingTensorStorage(
            compressed, *twoOfFourMetadata,
            "Structured sparsity metadata overlaps the compressed storage.");
        if (retainedIndices)
            rejectOverlappingTensorStorage(
                *retainedIndices, *twoOfFourMetadata,
                "Structured sparsity metadata overlaps the retained-index storage.");
    }
}

std::pair<size_t, size_t> StructuredSparsityPlan::sliceBounds(
    StructuredSparsitySliceRange range) const {
    if (range.firstSlice > lineCount)
        throw std::runtime_error(
            "Structured sparsity first slice exceeds the available slice count.");
    if (!range.sliceCount) return {range.firstSlice, lineCount};
    if (*range.sliceCount > lineCount - range.firstSlice)
        throw std::runtime_error(
            "Structured sparsity slice range exceeds the available slice count.");
    return {range.firstSlice, range.firstSlice + *range.sliceCount};
}

}  // namespace roc::hostnumerics::detail
