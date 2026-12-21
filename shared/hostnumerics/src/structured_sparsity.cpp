// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "detail/index_iteration.hpp"
#include "detail/prepared_scalar_storage.hpp"
#include "detail/structured_sparsity_byte_aligned.hpp"
#include "detail/structured_sparsity_plan.hpp"
#include "detail/threading.hpp"
#include "detail/two_of_four_metadata.hpp"

namespace roc::hostnumerics {
detail::StructuredSparsityWorkCounts applyStructuredSparsityInvocation(
    const detail::StructuredSparsityInvocation& problem, StructuredSparsitySliceRange sliceRange) {
    const detail::StructuredSparsityPlan plan = detail::validateStructuredSparsityRequest(problem);
    const auto [firstSlice, endSlice] =
        detail::validateStructuredSparsitySliceRange(plan, sliceRange);
    if (problem.input.elementCount() == 0) return {};
    const bool completeRange = firstSlice == 0 && endSlice == plan.lineCount;
    const bool independentOutputs =
        detail::hasProvablyIndependentElements(problem.pruned) &&
        detail::hasProvablyIndependentElements(problem.compressed) &&
        (!problem.retainedIndices ||
         detail::hasProvablyIndependentElements(*problem.retainedIndices)) &&
        (!problem.twoOfFourMetadata ||
         detail::hasProvablyIndependentElements(*problem.twoOfFourMetadata));
    const size_t work = detail::saturatedProduct(
        detail::saturatedProduct(plan.lineCount, plan.groupsPerLine), problem.pattern.groupSize);
    const size_t chunkCount =
        completeRange && independentOutputs
            ? std::min(plan.lineCount,
                       static_cast<size_t>(detail::operationThreadCount(work, 500'000)))
            : 1;
    if (chunkCount > 1) {
        std::vector<detail::StructuredSparsityWorkCounts> partialRuns(chunkCount);
        detail::forEachParallelIndex(chunkCount, work, true, 1, [&](size_t chunk) {
            const auto [chunkFirst, chunkEnd] =
                detail::evenlyPartitionedRange(plan.lineCount, chunkCount, chunk);
            partialRuns[chunk] = applyStructuredSparsityInvocation(
                problem, {.firstSlice = chunkFirst, .sliceCount = chunkEnd - chunkFirst});
        });

        detail::StructuredSparsityWorkCounts combined;
        for (const detail::StructuredSparsityWorkCounts& partial : partialRuns) {
            combined.groupsProcessed += partial.groupsProcessed;
            combined.inputElementsVisited += partial.inputElementsVisited;
            combined.prunedElementsWritten += partial.prunedElementsWritten;
            combined.compressedElementsWritten += partial.compressedElementsWritten;
            combined.retainedIndicesWritten += partial.retainedIndicesWritten;
            combined.metadataBytesWritten += partial.metadataBytesWritten;
        }
        return combined;
    }
    if (const auto fastRun =
            detail::runTwoOfFourByteAlignedIfSupported(problem, plan, firstSlice, endSlice))
        return *fastRun;
    const size_t axis = problem.pattern.axis;
    const size_t groupSize = problem.pattern.groupSize;
    const size_t retainedElements = problem.pattern.retainedElements;

    std::vector<size_t> inputCoordinates(problem.input.shape().rank(), 0);
    std::vector<bool> retained(groupSize, false);
    const ptrdiff_t inputAxisStride = problem.input.layout().strides()[axis];
    const ptrdiff_t prunedAxisStride = problem.pruned.layout().strides()[axis];
    const ptrdiff_t compressedAxisStride = problem.compressed.layout().strides()[axis];
    const ptrdiff_t retainedIndexAxisStride =
        problem.retainedIndices ? problem.retainedIndices->layout().strides()[axis] : 0;
    const ptrdiff_t metadataAxisStride =
        problem.twoOfFourMetadata ? problem.twoOfFourMetadata->layout().strides()[axis] : 0;

    for (size_t line = firstSlice; line < endSlice; ++line) {
        detail::coordinatesForLine(line, problem.input.shape(), axis, problem.indexOrder.entries(),
                                   inputCoordinates);
        const ptrdiff_t inputBase =
            detail::preparedElementOffset(problem.input.layout(), inputCoordinates);
        const ptrdiff_t prunedBase =
            detail::preparedElementOffset(problem.pruned.layout(), inputCoordinates);
        const ptrdiff_t compressedBase =
            detail::preparedElementOffset(problem.compressed.layout(), inputCoordinates);
        const ptrdiff_t retainedIndexBase =
            problem.retainedIndices
                ? detail::preparedElementOffset(problem.retainedIndices->layout(), inputCoordinates)
                : 0;
        const ptrdiff_t metadataBase =
            problem.twoOfFourMetadata ? detail::preparedElementOffset(
                                            problem.twoOfFourMetadata->layout(), inputCoordinates)
                                      : 0;

        for (size_t group = 0; group < plan.groupsPerLine; ++group) {
            const size_t groupLinearIndex = line * plan.groupsPerLine + group;
            const std::vector<size_t>& retainedPositions =
                detail::retainedPositionsForGroup(problem, plan, groupLinearIndex);
            std::fill(retained.begin(), retained.end(), false);
            for (const size_t position : retainedPositions) retained[position] = true;

            for (size_t retainedIndex = 0; retainedIndex < retainedElements; ++retainedIndex) {
                const size_t position = retainedPositions[retainedIndex];
                const ptrdiff_t sourceOffset =
                    inputBase +
                    static_cast<ptrdiff_t>(group * groupSize + position) * inputAxisStride;
                const ptrdiff_t compressedOffset =
                    compressedBase +
                    static_cast<ptrdiff_t>(group * retainedElements + retainedIndex) *
                        compressedAxisStride;
                detail::copyEncodedElement(
                    problem.input.type(), problem.input.rawEncodedBackingStorage(), sourceOffset,
                    problem.compressed.rawEncodedBackingStorage(), compressedOffset);
                if (problem.retainedIndices) {
                    const ptrdiff_t retainedIndexOffset =
                        retainedIndexBase +
                        static_cast<ptrdiff_t>(group * retainedElements + retainedIndex) *
                            retainedIndexAxisStride;
                    detail::preparedEncodeScalarKnown<detail::ScalarTag<ScalarType::UInt8>>(
                        problem.retainedIndices->rawEncodedBackingStorage(), retainedIndexOffset,
                        static_cast<uint8_t>(position));
                }
            }

            if (problem.twoOfFourMetadata) {
                const uint8_t nibble =
                    detail::twoOfFourMetadataNibble(static_cast<uint8_t>(retainedPositions[0]),
                                                    static_cast<uint8_t>(retainedPositions[1]));
                const ptrdiff_t metadataOffset =
                    metadataBase + static_cast<ptrdiff_t>(group / 2) * metadataAxisStride;
                if (group % 2 == 0) {
                    detail::preparedEncodeScalarKnown<detail::ScalarTag<ScalarType::UInt8>>(
                        problem.twoOfFourMetadata->rawEncodedBackingStorage(), metadataOffset,
                        nibble);
                } else {
                    const uint8_t previous =
                        detail::preparedDecodeScalarKnown<detail::ScalarTag<ScalarType::UInt8>,
                                                          uint8_t>(
                            problem.twoOfFourMetadata->rawEncodedBackingStorage(), metadataOffset);
                    detail::preparedEncodeScalarKnown<detail::ScalarTag<ScalarType::UInt8>>(
                        problem.twoOfFourMetadata->rawEncodedBackingStorage(), metadataOffset,
                        static_cast<uint8_t>(previous | static_cast<uint8_t>(nibble << 4)));
                }
            }

            for (size_t position = 0; position < groupSize; ++position) {
                const ptrdiff_t sourceOffset =
                    inputBase +
                    static_cast<ptrdiff_t>(group * groupSize + position) * inputAxisStride;
                const ptrdiff_t prunedOffset =
                    prunedBase +
                    static_cast<ptrdiff_t>(group * groupSize + position) * prunedAxisStride;
                if (retained[position]) {
                    detail::copyEncodedElement(
                        problem.input.type(), problem.input.rawEncodedBackingStorage(),
                        sourceOffset, problem.pruned.rawEncodedBackingStorage(), prunedOffset);
                } else {
                    detail::zeroEncodedElement(problem.pruned.type(),
                                               problem.pruned.rawEncodedBackingStorage(),
                                               prunedOffset);
                }
            }
        }
    }

    const size_t slices = endSlice - firstSlice;
    const size_t groups = slices * plan.groupsPerLine;
    return {
        .groupsProcessed = groups,
        .inputElementsVisited = groups * groupSize,
        .prunedElementsWritten = groups * groupSize,
        .compressedElementsWritten = groups * retainedElements,
        .retainedIndicesWritten = problem.retainedIndices ? groups * retainedElements : 0,
        .metadataBytesWritten =
            problem.twoOfFourMetadata ? slices * ((plan.groupsPerLine + 1) / 2) : 0,
    };
}

void applyStructuredSparsityInto(Tensor input, StructuredSparseTensor outputs,
                                 StructuredSparsityPattern pattern,
                                 StructuredSparsitySliceRange sliceRange) {
    detail::StructuredSparsitySpecification specification(
        std::move(input), std::move(pattern),
        {.retainedIndices = outputs.retainedIndices.has_value(),
         .twoOfFourMetadata = outputs.twoOfFourMetadata.has_value()});
    detail::StructuredSparsityInvocation invocation(std::move(specification), std::move(outputs));
    (void)applyStructuredSparsityInvocation(invocation, sliceRange);
}

StructuredSparseTensor applyStructuredSparsity(Tensor input, StructuredSparsityPattern pattern,
                                               StructuredSparsityOutputOptions outputOptions) {
    const detail::StructuredSparsitySpecification specification(input, pattern, outputOptions);
    const detail::StructuredSparsityPlan plan =
        detail::validateStructuredSparsityProblem(specification);
    Tensor pruned(input.type(), input.shape());
    Tensor compressed(input.type(), plan.compressedShape);
    std::optional<Tensor> retainedIndices;
    std::optional<Tensor> twoOfFourMetadata;
    if (outputOptions.retainedIndices)
        retainedIndices.emplace(ScalarType::UInt8, plan.compressedShape);
    if (outputOptions.twoOfFourMetadata)
        twoOfFourMetadata.emplace(ScalarType::UInt8, *plan.metadataShape);
    StructuredSparseTensor outputs{
        .pruned = std::move(pruned),
        .compressed = std::move(compressed),
        .retainedIndices = std::move(retainedIndices),
        .twoOfFourMetadata = std::move(twoOfFourMetadata),
    };
    applyStructuredSparsityInto(std::move(input), outputs, std::move(pattern), {});
    return outputs;
}

}  // namespace roc::hostnumerics
