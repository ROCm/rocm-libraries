// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

#include <roc/hostnumerics/comparison.hpp>
#include <roc/hostnumerics/gemm.hpp>

#include "gemm_test_adapter.hpp"
#include "test_support.hpp"

using roc::hostnumerics::test::truncateAndWrap;

#pragma once

namespace blocked_backend_test {
namespace {
using roc::hostnumerics::GemmTestCase;
using roc::hostnumerics::GemmTestRunInfo;
using roc::hostnumerics::IndexRange;

using roc::hostnumerics::LastDimensionFastest;
using roc::hostnumerics::Tensor;

constexpr float untouchedValue = -12345.0f;
using roc::hostnumerics::test::require;

std::vector<float> makeValues(size_t rows, size_t columns, size_t seed) {
    std::vector<float> values(rows * columns);
    for (size_t row = 0; row < rows; ++row) {
        for (size_t column = 0; column < columns; ++column) {
            const int encoded = static_cast<int>((row * 11 + column * 7 + seed * 5) % 17) - 8;
            values[row * columns + column] = static_cast<float>(encoded) * 0.25f;
        }
    }
    return values;
}

GemmTestCase makeProblem(const std::vector<float>& a, const std::vector<float>& b,
                         roc::hostnumerics::Tensor d, size_t rows, size_t reductionElements,
                         size_t columns) {
    using namespace roc::hostnumerics;

    return GemmTestCase(Tensor::copyNativeStorage<float>(
                            Layout::contiguousLastDimensionFastest(Shape{rows, reductionElements}),
                            std::span<const float>(a)),
                        Tensor::copyNativeStorage<float>(Layout::contiguousLastDimensionFastest(
                                                             Shape{reductionElements, columns}),
                                                         std::span<const float>(b)),
                        std::move(d), ScalarType::Float32);
}

roc::hostnumerics::Tensor makeOutput(size_t rows, size_t columns, float value) {
    using namespace roc::hostnumerics;
    std::vector<float> values(rows * columns, value);
    return Tensor::copyNativeValues<float>(Shape{rows, columns}, values);
}

void fillTensor(const roc::hostnumerics::Tensor& tensor, float value) {
    std::vector<size_t> indices(tensor.shape().rank(), 0);
    for (size_t linearIndex = 0; linearIndex < tensor.elementCount(); ++linearIndex) {
        tensor.storeFrom(indices, value, truncateAndWrap);
        for (size_t dimension = tensor.shape().rank(); dimension > 0; --dimension) {
            const size_t index = dimension - 1;
            if (++indices[index] < tensor.shape()[index]) break;
            indices[index] = 0;
        }
    }
}

Tensor expectedFloatResult(const GemmTestCase& problem) {
    using namespace roc::hostnumerics;

    const size_t rows = problem.a.shape()[0];
    const size_t reductions = problem.a.shape()[1];
    const size_t columns = problem.b.shape()[1];
    Tensor expected = makeOutput(rows, columns, untouchedValue);

    const auto& indexOrder = problem.indicesOrder;
    for (size_t ordinal = 0; ordinal < problem.indicesCount; ++ordinal) {
        const size_t linearIndex = problem.indexAt(ordinal);
        const auto coordinates =
            problem.d.shape().coordinates(linearIndex, Permutation(indexOrder));
        const size_t row = coordinates[0];
        const size_t column = coordinates[1];
        float accumulation = 0.0f;
        for (size_t blockBase = 0; blockBase < reductions;) {
            const size_t remainingA =
                problem.blockScaleA
                    ? problem.blockScaleA->blockSize - blockBase % problem.blockScaleA->blockSize
                    : reductions - blockBase;
            const size_t remainingB =
                problem.blockScaleB
                    ? problem.blockScaleB->blockSize - blockBase % problem.blockScaleB->blockSize
                    : reductions - blockBase;
            const size_t blockEnd =
                blockBase + std::min({reductions - blockBase, remainingA, remainingB});
            float partial = 0.0f;
            for (size_t reduction = blockBase; reduction < blockEnd; ++reduction) {
                float aValue = problem.a.loadAs<float>({row, reduction}, truncateAndWrap);
                float bValue = problem.b.loadAs<float>({reduction, column}, truncateAndWrap);
                for (const Tensor& scale : problem.preQuantizationScalesA)
                    aValue *= scale.broadcastTo(problem.a.shape())
                                  .loadAs<float>({row, reduction}, truncateAndWrap);
                for (const Tensor& scale : problem.preQuantizationScalesB)
                    bValue *= scale.broadcastTo(problem.b.shape())
                                  .loadAs<float>({reduction, column}, truncateAndWrap);
                partial += aValue * bValue;
            }
            if (problem.blockScaleA)
                partial *= problem.blockScaleA->scales.loadAs<float>(
                    {row / problem.blockScaleA->freeBlockSize,
                     blockBase / problem.blockScaleA->blockSize},
                    truncateAndWrap);
            if (problem.blockScaleB)
                partial *= problem.blockScaleB->scales.loadAs<float>(
                    {column / problem.blockScaleB->freeBlockSize,
                     blockBase / problem.blockScaleB->blockSize},
                    truncateAndWrap);
            accumulation += partial;
            blockBase = blockEnd;
        }

        expected.storeFrom({row, column}, accumulation, truncateAndWrap);
    }
    return expected;
}

GemmTestRunInfo runAndCheck(GemmTestCase& problem, const Tensor& output,
                            const char* mismatchMessage) {
    using namespace roc::hostnumerics;

    const Tensor expected = expectedFloatResult(problem);
    const GemmTestRunInfo run = referenceGemm(problem, GemmBackend::Blocked);
    require(run.backendUsed == GemmBackend::Blocked, "Blocked backend run information mismatch.");
    require(compare(output, expected, {}).passed(), mismatchMessage);
    return run;
}

float roundThrough(roc::hostnumerics::ScalarType type, float value) {
    using namespace roc::hostnumerics;
    Tensor scalar(type, Shape{1});
    scalar.storeFrom({0}, value, truncateAndWrap);
    return scalar.loadAs<float>({0}, truncateAndWrap);
}

}  // namespace

void testReducedPrecisionAccumulators();
void testSelectedBlockAccumulatorFamilies();
template <typename Indices>
void requireOnlySelectedOutputsStored(const roc::hostnumerics::Tensor& output,
                                      const Indices& indices) {
    std::set<size_t> selected;
    output.shape().forEachCoordinateLastDimensionFastest(
        indices, [&](size_t index, auto) { selected.insert(index); });
    for (size_t index = 0; index < output.elementCount(); ++index)
        if (!selected.contains(index))
            require(output.loadAs<float>({index / output.shape()[1], index % output.shape()[1]},
                                         truncateAndWrap) == untouchedValue,
                    "Blocked backend modified an unselected output element.");
}
void testSmallEdgeBlock();
void testExplicitSelectionBlockPlan();
void testStridedSelectionBlockPlan();
void testBlockScaledSelectionBlockPlan();
void testBlockScaleAppliedAfterCompleteScaleSegment();
void testOneSidedBlockScaling();
void testOneSidedBlockScalingWithZeroReductionExtent();
void testFullSelection();
void testAutomaticSelectionUsesBlockedBackend();
void testParallelFullSelection();
void testOverlappingOutputIsRejectedAcrossBackends();
void testOutputCannotAliasInputs();
void testParallelSparseSelection();
}  // namespace blocked_backend_test
