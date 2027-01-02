// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <cstddef>
#include <set>
#include <vector>

#include "_blocked_backend_test_support.hpp"
#include "test_support.hpp"

using roc::hostnumerics::test::truncateAndWrap;

namespace blocked_backend_test {
namespace {
void checkFullSelection(size_t rows, size_t reductions, size_t columns, size_t seed) {
    using namespace roc::hostnumerics;

    const auto a = makeValues(rows, reductions, seed);
    const auto b = makeValues(reductions, columns, seed + 1);
    Tensor output = makeOutput(rows, columns, untouchedValue);
    const auto problem = makeProblem(a, b, output, rows, reductions, columns);
    const auto run = referenceGemm(problem, GemmBackend::Blocked);
    EXPECT_EQ(run.backendUsed, GemmBackend::Blocked);
    EXPECT_EQ(run.outputElementsWritten, rows * columns);
    EXPECT_EQ(run.outputElementsCovered, rows * columns);

    // Use the original row-major inputs. All products and sums are exact multiples of 1/16.
    for (size_t row = 0; row < rows; ++row) {
        for (size_t column = 0; column < columns; ++column) {
            float expected = 0.0f;
            for (size_t k = 0; k < reductions; ++k)
                expected += a[row * reductions + k] * b[k * columns + column];
            ASSERT_EQ(output.loadAs<float>({row, column}, truncateAndWrap), expected)
                << "at row " << row << ", column " << column;
        }
    }
}
}  // namespace

TEST(BlockedBackend, FullSelection) {
    checkFullSelection(35, 17, 34, 11);
}

TEST(BlockedBackend, AutomaticSelectionUsesBlockedBackend) {
    using namespace roc::hostnumerics;

    constexpr size_t rows = 32;
    constexpr size_t reductionElements = 8;
    constexpr size_t columns = 32;
    const std::vector<float> a = makeValues(rows, reductionElements, 18);
    const std::vector<float> b = makeValues(reductionElements, columns, 19);
    Tensor output = makeOutput(rows, columns, untouchedValue);
    GemmTestCase problem = makeProblem(a, b, output, rows, reductionElements, columns);

    const GemmSupportInfo fullSupport = queryGemmSupport(problem, GemmBackend::Blocked);
    require(fullSupport.supported, "Blocked backend rejected dense work.");
    const GemmTestRunInfo full = referenceGemm(problem, GemmBackend::Automatic);
    require(full.backendUsed == GemmBackend::Blocked && !full.fallbackReason,
            "Automatic GEMM did not select Blocked for dense reusable work.");
    const float firstOutput = output.loadAs<float>({0, 0}, truncateAndWrap);

    fillTensor(output, untouchedValue);
    problem.selection = {problem.d.shape(), std::set<size_t>({0}), Permutation::identity(2)};
    const GemmSupportInfo sparseSupport = queryGemmSupport(problem, GemmBackend::Blocked);
    require(sparseSupport.supported, "Blocked backend rejected sparse work.");
    const GemmTestRunInfo sparse = referenceGemm(problem, GemmBackend::Automatic);
    require(sparse.backendUsed == GemmBackend::Blocked && !sparse.fallbackReason,
            "Automatic GEMM did not use Blocked for sparse work.");
    require(sparse.outputElementsWritten == 1 && sparse.outputElementsCovered == 1,
            "Sparse blocked GEMM reported the wrong write or coverage count.");
    require(output.loadAs<float>({0, 0}, truncateAndWrap) == firstOutput,
            "Automatic backend selection changed the selected numerical result.");
    requireOnlySelectedOutputsStored(output, std::set<size_t>{0});
}

TEST(BlockedBackend, ParallelFullSelection) {
    checkFullSelection(128, 128, 128, 15);
}

}  // namespace blocked_backend_test
