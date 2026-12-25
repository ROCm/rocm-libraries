// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <vector>

#include "_blocked_backend_test_support.hpp"
#include "test_support.hpp"

using roc::hostnumerics::test::truncateAndWrap;

// Tutorial: one scale covers two A rows and three K values, including a partial final tile.
TEST(MatmulBlockScaleTutorial, SharesScalesAcrossRows) {
    using namespace roc::hostnumerics;

    const Tensor one(1.0f);
    const Tensor a = one.broadcastTo(Shape{5, 4});
    const Tensor b = one.broadcastTo(Shape{4, 1});
    const auto [freeTiles, kTiles] = MatmulBlockScale::tileCounts({5, 4}, {2, 3});
    const Tensor scales = Tensor::copyNativeValues<float>(Shape{freeTiles, kTiles},
                                                          std::array<float, 6>{1, 2, 3, 4, 5, 6});
    MatmulOptions options(ScalarType::Float32);
    options.blockScaleA = MatmulBlockScale{.scales = scales, .blockSize = 3, .freeBlockSize = 2};
    const Tensor result =
        matmul(a, b, ScalarType::Float32, options, std::nullopt, GemmBackend::Blocked);

    // Each pair of rows gets three copies of its first scale and one of its second.
    const Tensor expected =
        Tensor::copyNativeValues<float>(Shape{5, 1}, std::array<float, 5>{5, 5, 13, 13, 21});
    EXPECT_TRUE(compare(result, expected, {}).passed());
}

namespace blocked_backend_test {
TEST(BlockedBackend, BlockScaleAppliedAfterCompleteScaleSegment) {
    using namespace roc::hostnumerics;

    constexpr size_t reductionElements = 16;
    const std::vector<float> a(reductionElements, 1.0f);
    std::vector<float> b(reductionElements, 1.0e37f);
    std::fill(b.begin() + reductionElements / 2, b.end(), -1.0e37f);
    const std::array<float, 1> scaleA{8.0f};
    Tensor blockedOutput = makeOutput(1, 1, untouchedValue);

    GemmTestCase blockedProblem = makeProblem(a, b, blockedOutput, 1, reductionElements, 1);
    const Tensor blockScaleA = Tensor::copyNativeValues<float>(Shape{1, 1}, scaleA);
    blockedProblem.blockScaleA = MatmulBlockScale{blockScaleA, reductionElements};

    runAndCheck(blockedProblem, blockedOutput,
                "Blocked GEMM applied a one-sided block scale before its complete reduction "
                "segment.");
    require(std::isfinite(blockedOutput.loadAs<float>({0, 0}, truncateAndWrap)),
            "Blocked GEMM overflowed scale-segment partial sums.");
}

TEST(BlockedBackend, OneSidedBlockScaling) {
    using namespace roc::hostnumerics;

    constexpr size_t rows = 2;
    constexpr size_t reductionElements = 16;
    constexpr size_t columns = 2;
    const std::vector<float> a(rows * reductionElements, 1.0f);
    const std::vector<float> b(reductionElements * columns, 1.0f);
    const std::array<float, 4> scales{2.0f, 3.0f, 4.0f, 5.0f};
    const Tensor blockScale = Tensor::copyNativeValues<float>(Shape{2, 2}, scales);

    const auto checkOneSide = [&](bool scaleOperandA, const std::array<float, 4>& expected) {
        Tensor blockedOutput = makeOutput(rows, columns, untouchedValue);
        GemmTestCase blockedProblem =
            makeProblem(a, b, blockedOutput, rows, reductionElements, columns);
        if (scaleOperandA) {
            blockedProblem.blockScaleA = MatmulBlockScale{blockScale, 8};
        } else {
            blockedProblem.blockScaleB = MatmulBlockScale{blockScale, 8};
        }

        runAndCheck(blockedProblem, blockedOutput, "One-sided block scaling result mismatch.");
        require(compare(blockedOutput,
                        Tensor::copyNativeValues<float>(Shape{rows, columns}, expected), {})
                    .passed(),
                "One-sided block scaling produced an incorrect result.");
    };

    checkOneSide(true, {40.0f, 40.0f, 72.0f, 72.0f});
    checkOneSide(false, {40.0f, 72.0f, 40.0f, 72.0f});
}

TEST(BlockedBackend, OneSidedBlockScalingWithZeroReductionExtent) {
    using namespace roc::hostnumerics;

    constexpr size_t rows = 2;
    constexpr size_t columns = 2;
    const std::vector<float> empty;
    Tensor blockedOutput = makeOutput(rows, columns, untouchedValue);
    GemmTestCase blockedProblem = makeProblem(empty, empty, blockedOutput, rows, 0, columns);
    const Tensor emptyScale(ScalarType::Float32, Shape{rows, 0});
    blockedProblem.blockScaleA = MatmulBlockScale{emptyScale, 8};
    runAndCheck(blockedProblem, blockedOutput,
                "One-sided block scaling read scales for an empty reduction dimension.");
    require(compare(blockedOutput,
                    Tensor::copyNativeValues<float>(Shape{rows, columns},
                                                    std::array<float, 4>{0.0f, 0.0f, 0.0f, 0.0f}),
                    {})
                .passed(),
            "One-sided zero-K block scaling did not produce a null product.");
}

}  // namespace blocked_backend_test
