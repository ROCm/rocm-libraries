// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "unit_conv_solver.hpp"

#include <utility>
#include <vector>

namespace {

using TestCase = miopen::unit_tests::ConvTestCase;

TestCase MakeTestCase(std::vector<std::size_t> input,
                      std::vector<std::size_t> weights,
                      std::vector<int> padding)
{
    return TestCase{{miopenBFloat16, miopenTensorNCHW, std::move(input)},
                    {miopenBFloat16, miopenTensorNCHW, std::move(weights)},
                    miopenBFloat16,
                    {std::move(padding), {1, 1}, {1, 1}}};
}

auto GetCases()
{
    return std::vector{
        MakeTestCase({2, 32, 16, 16}, {64, 32, 3, 3}, {1, 1}),
        // Odd sizes, and channels that do not fill the blocks of the kernel
        MakeTestCase({3, 33, 17, 9}, {65, 33, 3, 3}, {1, 1}),
        MakeTestCase({1, 1, 5, 11}, {1, 1, 3, 3}, {1, 1}),
        // Groups with 128 output channels in both directions
        MakeTestCase({3, 100, 9, 14}, {120, 100, 3, 3}, {1, 1}),
        // The smallest width of the tensors
        MakeTestCase({2, 5, 7, 6}, {7, 5, 3, 3}, {0, 0}),
        MakeTestCase({2, 5, 3, 4}, {7, 5, 3, 3}, {1, 1}),
        // Different paddings
        MakeTestCase({2, 20, 13, 12}, {40, 20, 3, 3}, {2, 0}),
        MakeTestCase({2, 20, 13, 12}, {40, 20, 3, 3}, {0, 2}),
    };
}

const auto& GetTestParams()
{
    static const auto params = [] {
        auto p = miopen::unit_tests::UnitTestConvSolverParams(Gpu::gfx120X);
        p.CheckXnackDisabled();
        return p;
    }();
    return params;
}

} // namespace

using GPU_UnitTestConvSolverHipWinogradBf16Fwd_BFP16 = GPU_UnitTestConvSolverFwd_BFP16;
using GPU_UnitTestConvSolverHipWinogradBf16Bwd_BFP16 = GPU_UnitTestConvSolverBwd_BFP16;
using CPU_UnitTestConvSolverHipWinogradBf16DevApplicabilityFwd_NONE =
    CPU_UnitTestConvSolverDevApplicabilityFwd_NONE;

TEST_P(GPU_UnitTestConvSolverHipWinogradBf16Fwd_BFP16, ConvHipWinogradBf16)
{
    this->RunTest(miopen::solver::conv::ConvHipWinogradBf16{});
};

TEST_P(GPU_UnitTestConvSolverHipWinogradBf16Bwd_BFP16, ConvHipWinogradBf16)
{
    this->RunTest(miopen::solver::conv::ConvHipWinogradBf16{});
};

TEST_P(CPU_UnitTestConvSolverHipWinogradBf16DevApplicabilityFwd_NONE, ConvHipWinogradBf16)
{
    this->RunTest(miopen::solver::conv::ConvHipWinogradBf16{});
};

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverHipWinogradBf16Fwd_BFP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoWinograd),
                                          testing::ValuesIn(GetCases())));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverHipWinogradBf16Bwd_BFP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoWinograd),
                                          testing::ValuesIn(GetCases())));

INSTANTIATE_TEST_SUITE_P(Quick,
                         CPU_UnitTestConvSolverHipWinogradBf16DevApplicabilityFwd_NONE,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(GetCases()[0])));
