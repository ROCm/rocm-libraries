// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "unit_conv_solver.hpp"

#include <miopen/conv/bf16_via_fp32_solver.hpp>

#include <utility>
#include <vector>

namespace {

using TestCase = miopen::unit_tests::ConvTestCase;

TestCase MakeTestCase(miopenTensorLayout_t layout,
                      std::vector<std::size_t> input,
                      std::vector<std::size_t> weights,
                      std::vector<int> padding,
                      std::vector<int> stride)
{
    return TestCase{{miopenBFloat16, layout, std::move(input)},
                    {miopenBFloat16, layout, std::move(weights)},
                    miopenBFloat16,
                    {std::move(padding), std::move(stride), {1, 1}}};
}

auto GetF2x3Cases(miopenTensorLayout_t layout)
{
    return std::vector{
        MakeTestCase(layout, {2, 20, 20, 24}, {16, 20, 3, 3}, {1, 1}, {1, 1}),
        // The numbers of elements are not multiples of what a work item of the cast converts.
        MakeTestCase(layout, {1, 17, 19, 21}, {19, 17, 3, 3}, {1, 1}, {1, 1}),
    };
}

auto GetF3x2Cases(miopenTensorLayout_t layout)
{
    return std::vector{
        MakeTestCase(layout, {2, 20, 20, 24}, {16, 20, 3, 3}, {1, 1}, {1, 1}),
        MakeTestCase(layout, {1, 17, 19, 21}, {19, 17, 5, 3}, {2, 1}, {1, 1}),
    };
}

// Backward-weights of the inner solver does not support strides.
auto GetF3x2StridedCases(miopenTensorLayout_t layout)
{
    auto cases = GetF3x2Cases(layout);
    cases.push_back(MakeTestCase(layout, {2, 20, 20, 24}, {16, 20, 3, 3}, {1, 1}, {2, 2}));
    return cases;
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

using GPU_UnitTestConvSolverBinWinogradRxSf2x3g1Bf16ViaFp32Fwd_BFP16 =
    GPU_UnitTestConvSolverFwd_BFP16;
TEST_P(GPU_UnitTestConvSolverBinWinogradRxSf2x3g1Bf16ViaFp32Fwd_BFP16,
       ConvBinWinogradRxSf2x3g1Bf16ViaFp32)
{
    this->RunTest(miopen::solver::conv::ConvBinWinogradRxSf2x3g1Bf16ViaFp32{});
};

using GPU_UnitTestConvSolverBinWinogradRxSf2x3g1Bf16ViaFp32Bwd_BFP16 =
    GPU_UnitTestConvSolverBwd_BFP16;
TEST_P(GPU_UnitTestConvSolverBinWinogradRxSf2x3g1Bf16ViaFp32Bwd_BFP16,
       ConvBinWinogradRxSf2x3g1Bf16ViaFp32)
{
    this->RunTest(miopen::solver::conv::ConvBinWinogradRxSf2x3g1Bf16ViaFp32{});
};

using GPU_UnitTestConvSolverBinWinogradRxSf2x3g1Bf16ViaFp32Wrw_BFP16 =
    GPU_UnitTestConvSolverWrw_BFP16;
TEST_P(GPU_UnitTestConvSolverBinWinogradRxSf2x3g1Bf16ViaFp32Wrw_BFP16,
       ConvBinWinogradRxSf2x3g1Bf16ViaFp32)
{
    this->RunTest(miopen::solver::conv::ConvBinWinogradRxSf2x3g1Bf16ViaFp32{});
};

using GPU_UnitTestConvSolverBinWinogradRxSf3x2Bf16ViaFp32Fwd_BFP16 =
    GPU_UnitTestConvSolverFwd_BFP16;
TEST_P(GPU_UnitTestConvSolverBinWinogradRxSf3x2Bf16ViaFp32Fwd_BFP16,
       ConvBinWinogradRxSf3x2Bf16ViaFp32)
{
    this->RunTest(miopen::solver::conv::ConvBinWinogradRxSf3x2Bf16ViaFp32{});
};

using GPU_UnitTestConvSolverBinWinogradRxSf3x2Bf16ViaFp32Bwd_BFP16 =
    GPU_UnitTestConvSolverBwd_BFP16;
TEST_P(GPU_UnitTestConvSolverBinWinogradRxSf3x2Bf16ViaFp32Bwd_BFP16,
       ConvBinWinogradRxSf3x2Bf16ViaFp32)
{
    this->RunTest(miopen::solver::conv::ConvBinWinogradRxSf3x2Bf16ViaFp32{});
};

using GPU_UnitTestConvSolverBinWinogradRxSf3x2Bf16ViaFp32Wrw_BFP16 =
    GPU_UnitTestConvSolverWrw_BFP16;
TEST_P(GPU_UnitTestConvSolverBinWinogradRxSf3x2Bf16ViaFp32Wrw_BFP16,
       ConvBinWinogradRxSf3x2Bf16ViaFp32)
{
    this->RunTest(miopen::solver::conv::ConvBinWinogradRxSf3x2Bf16ViaFp32{});
};

using GPU_UnitTestConvSolverTransposedBinWinogradRxSf2x3g1Bf16ViaFp32Fwd_BFP16 =
    GPU_UnitTestConvSolverFwd_BFP16;
TEST_P(GPU_UnitTestConvSolverTransposedBinWinogradRxSf2x3g1Bf16ViaFp32Fwd_BFP16,
       TransposedConvBinWinogradRxSf2x3g1Bf16ViaFp32)
{
    this->RunTest(miopen::solver::conv::TransposedConvBinWinogradRxSf2x3g1Bf16ViaFp32{});
};

using GPU_UnitTestConvSolverTransposedBinWinogradRxSf2x3g1Bf16ViaFp32Bwd_BFP16 =
    GPU_UnitTestConvSolverBwd_BFP16;
TEST_P(GPU_UnitTestConvSolverTransposedBinWinogradRxSf2x3g1Bf16ViaFp32Bwd_BFP16,
       TransposedConvBinWinogradRxSf2x3g1Bf16ViaFp32)
{
    this->RunTest(miopen::solver::conv::TransposedConvBinWinogradRxSf2x3g1Bf16ViaFp32{});
};

using GPU_UnitTestConvSolverTransposedBinWinogradRxSf2x3g1Bf16ViaFp32Wrw_BFP16 =
    GPU_UnitTestConvSolverWrw_BFP16;
TEST_P(GPU_UnitTestConvSolverTransposedBinWinogradRxSf2x3g1Bf16ViaFp32Wrw_BFP16,
       TransposedConvBinWinogradRxSf2x3g1Bf16ViaFp32)
{
    this->RunTest(miopen::solver::conv::TransposedConvBinWinogradRxSf2x3g1Bf16ViaFp32{});
};

using GPU_UnitTestConvSolverTransposedBinWinogradRxSf3x2Bf16ViaFp32Fwd_BFP16 =
    GPU_UnitTestConvSolverFwd_BFP16;
TEST_P(GPU_UnitTestConvSolverTransposedBinWinogradRxSf3x2Bf16ViaFp32Fwd_BFP16,
       TransposedConvBinWinogradRxSf3x2Bf16ViaFp32)
{
    this->RunTest(miopen::solver::conv::TransposedConvBinWinogradRxSf3x2Bf16ViaFp32{});
};

using GPU_UnitTestConvSolverTransposedBinWinogradRxSf3x2Bf16ViaFp32Bwd_BFP16 =
    GPU_UnitTestConvSolverBwd_BFP16;
TEST_P(GPU_UnitTestConvSolverTransposedBinWinogradRxSf3x2Bf16ViaFp32Bwd_BFP16,
       TransposedConvBinWinogradRxSf3x2Bf16ViaFp32)
{
    this->RunTest(miopen::solver::conv::TransposedConvBinWinogradRxSf3x2Bf16ViaFp32{});
};

using GPU_UnitTestConvSolverTransposedBinWinogradRxSf3x2Bf16ViaFp32Wrw_BFP16 =
    GPU_UnitTestConvSolverWrw_BFP16;
TEST_P(GPU_UnitTestConvSolverTransposedBinWinogradRxSf3x2Bf16ViaFp32Wrw_BFP16,
       TransposedConvBinWinogradRxSf3x2Bf16ViaFp32)
{
    this->RunTest(miopen::solver::conv::TransposedConvBinWinogradRxSf3x2Bf16ViaFp32{});
};

// Quick tests

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverBinWinogradRxSf2x3g1Bf16ViaFp32Fwd_BFP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoWinograd),
                                          testing::ValuesIn(GetF2x3Cases(miopenTensorNCHW))));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverBinWinogradRxSf2x3g1Bf16ViaFp32Bwd_BFP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoWinograd),
                                          testing::ValuesIn(GetF2x3Cases(miopenTensorNCHW))));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverBinWinogradRxSf2x3g1Bf16ViaFp32Wrw_BFP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoWinograd),
                                          testing::ValuesIn(GetF2x3Cases(miopenTensorNCHW))));

INSTANTIATE_TEST_SUITE_P(
    Quick,
    GPU_UnitTestConvSolverBinWinogradRxSf3x2Bf16ViaFp32Fwd_BFP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoWinograd),
                     testing::ValuesIn(GetF3x2StridedCases(miopenTensorNCHW))));

INSTANTIATE_TEST_SUITE_P(
    Quick,
    GPU_UnitTestConvSolverBinWinogradRxSf3x2Bf16ViaFp32Bwd_BFP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoWinograd),
                     testing::ValuesIn(GetF3x2StridedCases(miopenTensorNCHW))));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverBinWinogradRxSf3x2Bf16ViaFp32Wrw_BFP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoWinograd),
                                          testing::ValuesIn(GetF3x2Cases(miopenTensorNCHW))));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverTransposedBinWinogradRxSf2x3g1Bf16ViaFp32Fwd_BFP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoWinograd),
                                          testing::ValuesIn(GetF2x3Cases(miopenTensorNHWC))));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverTransposedBinWinogradRxSf2x3g1Bf16ViaFp32Bwd_BFP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoWinograd),
                                          testing::ValuesIn(GetF2x3Cases(miopenTensorNHWC))));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverTransposedBinWinogradRxSf2x3g1Bf16ViaFp32Wrw_BFP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoWinograd),
                                          testing::ValuesIn(GetF2x3Cases(miopenTensorNHWC))));

INSTANTIATE_TEST_SUITE_P(
    Quick,
    GPU_UnitTestConvSolverTransposedBinWinogradRxSf3x2Bf16ViaFp32Fwd_BFP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoWinograd),
                     testing::ValuesIn(GetF3x2StridedCases(miopenTensorNHWC))));

INSTANTIATE_TEST_SUITE_P(
    Quick,
    GPU_UnitTestConvSolverTransposedBinWinogradRxSf3x2Bf16ViaFp32Bwd_BFP16,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(miopenConvolutionAlgoWinograd),
                     testing::ValuesIn(GetF3x2StridedCases(miopenTensorNHWC))));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverTransposedBinWinogradRxSf3x2Bf16ViaFp32Wrw_BFP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoWinograd),
                                          testing::ValuesIn(GetF3x2Cases(miopenTensorNHWC))));

// Device applicability test
using CPU_UnitTestConvSolverBinWinogradRxSf2x3g1Bf16ViaFp32DevApplicabilityFwd_NONE =
    CPU_UnitTestConvSolverDevApplicabilityFwd_NONE;
TEST_P(CPU_UnitTestConvSolverBinWinogradRxSf2x3g1Bf16ViaFp32DevApplicabilityFwd_NONE,
       ConvBinWinogradRxSf2x3g1Bf16ViaFp32)
{
    this->RunTest(miopen::solver::conv::ConvBinWinogradRxSf2x3g1Bf16ViaFp32{});
};

INSTANTIATE_TEST_SUITE_P(
    Quick,
    CPU_UnitTestConvSolverBinWinogradRxSf2x3g1Bf16ViaFp32DevApplicabilityFwd_NONE,
    testing::Combine(testing::Values(GetTestParams()),
                     testing::Values(GetF2x3Cases(miopenTensorNCHW)[0])));
