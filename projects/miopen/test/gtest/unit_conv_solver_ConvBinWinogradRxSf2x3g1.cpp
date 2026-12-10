/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (c) 2025 Advanced Micro Devices, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

#include "unit_conv_solver.hpp"

#include "conv_common.hpp"
#include "cpu_conv.hpp"
#include "tensor_holder.hpp"
#include "verify.hpp"
#include "workspace.hpp"

namespace {

auto GetConvTestCasesHalfFwd()
{
    using TestCase = miopen::unit_tests::ConvTestCase;

    return std::vector{
        // clang-format off
        TestCase{{1, 40, 20, 20}, {20, 40, 3, 3}, {1, 1}, {1, 1}, {1, 1}, miopenHalf},
        // clang-format on
    };
}

auto GetConvTestCasesHalfBwd()
{
    using TestCase = miopen::unit_tests::ConvTestCase;

    return std::vector{
        // clang-format off
        TestCase{{1, 20, 20, 20}, {40, 20, 3, 3}, {1, 1}, {1, 1}, {1, 1}, miopenHalf},
        // clang-format on
    };
}

auto GetConvTestCasesHalfWrw()
{
    using TestCase = miopen::unit_tests::ConvTestCase;

    return std::vector{
        // clang-format off
        TestCase{{1, 20, 20, 20}, {20, 20, 3, 3}, {1, 1}, {1, 1}, {1, 1}, miopenHalf},
        // clang-format on
    };
}

auto GetConvTestCasesFloat()
{
    using TestCase = miopen::unit_tests::ConvTestCase;

    return std::vector{
        // clang-format off
        TestCase{{1, 20, 20, 20}, {20, 20, 3, 3}, {1, 1}, {1, 1}, {1, 1}, miopenFloat},
        // clang-format on
    };
}

template <miopenDataType_t datatype>
miopen::unit_tests::UnitTestConvSolverParams GetTestParams()
{
    Gpu supported_gpus = Gpu::gfx906 | Gpu::gfx908 | Gpu::gfx90A | Gpu::gfx94X | Gpu::gfx950 |
                         Gpu::gfx103X | Gpu::gfx110X | Gpu::gfx115X | Gpu::gfx120X | Gpu::gfx117X;
    if constexpr(datatype == miopenFloat)
    {
        supported_gpus = supported_gpus | Gpu::gfx900;
    }
    auto p = miopen::unit_tests::UnitTestConvSolverParams(supported_gpus);
    p.CheckXnackDisabled();
    if constexpr(datatype == miopenHalf)
    {
        // FP16 ALT attribute is disabled to enable the backward solver on MI200 for HALF
        p.SetConvAttrFp16Alt(0);
    }
    return p;
}

miopen::unit_tests::UnitTestConvSolverParams GetTestParamsHalf()
{
    return GetTestParams<miopenHalf>();
}

miopen::unit_tests::UnitTestConvSolverParams GetTestParamsFloat()
{
    return GetTestParams<miopenFloat>();
}

} // namespace

using GPU_UnitTestConvSolverBinWinogradRxSf2x3g1Fwd_FP16 = GPU_UnitTestConvSolverFwd_FP16;
using GPU_UnitTestConvSolverBinWinogradRxSf2x3g1Bwd_FP16 = GPU_UnitTestConvSolverBwd_FP16;
using GPU_UnitTestConvSolverBinWinogradRxSf2x3g1Wrw_FP16 = GPU_UnitTestConvSolverWrw_FP16;
using GPU_UnitTestConvSolverBinWinogradRxSf2x3g1Fwd_FP32 = GPU_UnitTestConvSolverFwd_FP32;
using GPU_UnitTestConvSolverBinWinogradRxSf2x3g1Bwd_FP32 = GPU_UnitTestConvSolverBwd_FP32;
using GPU_UnitTestConvSolverBinWinogradRxSf2x3g1Wrw_FP32 = GPU_UnitTestConvSolverWrw_FP32;
using CPU_UnitTestConvSolverBinWinogradRxSf2x3g1DevApplicabilityFwd_FP16 =
    CPU_UnitTestConvSolverDevApplicabilityFwd_NONE;
using CPU_UnitTestConvSolverBinWinogradRxSf2x3g1DevApplicabilityFwd_FP32 =
    CPU_UnitTestConvSolverDevApplicabilityFwd_NONE;

TEST_P(GPU_UnitTestConvSolverBinWinogradRxSf2x3g1Fwd_FP16, ConvBinWinogradRxSf2x3g1)
{
    this->RunTest(miopen::solver::conv::ConvBinWinogradRxSf2x3g1{});
};

TEST_P(GPU_UnitTestConvSolverBinWinogradRxSf2x3g1Bwd_FP16, ConvBinWinogradRxSf2x3g1)
{
    this->RunTest(miopen::solver::conv::ConvBinWinogradRxSf2x3g1{});
};

TEST_P(GPU_UnitTestConvSolverBinWinogradRxSf2x3g1Wrw_FP16, ConvBinWinogradRxSf2x3g1)
{
    this->RunTest(miopen::solver::conv::ConvBinWinogradRxSf2x3g1{});
};

TEST_P(GPU_UnitTestConvSolverBinWinogradRxSf2x3g1Fwd_FP32, ConvBinWinogradRxSf2x3g1)
{
    this->RunTest(miopen::solver::conv::ConvBinWinogradRxSf2x3g1{});
};

TEST_P(GPU_UnitTestConvSolverBinWinogradRxSf2x3g1Bwd_FP32, ConvBinWinogradRxSf2x3g1)
{
    this->RunTest(miopen::solver::conv::ConvBinWinogradRxSf2x3g1{});
};

TEST_P(GPU_UnitTestConvSolverBinWinogradRxSf2x3g1Wrw_FP32, ConvBinWinogradRxSf2x3g1)
{
    this->RunTest(miopen::solver::conv::ConvBinWinogradRxSf2x3g1{});
};

TEST_P(CPU_UnitTestConvSolverBinWinogradRxSf2x3g1DevApplicabilityFwd_FP16, ConvBinWinogradRxSf2x3g1)
{
    this->RunTest(miopen::solver::conv::ConvBinWinogradRxSf2x3g1{});
};

TEST_P(CPU_UnitTestConvSolverBinWinogradRxSf2x3g1DevApplicabilityFwd_FP32, ConvBinWinogradRxSf2x3g1)
{
    this->RunTest(miopen::solver::conv::ConvBinWinogradRxSf2x3g1{});
};

// Quick tests
INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverBinWinogradRxSf2x3g1Fwd_FP16,
                         testing::Combine(testing::Values(GetTestParamsHalf()),
                                          testing::Values(miopenConvolutionAlgoWinograd),
                                          testing::ValuesIn(GetConvTestCasesHalfFwd())));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverBinWinogradRxSf2x3g1Bwd_FP16,
                         testing::Combine(testing::Values(GetTestParamsHalf()),
                                          testing::Values(miopenConvolutionAlgoWinograd),
                                          testing::ValuesIn(GetConvTestCasesHalfBwd())));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverBinWinogradRxSf2x3g1Wrw_FP16,
                         testing::Combine(testing::Values(GetTestParamsHalf()),
                                          testing::Values(miopenConvolutionAlgoWinograd),
                                          testing::ValuesIn(GetConvTestCasesHalfWrw())));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverBinWinogradRxSf2x3g1Fwd_FP32,
                         testing::Combine(testing::Values(GetTestParamsFloat()),
                                          testing::Values(miopenConvolutionAlgoWinograd),
                                          testing::ValuesIn(GetConvTestCasesFloat())));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverBinWinogradRxSf2x3g1Bwd_FP32,
                         testing::Combine(testing::Values(GetTestParamsFloat()),
                                          testing::Values(miopenConvolutionAlgoWinograd),
                                          testing::ValuesIn(GetConvTestCasesFloat())));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverBinWinogradRxSf2x3g1Wrw_FP32,
                         testing::Combine(testing::Values(GetTestParamsFloat()),
                                          testing::Values(miopenConvolutionAlgoWinograd),
                                          testing::ValuesIn(GetConvTestCasesFloat())));

// Device applicability test
INSTANTIATE_TEST_SUITE_P(Quick,
                         CPU_UnitTestConvSolverBinWinogradRxSf2x3g1DevApplicabilityFwd_FP16,
                         testing::Combine(testing::Values(GetTestParamsHalf()),
                                          testing::Values(GetConvTestCasesHalfFwd()[0])));

INSTANTIATE_TEST_SUITE_P(Quick,
                         CPU_UnitTestConvSolverBinWinogradRxSf2x3g1DevApplicabilityFwd_FP32,
                         testing::Combine(testing::Values(GetTestParamsFloat()),
                                          testing::Values(GetConvTestCasesFloat()[0])));

// =====================================================================
// TransposedConvBinWinogradRxSf2x3g1 (NHWC layout)
// =====================================================================

namespace {

auto GetConvTestCasesNHWCHalfFwd()
{
    using TestCase = miopen::unit_tests::ConvTestCase;

    return std::vector{
        // clang-format off
        TestCase{{miopenHalf, miopenTensorNHWC, {1, 40, 20, 20}},
                 {miopenHalf, miopenTensorNHWC, {20, 40, 3, 3}},
                 miopenHalf, {{1, 1}, {1, 1}, {1, 1}}},
        // clang-format on
    };
}

auto GetConvTestCasesNHWCHalfBwd()
{
    using TestCase = miopen::unit_tests::ConvTestCase;

    return std::vector{
        // clang-format off
        TestCase{{miopenHalf, miopenTensorNHWC, {1, 20, 20, 20}},
                 {miopenHalf, miopenTensorNHWC, {40, 20, 3, 3}},
                 miopenHalf, {{1, 1}, {1, 1}, {1, 1}}},
        // clang-format on
    };
}

auto GetConvTestCasesNHWCHalfWrw()
{
    using TestCase = miopen::unit_tests::ConvTestCase;

    return std::vector{
        // clang-format off
        TestCase{{miopenHalf, miopenTensorNHWC, {1, 20, 20, 20}},
                 {miopenHalf, miopenTensorNHWC, {20, 20, 3, 3}},
                 miopenHalf, {{1, 1}, {1, 1}, {1, 1}}},
        // clang-format on
    };
}

auto GetConvTestCasesNHWCFloat()
{
    using TestCase = miopen::unit_tests::ConvTestCase;

    return std::vector{
        // clang-format off
        TestCase{{miopenFloat, miopenTensorNHWC, {1, 20, 20, 20}},
                 {miopenFloat, miopenTensorNHWC, {20, 20, 3, 3}},
                 miopenFloat, {{1, 1}, {1, 1}, {1, 1}}},
        // clang-format on
    };
}

} // namespace

using GPU_UnitTestConvSolverTransposedBinWinogradRxSf2x3g1Fwd_FP16 = GPU_UnitTestConvSolverFwd_FP16;
using GPU_UnitTestConvSolverTransposedBinWinogradRxSf2x3g1Bwd_FP16 = GPU_UnitTestConvSolverBwd_FP16;
using GPU_UnitTestConvSolverTransposedBinWinogradRxSf2x3g1Wrw_FP16 = GPU_UnitTestConvSolverWrw_FP16;
using GPU_UnitTestConvSolverTransposedBinWinogradRxSf2x3g1Fwd_FP32 = GPU_UnitTestConvSolverFwd_FP32;
using GPU_UnitTestConvSolverTransposedBinWinogradRxSf2x3g1Bwd_FP32 = GPU_UnitTestConvSolverBwd_FP32;
using GPU_UnitTestConvSolverTransposedBinWinogradRxSf2x3g1Wrw_FP32 = GPU_UnitTestConvSolverWrw_FP32;
using CPU_UnitTestConvSolverTransposedBinWinogradRxSf2x3g1DevApplicabilityFwd_FP16 =
    CPU_UnitTestConvSolverDevApplicabilityFwd_NONE;
using CPU_UnitTestConvSolverTransposedBinWinogradRxSf2x3g1DevApplicabilityFwd_FP32 =
    CPU_UnitTestConvSolverDevApplicabilityFwd_NONE;

TEST_P(GPU_UnitTestConvSolverTransposedBinWinogradRxSf2x3g1Fwd_FP16,
       TransposedConvBinWinogradRxSf2x3g1)
{
    this->RunTest(miopen::solver::conv::TransposedConvBinWinogradRxSf2x3g1{});
};

TEST_P(GPU_UnitTestConvSolverTransposedBinWinogradRxSf2x3g1Bwd_FP16,
       TransposedConvBinWinogradRxSf2x3g1)
{
    this->RunTest(miopen::solver::conv::TransposedConvBinWinogradRxSf2x3g1{});
};

TEST_P(GPU_UnitTestConvSolverTransposedBinWinogradRxSf2x3g1Wrw_FP16,
       TransposedConvBinWinogradRxSf2x3g1)
{
    this->RunTest(miopen::solver::conv::TransposedConvBinWinogradRxSf2x3g1{});
};

TEST_P(GPU_UnitTestConvSolverTransposedBinWinogradRxSf2x3g1Fwd_FP32,
       TransposedConvBinWinogradRxSf2x3g1)
{
    this->RunTest(miopen::solver::conv::TransposedConvBinWinogradRxSf2x3g1{});
};

TEST_P(GPU_UnitTestConvSolverTransposedBinWinogradRxSf2x3g1Bwd_FP32,
       TransposedConvBinWinogradRxSf2x3g1)
{
    this->RunTest(miopen::solver::conv::TransposedConvBinWinogradRxSf2x3g1{});
};

TEST_P(GPU_UnitTestConvSolverTransposedBinWinogradRxSf2x3g1Wrw_FP32,
       TransposedConvBinWinogradRxSf2x3g1)
{
    this->RunTest(miopen::solver::conv::TransposedConvBinWinogradRxSf2x3g1{});
};

TEST_P(CPU_UnitTestConvSolverTransposedBinWinogradRxSf2x3g1DevApplicabilityFwd_FP16,
       TransposedConvBinWinogradRxSf2x3g1)
{
    this->RunTest(miopen::solver::conv::TransposedConvBinWinogradRxSf2x3g1{});
};

TEST_P(CPU_UnitTestConvSolverTransposedBinWinogradRxSf2x3g1DevApplicabilityFwd_FP32,
       TransposedConvBinWinogradRxSf2x3g1)
{
    this->RunTest(miopen::solver::conv::TransposedConvBinWinogradRxSf2x3g1{});
};

// Quick tests
INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverTransposedBinWinogradRxSf2x3g1Fwd_FP16,
                         testing::Combine(testing::Values(GetTestParamsHalf()),
                                          testing::Values(miopenConvolutionAlgoWinograd),
                                          testing::ValuesIn(GetConvTestCasesNHWCHalfFwd())));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverTransposedBinWinogradRxSf2x3g1Bwd_FP16,
                         testing::Combine(testing::Values(GetTestParamsHalf()),
                                          testing::Values(miopenConvolutionAlgoWinograd),
                                          testing::ValuesIn(GetConvTestCasesNHWCHalfBwd())));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverTransposedBinWinogradRxSf2x3g1Wrw_FP16,
                         testing::Combine(testing::Values(GetTestParamsHalf()),
                                          testing::Values(miopenConvolutionAlgoWinograd),
                                          testing::ValuesIn(GetConvTestCasesNHWCHalfWrw())));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverTransposedBinWinogradRxSf2x3g1Fwd_FP32,
                         testing::Combine(testing::Values(GetTestParamsFloat()),
                                          testing::Values(miopenConvolutionAlgoWinograd),
                                          testing::ValuesIn(GetConvTestCasesNHWCFloat())));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverTransposedBinWinogradRxSf2x3g1Bwd_FP32,
                         testing::Combine(testing::Values(GetTestParamsFloat()),
                                          testing::Values(miopenConvolutionAlgoWinograd),
                                          testing::ValuesIn(GetConvTestCasesNHWCFloat())));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverTransposedBinWinogradRxSf2x3g1Wrw_FP32,
                         testing::Combine(testing::Values(GetTestParamsFloat()),
                                          testing::Values(miopenConvolutionAlgoWinograd),
                                          testing::ValuesIn(GetConvTestCasesNHWCFloat())));

// Device applicability test
INSTANTIATE_TEST_SUITE_P(
    Quick,
    CPU_UnitTestConvSolverTransposedBinWinogradRxSf2x3g1DevApplicabilityFwd_FP16,
    testing::Combine(testing::Values(GetTestParamsHalf()),
                     testing::Values(GetConvTestCasesNHWCHalfFwd()[0])));

INSTANTIATE_TEST_SUITE_P(
    Quick,
    CPU_UnitTestConvSolverTransposedBinWinogradRxSf2x3g1DevApplicabilityFwd_FP32,
    testing::Combine(testing::Values(GetTestParamsFloat()),
                     testing::Values(GetConvTestCasesNHWCFloat()[0])));

namespace {

enum class ActivationPadding
{
    None,
    Input,
    Output,
};

using GPU_TransposedBinWinogradRxSf2x3g1Strides_FP32 = testing::TestWithParam<ActivationPadding>;

TEST_P(GPU_TransposedBinWinogradRxSf2x3g1Strides_FP32, MatchesCpuReference)
{
    if(!IsTestSupportedByDevice(GetTestParamsFloat().supported_devs) || get_handle_xnack())
        GTEST_SKIP();

    const auto activation = [](bool padded) {
        const std::vector<std::size_t> lengths{2, 64, 6, 8};
        if(padded)
        {
            const std::vector<std::size_t> strides{6 * 8 * 72, 1, 8 * 72, 72};
            return miopen::TensorDescriptor{miopenFloat, miopenTensorNHWC, lengths, strides};
        }
        return miopen::TensorDescriptor{miopenFloat, miopenTensorNHWC, lengths};
    };

    const miopen::ConvolutionDescriptor conv{{1, 1}, {1, 1}, {1, 1}};
    auto weights = tensor<float>{miopenTensorNHWC, 64, 64, 3, 3};
    weights.generate([](auto k, auto c, auto h, auto w) {
        return (static_cast<int>((3 * k + 5 * c + 7 * h + 11 * w) % 19) - 9) * 0.125f;
    });

    const auto make_problem = [&](ActivationPadding padding) {
        return miopen::conv::ProblemDescription{activation(padding == ActivationPadding::Input),
                                                weights.desc,
                                                activation(padding == ActivationPadding::Output),
                                                conv,
                                                miopen::conv::Direction::Forward};
    };

    auto& handle       = get_handle();
    const auto problem = make_problem(GetParam());
    auto ctx           = miopen::ExecutionContext{&handle};
    problem.SetupFloats(ctx);
    problem.SetupComputeType(ctx);
    const auto solver = miopen::solver::conv::TransposedConvBinWinogradRxSf2x3g1{};
    ASSERT_TRUE(solver.IsApplicable(ctx, problem));
    const auto solution = solver.GetSolution(ctx, problem);
    ASSERT_TRUE(solution.Succeeded());
    ASSERT_TRUE(solution.invoker_factory);
    const auto invoker =
        handle.PrepareInvoker(*solution.invoker_factory, solution.construction_params);

    Workspace workspace;
    workspace.resize(solver.GetWorkspaceSize(ctx, problem));
    const auto weights_dev = handle.Write(weights.data);

    const auto run = [&](ActivationPadding padding) {
        SCOPED_TRACE(static_cast<int>(padding));
        const auto runtime_problem  = make_problem(padding);
        auto input                  = tensor<float>{runtime_problem.GetIn()};
        auto reference              = tensor<float>{runtime_problem.GetOut()};
        constexpr float sentinel    = -8192.0f;
        constexpr std::size_t guard = 8;
        input.data.assign(input.data.size() + guard, sentinel);
        reference.data.assign(reference.data.size() + guard, sentinel);

        miopen::ford(2, 64, 6, 8)([&](auto n, auto c, auto h, auto w) {
            input(n, c, h, w) =
                (static_cast<int>((13 * n + 11 * c + 7 * h + 3 * w) % 23) - 11) * 0.125f;
        });

        const auto input_dev  = handle.Write(input.data);
        const auto output_dev = handle.Write(reference.data);
        cpu_convolution_forward(conv.GetSpatialDimension(),
                                input,
                                weights,
                                reference,
                                conv.GetConvPads(),
                                conv.GetConvStrides(),
                                conv.GetConvDilations(),
                                conv.GetGroupCount());

        const miopen::ConvFwdTensors tensors{input.desc,
                                             input_dev.get(),
                                             weights.desc,
                                             weights_dev.get(),
                                             reference.desc,
                                             output_dev.get()};
        const miopen::conv::DataInvokeParams params{
            tensors, workspace.ptr(), workspace.size(), conv.attribute.gfx90aFp16alt.GetFwd()};
        invoker(handle, params);
        handle.Finish();

        EXPECT_EQ(handle.Read<float>(input_dev, input.data.size()), input.data);
        const auto result = handle.Read<float>(output_dev, reference.data.size());
        std::vector<float> expected_values, actual_values;
        for(std::size_t i = 0; i < reference.data.size(); ++i)
        {
            if(reference.data[i] == sentinel)
            {
                EXPECT_EQ(result[i], sentinel) << "Output padding or guard overwritten at " << i;
            }
            else
            {
                expected_values.push_back(reference.data[i]);
                actual_values.push_back(result[i]);
            }
        }
        ASSERT_EQ(expected_values.size(), reference.desc.GetElementSize());
        EXPECT_LT(miopen::rms_range(expected_values, actual_values),
                  80 * std::numeric_limits<float>::epsilon());
    };

    run(GetParam());
    // Exercise invoker reuse in both directions without depending on the cache-key representation.
    if(GetParam() == ActivationPadding::None)
    {
        run(ActivationPadding::Input);
        run(ActivationPadding::Output);
    }
    else
    {
        run(ActivationPadding::None);
    }
}

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_TransposedBinWinogradRxSf2x3g1Strides_FP32,
                         testing::Values(ActivationPadding::None,
                                         ActivationPadding::Input,
                                         ActivationPadding::Output));

} // namespace
