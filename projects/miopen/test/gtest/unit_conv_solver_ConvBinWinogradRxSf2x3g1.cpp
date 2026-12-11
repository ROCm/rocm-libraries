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
#include "find_db.hpp"
#include "tensor_holder.hpp"
#include "verify.hpp"
#include "workspace.hpp"

#include <miopen/solution.hpp>
#include <miopen/utility/transposing_solver.hpp>

#include <algorithm>
#include <future>
#include <memory>
#include <type_traits>
#include <utility>

MIOPEN_LIB_ENV_VAR(MIOPEN_ENABLE_LOGGING)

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

} // namespace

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

    constexpr float sentinel    = -8192.0f;
    constexpr std::size_t guard = 8;
    const auto workspace_size   = solver.GetWorkspaceSize(ctx, problem);
    const Workspace workspace{workspace_size};
    const auto weights_dev = handle.Write(weights.data);

    struct Invocation
    {
        tensor<float> input;
        tensor<float> reference;
        miopen::Allocator::ManageDataPtr input_dev;
        miopen::Allocator::ManageDataPtr output_dev;
    };

    const auto prepare_run = [&](const miopen::Handle& run_handle,
                                 ActivationPadding padding,
                                 std::size_t input_phase = 0) {
        const auto runtime_problem = make_problem(padding);
        auto input                 = tensor<float>{runtime_problem.GetIn()};
        auto reference             = tensor<float>{runtime_problem.GetOut()};
        input.data.assign(input.data.size() + guard, sentinel);
        reference.data.assign(reference.data.size() + guard, sentinel);

        miopen::ford(2, 64, 6, 8)([&](auto n, auto c, auto h, auto w) {
            input(n, c, h, w) =
                (static_cast<int>((13 * n + 11 * c + 7 * h + 3 * w + input_phase) % 23) - 11) *
                0.125f;
        });

        auto input_dev  = run_handle.Write(input.data);
        auto output_dev = run_handle.Write(reference.data);
        cpu_convolution_forward(conv.GetSpatialDimension(),
                                input,
                                weights,
                                reference,
                                conv.GetConvPads(),
                                conv.GetConvStrides(),
                                conv.GetConvDilations(),
                                conv.GetGroupCount());

        return Invocation{
            std::move(input), std::move(reference), std::move(input_dev), std::move(output_dev)};
    };

    const auto make_params = [&](const Invocation& run,
                                 const miopen::Allocator::ManageDataPtr& run_weights,
                                 const Workspace& run_workspace) {
        const miopen::ConvFwdTensors tensors{run.input.desc,
                                             run.input_dev.get(),
                                             weights.desc,
                                             run_weights.get(),
                                             run.reference.desc,
                                             run.output_dev.get()};
        return miopen::conv::DataInvokeParams{tensors,
                                              run_workspace.ptr(),
                                              run_workspace.size(),
                                              conv.attribute.gfx90aFp16alt.GetFwd()};
    };

    const auto verify = [&](const miopen::Handle& run_handle, const Invocation& run) {
        const auto& input     = run.input;
        const auto& reference = run.reference;
        EXPECT_EQ(run_handle.Read<float>(run.input_dev, input.data.size()), input.data);
        const auto result = run_handle.Read<float>(run.output_dev, reference.data.size());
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

    const auto run = [&](ActivationPadding padding) {
        SCOPED_TRACE(static_cast<int>(padding));
        const auto invocation = prepare_run(handle, padding);
        invoker(handle, make_params(invocation, weights_dev, workspace));
        verify(handle, invocation);
    };

    if(GetParam() != ActivationPadding::None)
    {
        const int device = handle.GetDeviceId();
        ASSERT_EQ(hipSetDevice(device), hipSuccess);

        struct OwnedStream
        {
            hipStream_t stream = nullptr;
            ~OwnedStream()
            {
                if(stream != nullptr)
                    (void)hipStreamDestroy(stream);
            }
        } worker_stream, local_stream;
        ASSERT_EQ(hipStreamCreateWithFlags(&worker_stream.stream, hipStreamNonBlocking),
                  hipSuccess);
        ASSERT_EQ(hipStreamCreateWithFlags(&local_stream.stream, hipStreamNonBlocking), hipSuccess);
        const miopen::Handle worker_handle{worker_stream.stream};
        const miopen::Handle local_handle{local_stream.stream};
        const Workspace worker_workspace{workspace_size};
        const Workspace local_workspace{workspace_size};
        const auto worker_weights = worker_handle.Write(weights.data);
        const auto local_weights  = local_handle.Write(weights.data);
        const auto worker_run     = prepare_run(worker_handle, GetParam());
        const auto local_run      = prepare_run(local_handle, GetParam(), 7);
        worker_handle.Finish();
        local_handle.Finish();
        const auto worker_params = make_params(worker_run, worker_weights, worker_workspace);
        const auto local_params  = make_params(local_run, local_weights, local_workspace);

        // Both calls use the same cold fallback; the Input and Output cases exercise different
        // fallback slots. The test thread is the second participant, so a worker launch failure
        // cannot strand another worker at the rendezvous.
        std::promise<void> ready, start;
        auto ready_signal = ready.get_future();
        auto start_signal = start.get_future();
        auto worker       = std::async(std::launch::async, [&] {
            const auto status = hipSetDevice(device);
            ready.set_value();
            start_signal.wait();
            if(status == hipSuccess)
                invoker(worker_handle, worker_params);
            return status;
        });
        ready_signal.wait();
        start.set_value();
        invoker(local_handle, local_params);
        ASSERT_EQ(worker.get(), hipSuccess);
        {
            SCOPED_TRACE("concurrent worker result");
            verify(worker_handle, worker_run);
        }
        {
            SCOPED_TRACE("concurrent test-thread result");
            verify(local_handle, local_run);
        }
    }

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

class GPU_TransposedBinWinogradRxSf2x3g1Preparation_FP32
    : public testing::TestWithParam<ActivationPadding>
{
protected:
    void SetUp() override
    {
        if(!IsTestSupportedByDevice(GetTestParamsFloat().supported_devs) || get_handle_xnack())
            GTEST_SKIP();
        if(GetParam() == ActivationPadding::Input)
            x = PaddedActivation();
        else
            y = PaddedActivation();
    }

    static miopen::TensorDescriptor PaddedActivation()
    {
        const std::vector<std::size_t> lengths{2, 64, 6, 8};
        const std::vector<std::size_t> strides{6 * 8 * 72, 1, 8 * 72, 72};
        return {miopenFloat, miopenTensorNHWC, lengths, strides};
    }

    static auto FallbackKernels(const miopen::Handle& handle)
    {
        const miopen::ExecutionContext ctx{&handle};
        return miopen::solver::UniversalTransposeSolver{}
            .GetSolution(ctx, {PaddedActivation(), "NHWC", "NCHW"})
            .construction_params;
    }

    static void ExpectFallbackPrograms(const miopen::Handle& handle, bool expected)
    {
        for(const auto& kernel : FallbackKernels(handle))
            EXPECT_EQ(handle.HasProgram(kernel.kernel_file, kernel.comp_options), expected)
                << kernel.comp_options;
    }

    void CheckExplicitCompile(bool seed_packed)
    {
        miopen::Handle handle;
        const auto compile = [&](miopen::TensorDescriptor& in, miopen::TensorDescriptor& out) {
            return miopenConvolutionForwardCompileSolution(
                &handle, &w, &in, &conv, &out, solver_id.Value());
        };
        ExpectFallbackPrograms(handle, false);
        if(seed_packed)
        {
            const auto config = [&](const auto& in, const auto& out) {
                return miopen::conv::ProblemDescription{
                    in, w, out, conv, miopen::conv::Direction::Forward}
                    .MakeNetworkConfig();
            };
            const auto packed_config = config(packed, packed);
            ASSERT_EQ(packed_config.ToString(), config(x, y).ToString());
            ASSERT_EQ(compile(packed, packed), miopenStatusSuccess);
            ASSERT_TRUE(handle.GetInvoker(packed_config, solver_id));
            ExpectFallbackPrograms(handle, false);
        }
        // Examine the handle before any dispatch: using a lazy fallback on first run
        // must not make this explicit-preparation test pass.
        ASSERT_EQ(compile(x, y), miopenStatusSuccess);
        ExpectFallbackPrograms(handle, true);
    }

    miopen::ConvolutionDescriptor conv{{1, 1}, {1, 1}, {1, 1}};
    miopen::TensorDescriptor packed{miopenFloat, miopenTensorNHWC, {2, 64, 6, 8}};
    miopen::TensorDescriptor w{miopenFloat, miopenTensorNHWC, {64, 64, 3, 3}};
    miopen::TensorDescriptor x = packed;
    miopen::TensorDescriptor y = packed;
    const miopen::solver::Id solver_id{"TransposedConvBinWinogradRxSf2x3g1"};
};

TEST_P(GPU_TransposedBinWinogradRxSf2x3g1Preparation_FP32, PaddedCompileCold)
{
    CheckExplicitCompile(false);
}

TEST_P(GPU_TransposedBinWinogradRxSf2x3g1Preparation_FP32, PaddedCompileWithPackedInvoker)
{
    CheckExplicitCompile(true);
}

TEST_P(GPU_TransposedBinWinogradRxSf2x3g1Preparation_FP32, AttachedFind2ReplayWithoutFallbackLookup)
{
    const miopen::ScopedFindDb no_find_db;
    const ScopedEnvironment<std::string> only_solver(MIOPEN_DEBUG_FIND_ONLY_SOLVER,
                                                     solver_id.ToString());
    const ScopedEnvironment<std::string> find_mode(MIOPEN_FIND_MODE, "normal");
    miopen::Handle find_handle;
    miopenProblem_t raw_problem = nullptr;
    ASSERT_EQ(miopenCreateConvProblem(&raw_problem, &conv, miopenProblemDirectionForward),
              miopenStatusSuccess);
    const std::unique_ptr<std::remove_pointer_t<miopenProblem_t>, decltype(&miopenDestroyProblem)>
        problem{raw_problem, miopenDestroyProblem};
    ASSERT_EQ(miopenSetProblemTensorDescriptor(problem.get(), miopenTensorConvolutionX, &x),
              miopenStatusSuccess);
    ASSERT_EQ(miopenSetProblemTensorDescriptor(problem.get(), miopenTensorConvolutionW, &w),
              miopenStatusSuccess);
    ASSERT_EQ(miopenSetProblemTensorDescriptor(problem.get(), miopenTensorConvolutionY, &y),
              miopenStatusSuccess);
    miopenFindOptions_t raw_options = nullptr;
    ASSERT_EQ(miopenCreateFindOptions(&raw_options), miopenStatusSuccess);
    const std::unique_ptr<std::remove_pointer_t<miopenFindOptions_t>,
                          decltype(&miopenDestroyFindOptions)>
        options{raw_options, miopenDestroyFindOptions};
    ASSERT_EQ(miopenSetFindOptionAttachBinaries(options.get(), 1), miopenStatusSuccess);

    using SolutionPtr =
        std::unique_ptr<std::remove_pointer_t<miopenSolution_t>, decltype(&miopenDestroySolution)>;
    miopenSolution_t raw_solution = nullptr;
    std::size_t count             = 0;
    ASSERT_EQ(
        miopenFindSolutions(&find_handle, problem.get(), options.get(), &raw_solution, &count, 1),
        miopenStatusSuccess);
    SolutionPtr solution{raw_solution, miopenDestroySolution};
    ASSERT_EQ(count, 1);
    ASSERT_TRUE(solution);
    uint64_t found_id = 0;
    ASSERT_EQ(miopenGetSolutionSolverId(solution.get(), &found_id), miopenStatusSuccess);
    ASSERT_EQ(found_id, solver_id.Value());
    std::size_t blob_size = 0;
    ASSERT_EQ(miopenGetSolutionSize(solution.get(), &blob_size), miopenStatusSuccess);
    ASSERT_GT(blob_size, 0);
    std::vector<char> blob(blob_size);
    ASSERT_EQ(miopenSaveSolution(solution.get(), blob.data()), miopenStatusSuccess);
    solution.reset();

    raw_solution = nullptr;
    ASSERT_EQ(miopenLoadSolution(&raw_solution, blob.data(), blob.size()), miopenStatusSuccess);
    solution.reset(raw_solution);
    ASSERT_TRUE(solution);
    const auto& kernels    = miopen_get_object(*solution).GetKernels();
    const auto is_fallback = [](const auto& kernel) {
        return kernel.kernel_name == "UniversalTranspose";
    };
    ASSERT_GT(kernels.size(), 2);
    EXPECT_EQ(std::count_if(kernels.begin(), kernels.end() - 2, is_fallback), 0);
    EXPECT_TRUE(is_fallback(kernels[kernels.size() - 2]));
    EXPECT_TRUE(is_fallback(kernels.back()));

    miopen::Handle replay_handle;
    ExpectFallbackPrograms(replay_handle, false);
    std::size_t workspace_size = 0;
    ASSERT_EQ(miopenGetSolutionWorkspaceSize(solution.get(), &workspace_size), miopenStatusSuccess);
    const Workspace workspace{workspace_size};
    auto in      = tensor<float>{x};
    auto weights = tensor<float>{w};
    auto out     = tensor<float>{y};
    in.generate([](auto, auto, auto, auto) { return 1.0f; });
    weights.generate([](auto, auto, auto, auto) { return 1.0f; });
    std::fill(out.data.begin(), out.data.end(), -1.0f);
    const auto input_dev   = replay_handle.Write(in.data);
    const auto weights_dev = replay_handle.Write(weights.data);
    const auto output_dev  = replay_handle.Write(out.data);
    const miopenTensorArgument_t args[]{{miopenTensorConvolutionX, nullptr, input_dev.get()},
                                        {miopenTensorConvolutionW, nullptr, weights_dev.get()},
                                        {miopenTensorConvolutionY, nullptr, output_dev.get()}};
    const ScopedEnvironment<bool> enable_logging(MIOPEN_ENABLE_LOGGING, true);
    const ScopedEnvironment<int> log_level(MIOPEN_LOG_LEVEL, 6);
    testing::internal::CaptureStderr();
    const auto status = miopenRunSolution(
        &replay_handle, solution.get(), 3, args, workspace.ptr(), workspace.size());
    const auto log = testing::internal::GetCapturedStderr();
    ASSERT_EQ(status, miopenStatusSuccess);
    EXPECT_EQ(log.find("Preparing kernel: UniversalTranspose"), std::string::npos) << log;
    ExpectFallbackPrograms(replay_handle, false);

    cpu_convolution_forward(conv.GetSpatialDimension(),
                            in,
                            weights,
                            out,
                            conv.GetConvPads(),
                            conv.GetConvStrides(),
                            conv.GetConvDilations(),
                            conv.GetGroupCount());
    const auto actual = replay_handle.Read<float>(output_dev, out.data.size());
    for(std::size_t i = 0; i < actual.size(); ++i)
        EXPECT_NEAR(actual[i], out.data[i], 0.001f) << "element " << i;
}

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_TransposedBinWinogradRxSf2x3g1Preparation_FP32,
                         testing::Values(ActivationPadding::Input, ActivationPadding::Output));
