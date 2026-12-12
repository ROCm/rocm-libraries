/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (c) 2024 Advanced Micro Devices, Inc.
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

#include <miopen/solver/gemm_common.hpp>
#include <miopen/solver_id.hpp>

#include "unit_conv_solver.hpp"
#include "get_handle.hpp"
#include "find_db.hpp"
#include "../workspace.hpp"

namespace {

auto GetConvTestCases(miopenDataType_t datatype)
{
    using TestCase = miopen::unit_tests::ConvTestCase;

    auto type_x = datatype;
    auto type_w = datatype;
    auto type_y = (datatype == miopenInt8) ? miopenInt32 : datatype;

    auto cases = std::vector{
        // clang-format off
        TestCase{{1, 8, 8, 8}, {8, 8, 3, 3}, {0, 0}, {1, 1}, {1, 1}, type_x, type_w, type_y},
        TestCase{{2, 8, 11, 9}, {12, 4, 3, 3}, {1, 1}, {2, 1}, {1, 1}, type_x, type_w, type_y, miopenTensorNHWC, miopenTensorNHWC, 2},
        TestCase{{1, 4, 7, 8, 9}, {6, 4, 3, 2, 3}, {1, 0, 1}, {1, 2, 1}, {1, 1, 2}, type_x, type_w, type_y, miopenTensorNDHWC, miopenTensorNDHWC},
        // clang-format on
    };

    // Point-output shapes (stride == filter, output spatially 1x1) take the single-GEMM path.
    // FP32 is left out: at K=1280 its RMS error sits just under the 1.0*eps threshold that
    // non-TF32 GPUs use, so the case is not reliable there.
    if(datatype == miopenHalf)
    {
        // clang-format off
        cases.emplace_back(TestCase{{4, 3, 14, 14}, {1280, 3, 14, 14}, {0, 0}, {14, 14}, {1, 1}, type_x, type_w, type_y});
        cases.emplace_back(TestCase{{4, 3, 4, 4, 4}, {512, 3, 4, 4, 4}, {0, 0, 0}, {4, 4, 4}, {1, 1, 1}, type_x, type_w, type_y});
        cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {4, 4, 14, 14}},
                                    {datatype, miopenTensorNHWC, {64, 4, 14, 14}},
                                    datatype, {{0, 0}, {14, 14}, {1, 1}}});
        cases.emplace_back(TestCase{{datatype, miopenTensorNDHWC, {4, 4, 4, 4, 4}},
                                    {datatype, miopenTensorNDHWC, {64, 4, 4, 4, 4}},
                                    datatype, {{0, 0, 0}, {4, 4, 4}, {1, 1, 1}}});
        // clang-format on
    }

    return cases;
}

// Point-output bf16, in 2D and 3D, exercising the single-GEMM path with a bf16 GEMM.
auto GetConvTestCasesPointOutputBf16()
{
    using TestCase = miopen::unit_tests::ConvTestCase;

    constexpr auto datatype = miopenBFloat16;

    return std::vector{
        // clang-format off
        TestCase{{4, 3, 14, 14}, {1280, 3, 14, 14}, {0, 0}, {14, 14}, {1, 1}, datatype, datatype, datatype},
        TestCase{{4, 3, 4, 4, 4}, {512, 3, 4, 4, 4}, {0, 0, 0}, {4, 4, 4}, {1, 1, 1}, datatype, datatype, datatype},
        // clang-format on
    };
}

auto GetConvTestCasesFull(miopenDataType_t datatype)
{
    using TestCase = miopen::unit_tests::ConvTestCase;

    auto type_x = datatype;
    auto type_w = datatype;
    auto type_y = (datatype == miopenInt8) ? miopenInt32 : datatype;

    return std::vector{
        // clang-format off
        // Regression test for https://github.com/ROCm/MIOpen/issues/2047
        TestCase{{1, 1, 2, 1, 2}, {2, 1, 2, 1, 2}, {0, 0, 0}, {1, 1, 1}, {1, 1, 1}, type_x, type_w, type_y},
        // clang-format on
    };
}

auto GetConvTestCasesIntMaxOverflow()
{
    using TestCase = miopen::unit_tests::ConvTestCase;

    // Per-group im2col extent: 15447 * 15447 * 3 * 3 = 2,147,488,281 > INT_MAX.
    return std::vector{TestCase{{1, 2, 15449, 15449},
                                {2, 1, 3, 3},
                                {0, 0},
                                {1, 1},
                                {1, 1},
                                miopenInt8,
                                miopenInt8,
                                miopenInt32,
                                miopenTensorNHWC,
                                miopenTensorNHWC,
                                2}};
}

const auto& GetOverflowTestParams()
{
    static const auto params = [] {
        auto p = miopen::unit_tests::UnitTestConvSolverParams(Gpu::All);
        p.UseGpuRef();
        return p;
    }();
    return params;
}

const auto& GetTestParams()
{
    static const auto params = [] {
        auto p = miopen::unit_tests::UnitTestConvSolverParams(Gpu::All);
        return p;
    }();
    return params;
}

// BFP16 Full tests include 3D convolution shapes that trigger a rocBLAS bug on gfx90a
// (rocBLAS does not support BF16->BF16 GEMM on that architecture). Skip on gfx90A only;
// all other GPUs continue to exercise the full test suite.
// TODO: Remove this exclusion once the rocBLAS bug is fixed.
const auto& GetTestParamsNoGfx90A()
{
    static const auto params = [] {
        auto p = miopen::unit_tests::UnitTestConvSolverParams(Gpu::All & ~Gpu::gfx90A);
        return p;
    }();
    return params;
}

} // namespace

using GPU_UnitTestConvSolverGemmFwdRestFwd_FP16             = GPU_UnitTestConvSolverFwd_FP16;
using GPU_UnitTestConvSolverGemmFwdRestFwd_BFP16            = GPU_UnitTestConvSolverFwd_BFP16;
using GPU_UnitTestConvSolverGemmFwdRestFwd_FP32             = GPU_UnitTestConvSolverFwd_FP32;
using GPU_UnitTestConvSolverGemmFwdRestFwd_I8               = GPU_UnitTestConvSolverFwd_I8;
using GPU_UnitTestConvSolverGemmFwdRestIntMaxOverflowFwd_I8 = GPU_UnitTestConvSolverFwd_I8;
using CPU_UnitTestConvSolverGemmFwdRestDevApplicabilityFwd_NONE =
    CPU_UnitTestConvSolverDevApplicabilityFwd_NONE;

TEST_P(GPU_UnitTestConvSolverGemmFwdRestFwd_FP16, GemmFwdRest)
{
    this->RunTest(miopen::solver::conv::GemmFwdRest{});
};

TEST_P(GPU_UnitTestConvSolverGemmFwdRestFwd_BFP16, GemmFwdRest)
{
    this->RunTest(miopen::solver::conv::GemmFwdRest{});
};

TEST_P(GPU_UnitTestConvSolverGemmFwdRestFwd_FP32, GemmFwdRest)
{
    this->RunTest(miopen::solver::conv::GemmFwdRest{});
};

TEST_P(GPU_UnitTestConvSolverGemmFwdRestFwd_I8, GemmFwdRest)
{
    this->RunTest(miopen::solver::conv::GemmFwdRest{});
};

TEST_P(GPU_UnitTestConvSolverGemmFwdRestIntMaxOverflowFwd_I8, GemmFwdRest)
{
    constexpr std::size_t minimum_device_memory = 16ULL << 30;
    if(get_handle().GetGlobalMemorySize() < minimum_device_memory)
        GTEST_SKIP() << "Requires at least 16 GiB of device memory";

    this->RunTest(miopen::solver::conv::GemmFwdRest{});
};

TEST_P(CPU_UnitTestConvSolverGemmFwdRestDevApplicabilityFwd_NONE, GemmFwdRest)
{
    this->RunTest(miopen::solver::conv::GemmFwdRest{});
};

using CPU_UnitTestConvSolverGemmFwdRestFwd_NONE = testing::TestWithParam<int>;

TEST_P(CPU_UnitTestConvSolverGemmFwdRestFwd_NONE, RejectsUnsupportedInt8Output)
{
    using TestCase = miopen::unit_tests::ConvTestCase;

    const auto test_case = TestCase{
        {1, 8, 8, 8}, {8, 8, 3, 3}, {0, 0}, {1, 1}, {1, 1}, miopenInt8, miopenInt8, miopenHalf};
    const auto problem = test_case.GetProblemDescription(miopen::conv::Direction::Forward);
    auto context       = miopen::ExecutionContext{&get_handle()};
    problem.SetupFloats(context);
    problem.SetupComputeType(context);

    EXPECT_FALSE(miopen::solver::conv::GemmFwdRest{}.IsApplicable(context, problem));
}

TEST_P(CPU_UnitTestConvSolverGemmFwdRestFwd_NONE, RejectsNonInt8WeightsForInt8Input)
{
    using TestCase = miopen::unit_tests::ConvTestCase;

    const auto test_case = TestCase{
        {1, 8, 8, 8}, {8, 8, 3, 3}, {0, 0}, {1, 1}, {1, 1}, miopenInt8, miopenFloat, miopenFloat};
    const auto y_desc  = miopen::TensorDescriptor(miopenFloat, {1, 8, 6, 6});
    const auto problem = miopen::conv::ProblemDescription(test_case.GetXTensorDescriptor(),
                                                          test_case.GetWTensorDescriptor(),
                                                          y_desc,
                                                          test_case.GetConv(),
                                                          miopen::conv::Direction::Forward);
    auto context       = miopen::ExecutionContext{&get_handle()};

    EXPECT_FALSE(miopen::solver::conv::GemmFwdRest{}.IsApplicable(context, problem));
}

INSTANTIATE_TEST_SUITE_P(Quick, CPU_UnitTestConvSolverGemmFwdRestFwd_NONE, testing::Values(0));

using GPU_UnitTestConvSolverSelection_FP32 = testing::TestWithParam<miopen::conv::Direction>;

TEST_P(GPU_UnitTestConvSolverSelection_FP32, RunsWithoutExplicitGemmOnUnqualifiedTarget)
{
    auto&& handle = get_handle();
    if(miopen::solver::conv::gemm::IsArchitectureQualified(handle))
        GTEST_SKIP() << "Requires a target not qualified for explicit convolution GEMM";

    const miopen::ScopedFindDb no_find_db;
    const auto direction = GetParam();

    using TestCase     = miopen::unit_tests::ConvTestCase;
    const auto config  = TestCase{{1, 4, 3, 3}, {8, 4, 3, 3}, {0, 0}, {3, 3}, {1, 1}, miopenFloat};
    const auto problem = config.GetProblemDescription(direction);
    const auto& conv   = problem.GetConv();
    auto ctx           = miopen::ExecutionContext{&handle};
    problem.SetupFloats(ctx);
    problem.SetupComputeType(ctx);

    const auto count = conv.GetSolutionCount(ctx, problem);
    ASSERT_GT(count, 0);
    auto fallback        = miopen::FallbackPath::None;
    const auto solutions = conv.GetSolutions(ctx, problem, count, &fallback);
    ASSERT_TRUE(fallback != miopen::FallbackPath::None);
    ASSERT_FALSE(solutions.empty());
    for(const auto& solution : solutions)
        ASSERT_NE(solution.algorithm, miopenConvolutionAlgoGEMM);

    const auto& selected = solutions.front();
    const Workspace workspace{selected.workspace_size};
    const auto solver_id = miopen::solver::Id{selected.solution_id};

    if(direction == miopen::conv::Direction::Forward)
    {
        const auto& x = problem.GetIn();
        const auto& w = problem.GetWeights();
        const auto& y = problem.GetOut();
        auto x_dev    = handle.Write(std::vector<float>(x.GetElementSize(), 2.0f));
        auto w_dev    = handle.Write(std::vector<float>(w.GetElementSize(), 0.5f));
        auto y_dev    = handle.Write(std::vector<float>(y.GetElementSize(), 0.0f));
        conv.ConvolutionForwardImmediate(handle,
                                         w,
                                         w_dev.get(),
                                         x,
                                         x_dev.get(),
                                         y,
                                         y_dev.get(),
                                         workspace.ptr(),
                                         workspace.size(),
                                         solver_id);
        EXPECT_EQ(handle.Read<float>(y_dev, y.GetElementSize()),
                  std::vector<float>(y.GetElementSize(), 36.0f));
    }
    else if(direction == miopen::conv::Direction::BackwardData)
    {
        const auto& dy = problem.GetIn();
        const auto& w  = problem.GetWeights();
        const auto& dx = problem.GetOut();
        auto dy_dev    = handle.Write(std::vector<float>(dy.GetElementSize(), 2.0f));
        auto w_dev     = handle.Write(std::vector<float>(w.GetElementSize(), 0.5f));
        auto dx_dev    = handle.Write(std::vector<float>(dx.GetElementSize(), 0.0f));
        conv.ConvolutionBackwardImmediate(handle,
                                          dy,
                                          dy_dev.get(),
                                          w,
                                          w_dev.get(),
                                          dx,
                                          dx_dev.get(),
                                          workspace.ptr(),
                                          workspace.size(),
                                          solver_id);
        EXPECT_EQ(handle.Read<float>(dx_dev, dx.GetElementSize()),
                  std::vector<float>(dx.GetElementSize(), 8.0f));
    }
    else
    {
        ASSERT_EQ(direction, miopen::conv::Direction::BackwardWeights);
        const auto& dy = problem.GetIn();
        const auto& dw = problem.GetWeights();
        const auto& x  = problem.GetOut();
        auto dy_dev    = handle.Write(std::vector<float>(dy.GetElementSize(), 2.0f));
        auto x_dev     = handle.Write(std::vector<float>(x.GetElementSize(), 0.5f));
        auto dw_dev    = handle.Write(std::vector<float>(dw.GetElementSize(), 0.0f));
        conv.ConvolutionWrwImmediate(handle,
                                     dy,
                                     dy_dev.get(),
                                     x,
                                     x_dev.get(),
                                     dw,
                                     dw_dev.get(),
                                     workspace.ptr(),
                                     workspace.size(),
                                     solver_id);
        EXPECT_EQ(handle.Read<float>(dw_dev, dw.GetElementSize()),
                  std::vector<float>(dw.GetElementSize(), 1.0f));
    }
}

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverSelection_FP32,
                         testing::Values(miopen::conv::Direction::Forward,
                                         miopen::conv::Direction::BackwardData,
                                         miopen::conv::Direction::BackwardWeights));

// Quick and Standard tests
INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverGemmFwdRestFwd_FP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoGEMM),
                                          testing::ValuesIn(GetConvTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverGemmFwdRestFwd_BFP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoGEMM),
                                          testing::ValuesIn(GetConvTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(StandardPointOutput,
                         GPU_UnitTestConvSolverGemmFwdRestFwd_BFP16,
                         testing::Combine(testing::Values(GetTestParamsNoGfx90A()),
                                          testing::Values(miopenConvolutionAlgoGEMM),
                                          testing::ValuesIn(GetConvTestCasesPointOutputBf16())));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverGemmFwdRestFwd_FP32,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoGEMM),
                                          testing::ValuesIn(GetConvTestCases(miopenFloat))));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverGemmFwdRestFwd_I8,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoGEMM),
                                          testing::ValuesIn(GetConvTestCases(miopenInt8))));

// Device applicability test
INSTANTIATE_TEST_SUITE_P(Quick,
                         CPU_UnitTestConvSolverGemmFwdRestDevApplicabilityFwd_NONE,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(GetConvTestCases(miopenFloat)[0])));

// Standard and Comprehensive tests
INSTANTIATE_TEST_SUITE_P(Standard,
                         GPU_UnitTestConvSolverGemmFwdRestFwd_FP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoGEMM),
                                          testing::ValuesIn(GetConvTestCasesFull(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(Standard,
                         GPU_UnitTestConvSolverGemmFwdRestFwd_BFP16,
                         testing::Combine(testing::Values(GetTestParamsNoGfx90A()),
                                          testing::Values(miopenConvolutionAlgoGEMM),
                                          testing::ValuesIn(GetConvTestCasesFull(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(Standard,
                         GPU_UnitTestConvSolverGemmFwdRestFwd_FP32,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoGEMM),
                                          testing::ValuesIn(GetConvTestCasesFull(miopenFloat))));

INSTANTIATE_TEST_SUITE_P(Standard,
                         GPU_UnitTestConvSolverGemmFwdRestFwd_I8,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoGEMM),
                                          testing::ValuesIn(GetConvTestCasesFull(miopenInt8))));

INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         GPU_UnitTestConvSolverGemmFwdRestIntMaxOverflowFwd_I8,
                         testing::Combine(testing::Values(GetOverflowTestParams()),
                                          testing::Values(miopenConvolutionAlgoGEMM),
                                          testing::ValuesIn(GetConvTestCasesIntMaxOverflow())));
