/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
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

#include <miopen/convolution.hpp>
#include <miopen/miopen.h>
#include <miopen/solver_id.hpp>

#include "find_db.hpp"
#include "get_handle.hpp"
#include "gtest_common.hpp"

#include <algorithm>
#include <string>
#include <string_view>
#include <vector>

namespace {

auto GetConvTestCases(miopenDataType_t datatype, miopenTensorLayout_t layout)
{
    using TestCase = miopen::unit_tests::ConvTestCase;

    // x {N, C, D, H, W}, w {K, C / g, Z, Y, X}, pad / stride / dilation {D, H, W}.
    return std::vector{
        // clang-format off
        TestCase{{1, 32, 4, 16, 16}, {32, 32, 3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, datatype, layout},
        // Odd channel counts, partial M / N tiles, per-dimension stride and padding.
        TestCase{{2, 17, 6, 10, 7}, {9, 17, 3, 1, 2}, {1, 0, 1}, {2, 1, 2}, {1, 1, 1}, datatype, layout},
        TestCase{{1, 24, 5, 9, 9}, {40, 24, 3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {2, 2, 2}, datatype, layout},
        TestCase{{1, 64, 3, 8, 8}, {130, 64, 1, 1, 1}, {0, 0, 0}, {1, 1, 1}, {1, 1, 1}, datatype, layout},
        // Temporal-only filter (video VAE style).
        TestCase{{1, 48, 6, 12, 12}, {48, 48, 3, 1, 1}, {1, 0, 0}, {1, 1, 1}, {1, 1, 1}, datatype, layout},
        // Grouped, 16 output channels per group (the solver's lower bound).
        TestCase{{1, 32, 4, 8, 8}, {64, 8, 3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, 4, datatype, layout},
        // clang-format on
    };
}

auto GetAllConvTestCases(miopenDataType_t datatype)
{
    auto cases = GetConvTestCases(datatype, miopenTensorNCDHW);
    for(auto&& c : GetConvTestCases(datatype, miopenTensorNDHWC))
        cases.push_back(std::move(c));
    return cases;
}

const auto& GetTestParams()
{
    static const auto params = [] {
        auto p = miopen::unit_tests::UnitTestConvSolverParams(
            Gpu::gfx103X | Gpu::gfx110X | Gpu::gfx115X | Gpu::gfx117X | Gpu::gfx120X);
        return p;
    }();
    return params;
}

} // namespace

using GPU_UnitTestConvSolverHipImplicitGemmFma3dFwd_FP32  = GPU_UnitTestConvSolverFwd_FP32;
using GPU_UnitTestConvSolverHipImplicitGemmFma3dFwd_FP16  = GPU_UnitTestConvSolverFwd_FP16;
using GPU_UnitTestConvSolverHipImplicitGemmFma3dFwd_BFP16 = GPU_UnitTestConvSolverFwd_BFP16;

using CPU_UnitTestConvSolverHipImplicitGemmFma3dFwdDevApplicabilityFwd_NONE =
    CPU_UnitTestConvSolverDevApplicabilityFwd_NONE;

TEST_P(GPU_UnitTestConvSolverHipImplicitGemmFma3dFwd_FP32, ConvHipImplicitGemmFma3dFwd)
{
    this->RunTest(miopen::solver::conv::ConvHipImplicitGemmFma3dFwd{});
};

TEST_P(GPU_UnitTestConvSolverHipImplicitGemmFma3dFwd_FP16, ConvHipImplicitGemmFma3dFwd)
{
    this->RunTest(miopen::solver::conv::ConvHipImplicitGemmFma3dFwd{});
};

TEST_P(GPU_UnitTestConvSolverHipImplicitGemmFma3dFwd_BFP16, ConvHipImplicitGemmFma3dFwd)
{
    this->RunTest(miopen::solver::conv::ConvHipImplicitGemmFma3dFwd{});
};

TEST_P(CPU_UnitTestConvSolverHipImplicitGemmFma3dFwdDevApplicabilityFwd_NONE,
       ConvHipImplicitGemmFma3dFwd)
{
    this->RunTest(miopen::solver::conv::ConvHipImplicitGemmFma3dFwd{});
};

// Quick tests
INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverHipImplicitGemmFma3dFwd_FP32,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoImplicitGEMM),
                                          testing::ValuesIn(GetAllConvTestCases(miopenFloat))));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverHipImplicitGemmFma3dFwd_FP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoImplicitGEMM),
                                          testing::ValuesIn(GetAllConvTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverHipImplicitGemmFma3dFwd_BFP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoImplicitGEMM),
                                          testing::ValuesIn(GetAllConvTestCases(miopenBFloat16))));

// Device applicability test
INSTANTIATE_TEST_SUITE_P(Quick,
                         CPU_UnitTestConvSolverHipImplicitGemmFma3dFwdDevApplicabilityFwd_NONE,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(GetConvTestCases(miopenFloat,
                                                                           miopenTensorNCDHW)[0])));

#if MIOPEN_BACKEND_HIP
using CPU_UnitTestConvSolverHipImplicitGemmFma3dFwdWti_NONE = ::testing::TestWithParam<int>;

TEST_P(CPU_UnitTestConvSolverHipImplicitGemmFma3dFwdWti_NONE, OnlyPromoteGfx1151)
{
    const auto solver = miopen::solver::conv::ConvHipImplicitGemmFma3dFwd{};
    // The same dilated layer must keep its old score even on other gfx115X devices.
    for(const auto* arch :
        {"gfx1010", "gfx1030", "gfx1100", "gfx1150", "gfx1151", "gfx1152", "gfx1170", "gfx1201"})
    {
        MockHandle handle{DevDescription{arch, 20, 32}, true};
        const miopen::ExecutionContext ctx{&handle};
        for(auto type : {miopenFloat, miopenHalf, miopenBFloat16})
        {
            const auto problem = miopen::unit_tests::ConvTestCase{{1, 15, 32, 32, 32},
                                                                  {15, 15, 3, 3, 3},
                                                                  {4, 4, 4},
                                                                  {1, 1, 1},
                                                                  {4, 4, 4},
                                                                  type,
                                                                  miopenTensorNCDHW}
                                     .GetProblemDescription(miopen::conv::Direction::Forward);
            const bool promote = std::string_view{arch} == "gfx1151" && type == miopenFloat;
            EXPECT_FLOAT_EQ(solver.GetWti(ctx, problem), promote ? 0.5f : 0.02f)
                << arch << ", data type " << type;
        }
    }
}

TEST_P(CPU_UnitTestConvSolverHipImplicitGemmFma3dFwdWti_NONE, Gfx1151Shapes)
{
    MockHandle handle{DevDescription{"gfx1151", 20, 32}, true};
    const miopen::ExecutionContext ctx{&handle};
    const auto solver = miopen::solver::conv::ConvHipImplicitGemmFma3dFwd{};
    using TestCase    = miopen::unit_tests::ConvTestCase;
    struct Case
    {
        TestCase problem;
        bool promote;
    };
    // x, w, pad, stride, dilation, optional groups. Cover both sides of the measured
    // crossovers without depending on the timing or installed GEMM backend of the test host.
    const Case cases[] = {
        // clang-format off
        {TestCase{{1, 3, 8, 8, 8}, {15, 3, 3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, miopenFloat, miopenTensorNCDHW}, false},
        {TestCase{{1, 3, 32, 32, 32}, {1, 3, 3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, miopenFloat, miopenTensorNCDHW}, false},
        {TestCase{{1, 3, 32, 32, 32}, {160, 3, 3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, miopenFloat, miopenTensorNCDHW}, false},
        {TestCase{{1, 15, 8, 8, 8}, {15, 15, 3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, miopenFloat, miopenTensorNDHWC}, true},
        {TestCase{{1, 3, 11, 11, 11}, {1, 3, 3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, miopenFloat, miopenTensorNDHWC}, false},
        {TestCase{{1, 4, 11, 11, 11}, {80, 4, 3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, miopenFloat, miopenTensorNDHWC}, false},
        {TestCase{{1, 4, 32, 32, 32}, {128, 4, 3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, miopenFloat, miopenTensorNDHWC}, true},
        {TestCase{{1, 4, 32, 32, 32}, {144, 4, 3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, miopenFloat, miopenTensorNDHWC}, false},
        {TestCase{{1, 4, 32, 32, 32}, {256, 4, 3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, miopenFloat, miopenTensorNDHWC}, true},
        {TestCase{{1, 4, 32, 32, 32}, {256, 4, 3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, miopenFloat, miopenTensorNCDHW}, true},
        {TestCase{{4, 3, 8, 8, 8}, {144, 3, 3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, miopenFloat, miopenTensorNCDHW}, true},
        {TestCase{{4, 3, 28, 28, 28}, {144, 3, 3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, miopenFloat, miopenTensorNCDHW}, false},
        {TestCase{{2, 3, 28, 28, 28}, {144, 3, 3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, miopenFloat, miopenTensorNDHWC}, false},
        {TestCase{{1, 15, 8, 8, 8}, {256, 15, 3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, miopenFloat, miopenTensorNDHWC}, true},
        {TestCase{{1, 15, 9, 9, 8}, {160, 15, 3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, miopenFloat, miopenTensorNDHWC}, true},
        {TestCase{{2, 3, 13, 14, 10}, {208, 3, 3, 3, 3}, {4, 4, 4}, {1, 1, 1}, {4, 4, 4}, miopenFloat, miopenTensorNDHWC}, false},
        {TestCase{{1, 16, 14, 16, 14}, {640, 8, 3, 3, 3}, {3, 3, 3}, {2, 2, 2}, {3, 3, 3}, 2, miopenFloat, miopenTensorNCDHW}, false},
        // Keep GEMM ahead for small dilated NDHWC volumes where FMA lost on gfx1151.
        {TestCase{{1, 8, 9, 10, 10}, {128, 8, 3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {2, 2, 2}, miopenFloat, miopenTensorNDHWC}, false},
        {TestCase{{1, 16, 16, 12, 10}, {1, 16, 3, 3, 3}, {2, 2, 2}, {2, 2, 2}, {2, 2, 2}, miopenFloat, miopenTensorNDHWC}, false},
        // Same 1x3x3 filter and output size, with predicted FMA/GEMM ratios of 0.808 and 0.784.
        {TestCase{{1, 14, 7, 7, 7}, {16, 14, 1, 3, 3}, {0, 1, 1}, {1, 1, 1}, {1, 1, 1}, miopenFloat, miopenTensorNCDHW}, false},
        {TestCase{{1, 15, 7, 7, 7}, {16, 15, 1, 3, 3}, {0, 1, 1}, {1, 1, 1}, {1, 1, 1}, miopenFloat, miopenTensorNCDHW}, true},
        // Pointwise GEMM, temporal and planar filters, then large filters on small and large volumes.
        {TestCase{{1, 15, 32, 32, 32}, {15, 15, 1, 1, 1}, {0, 0, 0}, {1, 1, 1}, {1, 1, 1}, miopenFloat, miopenTensorNCDHW}, false},
        {TestCase{{1, 15, 32, 32, 32}, {15, 15, 3, 1, 1}, {1, 0, 0}, {1, 1, 1}, {1, 1, 1}, miopenFloat, miopenTensorNCDHW}, true},
        {TestCase{{1, 15, 32, 32, 32}, {15, 15, 1, 3, 3}, {0, 1, 1}, {1, 1, 1}, {1, 1, 1}, miopenFloat, miopenTensorNCDHW}, true},
        {TestCase{{1, 8, 8, 8, 8}, {15, 8, 1, 3, 3}, {0, 1, 1}, {1, 1, 1}, {1, 1, 1}, miopenFloat, miopenTensorNCDHW}, false},
        {TestCase{{1, 8, 8, 8, 8}, {15, 8, 3, 5, 5}, {1, 2, 2}, {1, 1, 1}, {1, 1, 1}, miopenFloat, miopenTensorNDHWC}, false},
        {TestCase{{1, 8, 8, 8, 8}, {64, 8, 5, 5, 5}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}, miopenFloat, miopenTensorNDHWC}, false},
        {TestCase{{1, 4, 14, 14, 14}, {64, 4, 5, 5, 5}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}, miopenFloat, miopenTensorNCDHW}, false},
        {TestCase{{1, 15, 32, 32, 32}, {15, 15, 5, 5, 5}, {2, 2, 2}, {1, 1, 1}, {1, 1, 1}, miopenFloat, miopenTensorNCDHW}, true},
        // clang-format on
    };
    for(const auto& [tc, promote] : cases)
    {
        const auto problem = tc.GetProblemDescription(miopen::conv::Direction::Forward);
        EXPECT_FLOAT_EQ(solver.GetWti(ctx, problem), promote ? 0.5f : 0.02f) << tc;
    }
}

INSTANTIATE_TEST_SUITE_P(Quick,
                         CPU_UnitTestConvSolverHipImplicitGemmFma3dFwdWti_NONE,
                         testing::Values(0));
#endif

MIOPEN_LIB_ENV_VAR(MIOPEN_DEBUG_ENABLE_AI_IMMED_MODE_FALLBACK)

// Check the actual immediate-mode ordering for the dilated fp32 layer in #15511.
namespace {

// Solver names in the order the immediate-mode API ranks them, for a dilated 3x3x3 convolution with
// `in_channels` input channels.
std::vector<std::string> FastModeForwardSolutions(miopenDataType_t datatype,
                                                  std::size_t in_channels = 16)
{
    // With AI fallback enabled, the immediate API can bypass WTI entirely.
    ScopedEnvironment<bool> no_ai(MIOPEN_DEBUG_ENABLE_AI_IMMED_MODE_FALLBACK, false);
    miopen::TensorDescriptor x{
        datatype, miopenTensorNCDHW, std::vector<std::size_t>{1, in_channels, 32, 32, 32}};
    miopen::TensorDescriptor w{
        datatype, miopenTensorNCDHW, std::vector<std::size_t>{16, in_channels, 3, 3, 3}};
    miopen::ConvolutionDescriptor conv{
        3, miopenConvolution, miopenPaddingDefault, {4, 4, 4}, {1, 1, 1}, {4, 4, 4}, {0, 0, 0}};
    // Set on the descriptor: MIOPEN_FIND_MODE is read once per process.
    conv.findMode.Set(miopen::FindMode::Values::Fast);
    auto y = conv.GetForwardOutputTensor(x, w, datatype);

    auto&& handle     = get_handle();
    std::size_t count = 0;
    EXPECT_EQ(miopenConvolutionForwardGetSolutionCount(&handle, &w, &x, &conv, &y, &count),
              miopenStatusSuccess);
    std::vector<miopenConvSolution_t> solutions(count);
    EXPECT_EQ(miopenConvolutionForwardGetSolution(
                  &handle, &w, &x, &conv, &y, count, &count, solutions.data()),
              miopenStatusSuccess);
    solutions.resize(count);

    std::vector<std::string> names;
    for(const auto& solution : solutions)
        names.push_back(miopen::solver::Id{solution.solution_id}.ToString());
    return names;
}

bool Contains(const std::vector<std::string>& names, const std::string& name)
{
    return std::find(names.begin(), names.end(), name) != names.end();
}

} // namespace

class GPU_UnitTestConvSolverHipImplicitGemmFma3dFwdFastMode_FP32
    : public ::testing::TestWithParam<int>
{
};

TEST_P(GPU_UnitTestConvSolverHipImplicitGemmFma3dFwdFastMode_FP32, RanksFirstForDilatedConv)
{
    if(get_handle().GetDeviceName() != "gfx1151")
        GTEST_SKIP() << "The fp32 ranking change is specific to gfx1151";
    miopen::ScopedFindDb no_find_db;
    const auto names = FastModeForwardSolutions(miopenFloat);
    if(!Contains(names, "ConvHipImplicitGemmFma3dFwd"))
        GTEST_SKIP() << "ConvHipImplicitGemmFma3dFwd does not apply on this device";
    ASSERT_FALSE(names.empty());
    EXPECT_EQ(names.front(), "ConvHipImplicitGemmFma3dFwd");
}

// For this dilated layer on gfx1151, GEMM wins at Cin 1-2 and FMA wins at Cin 3.
TEST_P(GPU_UnitTestConvSolverHipImplicitGemmFma3dFwdFastMode_FP32, InputChannelThreshold)
{
    if(get_handle().GetDeviceName() != "gfx1151")
        GTEST_SKIP() << "The fp32 ranking change is specific to gfx1151";
    miopen::ScopedFindDb no_find_db;
    for(const std::size_t in_channels : {1, 2, 3})
    {
        const auto names = FastModeForwardSolutions(miopenFloat, in_channels);
        if(!Contains(names, "ConvHipImplicitGemmFma3dFwd"))
            GTEST_SKIP() << "ConvHipImplicitGemmFma3dFwd does not apply on this device";
        ASSERT_FALSE(names.empty());
        if(in_channels < 3)
            EXPECT_NE(names.front(), "ConvHipImplicitGemmFma3dFwd") << "Cin " << in_channels;
        else
            EXPECT_EQ(names.front(), "ConvHipImplicitGemmFma3dFwd") << "Cin " << in_channels;
    }
}

class GPU_UnitTestConvSolverHipImplicitGemmFma3dFwdFastMode_BFP16
    : public ::testing::TestWithParam<int>
{
};

// bf16 keeps the low WTI, so the CK solver stays ahead wherever it applies.
TEST_P(GPU_UnitTestConvSolverHipImplicitGemmFma3dFwdFastMode_BFP16, RanksBelowCk)
{
    miopen::ScopedFindDb no_find_db;
    const auto names = FastModeForwardSolutions(miopenBFloat16);
    const auto fma   = std::find(names.begin(), names.end(), "ConvHipImplicitGemmFma3dFwd");
    const auto ck    = std::find(names.begin(), names.end(), "ConvHipImplicitGemm3DGroupFwdXdlops");
    if(fma == names.end() || ck == names.end())
        GTEST_SKIP() << "ConvHipImplicitGemmFma3dFwd and the CK solver do not both apply";
    EXPECT_LT(ck - names.begin(), fma - names.begin());
}

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverHipImplicitGemmFma3dFwdFastMode_FP32,
                         testing::Values(0));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverHipImplicitGemmFma3dFwdFastMode_BFP16,
                         testing::Values(0));
