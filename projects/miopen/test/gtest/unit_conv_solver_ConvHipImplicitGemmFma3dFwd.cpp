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

#include <algorithm>
#include <string>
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

// Fast find mode with no find-db record takes the immediate-mode WTI fallback. For a dilated fp32
// 3D convolution this solver must rank above GemmFwdRest there, which needs a large Im2Col
// workspace and is several times slower (rocm-libraries#15511).
namespace {

// Solver names in the order the immediate-mode API ranks them, for a dilated 3x3x3 convolution with
// `in_channels` input channels.
std::vector<std::string> FastModeForwardSolutions(miopenDataType_t datatype,
                                                  std::size_t in_channels = 16)
{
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
    miopen::ScopedFindDb no_find_db;
    const auto names = FastModeForwardSolutions(miopenFloat);
    if(!Contains(names, "ConvHipImplicitGemmFma3dFwd"))
        GTEST_SKIP() << "ConvHipImplicitGemmFma3dFwd does not apply on this device";
    ASSERT_FALSE(names.empty());
    EXPECT_EQ(names.front(), "ConvHipImplicitGemmFma3dFwd");
}

// With 1 or 2 input channels most of each 16-channel kernel step is idle and GemmFwdRest is faster
// (brainchop mindgrab layer 0 has 1), so this solver must not be the immediate-mode pick; from 3 on
// it must be.
TEST_P(GPU_UnitTestConvSolverHipImplicitGemmFma3dFwdFastMode_FP32, InputChannelThreshold)
{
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
