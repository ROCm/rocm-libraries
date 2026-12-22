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

namespace {

auto GetConvTestCases(miopenDataType_t datatype)
{
    using TestCase = miopen::unit_tests::ConvTestCase;

    return std::vector{
        // clang-format off
        TestCase{{16, 1, 7, 7}, {1, 1, 3, 3}, {0, 0}, {1, 1}, {1, 1}, datatype},
        // the last span of a row goes past its end
        TestCase{{1, 24, 16, 1127}, {24, 24, 3, 3}, {1, 1}, {1, 1}, {1, 1}, datatype},
        TestCase{{8, 32, 1, 3200}, {32, 32, 1, 3}, {0, 1}, {1, 1}, {1, 1}, datatype},
        // Too large for the LDS: split along H, then along W.
        TestCase{{1, 8, 50, 1000}, {8, 8, 5, 5}, {2, 2}, {1, 1}, {1, 1}, datatype},
        TestCase{{1, 8, 3, 8009}, {8, 8, 3, 4}, {0, 0}, {1, 1}, {1, 1}, datatype},
        // Channels per group not a multiple of the 4 that a workgroup handles.
        TestCase{{1, 88, 33, 28}, {88, 11, 3, 4}, {0, 1}, {1, 1}, {1, 1}, 8, datatype},
        // Grouped: split along H with equal input and output heights, and a partial last span.
        TestCase{{1, 16, 50, 1127}, {16, 8, 5, 5}, {2, 2}, {1, 1}, {1, 1}, 2, datatype},
        // fp16 used to abort in the compiler.
        TestCase{{2, 32, 9, 3159}, {16, 32, 7, 5}, {1, 0}, {1, 1}, {1, 1}, datatype},
        // clang-format on
    };
}

// gfx10 rejects fp16 with Nx1 filters (N > 1), and accepts the closest cases to them.
auto GetConvTestCasesAcceptedOnGfx10()
{
    using TestCase = miopen::unit_tests::ConvTestCase;

    return std::vector{
        // clang-format off
        TestCase{{16, 1, 7, 7}, {1, 1, 1, 1}, {0, 0}, {1, 1}, {1, 1}, miopenHalf},
        TestCase{{16, 1, 7, 7}, {1, 1, 3, 2}, {0, 0}, {1, 1}, {1, 1}, miopenHalf},
        TestCase{{16, 1, 7, 7}, {1, 1, 3, 1}, {0, 0}, {1, 1}, {1, 1}, miopenFloat},
        // clang-format on
    };
}

auto GetConvTestCaseRejectedOnGfx10()
{
    using TestCase = miopen::unit_tests::ConvTestCase;

    return TestCase{{16, 1, 7, 7}, {1, 1, 3, 1}, {0, 0}, {1, 1}, {1, 1}, miopenHalf};
}

const auto& GetTestParams()
{
    static const auto params = [] {
        Gpu supported_gpus = Gpu::gfx900 | Gpu::gfx906 | Gpu::gfx908 | Gpu::gfx90A | Gpu::gfx103X;
        auto p             = miopen::unit_tests::UnitTestConvSolverParams(supported_gpus);
        return p;
    }();
    return params;
}

const auto& GetTestParamsNoGfx10()
{
    static const auto params = miopen::unit_tests::UnitTestConvSolverParams(
        Gpu::gfx900 | Gpu::gfx906 | Gpu::gfx908 | Gpu::gfx90A);
    return params;
}

} // namespace

using GPU_UnitTestConvSolverHipBwdWrW53_FP16  = GPU_UnitTestConvSolverWrw_FP16;
using GPU_UnitTestConvSolverHipBwdWrW53_BFP16 = GPU_UnitTestConvSolverWrw_BFP16;
using GPU_UnitTestConvSolverHipBwdWrW53_FP32  = GPU_UnitTestConvSolverWrw_FP32;

using CPU_UnitTestConvSolverHipBwdWrW53DevApplicability_NONE =
    CPU_UnitTestConvSolverDevApplicabilityWrw_NONE;

TEST_P(GPU_UnitTestConvSolverHipBwdWrW53_FP16, ConvHipBwdWrW53)
{
    this->RunTest(miopen::solver::conv::ConvHipBwdWrW53{});
};

TEST_P(GPU_UnitTestConvSolverHipBwdWrW53_BFP16, ConvHipBwdWrW53)
{
    this->RunTest(miopen::solver::conv::ConvHipBwdWrW53{});
};

TEST_P(GPU_UnitTestConvSolverHipBwdWrW53_FP32, ConvHipBwdWrW53)
{
    this->RunTest(miopen::solver::conv::ConvHipBwdWrW53{});
};

TEST_P(CPU_UnitTestConvSolverHipBwdWrW53DevApplicability_NONE, ConvHipBwdWrW53)
{
    this->RunTest(miopen::solver::conv::ConvHipBwdWrW53{});
};

// Quick tests
INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverHipBwdWrW53_FP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverHipBwdWrW53_BFP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverHipBwdWrW53_FP32,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvTestCases(miopenFloat))));

// Device applicability test
INSTANTIATE_TEST_SUITE_P(Quick,
                         CPU_UnitTestConvSolverHipBwdWrW53DevApplicability_NONE,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(GetConvTestCases(miopenFloat)[0])));

INSTANTIATE_TEST_SUITE_P(QuickAcceptedOnGfx10,
                         CPU_UnitTestConvSolverHipBwdWrW53DevApplicability_NONE,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::ValuesIn(GetConvTestCasesAcceptedOnGfx10())));

INSTANTIATE_TEST_SUITE_P(QuickRejectedOnGfx10,
                         CPU_UnitTestConvSolverHipBwdWrW53DevApplicability_NONE,
                         testing::Combine(testing::Values(GetTestParamsNoGfx10()),
                                          testing::Values(GetConvTestCaseRejectedOnGfx10())));
