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
#include "unit_conv_solver_ConvHipImplicitGemmV4R1.hpp"

#ifndef HIP_PACKAGE_VERSION_FLAT
#error "HIP_PACKAGE_VERSION_FLAT undefined"
#endif

/// [iGemmfwd][test_conv2d][gfx906][half] Verification failed
/// https://github.com/ROCm/MIOpen/issues/936
/// WORKAROUND_ISSUE_936

/// Mismatch in ConvHipImplicitGemmV4R1Fwd
/// https://github.com/ROCm/MIOpen/issues/2038
/// WORKAROUND_ISSUE_2038

#define SOLVER_NAME ConvHipImplicitGemmV4R1Fwd

namespace {

auto GetConvTestCases(miopenDataType_t datatype)
{
    using TestCase = miopen::unit_tests::ConvTestCase;

    return std::vector{
        // clang-format off
        TestCase{{256, 32, 27, 27}, {128, 32, 1, 1}, {0, 0}, {1, 1}, {1, 1}, datatype},
        // clang-format on
    };
}

// FP16/BF16 weights are read in vectors of up to 4 taps. The first two filters have a number of
// taps (Y*X) that is not a multiple of 4, the last one has.
auto GetConvTestCasesMultiTapFilter(miopenDataType_t datatype)
{
    using TestCase = miopen::unit_tests::ConvTestCase;

    return std::vector{
        // clang-format off
        TestCase{{16, 64, 16, 16}, {128, 64, 3, 3}, {1, 1}, {1, 1}, {1, 1}, datatype},
        TestCase{{8, 32, 94, 2}, {128, 32, 5, 1}, {2, 0}, {3, 1}, {1, 1}, datatype},
        TestCase{{16, 64, 32, 32}, {128, 64, 4, 4}, {1, 1}, {2, 2}, {1, 1}, datatype},
        // clang-format on
    };
}

auto GetConvTestCasesOddBlocks(miopenDataType_t datatype)
{
    using TestCase = miopen::unit_tests::ConvTestCase;

    return std::vector{
        // clang-format off
        TestCase{{16, 32, 16, 16}, {128, 32, 1, 1}, {0, 0}, {1, 1}, {1, 1}, datatype},
        TestCase{{16, 64, 16, 16}, {256, 32, 1, 1}, {0, 0}, {1, 1}, {1, 1}, 2, datatype},
        // clang-format on
    };
}

template <miopenDataType_t datatype>
miopen::unit_tests::UnitTestConvSolverParams GetTestParams(std::size_t tuning_iterations = 5)
{
    Gpu supported_gpus = Gpu::gfx900 | Gpu::gfx906 | Gpu::gfx908 | Gpu::gfx90A | Gpu::gfx103X;
    if constexpr(datatype != miopenFloat)
    {
        // gfx12 lacks v_mac_f32 (uses v_fmac_f32), so the FP32 path is blocked
        // by GfxHasMissingFp32Intrinsics. FP16/BF16 use different asm and work.
        supported_gpus = supported_gpus | Gpu::gfx120X;
    }
    auto p = miopen::unit_tests::UnitTestConvSolverParams(supported_gpus);
    p.Tunable(tuning_iterations);
    p.SetConvAttrFp16Alt(0);
    /// \todo 250.0f is too much. The solver needs to be checked.
    p.SetTolerance(Gpu::gfx908, miopenHalf, 250.0f);
    p.SetTolerance(Gpu::gfx90A, miopenHalf, 250.0f);
    p.SetTolerance(Gpu::gfx908, miopenBFloat16, 30.0f);
    p.SetTolerance(Gpu::gfx90A, miopenBFloat16, 30.0f);
    return p;
}

miopen::unit_tests::UnitTestConvSolverParams GetTestParamsFP16()
{
    return GetTestParams<miopenHalf>();
}
miopen::unit_tests::UnitTestConvSolverParams GetTestParamsBFP16()
{
    return GetTestParams<miopenBFloat16>();
}
miopen::unit_tests::UnitTestConvSolverParams GetTestParamsFP32()
{
    return GetTestParams<miopenFloat>();
}

// The search picks a config by time, so it may or may not land on one that reads vectors. The
// default config always does for these cases.
template <miopenDataType_t datatype>
miopen::unit_tests::UnitTestConvSolverParams GetTestParamsDefaultConfig()
{
    return GetTestParams<datatype>(0);
}

// EPerBlock is 16, so C*Y*X / EPack = 16 is a single block. An odd number of blocks takes the
// single-block tail of the double-buffered loop. The default config avoids it, the search does not.
auto GetOddBlocksSolver()
{
    using Solver = miopen::solver::conv::ConvHipImplicitGemmV4R1Fwd;
    return miopen::unit_tests::ConvHipImplicitGemmV4R1FixedConfig<Solver>{
        "8,64,16,2,2,2,4,2,4,4,16,1,8,1,4,32"};
}

} // namespace

using GPU_UnitTestConvSolverHipImplicitGemmV4R1Fwd_FP16  = GPU_UnitTestConvSolverFwd_FP16;
using GPU_UnitTestConvSolverHipImplicitGemmV4R1Fwd_BFP16 = GPU_UnitTestConvSolverFwd_BFP16;
using GPU_UnitTestConvSolverHipImplicitGemmV4R1Fwd_FP32  = GPU_UnitTestConvSolverFwd_FP32;
using CPU_UnitTestConvSolverHipImplicitGemmV4R1FwdDevApplicabilityFwd_FP16 =
    CPU_UnitTestConvSolverDevApplicabilityFwd_NONE;
using CPU_UnitTestConvSolverHipImplicitGemmV4R1FwdDevApplicabilityFwd_FP32 =
    CPU_UnitTestConvSolverDevApplicabilityFwd_NONE;

TEST_P(GPU_UnitTestConvSolverHipImplicitGemmV4R1Fwd_FP16, SOLVER_NAME)
{
    this->RunTest(miopen::solver::conv::ConvHipImplicitGemmV4R1Fwd{});
};

TEST_P(GPU_UnitTestConvSolverHipImplicitGemmV4R1Fwd_BFP16, SOLVER_NAME)
{
    this->RunTest(miopen::solver::conv::ConvHipImplicitGemmV4R1Fwd{});
};

TEST_P(GPU_UnitTestConvSolverHipImplicitGemmV4R1Fwd_FP32, SOLVER_NAME)
{
    this->RunTest(miopen::solver::conv::ConvHipImplicitGemmV4R1Fwd{});
};

TEST_P(CPU_UnitTestConvSolverHipImplicitGemmV4R1FwdDevApplicabilityFwd_FP16, SOLVER_NAME)
{
    this->RunTest(miopen::solver::conv::ConvHipImplicitGemmV4R1Fwd{});
};

TEST_P(CPU_UnitTestConvSolverHipImplicitGemmV4R1FwdDevApplicabilityFwd_FP32, SOLVER_NAME)
{
    this->RunTest(miopen::solver::conv::ConvHipImplicitGemmV4R1Fwd{});
};

using GPU_UnitTestConvSolverHipImplicitGemmV4R1FwdOddBlocks_FP16 = GPU_UnitTestConvSolverFwd_FP16;
TEST_P(GPU_UnitTestConvSolverHipImplicitGemmV4R1FwdOddBlocks_FP16, SOLVER_NAME)
{
    this->RunTest(GetOddBlocksSolver());
};

using GPU_UnitTestConvSolverHipImplicitGemmV4R1FwdOddBlocks_BFP16 = GPU_UnitTestConvSolverFwd_BFP16;
TEST_P(GPU_UnitTestConvSolverHipImplicitGemmV4R1FwdOddBlocks_BFP16, SOLVER_NAME)
{
    this->RunTest(GetOddBlocksSolver());
};

// Quick tests
INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverHipImplicitGemmV4R1Fwd_FP16,
                         testing::Combine(testing::Values(GetTestParamsFP16()),
                                          testing::Values(miopenConvolutionAlgoImplicitGEMM),
                                          testing::ValuesIn(GetConvTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverHipImplicitGemmV4R1Fwd_BFP16,
                         testing::Combine(testing::Values(GetTestParamsBFP16()),
                                          testing::Values(miopenConvolutionAlgoImplicitGEMM),
                                          testing::ValuesIn(GetConvTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverHipImplicitGemmV4R1Fwd_FP32,
                         testing::Combine(testing::Values(GetTestParamsFP32()),
                                          testing::Values(miopenConvolutionAlgoImplicitGEMM),
                                          testing::ValuesIn(GetConvTestCases(miopenFloat))));

INSTANTIATE_TEST_SUITE_P(
    QuickMultiTapFilter,
    GPU_UnitTestConvSolverHipImplicitGemmV4R1Fwd_FP16,
    testing::Combine(testing::Values(GetTestParamsDefaultConfig<miopenHalf>()),
                     testing::Values(miopenConvolutionAlgoImplicitGEMM),
                     testing::ValuesIn(GetConvTestCasesMultiTapFilter(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    QuickMultiTapFilter,
    GPU_UnitTestConvSolverHipImplicitGemmV4R1Fwd_BFP16,
    testing::Combine(testing::Values(GetTestParamsDefaultConfig<miopenBFloat16>()),
                     testing::Values(miopenConvolutionAlgoImplicitGEMM),
                     testing::ValuesIn(GetConvTestCasesMultiTapFilter(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(
    Quick,
    GPU_UnitTestConvSolverHipImplicitGemmV4R1FwdOddBlocks_FP16,
    testing::Combine(testing::Values(GetTestParamsFP16()),
                     testing::Values(miopenConvolutionAlgoImplicitGEMM),
                     testing::ValuesIn(GetConvTestCasesOddBlocks(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    Quick,
    GPU_UnitTestConvSolverHipImplicitGemmV4R1FwdOddBlocks_BFP16,
    testing::Combine(testing::Values(GetTestParamsBFP16()),
                     testing::Values(miopenConvolutionAlgoImplicitGEMM),
                     testing::ValuesIn(GetConvTestCasesOddBlocks(miopenBFloat16))));

// Device applicability test
INSTANTIATE_TEST_SUITE_P(Quick,
                         CPU_UnitTestConvSolverHipImplicitGemmV4R1FwdDevApplicabilityFwd_FP16,
                         testing::Combine(testing::Values(GetTestParamsFP16()),
                                          testing::Values(GetConvTestCases(miopenHalf)[0])));

INSTANTIATE_TEST_SUITE_P(Quick,
                         CPU_UnitTestConvSolverHipImplicitGemmV4R1FwdDevApplicabilityFwd_FP32,
                         testing::Combine(testing::Values(GetTestParamsFP32()),
                                          testing::Values(GetConvTestCases(miopenFloat)[0])));
