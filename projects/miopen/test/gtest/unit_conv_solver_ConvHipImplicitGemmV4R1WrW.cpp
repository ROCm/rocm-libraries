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

#define SOLVER_NAME ConvHipImplicitGemmV4R1WrW

namespace {

auto GetConvTestCases(miopenDataType_t datatype)
{
    using TestCase = miopen::unit_tests::ConvTestCase;

    return std::vector{
        // clang-format off
        TestCase{{64, 64, 55, 55}, {64, 64, 1, 1}, {0, 0}, {1, 1}, {1, 1}, datatype},
        // clang-format on
    };
}

auto GetConvTestCasesOddBlocks(miopenDataType_t datatype)
{
    using TestCase = miopen::unit_tests::ConvTestCase;

    return std::vector{
        // clang-format off
        TestCase{{16, 128, 3, 3}, {128, 128, 1, 1}, {0, 0}, {1, 1}, {1, 1}, datatype},
        // clang-format on
    };
}

template <miopenDataType_t datatype>
miopen::unit_tests::UnitTestConvSolverParams GetTestParams()
{
    Gpu supported_gpus = Gpu::gfx900 | Gpu::gfx906 | Gpu::gfx908 | Gpu::gfx90A | Gpu::gfx103X;
    if constexpr(datatype != miopenFloat)
    {
        // gfx12 lacks v_mac_f32 (uses v_fmac_f32), so the FP32 path is blocked
        // by GfxHasMissingFp32Intrinsics. FP16/BF16 use different asm and work.
        supported_gpus = supported_gpus | Gpu::gfx120X;
    }
    auto p = miopen::unit_tests::UnitTestConvSolverParams(supported_gpus);
    p.Tunable(5);
    p.SetConvAttrFp16Alt(0);
    /// The large FP32 tolerance reflects FP32 accumulation order over K = N * Ho * Wo = 193600
    /// with zero-mean random data, not a solver defect: the solver was verified to be exact on
    /// integer data.
    p.SetTolerance(Gpu::gfx908, miopenFloat, 40.0f);
    p.SetTolerance(Gpu::gfx90A, miopenFloat, 40.0f);
    p.SetTolerance(Gpu::gfx103X, miopenFloat, 40.0f);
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

// EPerBlock is 8, so N*Ho*Wo / EPack = 72 is 9 blocks. An odd number of blocks takes the
// single-block tail of the double-buffered loop. The default config avoids it, the search does not.
auto GetOddBlocksSolver()
{
    using Solver = miopen::solver::conv::ConvHipImplicitGemmV4R1WrW;
    return miopen::unit_tests::ConvHipImplicitGemmV4R1FixedConfig<Solver>{
        "8,128,8,2,4,4,4,4,4,2,8,1,8,2,2,64"};
}

} // namespace

using GPU_UnitTestConvSolverHipImplicitGemmV4R1WrW_FP16  = GPU_UnitTestConvSolverWrw_FP16;
using GPU_UnitTestConvSolverHipImplicitGemmV4R1WrW_BFP16 = GPU_UnitTestConvSolverWrw_BFP16;
using GPU_UnitTestConvSolverHipImplicitGemmV4R1WrW_FP32  = GPU_UnitTestConvSolverWrw_FP32;
using CPU_UnitTestConvSolverHipImplicitGemmV4R1WrWDevApplicabilityWrw_FP16 =
    CPU_UnitTestConvSolverDevApplicabilityWrw_NONE;
using CPU_UnitTestConvSolverHipImplicitGemmV4R1WrWDevApplicabilityWrw_FP32 =
    CPU_UnitTestConvSolverDevApplicabilityWrw_NONE;

TEST_P(GPU_UnitTestConvSolverHipImplicitGemmV4R1WrW_FP16, SOLVER_NAME)
{
    this->RunTest(miopen::solver::conv::ConvHipImplicitGemmV4R1WrW{});
};

TEST_P(GPU_UnitTestConvSolverHipImplicitGemmV4R1WrW_BFP16, SOLVER_NAME)
{
    this->RunTest(miopen::solver::conv::ConvHipImplicitGemmV4R1WrW{});
};

TEST_P(GPU_UnitTestConvSolverHipImplicitGemmV4R1WrW_FP32, SOLVER_NAME)
{
    this->RunTest(miopen::solver::conv::ConvHipImplicitGemmV4R1WrW{});
};

TEST_P(CPU_UnitTestConvSolverHipImplicitGemmV4R1WrWDevApplicabilityWrw_FP16, SOLVER_NAME)
{
    this->RunTest(miopen::solver::conv::ConvHipImplicitGemmV4R1WrW{});
};

TEST_P(CPU_UnitTestConvSolverHipImplicitGemmV4R1WrWDevApplicabilityWrw_FP32, SOLVER_NAME)
{
    this->RunTest(miopen::solver::conv::ConvHipImplicitGemmV4R1WrW{});
};

using GPU_UnitTestConvSolverHipImplicitGemmV4R1WrWOddBlocks_FP16 = GPU_UnitTestConvSolverWrw_FP16;
TEST_P(GPU_UnitTestConvSolverHipImplicitGemmV4R1WrWOddBlocks_FP16, SOLVER_NAME)
{
    this->RunTest(GetOddBlocksSolver());
};

using GPU_UnitTestConvSolverHipImplicitGemmV4R1WrWOddBlocks_BFP16 = GPU_UnitTestConvSolverWrw_BFP16;
TEST_P(GPU_UnitTestConvSolverHipImplicitGemmV4R1WrWOddBlocks_BFP16, SOLVER_NAME)
{
    this->RunTest(GetOddBlocksSolver());
};

// Quick tests
INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverHipImplicitGemmV4R1WrW_FP16,
                         testing::Combine(testing::Values(GetTestParamsFP16()),
                                          testing::Values(miopenConvolutionAlgoImplicitGEMM),
                                          testing::ValuesIn(GetConvTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverHipImplicitGemmV4R1WrW_BFP16,
                         testing::Combine(testing::Values(GetTestParamsBFP16()),
                                          testing::Values(miopenConvolutionAlgoImplicitGEMM),
                                          testing::ValuesIn(GetConvTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverHipImplicitGemmV4R1WrW_FP32,
                         testing::Combine(testing::Values(GetTestParamsFP32()),
                                          testing::Values(miopenConvolutionAlgoImplicitGEMM),
                                          testing::ValuesIn(GetConvTestCases(miopenFloat))));

INSTANTIATE_TEST_SUITE_P(
    Quick,
    GPU_UnitTestConvSolverHipImplicitGemmV4R1WrWOddBlocks_FP16,
    testing::Combine(testing::Values(GetTestParamsFP16()),
                     testing::Values(miopenConvolutionAlgoImplicitGEMM),
                     testing::ValuesIn(GetConvTestCasesOddBlocks(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(
    Quick,
    GPU_UnitTestConvSolverHipImplicitGemmV4R1WrWOddBlocks_BFP16,
    testing::Combine(testing::Values(GetTestParamsBFP16()),
                     testing::Values(miopenConvolutionAlgoImplicitGEMM),
                     testing::ValuesIn(GetConvTestCasesOddBlocks(miopenBFloat16))));

// Device applicability test
INSTANTIATE_TEST_SUITE_P(Quick,
                         CPU_UnitTestConvSolverHipImplicitGemmV4R1WrWDevApplicabilityWrw_FP16,
                         testing::Combine(testing::Values(GetTestParamsFP16()),
                                          testing::Values(GetConvTestCases(miopenHalf)[0])));

INSTANTIATE_TEST_SUITE_P(Quick,
                         CPU_UnitTestConvSolverHipImplicitGemmV4R1WrWDevApplicabilityWrw_FP32,
                         testing::Combine(testing::Values(GetTestParamsFP32()),
                                          testing::Values(GetConvTestCases(miopenFloat)[0])));
