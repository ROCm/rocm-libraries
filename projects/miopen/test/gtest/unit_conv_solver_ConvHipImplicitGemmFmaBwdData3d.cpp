// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "unit_conv_solver.hpp"

namespace {

auto GetConvTestCases(miopenDataType_t datatype)
{
    using TestCase = miopen::unit_tests::ConvTestCase;
    return std::vector{
        // clang-format off
        TestCase{{1, 15, 9, 11, 13}, {15, 15, 3, 3, 3}, {2, 2, 2}, {1, 1, 1}, {2, 2, 2}, 1, datatype},
        TestCase{{2, 6, 7, 9, 11}, {10, 3, 2, 3, 1}, {0, 1, 0}, {1, 1, 1}, {1, 1, 1}, 2, datatype},
        TestCase{{1, 37, 5, 6, 7}, {17, 37, 1, 1, 1}, {0, 0, 0}, {1, 1, 1}, {1, 1, 1}, 1, datatype},

        // Unequal phase sizes and phases with no contributing filter elements.
        TestCase{{2, 5, 8, 9, 13}, {7, 5, 2, 3, 2}, {1, 1, 0}, {2, 3, 4}, {2, 1, 1}, 1, datatype},
        TestCase{{1, 67, 4, 5, 6}, {3, 67, 3, 3, 3}, {1, 1, 1}, {2, 2, 2}, {1, 1, 1}, 1, datatype},
        TestCase{{1, 7, 6, 9, 8}, {13, 7, 3, 2, 3}, {1, 0, 2}, {1, 2, 1}, {1, 1, 2}, datatype, miopenTensorNDHWC},
        // Each NDHWC group has a second channel tile with just one active channel.
        TestCase{{1, 258, 3, 4, 5}, {6, 129, 2, 2, 2}, {0, 0, 0}, {1, 2, 1}, {1, 1, 1}, 2, datatype, miopenTensorNDHWC},
        // clang-format on
    };
}

const auto& GetTestParams()
{
    static const auto params = [] {
        auto p = miopen::unit_tests::UnitTestConvSolverParams(
            Gpu::gfx103X | Gpu::gfx110X | Gpu::gfx115X | Gpu::gfx117X | Gpu::gfx120X);
        p.UseCpuRef();
        return p;
    }();
    return params;
}

bool IsApplicableFor(miopen::ExecutionContext& ctx,
                     std::vector<size_t>&& x,
                     std::vector<size_t>&& w,
                     std::vector<int>&& pad,
                     std::vector<int>&& stride,
                     std::vector<int>&& dilation,
                     int groups,
                     miopenDataType_t type)
{
    using TestCase = miopen::unit_tests::ConvTestCase;
    auto problem   = TestCase{std::move(x),
                            std::move(w),
                            std::move(pad),
                            std::move(stride),
                            std::move(dilation),
                            groups,
                            type}
                       .GetProblemDescription(miopen::conv::Direction::BackwardData);
    problem.SetupFloats(ctx);
    return miopen::solver::conv::ConvHipImplicitGemmFmaBwdData3d{}.IsApplicable(ctx, problem);
}

} // namespace

using GPU_UnitTestConvSolverHipImplicitGemmFmaBwdData3d_FP32  = GPU_UnitTestConvSolverBwd_FP32;
using GPU_UnitTestConvSolverHipImplicitGemmFmaBwdData3d_FP16  = GPU_UnitTestConvSolverBwd_FP16;
using GPU_UnitTestConvSolverHipImplicitGemmFmaBwdData3d_BFP16 = GPU_UnitTestConvSolverBwd_BFP16;
using CPU_UnitTestConvSolverHipImplicitGemmFmaBwdData3dDevApplicabilityBwd_NONE =
    CPU_UnitTestConvSolverDevApplicabilityBwd_NONE;
using CPU_UnitTestConvSolverHipImplicitGemmFmaBwdData3dBounds_NONE = testing::TestWithParam<int>;

TEST_P(GPU_UnitTestConvSolverHipImplicitGemmFmaBwdData3d_FP32, ConvHipImplicitGemmFmaBwdData3d)
{
    this->RunTest(miopen::solver::conv::ConvHipImplicitGemmFmaBwdData3d{});
}

TEST_P(GPU_UnitTestConvSolverHipImplicitGemmFmaBwdData3d_FP16, ConvHipImplicitGemmFmaBwdData3d)
{
    this->RunTest(miopen::solver::conv::ConvHipImplicitGemmFmaBwdData3d{});
}

TEST_P(GPU_UnitTestConvSolverHipImplicitGemmFmaBwdData3d_BFP16, ConvHipImplicitGemmFmaBwdData3d)
{
    this->RunTest(miopen::solver::conv::ConvHipImplicitGemmFmaBwdData3d{});
}

TEST_P(CPU_UnitTestConvSolverHipImplicitGemmFmaBwdData3dDevApplicabilityBwd_NONE,
       ConvHipImplicitGemmFmaBwdData3d)
{
    this->RunTest(miopen::solver::conv::ConvHipImplicitGemmFmaBwdData3d{});
}

TEST_P(CPU_UnitTestConvSolverHipImplicitGemmFmaBwdData3dBounds_NONE,
       ConvHipImplicitGemmFmaBwdData3d)
{
    auto gfx1151 = MockHandle{DevDescription{"gfx1151", 20, 32}, true};

    auto ctx = miopen::ExecutionContext{&gfx1151};
    EXPECT_TRUE(IsApplicableFor(ctx,
                                {1, 15, 256, 256, 256},
                                {15, 15, 3, 3, 3},
                                {16, 16, 16},
                                {1, 1, 1},
                                {16, 16, 16},
                                1,
                                miopenFloat));
    EXPECT_FALSE(
        IsApplicableFor(ctx, {1, 8, 8, 8}, {8, 8, 3, 3}, {1, 1}, {1, 1}, {1, 1}, 1, miopenFloat));
    EXPECT_FALSE(IsApplicableFor(
        ctx, {1, 8, 8, 8, 8}, {8, 8, 3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, 1, miopenInt8));

    EXPECT_FALSE(IsApplicableFor(
        ctx, {1, 8, 64, 8, 8}, {8, 8, 3, 3, 3}, {1, 1, 1}, {17, 1, 1}, {1, 1, 1}, 1, miopenFloat));
}

TEST_P(CPU_UnitTestConvSolverHipImplicitGemmFmaBwdData3dBounds_NONE, GroupedDescriptors)
{
    auto gfx1010             = MockHandle{DevDescription{"gfx1010", 40, 32}, true};
    auto ctx                 = miopen::ExecutionContext{&gfx1010};
    constexpr auto direction = miopen::conv::Direction::BackwardData;
    const auto base =
        miopen::unit_tests::ConvTestCase{
            {2, 6, 5, 5, 5}, {8, 3, 3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, 2, miopenFloat}
            .GetProblemDescription(direction);
    const auto applicable = [&](int batch, int channels, int filters, int channels_per_group) {
        const miopen::TensorDescriptor dy{miopenFloat, {batch, channels, 5, 5, 5}};
        const miopen::TensorDescriptor weights{miopenFloat, {filters, channels_per_group, 3, 3, 3}};
        const miopen::conv::ProblemDescription problem{
            dy, weights, base.GetOut(), base.GetConv(), direction};
        problem.SetupFloats(ctx);
        return miopen::solver::conv::ConvHipImplicitGemmFmaBwdData3d{}.IsApplicable(ctx, problem);
    };
    EXPECT_TRUE(applicable(2, 8, 8, 3));
    EXPECT_FALSE(applicable(3, 8, 8, 3)); // Batch mismatch
    EXPECT_FALSE(applicable(2, 8, 6, 3)); // Fewer filters than dy channels
    EXPECT_FALSE(applicable(2, 8, 8, 2)); // Too few channels per filter
    EXPECT_FALSE(applicable(2, 7, 7, 3)); // Uneven output groups
}

// Quick tests
INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverHipImplicitGemmFmaBwdData3d_FP32,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoImplicitGEMM),
                                          testing::ValuesIn(GetConvTestCases(miopenFloat))));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverHipImplicitGemmFmaBwdData3d_FP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoImplicitGEMM),
                                          testing::ValuesIn(GetConvTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverHipImplicitGemmFmaBwdData3d_BFP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoImplicitGEMM),
                                          testing::ValuesIn(GetConvTestCases(miopenBFloat16))));

// Device applicability test
INSTANTIATE_TEST_SUITE_P(Quick,
                         CPU_UnitTestConvSolverHipImplicitGemmFmaBwdData3dDevApplicabilityBwd_NONE,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(GetConvTestCases(miopenFloat)[0])));

INSTANTIATE_TEST_SUITE_P(Quick,
                         CPU_UnitTestConvSolverHipImplicitGemmFmaBwdData3dBounds_NONE,
                         testing::Values(0));
