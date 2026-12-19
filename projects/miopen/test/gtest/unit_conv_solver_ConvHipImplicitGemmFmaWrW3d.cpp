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

        // Exercise multiple partial sums and a final block with inactive lanes.
        TestCase{{1, 3, 12, 15, 37}, {7, 3, 3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, 1, datatype},
        TestCase{{2, 7, 11, 9, 31}, {13, 7, 3, 2, 3}, {1, 0, 2}, {1, 1, 1}, {1, 1, 2}, 1, datatype},

        // Stride and dilation differ on each axis. Both layouts have partial channel tiles.
        TestCase{{2, 6, 11, 13, 17}, {10, 3, 2, 3, 4}, {1, 2, 1}, {2, 3, 1}, {2, 1, 2}, 2, datatype},
        TestCase{{2, 6, 11, 13, 17}, {10, 3, 2, 3, 4}, {1, 2, 1}, {2, 3, 1}, {2, 1, 2}, 2, datatype, miopenTensorNDHWC},
        // Exercise the channel-last weight layout with multiple spatial splits.
        TestCase{{1, 9, 13, 16, 23}, {11, 9, 3, 2, 3}, {1, 1, 2}, {1, 1, 1}, {1, 2, 2}, 1, datatype, miopenTensorNDHWC},
        TestCase{{1, 5, 9, 11, 13}, {10, 1, 3, 3, 3}, {1, 1, 1}, {2, 2, 2}, {1, 1, 1}, 5, datatype, miopenTensorNDHWC},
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
                       .GetProblemDescription(miopen::conv::Direction::BackwardWeights);
    problem.SetupFloats(ctx);
    return miopen::solver::conv::ConvHipImplicitGemmFmaWrW3d{}.IsApplicable(ctx, problem);
}

} // namespace

using GPU_UnitTestConvSolverHipImplicitGemmFmaWrW3d_FP32  = GPU_UnitTestConvSolverWrw_FP32;
using GPU_UnitTestConvSolverHipImplicitGemmFmaWrW3d_FP16  = GPU_UnitTestConvSolverWrw_FP16;
using GPU_UnitTestConvSolverHipImplicitGemmFmaWrW3d_BFP16 = GPU_UnitTestConvSolverWrw_BFP16;
using CPU_UnitTestConvSolverHipImplicitGemmFmaWrW3dDevApplicabilityWrw_NONE =
    CPU_UnitTestConvSolverDevApplicabilityWrw_NONE;
using CPU_UnitTestConvSolverHipImplicitGemmFmaWrW3dBounds_NONE = testing::TestWithParam<int>;

TEST_P(GPU_UnitTestConvSolverHipImplicitGemmFmaWrW3d_FP32, ConvHipImplicitGemmFmaWrW3d)
{
    this->RunTest(miopen::solver::conv::ConvHipImplicitGemmFmaWrW3d{});
}

TEST_P(GPU_UnitTestConvSolverHipImplicitGemmFmaWrW3d_FP16, ConvHipImplicitGemmFmaWrW3d)
{
    this->RunTest(miopen::solver::conv::ConvHipImplicitGemmFmaWrW3d{});
}

TEST_P(GPU_UnitTestConvSolverHipImplicitGemmFmaWrW3d_BFP16, ConvHipImplicitGemmFmaWrW3d)
{
    this->RunTest(miopen::solver::conv::ConvHipImplicitGemmFmaWrW3d{});
}

TEST_P(CPU_UnitTestConvSolverHipImplicitGemmFmaWrW3dDevApplicabilityWrw_NONE,
       ConvHipImplicitGemmFmaWrW3d)
{
    this->RunTest(miopen::solver::conv::ConvHipImplicitGemmFmaWrW3d{});
}

TEST_P(CPU_UnitTestConvSolverHipImplicitGemmFmaWrW3dBounds_NONE, ConvHipImplicitGemmFmaWrW3d)
{
    auto gfx1151 = MockHandle{DevDescription{"gfx1151", 20, 32}, true};

    auto ctx = miopen::ExecutionContext{&gfx1151};
    const miopen::solver::conv::ConvHipImplicitGemmFmaWrW3d solver;
    for(auto type : {miopenFloat, miopenHalf, miopenBFloat16})
    {
        auto problem = miopen::unit_tests::ConvTestCase{{1, 15, 256, 256, 256},
                                                        {15, 15, 3, 3, 3},
                                                        {16, 16, 16},
                                                        {1, 1, 1},
                                                        {16, 16, 16},
                                                        1,
                                                        type}
                           .GetProblemDescription(miopen::conv::Direction::BackwardWeights);
        problem.SetupFloats(ctx);
        ASSERT_TRUE(solver.IsApplicable(ctx, problem));
        EXPECT_EQ(solver.GetWorkspaceSize(ctx, problem), sizeof(float) * 256 * 15 * 15 * 27);
    }
    // One FP32 partial fits exactly at 4096 x 4096, even for 16-bit weights.
    EXPECT_TRUE(IsApplicableFor(ctx,
                                {1, 4096, 2, 2, 2},
                                {4096, 4096, 1, 1, 1},
                                {0, 0, 0},
                                {1, 1, 1},
                                {1, 1, 1},
                                1,
                                miopenHalf));
    EXPECT_FALSE(IsApplicableFor(ctx,
                                 {1, 4096, 2, 2, 2},
                                 {4097, 4096, 1, 1, 1},
                                 {0, 0, 0},
                                 {1, 1, 1},
                                 {1, 1, 1},
                                 1,
                                 miopenHalf));
    EXPECT_FALSE(
        IsApplicableFor(ctx, {1, 8, 8, 8}, {8, 8, 3, 3}, {1, 1}, {1, 1}, {1, 1}, 1, miopenFloat));
    EXPECT_FALSE(IsApplicableFor(
        ctx, {1, 8, 8, 8, 8}, {8, 8, 3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, 1, miopenInt8));

    EXPECT_TRUE(IsApplicableFor(
        ctx, {1, 8, 8, 8, 8}, {8, 8, 3, 3, 3}, {1, 1, 1}, {2, 1, 1}, {1, 1, 1}, 1, miopenFloat));
}

TEST_P(CPU_UnitTestConvSolverHipImplicitGemmFmaWrW3dBounds_NONE, GroupedDescriptors)
{
    auto gfx1010             = MockHandle{DevDescription{"gfx1010", 40, 32}, true};
    auto ctx                 = miopen::ExecutionContext{&gfx1010};
    constexpr auto direction = miopen::conv::Direction::BackwardWeights;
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
        return miopen::solver::conv::ConvHipImplicitGemmFmaWrW3d{}.IsApplicable(ctx, problem);
    };
    EXPECT_TRUE(applicable(2, 8, 8, 3));
    EXPECT_FALSE(applicable(3, 8, 8, 3)); // Batch mismatch
    EXPECT_FALSE(applicable(2, 8, 6, 3)); // Fewer filters than dy channels
    EXPECT_FALSE(applicable(2, 8, 8, 2)); // Too few channels per filter
    EXPECT_FALSE(applicable(2, 7, 7, 3)); // Uneven output groups
}

// Quick tests
INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverHipImplicitGemmFmaWrW3d_FP32,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoImplicitGEMM),
                                          testing::ValuesIn(GetConvTestCases(miopenFloat))));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverHipImplicitGemmFmaWrW3d_FP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoImplicitGEMM),
                                          testing::ValuesIn(GetConvTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverHipImplicitGemmFmaWrW3d_BFP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoImplicitGEMM),
                                          testing::ValuesIn(GetConvTestCases(miopenBFloat16))));

// Device applicability test
INSTANTIATE_TEST_SUITE_P(Quick,
                         CPU_UnitTestConvSolverHipImplicitGemmFmaWrW3dDevApplicabilityWrw_NONE,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(GetConvTestCases(miopenFloat)[0])));

INSTANTIATE_TEST_SUITE_P(Quick,
                         CPU_UnitTestConvSolverHipImplicitGemmFmaWrW3dBounds_NONE,
                         testing::Values(0));
