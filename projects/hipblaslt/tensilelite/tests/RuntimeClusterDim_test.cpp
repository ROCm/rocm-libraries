// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// A solution with ClusterDim [-1, -1] leaves the cluster shape to the host,
// which picks it per problem from the launch grid. These tests cover the pick,
// the launch that uses it, and the solutions the loader refuses.

#include <gtest/gtest.h>

#include <Tensile/ContractionSolution.hpp>
#include <Tensile/Tensile.hpp>

#include "FallbackTestUtils.hpp"

#include <optional>
#include <stdexcept>

using namespace TensileLite;

namespace
{
    // HIP declares a global dim3 as well.
    using Grid = TensileLite::dim3;

    constexpr size_t kMaxClusters = KernelInvocation::MaxClusterGridDimYZ;

    void configureSolution(ContractionSolution& solution, ClusterDim clusterDim)
    {
        solution.kernelName                      = "runtime_cluster_dim_probe";
        solution.sizeMapping.macroTile           = Grid(128, 128, 1);
        solution.sizeMapping.depthU              = 64;
        solution.sizeMapping.workGroupSize       = Grid(256, 1, 1);
        solution.sizeMapping.waveNum             = 4;
        solution.sizeMapping.matrixInstruction   = {16, 16, 4, 1};
        solution.sizeMapping.globalSplitU        = 1;
        solution.sizeMapping.workGroupMapping    = 1;
        solution.sizeMapping.workGroupMappingXCC = 1;
        solution.sizeMapping.CUOccupancy         = 1;
        solution.sizeMapping.clusterDim          = clusterDim;
        solution.internalArgsSupport.version     = 1;
        solution.internalArgsSupport.useUniversalArgs = true;
    }

    // An M x N GEMM over mTiles x nTiles tiles of 128 x 128.
    ContractionProblemGemm tiledProblem(size_t mTiles, size_t nTiles, size_t gsu = 1)
    {
        const size_t m = 128 * mTiles, n = 128 * nTiles, k = 64;
        auto problem = ContractionProblemGemm::GEMM(false, false, m, n, k, m, k, m, 1.0, false, 1);
        problem.setComputeInputTypeA(rocisa::DataType::Float);
        problem.setComputeInputTypeB(rocisa::DataType::Float);
        problem.setAlphaType(rocisa::DataType::Float);
        problem.setBetaType(rocisa::DataType::Float);
        problem.setParams().setGSU(gsu);
        return problem;
    }

    AMDGPU device()
    {
        return TensileLite::testing::makeDevice(
            TensileLite::testing::_MI350_CHIP_ID, TensileLite::testing::_CPX_CU, "mi350cpx");
    }

    std::optional<Grid> pick(size_t x, size_t y, size_t z = 1)
    {
        return ContractionSolution::selectRuntimeClusterDim(Grid(x, y, z));
    }

}

TEST(RuntimeClusterDim, PicksTheShapeThatPadsTheFewestWorkgroups)
{
    // 3x4 and 6x2 divide 6 x 4 with 12 workgroups, the most of any shape that pads nothing.
    EXPECT_EQ(pick(6, 4), Grid(3, 4, 1));
    EXPECT_EQ(pick(5, 3), Grid(5, 3, 1));
    EXPECT_EQ(pick(8, 1), Grid(8, 1, 1));
    EXPECT_EQ(pick(1, 8), Grid(1, 8, 1));
    EXPECT_EQ(pick(1, 13), Grid(1, 13, 1));
}

TEST(RuntimeClusterDim, BreaksTiesBySizeThenSquarenessThenWidth)
{
    // 2x8, 4x4 and 8x2 all divide 32 x 32 with 16 workgroups; 4x4 has the smallest x + y.
    EXPECT_EQ(pick(32, 32), Grid(4, 4, 1));
    // A single tile pads one workgroup with 2x1 or 1x2; the wider one wins.
    EXPECT_EQ(pick(1, 1), Grid(2, 1, 1));
}

TEST(RuntimeClusterDim, AlwaysPicksMoreThanOneWorkgroupWithinTheClusterLimits)
{
    for(size_t x = 1; x <= 40; ++x)
        for(size_t y = 1; y <= 40; ++y)
        {
            SCOPED_TRACE(::testing::Message() << x << 'x' << y);
            auto shape = pick(x, y);
            ASSERT_TRUE(shape.has_value());
            EXPECT_GE(shape->x * shape->y, 2u);
            EXPECT_LE(shape->x * shape->y, 16u);
            EXPECT_LE(shape->x, 15u);
            EXPECT_LE(shape->y, 15u);
            EXPECT_EQ(shape->z, 1u);
        }
}

TEST(RuntimeClusterDim, KeepsTheClusterCountsWithinTheLaunchLimit)
{
    // 4 * 65535 + 1 rows need a height of at least 5; 11 divides them.
    EXPECT_EQ(pick(16, 4 * kMaxClusters + 1), Grid(1, 11, 1));
    EXPECT_EQ(pick(16, 8 * kMaxClusters), Grid(2, 8, 1));
    EXPECT_EQ(pick(16, 15 * kMaxClusters), Grid(1, 15, 1));
    EXPECT_EQ(pick(16, 15 * kMaxClusters + 1), std::nullopt);
    // The batch count is the cluster count in z, which no shape divides.
    EXPECT_TRUE(pick(8, 8, kMaxClusters).has_value());
    EXPECT_EQ(pick(8, 8, kMaxClusters + 1), std::nullopt);
}

TEST(RuntimeClusterDim, ResolveReturnsAFixedShapeAsDeclared)
{
    auto hardware = device();
    auto problem  = tiledProblem(6, 4);
    for(auto declared : {ClusterDim(1, 1, 1), ClusterDim(2, 1, 1), ClusterDim(1, 4, 1)})
    {
        ContractionSolution solution;
        configureSolution(solution, declared);
        auto shape = solution.resolveClusterDim(problem, hardware);
        ASSERT_TRUE(shape.has_value());
        EXPECT_EQ(*shape, Grid(declared.x, declared.y, declared.z));
    }
}

TEST(RuntimeClusterDim, ResolvePicksFromTheGridWithGsuFoldedIntoY)
{
    auto                hardware = device();
    ContractionSolution solution;
    configureSolution(solution, ClusterDim(-1, -1, 1));
    EXPECT_EQ(solution.resolveClusterDim(tiledProblem(6, 4), hardware), Grid(3, 4, 1));
    // GSU 2 doubles y to 6 x 8, which 2x8 divides with 16 workgroups.
    EXPECT_EQ(solution.resolveClusterDim(tiledProblem(6, 4, 2), hardware), Grid(2, 8, 1));
}

TEST(RuntimeClusterDim, SingleCallLaunchesThePickedClusterOverAPaddedGrid)
{
    auto              hardware = device();
    auto              problem  = tiledProblem(17, 17);
    ContractionInputs inputs;
    inputs.alpha = 1.0f;
    inputs.beta  = 0.0f;

    ContractionSolution runtime;
    configureSolution(runtime, ClusterDim(-1, -1, 1));
    auto clustered = runtime.generateSingleCall<false>(
        problem, inputs, hardware, PersistentLaunchSettings{}, GSUSettings{});
    // No shape divides 17 x 17. 9x1 pads one column, as few as any shape, with the
    // most workgroups; the grid rounds up to whole clusters and stays two-dimensional.
    EXPECT_EQ(clustered.clusterDim, Grid(9, 1, 1));
    EXPECT_EQ(clustered.numWorkGroups, Grid(18, 17, 1));

    // The same kernel with ClusterDim [1, 1] launches a flat grid without a cluster.
    ContractionSolution flat;
    configureSolution(flat, ClusterDim(1, 1, 1));
    auto linear = flat.generateSingleCall<false>(
        problem, inputs, hardware, PersistentLaunchSettings{}, GSUSettings{});
    EXPECT_EQ(linear.clusterDim, Grid(1, 1, 1));
    EXPECT_EQ(linear.numWorkGroups, Grid(289, 1, 1));
}

TEST(RuntimeClusterDim, HasNoFixedShape)
{
    SizeMapping sizeMapping;
    sizeMapping.clusterDim = ClusterDim(-1, -1, 1);
    EXPECT_TRUE(sizeMapping.hasRuntimeClusterDim());
    EXPECT_THROW(sizeMapping.fixedClusterDim(), std::runtime_error);

    // Only [-1, -1] means runtime; any other non-positive extent is invalid.
    for(auto invalid : {ClusterDim(-1, 2, 1), ClusterDim(0, 1, 1), ClusterDim(2, 1, 0)})
    {
        sizeMapping.clusterDim = invalid;
        EXPECT_FALSE(sizeMapping.hasRuntimeClusterDim());
        EXPECT_THROW(sizeMapping.fixedClusterDim(), std::runtime_error);
    }
}

TEST(RuntimeClusterDim, LoaderRefusesPersistentAndHandwrittenKernels)
{
    ContractionSolution solution;
    configureSolution(solution, ClusterDim(-1, -1, 1));
    EXPECT_NO_THROW(solution.validatePersistentLoopArgs());

    solution.sizeMapping.tileProcessingStrategy = TileProcessingStrategy::DataParallel;
    EXPECT_THROW(solution.validatePersistentLoopArgs(), std::runtime_error);

    solution.sizeMapping.tileProcessingStrategy = TileProcessingStrategy::None;
    solution.customKernel.name                  = "handwritten_runtime_cluster_kernel";
    EXPECT_THROW(solution.validatePersistentLoopArgs(), std::runtime_error);

    // A custom kernel Tensile generated launches like any generated kernel.
    solution.customKernel.generated = true;
    EXPECT_NO_THROW(solution.validatePersistentLoopArgs());
}
