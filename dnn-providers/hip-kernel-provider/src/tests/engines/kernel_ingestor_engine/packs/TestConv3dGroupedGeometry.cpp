// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <array>
#include <cstdint>
#include <string>

#include <gtest/gtest.h>

#include "engines/kernel_ingestor_engine/packs/Conv3dGroupedGeometry.hpp"

using namespace hip_kernel_provider::kernel_ingestor_engine;
using conv3d_grouped::makePlan;
using conv3d_grouped::parseInstance;
using conv_aot::Direction;
using conv_aot::Match3d;

namespace
{

/// A [n, 32 * cpg, d, hw, hw] fp16 NCDHW problem with 32 groups.
Match3d problem(Direction direction, int64_t cpg, int64_t n, int64_t d, int64_t hw, int64_t stride)
{
    const auto out = [&](int64_t extent) { return (extent - 1) / stride + 1; };
    const auto channels = 32 * cpg;
    return Match3d{direction,
                   hipdnn_flatbuffers_sdk::data_objects::DataType::HALF,
                   {10, 11, 12},
                   {conv_aot::Layout::NCHW, conv_aot::Layout::NCHW, conv_aot::Layout::NCHW},
                   {n,      channels, channels, d, hw, hw, 3, 3,  3,      stride,  stride,
                    stride, 1,        1,        1, 1,  1,  1, 32, out(d), out(hw), out(hw)}};
}

conv3d_grouped::Instance instance(const std::string& direction, const std::string& parts)
{
    return *parseInstance("grouped3d-" + direction + "-fp16-f3x3x3-p1x1x1-" + parts
                          + "-wave64-gfx950");
}

} // namespace

TEST(TestConv3dGroupedGeometry, ParsesOnlyItsLabels)
{
    const auto parsed = instance("dgrad", "cg8-s2-bg8-bq16-th0-sp0-t512");
    EXPECT_EQ(parsed.direction, Direction::DGRAD);
    EXPECT_EQ(parsed.cpg, 8);
    EXPECT_EQ(parsed.stride, 2);
    EXPECT_EQ(parsed.blockRows, 0);
    EXPECT_EQ(parsed.threads, 512);
    const std::string good
        = "grouped3d-wgrad-fp16-f3x3x3-p1x1x1-cg4-s1-bg1-bq16-th4-sp32-t64-wave64-gfx950";
    EXPECT_TRUE(parseInstance(good));
    for(const auto& bad : {good + "x",
                           good.substr(0, good.size() - 1),
                           std::string("fwd-") + good,
                           std::string("grouped3d-wgrad-fp16-f3x3x3-p1x1x1-cg4-s1-bg1-bq16-th4-"
                                       "sp0-t64-wave64-gfx950")})
    {
        EXPECT_FALSE(parseInstance(bad)) << bad;
    }
}

TEST(TestConv3dGroupedGeometry, ForwardPlan)
{
    const auto plan = makePlan(instance("fwd", "cg8-s1-bg8-bq16-th4-sp0-t512"),
                               problem(Direction::FWD, 8, 2, 16, 14, 1));
    ASSERT_TRUE(plan);
    EXPECT_EQ(plan->conv.block, 512);
    // One 16-column block, 4 group blocks, 2 images * 16 planes * 4 row bands.
    EXPECT_EQ(plan->conv.grid, (std::array<int64_t, 3>{1, 4, 128}));
    EXPECT_EQ(plan->uids, (std::array<int64_t, 3>{10, 11, 12}));
    ASSERT_EQ(plan->args.size(), 19U);
    EXPECT_EQ(plan->args[17], 16);
    EXPECT_EQ(plan->args[18], 16);
    ASSERT_EQ(plan->staging.operands.size(), 3U);
    EXPECT_EQ(plan->staging.operands[1].transpose, (conv_nchw::Transpose{256, 8, 27}));
    EXPECT_EQ(plan->staging.operands[2].transpose, (conv_nchw::Transpose{2, 16 * 14 * 14, 256}));
}

TEST(TestConv3dGroupedGeometry, DgradPlanIsTheTransposedProblem)
{
    const auto m = problem(Direction::DGRAD, 16, 2, 16, 14, 2);
    const auto plan = makePlan(instance("dgrad", "cg16-s2-bg8-bq16-th4-sp0-t512"), m);
    ASSERT_TRUE(plan);
    // dY, W, dX in the kernel's order.
    EXPECT_EQ(plan->uids, (std::array<int64_t, 3>{12, 11, 10}));
    EXPECT_EQ(plan->conv.grid, (std::array<int64_t, 3>{1, 4, 128}));
    EXPECT_EQ(plan->args[4], 7); // The kernel's input height is dY's.
    EXPECT_EQ(plan->args[6], 14);
    EXPECT_EQ(plan->args[17], 8);
    EXPECT_EQ(plan->args[18], 16);
    EXPECT_EQ(plan->staging.operands[1].transpose, (conv_nchw::Transpose{32, 16, 16 * 27}));
}

TEST(TestConv3dGroupedGeometry, WgradPlanWritesEverySlab)
{
    const auto wgrad = instance("wgrad", "cg32-s1-bg1-bq16-th4-sp8-t256");
    // 2 images * 4 planes * 1 tile: one tile per split.
    const auto plan = makePlan(wgrad, problem(Direction::WGRAD, 32, 2, 4, 4, 1));
    ASSERT_TRUE(plan);
    ASSERT_TRUE(plan->tail);
    EXPECT_EQ(plan->tail->slabs, 8);
    EXPECT_EQ(plan->args[2], 8);
    EXPECT_EQ(plan->conv.grid, (std::array<int64_t, 3>{32 * 8 * 3, 1, 1}));
    EXPECT_EQ(plan->staging.workspaceBytes, int64_t{8} * 1024 * 32 * 27 * 4);
    // Fewer tiles than wanted splits.
    const auto small = makePlan(wgrad, problem(Direction::WGRAD, 32, 1, 2, 4, 1));
    ASSERT_TRUE(small);
    EXPECT_EQ(small->tail->slabs, 2);
}

TEST(TestConv3dGroupedGeometry, RefusesOtherProblems)
{
    const auto fwd = instance("fwd", "cg8-s1-bg8-bq16-th4-sp0-t512");
    EXPECT_FALSE(makePlan(fwd, problem(Direction::DGRAD, 8, 2, 16, 14, 1)));
    EXPECT_FALSE(makePlan(fwd, problem(Direction::FWD, 16, 2, 16, 14, 1)));
    EXPECT_FALSE(makePlan(fwd, problem(Direction::FWD, 8, 2, 16, 14, 2)));
    // A tensor past the kernels' i32 byte sizes.
    EXPECT_FALSE(makePlan(fwd, problem(Direction::FWD, 8, 2, 256, 256, 1)));
    auto dilated = problem(Direction::FWD, 8, 2, 16, 14, 1);
    dilated.problem.dilationD = 2;
    EXPECT_FALSE(conv_aot::servesGrouped3d(dilated));
    auto bf16 = problem(Direction::FWD, 8, 2, 16, 14, 1);
    bf16.dtype = hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16;
    EXPECT_FALSE(conv_aot::servesGrouped3d(bf16));
    auto unequal = problem(Direction::FWD, 8, 2, 16, 14, 1);
    unequal.problem.strideD = 2;
    EXPECT_FALSE(conv_aot::servesGrouped3d(unequal));
}
