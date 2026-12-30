// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "engines/kernel_ingestor_engine/packs/Conv3dGroupedNcdhwGeometry.hpp"

using namespace hip_kernel_provider::kernel_ingestor_engine;
using conv3d_grouped::makePlan;
using conv3d_grouped::parseNcdhwInstance;
using conv_aot::Direction;
using conv_aot::Match3d;

namespace
{

/// An fp16 NCDHW graph of {N, G, channels per group, Di, Hi, Wi, stride}; X, W and Y are the
/// tensors 10, 11 and 12.
Match3d problem(Direction direction, const std::array<int64_t, 7>& v)
{
    const auto [n, g, cpg, d, h, w, s] = v;
    const auto out = [stride = s](int64_t extent) { return (extent - 1) / stride + 1; };
    return Match3d{direction,
                   hipdnn_flatbuffers_sdk::data_objects::DataType::HALF,
                   {10, 11, 12},
                   {conv_aot::Layout::NCHW, conv_aot::Layout::NCHW, conv_aot::Layout::NCHW},
                   {n, g * cpg, g * cpg, d, h, w, 3, 3, 3,      s,      s,
                    s, 1,       1,       1, 1, 1, 1, g, out(d), out(h), out(w)}};
}

struct Launch
{
    std::string id;
    Match3d match;
    std::array<int64_t, 3> grid;
    int64_t block;
    std::array<int64_t, 3> uids;
    std::vector<int32_t> args;
};

} // namespace

// The numbers of test_conv_grouped_ncdhw.py.
TEST(TestConv3dGroupedNcdhwGeometry, PlansTheLaunchOfTheBuilder)
{
    const Launch launches[] = {
        {"conv3d_grp-fwd-fp16-c4-s1-t8x7x14-w8x1-np1",
         problem(Direction::FWD, {1, 32, 4, 8, 56, 55, 1}),
         {32, 32, 1},
         512,
         {10, 11, 12},
         {6307840, 27648, 6307840, 1, 32, 8, 56, 55, 8, 56, 55, 4, 1, 2, 1, 1, 0}},
        {"conv3d_grp-fwd-fp16-c8-s2-t1x7x14-w1x1-np1",
         problem(Direction::FWD, {2, 32, 8, 8, 29, 28, 2}),
         {32, 3, 8},
         64,
         {10, 11, 12},
         {6651904, 110592, 860160, 2, 32, 8, 29, 28, 4, 15, 14, 1, 1, 0, 4, 1, 2}},
        {"conv3d_grp-dgrad-fp16-c8-s2-t4x7x14-w4x1-np1",
         problem(Direction::DGRAD, {1, 32, 8, 15, 27, 28, 2}),
         {32, 2, 2},
         256,
         {12, 11, 10},
         {802816, 110592, 5806080, 1, 32, 8, 14, 14, 15, 27, 28, 1, 1, 0, 2, 1, 1}},
        {"conv3d_grp-dgrad-fp16-c32-s1-t2x4x4-w1x1-np2",
         problem(Direction::DGRAD, {3, 8, 32, 5, 8, 9, 1}),
         {16, 6, 9},
         64,
         {12, 11, 10},
         {552960, 442368, 552960, 3, 8, 5, 8, 9, 5, 8, 9, 3, 1431655766, 2, 3, 1431655766, 2}},
        {"conv3d_grp-wgrad-fp16-c8-s1-r2x14-p1-w5-sp8",
         problem(Direction::WGRAD, {2, 32, 8, 8, 14, 13, 1}),
         {96, 8, 1},
         320,
         {10, 12, 11},
         {1490944, 1490944, 1769472, 2, 32, 8, 14, 13, 8, 14, 13, 2}},
        {"conv3d_grp-wgrad-fp16-c32-s2-r1x4-p4-w9-sp0",
         problem(Direction::WGRAD, {1, 32, 32, 8, 8, 7, 2}),
         {96, 1, 1},
         576,
         {10, 12, 11},
         {917504, 131072, 1769472, 1, 32, 8, 8, 7, 4, 4, 4, 4}},
    };
    for(const auto& expected : launches)
    {
        SCOPED_TRACE(expected.id);
        const auto instance = parseNcdhwInstance(expected.id);
        ASSERT_TRUE(instance);
        const auto plan = makePlan(*instance, expected.match);
        ASSERT_TRUE(plan);
        EXPECT_EQ(plan->conv.grid, expected.grid);
        EXPECT_EQ(plan->conv.block, expected.block);
        EXPECT_EQ(plan->uids, expected.uids);
        EXPECT_EQ(plan->args, expected.args);
        const auto score = planScore(*instance, *plan);
        EXPECT_GT(score, 1.0);
        EXPECT_LT(score, 3.0);
    }
}

TEST(TestConv3dGroupedNcdhwGeometry, OnlySplitWgradNeedsAWorkspace)
{
    const auto graph = problem(Direction::WGRAD, {2, 32, 16, 8, 7, 7, 1});
    const auto inPlace
        = makePlan(*parseNcdhwInstance("conv3d_grp-wgrad-fp16-c16-s1-r1x7-p8-w9-sp0"), graph);
    ASSERT_TRUE(inPlace);
    EXPECT_FALSE(inPlace->tail);
    EXPECT_TRUE(inPlace->staging.operands.empty());
    EXPECT_EQ(inPlace->staging.workspaceBytes, 0);

    const auto split = makePlan(*parseNcdhwInstance("conv3d_grp-wgrad-fp16-c8-s1-r2x14-p1-w5-sp8"),
                                problem(Direction::WGRAD, {1, 32, 8, 6, 14, 14, 1}));
    ASSERT_TRUE(split);
    ASSERT_TRUE(split->tail);
    // Six output planes: a slab each, although the instance wants eight.
    EXPECT_EQ(split->tail->slabs, 6);
    EXPECT_EQ(split->conv.grid, (std::array<int64_t, 3>{96, 6, 1}));
    EXPECT_EQ(split->staging.workspaceBytes, int64_t{6} * 4 * 256 * 8 * 27);
}

TEST(TestConv3dGroupedNcdhwGeometry, RefusesWhatTheKernelsDoNotCover)
{
    const auto fwd = *parseNcdhwInstance("conv3d_grp-fwd-fp16-c8-s1-t4x7x14-w4x1-np1");
    const std::array<int64_t, 7> good{1, 32, 8, 8, 28, 28, 1};
    EXPECT_TRUE(makePlan(fwd, problem(Direction::FWD, good)));
    EXPECT_FALSE(makePlan(fwd, problem(Direction::DGRAD, good)));
    EXPECT_FALSE(makePlan(fwd, problem(Direction::FWD, {1, 32, 8, 8, 28, 28, 2})));
    EXPECT_FALSE(makePlan(fwd, problem(Direction::FWD, {1, 32, 4, 8, 28, 28, 1})));
    // A line shorter than a run; a tensor past the i32 range.
    EXPECT_FALSE(makePlan(fwd, problem(Direction::FWD, {1, 32, 8, 8, 28, 3, 1})));
    EXPECT_FALSE(makePlan(fwd, problem(Direction::FWD, {64, 32, 8, 64, 64, 64, 1})));
    auto layout = problem(Direction::FWD, good);
    layout.layouts[0] = conv_aot::Layout::NHWC;
    EXPECT_FALSE(makePlan(fwd, layout));

    // Output images past the instance's rows or runs.
    const auto wgrad = *parseNcdhwInstance("conv3d_grp-wgrad-fp16-c16-s1-r1x7-p1-w3-sp0");
    EXPECT_TRUE(makePlan(wgrad, problem(Direction::WGRAD, {1, 32, 16, 4, 7, 7, 1})));
    EXPECT_FALSE(makePlan(wgrad, problem(Direction::WGRAD, {1, 32, 16, 4, 8, 7, 1})));
    EXPECT_FALSE(makePlan(wgrad, problem(Direction::WGRAD, {1, 32, 16, 4, 7, 9, 1})));
}

TEST(TestConv3dGroupedNcdhwGeometry, ParsesOnlyItsOwnIds)
{
    for(const auto* id :
        {"",
         "conv3d_grp-",
         "conv3d_grp-fwd-bf16-c8-s1-t4x7x14-w4x1-np1",
         "conv3d_grp-fwd-fp16-c8-s3-t4x7x14-w4x1-np1",
         "conv3d_grp-fwd-fp16-c8-s1-t4x0x14-w4x1-np1",
         "conv3d_grp-fwd-fp16-c8-s1-t4x7x14-w4x1-np1-x",
         "conv3d_grp-fwd-fp16-c8-s1-t4x7x14-w32x1-np1",
         "conv3d_grp-wgrad-fp16-c8-s1-t4x7x14-w4x1-np1",
         "conv3d_grp-dgrad-fp16-c8-s1-r2x14-p1-w5-sp8",
         "grouped3d-fwd-fp16-f3x3x3-p1x1x1-cg4-s1-bg16-bq4-th4-sp0-t64-wave64-gfx950"})
    {
        EXPECT_FALSE(parseNcdhwInstance(id)) << id;
    }
}
