// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <algorithm>
#include <array>
#include <cstdint>
#include <set>
#include <string>
#include <string_view>

#include <gtest/gtest.h>

#include "engines/kernel_ingestor_engine/packs/Conv3dWanGeometry.hpp"

/**
 * @file TestConv3dWanGeometry.cpp
 * @brief The launch plans of the NDHWC 3x3x3 pack of the gfx942 engines
 *        (Conv3dWanGeometry.hpp), host-only: the label parser, the grids, the kernargs, the
 *        backward-data record table, the slab fold and the refusals.
 */
namespace
{

namespace conv_aot = hip_kernel_provider::kernel_ingestor_engine::conv_aot;
namespace wan = hip_kernel_provider::kernel_ingestor_engine::conv3d_wan;

constexpr int64_t COMPUTE_UNITS = 304;

wan::Instance instance(const std::string& body)
{
    const auto parsed = wan::parseInstance(std::string(wan::LABEL_PREFIX) + body);
    EXPECT_TRUE(parsed.has_value()) << body;
    return parsed.value_or(wan::Instance{});
}

/// The 3x3x3 unpadded stride-1 problem of @p n volumes of @p dout output planes.
conv_aot::Problem3d problem(int64_t n, int64_t dout, int64_t h, int64_t w, int64_t c, int64_t k)
{
    return {n, c, k, dout + 2, h, w, 3, 3, 3, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, dout, h - 2, w - 2};
}

int64_t argument(const std::vector<wan::Argument>& arguments, std::string_view name)
{
    const auto it = std::find_if(
        arguments.begin(), arguments.end(), [&](const auto& a) { return a.name == name; });
    EXPECT_NE(it, arguments.end()) << name;
    return it == arguments.end() ? -1 : it->value;
}

TEST(TestConv3dWanGeometry, ParsesTheLabel)
{
    const auto fwd = instance("fwd-t256x128x64-w4x2-a16x16x16-v8x8x8-pp5-tapf-wave64");
    EXPECT_EQ(fwd.direction, conv_aot::Direction::FWD);
    EXPECT_EQ(fwd.tileM, 256);
    EXPECT_EQ(fwd.tileN, 128);
    EXPECT_EQ(fwd.tileK, 64);
    EXPECT_EQ(fwd.warpM, 4);
    EXPECT_EQ(fwd.warpN, 2);
    EXPECT_EQ(fwd.runC, 8);
    EXPECT_EQ(fwd.split, 1);
    const auto dgrad = instance("dgrad-t96x64x32-w4x2-sk8-pbx7-pbc456-pbo2-msg1024");
    EXPECT_EQ(dgrad.direction, conv_aot::Direction::DGRAD);
    EXPECT_EQ(dgrad.split, 8);
    EXPECT_EQ(dgrad.boxes, 7);
    EXPECT_EQ(dgrad.boxUnits, 456);
    const auto wgrad = instance("wgrad-t128x96x32-w1x2-sk2-2stage-wsr8-xw3-xg4-xpp8-xgn2-xps1");
    EXPECT_EQ(wgrad.direction, conv_aot::Direction::WGRAD);
    EXPECT_EQ(wgrad.split, 2);
    EXPECT_EQ(wgrad.replicas, 8);
    EXPECT_EQ(wgrad.window, 3);
    EXPECT_EQ(wgrad.groups, 4);
    EXPECT_TRUE(wgrad.shared);
    EXPECT_EQ(wgrad.wsStore, 0);
    for(const auto* label : {"wan3d-",
                             "wan3d-fwd",
                             "wan3d-fwd-t64x64-w2x2",
                             "wan3d-x-t64x64x64-w2x2",
                             "fwd-implicit_gemm-bf16-3d-t64x64x64-w2x2"})
    {
        EXPECT_FALSE(wan::parseInstance(label).has_value()) << label;
    }
}

TEST(TestConv3dWanGeometry, ForwardIsOneLaunchOverTheOutputTiles)
{
    const auto plan = wan::makePlan(
        instance("fwd-t256x128x64-w4x2-v8x8x8"), problem(2, 4, 82, 82, 192, 384), COMPUTE_UNITS);
    ASSERT_TRUE(plan.has_value());
    EXPECT_EQ(plan->launch.grid, (std::array<int64_t, 3>{3, 200, 1}));
    EXPECT_EQ(plan->launch.block, 512);
    EXPECT_EQ(plan->graphBytes, (std::array<int64_t, 3>{30984192, 3981312, 39321600}));
    EXPECT_EQ(argument(plan->arguments, "p_K_gemm"), 27 * 192);
    EXPECT_EQ(argument(plan->arguments, "p_M"), 2 * 4 * 80 * 80);
    EXPECT_EQ(argument(plan->arguments, "p_num_pid_m"), 200);
    EXPECT_FALSE(plan->zeroOutput);
    EXPECT_EQ(plan->workspaceBytes, 0);
    EXPECT_TRUE(plan->foldArguments.empty());
    EXPECT_GT(plan->cost, 0.0);
}

TEST(TestConv3dWanGeometry, BackwardDataTableListsEveryPixelOnce)
{
    const auto cell = instance("dgrad-t128x64x64-w4x2-v8x8x8-sk8-pbx7");
    const auto p = problem(1, 1, 42, 42, 16, 384);
    const auto plan = wan::makePlan(cell, p, COMPUTE_UNITS, true);
    ASSERT_TRUE(plan.has_value());
    EXPECT_TRUE(plan->zeroOutput);
    const auto records = argument(plan->arguments, "num_sub_gemms");
    // Records of 22 words, 8 of magic, a row base; then the rows, padded to whole tiles.
    const auto rows = static_cast<int64_t>(plan->table.size()) - records * 31;
    ASSERT_GT(rows, 0);
    EXPECT_EQ(rows % cell.tileM, 0);
    std::set<int32_t> pixels(plan->table.end() - rows, plan->table.end());
    EXPECT_EQ(static_cast<int64_t>(pixels.size()), p.di * p.hi * p.wi);
    EXPECT_EQ(*pixels.begin(), 0);
    int64_t blocks = 0;
    int64_t rowCount = 0;
    for(int64_t r = 0; r < records; ++r)
    {
        const auto* record = &plan->table[static_cast<size_t>(r * 22)];
        EXPECT_EQ(record[0], blocks);
        blocks += int64_t{record[1]} * record[2] * record[15];
        rowCount += record[3];
    }
    EXPECT_EQ(rowCount, p.di * p.hi * p.wi);
    EXPECT_EQ(plan->launch.grid, (std::array<int64_t, 3>{blocks, 1, 1}));
}

TEST(TestConv3dWanGeometry, BackwardDataWithoutBoxesIsOneRecord)
{
    const auto plan = wan::makePlan(instance("dgrad-t128x128x32-w2x4-v8x8x8"),
                                    problem(1, 1, 42, 42, 16, 384),
                                    COMPUTE_UNITS,
                                    true);
    ASSERT_TRUE(plan.has_value());
    EXPECT_EQ(plan->table.size(), 30U);
    EXPECT_EQ(plan->launch.grid, (std::array<int64_t, 3>{42, 1, 1}));
    EXPECT_FALSE(plan->zeroOutput);
}

TEST(TestConv3dWanGeometry, TwoStageBackwardWeightFoldsTheSlabsItReached)
{
    const auto p = problem(1, 1, 42, 42, 384, 384);
    for(const auto* body : {"wgrad-t64x64x32-w4x2-v8x8x1-sk2-2stage-wsr8-wss1",
                            "wgrad-t128x96x32-w1x2-v8x8x1-sk2-2stage-wsr8"})
    {
        const auto cell = instance(body);
        const auto plan = wan::makePlan(cell, p, COMPUTE_UNITS);
        ASSERT_TRUE(plan.has_value()) << body;
        EXPECT_EQ(plan->slabs, std::min(plan->slices, cell.replicas));
        EXPECT_EQ(plan->launch.grid[2], plan->slices);
        EXPECT_EQ(plan->workspaceBytes, plan->slabs * 384 * 27 * 384 * 4);
        EXPECT_EQ(plan->zeroWorkspace, cell.wsStore == 0);
        EXPECT_EQ(argument(plan->arguments, "ks_count"), plan->slices);
        EXPECT_GE(argument(plan->arguments, "ks") * plan->slices, 1600);
        EXPECT_EQ(plan->fold.grid, (std::array<int64_t, 3>{41, 96, 1}));
        EXPECT_EQ(plan->fold.block, 256);
        EXPECT_EQ(argument(plan->foldArguments, "wg_N"), 27 * 384);
    }
}

TEST(TestConv3dWanGeometry, PaddedTilesTakeAnySplitDegree)
{
    const auto cell = instance("wgrad-t192x256x32-w2x4-v8x8x1-sk2-2stage-wsr16-kpr-wss1");
    ASSERT_TRUE(cell.anyDegree);
    // 82 tiles: three slices fill 246 of 304 compute units in one round.
    const auto plan = wan::makePlan(cell, problem(1, 2, 82, 82, 384, 384), COMPUTE_UNITS);
    ASSERT_TRUE(plan.has_value());
    EXPECT_EQ(plan->slices, 3);
    EXPECT_EQ(plan->slabs, 3);
    EXPECT_EQ(plan->launch.grid, (std::array<int64_t, 3>{41, 2, 3}));
    EXPECT_GE(argument(plan->arguments, "ks") * 3, 2 * 80 * 80);
    EXPECT_FALSE(plan->zeroWorkspace);
    // Its folds stop at eight slabs, whatever the problem.
    const auto small = wan::makePlan(cell, problem(8, 4, 42, 42, 8, 384), COMPUTE_UNITS);
    ASSERT_TRUE(small.has_value());
    EXPECT_LE(small->slabs, wan::ANY_SLABS.back());
    // One tile of rows is left to the other instances.
    EXPECT_FALSE(wan::makePlan(cell, problem(1, 1, 162, 162, 192, 192), COMPUTE_UNITS).has_value());
    // The same tile without the padding keeps to powers of two.
    const auto plain = wan::makePlan(instance("wgrad-t192x256x32-w2x4-v8x8x1-sk2-2stage-wsr8-wss1"),
                                     problem(1, 2, 82, 82, 384, 384),
                                     COMPUTE_UNITS);
    ASSERT_TRUE(plain.has_value());
    EXPECT_EQ(plain->slices & (plain->slices - 1), 0);
}

TEST(TestConv3dWanGeometry, SplitForwardFoldsItsSlabs)
{
    const auto p = problem(1, 1, 42, 42, 384, 384);
    const auto plan
        = wan::makePlan(instance("fwd-t128x192x64-w2x4-v8x8x8-sk2-skx8-sdet3"), p, COMPUTE_UNITS);
    ASSERT_TRUE(plan.has_value());
    EXPECT_GT(plan->slices, 1);
    EXPECT_EQ(plan->slabs, plan->slices);
    EXPECT_EQ(plan->launch.grid, (std::array<int64_t, 3>{2, 13, plan->slices}));
    EXPECT_EQ(plan->workspaceBytes, plan->slabs * 1600 * 384 * 4);
    EXPECT_FALSE(plan->zeroOutput);
    EXPECT_FALSE(plan->zeroWorkspace);
    EXPECT_EQ(argument(plan->arguments, "ks_count"), plan->slices);
    EXPECT_GE(argument(plan->arguments, "ks") * plan->slices, 27 * 384);
    EXPECT_EQ(argument(plan->foldArguments, "wg_M"), 1600);
    EXPECT_EQ(argument(plan->foldArguments, "wg_N"), 384);
    EXPECT_EQ(argument(plan->foldArguments, "dw_bytes"), plan->graphBytes[2]);
    // Half the K loop, or tiles that fill the compute units: one launch is the better one.
    const auto wide = instance("fwd-t256x128x64-w4x2-v8x8x8-sk2-skx8-sdet3");
    EXPECT_TRUE(wan::makePlan(wide, problem(2, 1, 82, 82, 384, 384), COMPUTE_UNITS).has_value());
    EXPECT_FALSE(wan::makePlan(wide, problem(2, 1, 82, 82, 192, 384), COMPUTE_UNITS).has_value());
    EXPECT_FALSE(wan::makePlan(wide, problem(2, 2, 82, 82, 384, 384), COMPUTE_UNITS).has_value());
}

TEST(TestConv3dWanGeometry, BackwardDataSlotsFoldEverySplitTile)
{
    const std::string body = "dgrad-t128x64x64-w4x2-v8x8x8-sk8-pbx77-pbc304-pbo1-pbd1-pbw";
    const auto cell = instance(body);
    const auto p = problem(1, 1, 42, 42, 96, 384);
    // The table and its workspace come with every plan: the launch grid depends on them.
    const auto plan = wan::makePlan(cell, p, COMPUTE_UNITS);
    ASSERT_TRUE(plan.has_value());
    EXPECT_FALSE(plan->zeroOutput);
    EXPECT_EQ(plan->slabs, 0);
    const auto blocks = plan->launch.grid[0];
    EXPECT_LE(blocks, 304);
    EXPECT_EQ(plan->workspaceBytes, blocks * 128 * 64 * 4);
    const auto records = argument(plan->arguments, "num_sub_gemms");
    const auto word = argument(plan->foldArguments, "tab_word");
    ASSERT_EQ(word + plan->fold.grid[0] * 8, static_cast<int64_t>(plan->table.size()));
    // Every slot of a split record is read once, by a tile of its rows.
    std::set<int64_t> slots;
    int64_t split = 0;
    for(int64_t r = 0; r < records; ++r)
    {
        const auto* record = &plan->table[static_cast<size_t>(r * 22)];
        split += record[15] > 1 ? int64_t{record[1]} * record[2] * record[15] : 0;
    }
    for(int64_t t = 0; t < plan->fold.grid[0]; ++t)
    {
        const auto* entry = &plan->table[static_cast<size_t>(word + t * 8)];
        EXPECT_GT(entry[1], 1);
        for(int64_t s = 0; s < entry[1]; ++s)
        {
            EXPECT_TRUE(slots.insert(entry[0] + s * entry[2]).second);
        }
        EXPECT_GE(entry[3], records * 31);
        EXPECT_LE(entry[3] + 128, word);
        EXPECT_EQ(entry[4] % 64, 0);
        EXPECT_GE(entry[5], 1);
        EXPECT_LE(entry[5], 128);
    }
    EXPECT_EQ(static_cast<int64_t>(slots.size()), split);
    EXPECT_LT(*slots.rbegin(), blocks);
    // More tiles than the budget: nothing to split.
    EXPECT_FALSE(wan::makePlan(cell, problem(1, 4, 162, 162, 96, 384), COMPUTE_UNITS).has_value());
}

TEST(TestConv3dWanGeometry, AWorkgroupRunsItsSlices)
{
    const auto plan
        = wan::makePlan(instance("wgrad-t128x96x32-w1x2-v8x8x1-sk2-2stage-wsr8-xw3-xg4-xgn2"),
                        problem(1, 4, 322, 322, 96, 96),
                        COMPUTE_UNITS);
    ASSERT_TRUE(plan.has_value());
    EXPECT_EQ(plan->launch.block, 512);
    EXPECT_EQ(plan->launch.grid, (std::array<int64_t, 3>{27, 1, plan->slices / 4}));
}

TEST(TestConv3dWanGeometry, RefusesProblemsTheKernelsCannotRun)
{
    const auto serves = [](const std::string& body, const conv_aot::Problem3d& p) {
        return wan::makePlan(instance(body), p, COMPUTE_UNITS).has_value();
    };
    // Stores of eight channels, or of one.
    EXPECT_FALSE(serves("fwd-t64x64x64-w2x2-v8x8x8", problem(1, 1, 42, 42, 96, 3)));
    EXPECT_TRUE(serves("fwd-t64x64x64-w2x2-v8x8x1", problem(1, 1, 42, 42, 96, 3)));
    // Loads of eight channels.
    EXPECT_FALSE(serves("fwd-t64x64x64-w2x2-v8x8x1", problem(1, 1, 42, 42, 3, 96)));
    EXPECT_FALSE(serves("dgrad-t64x64x64-w2x2-v8x8x8", problem(1, 1, 42, 42, 96, 3)));
    // Whole K tiles per filter tap.
    EXPECT_FALSE(serves("dgrad-t64x64x64-w2x2-v8x8x8", problem(1, 1, 42, 42, 96, 96)));
    // The transposed epilogue needs whole K tiles per tap.
    EXPECT_FALSE(serves("fwd-t64x64x32-w2x2-v8x8x8-eqx4", problem(1, 1, 42, 42, 16, 96)));
    // The X-halo kernels stop at 256 output channels.
    EXPECT_TRUE(serves("fwd-t64x64x32-w2x2-v8x8x8-eqx4", problem(1, 1, 42, 42, 192, 192)));
    EXPECT_FALSE(serves("fwd-t64x64x32-w2x2-v8x8x8-eqx4", problem(1, 1, 42, 42, 192, 384)));
    // An X-window kernel walks whole output rows.
    const std::string window = "wgrad-t64x192x32-w2x2-v8x8x1-sk2-2stage-wsr2-xw3";
    EXPECT_TRUE(serves(window, problem(1, 1, 42, 66, 192, 96)));
    EXPECT_FALSE(serves(window, problem(1, 1, 42, 42, 192, 96)));
    // An operand past the i32 byte range.
    EXPECT_FALSE(serves("fwd-t64x64x64-w2x2-v8x8x8", problem(64, 1, 1026, 1026, 16, 384)));
}

} // namespace
