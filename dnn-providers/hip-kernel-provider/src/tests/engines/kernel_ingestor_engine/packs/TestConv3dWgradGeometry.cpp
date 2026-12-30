// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "engines/kernel_ingestor_engine/packs/Conv3dWgradGeometry.hpp"

/**
 * @file TestConv3dWgradGeometry.cpp
 * @brief The launch plan of the 3-D dense wgrad pack (Conv3dWgradGeometry.hpp), host-only:
 *        its split counts against rocKE's (test_convolution_wgrad_3d.py's PLANS), the
 *        kernargs, the workspace, the numerics bound and the refusals.
 */
namespace
{

namespace conv_aot = hip_kernel_provider::kernel_ingestor_engine::conv_aot;
namespace w3 = hip_kernel_provider::kernel_ingestor_engine::conv3d_wgrad;

/// The knobs of convolution_wgrad_3d.py's LABELS, in order.
const std::vector<std::string> KNOBS{
    "cw=true-pingpong=true-pp_tight=true-prefetch=2-q_groups=4-row_unroll=0-rows_per_seg=27"
    "-seg_tail=true-slab=true-target_blocks=256-unfold_n=2-wave_c16=2-wave_k16=2-waves_c=1"
    "-waves_k=2",
    "cw=true-pingpong=true-pp_tight=true-prefetch=2-q_groups=4-row_unroll=0-rows_per_seg=24"
    "-seg_tail=true-slab=true-target_blocks=256-unfold_n=1-wave_c16=2-wave_k16=2-waves_c=2"
    "-waves_k=1",
    "pingpong=true-pp_sched=true-prefetch=2-q_groups=2-row_tail=true-row_unroll=6"
    "-rows_per_seg=0-sf_rot=1-slab=true-target_blocks=256-unfold_n=2-wave_c16=2-wave_k16=2"
    "-waves_c=2-waves_k=2",
    "dw16=true-one_split=true-prefetch=2-row_tail=true-row_unroll=0-rows_per_seg=0"
    "-target_blocks=256-unfold_n=1-wave_c16=1-wave_k16=2-waves_c=2-waves_k=2",
    "dw16=true-one_split=true-prefetch=2-row_tail=true-row_unroll=0-rows_per_seg=0"
    "-target_blocks=256-unfold_n=2-wave_c16=1-wave_k16=2-waves_c=2-waves_k=2",
    "prefetch=2-row_tail=true-row_unroll=0-rows_per_seg=0-slab=true-target_blocks=1024"
    "-unfold_n=1-wave_c16=1-wave_k16=2-waves_c=2-waves_k=2",
    "kpad=true-kpk=true-prefetch=2-q_groups=2-row_unroll=0-rows_per_seg=24-slab=true"
    "-target_blocks=1024-unfold_n=1-wave_c16=2-wave_k16=1-waves_c=1-waves_k=1",
    "dw16=true-one_split=true-prefetch=2-q_groups=4-row_unroll=0-rows_per_seg=12"
    "-seg_tail=true-target_blocks=256-unfold_n=1-wave_c16=1-wave_k16=1-waves_c=1"
    "-waves_k=1",
    "dw16=true-one_split=true-prefetch=2-q_groups=4-row_tail=true-row_unroll=0"
    "-rows_per_seg=0-target_blocks=256-unfold_n=2-wave_c16=1-wave_k16=1-waves_c=1"
    "-waves_k=1",
    "prefetch=2-row_unroll=0-rows_per_seg=21-seg_tail=true-slab=true-target_blocks=1024"
    "-unfold_n=2-wave_c16=1-wave_k16=1-waves_c=1-waves_k=1",
    "pingpong=true-pp_sched=true-prefetch=2-q_groups=2-row_unroll=0-rows_per_seg=30-seg_tail=true-"
    "slab=true-target_blocks=252-unfold_n=1-wave_c16=1-wave_k16=3-waves_c=2-waves_k=2",
    "pingpong=true-pp_sched=true-prefetch=2-q_groups=2-row_unroll=6-rows_per_seg=66-seg_tail=true-"
    "sf_rot=1-slab=true-target_blocks=252-unfold_n=1-wave_c16=1-wave_k16=3-waves_c=2-waves_k=2",
    "cw=true-pingpong=true-pp_sched=true-prefetch=2-q_groups=2-row_unroll=6-rows_per_seg=18-seg_"
    "tail=true-slab=true-target_blocks=256-unfold_n=2-wave_c16=2-wave_k16=2-waves_c=2-waves_k=2",
    "pingpong=true-pp_sched=true-prefetch=2-q_groups=2-row_unroll=6-rows_per_seg=54-seg_tail=true-"
    "slab=true-target_blocks=216-unfold_n=2-wave_c16=2-wave_k16=2-waves_c=2-waves_k=2",
    "pingpong=true-pp_tight=true-prefetch=2-q_groups=4-row_unroll=0-rows_per_seg=18-seg_tail=true-"
    "slab=true-target_blocks=216-unfold_n=1-wave_c16=2-wave_k16=2-waves_c=2-waves_k=1",
    "pingpong=true-pp_tight=true-prefetch=2-q_groups=4-row_unroll=0-rows_per_seg=36-seg_tail=true-"
    "slab=true-target_blocks=216-unfold_n=2-wave_c16=2-wave_k16=2-waves_c=2-waves_k=1"};

std::string label(const std::string& knobs)
{
    return std::string(w3::LABEL_PREFIX) + knobs + std::string(w3::LABEL_SUFFIX);
}

w3::Instance instance(size_t index)
{
    return *w3::parseInstance(label(KNOBS[index]));
}

/// The 3x3x3 unpadded stride-1 problem of @p n images of @p dout output planes.
conv_aot::Problem3d problem(int64_t n, int64_t dout, int64_t hw, int64_t c, int64_t k)
{
    return {n, c, k, dout + 2, hw, hw, 3, 3, 3, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, dout, hw - 2, hw - 2};
}

TEST(TestConv3dWgradGeometry, PlansMatchRocke)
{
    using Launch = std::optional<std::pair<int64_t, int64_t>>; // channel tiles, splits
    // nullopt also where the engine alone refuses: the numerics bound, and a 16-channel block
    // on more input channels.
    const Launch none = std::nullopt;
    const auto at = [](int64_t tiles, int64_t splits) { return Launch({tiles, splits}); };
    const std::vector<std::pair<conv_aot::Problem3d, std::vector<Launch>>> cases{
        {problem(1, 4, 162, 192, 192),
         {at(54, 4),
          at(54, 9),
          at(27, 9),
          none,
          none,
          at(54, 18),
          none,
          none,
          none,
          none,
          at(36, 7),
          at(36, 7),
          at(27, 9),
          at(27, 8),
          at(54, 4),
          at(54, 4)}},
        {problem(2, 4, 322, 96, 96),
         {none,
          none,
          at(12, 21),
          none,
          none,
          none,
          none,
          none,
          none,
          none,
          none,
          at(9, 28),
          none,
          none,
          none,
          none}},
        {problem(1, 1, 42, 384, 384),
         {at(216, 1),
          at(216, 1),
          at(108, 2),
          at(216, 1),
          at(216, 1),
          at(216, 2),
          none,
          none,
          none,
          none,
          at(144, 2),
          at(144, 1),
          at(108, 2),
          at(108, 2),
          at(216, 1),
          at(216, 1)}},
        {problem(1, 1, 42, 16, 384),
         {none,
          none,
          none,
          at(18, 1),
          at(18, 1),
          at(18, 2),
          none,
          at(72, 1),
          at(72, 1),
          at(72, 6),
          at(12, 2),
          at(12, 1),
          none,
          none,
          none,
          none}},
        {problem(1, 4, 322, 96, 3),
         {none,
          none,
          none,
          none,
          none,
          none,
          at(9, 114),
          none,
          none,
          none,
          none,
          none,
          none,
          none,
          none,
          none}}};
    for(const auto& [p, launches] : cases)
    {
        ASSERT_EQ(launches.size(), KNOBS.size());
        for(size_t i = 0; i < launches.size(); ++i)
        {
            const auto plan = w3::makePlan(instance(i), p);
            ASSERT_EQ(plan.has_value(), launches[i].has_value()) << "K " << p.k << " " << KNOBS[i];
            if(plan)
            {
                EXPECT_EQ(plan->splits, launches[i]->second) << KNOBS[i];
                EXPECT_EQ(plan->conv.grid[0], launches[i]->first * launches[i]->second);
            }
        }
    }
}

TEST(TestConv3dWgradGeometry, SlabPlan)
{
    const auto plan = w3::makePlan(instance(1), problem(2, 4, 162, 192, 192));
    ASSERT_TRUE(plan.has_value());
    const int64_t elements = 192 * 27 * 192;
    EXPECT_EQ(plan->conv.block, 8 * 64);
    EXPECT_EQ(plan->workspaceBytes, plan->splits * elements * 4);
    EXPECT_EQ(plan->graphBytes,
              (std::array<int64_t, 3>{
                  8 * 160 * 160 * 192 * 2, 2 * 6 * 162 * 162 * 192 * 2, elements * 2}));
    ASSERT_EQ(plan->convArgs.size(), w3::CONV_KERNARG_NAMES.size());
    EXPECT_EQ(plan->convArgs[3], 8); // p_N: the dY planes of the batch
    EXPECT_EQ(plan->convArgs[14], 162 * 162 * 192); // p_X_stride_n: one X plane
    EXPECT_EQ(plan->convArgs.back(), 4); // p_Do
    EXPECT_EQ(plan->foldLaunch, w3::FOLD8_LAUNCH);
    EXPECT_EQ(plan->fold.grid[0], (elements + 127) / 128);
    EXPECT_EQ(plan->foldArgs,
              (std::vector<int32_t>{static_cast<int32_t>(plan->workspaceBytes),
                                    static_cast<int32_t>(elements * 2),
                                    static_cast<int32_t>(plan->splits),
                                    static_cast<int32_t>(elements)}));
}

TEST(TestConv3dWgradGeometry, SingleLaunchPlanNeedsNoWorkspace)
{
    const auto plan = w3::makePlan(instance(3), problem(1, 1, 42, 384, 384));
    ASSERT_TRUE(plan.has_value());
    EXPECT_EQ(plan->workspaceBytes, 0);
    EXPECT_TRUE(plan->foldLaunch.empty());
    EXPECT_EQ(plan->convArgs[2], 384 * 27 * 384 * 2);
}

TEST(TestConv3dWgradGeometry, WaveGroupsShareTheSegmentsOfOneLaunch)
{
    const auto plan = w3::makePlan(instance(7), problem(1, 1, 42, 16, 384));
    ASSERT_TRUE(plan.has_value());
    EXPECT_EQ(plan->conv.grid[0], 72);
    EXPECT_EQ(plan->conv.block, 4 * 64);
    EXPECT_EQ(plan->workspaceBytes, 0);
    EXPECT_TRUE(plan->foldLaunch.empty());
}

TEST(TestConv3dWgradGeometry, NumericsBoundIsOnTheChainLength)
{
    const auto one = instance(3);
    EXPECT_TRUE(w3::accurate(one, 75000, 1));
    EXPECT_FALSE(w3::accurate(one, 75001, 1));
    const auto slab = instance(0); // four q groups
    EXPECT_TRUE(w3::accurate(slab, 150000, 1));
    EXPECT_FALSE(w3::accurate(slab, 150001, 1));
    const auto flushed = instance(2); // two q groups, rotating flush
    EXPECT_TRUE(w3::accurate(flushed, 200000, 1));
}

TEST(TestConv3dWgradGeometry, RefusesProblemsTheKernelsCannotRun)
{
    // K 3 needs whole 16-byte chunks per 8 columns; other K whole tiles and K % 4 == 0.
    EXPECT_FALSE(w3::makePlan(instance(6), problem(1, 1, 41, 96, 3)));
    EXPECT_FALSE(w3::makePlan(instance(6), problem(1, 1, 42, 96, 32)));
    EXPECT_FALSE(w3::makePlan(instance(0), problem(1, 1, 42, 96, 98)));
    EXPECT_FALSE(w3::makePlan(instance(0), problem(1, 1, 42, 96, 16)));
    EXPECT_FALSE(w3::makePlan(instance(0), problem(1, 1, 42, 100, 96)));
    EXPECT_FALSE(w3::makePlan(instance(0), problem(1, 1, 42, 16, 96)));
    // An operand past the i32 byte range.
    EXPECT_FALSE(w3::makePlan(instance(0), problem(16, 16, 802, 96, 96)));
}

TEST(TestConv3dWgradGeometry, RefusesForeignLabels)
{
    EXPECT_FALSE(w3::parseInstance("wgrad-direct_wgrad_tiled-bf16-2d-f3x3"));
    EXPECT_FALSE(w3::parseInstance(label("")));
    EXPECT_FALSE(w3::parseInstance(label(KNOBS[0] + "-l64=true")));
    EXPECT_FALSE(w3::parseInstance(label(KNOBS[0] + "-nope=1")));
    EXPECT_FALSE(w3::parseInstance(label(KNOBS[0] + "-unfold_n=x")));
    // Neither slabs nor a whole dW: an atomic instance this pack does not launch.
    EXPECT_FALSE(w3::parseInstance(label("prefetch=2-rows_per_seg=0")));
}

} // namespace
