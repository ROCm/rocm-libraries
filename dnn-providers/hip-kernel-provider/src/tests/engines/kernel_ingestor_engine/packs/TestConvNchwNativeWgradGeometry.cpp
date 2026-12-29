// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "engines/kernel_ingestor_engine/packs/ConvNchwNativeWgradGeometry.hpp"

/**
 * @file TestConvNchwNativeWgradGeometry.cpp
 * @brief The native-NCHW wgrad plans of hipkernel:Gfx950ConvWgradAot and
 *        hipkernel:Gfx942ConvWgradAot (ConvNchwNativeWgradGeometry.hpp): one plan per
 *        recipe pinned to records of rocKE's plans (tools/nchw_native_harness.py proves
 *        the header over the whole corpus). Host-only.
 */
namespace
{

namespace native = hip_kernel_provider::kernel_ingestor_engine::conv_nchw_native;

const std::string TAIL = "-wave64-gfx950-llvm24";
const std::string GROUPED = "wgrad-direct_nchw_wgrad-fp16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-grouped=true-"
                            "tile_c=16-tile_h=8-tile_m=16-tile_w=16-waves_c=1-waves_m=1-waves_t=3"
                            + TAIL;
const std::string DEPTHWISE
    = "wgrad-direct_nchw_dw_wgrad-fp16-2d-f3x3-p1x1-s2x2-d1x1-c1k1-planes=1-rows=2-"
      "target_blocks=2048-tile_h=32-tile_w=64-vec=4"
      + TAIL;
const std::string PW = "pw:wgrad-direct_nchw_wgrad-fp16-2d-f1x1-p0x0-s1x1-d1x1-c0k0-tile_c=32-"
                       "tile_h=8-tile_m=64-tile_w=16-waves_c=1"
                       + TAIL;
const std::string STEM
    = "stem:wgrad-direct_nchw_wgrad-fp16-2d-f4x4-p2x2-s1x1-d1x1-c0k0-c_mask=true-"
      "epilogue=lds-tile_c=16-tile_h=4-tile_m=32-waves_c=1-waves_m=1-waves_t=4"
      + TAIL;

const std::string PP_TS = "wgrad-direct_nchw_wgrad-fp16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-pp=true-"
                          "tile_c=64-tile_h=0-tile_m=64-tile_w=32-two_stage=true-waves_c=2-"
                          "waves_m=2"
                          + TAIL;

native::WgradInstance parsed(const std::string& label, int64_t split)
{
    const auto instance = native::parseWgradInstance(label, split);
    EXPECT_TRUE(instance.has_value()) << label;
    return instance.value_or(native::WgradInstance{});
}

native::Problem problem(
    int64_t n, int64_t c, int64_t k, int64_t hw, int64_t r, int64_t stride, int64_t pad, int64_t g)
{
    return native::Problem{n, c, k, hw, hw, r, r, stride, stride, pad, pad, 1, 1, g};
}

TEST(TestConvNchwNativeWgradGeometry, RefusesLabelsItDoesNotLaunch)
{
    EXPECT_FALSE(native::parseWgradInstance(GROUPED, 0)); // a dense entry needs a split
    EXPECT_FALSE(
        native::parseWgradInstance(GROUPED.substr(0, GROUPED.find(TAIL)) + "-bogus=1" + TAIL, 8));
    // A stem phase kernel padded other than T / 2.
    auto padded = STEM;
    padded.replace(padded.find("p2x2"), 4, "p1x1");
    EXPECT_FALSE(native::parseWgradInstance(padded, 8));
}

TEST(TestConvNchwNativeWgradGeometry, GroupedDenseZeroesDwAndAddsGroups)
{
    const auto plan = native::wgradPlan(parsed(GROUPED, 1), problem(16, 512, 512, 16, 3, 1, 1, 32));
    ASSERT_TRUE(plan.has_value());
    EXPECT_TRUE(plan->zeroDw);
    EXPECT_EQ(plan->workspaceBytes, 0);
    ASSERT_EQ(plan->steps.size(), 1U);
    EXPECT_EQ(plan->steps[0].launch.grid, (std::array<int64_t, 3>{32, 1, 1}));
    EXPECT_EQ(plan->steps[0].launch.block, 192);
    // ... nht_magic, nht_shift, num_xcds (the default 8), groups.
    EXPECT_EQ(plan->steps[0].args,
              (std::vector<int32_t>{
                  4194304, 4194304, 1, 16, 512, 512, 16, 16, 16, 16, 1, 0, 1, 1, 8, 32}));
}

TEST(TestConvNchwNativeWgradGeometry, TheDeviceXcdCountReachesOnlyTheDenseSteps)
{
    auto plan = native::wgradPlan(parsed(STEM, 256), problem(128, 3, 64, 224, 7, 2, 3, 1));
    ASSERT_TRUE(plan.has_value());
    const auto before = *plan;
    // A device that reports no XCD count keeps the default.
    native::withDeviceXcds(*plan, 0);
    EXPECT_EQ(plan->steps[1].args, before.steps[1].args);
    native::withDeviceXcds(*plan, 6);
    ASSERT_EQ(plan->steps.size(), 3U);
    EXPECT_EQ(plan->steps[1].kernel, native::WgradKernel::NCHW_WGRAD);
    EXPECT_EQ(plan->steps[1].args.at(native::NCHW_WGRAD_NUM_XCDS_ARG), 6);
    for(size_t i = 0; i < before.steps[1].args.size(); ++i)
    {
        if(i != native::NCHW_WGRAD_NUM_XCDS_ARG)
        {
            EXPECT_EQ(plan->steps[1].args[i], before.steps[1].args[i]) << i;
        }
    }
    // The phase split and the gather take no XCD count.
    EXPECT_EQ(plan->steps[0].args, before.steps[0].args);
    EXPECT_EQ(plan->steps[2].args, before.steps[2].args);
}

TEST(TestConvNchwNativeWgradGeometry, DepthwiseFoldsSlotsIntoDw)
{
    const auto plan
        = native::wgradPlan(parsed(DEPTHWISE, 0), problem(128, 240, 240, 32, 3, 2, 1, 240));
    ASSERT_TRUE(plan.has_value());
    EXPECT_FALSE(plan->zeroDw);
    EXPECT_EQ(plan->workspaceBytes, 77760);
    ASSERT_EQ(plan->steps.size(), 2U);
    EXPECT_EQ(plan->steps[0].launch.grid, (std::array<int64_t, 3>{240, 9, 1}));
    EXPECT_EQ(plan->steps[0].args,
              (std::vector<int32_t>{15728640,
                                    62914560,
                                    77760,
                                    128,
                                    32,
                                    32,
                                    16,
                                    16,
                                    240,
                                    240,
                                    240,
                                    61440,
                                    3840,
                                    240,
                                    245760,
                                    7680,
                                    240}));
    EXPECT_EQ(plan->steps[1].launch.grid, (std::array<int64_t, 3>{34, 1, 1}));
    EXPECT_EQ(plan->steps[1].launch.block, 1024);
    EXPECT_EQ(plan->steps[1].args, (std::vector<int32_t>{77760, 4320, 9, 240}));
}

TEST(TestConvNchwNativeWgradGeometry, PwSubsamplesAndZeroesDw)
{
    const auto plan = native::wgradPlan(parsed(PW, 16), problem(128, 224, 448, 64, 1, 2, 0, 1));
    ASSERT_TRUE(plan.has_value());
    EXPECT_FALSE(plan->zeroDw);
    EXPECT_EQ(plan->workspaceBytes, 58720256);
    ASSERT_EQ(plan->steps.size(), 2U);
    EXPECT_EQ(plan->steps[0].launch.grid, (std::array<int64_t, 3>{14336, 1, 1}));
    EXPECT_EQ(plan->steps[0].args,
              (std::vector<int32_t>{29360128, 64, 64, 32, 32, 12544, 1, 5, 1, 5}));
    EXPECT_EQ(plan->steps[1].launch.grid, (std::array<int64_t, 3>{784, 1, 1}));
    EXPECT_EQ(plan->steps[1].launch.block, 128);
}

TEST(TestConvNchwNativeWgradGeometry, StemSplitsPhasesAndGathers)
{
    const auto plan = native::wgradPlan(parsed(STEM, 256), problem(128, 3, 64, 224, 7, 2, 3, 1));
    ASSERT_TRUE(plan.has_value());
    EXPECT_EQ(plan->workspaceBytes, 38559744);
    ASSERT_EQ(plan->steps.size(), 3U);
    EXPECT_EQ(plan->steps[0].args, (std::vector<int32_t>{1204224, 224, 224, 1536}));
    EXPECT_EQ(plan->steps[1].pointers[2].offset, 38535168);
    EXPECT_EQ(
        plan->steps[1].args,
        (std::vector<int32_t>{
            205520896, 38535168, 256, 128, 12, 64, 112, 112, 112, 112, 1, 2, 613566757, 5, 8}));
    EXPECT_EQ(plan->steps[2].launch.grid, (std::array<int64_t, 3>{37, 1, 1}));
    EXPECT_EQ(plan->steps[2].args, (std::vector<int32_t>{9408, 3}));
    // More channels than a stem's only where the caller takes them (a 3-D stem's stacked taps).
    const auto stacked = problem(32, 9, 64, 112, 7, 2, 3, 1);
    EXPECT_FALSE(native::wgradPlan(parsed(STEM, 256), stacked));
    const auto wide = native::wgradPlan(parsed(STEM, 256), stacked, 9);
    ASSERT_TRUE(wide.has_value());
    EXPECT_EQ(wide->steps[1].args[4], 36);
    EXPECT_EQ(wide->steps[2].args, (std::vector<int32_t>{28224, 9}));
    // bf16 phase binaries stop at 128 partials (_STEM_MAX_SPLIT).
    auto bf16 = STEM;
    bf16.replace(bf16.find("fp16"), 4, "bf16");
    EXPECT_FALSE(native::wgradPlan(parsed(bf16, 256), problem(128, 3, 64, 224, 7, 2, 3, 1)));
}

TEST(TestConvNchwNativeWgradGeometry, PpTakesOddChannelsOnlyTwoStageAndBoundsItsDepth)
{
    // The fp32 workspace takes an odd C (pp_validate); a half-precision dW does not.
    EXPECT_TRUE(native::wgradPlan(parsed(PP_TS, 8), problem(4, 67, 64, 32, 3, 1, 1, 1)));
    auto single = PP_TS;
    single.erase(single.find("-two_stage=true"), 15);
    EXPECT_TRUE(native::wgradPlan(parsed(single, 8), problem(4, 68, 64, 32, 3, 1, 1, 1)));
    EXPECT_FALSE(native::wgradPlan(parsed(single, 8), problem(4, 67, 64, 32, 3, 1, 1, 1)));
    // PP_MAX_DEPTH bounds the ring a label may name.
    const auto depth = [](int ppDepth) {
        auto label = PP_TS;
        label.insert(label.find("-tile_c="), "-pp_depth=" + std::to_string(ppDepth));
        return label;
    };
    EXPECT_TRUE(native::parseWgradInstance(depth(8), 8));
    EXPECT_FALSE(native::parseWgradInstance(depth(9), 8));
    EXPECT_FALSE(native::parseWgradInstance(depth(0), 8));
}

TEST(TestConvNchwNativeWgradGeometry, TwoStageZeroesItsWorkspaceAndCastsIntoDw)
{
    // nchw_native_harness's record: the fp32 accumulator at workspace 0, zeroed, then
    // cast into dW.
    const auto plan = native::wgradPlan(parsed(PP_TS, 8), problem(4, 64, 64, 32, 3, 1, 1, 1));
    ASSERT_TRUE(plan.has_value());
    EXPECT_FALSE(plan->zeroDw);
    EXPECT_EQ(plan->workspaceBytes, 147456);
    EXPECT_EQ(plan->zeroWsOffset, 0);
    EXPECT_EQ(plan->zeroWsBytes, 147456);
    ASSERT_EQ(plan->steps.size(), 2U);
    EXPECT_EQ(plan->steps[0].launchName, "conv");
    EXPECT_EQ(plan->steps[0].launch.grid, (std::array<int64_t, 3>{8, 1, 1}));
    EXPECT_EQ(plan->steps[0].pointers[2].buffer, native::WgradBuffer::WORKSPACE);
    EXPECT_EQ(plan->steps[1].launchName, "cast");
    EXPECT_EQ(plan->steps[1].launch.grid, (std::array<int64_t, 3>{9, 16, 1}));
    EXPECT_EQ(plan->steps[1].pointers[0].buffer, native::WgradBuffer::WORKSPACE);
    EXPECT_EQ(plan->steps[1].pointers[1].buffer, native::WgradBuffer::DW);
    EXPECT_EQ(plan->steps[1].args, (std::vector<int32_t>{64, 576, 147456, 73728, 1}));
}

TEST(TestConvNchwNativeWgradGeometry, TwoStageStemCastsIntoThePhaseDwBeforeTheGather)
{
    const std::string stemTs
        = "stem:wgrad-direct_nchw_wgrad-fp16-2d-f2x2-p1x1-s1x1-d1x1-c0k0-c_mask=true-"
          "epilogue=lds-tile_c=16-tile_h=4-tile_m=16-two_stage=true-waves_c=1-waves_m=1-"
          "waves_t=2"
          + TAIL;
    const auto plan = native::wgradPlan(parsed(stemTs, 128), problem(32, 3, 16, 32, 3, 2, 1, 1));
    ASSERT_TRUE(plan.has_value());
    EXPECT_EQ(plan->workspaceBytes, 201216);
    EXPECT_EQ(plan->zeroWsOffset, 198144);
    EXPECT_EQ(plan->zeroWsBytes, 3072);
    ASSERT_EQ(plan->steps.size(), 4U);
    // The phase conv accumulates at the zeroed region; the cast writes the phase dW'
    // (workspace 196608) that the gather then reads into dW.
    EXPECT_EQ(plan->steps[1].pointers[2].offset, 198144);
    EXPECT_EQ(plan->steps[2].launchName, "cast");
    EXPECT_EQ(plan->steps[2].launch.grid, (std::array<int64_t, 3>{1, 4, 1}));
    EXPECT_EQ(plan->steps[2].pointers[0].offset, 198144);
    EXPECT_EQ(plan->steps[2].pointers[1].buffer, native::WgradBuffer::WORKSPACE);
    EXPECT_EQ(plan->steps[2].pointers[1].offset, 196608);
    EXPECT_EQ(plan->steps[2].args, (std::vector<int32_t>{16, 48, 3072, 1536, 1}));
    EXPECT_EQ(plan->steps[3].launchName, "gather");
    EXPECT_EQ(plan->steps[3].pointers[0].offset, 196608);
    EXPECT_EQ(plan->steps[3].pointers[1].buffer, native::WgradBuffer::DW);
}

// A gfx942 label plans exactly as its gfx950 twin: the launch geometry of every recipe
// is the label's (the arch only picks the binaries, built per arch by rocKE), and the
// label's arch is carried for the engines to check against their own.
TEST(TestConvNchwNativeWgradGeometry, AGfx942LabelPlansAsItsGfx950Twin)
{
    const auto onGfx942 = [](std::string label) {
        label.replace(label.find("gfx950"), 6, "gfx942");
        return label;
    };
    struct Case
    {
        std::string label;
        int64_t split;
        native::Problem problem;
    };
    // The problems the recipes' own cases above plan.
    for(const auto& c : std::vector<Case>{{GROUPED, 1, problem(16, 512, 512, 16, 3, 1, 1, 32)},
                                          {DEPTHWISE, 0, problem(128, 240, 240, 32, 3, 2, 1, 240)},
                                          {PW, 16, problem(128, 224, 448, 64, 1, 2, 0, 1)},
                                          {STEM, 256, problem(128, 3, 64, 224, 7, 2, 3, 1)},
                                          {PP_TS, 8, problem(4, 64, 64, 32, 3, 1, 1, 1)}})
    {
        const auto gfx950 = parsed(c.label, c.split);
        const auto gfx942 = parsed(onGfx942(c.label), c.split);
        EXPECT_EQ(gfx950.label.arch, "gfx950");
        EXPECT_EQ(gfx942.label.arch, "gfx942");
        const auto want = native::wgradPlan(gfx950, c.problem);
        const auto got = native::wgradPlan(gfx942, c.problem);
        ASSERT_TRUE(want.has_value()) << c.label;
        ASSERT_TRUE(got.has_value()) << c.label;
        EXPECT_EQ(got->zeroDw, want->zeroDw) << c.label;
        EXPECT_EQ(got->workspaceBytes, want->workspaceBytes) << c.label;
        EXPECT_EQ(got->zeroWsOffset, want->zeroWsOffset) << c.label;
        EXPECT_EQ(got->zeroWsBytes, want->zeroWsBytes) << c.label;
        ASSERT_EQ(got->steps.size(), want->steps.size()) << c.label;
        for(size_t i = 0; i < want->steps.size(); ++i)
        {
            EXPECT_EQ(got->steps[i].launchName, want->steps[i].launchName) << c.label;
            EXPECT_EQ(got->steps[i].launch.grid, want->steps[i].launch.grid) << c.label;
            EXPECT_EQ(got->steps[i].launch.block, want->steps[i].launch.block) << c.label;
            EXPECT_EQ(got->steps[i].args, want->steps[i].args) << c.label;
        }
    }
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
