// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <cstdint>
#include <string>

#include <gtest/gtest.h>

#include "engines/kernel_ingestor_engine/packs/ConvNchwNativeFwdGeometry.hpp"

/**
 * @file TestConvNchwNativeGeometry.cpp
 * @brief The native-NCHW forward plans of hipkernel:Gfx950ConvFwdAot
 *        (ConvNchwNativeFwdGeometry.hpp): label parsing, launch geometry, kernargs, the
 *        split-C fold and the filter staging, pinned to records of rocKE's plan_for
 *        (tools/nchw_native_harness.py proves the header over the whole corpus).
 *        Host-only.
 */
namespace
{

namespace native = hip_kernel_provider::kernel_ingestor_engine::conv_nchw_native;

const std::string C_MASK = "fwd-direct_nchw_fwd-fp16-2d-f3x3-p1x1-s2x2-d1x1-c0k0-atom=32x32x8-"
                           "c_mask=true-ck=8-col_split=true-lds_pad=0-stage_group=4-tile_k=32-"
                           "waves_m=1-waves_n=4-wave64-gfx950-llvm24";
const std::string SPLIT_C
    = "fwd-direct_nchw_fwd-fp16-2d-f3x3-p1x1-s2x2-d1x1-c0k0-atom=16x16x32-chiplet_swizzle=true-"
      "ck=32-col_split=true-commit_skew=5-lds_pad=8-load_spread=8-split_c=4-stage_group=4-"
      "tile_i=8-tile_j=16-tile_k=32-waves_m=2-waves_n=2-waves_per_eu=2-wave64-gfx950-llvm24";
const std::string PERSIST
    = "fwd-direct_nchw_fwd-fp16-2d-f3x3-p1x1-s2x2-d1x1-c0k0-atom=16x16x32-chiplet_swizzle=true-"
      "ck=32-col_split=true-commit_skew=3-lds_pad=0-load_spread=8-persist=2-persist_ep=1-"
      "stage_group=4-tile_i=4-tile_j=64-tile_k=128-waves_m=2-waves_n=2-waves_per_eu=0-wave64-"
      "gfx950-llvm24";
const std::string KCYX_C_MASK = "fwd-direct_nchw_fwd-fp16-2d-f7x7-p3x3-s2x2-d1x1-c0k0-atom=32x32x8-"
                                "c_mask=true-ck=8-lds_pad=0-stage_group=4-tile_i=4-w_kcyx=true-"
                                "wave64-gfx950-llvm24";
const std::string SMALLK
    = "fwd-direct_nchw_fwd-fp16-2d-f3x3-p1x1-s1x1-d1x1-c0k3-atom=16x16x32-chiplet_chunk=16-"
      "chiplet_swizzle=true-ck=32-lds_pad=0-smallk=true-stage_group=4-tile_i=4-tile_j=64-"
      "tile_k=16-waves_m=1-waves_n=8-waves_per_eu=0-wave64-gfx950-llvm24";
const std::string VOLUME = "fwd-direct_nchw_fwd-fp16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-atom=16x16x32-"
                           "ck=64-lds_pad=8-split_c=4-stage_group=4-tile_i=8-tile_j=16-tile_k=32-"
                           "volume=true-w_kcyx=true-w_tail=true-waves_m=2-waves_n=2-wave64-gfx950-"
                           "llvm24";
const std::string DEPTH_TAPS
    = "fwd-direct_nchw_fwd-fp16-2d-f7x7-p3x3-s2x2-d1x1-c0k0-atom=32x32x8-c_mask=true-ck=8-"
      "depth_taps=3-lds_pad=0-stage_group=4-tile_i=8-tile_j=32-tile_k=32-volume=true-w_kcyx=true-"
      "waves_m=1-waves_n=4-wave64-gfx942-llvm24";
const std::string DEPTHWISE
    = "fwd-direct_nchw_dw_fwd-fp16-2d-f3x3-p1x1-s1x1-d1x1-c1k1-dot2=true-planes=16-rows=4-"
      "tile_h=16-tile_w=56-vec=8-wave64-gfx950-llvm24";

native::Problem problem3x3(int64_t n, int64_t c, int64_t k, int64_t hw, int64_t stride, int64_t g)
{
    return native::Problem{n, c, k, hw, hw, 3, 3, stride, stride, 1, 1, 1, 1, g};
}

native::FwdInstance parsed(const std::string& label)
{
    const auto instance = native::parseFwdInstance(label);
    EXPECT_TRUE(instance.has_value()) << label;
    return instance.value_or(native::FwdInstance{});
}

TEST(TestConvNchwNativeGeometry, ParsesTheLabelsCapsAndKnobs)
{
    const auto instance = parsed(C_MASK);
    EXPECT_EQ(instance.family, native::FwdFamily::DENSE);
    EXPECT_EQ(instance.label.caps.kh, 3);
    EXPECT_EQ(instance.label.caps.strideW, 2);
    EXPECT_EQ(instance.label.caps.cpg, 0);
    EXPECT_TRUE(instance.cMask);
    EXPECT_EQ(instance.ck, 8);
    EXPECT_EQ(instance.tileI, 8); // the spec default where the label leaves it out
    EXPECT_EQ(instance.weightCAlign(), 8);
}

TEST(TestConvNchwNativeGeometry, RefusesLabelsItDoesNotLaunch)
{
    // An unknown knob, a family this header does not launch, an implicit-GEMM label.
    EXPECT_FALSE(native::parseFwdInstance(C_MASK.substr(0, C_MASK.find("-wave64"))
                                          + "-bogus=1-wave64-gfx950-llvm24"));
    EXPECT_FALSE(native::parseFwdInstance(
        "fwd-direct_nchw_wino23-fp16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-ft=true-wave64-gfx950-llvm24"));
    // A 0 tile or channel step: the plan divides by it.
    EXPECT_FALSE(native::parseFwdInstance(C_MASK.substr(0, C_MASK.find("-ck=8")) + "-ck=0"
                                          + C_MASK.substr(C_MASK.find("-col_split"))));
    EXPECT_FALSE(native::parseFwdInstance("fwd-implicit_gemm-fp16-2d-t256x128x64-w2x2-a32x32x8-"
                                          "v8x8x8-compv3-default-wave64-gfx950-llvm22"));
}

TEST(TestConvNchwNativeGeometry, CMaskPadsTheTransposedFilterAlongC)
{
    const auto p = problem3x3(8, 3, 64, 512, 2, 1);
    const auto plan = native::fwdPlan(parsed(C_MASK), p);
    ASSERT_TRUE(plan.has_value());
    EXPECT_EQ(plan->conv.grid, (std::array<int64_t, 3>{4096, 1, 1}));
    EXPECT_EQ(plan->conv.block, 256);
    EXPECT_EQ(plan->convArgs,
              (native::DirectKernargs{
                  8, 512, 512, 256, 256, 1, 3, 64, 786432, 1536, 3, 4194304, 16384, 64}));
    EXPECT_EQ(plan->convBytes, (std::array<int64_t, 3>{12582912, 9216, 67108864}));
    const auto staging = native::weightStaging(*plan, p);
    EXPECT_TRUE(staging.staged && staging.transpose && staging.pad);
    EXPECT_EQ(staging.kernelOffset, 0);
    EXPECT_EQ(staging.transposeOffset, 9216);
    EXPECT_EQ(staging.transposeBytes, 3456);
    EXPECT_EQ(staging.workspaceBytes, 12672);
}

TEST(TestConvNchwNativeGeometry, SplitCFoldsOverTheFlatProblem)
{
    const auto p = problem3x3(8, 128, 128, 256, 2, 1);
    const auto plan = native::fwdPlan(parsed(SPLIT_C), p);
    ASSERT_TRUE(plan.has_value() && plan->reduce.has_value());
    EXPECT_EQ(plan->conv.grid[0], 16384);
    EXPECT_EQ(plan->splitWorkspaceBytes, 268435456);
    EXPECT_EQ(plan->reduce->grid[0], 8192);
    EXPECT_EQ(plan->reduceArgs,
              (native::DirectKernargs{
                  1, 1, 1, 1, 1, 1, 8, 16777216, 8, 8, 8, 16777216, 16777216, 16777216}));
    EXPECT_EQ(plan->reduceBytes, (std::array<int64_t, 3>{268435456, 294912, 33554432}));
    const auto staging = native::weightStaging(*plan, p);
    EXPECT_EQ(staging.kernelOffset, 268435456);
    EXPECT_EQ(staging.workspaceBytes, 268730368);
}

TEST(TestConvNchwNativeGeometry, PersistentGridIsCapped)
{
    const auto plan = native::fwdPlan(parsed(PERSIST), problem3x3(8, 128, 128, 256, 2, 1));
    ASSERT_TRUE(plan.has_value());
    EXPECT_EQ(plan->conv.grid[0], 512);
}

TEST(TestConvNchwNativeGeometry, KcyxBinariesReadTheGraphsFilter)
{
    // w_kcyx: no per-call repack, and a c_mask binary pads C in registers (align 1).
    const auto instance = parsed(KCYX_C_MASK);
    EXPECT_TRUE(instance.wKcyx);
    EXPECT_EQ(instance.weightCAlign(), 1);
    EXPECT_EQ(instance.weightLayout(), native::WeightLayout::KCYX);
    const native::Problem p{8, 3, 64, 224, 224, 7, 7, 2, 2, 3, 3, 1, 1, 1};
    const auto plan = native::fwdPlan(instance, p);
    ASSERT_TRUE(plan.has_value());
    EXPECT_EQ(plan->weightBytes, 2 * 64 * 3 * 49);
    EXPECT_EQ(plan->graphBytes[1], plan->weightBytes);
    const auto staging = native::weightStaging(*plan, p);
    EXPECT_FALSE(staging.staged);
    EXPECT_EQ(staging.workspaceBytes, 0);
}

// volume: the packed-image plan of the planes, for every W, with the plane count in the
// groups kernarg; a split-C one folds the slabs of the whole volume.
TEST(TestConvNchwNativeGeometry, VolumeBinariesServeEveryWidth)
{
    const auto instance = parsed(VOLUME);
    EXPECT_TRUE(instance.volume);
    for(const int64_t hw : {14, 16})
    {
        SCOPED_TRACE(hw);
        const auto p = problem3x3(8, 256, 64, hw, 1, 1);
        const auto plan = native::fwdPlan(instance, p);
        ASSERT_TRUE(plan.has_value() && plan->reduce.has_value());
        EXPECT_FALSE(native::weightStaging(*plan, p).staged);
        EXPECT_EQ(plan->splitWorkspaceBytes, 4 * 4 * 8 * 64 * hw * hw);
        const auto args = native::volumeKernargs(plan->convArgs, 4);
        EXPECT_EQ(plan->convArgs[5], 1);
        EXPECT_EQ(args[5], 4);
        auto packed = args;
        packed[5] = 1;
        EXPECT_EQ(packed, plan->convArgs);
    }
    // Without c_mask the channels still fill whole chunks of every split.
    EXPECT_FALSE(native::fwdPlan(instance, problem3x3(8, 128, 64, 14, 1, 1)));
}

// depth_taps: the plan of the stacked images, over an X that holds each channel once.
TEST(TestConvNchwNativeGeometry, DepthTapsGatherTheChannelsOfOneX)
{
    const auto instance = parsed(DEPTH_TAPS);
    EXPECT_EQ(instance.depthTaps, 3);
    const native::Problem p{16, 9, 64, 112, 112, 7, 7, 2, 2, 3, 3, 1, 1, 1};
    const auto plan = native::fwdPlan(instance, p);
    ASSERT_TRUE(plan.has_value());
    EXPECT_EQ(plan->convArgs[6], 9);
    EXPECT_EQ(plan->convBytes[0], 2 * 16 * 3 * 112 * 112);
    EXPECT_EQ(plan->graphBytes[0], plan->convBytes[0]);
    EXPECT_EQ(plan->graphBytes[1], 2 * 64 * 9 * 49);
    EXPECT_EQ(plan->conv.grid[0], 7 * 2 * 16 * 2);
    // Channels that are no whole (channel, tap) pairs, and W off the kernel's reads.
    EXPECT_FALSE(native::fwdPlan(instance, {16, 8, 64, 112, 112, 7, 7, 2, 2, 3, 3, 1, 1, 1}));
    EXPECT_FALSE(native::fwdPlan(instance, {16, 9, 64, 112, 111, 7, 7, 2, 2, 3, 3, 1, 1, 1}));
    // Taps need an odd count and a c_mask volume kernel.
    for(const auto& [knob, other] : {std::pair<std::string, std::string>{"taps=3", "taps=2"},
                                     {"-volume=true", ""},
                                     {"-c_mask=true", ""},
                                     {"-volume=true", "-volume=true-w_tail=true"}})
    {
        auto label = DEPTH_TAPS;
        label.replace(label.find(knob), knob.size(), other);
        EXPECT_FALSE(native::parseFwdInstance(label)) << label;
    }
}

TEST(TestConvNchwNativeGeometry, DepthwiseGrids)
{
    const auto dw = native::fwdPlan(parsed(DEPTHWISE), problem3x3(64, 184, 184, 14, 1, 184));
    ASSERT_TRUE(dw.has_value());
    EXPECT_EQ(dw->conv.grid[0], 736);
    EXPECT_EQ(dw->conv.block, 448);
    EXPECT_FALSE(native::weightStaging(*dw, problem3x3(64, 184, 184, 14, 1, 184)).staged);
}

TEST(TestConvNchwNativeGeometry, PointwiseStride2SubsamplesThenRunsTheFlatKernel)
{
    const std::string pw = "pw:fwd-direct_nchw_fwd-fp16-2d-f1x1-p0x0-s1x1-d1x1-c0k0-atom=32x32x16-"
                           "ck=32-lds_pad=8-stage_group=4-tile_i=1-tile_j=128-tile_k=256-waves_m=4-"
                           "waves_n=1-wave64-gfx950-llvm24";
    const auto instance = parsed(pw);
    EXPECT_EQ(instance.recipe, native::FwdRecipe::PW);
    const native::Problem p{64, 256, 512, 64, 64, 1, 1, 2, 2, 0, 0, 1, 1, 1};
    const auto plan = native::fwdPlan(instance, p);
    ASSERT_TRUE(plan.has_value() && plan->subsample.has_value());
    EXPECT_EQ(plan->conv.grid[0], 1024);
    EXPECT_EQ(plan->convArgs[2], 1024); // the flat 1 x (Ho*Wo) image
    EXPECT_EQ(plan->subsample->launch.grid[0], 8192);
    EXPECT_EQ(plan->subsample->args,
              (std::array<int32_t, 10>{16777216, 64, 64, 32, 32, 0, 1, 5, 1, 5}));
    EXPECT_EQ(native::weightStaging(*plan, p).workspaceBytes, 33554432);
    // Stride 1 is the plain kernel's graph, not the recipe's.
    EXPECT_FALSE(native::fwdPlan(instance,
                                 native::Problem{64, 256, 512, 64, 64, 1, 1, 1, 1, 0, 0, 1, 1, 1}));
    // A pw: label must run a 1x1 stride-1 kernel of runtime channels.
    EXPECT_FALSE(native::parseFwdInstance(
        "pw:fwd-direct_nchw_fwd-fp16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-wave64-gfx950-llvm24"));
}

TEST(TestConvNchwNativeGeometry, DeclinesWhatRockeDeclines)
{
    const auto cMask = parsed(C_MASK);
    // c_mask serves C % 8 != 0 only; W % 8 without w_tail; another stride.
    EXPECT_FALSE(native::fwdPlan(cMask, problem3x3(8, 8, 64, 512, 2, 1)));
    EXPECT_FALSE(
        native::fwdPlan(cMask, native::Problem{8, 3, 64, 512, 513, 3, 3, 2, 2, 1, 1, 1, 1, 1}));
    EXPECT_FALSE(native::fwdPlan(cMask, problem3x3(8, 3, 64, 512, 1, 1)));
    // Tensors past the masked-access offset.
    EXPECT_FALSE(native::fwdPlan(cMask, problem3x3(1024, 3, 64, 512, 2, 1)));
    // Small-K too: X (N * 64 MiB) plus one ck slab of rows (64 MiB) past the offset
    // refuses although every tensor alone fits below it.
    const auto smallk = parsed(SMALLK);
    EXPECT_TRUE(native::fwdPlan(smallk, problem3x3(30, 32, 3, 1024, 1, 1)));
    EXPECT_FALSE(native::fwdPlan(smallk, problem3x3(31, 32, 3, 1024, 1, 1)));
    // Split-C needs C / ck divisible by the split.
    EXPECT_FALSE(native::fwdPlan(parsed(SPLIT_C), problem3x3(8, 96, 128, 256, 2, 1)));
    // A grid with no output (Python's floor division: Ho = 0).
    EXPECT_FALSE(native::fwdPlan(parsed(PERSIST),
                                 native::Problem{1, 64, 64, 1, 8, 3, 3, 2, 2, 0, 0, 1, 1, 1}));
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
