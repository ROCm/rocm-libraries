// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <cstdint>
#include <string>

#include <gtest/gtest.h>

#include "engines/kernel_ingestor_engine/packs/ConvNchwNativeDgradGeometry.hpp"

/**
 * @file TestConvNchwNativeDgradGeometry.cpp
 * @brief The native-NCHW dgrad plans of hipkernel:Gfx950ConvDgradAot
 *        (ConvNchwNativeDgradGeometry.hpp): label parsing, launch geometry, kernargs, the
 *        split-C fold, the dpw: scatter and the CYXK filter staging, pinned to records of
 *        rocKE's plan_for (tools/nchw_native_harness.py proves the header over the whole
 *        corpus). Host-only.
 */
namespace
{

namespace native = hip_kernel_provider::kernel_ingestor_engine::conv_nchw_native;

const std::string C_MASK
    = "dgrad-direct_nchw_dgrad-fp16-2d-f1x7-p0x3-s1x1-d1x1-c0k0-atom=32x32x8-c_mask=true-ck=8-"
      "lds_pad=8-tile_c=32-tile_i=1-tile_j=128-waves_m=1-waves_n=1-wave64-gfx950-llvm24";
const std::string TAP_GEMM
    = "dgrad-direct_nchw_dgrad-fp16-2d-f7x7-p3x3-s2x2-d1x1-c0k0-atom=16x16x32-ck=32-tap_gemm=3-"
      "tg_kchunks=2-tg_ng=1-tile_i=4-tile_j=64-waves_m=1-waves_n=4-wave64-gfx950-llvm24";
const std::string PW = "dpw:fwd-direct_nchw_fwd-fp16-2d-f1x1-p0x0-s1x1-d1x1-c0k0-atom=32x32x16-"
                       "ck=32-lds_pad=8-stage_group=4-tile_i=1-tile_j=128-tile_k=256-waves_m=4-"
                       "waves_n=1-wave64-gfx950-llvm24";
const std::string KCYX
    = "dgrad-direct_nchw_dgrad-fp16-2d-f3x3-p1x1-s2x2-d1x1-c0k0-lds_pad=8-stage_group=8-"
      "w_kcyx=true-wave64-gfx950-llvm24";
const std::string KCYX_FPROP
    = "dgrad-direct_nchw_dgrad_fprop-fp16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-atom=16x16x32-ck=32-"
      "lds_pad=16-stage_group=8-tile_i=8-tile_j=32-tile_k=32-w_kcyx=true-waves_m=2-waves_n=2-"
      "wave64-gfx950-llvm24";
const std::string SPLIT_C
    = "dgrad-direct_nchw_dgrad_fprop-fp16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-atom=16x16x32-ck=32-"
      "lds_pad=16-split_c=2-stage_group=8-tile_i=8-tile_j=16-tile_k=32-waves_m=2-waves_n=2-"
      "waves_per_eu=2-whole_halo=true-wave64-gfx950-llvm24";
const std::string GROUPED_FPROP
    = "dgrad-direct_nchw_dgrad_fprop-fp16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-atom=16x16x32-ck=32-"
      "grouped=true-lds_pad=16-stage_group=8-tile_i=8-tile_j=32-tile_k=32-waves_m=1-waves_n=4-"
      "wave64-gfx950-llvm24";
const std::string DEPTHWISE
    = "dgrad-direct_nchw_dw_dgrad-fp16-2d-f3x3-p1x1-s2x2-d1x1-c1k1-planes=1-rows=2-tile_h=32-"
      "tile_w=128-vec=8-wave64-gfx950-llvm24";
const std::string VOLUME
    = "dgrad-direct_nchw_dgrad-fp16-2d-f3x3-p1x1-s2x2-d1x1-c0k0-atom=16x16x32-c_mask=true-ck=32-"
      "lds_pad=8-split_c=4-stage_group=4-tile_c=32-tile_i=8-tile_j=16-volume=true-w_kcyx=true-"
      "w_tail=true-waves_m=1-waves_n=4-wave64-gfx950-llvm24";
const std::string VOLUME_FPROP
    = "dgrad-direct_nchw_dgrad_fprop-fp16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-atom=16x16x32-c_mask=true-"
      "ck=64-lds_pad=8-split_c=4-stage_group=4-tile_i=8-tile_j=16-tile_k=64-volume=true-"
      "w_kcyx=true-w_tail=true-waves_m=2-waves_n=2-wave64-gfx950-llvm24";

native::Problem problem3x3(int64_t n, int64_t c, int64_t k, int64_t hw, int64_t stride, int64_t g)
{
    return native::Problem{n, c, k, hw, hw, 3, 3, stride, stride, 1, 1, 1, 1, g};
}

native::DgradInstance parsed(const std::string& label)
{
    const auto instance = native::parseDgradInstance(label);
    EXPECT_TRUE(instance.has_value()) << label;
    return instance.value_or(native::DgradInstance{});
}

TEST(TestConvNchwNativeDgradGeometry, ParsesEachFamily)
{
    const auto cMask = parsed(C_MASK);
    EXPECT_EQ(cMask.family, native::DgradFamily::DENSE);
    EXPECT_TRUE(cMask.cMask);
    EXPECT_EQ(cMask.weightKAlign(), 8);
    EXPECT_EQ(cMask.tileC, 32);
    EXPECT_TRUE(parsed(KCYX).wKcyx);
    EXPECT_TRUE(parsed(KCYX_FPROP).fwd.wKcyx);
    EXPECT_EQ(parsed(TAP_GEMM).tapGemm, 3);
    EXPECT_EQ(parsed(PW).family, native::DgradFamily::PW);
    // The dpw: label without its prefix is a forward label.
    EXPECT_FALSE(native::parseDgradInstance(PW.substr(4)));
    EXPECT_EQ(parsed(SPLIT_C).family, native::DgradFamily::FPROP);
    EXPECT_EQ(parsed(SPLIT_C).fwd.splitC, 2);
    EXPECT_EQ(parsed(DEPTHWISE).family, native::DgradFamily::DEPTHWISE);
    // An unknown knob, a forward label, a family this header does not launch.
    EXPECT_FALSE(native::parseDgradInstance(C_MASK.substr(0, C_MASK.find("-wave64"))
                                            + "-bogus=1-wave64-gfx950-llvm24"));
    EXPECT_FALSE(native::parseDgradInstance(
        "fwd-direct_nchw_fwd-fp16-2d-f1x1-p0x0-s1x1-d1x1-c0k0-wave64-gfx950-llvm24"));
    EXPECT_FALSE(native::parseDgradInstance(
        "dgrad-direct_nchw_wgrad-fp16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-wave64-gfx950-llvm24"));
}

TEST(TestConvNchwNativeDgradGeometry, CMaskPadsTheFilterAlongK)
{
    // K = 1: no transpose, the filter copied into rows of 8 channels.
    const native::Problem p{16, 32, 1, 1, 102400, 1, 7, 1, 1, 0, 3, 1, 1, 1};
    const auto plan = native::dgradPlan(parsed(C_MASK), p);
    ASSERT_TRUE(plan.has_value());
    EXPECT_EQ(plan->conv.grid, (std::array<int64_t, 3>{12800, 1, 1}));
    EXPECT_EQ(plan->conv.block, 64);
    EXPECT_EQ(plan->convBytes, (std::array<int64_t, 3>{3276800, 3584, 104857600}));
    const auto staging = native::dgradWeightStaging(*plan, p);
    EXPECT_TRUE(staging.staged && !staging.transpose && staging.pad);
    EXPECT_EQ(staging.cols, 224);
    EXPECT_EQ(staging.workspaceBytes, 3584);
}

TEST(TestConvNchwNativeDgradGeometry, KcyxReadsTheGraphsFilterAndOneDimensionalRows)
{
    // w_kcyx: the dgrad and the dgrad through the forward read KCYX as is (no staging);
    // the forward pass needs 16-byte aligned rows (C * KH * KW % 8 of the dgrad).
    const auto p = problem3x3(128, 256, 256, 32, 2, 1);
    const auto plan = native::dgradPlan(parsed(KCYX), p);
    ASSERT_TRUE(plan.has_value());
    EXPECT_EQ(plan->conv.grid, (std::array<int64_t, 3>{1024, 1, 1}));
    EXPECT_EQ(plan->weightLayout, native::DgradWeightLayout::KCYX);
    EXPECT_FALSE(native::dgradWeightStaging(*plan, p).staged);
    const auto fprop = native::dgradPlan(parsed(KCYX_FPROP), problem3x3(8, 64, 128, 56, 1, 1));
    ASSERT_TRUE(fprop.has_value());
    EXPECT_EQ(fprop->weightLayout, native::DgradWeightLayout::KCYX);
    EXPECT_FALSE(native::dgradWeightStaging(*fprop, problem3x3(8, 64, 128, 56, 1, 1)).staged);
    // A 1-D row of stride (1, 2) runs at stride 2.
    const auto row = native::dgradPlan(
        parsed("dgrad-direct_nchw_dgrad-fp16-2d-f1x4-p0x1-s2x2-d1x1-c0k0-lds_pad=8-stage_group=4-"
               "wave64-gfx950-llvm24"),
        native::Problem{16, 64, 128, 1, 51200, 1, 4, 1, 2, 0, 1, 1, 1, 1});
    ASSERT_TRUE(row.has_value());
    EXPECT_EQ(row->conv.grid[0], 12800);
    EXPECT_EQ(row->convArgs[4], 25600);
}

TEST(TestConvNchwNativeDgradGeometry, FpropRunsTheForwardOverTheTransposedProblem)
{
    const auto p = problem3x3(2, 64, 64, 256, 1, 1);
    const auto plan = native::dgradPlan(parsed(SPLIT_C), p);
    ASSERT_TRUE(plan.has_value() && plan->reduce.has_value());
    EXPECT_EQ(plan->conv.grid[0], 4096);
    EXPECT_EQ(plan->splitWorkspaceBytes, 67108864);
    EXPECT_EQ(
        plan->reduceArgs,
        (native::DirectKernargs{1, 1, 1, 1, 1, 1, 8, 8388608, 8, 8, 8, 8388608, 8388608, 8388608}));
    const auto staging = native::dgradWeightStaging(*plan, p);
    EXPECT_EQ(staging.batch, 1);
    EXPECT_EQ(staging.rows, 64);
    EXPECT_EQ(staging.cols, 576);
    EXPECT_EQ(staging.kernelOffset, 67108864);
    EXPECT_EQ(staging.workspaceBytes, 67182592);
    // Grouped: one transpose per group.
    const auto g = problem3x3(128, 2048, 2048, 8, 1, 32);
    const auto grouped = native::dgradPlan(parsed(GROUPED_FPROP), g);
    ASSERT_TRUE(grouped.has_value());
    EXPECT_EQ(grouped->conv.grid[0], 8192);
    EXPECT_EQ(native::dgradWeightStaging(*grouped, g).batch, 32);
    // Stride 2 is not the fprop's.
    EXPECT_FALSE(native::dgradPlan(parsed(SPLIT_C), problem3x3(2, 64, 64, 256, 2, 1)));
}

// A volume c_mask binary splits a K off every chunk, at either stride, and reads the graph's
// filter; at stride 2 the split is the dgrad kernel's own.
TEST(TestConvNchwNativeDgradGeometry, VolumeBinariesSplitAnyChannelCount)
{
    for(const int64_t stride : {1, 2})
    {
        SCOPED_TRACE(stride);
        const auto instance = parsed(stride == 1 ? VOLUME_FPROP : VOLUME);
        EXPECT_TRUE(instance.addressesVolumes());
        for(const int64_t k : {256, 921})
        {
            const auto p = problem3x3(4, 512, k, 14, stride, 1);
            const auto plan = native::dgradPlan(instance, p);
            ASSERT_TRUE(plan.has_value() && plan->reduce.has_value()) << k;
            EXPECT_EQ(plan->splitWorkspaceBytes, 4 * 4 * 4 * 512 * 14 * 14);
            // Splits x images x (image tiles x channel tiles): a stride-2 tile covers 2 x 2
            // times its extents of dX.
            EXPECT_EQ(plan->conv.grid[0], 4 * 4 * (stride == 1 ? 2 * (512 / 64) : 512 / 32));
            EXPECT_FALSE(native::dgradWeightStaging(*plan, p).staged);
        }
    }
    EXPECT_FALSE(parsed(KCYX).addressesVolumes());
}

TEST(TestConvNchwNativeDgradGeometry, TapGemmServesTheBakedChannels)
{
    const native::Problem stem{4, 3, 64, 1024, 1024, 7, 7, 2, 2, 3, 3, 1, 1, 1};
    const auto plan = native::dgradPlan(parsed(TAP_GEMM), stem);
    ASSERT_TRUE(plan.has_value());
    EXPECT_EQ(plan->conv.grid[0], 4096);
    EXPECT_EQ(native::dgradWeightStaging(*plan, stem).workspaceBytes, 18816);
    // tg_kchunks 2 x ck 32 bakes K == 64; C is baked as tap_gemm.
    EXPECT_FALSE(native::dgradPlan(
        parsed(TAP_GEMM), native::Problem{4, 3, 96, 1024, 1024, 7, 7, 2, 2, 3, 3, 1, 1, 1}));
    EXPECT_FALSE(native::dgradPlan(
        parsed(TAP_GEMM), native::Problem{4, 4, 64, 1024, 1024, 7, 7, 2, 2, 3, 3, 1, 1, 1}));
}

// The tap-GEMM kernel's width rules (tapgemm_reason): Wo % 8 == 0 and an even W, unless the
// w_tail variant, which takes exactly the Wo the plain one refuses. An odd W is not served
// by the plain kernel even where Wo % 8 == 0 (extending it needs new binaries).
TEST(TestConvNchwNativeDgradGeometry, TapGemmWidthRulesAndTheWTailVariant)
{
    const auto widthProblem
        = [](int64_t w) { return native::Problem{4, 3, 64, 1024, w, 7, 7, 2, 2, 3, 3, 1, 1, 1}; };
    const auto plain = parsed(TAP_GEMM);
    auto tailLabel = TAP_GEMM;
    tailLabel.replace(tailLabel.find("waves_m"), 0, "w_tail=true-");
    const auto tail = parsed(tailLabel);
    ASSERT_TRUE(tail.wTail);
    ASSERT_FALSE(plain.wTail);
    // W 1024: Wo 512 (a multiple of 8), even W.
    EXPECT_TRUE(native::dgradPlan(plain, widthProblem(1024)));
    EXPECT_FALSE(native::dgradPlan(tail, widthProblem(1024)));
    // W 1023: Wo 512 but W odd: the plain kernel refuses it, and so does the w_tail one.
    EXPECT_FALSE(native::dgradPlan(plain, widthProblem(1023)));
    EXPECT_FALSE(native::dgradPlan(tail, widthProblem(1023)));
    // W 1025: Wo 513, not a multiple of 8: the w_tail kernel's.
    EXPECT_FALSE(native::dgradPlan(plain, widthProblem(1025)));
    EXPECT_TRUE(native::dgradPlan(tail, widthProblem(1025)));
}

TEST(TestConvNchwNativeDgradGeometry, PointwiseStride2RunsTheFlatKernelThenScatters)
{
    const native::Problem p{128, 1024, 2048, 16, 16, 1, 1, 2, 2, 0, 0, 1, 1, 1};
    const auto plan = native::dgradPlan(parsed(PW), p);
    ASSERT_TRUE(plan.has_value() && plan->scatter.has_value());
    EXPECT_EQ(plan->conv.grid[0], 512);
    EXPECT_EQ(plan->convBytes, (std::array<int64_t, 3>{33554432, 4194304, 16777216}));
    EXPECT_EQ(plan->scatter->launch.grid[0], 8192);
    EXPECT_EQ(plan->scatter->args, (std::array<int32_t, 9>{16777216, 16, 8, 8, 8, 1, 3, 1, 4}));
    const auto staging = native::dgradWeightStaging(*plan, p);
    EXPECT_EQ(staging.kernelOffset, 16777216);
    EXPECT_EQ(staging.workspaceBytes, 20971520);
    // An odd W (the scatter's column pairs).
    EXPECT_FALSE(native::dgradPlan(
        parsed(PW), native::Problem{128, 1024, 2048, 16, 15, 1, 1, 2, 2, 0, 0, 1, 1, 1}));
}

TEST(TestConvNchwNativeDgradGeometry, FpropRefusesStrideAndDilationWhateverItsCaps)
{
    // w_flip runs stride 1 without dilation: a label whose caps claim otherwise (no
    // packaged one does) is refused on the problem, not trusted.
    const auto withCaps = [](const std::string& caps) {
        auto label = GROUPED_FPROP;
        label.replace(label.find("s1x1-d1x1"), 9, caps);
        return parsed(label);
    };
    EXPECT_FALSE(native::dgradPlan(withCaps("s2x2-d1x1"), problem3x3(128, 2048, 2048, 16, 2, 32)));
    EXPECT_FALSE(native::dgradPlan(
        withCaps("s1x1-d2x2"), native::Problem{128, 2048, 2048, 8, 8, 3, 3, 1, 1, 2, 2, 2, 2, 32}));
    EXPECT_TRUE(native::dgradPlan(withCaps("s1x1-d1x1"), problem3x3(128, 2048, 2048, 8, 1, 32)));
}

TEST(TestConvNchwNativeDgradGeometry, DepthwiseReadsTheFilterAsIs)
{
    const auto dwProblem = problem3x3(128, 256, 256, 28, 2, 256);
    const auto dw = native::dgradPlan(parsed(DEPTHWISE), dwProblem);
    ASSERT_TRUE(dw.has_value());
    EXPECT_EQ(dw->conv.grid[0], 32768);
    EXPECT_FALSE(native::dgradWeightStaging(*dw, dwProblem).staged);
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
