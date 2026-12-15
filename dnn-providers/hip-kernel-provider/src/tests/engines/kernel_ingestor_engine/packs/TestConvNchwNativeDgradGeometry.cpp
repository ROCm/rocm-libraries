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
const std::string WINO23
    = "fwd-direct_nchw_wino23-fp16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-flip=true-ft=true-grp=true-"
      "lds_u=true-nb=4-occ=1-resident=2-st32=true-waves=8-waves_per_eu=0-wave64-gfx950-llvm24";
const std::string PW = "dpw:fwd-direct_nchw_fwd-fp16-2d-f1x1-p0x0-s1x1-d1x1-c0k0-atom=32x32x16-"
                       "ck=32-lds_pad=8-stage_group=4-tile_i=1-tile_j=128-tile_k=256-waves_m=4-"
                       "waves_n=1-wave64-gfx950-llvm24";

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
    EXPECT_EQ(parsed(TAP_GEMM).tapGemm, 3);
    EXPECT_EQ(parsed(SPLIT_C).family, native::DgradFamily::FPROP);
    EXPECT_EQ(parsed(SPLIT_C).fwd.splitC, 2);
    EXPECT_EQ(parsed(DEPTHWISE).family, native::DgradFamily::DEPTHWISE);
    EXPECT_EQ(parsed(WINO23).family, native::DgradFamily::WINO23);
    EXPECT_EQ(parsed(PW).family, native::DgradFamily::PW);
    // An unknown knob, the forward Winograd without flip, a forward label without dpw:.
    EXPECT_FALSE(native::parseDgradInstance(C_MASK.substr(0, C_MASK.find("-wave64"))
                                            + "-bogus=1-wave64-gfx950-llvm24"));
    auto forward = WINO23;
    forward.erase(forward.find("-flip=true"), 10);
    EXPECT_FALSE(native::parseDgradInstance(forward));
    EXPECT_FALSE(native::parseDgradInstance(PW.substr(4)));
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

TEST(TestConvNchwNativeDgradGeometry, TapGemmAndOneDimensionalRows)
{
    const native::Problem stem{4, 3, 64, 1024, 1024, 7, 7, 2, 2, 3, 3, 1, 1, 1};
    const auto plan = native::dgradPlan(parsed(TAP_GEMM), stem);
    ASSERT_TRUE(plan.has_value());
    EXPECT_EQ(plan->conv.grid[0], 4096);
    EXPECT_EQ(native::dgradWeightStaging(*plan, stem).workspaceBytes, 18816);
    // tg_kchunks 2 x ck 32 bakes K == 64.
    EXPECT_FALSE(native::dgradPlan(parsed(TAP_GEMM),
                                   native::Problem{4, 3, 96, 1024, 1024, 7, 7, 2, 2, 3, 3, 1, 1, 1}));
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
    EXPECT_EQ(plan->reduceArgs,
              (native::DirectKernargs{
                  1, 1, 1, 1, 1, 1, 8, 8388608, 8, 8, 8, 8388608, 8388608, 8388608}));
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

TEST(TestConvNchwNativeDgradGeometry, DepthwiseAndWinogradReadTheFilterAsIs)
{
    const auto dwProblem = problem3x3(128, 256, 256, 28, 2, 256);
    const auto dw = native::dgradPlan(parsed(DEPTHWISE), dwProblem);
    ASSERT_TRUE(dw.has_value());
    EXPECT_EQ(dw->conv.grid[0], 32768);
    EXPECT_FALSE(native::dgradWeightStaging(*dw, dwProblem).staged);
    const auto wino = native::dgradPlan(parsed(WINO23), problem3x3(16, 32, 32, 128, 1, 1));
    ASSERT_TRUE(wino.has_value());
    EXPECT_EQ(wino->conv.grid, (std::array<int64_t, 3>{256, 1, 1}));
    EXPECT_EQ(wino->conv.block, 512);
    EXPECT_EQ(wino->weightLayout, native::DgradWeightLayout::KCYX);
}

TEST(TestConvNchwNativeDgradGeometry, PointwiseStride2RunsTheFlatKernelThenScatters)
{
    const native::Problem p{128, 1024, 2048, 16, 16, 1, 1, 2, 2, 0, 0, 1, 1, 1};
    const auto plan = native::dgradPlan(parsed(PW), p);
    ASSERT_TRUE(plan.has_value() && plan->scatter.has_value());
    EXPECT_EQ(plan->conv.grid[0], 512);
    EXPECT_EQ(plan->convBytes, (std::array<int64_t, 3>{33554432, 4194304, 16777216}));
    EXPECT_EQ(plan->scatter->launch.grid[0], 8192);
    EXPECT_EQ(plan->scatter->args,
              (std::array<int32_t, 9>{16777216, 16, 8, 8, 8, 1, 3, 1, 4}));
    const auto staging = native::dgradWeightStaging(*plan, p);
    EXPECT_EQ(staging.kernelOffset, 16777216);
    EXPECT_EQ(staging.workspaceBytes, 20971520);
    // An odd W (the scatter's column pairs).
    EXPECT_FALSE(native::dgradPlan(parsed(PW),
                                   native::Problem{128, 1024, 2048, 16, 15, 1, 1, 2, 2, 0, 0, 1, 1, 1}));
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
