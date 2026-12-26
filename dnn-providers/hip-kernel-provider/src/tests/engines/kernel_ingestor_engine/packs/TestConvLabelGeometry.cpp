// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <cstdint>
#include <string>
#include <utility>

#include <gtest/gtest.h>

#include "engines/kernel_ingestor_engine/packs/ConvDirectLabelGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvFlexGeometry.hpp"

/**
 * @file TestConvLabelGeometry.cpp
 * @brief The descriptor checks of the label-carried conv instances the gfx950 conv AOT
 *        engines decode (ConvDirectLabelGeometry.hpp, ConvFlexGeometry.hpp): the rules a
 *        label's knobs alone cannot prove at pack time and the closed knob value sets.
 *        The launch plans themselves are held equal to rocKE's by the geometry harnesses
 *        (tools/direct_label_harness, tools/nchw_flex_harness). Host-only.
 */
namespace
{

namespace label = hip_kernel_provider::kernel_ingestor_engine::conv_direct_label;
namespace flex = hip_kernel_provider::kernel_ingestor_engine::conv_flex;
namespace native = hip_kernel_provider::kernel_ingestor_engine::conv_nchw_native;

/// A shipped small-C patch label: a 4x4 stride-4 stem on C = 3, K not baked.
const std::string PATCH_LABEL
    = "fwd-direct_fwd_smallc_mfma-bf16-2d-f4x4-p0x0-s4x4-d1x1-c3k0-nt=true-out_h=2-out_w=32-"
      "patch=true-tiles_k=4-tiles_p=4-waves_k=2-waves_p=1-wave64-gfx950-llvm24";

/// The stem PATCH_LABEL serves, with @p k output channels: 256 x 256 input, 64 x 64 output.
native::Problem stem(int64_t k)
{
    return native::Problem{1, 3, k, 256, 256, 4, 4, 4, 4, 0, 0, 1, 1, 1};
}

/// @p text with its first occurrence of @p from replaced by @p to.
std::string replaced(std::string text, const std::string& from, const std::string& to)
{
    const auto at = text.find(from);
    EXPECT_NE(at, std::string::npos) << from;
    return at == std::string::npos ? text : text.replace(at, from.size(), to);
}

} // namespace

TEST(TestConvLabelGeometry, ASmallCPatchKernelServesOnlyAKThatIsAMultipleOfEight)
{
    const auto instance = label::parseInstance(PATCH_LABEL);
    ASSERT_TRUE(instance.has_value());
    EXPECT_TRUE(instance->patch);
    EXPECT_FALSE(instance->quad);
    EXPECT_TRUE(label::fwdPlan(*instance, stem(64)).has_value());
    // K % 4 == 0 (the non-patch rule) but K % 8 != 0: the 8-channel stores would run past K.
    EXPECT_FALSE(label::fwdPlan(*instance, stem(68)).has_value());
}

TEST(TestConvLabelGeometry, AQuadPatchKernelServesAKThatIsAMultipleOfEight)
{
    // fwd_smallc_mfma_reason asks K % 8 of quad too (each of its two 16-byte stores is
    // masked on its own; rocKE ran K = 72 / 88 / 200 on gfx950).
    const auto instance
        = label::parseInstance(replaced(PATCH_LABEL, "patch=true-", "patch=true-quad=true-"));
    ASSERT_TRUE(instance.has_value());
    EXPECT_TRUE(instance->quad);
    EXPECT_TRUE(label::fwdPlan(*instance, stem(64)).has_value());
    EXPECT_TRUE(label::fwdPlan(*instance, stem(72)).has_value());
    EXPECT_FALSE(label::fwdPlan(*instance, stem(68)).has_value());
}

TEST(TestConvLabelGeometry, NtAndQuadAreRefusedWithoutPatch)
{
    EXPECT_FALSE(label::parseInstance(replaced(PATCH_LABEL, "patch=true-", "")).has_value());
    EXPECT_FALSE(
        label::parseInstance(replaced(PATCH_LABEL, "patch=true-", "patch=false-")).has_value());
    EXPECT_TRUE(label::parseInstance(replaced(PATCH_LABEL, "nt=true-", "")).has_value());
}

TEST(TestConvLabelGeometry, AZeroTileOrWaveKnobIsRefused)
{
    // Tiles, waves and channel steps divide the problem's extents: a 0 would fault in the
    // matcher, so the knob reader refuses it.
    for(const auto& [from, to] : {std::pair<std::string, std::string>{"tiles_k=4", "tiles_k=0"},
                                  {"tiles_p=4", "tiles_p=0"},
                                  {"waves_k=2", "waves_k=0"},
                                  {"waves_p=1", "waves_p=0"},
                                  {"out_h=2", "out_h=0"},
                                  {"out_w=32", "out_w=0"}})
    {
        EXPECT_FALSE(label::parseInstance(replaced(PATCH_LABEL, from, to)).has_value()) << to;
    }
}

TEST(TestConvLabelGeometry, AFlexLabelKeepsTheKnobsWhoseDefaultIsZero)
{
    // zl, rb, cold_pf and pf default to 0, so an explicit 0 is the default, not a fault.
    EXPECT_TRUE(flex::parseInstance("fwd-direct_fwd_flex_mfma-fp16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-"
                                    "bk=128-cold_pf=0-pf=0-rb=0-split_c=1-zl=0-wave64-gfx950-"
                                    "llvm24")
                    .has_value());
}

TEST(TestConvLabelGeometry, AFlexLabelOutsideTheClosedKnobSetsIsRefused)
{
    const std::string base = "fwd-direct_fwd_flex_mfma-fp16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-bk=128-"
                             "split_c=1-wave64-gfx950-llvm24";
    ASSERT_TRUE(flex::parseInstance(base).has_value());
    for(const auto& [from, to] : {std::pair<std::string, std::string>{"bk=128", "bk=0"},
                                  {"bk=128", "bk=96"},
                                  {"bk=128", "bk=64-bx=128"},
                                  {"bk=128", "bk=128-bx=0"},
                                  {"bk=128", "bk=128-cs=3"},
                                  {"split_c=1", "split_c=0"},
                                  {"bk=128", "bk=128-pf=7"},
                                  {"bk=128", "bk=128-rb=4"},
                                  {"bk=128", "bk=128-cold_pf=3"},
                                  {"bk=128", "bk=128-zl=-1"}})
    {
        EXPECT_FALSE(flex::parseInstance(replaced(base, from, to)).has_value()) << to;
    }
}

TEST(TestConvLabelGeometry, AForwardPlanRefusesAFlexKernelThatStoresItsOutputChannelsFirst)
{
    const auto problem = native::Problem{1, 64, 64, 16, 16, 3, 3, 1, 1, 1, 1, 1, 1, 1};
    const std::string base = "fwd-direct_fwd_flex_mfma-fp16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-bk=128-"
                             "split_c=1-wave64-gfx950-llvm24";
    const auto plain = flex::parseInstance(base);
    ASSERT_TRUE(plain.has_value());
    EXPECT_TRUE(flex::fwdPlan(*plain, problem).has_value());
    const auto onchw = flex::parseInstance(replaced(base, "bk=128-", "bk=128-onchw=true-"));
    ASSERT_TRUE(onchw.has_value());
    EXPECT_FALSE(flex::fwdPlan(*onchw, problem).has_value());
}

TEST(TestConvLabelGeometry, AForwardFlexPlanKeepsHoTimesWoBelowTheRuntimeDivisorBound)
{
    // Ho * Wo is a runtime divisor of the kernel, exact below 2^24 only; every tensor here
    // is far inside the i32 limits, so only that rule refuses the 4096 x 4096 output.
    const auto flat = flex::parseInstance(
        "fwd-direct_fwd_flex_mfma-bf16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-bk=256-flat=true-split_c=1-"
        "wave64-gfx950-llvm24");
    ASSERT_TRUE(flat.has_value());
    EXPECT_TRUE(
        flex::fwdPlan(*flat, native::Problem{1, 8, 8, 4096, 4095, 3, 3, 1, 1, 1, 1, 1, 1, 1})
            .has_value());
    EXPECT_FALSE(
        flex::fwdPlan(*flat, native::Problem{1, 8, 8, 4096, 4096, 3, 3, 1, 1, 1, 1, 1, 1, 1})
            .has_value());
}

TEST(TestConvLabelGeometry, AGraphProblemIsReadFieldByField)
{
    // native::problemOf over the engines' problems (hi / wi, y / x, dilationH / W names).
    struct GraphProblem
    {
        int64_t n = 1;
        int64_t c = 2;
        int64_t k = 3;
        int64_t hi = 4;
        int64_t wi = 5;
        int64_t y = 6;
        int64_t x = 7;
        int64_t strideH = 8;
        int64_t strideW = 9;
        int64_t padH = 10;
        int64_t padW = 11;
        int64_t dilationH = 12;
        int64_t dilationW = 13;
        int64_t groups = 14;
    };
    const auto p = native::problemOf(GraphProblem{});
    const std::array<int64_t, 14> fields{p.n,
                                         p.c,
                                         p.k,
                                         p.h,
                                         p.w,
                                         p.kh,
                                         p.kw,
                                         p.strideH,
                                         p.strideW,
                                         p.padH,
                                         p.padW,
                                         p.dilH,
                                         p.dilW,
                                         p.groups};
    for(size_t i = 0; i < fields.size(); ++i)
    {
        EXPECT_EQ(fields[i], static_cast<int64_t>(i) + 1) << i;
    }
}

TEST(TestConvLabelGeometry, FlexAndGenericLabelInstancesShareOneKernelFamily)
{
    // rocKE: KERNEL_FAMILY_DIRECT_LABEL = KERNEL_FAMILY_FLEX = 3; layout tells them apart.
    static_assert(flex::KERNEL_FAMILY == native::KERNEL_FAMILY_DIRECT_LABEL);
    static_assert(label::KERNEL_FAMILY == native::KERNEL_FAMILY_DIRECT_LABEL);
    EXPECT_EQ(native::KERNEL_FAMILY_DIRECT_LABEL, 3);
    EXPECT_NE(native::KERNEL_FAMILY, native::KERNEL_FAMILY_DIRECT_LABEL);
}

TEST(TestConvLabelGeometry, ASmallCDgradPlanKeepsTheFilterBelowTheMaskedAccessBound)
{
    // dgrad_smallc_mfma's W chunk DMA walks the whole KRSC filter, so its bytes
    // (2 * K * 3 * 3 * 16) stay below OOB_BASE less one K row, as dY's and dX's do.
    const auto smallc = label::parseInstance("dgrad-direct_dgrad_smallc_mfma-fp16-2d-f3x3-p1x1-"
                                             "s1x1-d1x1-c16k0-wave64-gfx950-llvm24");
    ASSERT_TRUE(smallc.has_value());
    const auto withK
        = [](int64_t k) { return native::Problem{1, 16, k, 4, 16, 3, 3, 1, 1, 1, 1, 1, 1, 1}; };
    // 288 K <= OOB_BASE - 2 K at K = 7347200; at K = 7347264 the filter passes it.
    EXPECT_TRUE(label::dgradPlan(*smallc, withK(7347200)).has_value());
    EXPECT_FALSE(label::dgradPlan(*smallc, withK(7347264)).has_value());
}

TEST(TestConvLabelGeometry, BothDgradPlansShareTheTransposedProblemAndItsRefusals)
{
    // f3x3 p1 s1 d1 over 2 x 16 x 10x12, 24 output channels: dY is 10x12, the flipped
    // padding 1, C and K swapped.
    const native::DirectProblem p{2, 10, 12, 1, 16, 24, 3, 3, 1, 1, 1, 1, 1};
    const auto t = native::dgradTransposedProblem(p);
    ASSERT_TRUE(t.has_value());
    EXPECT_EQ(t->h, 10);
    EXPECT_EQ(t->w, 12);
    EXPECT_EQ(t->cpg, 24);
    EXPECT_EQ(t->kpg, 16);
    EXPECT_EQ(t->padH, 1);
    EXPECT_EQ(t->padW, 1);
    EXPECT_EQ(t->stride, 1);
    EXPECT_EQ(t->ho(), p.h);
    EXPECT_EQ(t->wo(), p.w);
    // Stride and dilation are kept (the forward rules refuse them), dilation in the flip.
    auto dilated = p;
    dilated.dilH = 2;
    dilated.stride = 2;
    ASSERT_TRUE(native::dgradTransposedProblem(dilated).has_value());
    EXPECT_EQ(native::dgradTransposedProblem(dilated)->padH, 3);
    EXPECT_EQ(native::dgradTransposedProblem(dilated)->stride, 2);
    // A padding past dil * (KH - 1) flips below 0.
    auto padded = p;
    padded.padW = 3;
    EXPECT_FALSE(native::dgradTransposedProblem(padded).has_value());

    // The dgrad ABI's block: dY's NHWK strides, then dX's NHWC strides.
    const auto args = native::dgradKernargs(p);
    const std::array<int32_t, 14> expected{
        2, 10, 12, 10, 12, 1, 16, 24, 10 * 12 * 24, 12 * 24, 24, 10 * 12 * 16, 12 * 16, 16};
    EXPECT_EQ(args, expected);
}

TEST(TestConvLabelGeometry, ADgradPpPlanRefusesAPaddingThatFlipsBelowZero)
{
    // A pp dgrad label baking PAD 3 on a 3x3 filter: the transposed problem's padding is
    // 2 - 3 = -1 (its output is still dX's extent), which pp_mfma_reason refuses.
    const auto same = label::parseInstance("dgrad-direct_dgrad_pp_mfma-fp16-2d-f3x3-p1x1-s1x1-"
                                           "d1x1-c0k0-block_k=64-wave64-gfx950-llvm24");
    const auto past = label::parseInstance("dgrad-direct_dgrad_pp_mfma-fp16-2d-f3x3-p3x3-s1x1-"
                                           "d1x1-c0k0-block_k=64-wave64-gfx950-llvm24");
    ASSERT_TRUE(same.has_value());
    ASSERT_TRUE(past.has_value());
    EXPECT_TRUE(
        label::dgradPlan(*same, native::Problem{1, 64, 64, 32, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1})
            .has_value());
    EXPECT_FALSE(
        label::dgradPlan(*past, native::Problem{1, 64, 64, 32, 32, 3, 3, 1, 1, 3, 3, 1, 1, 1})
            .has_value());
}

TEST(TestConvLabelGeometry, AWindowedPlanKeepsItsChannelGridUnderTheHardwareCap)
{
    // Depthwise 3x3 over one 1x1 pixel: 8 channels per block (one MFMA wave), so grid y is
    // C / 8; 65535 blocks are the cap.
    const auto win = label::parseInstance("dgrad-direct_depthwise_dgrad_win-fp16-2d-f3x3-p1x1-"
                                          "s1x1-d1x1-c1k1-mfma=true-wave64-gfx950-llvm24");
    ASSERT_TRUE(win.has_value());
    const auto depthwise
        = [](int64_t c) { return native::Problem{1, c, c, 1, 1, 3, 3, 1, 1, 1, 1, 1, 1, c}; };
    const auto fits = label::dgradPlan(*win, depthwise(int64_t{8} * 65535));
    ASSERT_TRUE(fits.has_value());
    EXPECT_EQ(fits->grid[1], 65535);
    EXPECT_FALSE(label::dgradPlan(*win, depthwise(int64_t{8} * 65536)).has_value());
}

TEST(TestConvLabelGeometry, AFlexFilterTransposeKeepsItsGridUnderTheHardwareCap)
{
    // A stride-1 1x1 dgrad through the forward kernel without wt: its own filter transpose
    // runs one block per 64 x 64 (k, c) tile, grid y over kpg, so 65535 * 64 is the cap.
    const auto flex = flex::parseInstance("fwd-direct_fwd_flex_mfma-fp16-2d-f1x1-p0x0-s1x1-d1x1-"
                                          "c0k0-bk=64-split_c=1-wave64-gfx950-llvm24");
    ASSERT_TRUE(flex.has_value());
    const auto pointwise
        = [](int64_t k) { return native::Problem{1, 64, k, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1}; };
    const auto fits = flex::dgradPlan(*flex, pointwise(int64_t{64} * 65535));
    ASSERT_TRUE(fits.has_value());
    ASSERT_TRUE(fits->transposeGrid.has_value());
    EXPECT_EQ((*fits->transposeGrid)[1], 65535);
    EXPECT_FALSE(flex::dgradPlan(*flex, pointwise(int64_t{64} * 65536)).has_value());
}

TEST(TestConvLabelGeometry, AFlexLabelTakesEveryXcdValueOfItsSpec)
{
    // FwdFlexMfmaSpec.xcd is False, True, 2 or 3; the walk changes the item order only, so
    // every value plans as xcd off does.
    const std::string base = "fwd-direct_fwd_flex_mfma-fp16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-bk=128-"
                             "split_c=1-sw=true-wave64-gfx950-llvm24";
    const auto problem = native::Problem{1, 64, 128, 16, 16, 3, 3, 1, 1, 1, 1, 1, 1, 1};
    const auto plain = flex::parseInstance(base);
    ASSERT_TRUE(plain.has_value());
    const auto plan = flex::fwdPlan(*plain, problem);
    ASSERT_TRUE(plan.has_value());
    for(const auto& [text, value] : {std::pair<std::string, int64_t>{"xcd=true", 1},
                                     {"xcd=false", 0},
                                     {"xcd=2", 2},
                                     {"xcd=3", 3}})
    {
        const auto instance
            = flex::parseInstance(replaced(base, "split_c=1-", "split_c=1-" + text + "-"));
        ASSERT_TRUE(instance.has_value()) << text;
        EXPECT_EQ(instance->xcd, value) << text;
        const auto other = flex::fwdPlan(*instance, problem);
        ASSERT_TRUE(other.has_value()) << text;
        EXPECT_EQ(other->grid, plan->grid) << text;
        EXPECT_EQ(other->kernargs, plan->kernargs) << text;
    }
    for(const std::string text : {"xcd=4", "xcd=-1", "xcd=yes"})
    {
        EXPECT_FALSE(flex::parseInstance(replaced(base, "split_c=1-", "split_c=1-" + text + "-"))
                         .has_value())
            << text;
    }
}

TEST(TestConvLabelGeometry, ALabelNamingAKnobTwiceIsRefused)
{
    // Which value the binary was built with is ambiguous: every label form refuses it
    // rather than reading the first.
    EXPECT_FALSE(native::parseLabel("fwd-direct_fwd_flex_mfma-fp16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-"
                                    "bk=64-split_c=1-bk=256-wave64-gfx950-llvm24")
                     .has_value());
    EXPECT_FALSE(flex::parseInstance("fwd-direct_fwd_flex_mfma-fp16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-"
                                     "bk=64-split_c=1-bk=64-wave64-gfx950-llvm24")
                     .has_value());
    EXPECT_FALSE(
        label::parseInstance(replaced(PATCH_LABEL, "out_h=2-", "out_h=2-out_h=4-")).has_value());
    EXPECT_TRUE(native::parseLabel("fwd-direct_fwd_flex_mfma-fp16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-"
                                   "bk=64-split_c=1-wave64-gfx950-llvm24")
                    .has_value());
}

#endif
