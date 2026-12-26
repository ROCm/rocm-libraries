// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvDgradAotGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvNchwTranspose.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/ConvDgradMatcherTestSupport.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/ConvNchwNativeTestSupport.hpp"

/**
 * @file TestGfx950ConvDgradAotFlex.cpp
 * @brief hipkernel:Gfx950ConvDgradAot's flex kernels (make_conv_flex_kdp.py) through the
 *        engine's registered symbols: where the kernel matcher offers a forward flex
 *        kernel that reads the filter the merged prep launch flips (an all-NCHW or an
 *        all-NHWC graph, groups 1, ConvNchwPrep in its archive), and that a flex kernel
 *        is offered only when its pack's launches (`sources`) are its plan's launches.
 *        The flex plans themselves are TestConvLabelGeometry.cpp's and the harness's
 *        (nchw_flex_harness). Host-only.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hipdnn_plugin_sdk::ingestor;
using namespace hip_kernel_provider::kernel_ingestor_engine::conv_nchw_native_test;
namespace dgrad = hip_kernel_provider::kernel_ingestor_engine::conv_dgrad_aot;
namespace conv_nchw = hip_kernel_provider::kernel_ingestor_engine::conv_nchw;
using namespace hip_kernel_provider::kernel_ingestor_engine::dgrad_matcher_test;

constexpr PackSymbols GFX950_CONV_DGRAD_AOT{"hipkernel:Gfx950ConvDgradAot",
                                            "hipkernel.gfx950_conv_dgrad_aot.graph_match",
                                            "",
                                            "hipkernel.gfx950_conv_dgrad_aot.kernel_match",
                                            "hipkernel.gfx950_conv_dgrad_aot.score",
                                            "hipkernel.gfx950_conv_dgrad_aot.dispatch",
                                            "gfx950_conv_dgrad.dy.uid",
                                            "gfx950_conv_dgrad.w.uid",
                                            "gfx950_conv_dgrad.dx.uid"};

/// A shipped prep-flip label (gfx950_conv_dgrad_aot_nchw_flex_fp16): the 1-D stride-1
/// dgrad as a forward over dY, without wt, so it reads the prep-flipped filter.
const std::string PREP_FLIP = "fwd-direct_fwd_flex_mfma-fp16-2d-f1x7-p0x3-s1x1-d1x1-c0k0-bk=64-"
                              "split_c=1-wave64-gfx950-llvm24";
/// The same kernel split-C (a label make_conv_flex_kdp.py refuses as prep-flip): packed
/// with conv and reduce launches it plans as a filter transpose, conv and fold.
const std::string PREP_FLIP_SPLIT = "fwd-direct_fwd_flex_mfma-fp16-2d-f1x7-p0x3-s1x1-d1x1-c0k0-"
                                    "bk=64-split_c=2-wave64-gfx950-llvm24";
/// A shipped rtc label (gfx950_conv_dgrad_aot_nchw_flex_rtc_fp16): its own filter transpose,
/// then the conv.
const std::string RTC = "dgrad-direct_dgrad_flex_mfma-fp16-2d-f3x3-p1x1-s2x2-d1x1-c0k0-bk=256-"
                        "split_c=1-wave64-gfx950-llvm24";

const std::set<std::string> RTC_LAUNCHES{"transpose", "conv"};
const std::set<std::string> SPLIT_C_LAUNCHES{"conv", "reduce"};

/// A flex instance as make_conv_flex_kdp.py emits it: layout NCHW, kernel_family 3 and the
/// rocKE label as instance_id, its code in @p archive, packaging @p launches.
KernelDefinition flexKernel(const std::string& label,
                            const std::string& archive,
                            const std::set<std::string>& launches = {})
{
    KernelDefinition kernel;
    kernel.name = "gfx950_conv_dgrad_aot_nchw_flex_fp16_" + label;
    kernel.source.kind = KernelSourceKind::KPACK;
    kernel.source.library = archive;
    kernel.metadata = {{"dtype", std::string("fp16")},
                       {"wave_size", int64_t{64}},
                       {"pipeline", std::string("direct")},
                       {"epilogue", std::string("direct")},
                       {"layout", std::string("NCHW")},
                       {"kernel_family", int64_t{3}},
                       {"direct_variant", std::string("none")},
                       {"instance_id", label}};
    for(const auto& launch : launches)
    {
        kernel.sources.emplace(launch, kernel.source);
    }
    return kernel;
}

/// Files the engine's NCHW transposes under @p archive and, with @p prep, its ConvNchwPrep
/// (the process-wide registries are keyed by archive, so each test names its own).
void fileHelpers(const std::string& archive, uint8_t pack, bool prep)
{
    std::vector<KernelDefinition> helpers;
    for(const int64_t width : {1, 2, 4, 8})
    {
        helpers.push_back(nchwTransposeKernelOf(dgrad::GFX950, pack, width, archive));
    }
    if(prep)
    {
        auto kernel = nchwTransposeKernelOf(dgrad::GFX950, pack, 8, archive);
        kernel.kernelId = idOf(0xFFFFFE00U, pack);
        kernel.name = "gfx950_conv_dgrad_aot_nchw_prep";
        kernel.metadata["instance_id"] = std::string("nchw_prep");
        kernel.metadata["pipeline"] = std::string("prep");
        helpers.push_back(kernel);
    }
    prepareKernels(helpers, GFX950_CONV_DGRAD_AOT.kernelMatcher);
    ASSERT_EQ(conv_nchw::flipFilterServed(GFX950_CONV_DGRAD_AOT.engineName, archive), prep);
}

/// @p shape as a graph whose dY, W, dX are NCHW (W KCYX) where @p layouts says so, NHWC
/// elsewhere.
GraphFixture fixtureOf(const DgradShape& shape, std::array<bool, 3> layouts = {true, true, true})
{
    auto spec = graphSpec(shape);
    for(size_t i = 0; i < layouts.size(); ++i)
    {
        if(layouts[i])
        {
            const auto& dims = spec.tensors[i].dims;
            spec.tensors[i].strides = nchw(dims[0], dims[1], dims[2], dims[3]).strides;
        }
    }
    return GraphFixture(buildGraph(spec), gfx950Properties());
}

/// 2 x 64 x 8x32 dX, 64 dY channels, f1x7 s1 p0x3: the prep-flip label's problem.
DgradShape rowShape(int64_t groups = 1)
{
    DgradShape shape;
    shape.c = shape.k = 64;
    shape.groups = groups;
    shape.h = 8;
    shape.w = 32;
    shape.y = 1;
    shape.x = 7;
    shape.pH = 0;
    shape.pW = 3;
    return shape;
}

/// 2 x 64 x 32x32 dX, 64 dY channels, f3x3 s2 p1: the rtc label's problem.
DgradShape stridedShape()
{
    DgradShape shape;
    shape.c = shape.k = 64;
    shape.h = shape.w = 32;
    shape.sH = shape.sW = 2;
    return shape;
}

bool offered(const KernelDefinition& kernel, const GraphFixture& fixture)
{
    const auto bound = matchesGraph(GFX950_CONV_DGRAD_AOT, fixture.context());
    return bound && matchesKernel(GFX950_CONV_DGRAD_AOT, fixture.context(), kernel, *bound);
}

// The prep-flip kernel serves an all-NCHW graph (dY transposed, W flipped from KCYX) and an
// all-NHWC one (W flipped from KYXC) when its archive ships ConvNchwPrep; and the engine's
// handler takes it up to code loading.
TEST(TestGfx950ConvDgradAotFlex, APrepFlipKernelServesUniformLayoutsWithThePrepLaunch)
{
    const std::string archive = "test_gfx950_conv_dgrad_flex_prep.kpack";
    fileHelpers(archive, 0x41, true);
    const auto kernel = flexKernel(PREP_FLIP, archive);
    const auto nchwGraph = fixtureOf(rowShape());
    EXPECT_TRUE(offered(kernel, nchwGraph));
    const auto bound = matchesGraph(GFX950_CONV_DGRAD_AOT, nchwGraph.context());
    ASSERT_TRUE(bound);
    expectReachesCodeLoading(dispatchHandler(GFX950_CONV_DGRAD_AOT), nchwGraph, *bound, kernel);
    EXPECT_TRUE(offered(kernel, fixtureOf(rowShape(), {false, false, false})));
}

// Each prepFlip refusal: no ConvNchwPrep in the kernel's archive, a mixed-layout graph,
// grouped convolution.
TEST(TestGfx950ConvDgradAotFlex, APrepFlipKernelIsRefusedWithoutItsPrepConditions)
{
    const std::string withPrep = "test_gfx950_conv_dgrad_flex_prep_refusals.kpack";
    fileHelpers(withPrep, 0x42, true);
    const auto kernel = flexKernel(PREP_FLIP, withPrep);
    ASSERT_TRUE(offered(kernel, fixtureOf(rowShape())));
    for(const auto& layouts : std::vector<std::array<bool, 3>>{
            {true, false, true}, {false, true, true}, {false, false, true}, {true, true, false}})
    {
        const bool servedLayout = layouts[0] && layouts[1];
        EXPECT_EQ(offered(kernel, fixtureOf(rowShape(), layouts)), servedLayout)
            << layouts[0] << layouts[1] << layouts[2];
    }
    EXPECT_FALSE(offered(kernel, fixtureOf(rowShape(2))));

    const std::string withoutPrep = "test_gfx950_conv_dgrad_flex_no_prep.kpack";
    fileHelpers(withoutPrep, 0x43, false);
    EXPECT_FALSE(offered(flexKernel(PREP_FLIP, withoutPrep), fixtureOf(rowShape())));
    EXPECT_FALSE(
        offered(flexKernel(PREP_FLIP, withoutPrep), fixtureOf(rowShape(), {false, false, false})));
}

// A flex kernel is offered only when its pack packages exactly its plan's launches: the
// prep-flip label packed split-C plans as transpose, conv and fold, which no handler
// launches; an rtc label packed as a single launch, or without its transpose, likewise.
TEST(TestGfx950ConvDgradAotFlex, AFlexKernelIsOfferedOnlyWithItsPlansLaunches)
{
    const std::string archive = "test_gfx950_conv_dgrad_flex_launches.kpack";
    fileHelpers(archive, 0x44, true);
    EXPECT_FALSE(
        offered(flexKernel(PREP_FLIP_SPLIT, archive, SPLIT_C_LAUNCHES), fixtureOf(rowShape())));
    EXPECT_FALSE(offered(flexKernel(PREP_FLIP_SPLIT, archive, SPLIT_C_LAUNCHES),
                         fixtureOf(rowShape(), {false, false, false})));
    const auto strided = fixtureOf(stridedShape());
    EXPECT_TRUE(offered(flexKernel(RTC, archive, RTC_LAUNCHES), strided));
    EXPECT_FALSE(offered(flexKernel(RTC, archive), strided));
    EXPECT_FALSE(offered(flexKernel(RTC, archive, {"conv"}), strided));
    EXPECT_FALSE(offered(flexKernel(RTC, archive, SPLIT_C_LAUNCHES), strided));
}

// A split-C flex kernel without wt plans as its filter transpose, the conv and the fold, and
// packaged with exactly those launches its pack agrees with its plan; but no handler of the
// engine dispatches transpose, conv and reduce together, so the engine does not offer it.
TEST(TestGfx950ConvDgradAotFlex, AFlexKernelWhoseLaunchesNoHandlerDispatchesIsNotOffered)
{
    const std::string archive = "test_gfx950_conv_dgrad_flex_no_handler.kpack";
    fileHelpers(archive, 0x45, true);
    // 128 dY channels: two 64-channel chunks to split.
    auto shape = stridedShape();
    shape.c = shape.k = 128;
    const auto strided = fixtureOf(shape);
    const std::string rtcSplit = "dgrad-direct_dgrad_flex_mfma-fp16-2d-f3x3-p1x1-s2x2-d1x1-c0k0-"
                                 "bk=256-split_c=2-wave64-gfx950-llvm24";
    EXPECT_TRUE(offered(flexKernel(RTC, archive, RTC_LAUNCHES), strided));
    EXPECT_FALSE(offered(flexKernel(rtcSplit, archive, {"transpose", "conv", "reduce"}), strided));
    // With wt it reads its own filter: conv and reduce, which the split-C handler takes.
    const std::string wtSplit = "dgrad-direct_dgrad_flex_mfma-fp16-2d-f3x3-p1x1-s2x2-d1x1-c0k0-"
                                "bk=256-split_c=2-wt=true-wave64-gfx950-llvm24";
    EXPECT_TRUE(offered(flexKernel(wtSplit, archive, SPLIT_C_LAUNCHES), strided));
}

} // namespace

#endif
