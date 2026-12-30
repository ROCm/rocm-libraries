// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include <gtest/gtest.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>

#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvNchwNativeFwdGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/ConvNchwNativeTestSupport.hpp"
#ifdef HIPKERNELPROVIDER_PRODUCT_DESCRIPTOR_RELDIR
#include "tests/engines/kernel_ingestor_engine/packs/ConvAotShippedCatalog.hpp"
#endif
#include "tests/engines/kernel_ingestor_engine/packs/ConvFwdAotTestSupport.hpp"

/**
 * @file TestGfx950ConvFwdAotNativeNchw.cpp
 * @brief hipkernel:Gfx950ConvFwdAot's native-NCHW kernels through the engine's registered
 *        symbols: which graphs the kernel matcher offers them on (all-NCHW only), the
 *        workspace each handler reports for them (filter staging, split-C partial sums,
 *        none for a kernel prepare refuses) and which handler launches a split-C one;
 *        and an rr label kernel splitting the batch of an NCHW graph between the engine's
 *        transposes. The plans themselves are TestConvNchwNativeGeometry.cpp's. Host-only.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hipdnn_plugin_sdk::ingestor;
using namespace hip_kernel_provider::kernel_ingestor_engine::conv_nchw_native_test;
namespace conv_nchw_native = hip_kernel_provider::kernel_ingestor_engine::conv_nchw_native;
using namespace hip_kernel_provider::kernel_ingestor_engine::conv_fwd_aot_test;

constexpr const PackSymbols& GFX950_CONV_FWD_AOT = GFX950_FWD.pack;
constexpr const char* SPLIT_C_DISPATCH = "hipkernel.gfx950_conv_fwd_aot.split_c_dispatch";

/// Reads the graph's KCYX filter (w_kcyx), pads C in registers (c_mask): f7x7 s2 p3, C % 8.
const std::string KCYX = "fwd-direct_nchw_fwd-fp16-2d-f7x7-p3x3-s2x2-d1x1-c0k0-atom=32x32x8-"
                         "c_mask=true-ck=8-lds_pad=0-stage_group=4-tile_i=4-w_kcyx=true-"
                         "wave64-gfx950-llvm24";
/// Reads a KRSC repack of the filter: f3x3 s2 p1, C % 32.
const std::string KRSC
    = "fwd-direct_nchw_fwd-fp16-2d-f3x3-p1x1-s2x2-d1x1-c0k0-atom=16x16x32-chiplet_swizzle=true-"
      "ck=32-col_split=true-commit_skew=5-lds_pad=8-load_spread=8-stage_group=4-tile_i=8-"
      "tile_j=16-tile_k=32-waves_m=2-waves_n=2-waves_per_eu=2-wave64-gfx950-llvm24";
/// Reads a KRSC repack zero-padded along C to 8 (c_mask): f3x3 s2 p1, C % 8 != 0.
const std::string KRSC_C_MASK
    = "fwd-direct_nchw_fwd-fp16-2d-f3x3-p1x1-s2x2-d1x1-c0k0-atom=32x32x8-c_mask=true-ck=8-"
      "col_split=true-lds_pad=0-stage_group=4-tile_k=32-waves_m=1-waves_n=4-wave64-gfx950-"
      "llvm24";
/// KRSC with split_c=4: f3x3 s2 p1, C / 32 % 4.
const std::string KRSC_SPLIT_C
    = "fwd-direct_nchw_fwd-fp16-2d-f3x3-p1x1-s2x2-d1x1-c0k0-atom=16x16x32-chiplet_swizzle=true-"
      "ck=32-col_split=true-commit_skew=5-lds_pad=8-load_spread=8-split_c=4-stage_group=4-"
      "tile_i=8-tile_j=16-tile_k=32-waves_m=2-waves_n=2-waves_per_eu=2-wave64-gfx950-llvm24";
/// A shipped split_c=4 w_kcyx binary (gfx950_conv_fwd_aot_nchw_native_kcyx_split_c_fp16):
/// f3x3 s1 p1, W % 8 != 0 (w_tail).
const std::string KCYX_SPLIT_C
    = "fwd-direct_nchw_fwd-fp16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-atom=16x16x32-chiplet_swizzle=true-"
      "ck=32-commit_skew=2-lds_pad=0-load_spread=8-split_c=4-stage_group=4-tile_i=4-tile_j=16-"
      "tile_k=32-w_kcyx=true-w_tail=true-waves_m=1-waves_n=4-waves_per_eu=2-wave64-gfx950-"
      "llvm24";
const std::string DEPTHWISE
    = "fwd-direct_nchw_dw_fwd-fp16-2d-f3x3-p1x1-s1x1-d1x1-c1k1-dot2=true-planes=16-rows=4-"
      "tile_h=16-tile_w=56-vec=8-wave64-gfx950-llvm24";

/// A native-NCHW instance as make_conv_nchw_native_kdp.py emits it: layout NCHW,
/// kernel_family 2, direct_variant "none" and the rocKE label as instance_id, its code in
/// @p archive. A split-C one packages its "conv" and "reduce" launches in `sources`.
KernelDefinition
    nativeKernel(const std::string& label, const std::string& archive, bool splitC = false)
{
    auto kernel = aotKernel({0, 0, 0}, 0, "fp16", 0, 0);
    kernel.name = "gfx950_conv_fwd_aot_nchw_native_fp16_" + label;
    kernel.source.library = archive;
    kernel.metadata["pipeline"] = std::string("direct");
    kernel.metadata["epilogue"] = std::string("direct");
    kernel.metadata["layout"] = std::string("NCHW");
    kernel.metadata["kernel_family"] = int64_t{2};
    kernel.metadata["direct_variant"] = std::string("none");
    kernel.metadata["instance_id"] = label;
    if(splitC)
    {
        kernel.sources = {{"conv", kernel.source}, {"reduce", kernel.source}};
    }
    return kernel;
}

/// Files the engine's NCHW transposes under @p archive (the process-wide registry is keyed
/// by archive, so each test names its own).
void fileTransposes(const std::string& archive)
{
    hip_kernel_provider::kernel_ingestor_engine::registerNativeIngestorSymbols();
    const auto prepare
        = KernelPrepareRegistry::resolve(std::string(GFX950_CONV_FWD_AOT.kernelMatcher));
    for(const int64_t width : {1, 2, 4, 8})
    {
        auto transpose = aotNchwTransposeKernel(width, archive);
        transpose.prepared = prepare(transpose);
        transpose.preparedBy = prepare;
        retainPrepared(transpose.prepared);
    }
}

const IKernelDispatchHandler<Handle>& splitCHandler()
{
    (void)dispatchHandler(GFX950_CONV_FWD_AOT);
    const auto* handler = DispatchRegistry<Handle>::resolve(SPLIT_C_DISPATCH);
    if(handler == nullptr)
    {
        throw std::runtime_error(std::string(SPLIT_C_DISPATCH) + " is not registered");
    }
    return *handler;
}

/// @p shape as a graph whose X, W, Y are NCHW where @p layouts says so, NHWC elsewhere.
GraphFixture fixtureOf(const ConvShape& shape, std::array<bool, 3> layouts = {true, true, true})
{
    return GraphFixture(buildGraph(withNchw(convSpec(shape), layouts)), gfx950Properties());
}

/// The problem the KCYX instance serves: 2 x 3 x 32x32 -> 64, f7x7 s2 p3.
ConvShape kcyxShape()
{
    auto shape = denseShape(3, 64, 32, 32, 2);
    shape.y = shape.x = 7;
    shape.pH = shape.pW = 3;
    return shape;
}

// An all-NCHW graph is offered the native kernel, ranked as native (-0.25); a depthwise
// filter [K, 1, Y, X] is the same bytes in both layouts, so its NHWC strides still count.
TEST(TestGfx950ConvFwdAotNativeNchw, AChannelsFirstGraphIsServedByTheNativeKernel)
{
    const auto kernel = nativeKernel(KCYX, "test_gfx950_conv_fwd_native_match.kpack");
    const auto fixture = fixtureOf(kcyxShape());
    const auto bound = matchesGraph(GFX950_CONV_FWD_AOT, fixture.context());
    ASSERT_TRUE(bound);
    EXPECT_TRUE(matchesKernel(GFX950_CONV_FWD_AOT, fixture.context(), kernel, *bound));
    EXPECT_DOUBLE_EQ(scoreKernel(GFX950_CONV_FWD_AOT, fixture.context(), kernel, *bound), -0.25);
    expectReachesCodeLoading(dispatchHandler(GFX950_CONV_FWD_AOT), fixture, *bound, kernel);

    const auto depthwise = nativeKernel(DEPTHWISE, "test_gfx950_conv_fwd_native_match.kpack");
    const auto dwShape = depthwiseShape(32, 14, 14, 3, 1, 1);
    for(const auto& layouts : {std::array<bool, 3>{true, true, true}, {true, false, true}})
    {
        const auto dw = fixtureOf(dwShape, layouts);
        EXPECT_TRUE(matchesKernel(GFX950_CONV_FWD_AOT, dw.context(), depthwise)) << layouts[1];
    }
}

// An NHWC graph, or one mixing layouts, is not offered the native kernel (the engine's
// NHWC kernels, with transposes for its NCHW operands, still serve the graph itself).
TEST(TestGfx950ConvFwdAotNativeNchw, NhwcAndMixedLayoutGraphsAreRefused)
{
    const auto kernel = nativeKernel(KCYX, "test_gfx950_conv_fwd_native_refuse.kpack");
    for(const auto& layouts : std::vector<std::array<bool, 3>>{
            {false, false, false}, {true, true, false}, {false, true, true}, {true, false, true}})
    {
        const auto fixture = fixtureOf(kcyxShape(), layouts);
        const auto bound = matchesGraph(GFX950_CONV_FWD_AOT, fixture.context());
        ASSERT_TRUE(bound) << layouts[0] << layouts[1] << layouts[2];
        EXPECT_FALSE(matchesKernel(GFX950_CONV_FWD_AOT, fixture.context(), kernel, *bound))
            << layouts[0] << layouts[1] << layouts[2];
        EXPECT_LT(scoreKernel(GFX950_CONV_FWD_AOT, fixture.context(), kernel, *bound), 0.0);
        EXPECT_EQ(
            dispatchHandler(GFX950_CONV_FWD_AOT).workspaceBytes(fixture.context(), *bound, kernel),
            0U);
    }
    // A depthwise X held NHWC (C 32 over 14x14 pixels) is no NCHW tensor.
    const auto depthwise = nativeKernel(DEPTHWISE, "test_gfx950_conv_fwd_native_refuse.kpack");
    const auto dw = fixtureOf(depthwiseShape(32, 14, 14, 3, 1, 1), {false, true, true});
    EXPECT_FALSE(matchesKernel(GFX950_CONV_FWD_AOT, dw.context(), depthwise));
}

// A label built for another architecture is refused on gfx950, and gfx942's engine (which
// shares the decoder) refuses a gfx950 native label but admits its own gfx942 one.
TEST(TestGfx950ConvFwdAotNativeNchw, RefusesALabelOfAnotherArchitecture)
{
    const std::string archive = "test_gfx950_conv_fwd_native_arch.kpack";
    const auto fixture = fixtureOf(kcyxShape());
    ASSERT_TRUE(matchesKernel(GFX950_CONV_FWD_AOT, fixture.context(), nativeKernel(KCYX, archive)));
    auto gfx942Label = KCYX;
    gfx942Label.replace(gfx942Label.find("gfx950"), 6, "gfx942");
    EXPECT_FALSE(
        matchesKernel(GFX950_CONV_FWD_AOT, fixture.context(), nativeKernel(gfx942Label, archive)));

    const GraphFixture gfx942(buildGraph(withNchw(convSpec(kcyxShape()), {true, true, true})),
                              deviceProperties("gfx942"));
    EXPECT_FALSE(matchesKernel(GFX942_FWD.pack, gfx942.context(), nativeKernel(KCYX, archive)));
    EXPECT_TRUE(
        matchesKernel(GFX942_FWD.pack, gfx942.context(), nativeKernel(gfx942Label, archive)));
}

// The single-launch handler's workspace: none for a kernel reading the graph's KCYX filter;
// the KRSC repack (2 * K * KH * KW * C bytes) for one that repacks; for a c_mask repack the
// copy padded along C to 8, then the unpadded transpose at the next 256-byte boundary.
// A kernel the engine would refuse in prepare (no transposes in its archive yet, or a
// problem its plan declines) needs none.
TEST(TestGfx950ConvFwdAotNativeNchw, WorkspaceIsTheFilterStaging)
{
    const std::string archive = "test_gfx950_conv_fwd_native_workspace.kpack";
    const auto& handler = dispatchHandler(GFX950_CONV_FWD_AOT);
    const auto kcyx = nativeKernel(KCYX, archive);
    const auto krsc = nativeKernel(KRSC, archive);
    const auto cMask = nativeKernel(KRSC_C_MASK, archive);

    // KCYX: 2 x 3 x 32x32 -> 64, f7x7; no staging, and none needed for its 7x7 filter.
    const auto kcyxFixture = fixtureOf(kcyxShape());
    const auto kcyxBound = matchesGraph(GFX950_CONV_FWD_AOT, kcyxFixture.context());
    ASSERT_TRUE(kcyxBound);
    ASSERT_TRUE(matchesKernel(GFX950_CONV_FWD_AOT, kcyxFixture.context(), kcyx, *kcyxBound));
    EXPECT_EQ(handler.workspaceBytes(kcyxFixture.context(), *kcyxBound, kcyx), 0U);

    // KRSC: 2 x 64 x 32x32 -> 64, f3x3 s2; W 64 x 64 x 3x3 repacked: 73728 bytes.
    const auto dense = denseShape(64, 64, 32, 32, 2);
    const auto denseFixture = fixtureOf(dense);
    const auto denseBound = matchesGraph(GFX950_CONV_FWD_AOT, denseFixture.context());
    ASSERT_TRUE(denseBound);
    // The repack runs through the engine's transposes: none in the archive, not served.
    EXPECT_FALSE(matchesKernel(GFX950_CONV_FWD_AOT, denseFixture.context(), krsc, *denseBound));
    EXPECT_EQ(handler.workspaceBytes(denseFixture.context(), *denseBound, krsc), 0U);
    expectContractRefusal(handler, denseFixture, *denseBound, krsc);
    fileTransposes(archive);
    ASSERT_TRUE(matchesKernel(GFX950_CONV_FWD_AOT, denseFixture.context(), krsc, *denseBound));
    EXPECT_EQ(handler.workspaceBytes(denseFixture.context(), *denseBound, krsc),
              2U * 64 * 3 * 3 * 64);

    // c_mask: 2 x 3 x 32x32 -> 64, f3x3 s2. The kernel's copy, C padded to 8: 2 * 64 * 9 * 8
    // = 9216 bytes at 0; the transpose (2 * 64 * 9 * 3 = 3456 bytes) at 9216, a multiple of
    // 256.
    const auto cMaskFixture = fixtureOf(denseShape(3, 64, 32, 32, 2));
    const auto cMaskBound = matchesGraph(GFX950_CONV_FWD_AOT, cMaskFixture.context());
    ASSERT_TRUE(cMaskBound);
    ASSERT_TRUE(matchesKernel(GFX950_CONV_FWD_AOT, cMaskFixture.context(), cMask, *cMaskBound));
    EXPECT_EQ(handler.workspaceBytes(cMaskFixture.context(), *cMaskBound, cMask), 9216U + 3456U);

    // c_mask serves only C % 8 != 0: refused on the dense graph, so no workspace.
    EXPECT_FALSE(matchesKernel(GFX950_CONV_FWD_AOT, denseFixture.context(), cMask, *denseBound));
    EXPECT_EQ(handler.workspaceBytes(denseFixture.context(), *denseBound, cMask), 0U);
    expectContractRefusal(handler, denseFixture, *denseBound, cMask);
}

// A split-C kernel launches through the split-C handler only, its workspace the fp32
// partial sums (4 * split_c * N * K * Ho * Wo bytes) and then its filter staging at the
// next 256-byte boundary; the single-launch handler reports none for it and refuses it in
// prepare, and the split-C handler does the same for a single-launch kernel.
TEST(TestGfx950ConvFwdAotNativeNchw, SplitCKernelsRouteToTheSplitCHandler)
{
    const std::string archive = "test_gfx950_conv_fwd_native_split_c.kpack";
    fileTransposes(archive);
    const auto& single = dispatchHandler(GFX950_CONV_FWD_AOT);
    const auto& split = splitCHandler();
    EXPECT_TRUE(single.launchNames().empty());
    EXPECT_EQ(split.launchNames(), (std::set<std::string>{"conv", "reduce"}));

    // KCYX split_c=4 on 1 x 128 x 14x14 -> 64, f3x3 s1: partial sums 4 * 4 * 64 * 14 * 14.
    const auto kcyxSplit = nativeKernel(KCYX_SPLIT_C, archive, true);
    auto kcyxShape = denseShape(128, 64, 14, 14);
    kcyxShape.n = 1;
    const auto kcyxFixture = fixtureOf(kcyxShape);
    const auto kcyxBound = matchesGraph(GFX950_CONV_FWD_AOT, kcyxFixture.context());
    ASSERT_TRUE(kcyxBound);
    ASSERT_TRUE(matchesKernel(GFX950_CONV_FWD_AOT, kcyxFixture.context(), kcyxSplit, *kcyxBound));
    EXPECT_EQ(split.workspaceBytes(kcyxFixture.context(), *kcyxBound, kcyxSplit),
              4U * 4 * 64 * 14 * 14);
    EXPECT_EQ(single.workspaceBytes(kcyxFixture.context(), *kcyxBound, kcyxSplit), 0U);
    expectContractRefusal(single, kcyxFixture, *kcyxBound, kcyxSplit);
    expectReachesCodeLoading(split, kcyxFixture, *kcyxBound, kcyxSplit);

    // KRSC split_c=4 on 1 x 128 x 16x16 -> 64, f3x3 s2: partial sums 4 * 4 * 64 * 8 * 8 =
    // 65536 bytes, then the repacked W (2 * 64 * 9 * 128 = 147456 bytes) at 65536.
    const auto krscSplit = nativeKernel(KRSC_SPLIT_C, archive, true);
    auto krscShape = denseShape(128, 64, 16, 16, 2);
    krscShape.n = 1;
    const auto krscFixture = fixtureOf(krscShape);
    const auto krscBound = matchesGraph(GFX950_CONV_FWD_AOT, krscFixture.context());
    ASSERT_TRUE(krscBound);
    ASSERT_TRUE(matchesKernel(GFX950_CONV_FWD_AOT, krscFixture.context(), krscSplit, *krscBound));
    EXPECT_EQ(split.workspaceBytes(krscFixture.context(), *krscBound, krscSplit), 65536U + 147456U);
    EXPECT_EQ(single.workspaceBytes(krscFixture.context(), *krscBound, krscSplit), 0U);

    // A single-launch kernel: the single-launch handler's, never the split-C one's.
    const auto krsc = nativeKernel(KRSC, archive);
    const auto denseFixture = fixtureOf(denseShape(64, 64, 32, 32, 2));
    const auto denseBound = matchesGraph(GFX950_CONV_FWD_AOT, denseFixture.context());
    ASSERT_TRUE(denseBound);
    ASSERT_TRUE(matchesKernel(GFX950_CONV_FWD_AOT, denseFixture.context(), krsc, *denseBound));
    EXPECT_EQ(single.workspaceBytes(denseFixture.context(), *denseBound, krsc), 73728U);
    EXPECT_EQ(split.workspaceBytes(denseFixture.context(), *denseBound, krsc), 0U);
    expectContractRefusal(split, denseFixture, *denseBound, krsc);
    expectReachesCodeLoading(single, denseFixture, *denseBound, krsc);
}

/// The flat 1x1 stride-1 kernel behind the pw: recipe (a 1x1 stride-2 problem over Xs).
const std::string PW = "pw:fwd-direct_nchw_fwd-fp16-2d-f1x1-p0x0-s1x1-d1x1-c0k0-atom=32x32x16-"
                       "ck=32-lds_pad=8-stage_group=4-tile_i=1-tile_j=128-tile_k=256-waves_m=4-"
                       "waves_n=1-wave64-gfx950-llvm24";
constexpr const char* PW_DISPATCH = "hipkernel.gfx950_conv_fwd_aot.nchw_pw_dispatch";

// The pw: pack's dispatch resolves under its symbol with its own launches (subsample, conv);
// neither the engine's single-launch handler nor the split-C one takes a pw: kernel, and its
// workspace starts with the subsampled image Xs (N * C * Ho * Wo elements, Ho = Wo = 16 here)
// before the conv's own staging.
TEST(TestGfx950ConvFwdAotNativeNchw, PwKernelsRouteToTheirOwnHandler)
{
    const std::string archive = "test_gfx950_conv_fwd_native_pw.kpack";
    fileTransposes(archive);
    const auto& single = dispatchHandler(GFX950_CONV_FWD_AOT);
    const auto& split = splitCHandler();
    const auto* pw = DispatchRegistry<Handle>::tryResolve(PW_DISPATCH);
    ASSERT_NE(pw, nullptr) << PW_DISPATCH << " is not registered";
    EXPECT_EQ(pw->launchNames(), (std::set<std::string>{"subsample", "conv"}));

    auto kernel = nativeKernel(PW, archive);
    kernel.sources = {{"subsample", kernel.source}, {"conv", kernel.source}};
    auto shape = denseShape(64, 64, 32, 32, 2);
    shape.y = shape.x = 1;
    shape.pH = shape.pW = 0;
    const auto fixture = fixtureOf(shape);
    const auto bound = matchesGraph(GFX950_CONV_FWD_AOT, fixture.context());
    ASSERT_TRUE(bound);
    ASSERT_TRUE(matchesKernel(GFX950_CONV_FWD_AOT, fixture.context(), kernel, *bound));
    // A 1x1 KCYX filter is KRSC already, and C 64 needs no padding: Xs alone.
    constexpr size_t XS_BYTES = size_t{2} * 2 * 64 * 16 * 16;
    EXPECT_EQ(pw->workspaceBytes(fixture.context(), *bound, kernel), XS_BYTES);
    EXPECT_EQ(single.workspaceBytes(fixture.context(), *bound, kernel), 0U);
    EXPECT_EQ(split.workspaceBytes(fixture.context(), *bound, kernel), 0U);
    expectContractRefusal(single, fixture, *bound, kernel);
    expectContractRefusal(split, fixture, *bound, kernel);
    expectReachesCodeLoading(*pw, fixture, *bound, kernel);
}

/// A pw: kernel padding C to 8 (c_mask) over a flat W that is no multiple of 8 (w_tail).
const std::string PW_C_MASK
    = "pw:fwd-direct_nchw_fwd-fp16-2d-f1x1-p0x0-s1x1-d1x1-c0k0-atom=32x32x8-c_mask=true-ck=8-"
      "lds_pad=0-stage_group=4-tile_k=32-w_tail=true-waves_m=1-waves_n=4-wave64-gfx950-llvm24";

// A pw: kernel's filter staging follows Xs at the next 256-byte boundary: on 1 x 3 x 10x10
// (Xs 1 x 3 x 5x5: 150 bytes, no multiple of 16) the filter, C padded from 3 to 8, starts at
// 256 (2 * 64 * 8 = 1024 bytes).
TEST(TestGfx950ConvFwdAotNativeNchw, PwFilterStagingFollowsAnUnalignedXs)
{
    const std::string archive = "test_gfx950_conv_fwd_native_pw_c_mask.kpack";
    fileTransposes(archive);
    const auto* pw = DispatchRegistry<Handle>::tryResolve(PW_DISPATCH);
    ASSERT_NE(pw, nullptr) << PW_DISPATCH << " is not registered";
    auto kernel = nativeKernel(PW_C_MASK, archive);
    kernel.sources = {{"subsample", kernel.source}, {"conv", kernel.source}};
    auto shape = denseShape(3, 64, 10, 10, 2);
    shape.n = 1;
    shape.y = shape.x = 1;
    shape.pH = shape.pW = 0;
    const auto fixture = fixtureOf(shape);
    const auto bound = matchesGraph(GFX950_CONV_FWD_AOT, fixture.context());
    ASSERT_TRUE(bound);
    ASSERT_TRUE(matchesKernel(GFX950_CONV_FWD_AOT, fixture.context(), kernel, *bound));
    EXPECT_EQ(pw->workspaceBytes(fixture.context(), *bound, kernel), 256U + 2U * 64 * 8);
}

/// A label-carried implicit-GEMM fwd instance whose label carries @p tags (e.g.
/// "-onchw4", an NCHW-output twin), its code in @p archive.
KernelDefinition labelKernel(const std::string& tags, const std::string& archive)
{
    auto kernel = aotKernel({8, 8, 8});
    kernel.name = "gfx950_conv_fwd_aot_label_fp16" + tags;
    kernel.source.library = archive;
    kernel.metadata["instance_id"] = implicitLabelOf(kernel, tags);
    kernel.metadata["block_q"] = int64_t{3};
    return kernel;
}

// An NCHW-output twin (onchw<v>) serves an NCHW Y whose Ho*Wo its store width divides and
// writes that Y in place: the engine stages NHWC copies of X and W only. It is refused on
// an NHWC Y and where the width does not divide Ho*Wo; its base serves all of them, staging
// Y too on an NCHW one. On an NCHW Y the fallback score ranks the twin just above its base.
TEST(TestGfx950ConvFwdAotNativeNchw, AnOnchwTwinWritesAChannelsFirstYInPlace)
{
    const std::string archive = "test_gfx950_conv_fwd_onchw.kpack";
    fileTransposes(archive);
    const auto& handler = dispatchHandler(GFX950_CONV_FWD_AOT);
    const auto base = labelKernel("", archive);
    const auto twin = labelKernel("-onchw4", archive);
    const auto twin1 = labelKernel("-onchw1", archive);

    // 2 x 64 x 16x16 -> 64, f3x3 s1 p1: X and Y 65536 bytes each, W 73728.
    const auto shape = denseShape(64, 64, 16, 16);
    constexpr size_t X_BYTES = size_t{2} * 2 * 64 * 16 * 16;
    constexpr size_t W_BYTES = size_t{2} * 64 * 64 * 9;
    constexpr size_t Y_BYTES = X_BYTES;
    const auto nchw = fixtureOf(shape);
    const auto nchwBound = matchesGraph(GFX950_CONV_FWD_AOT, nchw.context());
    ASSERT_TRUE(nchwBound);
    ASSERT_TRUE(matchesKernel(GFX950_CONV_FWD_AOT, nchw.context(), base, *nchwBound));
    ASSERT_TRUE(matchesKernel(GFX950_CONV_FWD_AOT, nchw.context(), twin, *nchwBound));
    EXPECT_EQ(handler.workspaceBytes(nchw.context(), *nchwBound, base),
              X_BYTES + W_BYTES + Y_BYTES);
    EXPECT_EQ(handler.workspaceBytes(nchw.context(), *nchwBound, twin), X_BYTES + W_BYTES);
    const auto baseScore = scoreKernel(GFX950_CONV_FWD_AOT, nchw.context(), base, *nchwBound);
    const auto twinScore = scoreKernel(GFX950_CONV_FWD_AOT, nchw.context(), twin, *nchwBound);
    EXPECT_GT(twinScore, baseScore);
    EXPECT_GT(twinScore, scoreKernel(GFX950_CONV_FWD_AOT, nchw.context(), twin1, *nchwBound));
    EXPECT_LT(twinScore - baseScore, 1e-3 / 24.0);

    // An NHWC Y (X and W NCHW): the twin would store NCHW data into it.
    const auto nhwcY = fixtureOf(shape, {true, true, false});
    const auto nhwcYBound = matchesGraph(GFX950_CONV_FWD_AOT, nhwcY.context());
    ASSERT_TRUE(nhwcYBound);
    EXPECT_TRUE(matchesKernel(GFX950_CONV_FWD_AOT, nhwcY.context(), base, *nhwcYBound));
    EXPECT_FALSE(matchesKernel(GFX950_CONV_FWD_AOT, nhwcY.context(), twin, *nhwcYBound));
    EXPECT_EQ(handler.workspaceBytes(nhwcY.context(), *nhwcYBound, twin), 0U);

    // Ho*Wo 15*15: a 4-wide store would cross an image; a 1-wide one serves.
    const auto odd = fixtureOf(denseShape(64, 64, 15, 15));
    const auto oddBound = matchesGraph(GFX950_CONV_FWD_AOT, odd.context());
    ASSERT_TRUE(oddBound);
    EXPECT_TRUE(matchesKernel(GFX950_CONV_FWD_AOT, odd.context(), base, *oddBound));
    EXPECT_FALSE(matchesKernel(GFX950_CONV_FWD_AOT, odd.context(), twin, *oddBound));
    EXPECT_TRUE(matchesKernel(GFX950_CONV_FWD_AOT, odd.context(), twin1, *oddBound));
}

// A label whose onchw token does not parse (conv_nchw::labelOutNchw -1) is refused on every
// graph and ranked as a refusal: it stores NCHW at a width the engine cannot tell, so it
// must not run as an NHWC-output kernel either.
TEST(TestGfx950ConvFwdAotNativeNchw, AMalformedOnchwTokenIsRefused)
{
    const std::string archive = "test_gfx950_conv_fwd_onchw_malformed.kpack";
    fileTransposes(archive);
    const auto shape = denseShape(64, 64, 16, 16);
    for(const auto& layouts : {std::array<bool, 3>{false, false, false}, {true, true, true}})
    {
        const auto fixture = fixtureOf(shape, layouts);
        const auto bound = matchesGraph(GFX950_CONV_FWD_AOT, fixture.context());
        ASSERT_TRUE(bound);
        EXPECT_TRUE(matchesKernel(
            GFX950_CONV_FWD_AOT, fixture.context(), labelKernel("", archive), *bound));
        for(const auto* tags : {"-onchw3", "-onchw16", "-onchwx"})
        {
            const auto kernel = labelKernel(tags, archive);
            EXPECT_FALSE(matchesKernel(GFX950_CONV_FWD_AOT, fixture.context(), kernel, *bound))
                << tags << " NCHW " << layouts[0];
            EXPECT_DOUBLE_EQ(scoreKernel(GFX950_CONV_FWD_AOT, fixture.context(), kernel, *bound),
                             -1.0)
                << tags;
        }
    }
}

// An rr label kernel on a batch past the i32 launch ABI launches once per batch chunk
// (rrBatchSplitLaunch). On an NCHW graph the engine's transposes stage the operands as for
// any NHWC kernel (each image one i32 matrix, the batch addressed in int64), as the dgrad
// engine's rrBatchSplitPlan does: the kernel is served, its workspace the formatted weights
// and then the NHWC copies of the whole X, W and Y.
TEST(TestGfx950ConvFwdAotNativeNchw, AnRrLabelSplitsTheBatchOfAGraph)
{
    const std::string archive = "test_gfx950_conv_fwd_rr_batch_split.kpack";
    fileTransposes(archive);
    auto rr = aotKernel({0, 0, 0}, 0, "fp16", 0, 0);
    rr.name = "gfx950_conv_fwd_aot_label_rr_fp16_test";
    rr.source.library = archive;
    rr.metadata["pipeline"] = std::string("direct");
    rr.metadata["epilogue"] = std::string("direct");
    rr.metadata["kernel_family"] = int64_t{3};
    rr.metadata["instance_id"]
        = std::string("fwd-direct_fwd_rr_mfma-fp16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-kw16=4-wave64-"
                      "gfx950-llvm24");
    rr.sources = {{"wfmt", rr.source}, {"conv", rr.source}};
    (void)dispatchHandler(GFX950_CONV_FWD_AOT);
    const auto* handler
        = DispatchRegistry<Handle>::resolve("hipkernel.gfx950_conv_fwd_aot.label_rr_dispatch");
    ASSERT_NE(handler, nullptr);

    // 4 x 256 x 1024x1024 -> 256, f3x3 s1 p1: X and Y are 2 GiB each, two chunks of 2.
    auto shape = denseShape(256, 256, 1024, 1024);
    shape.n = 4;
    constexpr size_t WEIGHTS = size_t{2} * 256 * 9 * 256; // K * 3 * 3 * C, C a multiple of 64.
    constexpr size_t TENSOR = size_t{2} * 4 * 256 * 1024 * 1024;
    for(const auto& layouts : {std::array<bool, 3>{false, false, false}, {true, true, true}})
    {
        const bool nchw = layouts[0];
        SCOPED_TRACE(nchw ? "NCHW" : "NHWC");
        const auto fixture = fixtureOf(shape, layouts);
        const auto bound = matchesGraph(GFX950_CONV_FWD_AOT, fixture.context());
        ASSERT_TRUE(bound);
        ASSERT_TRUE(matchesKernel(GFX950_CONV_FWD_AOT, fixture.context(), rr, *bound));
        const auto workspace = handler->workspaceBytes(fixture.context(), *bound, rr);
        if(nchw)
        {
            EXPECT_GE(workspace, WEIGHTS + 2 * TENSOR + WEIGHTS);
        }
        else
        {
            EXPECT_EQ(workspace, WEIGHTS);
        }
    }
}

#ifdef HIPKERNELPROVIDER_PRODUCT_DESCRIPTOR_RELDIR
namespace shipped = hip_kernel_provider::kernel_ingestor_engine::conv_aot_shipped_catalog;

// The shipped bundle routes each native-NCHW kernel to the handler that launches it: one
// whose label splits C packages "conv" and "reduce" and sits in a pack of
// gfx950_conv_fwd_aot_split_c.udd.json (the split-C handler); every other one is a single launch in a pack of
// the engine's own dispatch.
TEST(TestGfx950ConvFwdAotNativeNchw, ShippedNativeKernelsParseAndNameTheirDispatch)
{
    const auto& bundle
        = shipped::shippedCatalog("gfx950", GFX950_CONV_FWD_AOT.engineName, "gfx950_conv_fwd_aot");
    if(bundle.manager == nullptr)
    {
        GTEST_SKIP() << shipped::notStaged("gfx950", GFX950_CONV_FWD_AOT.engineName);
    }
    expectShippedNativeKernelsParseAndRoute(
        bundle,
        "gfx950",
        GFX950_CONV_FWD_AOT.dispatch,
        SPLIT_C_DISPATCH,
        {{"pw:",
          std::set<std::string>{"subsample", "conv"},
          "hipkernel.gfx950_conv_fwd_aot.nchw_pw_dispatch"}},
        [](const std::string& label) { return conv_nchw_native::parseFwdInstance(label); });
}
#endif

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
