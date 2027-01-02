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
#include "engines/kernel_ingestor_engine/packs/ConvDgradAotGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvNchwNativeDgradGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/ConvNchwNativeTestSupport.hpp"
#ifdef HIPKERNELPROVIDER_PRODUCT_DESCRIPTOR_RELDIR
#include "tests/engines/kernel_ingestor_engine/packs/ConvAotShippedCatalog.hpp"
#endif
#include "tests/engines/kernel_ingestor_engine/packs/ConvDgradMatcherTestSupport.hpp"

/**
 * @file TestGfx950ConvDgradAotNativeNchw.cpp
 * @brief hipkernel:Gfx950ConvDgradAot's native-NCHW kernels through the engine's registered
 *        symbols: which graphs the kernel matcher offers them on (all-NCHW only, a label
 *        of this arch, the launches the kernel packages), the workspace each handler
 *        reports for them (filter staging, split-C partial sums, none for a kernel prepare
 *        refuses) and which handler launches a split-C one
 *        (gfx950_conv_dgrad_aot_nchw_split_c.udd.json's). The plans themselves are
 *        TestConvNchwNativeDgradGeometry.cpp's. Host-only.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hipdnn_plugin_sdk::ingestor;
using namespace hip_kernel_provider::kernel_ingestor_engine::conv_nchw_native_test;
namespace conv_nchw_native = hip_kernel_provider::kernel_ingestor_engine::conv_nchw_native;
namespace dgrad = hip_kernel_provider::kernel_ingestor_engine::conv_dgrad_aot;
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
/// The symbol gfx950_conv_dgrad_aot_nchw_split_c.udd.json names.
/// gfx942's dgrad engine, which shares the native decoder.
constexpr PackSymbols GFX942_CONV_DGRAD_AOT{"hipkernel:Gfx942ConvDgradAot",
                                            "hipkernel.gfx942_conv_dgrad_aot.graph_match",
                                            "",
                                            "hipkernel.gfx942_conv_dgrad_aot.kernel_match",
                                            "hipkernel.gfx942_conv_dgrad_aot.score",
                                            "hipkernel.gfx942_conv_dgrad_aot.dispatch",
                                            "gfx942_conv_dgrad.dy.uid",
                                            "gfx942_conv_dgrad.w.uid",
                                            "gfx942_conv_dgrad.dx.uid"};
constexpr const char* SPLIT_C_DISPATCH = "hipkernel.gfx950_conv_dgrad_aot.nchw_split_c_dispatch";

/// Reads the graph's KCYX filter (w_kcyx): f3x3 s2 p1, K % 32, Wo % 8.
const std::string KCYX = "dgrad-direct_nchw_dgrad-fp16-2d-f3x3-p1x1-s2x2-d1x1-c0k0-lds_pad=8-"
                         "stage_group=8-w_kcyx=true-wave64-gfx950-llvm24";
/// The same binary reading a CYXK repack of the filter.
const std::string CYXK = "dgrad-direct_nchw_dgrad-fp16-2d-f3x3-p1x1-s2x2-d1x1-c0k0-lds_pad=8-"
                         "stage_group=8-wave64-gfx950-llvm24";
/// Reads a CYXK repack zero-padded along K to 8 (c_mask): f1x7 s1 p0x3, K % 8 != 0.
const std::string CYXK_C_MASK
    = "dgrad-direct_nchw_dgrad-fp16-2d-f1x7-p0x3-s1x1-d1x1-c0k0-atom=32x32x8-c_mask=true-ck=8-"
      "lds_pad=8-tile_c=32-tile_i=1-tile_j=128-waves_m=1-waves_n=1-wave64-gfx950-llvm24";
/// A shipped split_c=4 forward-over-dY binary reading KCYX
/// (gfx950_conv_dgrad_aot_nchw_native_kcyx_split_c_fp16): f3x3 s1 p1, K / 32 % 4.
const std::string KCYX_SPLIT_C
    = "dgrad-direct_nchw_dgrad_fprop-fp16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-atom=16x16x32-"
      "chiplet_swizzle=true-ck=32-commit_skew=5-lds_pad=16-load_spread=8-split_c=4-"
      "stage_group=4-tile_i=16-tile_j=16-tile_k=32-w_kcyx=true-waves_m=2-waves_n=2-"
      "waves_per_eu=2-wave64-gfx950-llvm24";
/// split_c=2 through the forward, reading a CYXK repack: f3x3 s1 p1, K / 32 % 2.
const std::string CYXK_SPLIT_C
    = "dgrad-direct_nchw_dgrad_fprop-fp16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-atom=16x16x32-ck=32-"
      "lds_pad=16-split_c=2-stage_group=8-tile_i=8-tile_j=16-tile_k=32-waves_m=2-waves_n=2-"
      "waves_per_eu=2-whole_halo=true-wave64-gfx950-llvm24";

/// A native-NCHW instance as make_conv_nchw_native_kdp.py emits it: layout NCHW,
/// kernel_family 2, direct_variant "none" and the rocKE label as instance_id, its code in
/// @p archive. @p launches are the `sources` it packages ("conv" and "reduce" for a
/// split-C kernel, none for a single-launch one).
KernelDefinition nativeKernel(const std::string& label,
                              const std::string& archive,
                              const std::set<std::string>& launches = {})
{
    KernelDefinition kernel;
    kernel.name = "gfx950_conv_dgrad_aot_nchw_native_fp16_" + label;
    kernel.source.kind = KernelSourceKind::KPACK;
    kernel.source.library = archive;
    kernel.metadata = {{"dtype", std::string("fp16")},
                       {"wave_size", int64_t{64}},
                       {"pipeline", std::string("direct")},
                       {"epilogue", std::string("direct")},
                       {"layout", std::string("NCHW")},
                       {"kernel_family", int64_t{2}},
                       {"direct_variant", std::string("none")},
                       {"instance_id", label}};
    for(const auto& launch : launches)
    {
        kernel.sources.emplace(launch, kernel.source);
    }
    return kernel;
}

const std::set<std::string> SPLIT_C_LAUNCHES{"conv", "reduce"};

/// Files the engine's NCHW transposes under @p archive in pack @p pack (the process-wide
/// registry is keyed by archive, so each test names its own).
void fileTransposes(const std::string& archive, uint8_t pack)
{
    std::vector<KernelDefinition> transposes;
    for(const int64_t width : {1, 2, 4, 8})
    {
        transposes.push_back(nchwTransposeKernelOf(dgrad::GFX950, pack, width, archive));
    }
    prepareKernels(transposes, GFX950_CONV_DGRAD_AOT.kernelMatcher);
}

const IKernelDispatchHandler<Handle>& splitCHandler()
{
    (void)dispatchHandler(GFX950_CONV_DGRAD_AOT);
    const auto* handler = DispatchRegistry<Handle>::resolve(SPLIT_C_DISPATCH);
    if(handler == nullptr)
    {
        throw std::runtime_error(std::string(SPLIT_C_DISPATCH) + " is not registered");
    }
    return *handler;
}

/// @p shape as a graph whose dY, W, dX are NCHW (W KCYX) where @p layouts says so, NHWC
/// elsewhere, on a device of @p arch.
GraphFixture fixtureOf(const DgradShape& shape,
                       std::array<bool, 3> layouts = {true, true, true},
                       const std::string& arch = "gfx950")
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
    return GraphFixture(buildGraph(spec), gfx950Properties(arch));
}

/// 2 x 64 x 32x32 dX, 64 dY channels, f3x3 s2 p1 (dY 16x16): the KCYX and CYXK
/// instances' problem.
DgradShape denseShape()
{
    DgradShape shape;
    shape.c = shape.k = 64;
    shape.h = shape.w = 32;
    shape.sH = shape.sW = 2;
    return shape;
}

/// 1 x @p c x 16x16 dX, @p k dY channels, f3x3 s1 p1: the split-C instances' problem.
DgradShape splitShape(int64_t c, int64_t k)
{
    DgradShape shape;
    shape.n = 1;
    shape.c = c;
    shape.k = k;
    shape.h = shape.w = 16;
    return shape;
}

// An all-NCHW graph is offered the native kernel, ranked as native (-0.25), and the
// engine's handler takes it up to code loading.
TEST(TestGfx950ConvDgradAotNativeNchw, AChannelsFirstGraphIsServedByTheNativeKernel)
{
    const auto kernel = nativeKernel(KCYX, "test_gfx950_conv_dgrad_native_match.kpack");
    const auto fixture = fixtureOf(denseShape());
    const auto bound = matchesGraph(GFX950_CONV_DGRAD_AOT, fixture.context());
    ASSERT_TRUE(bound);
    EXPECT_TRUE(matchesKernel(GFX950_CONV_DGRAD_AOT, fixture.context(), kernel, *bound));
    EXPECT_DOUBLE_EQ(scoreKernel(GFX950_CONV_DGRAD_AOT, fixture.context(), kernel, *bound), -0.25);
    expectReachesCodeLoading(dispatchHandler(GFX950_CONV_DGRAD_AOT), fixture, *bound, kernel);
}

// An NHWC graph, or one mixing layouts, is not offered the native kernel (the engine's
// NHWC kernels, with transposes for its NCHW operands, still serve the graph itself).
TEST(TestGfx950ConvDgradAotNativeNchw, NhwcAndMixedLayoutGraphsAreRefused)
{
    const auto kernel = nativeKernel(KCYX, "test_gfx950_conv_dgrad_native_refuse.kpack");
    for(const auto& layouts : std::vector<std::array<bool, 3>>{
            {false, false, false}, {true, true, false}, {false, true, true}, {true, false, true}})
    {
        const auto fixture = fixtureOf(denseShape(), layouts);
        const auto bound = matchesGraph(GFX950_CONV_DGRAD_AOT, fixture.context());
        ASSERT_TRUE(bound) << layouts[0] << layouts[1] << layouts[2];
        EXPECT_FALSE(matchesKernel(GFX950_CONV_DGRAD_AOT, fixture.context(), kernel, *bound))
            << layouts[0] << layouts[1] << layouts[2];
        EXPECT_LT(scoreKernel(GFX950_CONV_DGRAD_AOT, fixture.context(), kernel, *bound), 0.0);
        EXPECT_EQ(dispatchHandler(GFX950_CONV_DGRAD_AOT)
                      .workspaceBytes(fixture.context(), *bound, kernel),
                  0U);
    }
}

// A label built for another architecture is refused although every other field agrees, and
// gfx942's engine (which shares the decoder) refuses a gfx950 native label but admits its
// own gfx942 one.
TEST(TestGfx950ConvDgradAotNativeNchw, RefusesALabelOfAnotherArchitecture)
{
    const std::string archive = "test_gfx950_conv_dgrad_native_arch.kpack";
    const auto fixture = fixtureOf(denseShape());
    ASSERT_TRUE(
        matchesKernel(GFX950_CONV_DGRAD_AOT, fixture.context(), nativeKernel(KCYX, archive)));
    auto gfx942Label = KCYX;
    gfx942Label.replace(gfx942Label.find("gfx950"), 6, "gfx942");
    EXPECT_FALSE(matchesKernel(
        GFX950_CONV_DGRAD_AOT, fixture.context(), nativeKernel(gfx942Label, archive)));

    const auto gfx942 = fixtureOf(denseShape(), {true, true, true}, "gfx942");
    EXPECT_FALSE(
        matchesKernel(GFX942_CONV_DGRAD_AOT, gfx942.context(), nativeKernel(KCYX, archive)));
    EXPECT_TRUE(
        matchesKernel(GFX942_CONV_DGRAD_AOT, gfx942.context(), nativeKernel(gfx942Label, archive)));
}

// The single-launch handler's workspace: none for a kernel reading the graph's KCYX filter;
// the CYXK repack (2 * C * KH * KW * K bytes) for one that repacks; for a c_mask repack the
// copy padded along K to 8, then the unpadded transpose at the next 256-byte boundary.
// A kernel the engine would refuse in prepare (no transposes in its archive yet, or a
// problem its plan declines) needs none.
TEST(TestGfx950ConvDgradAotNativeNchw, WorkspaceIsTheFilterStaging)
{
    const std::string archive = "test_gfx950_conv_dgrad_native_workspace.kpack";
    const auto& handler = dispatchHandler(GFX950_CONV_DGRAD_AOT);
    const auto kcyx = nativeKernel(KCYX, archive);
    const auto cyxk = nativeKernel(CYXK, archive);
    const auto cMask = nativeKernel(CYXK_C_MASK, archive);

    const auto dense = fixtureOf(denseShape());
    const auto denseBound = matchesGraph(GFX950_CONV_DGRAD_AOT, dense.context());
    ASSERT_TRUE(denseBound);
    ASSERT_TRUE(matchesKernel(GFX950_CONV_DGRAD_AOT, dense.context(), kcyx, *denseBound));
    EXPECT_EQ(handler.workspaceBytes(dense.context(), *denseBound, kcyx), 0U);

    // The repack runs through the engine's transposes: none in the archive, not served.
    EXPECT_FALSE(matchesKernel(GFX950_CONV_DGRAD_AOT, dense.context(), cyxk, *denseBound));
    EXPECT_EQ(handler.workspaceBytes(dense.context(), *denseBound, cyxk), 0U);
    expectContractRefusal(handler, dense, *denseBound, cyxk);
    fileTransposes(archive, 71);
    // W 64 x 64 x 3x3 as CYXK: 73728 bytes.
    ASSERT_TRUE(matchesKernel(GFX950_CONV_DGRAD_AOT, dense.context(), cyxk, *denseBound));
    EXPECT_EQ(handler.workspaceBytes(dense.context(), *denseBound, cyxk), 2U * 64 * 3 * 3 * 64);

    // c_mask: 2 x 32 x 4x64 dX, 3 dY channels, f1x7 p0x3. The kernel's copy, K padded to 8:
    // 2 * 32 * 7 * 8 = 3584 bytes at 0; the transpose (2 * 3 * 32 * 7 = 1344 bytes) at 3584,
    // a multiple of 256.
    DgradShape row;
    row.c = 32;
    row.k = 3;
    row.h = 4;
    row.w = 64;
    row.y = 1;
    row.x = 7;
    row.pH = 0;
    row.pW = 3;
    const auto rowFixture = fixtureOf(row);
    const auto rowBound = matchesGraph(GFX950_CONV_DGRAD_AOT, rowFixture.context());
    ASSERT_TRUE(rowBound);
    ASSERT_TRUE(matchesKernel(GFX950_CONV_DGRAD_AOT, rowFixture.context(), cMask, *rowBound));
    EXPECT_EQ(handler.workspaceBytes(rowFixture.context(), *rowBound, cMask), 3584U + 1344U);

    // c_mask serves only K % 8 != 0: refused on K = 8, so no workspace.
    row.k = 8;
    const auto alignedFixture = fixtureOf(row);
    const auto alignedBound = matchesGraph(GFX950_CONV_DGRAD_AOT, alignedFixture.context());
    ASSERT_TRUE(alignedBound);
    EXPECT_FALSE(
        matchesKernel(GFX950_CONV_DGRAD_AOT, alignedFixture.context(), cMask, *alignedBound));
    EXPECT_EQ(handler.workspaceBytes(alignedFixture.context(), *alignedBound, cMask), 0U);
    expectContractRefusal(handler, alignedFixture, *alignedBound, cMask);
}

// A split-C kernel launches through gfx950_conv_dgrad_aot_nchw_split_c.udd.json's handler
// only, its workspace the fp32 partial sums (4 * split_c * N * C * H * W bytes of dX) and
// then its filter staging at the next 256-byte boundary; the engine's handler reports none
// for it and refuses it in prepare, and the split-C handler does the same for a
// single-launch kernel.
TEST(TestGfx950ConvDgradAotNativeNchw, SplitCKernelsRouteToTheSplitCHandler)
{
    const std::string archive = "test_gfx950_conv_dgrad_native_split_c.kpack";
    fileTransposes(archive, 72);
    const auto& single = dispatchHandler(GFX950_CONV_DGRAD_AOT);
    const auto& split = splitCHandler();
    EXPECT_TRUE(single.launchNames().empty());
    EXPECT_EQ(split.launchNames(), SPLIT_C_LAUNCHES);

    // KCYX split_c=4 on 1 x 64 x 16x16 dX, 128 dY channels: 4 * 4 * 64 * 16 * 16.
    const auto kcyxSplit = nativeKernel(KCYX_SPLIT_C, archive, SPLIT_C_LAUNCHES);
    const auto kcyxFixture = fixtureOf(splitShape(64, 128));
    const auto kcyxBound = matchesGraph(GFX950_CONV_DGRAD_AOT, kcyxFixture.context());
    ASSERT_TRUE(kcyxBound);
    ASSERT_TRUE(matchesKernel(GFX950_CONV_DGRAD_AOT, kcyxFixture.context(), kcyxSplit, *kcyxBound));
    EXPECT_EQ(split.workspaceBytes(kcyxFixture.context(), *kcyxBound, kcyxSplit),
              4U * 4 * 64 * 16 * 16);
    EXPECT_EQ(single.workspaceBytes(kcyxFixture.context(), *kcyxBound, kcyxSplit), 0U);
    expectContractRefusal(single, kcyxFixture, *kcyxBound, kcyxSplit);
    expectReachesCodeLoading(split, kcyxFixture, *kcyxBound, kcyxSplit);

    // CYXK split_c=2 on 1 x 64 x 16x16 dX, 64 dY channels: partial sums 4 * 2 * 64 * 16 * 16
    // = 131072 bytes, then the repacked W (2 * 64 * 9 * 64 = 73728 bytes) at 131072.
    const auto cyxkSplit = nativeKernel(CYXK_SPLIT_C, archive, SPLIT_C_LAUNCHES);
    const auto cyxkFixture = fixtureOf(splitShape(64, 64));
    const auto cyxkBound = matchesGraph(GFX950_CONV_DGRAD_AOT, cyxkFixture.context());
    ASSERT_TRUE(cyxkBound);
    ASSERT_TRUE(matchesKernel(GFX950_CONV_DGRAD_AOT, cyxkFixture.context(), cyxkSplit, *cyxkBound));
    EXPECT_EQ(split.workspaceBytes(cyxkFixture.context(), *cyxkBound, cyxkSplit), 131072U + 73728U);
    EXPECT_EQ(single.workspaceBytes(cyxkFixture.context(), *cyxkBound, cyxkSplit), 0U);

    // A single-launch kernel: the engine's handler's, never the split-C one's.
    const auto cyxk = nativeKernel(CYXK, archive);
    const auto dense = fixtureOf(denseShape());
    const auto denseBound = matchesGraph(GFX950_CONV_DGRAD_AOT, dense.context());
    ASSERT_TRUE(denseBound);
    ASSERT_TRUE(matchesKernel(GFX950_CONV_DGRAD_AOT, dense.context(), cyxk, *denseBound));
    EXPECT_EQ(single.workspaceBytes(dense.context(), *denseBound, cyxk), 73728U);
    EXPECT_EQ(split.workspaceBytes(dense.context(), *denseBound, cyxk), 0U);
    expectContractRefusal(split, dense, *denseBound, cyxk);
    expectReachesCodeLoading(single, dense, *denseBound, cyxk);
}

// The plan's launches must be the ones the kernel packages: a split-C plan of a kernel
// shipped as one launch, or a single-launch plan of one shipped as conv + reduce, is
// declined at match, and neither handler reports a workspace for it.
TEST(TestGfx950ConvDgradAotNativeNchw, DeclinesAPlanWhoseLaunchesTheKernelDoesNotPackage)
{
    const std::string archive = "test_gfx950_conv_dgrad_native_launches.kpack";
    const auto& single = dispatchHandler(GFX950_CONV_DGRAD_AOT);
    const auto& split = splitCHandler();

    const auto splitFixture = fixtureOf(splitShape(64, 128));
    const auto splitBound = matchesGraph(GFX950_CONV_DGRAD_AOT, splitFixture.context());
    ASSERT_TRUE(splitBound);
    ASSERT_TRUE(matchesKernel(GFX950_CONV_DGRAD_AOT,
                              splitFixture.context(),
                              nativeKernel(KCYX_SPLIT_C, archive, SPLIT_C_LAUNCHES),
                              *splitBound));
    for(const auto& launches :
        std::vector<std::set<std::string>>{{}, {"conv"}, {"conv", "reduce", "extra"}})
    {
        const auto kernel = nativeKernel(KCYX_SPLIT_C, archive, launches);
        EXPECT_FALSE(
            matchesKernel(GFX950_CONV_DGRAD_AOT, splitFixture.context(), kernel, *splitBound))
            << launches.size();
        EXPECT_EQ(single.workspaceBytes(splitFixture.context(), *splitBound, kernel), 0U);
        EXPECT_EQ(split.workspaceBytes(splitFixture.context(), *splitBound, kernel), 0U);
    }

    const auto dense = fixtureOf(denseShape());
    const auto denseBound = matchesGraph(GFX950_CONV_DGRAD_AOT, dense.context());
    ASSERT_TRUE(denseBound);
    const auto packagedAsSplit = nativeKernel(KCYX, archive, SPLIT_C_LAUNCHES);
    EXPECT_FALSE(
        matchesKernel(GFX950_CONV_DGRAD_AOT, dense.context(), packagedAsSplit, *denseBound));
    EXPECT_EQ(split.workspaceBytes(dense.context(), *denseBound, packagedAsSplit), 0U);
    expectContractRefusal(split, dense, *denseBound, packagedAsSplit);
}

/// The flat forward kernel behind the dpw: recipe (a 1x1 stride-1 problem over dY).
const std::string DPW = "dpw:fwd-direct_nchw_fwd-fp16-2d-f1x1-p0x0-s1x1-d1x1-c0k0-atom=32x32x16-"
                        "ck=32-lds_pad=8-stage_group=4-tile_i=1-tile_j=128-tile_k=256-waves_m=4-"
                        "waves_n=1-wave64-gfx950-llvm24";
const std::set<std::string> DPW_LAUNCHES{"conv", "scatter"};
constexpr const char* DPW_DISPATCH = "hipkernel.gfx950_conv_dgrad_aot.nchw_dpw_dispatch";

/// 2 x 64 x 32x32 dX, 64 dY channels, 1x1 s2 p0 (dY 16x16): the dpw: kernel's problem.
DgradShape dpwShape()
{
    DgradShape shape;
    shape.c = shape.k = 64;
    shape.h = shape.w = 32;
    shape.y = shape.x = 1;
    shape.sH = shape.sW = 2;
    shape.pH = shape.pW = 0;
    return shape;
}

// The dpw: pack's dispatch resolves under its symbol with its own launches (conv, scatter);
// neither the engine's single-launch handler nor the split-C one takes a dpw: kernel, and
// its workspace is the conv's dXs image (N * C * Ho * Wo elements, Ho = Wo = 16 here) and
// then the repacked filter (K * C elements) at the next offset.
TEST(TestGfx950ConvDgradAotNativeNchw, DpwKernelsRouteToTheirOwnHandler)
{
    const std::string archive = "test_gfx950_conv_dgrad_native_dpw.kpack";
    fileTransposes(archive, 72);
    const auto& single = dispatchHandler(GFX950_CONV_DGRAD_AOT);
    const auto& split = splitCHandler();
    const auto* dpw = DispatchRegistry<Handle>::tryResolve(DPW_DISPATCH);
    ASSERT_NE(dpw, nullptr) << DPW_DISPATCH << " is not registered";
    EXPECT_EQ(dpw->launchNames(), DPW_LAUNCHES);

    const auto kernel = nativeKernel(DPW, archive, DPW_LAUNCHES);
    const auto fixture = fixtureOf(dpwShape());
    const auto bound = matchesGraph(GFX950_CONV_DGRAD_AOT, fixture.context());
    ASSERT_TRUE(bound);
    ASSERT_TRUE(matchesKernel(GFX950_CONV_DGRAD_AOT, fixture.context(), kernel, *bound));
    constexpr size_t DXS_BYTES = size_t{2} * 2 * 64 * 16 * 16;
    constexpr size_t FILTER_BYTES = size_t{2} * 64 * 64;
    EXPECT_EQ(dpw->workspaceBytes(fixture.context(), *bound, kernel), DXS_BYTES + FILTER_BYTES);
    EXPECT_EQ(single.workspaceBytes(fixture.context(), *bound, kernel), 0U);
    EXPECT_EQ(split.workspaceBytes(fixture.context(), *bound, kernel), 0U);
    expectContractRefusal(single, fixture, *bound, kernel);
    expectContractRefusal(split, fixture, *bound, kernel);
    expectReachesCodeLoading(*dpw, fixture, *bound, kernel);
}

/// A label-carried implicit-GEMM dgrad instance of gfx950's catalog (a patch one with
/// @p patch) whose label carries @p tags (e.g. "-onchw4", an NCHW-output twin), in pack
/// @p pack with its code in @p archive.
KernelDefinition labelKernel(const std::string& tags,
                             const std::string& archive,
                             uint8_t pack,
                             bool patch = false)
{
    const auto& entry = variantEntry(dgrad::GFX950, "none", [](const catalog::Entry& e) {
        return e.integer("vector_size_a") == 8 && e.integer("vector_size_b") == 8
               && e.integer("vector_size_c") == 8 && e.text("pipeline") == "mem"
               && e.integer("dy_halo") == 0 && e.integer("patch") == 0
               && e.integer("tap_outer_k") == 0 && e.integer("filter_h") == 0;
    });
    auto kernel = kernelOf(entry, pack, "gfx950_conv_dgrad_aot_label" + tags + "_");
    kernel.source.library = archive;
    kernel.metadata["instance_id"] = "dgrad-implicit_gemm-test" + tags + "-label";
    kernel.metadata["block_q"] = int64_t{3};
    if(patch)
    {
        kernel.metadata["patch"] = int64_t{1};
    }
    return kernel;
}

/// The workspace @p kernel's handler reports on @p fixture, 0 when the graph is not bound.
size_t labelWorkspace(const GraphFixture& fixture, const KernelDefinition& kernel)
{
    const auto bound = matchesGraph(GFX950_CONV_DGRAD_AOT, fixture.context());
    return bound ? dispatchHandler(GFX950_CONV_DGRAD_AOT)
                       .workspaceBytes(fixture.context(), *bound, kernel)
                 : 0U;
}

// An NCHW-output twin (onchw<v>) serves an NCHW dX at stride 1 whose Hi*Wi its store width
// divides, and writes that dX in place: the engine stages dY and W only. It is refused on
// an NHWC dX, at stride 2 (GEMM-M is then no (n, hi, wi)) and where the width does not
// divide Hi*Wi; its base serves all of them. On an NCHW dX the fallback score ranks the
// twin just above its base.
TEST(TestGfx950ConvDgradAotNativeNchw, AnOnchwTwinWritesAChannelsFirstDxInPlace)
{
    const std::string archive = "test_gfx950_conv_dgrad_onchw.kpack";
    std::vector<KernelDefinition> kernels{labelKernel("", archive, 73),
                                          labelKernel("-onchw4", archive, 73),
                                          labelKernel("-onchw1", archive, 73)};
    prepareKernels(kernels, GFX950_CONV_DGRAD_AOT.kernelMatcher);
    fileTransposes(archive, 73);
    const auto& base = kernels[0];
    const auto& twin = kernels[1];
    const auto& twin1 = kernels[2];

    // 1 x 64 x 16x16 dX, 64 dY channels, f3x3 s1 p1: dX 32768 bytes.
    const auto shape = splitShape(64, 64);
    constexpr size_t DX_BYTES = size_t{2} * 64 * 16 * 16;
    const auto nchw = fixtureOf(shape);
    const auto bound = matchesGraph(GFX950_CONV_DGRAD_AOT, nchw.context());
    ASSERT_TRUE(bound);
    ASSERT_TRUE(matchesKernel(GFX950_CONV_DGRAD_AOT, nchw.context(), base, *bound));
    ASSERT_TRUE(matchesKernel(GFX950_CONV_DGRAD_AOT, nchw.context(), twin, *bound));
    EXPECT_EQ(labelWorkspace(nchw, base) - labelWorkspace(nchw, twin), DX_BYTES);
    const auto baseScore = scoreKernel(GFX950_CONV_DGRAD_AOT, nchw.context(), base, *bound);
    const auto twinScore = scoreKernel(GFX950_CONV_DGRAD_AOT, nchw.context(), twin, *bound);
    EXPECT_GT(twinScore, baseScore);
    EXPECT_GT(twinScore, scoreKernel(GFX950_CONV_DGRAD_AOT, nchw.context(), twin1, *bound));
    EXPECT_LT(twinScore - baseScore, 1e-3 / 24.0);

    // An NHWC dX (dY and W NCHW): the twin would store NCHW data into it.
    const auto nhwcDx = fixtureOf(shape, {true, true, false});
    EXPECT_TRUE(matchesKernel(GFX950_CONV_DGRAD_AOT, nhwcDx.context(), base));
    EXPECT_FALSE(matchesKernel(GFX950_CONV_DGRAD_AOT, nhwcDx.context(), twin));
    EXPECT_EQ(labelWorkspace(nhwcDx, twin), 0U);

    // Stride 2: no patch kernel, so its GEMM-M is no run of dX pixels.
    const auto strided = fixtureOf(denseShape());
    EXPECT_TRUE(matchesKernel(GFX950_CONV_DGRAD_AOT, strided.context(), base));
    EXPECT_FALSE(matchesKernel(GFX950_CONV_DGRAD_AOT, strided.context(), twin));

    // Hi*Wi 15*15: a 4-wide store would cross an image; a 1-wide one serves.
    auto oddShape = shape;
    oddShape.h = oddShape.w = 15;
    const auto odd = fixtureOf(oddShape);
    EXPECT_TRUE(matchesKernel(GFX950_CONV_DGRAD_AOT, odd.context(), base));
    EXPECT_FALSE(matchesKernel(GFX950_CONV_DGRAD_AOT, odd.context(), twin));
    EXPECT_TRUE(matchesKernel(GFX950_CONV_DGRAD_AOT, odd.context(), twin1));
}

/// 2 x 64 x 32x32 dX, 64 dY channels, f2x2 s2 p0: a patch embedding (dY 16x16).
DgradShape patchShape()
{
    DgradShape shape;
    shape.c = shape.k = 64;
    shape.h = shape.w = 32;
    shape.y = shape.x = 2;
    shape.sH = shape.sW = 2;
    shape.pH = shape.pW = 0;
    return shape;
}

// A patch twin (onchw<X>) stores whole patches of dX rows NCHW and reads the graph's KCYX
// filter as it is (its GEMM columns are (c, y, x)): the engine stages dY only. It is refused
// where the patches leave dX rows unwritten (Ho * stride != Hi) and on an NHWC filter.
TEST(TestGfx950ConvDgradAotNativeNchw, APatchTwinReadsTheFilterAndWritesDxInPlace)
{
    const std::string archive = "test_gfx950_conv_dgrad_onchw_patch.kpack";
    std::vector<KernelDefinition> kernels{labelKernel("", archive, 74, true),
                                          labelKernel("-onchw2", archive, 74, true),
                                          labelKernel("-onchw4", archive, 74, true)};
    prepareKernels(kernels, GFX950_CONV_DGRAD_AOT.kernelMatcher);
    fileTransposes(archive, 74);
    const auto& base = kernels[0];
    const auto& twin = kernels[1];

    // dY 2 x 64 x 16x16 (65536 bytes), W 64 x 64 x 2x2 (32768), dX 2 x 64 x 32x32 (262144).
    constexpr size_t W_BYTES = size_t{2} * 64 * 64 * 2 * 2;
    constexpr size_t DX_BYTES = size_t{2} * 2 * 64 * 32 * 32;
    const auto nchw = fixtureOf(patchShape());
    ASSERT_TRUE(matchesKernel(GFX950_CONV_DGRAD_AOT, nchw.context(), base));
    ASSERT_TRUE(matchesKernel(GFX950_CONV_DGRAD_AOT, nchw.context(), twin));
    EXPECT_EQ(labelWorkspace(nchw, base) - labelWorkspace(nchw, twin), W_BYTES + DX_BYTES);
    // The store width is the filter width.
    EXPECT_FALSE(matchesKernel(GFX950_CONV_DGRAD_AOT, nchw.context(), kernels[2]));

    // The filter held NHWC (KYXC): the twin reads KCYX.
    const auto nhwcW = fixtureOf(patchShape(), {true, false, true});
    EXPECT_TRUE(matchesKernel(GFX950_CONV_DGRAD_AOT, nhwcW.context(), base));
    EXPECT_FALSE(matchesKernel(GFX950_CONV_DGRAD_AOT, nhwcW.context(), twin));

    // Hi 33: dY 16 rows of 2-row patches leave dX row 32 unwritten.
    auto tall = patchShape();
    tall.h = 33;
    EXPECT_FALSE(matchesKernel(GFX950_CONV_DGRAD_AOT, fixtureOf(tall).context(), twin));
}

// A label whose onchw token does not parse (conv_nchw::labelOutNchw -1) is refused on every
// graph and ranked as a refusal, NCHW dX or not.
TEST(TestGfx950ConvDgradAotNativeNchw, AMalformedOnchwTokenIsRefused)
{
    const std::string archive = "test_gfx950_conv_dgrad_onchw_malformed.kpack";
    std::vector<KernelDefinition> kernels{labelKernel("", archive, 75),
                                          labelKernel("-onchw3", archive, 75),
                                          labelKernel("-onchw16", archive, 75),
                                          labelKernel("-onchwx", archive, 75)};
    prepareKernels(kernels, GFX950_CONV_DGRAD_AOT.kernelMatcher);
    fileTransposes(archive, 75);
    for(const auto& layouts : {std::array<bool, 3>{false, false, false}, {true, true, true}})
    {
        const auto fixture = fixtureOf(splitShape(64, 64), layouts);
        const auto bound = matchesGraph(GFX950_CONV_DGRAD_AOT, fixture.context());
        ASSERT_TRUE(bound);
        EXPECT_TRUE(matchesKernel(GFX950_CONV_DGRAD_AOT, fixture.context(), kernels[0], *bound));
        for(size_t i = 1; i < kernels.size(); ++i)
        {
            EXPECT_FALSE(
                matchesKernel(GFX950_CONV_DGRAD_AOT, fixture.context(), kernels[i], *bound))
                << kernels[i].name << " NCHW " << layouts[0];
            EXPECT_DOUBLE_EQ(
                scoreKernel(GFX950_CONV_DGRAD_AOT, fixture.context(), kernels[i], *bound), -1.0)
                << kernels[i].name;
        }
    }
}

#ifdef HIPKERNELPROVIDER_PRODUCT_DESCRIPTOR_RELDIR
namespace shipped = hip_kernel_provider::kernel_ingestor_engine::conv_aot_shipped_catalog;

// The shipped bundle routes each native-NCHW kernel to the handler that launches it: one
// whose label splits C packages "conv" and "reduce" and sits in a pack of
// gfx950_conv_dgrad_aot_nchw_split_c.udd.json (the split-C handler); every other one is a single launch in a pack of
// the engine's own dispatch.
TEST(TestGfx950ConvDgradAotNativeNchw, ShippedNativeKernelsParseAndNameTheirDispatch)
{
    const auto& bundle = shipped::shippedCatalog(
        "gfx950", GFX950_CONV_DGRAD_AOT.engineName, "gfx950_conv_dgrad_aot");
    if(bundle.manager == nullptr)
    {
        GTEST_SKIP() << shipped::notStaged("gfx950", GFX950_CONV_DGRAD_AOT.engineName);
    }
    expectShippedNativeKernelsParseAndRoute(
        bundle,
        "gfx950",
        GFX950_CONV_DGRAD_AOT.dispatch,
        SPLIT_C_DISPATCH,
        {{"dpw:",
          std::set<std::string>{"conv", "scatter"},
          "hipkernel.gfx950_conv_dgrad_aot.nchw_dpw_dispatch"}},
        [](const std::string& label) { return conv_nchw_native::parseDgradInstance(label); });
}
#endif

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
