// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include <gtest/gtest.h>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>

#include "engines/kernel_ingestor_engine/packs/ConvAot3d.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAot3dFold.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvNchwTranspose.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/ConvDgradMatcherTestSupport.hpp"

namespace
{

namespace aot = hip_kernel_provider::kernel_ingestor_engine::conv_aot;
namespace nchw = hip_kernel_provider::kernel_ingestor_engine::conv_nchw;
using namespace hip_kernel_provider::kernel_ingestor_engine::dgrad_matcher_test;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using aot::Layout;

constexpr PackSymbols GFX950_FWD{"hipkernel:Gfx950ConvFwdAot",
                                 "hipkernel.gfx950_conv_fwd_aot.graph_match",
                                 "",
                                 "hipkernel.gfx950_conv_fwd_aot.kernel_match",
                                 "hipkernel.gfx950_conv_fwd_aot.score",
                                 "hipkernel.gfx950_conv_fwd_aot.dispatch",
                                 "gfx950_conv_fwd.x.uid",
                                 "gfx950_conv_fwd.w.uid",
                                 "gfx950_conv_fwd.y.uid"};
constexpr PackSymbols GFX950_DGRAD{"hipkernel:Gfx950ConvDgradAot",
                                   "hipkernel.gfx950_conv_dgrad_aot.graph_match",
                                   "",
                                   "hipkernel.gfx950_conv_dgrad_aot.kernel_match",
                                   "hipkernel.gfx950_conv_dgrad_aot.score",
                                   "hipkernel.gfx950_conv_dgrad_aot.dispatch",
                                   "gfx950_conv_dgrad.dy.uid",
                                   "gfx950_conv_dgrad.w.uid",
                                   "gfx950_conv_dgrad.dx.uid"};

constexpr PackSymbols GFX942_FWD{"hipkernel:Gfx942ConvFwdAot",
                                 "hipkernel.gfx942_conv_fwd_aot.graph_match",
                                 "",
                                 "hipkernel.gfx942_conv_fwd_aot.kernel_match",
                                 "hipkernel.gfx942_conv_fwd_aot.score",
                                 "hipkernel.gfx942_conv_fwd_aot.dispatch",
                                 "gfx942_conv_fwd.x.uid",
                                 "gfx942_conv_fwd.w.uid",
                                 "gfx942_conv_fwd.y.uid"};
constexpr PackSymbols GFX942_DGRAD{"hipkernel:Gfx942ConvDgradAot",
                                   "hipkernel.gfx942_conv_dgrad_aot.graph_match",
                                   "",
                                   "hipkernel.gfx942_conv_dgrad_aot.kernel_match",
                                   "hipkernel.gfx942_conv_dgrad_aot.score",
                                   "hipkernel.gfx942_conv_dgrad_aot.dispatch",
                                   "gfx942_conv_dgrad.dy.uid",
                                   "gfx942_conv_dgrad.w.uid",
                                   "gfx942_conv_dgrad.dx.uid"};

struct Shape3d
{
    std::array<int64_t, 3> in; ///< D, H, W of X
    std::array<int64_t, 3> taps;
    std::array<int64_t, 3> stride{1, 1, 1};
    std::array<int64_t, 3> pad{0, 0, 0};
    int64_t n = 2;
    int64_t c = 32;
    int64_t k = 64;
    int64_t cpg = 32;
};

TensorSpec packed3d(const std::vector<int64_t>& d, bool channelsLast)
{
    TensorSpec spec{d, std::vector<int64_t>(5)};
    const std::array<size_t, 5> order = channelsLast ? std::array<size_t, 5>{1, 4, 3, 2, 0}
                                                     : std::array<size_t, 5>{4, 3, 2, 1, 0};
    int64_t stride = 1;
    for(const auto axis : order)
    {
        spec.strides[axis] = stride;
        stride *= d[axis];
    }
    return spec;
}

/// The conv of @p s, forward or backward-data: Y (dY) uid 1, W uid 2, X (dX) uid 3.
GraphSpec spec3d(const Shape3d& s, bool forward, bool channelsLast)
{
    std::array<int64_t, 3> out{};
    for(size_t i = 0; i < out.size(); ++i)
    {
        out[i] = outputExtent(s.in[i], s.taps[i], s.stride[i], s.pad[i], 1);
    }
    GraphSpec spec;
    spec.tensors[0] = packed3d({s.n, s.k, out[0], out[1], out[2]}, channelsLast);
    spec.tensors[1] = packed3d({s.k, s.cpg, s.taps[0], s.taps[1], s.taps[2]}, channelsLast);
    spec.tensors[2] = packed3d({s.n, s.c, s.in[0], s.in[1], s.in[2]}, channelsLast);
    spec.stride.assign(s.stride.begin(), s.stride.end());
    spec.prePadding.assign(s.pad.begin(), s.pad.end());
    spec.postPadding = spec.prePadding;
    spec.dilation = {1, 1, 1};
    spec.forwardNode = forward;
    return spec;
}

/// The problem token the gfx950 forward or dgrad engine binds for @p spec; empty when it
/// refuses the graph.
std::vector<int64_t> tokenOf(const GraphSpec& spec)
{
    const GraphFixture fixture(buildGraph(spec), gfx950Properties());
    const auto bound
        = matchesGraph(spec.forwardNode ? GFX950_FWD : GFX950_DGRAD, fixture.context());
    if(!bound)
    {
        return {};
    }
    const auto it
        = bound->find(spec.forwardNode ? "_gfx950_conv_fwd.problem" : "_gfx950_conv_dgrad.problem");
    return it == bound->end() ? std::vector<int64_t>{} : std::get<std::vector<int64_t>>(it->second);
}

/// The 2-D problem's fields of a token: N, C, K, Hi, Wi, Y, X, sH, sW, pH, pW, dH, dW, G.
std::vector<int64_t> problemOf(const std::vector<int64_t>& token)
{
    return token.size() < 21 ? std::vector<int64_t>{}
                             : std::vector<int64_t>(token.begin() + 3, token.begin() + 17);
}

// A filter along the depth only is the 2-D conv on H = D, W = H * W: the same bytes, so the
// token is a 2-D graph's.
TEST(TestConvAot3dFold, ADepthOnlyFilterIsAViewOfTheSameBytes)
{
    const Shape3d shape{{8, 14, 7}, {3, 1, 1}, {2, 1, 1}, {1, 0, 0}};
    for(const bool forward : {true, false})
    {
        for(const bool channelsLast : {true, false})
        {
            const auto token = tokenOf(spec3d(shape, forward, channelsLast));
            EXPECT_EQ(problemOf(token),
                      (std::vector<int64_t>{2, 32, 64, 8, 98, 3, 1, 2, 1, 1, 0, 1, 1, 1}));
            EXPECT_EQ(token.size(), 21U);
        }
    }
}

// A filter within the image runs each plane as an image; the token carries the planes, which
// an NCHW operand keeps contiguous per channel.
TEST(TestConvAot3dFold, AnImageOnlyFilterRunsEachPlaneAsAnImage)
{
    const Shape3d shape{{4, 14, 14}, {1, 3, 3}, {1, 2, 2}, {0, 1, 1}};
    for(const bool forward : {true, false})
    {
        const auto token = tokenOf(spec3d(shape, forward, false));
        EXPECT_EQ(problemOf(token),
                  (std::vector<int64_t>{8, 32, 64, 14, 14, 3, 3, 2, 2, 1, 1, 1, 1, 1}));
        ASSERT_EQ(token.size(), 21 + aot::DEPTH_FOLD_VALUES);
        const auto fold = aot::depthFoldOf(token, 21);
        EXPECT_EQ(fold.planes, 4);
        EXPECT_FALSE(fold.samples);
        EXPECT_FALSE(fold.addressable());
    }
}

// A strided 1x1x1 filter reads X's samples only: the pointwise problem on them, for an
// NCDHW X.
TEST(TestConvAot3dFold, AStridedPointwiseConvRunsOnItsSamples)
{
    const Shape3d shape{{7, 14, 9}, {1, 1, 1}, {2, 2, 2}};
    for(const bool forward : {true, false})
    {
        const auto token = tokenOf(spec3d(shape, forward, false));
        EXPECT_EQ(problemOf(token),
                  (std::vector<int64_t>{2, 32, 64, 4, 35, 1, 1, 1, 1, 0, 0, 1, 1, 1}));
        const auto fold = aot::depthFoldOf(token, 21);
        EXPECT_EQ(fold.planes, 1);
        ASSERT_TRUE(fold.samples);
        EXPECT_EQ(nchw::resampleValues(*fold.samples),
                  (std::array<int32_t, 11>{2, 32, 7, 14, 9, 2, 2, 2, 4, 7, 5}));
        EXPECT_TRUE(tokenOf(spec3d(shape, forward, true)).empty());
    }
}

// A fp16 NCDHW video stem runs its output planes as images of the C * Z planes each one reads;
// more channels, a depth stride or channels-last operands make it a true 3-D problem.
TEST(TestConvAot3dFold, AVideoStemStacksItsDepthTapsAsChannels)
{
    const Shape3d stem{{8, 56, 56}, {3, 7, 7}, {1, 2, 2}, {1, 3, 3}, 2, 3, 64, 3};
    for(const bool forward : {true, false})
    {
        const auto token = tokenOf(spec3d(stem, forward, false));
        EXPECT_EQ(problemOf(token),
                  (std::vector<int64_t>{16, 9, 64, 56, 56, 7, 7, 2, 2, 3, 3, 1, 1, 1}));
        const auto fold = aot::depthFoldOf(token, 21);
        EXPECT_EQ((std::array{fold.planes, fold.taps, fold.lead}),
                  (std::array<int64_t, 3>{8, 3, 1}));
        EXPECT_FALSE(fold.samples);
        EXPECT_FALSE(fold.addressable());
        EXPECT_TRUE(tokenOf(spec3d(stem, forward, true)).empty());
        auto wide = stem;
        wide.c = wide.cpg = 8;
        EXPECT_TRUE(tokenOf(spec3d(wide, forward, false)).empty());
        auto strided = stem;
        strided.stride[0] = 2;
        EXPECT_TRUE(tokenOf(spec3d(strided, forward, false)).empty());
    }
}

// The stacked images of a stem live in the workspace: X's planes gathered, dX's images summed,
// the graph's tensor keeping its own size.
TEST(TestConvAot3dFold, AStemsImagesAreGatheredFromAndSummedIntoTheVolume)
{
    aot::DepthFold fold;
    fold.planes = 6;
    fold.taps = 3;
    nchw::Staging staging;
    aot::stageImageCopy(staging, fold, Layout::NCHW, 0, true, 12, 9, 16);
    aot::stageImageCopy(staging, fold, Layout::NCHW, 2, false, 12, 9, 16);
    ASSERT_EQ(staging.operands.size(), 2U);
    const auto values = [](const nchw::resample::PlaneArgs& a) {
        return std::array{
            a.batch, a.rows, a.cols, a.run, a.dstRows, a.srcCols, a.taps, a.lead, a.sum};
    };
    EXPECT_EQ(values(*staging.operands[0].planes), (std::array{2, 9, 6, 16, 9, 8, 3, 0, 0}));
    EXPECT_EQ(values(*staging.operands[1].planes), (std::array{2, 6, 3, 16, 8, 9, 3, 0, 1}));
    EXPECT_EQ(staging.operands[0].bytes, 2 * 12 * 9 * 16);
    EXPECT_EQ(staging.operands[1].bytes, 4 * 12 * 9 * 16);
    EXPECT_EQ(nchw::graphBytes(staging, {1, 7, 1}),
              (std::array<int64_t, 3>{2 * 2 * 3 * 8 * 16, 7, 2 * 2 * 3 * 8 * 16}));
}

// Everything else is a true 3-D problem, which no pack serves: a filter on all axes, one with
// a depth stride or padding beside image taps, and grouped convs; and a graph whose operands
// are not packed or whose Y has other extents is no match at all.
TEST(TestConvAot3dFold, RefusesTrueThreeDimensionalAndMalformedGraphs)
{
    const std::vector<Shape3d> shapes{
        {{4, 14, 14}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}},
        {{4, 14, 14}, {1, 3, 3}, {2, 1, 1}, {0, 1, 1}},
        {{4, 14, 14}, {1, 3, 3}, {1, 1, 1}, {1, 1, 1}},
        {{4, 14, 14}, {3, 1, 1}, {1, 2, 2}, {1, 0, 0}},
        {{4, 14, 14}, {3, 1, 1}, {1, 1, 1}, {1, 0, 0}, 2, 32, 64, 16}};
    for(const auto& shape : shapes)
    {
        for(const bool forward : {true, false})
        {
            EXPECT_TRUE(tokenOf(spec3d(shape, forward, false)).empty());
        }
    }
    const Shape3d good{{8, 14, 7}, {3, 1, 1}, {1, 1, 1}, {1, 0, 0}};
    auto padded = spec3d(good, true, false);
    padded.postPadding = {0, 0, 0};
    EXPECT_TRUE(tokenOf(padded).empty());
    auto wrongOutput = spec3d(good, true, false);
    wrongOutput.tensors[0] = packed3d({2, 64, 7, 14, 7}, false);
    EXPECT_TRUE(tokenOf(wrongOutput).empty());
    auto loose = spec3d(good, true, false);
    loose.tensors[2].strides[0] += 16;
    EXPECT_TRUE(tokenOf(loose).empty());
}

// The gfx942 engines bind what a 3-D pack covers for that pack alone, and plan the 2-D problem
// of the other foldable graphs.
TEST(TestConvAot3dFold, Gfx942EnginesFoldOnlyWhatNoPackCovers)
{
    const Shape3d served{{8, 14, 14}, {1, 3, 3}, {1, 1, 1}, {0, 1, 1}};
    const Shape3d stem{{8, 14, 14}, {1, 7, 7}, {1, 2, 2}, {0, 3, 3}};
    for(const bool forward : {true, false})
    {
        const auto& symbols = forward ? GFX942_FWD : GFX942_DGRAD;
        const auto bind = [&](const Shape3d& shape) {
            const GraphFixture fixture(buildGraph(spec3d(shape, forward, false)),
                                       gfx950Properties("gfx942"));
            return matchesGraph(symbols, fixture.context());
        };
        const auto bound = bind(served);
        ASSERT_TRUE(bound);
        const std::string problem
            = forward ? "_gfx942_conv_fwd.problem" : "_gfx942_conv_dgrad.problem";
        EXPECT_EQ(bound->count(problem), 0U);
        const auto match = aot::match3dFromBound(*bound);
        ASSERT_TRUE(match);
        EXPECT_TRUE(match->packsOnly);
        EXPECT_EQ(match->computeUnits, 304);
        const auto folded = bind(stem);
        ASSERT_TRUE(folded);
        EXPECT_EQ(folded->count(problem), 1U);
        EXPECT_FALSE(aot::match3dFromBound(*folded));
    }
}

// A forward kernel with depth taps serves the stem of those taps on the graph's own bytes: one
// that keeps the depth, in 3-D only. A volume kernel without them serves no stacked images.
TEST(TestConvAot3dFold, DepthTapKernelsServeTheStemsThatKeepTheDepth)
{
    const std::string head
        = "fwd-direct_nchw_fwd-fp16-2d-f7x7-p3x3-s2x2-d1x1-c0k0-atom=32x32x8-c_mask=true-ck=8-";
    const std::string tail = "lds_pad=0-stage_group=4-tile_i=8-tile_j=32-tile_k=32-volume=true-"
                             "w_kcyx=true-waves_m=1-waves_n=4-wave64-gfx942-llvm24";
    KernelDefinition taps;
    taps.source.kind = KernelSourceKind::KPACK;
    taps.source.library = "test_conv_depth_taps.kpack";
    taps.metadata["dtype"] = std::string("fp16");
    taps.metadata["wave_size"] = int64_t{64};
    taps.metadata["layout"] = std::string("NCHW");
    taps.metadata["kernel_family"] = int64_t{2};
    taps.metadata["direct_variant"] = std::string("none");
    taps.metadata["instance_id"] = head + "depth_taps=3-" + tail;
    auto planes = taps;
    taps.kernelId[0] = 0x73;
    planes.kernelId[0] = 0x74;
    planes.metadata["instance_id"] = head + tail;
    const auto serves = [](const GraphSpec& spec, const KernelDefinition& kernel) {
        const GraphFixture fixture(buildGraph(spec), gfx950Properties("gfx942"));
        return matchesKernel(GFX942_FWD, fixture.context(), kernel);
    };
    const Shape3d stem{{8, 56, 56}, {3, 7, 7}, {1, 2, 2}, {1, 3, 3}, 2, 3, 64, 3};
    EXPECT_TRUE(serves(spec3d(stem, true, false), taps));
    EXPECT_FALSE(serves(spec3d(stem, true, false), planes));
    auto shrinking = stem;
    shrinking.pad[0] = 0;
    EXPECT_FALSE(serves(spec3d(shrinking, true, false), taps));
    auto image = stem;
    image.taps[0] = 1;
    image.pad[0] = 0;
    EXPECT_FALSE(serves(spec3d(image, true, false), taps));
    EXPECT_TRUE(serves(spec3d(image, true, false), planes));
    EXPECT_FALSE(serves(graphSpec({16, 9, 64, 1, 56, 56, 7, 7, 2, 2, 3, 3}), taps));
}

// The Match3d of a true 3-D graph survives its token.
TEST(TestConvAot3dFold, AMatchReadsBackFromItsToken)
{
    const aot::Match3d match{
        aot::Direction::WGRAD,
        hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16,
        {3, 2, 1},
        {Layout::NHWC, Layout::NCHW, Layout::NHWC},
        {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22},
        304,
        true};
    const auto read = aot::match3dFromBound(aot::bindConv3d(match, {"x", "w", "y"}));
    ASSERT_TRUE(read);
    EXPECT_EQ(aot::match3dTokenValues(*read), aot::match3dTokenValues(match));
    EXPECT_EQ(read->problem.wo, 22);
    EXPECT_EQ(read->computeUnits, 304);
    EXPECT_TRUE(read->packsOnly);
    EXPECT_EQ(aot::match3dFromBound({}), std::nullopt);
}

// The scalar-width dgrad cells divide any channel count: they serve the folded graphs no wider
// cell addresses, and never join the candidates of a 2-D graph.
TEST(TestConvAot3dFold, ScalarWidthCellsServeOnlyOddChannelFolds)
{
    const auto& entry = catalog::firstEntry(
        "fp16",
        [](const catalog::Entry& e) { return e.integer("vector_size_b") == 1; },
        hip_kernel_provider::kernel_ingestor_engine::conv_dgrad_aot::GFX950);
    auto kernel = kernelOf(entry, 0x72, "gfx950_conv_dgrad_aot_");
    Shape3d shape{{4, 56, 56}, {1, 7, 7}, {1, 2, 2}, {0, 3, 3}, 2, 3, 45, 3};
    const auto serves = [&](const GraphSpec& spec) {
        const GraphFixture fixture(buildGraph(spec), gfx950Properties());
        return matchesKernel(GFX950_DGRAD, fixture.context(), kernel);
    };
    EXPECT_FALSE(serves(spec3d(shape, false, true))) << "a width-8 dY load on K = 45";
    kernel.metadata["vector_size_a"] = int64_t{1};
    EXPECT_TRUE(serves(spec3d(shape, false, true)));
    EXPECT_FALSE(serves(graphSpec({8, 3, 45, 1, 56, 56, 7, 7, 2, 2, 3, 3})));
    shape.k = 48;
    EXPECT_FALSE(serves(spec3d(shape, false, true)));
}

// A sampled operand is served only where its engine ships the resample kernel, and never
// joins the merged prep launch or the fused tail.
TEST(TestConvAot3dFold, ASampledOperandKeepsItsOwnLaunch)
{
    KernelDefinition kernel;
    kernel.source.kind = KernelSourceKind::KPACK;
    kernel.source.library = "test_conv_ncdhw_resample.kpack";
    kernel.metadata["direct_variant"] = std::string("nchw_transpose");
    kernel.metadata["pipeline"] = std::string("gather3d");
    kernel.metadata["vector_size_a"] = int64_t{8};
    kernel.metadata["wave_size"] = int64_t{64};
    kernel.kernelId[0] = 0x71;
    const auto archive = nchw::archiveOf(kernel);
    const nchw::resample::Args args{2, 32, 8, 14, 14, 2, 2, 2, 4, 7, 7};
    EXPECT_EQ(nchw::resample::gridBlocks(args), 2 * 1 * 13);
    const auto staging = nchw::stage(
        0,
        {nchw::Operand{Layout::NCHW, true, 2, 32, 196, 25088, false, false, 0, false, args},
         nchw::Operand{Layout::NHWC, true, 64, 32, 1, 4096},
         nchw::Operand{Layout::NHWC, false, 2, 64, 196, 50176}});
    EXPECT_EQ(nchw::stagingVariants("test:Resample", archive, staging), std::nullopt);
    EXPECT_TRUE(nchw::fileTranspose("test:Resample", 64, kernel));
    const auto variants = nchw::stagingVariants("test:Resample", archive, staging);
    ASSERT_TRUE(variants);
    EXPECT_FALSE(nchw::planPrep(staging, *variants, 0, {}));
    const auto merged = nchw::planPrep(staging, *variants, 64, {1, 2});
    ASSERT_TRUE(merged);
    EXPECT_TRUE(merged->transposes.empty());
}

// A native-NCHW kernel's activation on an image-only fold is copied to packed images after the
// kernel's own workspace, the input's C x D block swapped and the output's swapped back.
TEST(TestConvAot3dFold, NativeKernelsGetAVolumesPlanesAsPackedImages)
{
    nchw::Staging staging;
    staging.workspaceBytes = 100;
    aot::DepthFold fold;
    aot::stagePlaneCopy(staging, fold, Layout::NCHW, 0, true, 8, 32, 49);
    EXPECT_TRUE(staging.operands.empty());
    fold.planes = 4;
    aot::stagePlaneCopy(staging, fold, Layout::NHWC, 0, true, 8, 1, 49);
    EXPECT_TRUE(staging.operands.empty());
    aot::stagePlaneCopy(staging, fold, Layout::NCHW, 0, true, 8, 32, 49);
    aot::stagePlaneCopy(staging, fold, Layout::NCHW, 2, false, 8, 64, 16);
    ASSERT_EQ(staging.operands.size(), 2U);
    const auto& input = *staging.operands[0].planes;
    EXPECT_EQ(
        (std::array{input.batch, input.rows, input.cols, input.run, input.dstRows, input.srcCols}),
        (std::array{2, 32, 4, 49, 32, 4}));
    const auto& output = *staging.operands[1].planes;
    EXPECT_EQ(
        (std::array{
            output.batch, output.rows, output.cols, output.run, output.dstRows, output.srcCols}),
        (std::array{2, 4, 64, 16, 4, 64}));
    EXPECT_EQ(staging.operands[0].offset, 256);
    EXPECT_EQ(staging.operands[1].offset, 256 + (2 * 8 * 32 * 49 + 255) / 256 * 256);
    EXPECT_EQ(staging.workspaceBytes, staging.operands[1].offset + 2 * 8 * 64 * 16);
    EXPECT_EQ(nchw::resample::planeGridBlocks(input), (2 * 32 * 4 * 49 + 1023) / 1024);
    EXPECT_EQ(nchw::resample::planeGridBlocks(output), 1);
    EXPECT_EQ(nchw::resample::planeGridBlocks({1 << 20, 1 << 10, 4, 1, 1 << 10, 4}), 0);
}

// A volume kernel addresses the graph's own bytes only when its images are whole planes.
TEST(TestConvAot3dFold, OnlyPlanesAreAddressedInPlace)
{
    aot::DepthFold fold;
    EXPECT_FALSE(fold.planesOnly());
    fold.planes = 4;
    EXPECT_TRUE(fold.planesOnly());
    fold.taps = 3;
    EXPECT_FALSE(fold.planesOnly());
}

// The copies of a problem lifted to more channels than the graph has: an input is zero-padded,
// an output loses the added channels, and the graph's tensors keep their own sizes.
TEST(TestConvAot3dFold, LiftedOperandsKeepTheGraphsSizes)
{
    nchw::Staging native;
    aot::DepthFold fold;
    aot::stagePlaneCopy(native, fold, Layout::NCHW, 0, true, 2, 928, 49, 921);
    nchw::stagePlanes(native, 1, true, {1, 921, 512, 1, 928, 512});
    ASSERT_EQ(native.operands.size(), 2U);
    const auto& images = *native.operands[0].planes;
    EXPECT_EQ((std::array{images.rows, images.cols, images.run, images.dstRows, images.srcCols}),
              (std::array{921, 1, 49, 928, 1}));
    EXPECT_EQ(native.operands[0].bytes, 2 * 2 * 928 * 49);
    const auto& filter = *native.operands[1].planes;
    EXPECT_EQ((std::array{filter.rows, filter.cols, filter.run, filter.dstRows, filter.srcCols}),
              (std::array{921, 512, 1, 928, 512}));
    EXPECT_EQ(nchw::graphBytes(native, {1, 1, 7}),
              (std::array<int64_t, 3>{2 * 2 * 921 * 49, 2 * 921 * 512, 7}));

    EXPECT_EQ(native.operands[1].bytes, 2 * 928 * 512);

    const auto staged = nchw::stage(
        0,
        {nchw::Operand{Layout::NCHW, true, 2, 512, 49, 2 * 2 * 512 * 49},
         nchw::Operand{Layout::NCHW, true, 512, 928, 3, 2 * 512 * 928 * 3, false, false, 921},
         nchw::Operand{Layout::NCHW,
                       false,
                       2,
                       928,
                       49,
                       2 * 2 * 928 * 49,
                       false,
                       false,
                       0,
                       false,
                       std::nullopt,
                       921}});
    const auto* dx = staged.find(2);
    ASSERT_TRUE(dx != nullptr && dx->planes);
    EXPECT_EQ(
        (std::array{dx->planes->rows, dx->planes->cols, dx->planes->dstRows, dx->planes->srcCols}),
        (std::array{49, 921, 49, 928}));
    EXPECT_EQ(nchw::graphBytes(staged, {2 * 2 * 512 * 49, 0, 0}),
              (std::array<int64_t, 3>{2 * 2 * 512 * 49, 2 * 512 * 921 * 3, 2 * 2 * 921 * 49}));
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
