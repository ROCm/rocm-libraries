// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include <gtest/gtest.h>
#include <hipdnn_flatbuffers_sdk/data_objects/convolution_wrw_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>

#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvNchwNativeWgradGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/ConvNchwNativeTestSupport.hpp"
#ifdef HIPKERNELPROVIDER_PRODUCT_DESCRIPTOR_RELDIR
#include "tests/engines/kernel_ingestor_engine/packs/ConvAotShippedCatalog.hpp"
#endif

/**
 * @file TestConvWgradAotNativeNchw.cpp
 * @brief The native-NCHW kernels of both wgrad AOT engines (hipkernel:Gfx950ConvWgradAot,
 *        hipkernel:Gfx942ConvWgradAot), one suite parameterized over the engine, through
 *        each engine's registered symbols: which graphs the kernel matcher offers them on (all-NCHW only, a label
 *        of this arch and of the graph's dtype, the launches the kernel packages), the
 *        workspace each of the five native handlers reports for them (none for a single
 *        launch, the fp32 accumulator of a two-stage plan, the subsampled X or the phase
 *        split before it, the fold's partial slots; none for a kernel prepare refuses) and
 *        which handler launches each launch set (the bundle's <bundle>_nchw_*.udd.json). The plans themselves are TestConvNchwNativeWgradGeometry.cpp's.
 *        Host-only.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hipdnn_plugin_sdk::ingestor;
using namespace hip_kernel_provider::kernel_ingestor_engine::conv_nchw_native_test;
namespace conv_nchw_native = hip_kernel_provider::kernel_ingestor_engine::conv_nchw_native;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;

/// One wgrad AOT engine: its arch, the registered symbols, its dispatch-symbol prefix and
/// bundle, whether its graph matcher admits an fp32 dW (gfx942's direct pipelines write
/// one; no native kernel does), and another arch whose labels it must refuse.
struct Engine
{
    const char* arch;
    PackSymbols symbols;
    const char* prefix;
    const char* bundle;
    bool admitsFloatDw;
    const char* otherArch;
};

const Engine GFX950{"gfx950",
                    {"hipkernel:Gfx950ConvWgradAot",
                     "hipkernel.gfx950_conv_wgrad_aot.graph_match",
                     "",
                     "hipkernel.gfx950_conv_wgrad_aot.kernel_match",
                     "hipkernel.gfx950_conv_wgrad_aot.score",
                     "hipkernel.gfx950_conv_wgrad_aot.dispatch",
                     "gfx950_conv_wgrad.dy.uid",
                     "gfx950_conv_wgrad.x.uid",
                     "gfx950_conv_wgrad.dw.uid"},
                    "hipkernel.gfx950_conv_wgrad_aot",
                    "gfx950_conv_wgrad_aot",
                    false,
                    "gfx942"};

const Engine GFX942{"gfx942",
                    {"hipkernel:Gfx942ConvWgradAot",
                     "hipkernel.gfx942_conv_wgrad_aot.graph_match",
                     "",
                     "hipkernel.gfx942_conv_wgrad_aot.kernel_match",
                     "hipkernel.gfx942_conv_wgrad_aot.score",
                     "hipkernel.gfx942_conv_wgrad_aot.dispatch",
                     "gfx942_conv_wgrad.x.uid",
                     "gfx942_conv_wgrad.dy.uid",
                     "gfx942_conv_wgrad.dw.uid"},
                    "hipkernel.gfx942_conv_wgrad_aot",
                    "gfx942_conv_wgrad_aot",
                    true,
                    "gfx950"};

/// The symbol the bundle's <bundle>_nchw_@p pack.udd.json names (one per launch set).
std::string dispatchSymbol(const Engine& engine, const char* pack)
{
    return std::string(engine.prefix) + ".nchw_" + pack + "_dispatch";
}

/// The launches each pack's kernels package in `sources` (RECIPE_LAUNCHES of
/// make_conv_nchw_native_kdp.py).
const std::set<std::string> SINGLE_LAUNCHES{};
const std::set<std::string> TS_LAUNCHES{"conv", "cast"};
const std::set<std::string> PW_TS_LAUNCHES{"subsample", "conv", "cast"};
const std::set<std::string> STEM_TS_LAUNCHES{"split", "conv", "cast", "gather"};
const std::set<std::string> FOLD_LAUNCHES{"conv", "fold"};

// Shipped labels (tests/fixtures/nchw_native/wgrad_labels.txt, gfx942_wgrad_labels.txt),
// "@" standing for the engine's arch (labelOn).
/// Dense split-1 single launch: f3x3 s2 p1, K % 32, C % 32, W and Wo % 8.
const std::string SINGLE
    = "wgrad-direct_nchw_wgrad-fp16-2d-f3x3-p1x1-s2x2-d1x1-c0k0-tile_c=32-tile_h=8-tile_m=32-"
      "tile_w=16-waves_c=1-waves_m=1-waves_t=3-wave64-@-llvm24";
/// Dense two-stage (conv into an fp32 accumulator, then the cast): f1x1 s1, K % 64, C % 32.
const std::string TS
    = "wgrad-direct_nchw_wgrad-fp16-2d-f1x1-p0x0-s1x1-d1x1-c0k0-tile_c=32-tile_h=8-tile_m=64-"
      "tile_w=16-two_stage=true-waves_c=1-wave64-@-llvm24";
/// The same 1x1 kernel behind the pw: recipe (a 1x1 stride-2 problem over subsampled X).
const std::string PW_TS = "pw:" + TS;
/// The 2x2 phase kernel behind the stem: recipe (a 3x3 stride-2 stem, C <= 4).
const std::string STEM_TS
    = "stem:wgrad-direct_nchw_wgrad-fp16-2d-f2x2-p1x1-s1x1-d1x1-c0k0-c_mask=true-epilogue=lds-"
      "tile_c=16-tile_h=4-tile_m=16-two_stage=true-waves_c=1-waves_m=1-waves_t=2-wave64-"
      "@-llvm24";
/// Depthwise pass + fold: f3x3 s1 p1, one channel per group.
const std::string FOLD
    = "wgrad-direct_nchw_dw_wgrad-fp16-2d-f3x3-p1x1-s1x1-d1x1-c1k1-planes=4-rows=2-"
      "target_blocks=2048-tile_h=16-tile_w=32-vec=4-wave64-@-llvm24";

/// @p label for @p arch.
std::string labelOn(std::string label, std::string_view arch)
{
    label.replace(label.find("-@-"), 3, "-" + std::string(arch) + "-");
    return label;
}

/// A native-NCHW instance as make_conv_nchw_native_kdp.py emits it: layout NCHW,
/// kernel_family 2, direct_variant "none", the rocKE label as instance_id (recipe prefix
/// included), split_k and two_stage, its code in @p archive. @p launches are the `sources`
/// it packages (none for a single-launch one).
KernelDefinition nativeKernel(const std::string& label,
                              const std::string& archive,
                              const std::set<std::string>& launches,
                              int64_t splitK,
                              const std::string& dtype = "fp16")
{
    KernelDefinition kernel;
    kernel.name = "conv_wgrad_aot_nchw_native_" + dtype + "_" + label;
    kernel.source.kind = KernelSourceKind::KPACK;
    kernel.source.library = archive;
    kernel.metadata = {{"dtype", dtype},
                       {"wave_size", int64_t{64}},
                       {"pipeline", std::string("direct")},
                       {"epilogue", std::string("direct")},
                       {"layout", std::string("NCHW")},
                       {"kernel_family", int64_t{2}},
                       {"direct_variant", std::string("none")},
                       {"instance_id", label},
                       {"split_k", splitK},
                       {"two_stage", int64_t{label.find("two_stage=true") != std::string::npos}}};
    for(const auto& launch : launches)
    {
        kernel.sources.emplace(launch, kernel.source);
    }
    return kernel;
}

const IKernelDispatchHandler<Handle>& handlerOf(const Engine& engine, const std::string& symbol)
{
    (void)dispatchHandler(engine.symbols);
    const auto* handler = DispatchRegistry<Handle>::resolve(symbol);
    if(handler == nullptr)
    {
        throw std::runtime_error(symbol + " is not registered");
    }
    return *handler;
}

/// A wgrad problem: dY [N, K, Ho, Wo], X [N, C, H, W], dW [K, C / groups, R, R].
struct WgradShape
{
    int64_t n = 2;
    int64_t c = 32;
    int64_t k = 32;
    int64_t h = 32;
    int64_t w = 32;
    int64_t r = 3;
    int64_t stride = 1;
    int64_t pad = 1;
    int64_t groups = 1;
};

std::vector<int64_t> nchwStrides(const std::array<int64_t, 4>& d)
{
    return {d[1] * d[2] * d[3], d[2] * d[3], d[3], 1};
}

std::vector<int64_t> nhwcStrides(const std::array<int64_t, 4>& d)
{
    return {d[2] * d[3] * d[1], 1, d[3] * d[1], d[1]};
}

/// @p shape as a graph on @p engine's arch whose dY (uid 1), X (uid 2), dW (uid 3) are packed NCHW (dW KCYX)
/// where @p layouts says so, NHWC elsewhere, all of @p dtype but dW, which is
/// @p dwDtype when given.
GraphFixture fixtureOf(const Engine& engine,
                       const WgradShape& s,
                       std::array<bool, 3> layouts = {true, true, true},
                       data_objects::DataType dtype = data_objects::DataType::HALF,
                       std::optional<data_objects::DataType> dwDtype = std::nullopt)
{
    const auto ho = (s.h + 2 * s.pad - s.r) / s.stride + 1;
    const auto wo = (s.w + 2 * s.pad - s.r) / s.stride + 1;
    const std::array<std::array<int64_t, 4>, 3> dims{
        {{s.n, s.k, ho, wo}, {s.n, s.c, s.h, s.w}, {s.k, s.c / s.groups, s.r, s.r}}};
    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<data_objects::TensorAttributes>> tensors;
    for(size_t i = 0; i < dims.size(); ++i)
    {
        const std::vector<int64_t> dimVector(dims[i].begin(), dims[i].end());
        const auto dimOffset = builder.CreateVector(dimVector);
        const auto strideOffset
            = builder.CreateVector(layouts[i] ? nchwStrides(dims[i]) : nhwcStrides(dims[i]));
        data_objects::TensorAttributesBuilder tensor(builder);
        tensor.add_uid(static_cast<int64_t>(i + 1));
        tensor.add_data_type(i == 2 && dwDtype ? *dwDtype : dtype);
        tensor.add_dims(dimOffset);
        tensor.add_strides(strideOffset);
        tensor.add_virtual_(false);
        tensor.add_alignment(16);
        tensors.push_back(tensor.Finish());
    }
    const std::vector<int64_t> stride{s.stride, s.stride};
    const std::vector<int64_t> dilation{1, 1};
    const std::vector<int64_t> padding{s.pad, s.pad};
    const auto attributes = data_objects::CreateConvolutionWrwAttributesDirect(
                                builder,
                                /*x_tensor_uid=*/2,
                                /*dy_tensor_uid=*/1,
                                /*dw_tensor_uid=*/3,
                                &padding,
                                &padding,
                                &stride,
                                &dilation,
                                data_objects::ConvMode::CROSS_CORRELATION)
                                .Union();
    const std::vector<flatbuffers::Offset<data_objects::Node>> nodes{
        data_objects::CreateNodeDirect(builder,
                                       "conv_wgrad_native_test",
                                       data_objects::DataType::FLOAT,
                                       data_objects::NodeAttributes::ConvolutionWrwAttributes,
                                       attributes)};
    const auto tensorVector = builder.CreateVector(tensors);
    const auto nodeVector = builder.CreateVector(nodes);
    data_objects::GraphBuilder graph(builder);
    graph.add_tensors(tensorVector);
    graph.add_nodes(nodeVector);
    builder.Finish(graph.Finish());
    return GraphFixture(std::move(builder), gfx950Properties(engine.arch));
}

/// 2 x 32 x 32x32 X, 32 dY channels, f3x3 s2 p1 (dY 16x16): SINGLE's problem.
WgradShape singleShape()
{
    WgradShape shape;
    shape.stride = 2;
    return shape;
}

/// 2 x 64 x 32x32 X, 64 dY channels, f1x1 s1: TS's problem (16 spatial tiles for its 16
/// splits).
WgradShape tsShape()
{
    WgradShape shape;
    shape.c = shape.k = 64;
    shape.r = 1;
    shape.pad = 0;
    return shape;
}

/// 2 x 64 x 64x64 X, 64 dY channels, f1x1 s2 (dY 32x32): PW_TS's problem.
WgradShape pwShape()
{
    auto shape = tsShape();
    shape.h = shape.w = 64;
    shape.stride = 2;
    return shape;
}

/// 2 x 3 x 32x32 X, 4 dY channels, f3x3 s2 p1 (dY 16x16): STEM_TS's stem (its 2x2 phase
/// problem 12 x 16x16, 8 spatial tiles for its 8 splits).
WgradShape stemShape()
{
    WgradShape shape;
    shape.c = 3;
    shape.k = 4;
    shape.stride = 2;
    return shape;
}

/// 2 x 32 x 32x32 X, depthwise (32 groups), f3x3 s1 p1: FOLD's problem.
WgradShape depthwiseShape()
{
    WgradShape shape;
    shape.groups = 32;
    return shape;
}

/// One native handler with a kernel of its launch set, the graph it serves and the
/// workspace its plan takes there.
struct Route
{
    std::string symbol;
    std::set<std::string> launches;
    std::string label;
    int64_t splitK;
    WgradShape shape;
    size_t workspace;
};

std::vector<Route> routes(const Engine& engine)
{
    return {
        // Split 1: dW written whole by the dense kernel, nothing in the workspace.
        {dispatchSymbol(engine, "single"),
         SINGLE_LAUNCHES,
         labelOn(SINGLE, engine.arch),
         1,
         singleShape(),
         0},
        // The fp32 KCYX accumulator: 4 * K * C/G * KH * KW = 4 * 64 * 64 * 1 * 1.
        {dispatchSymbol(engine, "ts"),
         TS_LAUNCHES,
         labelOn(TS, engine.arch),
         16,
         tsShape(),
         size_t{4} * 64 * 64},
        // Xs (2 * N * C * Ho * Wo = 2 * 2 * 64 * 32 * 32 = 262144 bytes, a multiple of 256)
        // at 0, then the fp32 accumulator (4 * K * C = 16384 bytes) at 262144.
        {dispatchSymbol(engine, "pw_ts"),
         PW_TS_LAUNCHES,
         labelOn(PW_TS, engine.arch),
         16,
         pwShape(),
         262144U + 4 * 64 * 64},
        // Xp (X's bytes, 2 * 2 * 3 * 32 * 32 = 12288) at 0; dW' (2 * K * 4C * 2 * 2 = 384
        // bytes) at 12288; its fp32 accumulator (4 * 4 * 12 * 2 * 2 = 768 bytes) at the
        // next 256-byte boundary past 12672, 12800.
        {dispatchSymbol(engine, "stem_ts"),
         STEM_TS_LAUNCHES,
         labelOn(STEM_TS, engine.arch),
         8,
         stemShape(),
         12800U + 768},
        // The pass's fp32 partial slots: parts * KH * KW * C * 4 with parts =
        // min(ceil(N / planes) * ceil(H / tile_h) * ceil(W / tile_w), ceil(2048 / C)) =
        // min(1 * 2 * 1, 64) = 2: 2 * 9 * 32 * 4.
        {dispatchSymbol(engine, "fold"),
         FOLD_LAUNCHES,
         labelOn(FOLD, engine.arch),
         0,
         depthwiseShape(),
         size_t{2} * 9 * 32 * 4},
    };
}

/// The suite, run once per engine (INSTANTIATE_TEST_SUITE_P below).
class TestConvWgradAotNativeNchw : public ::testing::TestWithParam<Engine>
{
};

/// A test kpack archive name of @p engine's.
std::string archiveOf(const Engine& engine, const char* test)
{
    return std::string("test_") + engine.arch + "_conv_wgrad_native_" + test + ".kpack";
}

// An all-NCHW graph (dW KCYX) is offered the native kernel, ranked as native (-0.25), and
// the engine's single-launch handler takes it up to code loading.
TEST_P(TestConvWgradAotNativeNchw, AChannelsFirstGraphIsServedByTheNativeKernel)
{
    const auto& engine = GetParam();
    const auto kernel = nativeKernel(
        labelOn(SINGLE, engine.arch), archiveOf(engine, "match"), SINGLE_LAUNCHES, 1);
    const auto fixture = fixtureOf(engine, singleShape());
    const auto bound = matchesGraph(engine.symbols, fixture.context());
    ASSERT_TRUE(bound);
    EXPECT_TRUE(matchesKernel(engine.symbols, fixture.context(), kernel, *bound));
    EXPECT_DOUBLE_EQ(scoreKernel(engine.symbols, fixture.context(), kernel, *bound), -0.25);
    expectReachesCodeLoading(
        handlerOf(engine, dispatchSymbol(engine, "single")), fixture, *bound, kernel);
}

// The handlers launch only the graph matcher's own dY / X / dW bindings
// (NativeWgradEngine::bindingsMatch over the engine's uid tokens): each of them bound to
// another uid is refused before any code loads.
TEST_P(TestConvWgradAotNativeNchw, PrepareRefusesBindingsOtherThanTheGraphMatchers)
{
    const auto& engine = GetParam();
    const auto kernel = nativeKernel(
        labelOn(SINGLE, engine.arch), archiveOf(engine, "bindings"), SINGLE_LAUNCHES, 1);
    const auto fixture = fixtureOf(engine, singleShape());
    const auto bound = matchesGraph(engine.symbols, fixture.context());
    ASSERT_TRUE(bound);
    expectReachesCodeLoading(
        handlerOf(engine, dispatchSymbol(engine, "single")), fixture, *bound, kernel);
    expectBindingRefusals(handlerOf(engine, dispatchSymbol(engine, "single")),
                          fixture,
                          *bound,
                          kernel,
                          {std::string(engine.symbols.inputAToken),
                           std::string(engine.symbols.inputBToken),
                           std::string(engine.symbols.outputToken)});
}

// An NHWC graph, or one mixing layouts, is not offered the native kernel (the engine's
// NHWC kernels, with transposes for its NCHW operands, still serve the graph itself). A
// depthwise filter [K, 1, R, R] is the same bytes in both layouts, so its NHWC strides
// still count.
TEST_P(TestConvWgradAotNativeNchw, NhwcAndMixedLayoutGraphsAreRefused)
{
    const auto& engine = GetParam();
    const std::string archive = archiveOf(engine, "refuse");
    const auto kernel = nativeKernel(labelOn(SINGLE, engine.arch), archive, SINGLE_LAUNCHES, 1);
    const auto& single = handlerOf(engine, dispatchSymbol(engine, "single"));
    for(const auto& layouts : std::vector<std::array<bool, 3>>{
            {false, false, false}, {true, true, false}, {false, true, true}, {true, false, true}})
    {
        const auto fixture = fixtureOf(engine, singleShape(), layouts);
        const auto bound = matchesGraph(engine.symbols, fixture.context());
        ASSERT_TRUE(bound) << layouts[0] << layouts[1] << layouts[2];
        EXPECT_FALSE(matchesKernel(engine.symbols, fixture.context(), kernel, *bound))
            << layouts[0] << layouts[1] << layouts[2];
        EXPECT_LT(scoreKernel(engine.symbols, fixture.context(), kernel, *bound), 0.0);
        EXPECT_EQ(single.workspaceBytes(fixture.context(), *bound, kernel), 0U);
    }

    const auto depthwise = nativeKernel(labelOn(FOLD, engine.arch), archive, FOLD_LAUNCHES, 0);
    const auto nhwcFilter = fixtureOf(engine, depthwiseShape(), {true, true, false});
    const auto filterBound = matchesGraph(engine.symbols, nhwcFilter.context());
    ASSERT_TRUE(filterBound);
    EXPECT_TRUE(matchesKernel(engine.symbols, nhwcFilter.context(), depthwise, *filterBound));
    const auto nhwcInput = fixtureOf(engine, depthwiseShape(), {true, false, true});
    const auto inputBound = matchesGraph(engine.symbols, nhwcInput.context());
    ASSERT_TRUE(inputBound);
    EXPECT_FALSE(matchesKernel(engine.symbols, nhwcInput.context(), depthwise, *inputBound));
}

// A label built for another architecture is refused although every other field agrees;
// so is a label whose dtype is not the kernel's own, and one of another dtype than the
// graph's.
TEST_P(TestConvWgradAotNativeNchw, RefusesALabelOfAnotherArchitectureOrDtype)
{
    const auto& engine = GetParam();
    const std::string archive = archiveOf(engine, "label");
    const auto fixture = fixtureOf(engine, singleShape());
    const auto bound = matchesGraph(engine.symbols, fixture.context());
    ASSERT_TRUE(bound);
    const auto& single = handlerOf(engine, dispatchSymbol(engine, "single"));
    ASSERT_TRUE(
        matchesKernel(engine.symbols,
                      fixture.context(),
                      nativeKernel(labelOn(SINGLE, engine.arch), archive, SINGLE_LAUNCHES, 1),
                      *bound));

    const auto other = nativeKernel(labelOn(SINGLE, engine.otherArch), archive, SINGLE_LAUNCHES, 1);
    EXPECT_FALSE(matchesKernel(engine.symbols, fixture.context(), other, *bound));
    EXPECT_LT(scoreKernel(engine.symbols, fixture.context(), other, *bound), 0.0);
    EXPECT_EQ(single.workspaceBytes(fixture.context(), *bound, other), 0U);

    // An fp16 label on a kernel stating bf16: not a native kernel the engine launches.
    const auto bf16Graph
        = fixtureOf(engine, singleShape(), {true, true, true}, data_objects::DataType::BFLOAT16);
    const auto bf16Bound = matchesGraph(engine.symbols, bf16Graph.context());
    ASSERT_TRUE(bf16Bound);
    const auto mislabelled
        = nativeKernel(labelOn(SINGLE, engine.arch), archive, SINGLE_LAUNCHES, 1, "bf16");
    EXPECT_FALSE(matchesKernel(engine.symbols, bf16Graph.context(), mislabelled, *bf16Bound));
    EXPECT_EQ(single.workspaceBytes(bf16Graph.context(), *bf16Bound, mislabelled), 0U);

    // The bf16 build of the same label serves the bf16 graph; the fp16 one does not.
    auto bf16Label = labelOn(SINGLE, engine.arch);
    bf16Label.replace(bf16Label.find("fp16"), 4, "bf16");
    EXPECT_TRUE(matchesKernel(engine.symbols,
                              bf16Graph.context(),
                              nativeKernel(bf16Label, archive, SINGLE_LAUNCHES, 1, "bf16"),
                              *bf16Bound));
    const auto fp16 = nativeKernel(labelOn(SINGLE, engine.arch), archive, SINGLE_LAUNCHES, 1);
    EXPECT_FALSE(matchesKernel(engine.symbols, bf16Graph.context(), fp16, *bf16Bound));
    EXPECT_LT(scoreKernel(engine.symbols, bf16Graph.context(), fp16, *bf16Bound), 0.0);
    EXPECT_EQ(single.workspaceBytes(bf16Graph.context(), *bf16Bound, fp16), 0U);
}

// No native kernel writes an fp32 dW. gfx942's matcher admits a 16-bit graph whose dW is
// fp32 packed KYXC (its direct pipelines write it); with a 1x1 or a depthwise filter that
// dW is also KCYX, so over NCHW dY and X the graph is all-NCHW, and the native plan refuses
// it: not matched, scored as a refusal, and no handler reports a workspace. gfx950's
// matcher admits no fp32 dW at all. The same graph with a 16-bit dW is served by both.
TEST_P(TestConvWgradAotNativeNchw, AnF32WeightGradientIsNotOfferedTheNativeKernel)
{
    const auto& engine = GetParam();
    const std::string archive = archiveOf(engine, "fp32_dw");
    const std::array<bool, 3> kyxcFilter{true, true, false};
    size_t checked = 0;
    for(const auto& route : routes(engine))
    {
        if(route.shape.r != 1 && route.shape.groups != route.shape.c)
        {
            continue; // a KYXC filter here is not KCYX: refused whatever its dtype
        }
        ++checked;
        const auto kernel = nativeKernel(route.label, archive, route.launches, route.splitK);
        const auto half = fixtureOf(engine, route.shape, kyxcFilter);
        const auto halfBound = matchesGraph(engine.symbols, half.context());
        ASSERT_TRUE(halfBound) << route.symbol;
        ASSERT_TRUE(matchesKernel(engine.symbols, half.context(), kernel, *halfBound))
            << route.symbol;

        const auto fixture = fixtureOf(engine,
                                       route.shape,
                                       kyxcFilter,
                                       data_objects::DataType::HALF,
                                       data_objects::DataType::FLOAT);
        const auto bound = matchesGraph(engine.symbols, fixture.context());
        if(!engine.admitsFloatDw)
        {
            EXPECT_FALSE(bound) << route.symbol;
            continue;
        }
        ASSERT_TRUE(bound) << route.symbol;
        EXPECT_FALSE(matchesKernel(engine.symbols, fixture.context(), kernel, *bound))
            << route.symbol;
        EXPECT_LT(scoreKernel(engine.symbols, fixture.context(), kernel, *bound), 0.0)
            << route.symbol;
        EXPECT_EQ(handlerOf(engine, route.symbol).workspaceBytes(fixture.context(), *bound, kernel),
                  0U)
            << route.symbol;
    }
    // TS, PW_TS (1x1) and FOLD (depthwise).
    EXPECT_EQ(checked, 3U);
}

// Each handler's workspace for a kernel of its launch set: none for a single launch (its
// atomic kernel adds into a zero-filled dW instead), the fp32 accumulator of a two-stage
// plan, the subsampled X or the phase split before it, the fold's partial slots. Every
// other handler reports none for the kernel and refuses it in prepare.
TEST_P(TestConvWgradAotNativeNchw, WorkspaceIsThePlansStaging)
{
    const auto& engine = GetParam();
    const std::string archive = archiveOf(engine, "workspace");
    const auto all = routes(engine);
    for(const auto& route : all)
    {
        const auto kernel = nativeKernel(route.label, archive, route.launches, route.splitK);
        const auto fixture = fixtureOf(engine, route.shape);
        const auto bound = matchesGraph(engine.symbols, fixture.context());
        ASSERT_TRUE(bound) << route.symbol;
        ASSERT_TRUE(matchesKernel(engine.symbols, fixture.context(), kernel, *bound))
            << route.symbol;
        EXPECT_DOUBLE_EQ(scoreKernel(engine.symbols, fixture.context(), kernel, *bound), -0.25)
            << route.symbol;
        EXPECT_EQ(handlerOf(engine, route.symbol).workspaceBytes(fixture.context(), *bound, kernel),
                  route.workspace)
            << route.symbol;
        // The engine's own (NHWC) handler takes no native kernel.
        EXPECT_EQ(dispatchHandler(engine.symbols).workspaceBytes(fixture.context(), *bound, kernel),
                  0U)
            << route.symbol;
        for(const auto& other : all)
        {
            if(other.symbol == route.symbol)
            {
                continue;
            }
            const auto& handler = handlerOf(engine, other.symbol);
            EXPECT_EQ(handler.workspaceBytes(fixture.context(), *bound, kernel), 0U)
                << route.symbol << " through " << other.symbol;
            expectContractRefusal(handler, fixture, *bound, kernel);
        }
    }

    // The single-launch plan zero-fills dW (its atomic kernel adds every split into it).
    const auto single = conv_nchw_native::parseWgradInstance(labelOn(SINGLE, engine.arch), 1);
    ASSERT_TRUE(single);
    const auto plan = conv_nchw_native::wgradPlan(
        *single, conv_nchw_native::Problem{2, 32, 32, 32, 32, 3, 3, 2, 2, 1, 1, 1, 1, 1});
    ASSERT_TRUE(plan);
    EXPECT_TRUE(plan->zeroDw);
    EXPECT_EQ(plan->zeroWsBytes, 0);
}

// Each launch set routes to its own handler only, and the plan's launches must be the
// ones the kernel packages: a kernel packaged with another launch set is declined at
// match, scored below every served kernel, and no handler reports a workspace for it.
// The single-stage pw and stem packs are not shipped, so their dispatch symbols are not
// registered.
TEST_P(TestConvWgradAotNativeNchw, EachLaunchSetRoutesOnlyToItsHandler)
{
    const auto& engine = GetParam();
    const std::string archive = archiveOf(engine, "launches");
    const auto all = routes(engine);
    for(const auto& route : all)
    {
        const auto& handler = handlerOf(engine, route.symbol);
        EXPECT_EQ(handler.launchNames(), route.launches) << route.symbol;
        const auto fixture = fixtureOf(engine, route.shape);
        const auto bound = matchesGraph(engine.symbols, fixture.context());
        ASSERT_TRUE(bound) << route.symbol;
        expectReachesCodeLoading(handler,
                                 fixture,
                                 *bound,
                                 nativeKernel(route.label, archive, route.launches, route.splitK));
        auto launchSets = std::vector<std::set<std::string>>{{"conv"}};
        for(const auto& other : all)
        {
            if(other.launches != route.launches)
            {
                launchSets.push_back(other.launches);
            }
        }
        for(const auto& launches : launchSets)
        {
            const auto kernel = nativeKernel(route.label, archive, launches, route.splitK);
            EXPECT_FALSE(matchesKernel(engine.symbols, fixture.context(), kernel, *bound))
                << route.symbol << " packaged with " << launches.size() << " launches";
            EXPECT_LT(scoreKernel(engine.symbols, fixture.context(), kernel, *bound), 0.0)
                << route.symbol;
            for(const auto& other : all)
            {
                EXPECT_EQ(handlerOf(engine, other.symbol)
                              .workspaceBytes(fixture.context(), *bound, kernel),
                          0U)
                    << route.symbol << " through " << other.symbol;
            }
            expectContractRefusal(handler, fixture, *bound, kernel);
        }
    }
    EXPECT_EQ(DispatchRegistry<Handle>::tryResolve(dispatchSymbol(engine, "pw")), nullptr);
    EXPECT_EQ(DispatchRegistry<Handle>::tryResolve(dispatchSymbol(engine, "stem")), nullptr);
}

#ifdef HIPKERNELPROVIDER_PRODUCT_DESCRIPTOR_RELDIR
namespace shipped = hip_kernel_provider::kernel_ingestor_engine::conv_aot_shipped_catalog;

// The shipped bundle routes each native-NCHW kernel to the handler of its launch set:
// its label parses with the engine's own parser (so the engine does not silently skip a
// shipped kernel), states the kernel's dtype and the engine's arch, and its pack names the dispatch
// whose handler launches exactly the `sources` it packages.
TEST_P(TestConvWgradAotNativeNchw, ShippedNativeKernelsParseAndNameTheirDispatch)
{
    const auto& engine = GetParam();
    const auto& bundle
        = shipped::shippedCatalog(engine.arch, engine.symbols.engineName, engine.bundle);
    if(bundle.manager == nullptr)
    {
        GTEST_SKIP() << shipped::notStaged(engine.arch, engine.symbols.engineName);
    }
    const std::map<std::set<std::string>, std::string> dispatchOf{
        {SINGLE_LAUNCHES, dispatchSymbol(engine, "single")},
        {TS_LAUNCHES, dispatchSymbol(engine, "ts")},
        {PW_TS_LAUNCHES, dispatchSymbol(engine, "pw_ts")},
        {STEM_TS_LAUNCHES, dispatchSymbol(engine, "stem_ts")},
        {FOLD_LAUNCHES, dispatchSymbol(engine, "fold")}};
    std::map<std::string, size_t> counts;
    for(const auto& kernel : bundle.kernels)
    {
        if(!isNativeNchw(kernel.metadata))
        {
            continue;
        }
        const auto& label = std::get<std::string>(kernel.metadata.at("instance_id"));
        const auto& dtype = std::get<std::string>(kernel.metadata.at("dtype"));
        const auto split = kernel.metadata.find("split_k");
        const auto* splitK
            = split == kernel.metadata.end() ? nullptr : std::get_if<int64_t>(&split->second);
        const auto instance
            = conv_nchw_native::parseWgradInstance(label, splitK == nullptr ? 0 : *splitK);
        if(!instance)
        {
            ADD_FAILURE() << "the engine's label parser rejects shipped " << label;
        }
        else
        {
            EXPECT_EQ(instance->label.dtype, dtype) << label;
            EXPECT_EQ(instance->label.arch, engine.arch) << label;
        }
        const auto dispatch = dispatchOf.find(kernel.launches);
        if(dispatch == dispatchOf.end())
        {
            ADD_FAILURE() << kernel.name << " packages launches no native handler launches";
            continue;
        }
        EXPECT_EQ(kernel.dispatchSymbol, dispatch->second) << kernel.name;
        EXPECT_EQ(handlerOf(engine, dispatch->second).launchNames(), kernel.launches)
            << kernel.name;
        ++counts[dispatch->second];
    }
    for(const auto& [launches, symbol] : dispatchOf)
    {
        EXPECT_GT(counts[symbol], 0U) << symbol;
    }
}
#endif

INSTANTIATE_TEST_SUITE_P(BothEngines,
                         TestConvWgradAotNativeNchw,
                         ::testing::Values(GFX950, GFX942),
                         [](const ::testing::TestParamInfo<Engine>& info) {
                             return std::string(info.param.arch);
                         });

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
