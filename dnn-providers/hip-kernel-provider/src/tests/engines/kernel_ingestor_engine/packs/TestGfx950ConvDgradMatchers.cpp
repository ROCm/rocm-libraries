// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime_api.h>
#include <hipdnn_flatbuffers_sdk/data_objects/convolution_bwd_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/convolution_fwd_attributes_generated.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/DescriptorLoader.hpp>
#include <hipdnn_plugin_sdk/ingestor/MakeEngine.hpp>
#include <hipdnn_plugin_sdk/ingestor/UhdKernelHeuristic.hpp>

#include "TestDescriptorRoot.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvColdRefusal.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvDgradAotGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/ConvDgradMatcherTestSupport.hpp"
#ifdef HIPKERNELPROVIDER_PRODUCT_DESCRIPTOR_RELDIR
#include "tests/engines/kernel_ingestor_engine/packs/ConvAotShippedCatalog.hpp"
#endif
#include "tests/engines/kernel_ingestor_engine/packs/ConvDgradTestCatalog.hpp"

/**
 * @file TestGfx950ConvDgradMatchers.cpp
 * @brief hipkernel:Gfx950ConvDgradAot's native symbols, reached through the registry by
 *        the names its descriptors carry: the graph matcher's accept/refuse matrix, the
 *        kernel matcher per family against the rocKE adapter's served matrix, the MFMA
 *        helper lookup, the fallback score, the dispatch handler up to code loading, and
 *        -- when this build packed the production tree -- the shipped catalog run through
 *        the real state manager to show every graph's candidates have distinct knob tuples.
 *        Host-only.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hipdnn_plugin_sdk::ingestor;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
namespace dgrad = hip_kernel_provider::kernel_ingestor_engine::conv_dgrad_aot;
namespace vectors = hip_kernel_provider::kernel_ingestor_engine::dgrad_test_vectors;
namespace catalog = hip_kernel_provider::kernel_ingestor_engine::dgrad_test_catalog;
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
constexpr std::string_view PROBLEM_TOKEN = "_gfx950_conv_dgrad.problem";

GraphFixture fixtureOf(const DgradShape& shape,
                       data_objects::DataType dtype = data_objects::DataType::HALF)
{
    return GraphFixture(buildGraph(graphSpec(shape, dtype), "gfx950_conv_dgrad_test"),
                        gfx950Properties());
}

/// A kpack kernel of @p entry in pack @p pack (dgrad_matcher_test::kernelOf), named as the
/// gfx950 bundle names it.
KernelDefinition kernelOf(const catalog::Entry& entry, uint8_t pack = 1)
{
    return hip_kernel_provider::kernel_ingestor_engine::dgrad_matcher_test::kernelOf(
        entry, pack, "gfx950_conv_dgrad_aot_");
}

/// Runs the pack's KernelPrepareFn over @p kernels as the engine's shared state does at
/// load: each carries its prepared payload, and each helper is filed for the MFMA
/// pipelines of its own pack.
void prepare(std::vector<KernelDefinition>& kernels)
{
    prepareKernels(kernels, GFX950_CONV_DGRAD_AOT.kernelMatcher);
}

/// The @p dtype catalog as one pack, prepared, in catalog order.
std::vector<KernelDefinition> catalogPack(const std::string& dtype, uint8_t pack)
{
    return hip_kernel_provider::kernel_ingestor_engine::dgrad_matcher_test::catalogPack(
        dtype, pack, dgrad::GFX950, GFX950_CONV_DGRAD_AOT.kernelMatcher);
}

/// The first gfx950 catalog instance of @p variant (dgrad_matcher_test::variantEntry).
const catalog::Entry& variantEntry(
    const std::string& variant,
    const std::function<bool(const catalog::Entry&)>& pick
    = [](const catalog::Entry&) { return true; },
    const std::string& dtype = "fp16")
{
    return hip_kernel_provider::kernel_ingestor_engine::dgrad_matcher_test::variantEntry(
        dgrad::GFX950, variant, pick, dtype);
}

const catalog::Entry& implicitEntry()
{
    return variantEntry("none", [](const catalog::Entry& e) {
        return e.integer("vector_size_a") == 8 && e.integer("vector_size_b") == 8
               && e.integer("vector_size_c") == 8 && e.text("pipeline") == "mem"
               && e.integer("dy_halo") == 0 && e.integer("patch") == 0
               && e.integer("tap_outer_k") == 0 && e.integer("filter_h") == 0;
    });
}

const catalog::Entry& depthwiseEntry(int64_t filter, int64_t stride)
{
    return variantEntry("depthwise_dgrad", [=](const catalog::Entry& e) {
        return e.integer("filter_h") == filter && e.integer("stride_h") == stride;
    });
}

const catalog::Entry& fusedEntry(int64_t cpg)
{
    return variantEntry("grouped_dgrad_fused",
                        [=](const catalog::Entry& e) { return e.integer("cpg") == cpg; });
}

/// The gfx950 catalog's helpers (dgrad_matcher_test::helperEntries).
std::vector<const catalog::Entry*> helperEntries(const std::string& dtype = "fp16")
{
    return hip_kernel_provider::kernel_ingestor_engine::dgrad_matcher_test::helperEntries(
        dgrad::GFX950, dtype);
}

TEST(TestGfx950ConvDgradGraphMatcher, AcceptsBothStorageTypesAndBindsTheBackwardTensors)
{
    for(const auto dtype : {data_objects::DataType::HALF, data_objects::DataType::BFLOAT16})
    {
        const auto fixture = fixtureOf(DgradShape{}, dtype);
        const auto bound = matchesGraph(GFX950_CONV_DGRAD_AOT, fixture.context());
        ASSERT_TRUE(bound);
        EXPECT_EQ(tryGetBoundInt(*bound, GFX950_CONV_DGRAD_AOT.inputAToken), 1);
        EXPECT_EQ(tryGetBoundInt(*bound, GFX950_CONV_DGRAD_AOT.inputBToken), 2);
        EXPECT_EQ(tryGetBoundInt(*bound, GFX950_CONV_DGRAD_AOT.outputToken), 3);
        const auto problem = bound->find(std::string(PROBLEM_TOKEN));
        ASSERT_NE(problem, bound->end());
        const auto* values = std::get_if<std::vector<int64_t>>(&problem->second);
        ASSERT_NE(values, nullptr);
        // dY, W, dX, then N, C, K, Hi, Wi, Y, X, sH, sW, pH, pW, dH, dW, groups, dtype, then
        // the layouts of dY, W and dX (0 NHWC).
        EXPECT_EQ(*values,
                  (std::vector<int64_t>{1, 2, 3, 2, 32, 32, 14, 14, 3,
                                        3, 1, 1, 1, 1,  1,  1,  1,  static_cast<int64_t>(dtype),
                                        0, 0, 0}));
        EXPECT_EQ(bound->size(), 4U);
    }
}

// Each operand may be packed NCHW (W as KCYX) on its own or with the others; the problem
// token carries each one's layout (1 NCHW), and the problem is the same as in NHWC.
TEST(TestGfx950ConvDgradGraphMatcher, AcceptsPackedNchwOperandsAndBindsTheirLayouts)
{
    const DgradShape shape;
    for(const auto& layouts : std::vector<std::array<bool, 3>>{
            {true, false, false}, {false, true, false}, {false, false, true}, {true, true, true}})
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
        const GraphFixture fixture(buildGraph(spec), gfx950Properties());
        const auto bound = matchesGraph(GFX950_CONV_DGRAD_AOT, fixture.context());
        ASSERT_TRUE(bound);
        const auto& values = std::get<std::vector<int64_t>>(bound->at(std::string(PROBLEM_TOKEN)));
        ASSERT_EQ(values.size(), 21U);
        EXPECT_EQ((std::vector<int64_t>(values.begin() + 3, values.begin() + 17)),
                  (std::vector<int64_t>{2, 32, 32, 14, 14, 3, 3, 1, 1, 1, 1, 1, 1, 1}));
        for(size_t i = 0; i < layouts.size(); ++i)
        {
            EXPECT_EQ(values[18 + i], layouts[i] ? 1 : 0) << i;
        }
    }
}

// A filter covering its whole unpadded NCHW dX is the same bytes as a 1x1 conv on
// C * H * W channels: the problem is that view, every operand NHWC. A grouped conv keeps
// its own problem (no grouped kernel serves the view).
TEST(TestGfx950ConvDgradGraphMatcher, PlansAFullWindowNchwConvAsAOneByOneConv)
{
    DgradShape shape;
    shape.c = 16;
    shape.k = 64;
    shape.h = shape.w = shape.y = shape.x = 5;
    shape.pH = shape.pW = 0;
    const auto matchOf = [&](const DgradShape& s) {
        auto spec = graphSpec(s);
        for(auto& tensor : spec.tensors)
        {
            const auto& dims = tensor.dims;
            tensor.strides = nchw(dims[0], dims[1], dims[2], dims[3]).strides;
        }
        const GraphFixture fixture(buildGraph(spec), gfx950Properties());
        const auto bound = matchesGraph(GFX950_CONV_DGRAD_AOT, fixture.context());
        EXPECT_TRUE(bound) << s;
        return bound ? std::get<std::vector<int64_t>>(bound->at(std::string(PROBLEM_TOKEN)))
                     : std::vector<int64_t>(21, 0);
    };
    const auto viewed = matchOf(shape);
    EXPECT_EQ((std::vector<int64_t>(viewed.begin() + 3, viewed.begin() + 17)),
              (std::vector<int64_t>{2, int64_t{16} * 25, 64, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1}));
    EXPECT_EQ((std::vector<int64_t>(viewed.begin() + 18, viewed.end())),
              (std::vector<int64_t>{0, 0, 0}));
    auto grouped = shape;
    grouped.groups = 2;
    const auto given = matchOf(grouped);
    EXPECT_EQ((std::vector<int64_t>(given.begin() + 3, given.begin() + 17)),
              (std::vector<int64_t>{2, 16, 64, 5, 5, 5, 5, 1, 1, 0, 0, 1, 1, 2}));
}

// The matcher reads the 1.3.0 alignment field (the UED's sdk_version claims it): a declared
// alignment that is a multiple of 16 bytes is served, as the 8-byte one is refused below.
TEST(TestGfx950ConvDgradGraphMatcher, AcceptsAlignmentsThatAreMultiplesOf16Bytes)
{
    for(const int64_t alignment : {32, 64})
    {
        auto spec = graphSpec(DgradShape{});
        for(auto& tensor : spec.tensors)
        {
            tensor.alignment = alignment;
        }
        const GraphFixture fixture(buildGraph(spec), gfx950Properties());
        EXPECT_TRUE(matchesGraph(GFX950_CONV_DGRAD_AOT, fixture.context()))
            << "alignment " << alignment;
    }
}

TEST(TestGfx950ConvDgradGraphMatcher, TheProblemTokenIsPrivateAndNoFeature)
{
    const auto fixture = fixtureOf(DgradShape{});
    const auto bound = matchesGraph(GFX950_CONV_DGRAD_AOT, fixture.context());
    ASSERT_TRUE(bound);
    std::vector<std::string> features;
    for(const auto& [token, value] : *bound)
    {
        if(!detail::isPrivateToken(token))
        {
            features.push_back(token);
        }
    }
    std::sort(features.begin(), features.end());
    std::vector<std::string> tensors{std::string(GFX950_CONV_DGRAD_AOT.inputAToken),
                                     std::string(GFX950_CONV_DGRAD_AOT.inputBToken),
                                     std::string(GFX950_CONV_DGRAD_AOT.outputToken)};
    std::sort(tensors.begin(), tensors.end());
    // Only the three tensor bindings reach a ranker or a corpus row.
    EXPECT_EQ(features, tensors);
    EXPECT_TRUE(detail::isPrivateToken(std::string(PROBLEM_TOKEN)));
    EXPECT_TRUE(bound->count(std::string(PROBLEM_TOKEN)));
}

TEST(TestGfx950ConvDgradGraphMatcher, InputExtentsComeFromDx)
{
    // Hi = 13 and Hi = 14 both give Ho = 7 under stride 2: dX decides.
    for(const auto h : {int64_t{13}, int64_t{14}})
    {
        DgradShape shape;
        shape.h = shape.w = h;
        shape.sH = shape.sW = 2;
        const auto fixture = fixtureOf(shape);
        const auto bound = matchesGraph(GFX950_CONV_DGRAD_AOT, fixture.context());
        ASSERT_TRUE(bound);
        const auto& values = std::get<std::vector<int64_t>>(bound->at(std::string(PROBLEM_TOKEN)));
        EXPECT_EQ(values[6], h);
        EXPECT_EQ(values[7], h);
    }
}

struct RefusalCase
{
    const char* name;
    std::function<void(GraphSpec&)> change;
};

TEST(TestGfx950ConvDgradGraphMatcher, RefusesEverythingOutsideTheGraphContract)
{
    const auto shape = DgradShape{};
    const std::vector<RefusalCase> cases{
        {"forward convolution node", [](auto& s) { s.forwardNode = true; }},
        {"fused graph", [](auto& s) { s.nodeCount = 2; }},
        {"convolution mode", [](auto& s) { s.mode = data_objects::ConvMode::CONVOLUTION; }},
        {"half accumulation", [](auto& s) { s.computeType = data_objects::DataType::HALF; }},
        {"asymmetric padding", [](auto& s) { s.postPadding = {1, 2}; }},
        {"3-D padding",
         [](auto& s) {
             s.prePadding = {1, 1, 1};
             s.postPadding = {1, 1, 1};
         }},
        {"float tensors",
         [](auto& s) {
             for(auto& tensor : s.tensors)
             {
                 tensor.dtype = data_objects::DataType::FLOAT;
             }
         }},
        {"mixed dtypes", [](auto& s) { s.tensors[1].dtype = data_objects::DataType::BFLOAT16; }},
        {"padded NCHW dY row", [](auto& s) { s.tensors[0].strides = {7168, 224, 16, 1}; }},
        {"CHWN W", [](auto& s) { s.tensors[1].strides = {1, 9 * 32, 3 * 32, 32}; }},
        {"padded dX row", [](auto& s) { s.tensors[2].strides = {7168, 1, 512, 32}; }},
        {"virtual dX", [](auto& s) { s.tensors[2].isVirtual = true; }},
        {"8-byte aligned dY", [](auto& s) { s.tensors[0].alignment = 8; }},
        {"dX without dims", [](auto& s) { s.tensors[2].omitDims = true; }},
        {"dY without dims", [](auto& s) { s.tensors[0].omitDims = true; }},
        {"aliased dX uid", [](auto& s) { s.dxUid = s.dyUid; }},
        {"dangling W uid", [](auto& s) { s.wUid = 999; }},
        {"dY batch mismatch", [](auto& s) { s.tensors[0] = nhwc(3, 32, 14, 14); }},
        {"dY channels mismatch", [](auto& s) { s.tensors[0] = nhwc(2, 16, 14, 14); }},
        {"dY height mismatch", [](auto& s) { s.tensors[0] = nhwc(2, 32, 13, 14); }},
        {"dY width mismatch", [](auto& s) { s.tensors[0] = nhwc(2, 32, 14, 15); }},
        {"filter channels do not divide dX channels",
         [](auto& s) { s.tensors[1] = nhwc(32, 12, 3, 3); }},
        {"groups do not divide K",
         [](auto& s) {
             // C = 32, W [30, 16, 3, 3]: two groups, K = 30 is divisible; make it 31.
             s.tensors[1] = nhwc(31, 16, 3, 3);
             s.tensors[0] = nhwc(2, 31, 14, 14);
         }},
        {"too many groups",
         [](auto& s) {
             s.tensors[2] = nhwc(1, 65536, 1, 1);
             s.tensors[1] = nhwc(65536, 1, 1, 1);
             s.tensors[0] = nhwc(1, 65536, 1, 1);
             s.prePadding = s.postPadding = {0, 0};
         }},
        {"negative output numerator",
         [](auto& s) {
             // Hi = Wi = 1, Y = X = 2, p = 0, s = 2: Python floors to Ho = 0; C++ would
             // truncate to Ho = 1.
             s.tensors[2] = nhwc(2, 32, 1, 1);
             s.tensors[1] = nhwc(32, 32, 2, 2);
             s.tensors[0] = nhwc(2, 32, 1, 1);
             s.prePadding = s.postPadding = {0, 0};
             s.stride = {2, 2};
         }},
    };
    {
        const GraphFixture accepted(buildGraph(graphSpec(shape)), gfx950Properties());
        ASSERT_TRUE(matchesGraph(GFX950_CONV_DGRAD_AOT, accepted.context()));
    }
    for(const auto& [name, change] : cases)
    {
        SCOPED_TRACE(name);
        auto spec = graphSpec(shape);
        change(spec);
        const GraphFixture fixture(buildGraph(spec), gfx950Properties());
        EXPECT_FALSE(matchesGraph(GFX950_CONV_DGRAD_AOT, fixture.context()));
    }
    for(const auto* arch : {"gfx942", "gfx9500", ""})
    {
        SCOPED_TRACE(arch);
        const GraphFixture fixture(buildGraph(graphSpec(shape)), gfx950Properties(arch));
        EXPECT_FALSE(matchesGraph(GFX950_CONV_DGRAD_AOT, fixture.context()));
    }
    auto wave32 = gfx950Properties();
    wave32.warpSize = 32;
    const GraphFixture wave32Fixture(buildGraph(graphSpec(shape)), wave32);
    EXPECT_FALSE(matchesGraph(GFX950_CONV_DGRAD_AOT, wave32Fixture.context()));
}

TEST(TestGfx950ConvDgradGraphMatcher, AcceptsGroupedDepthwiseStridedAndDilatedProblems)
{
    std::vector<DgradShape> shapes(6);
    shapes[1].groups = 4;
    shapes[2].groups = shapes[2].c = shapes[2].k = 32;
    shapes[3].sH = 2;
    shapes[3].sW = 3;
    shapes[4].dH = shapes[4].dW = 2;
    shapes[4].pH = shapes[4].pW = 2;
    shapes[5].y = 1;
    shapes[5].x = 5;
    shapes[5].pH = 0;
    shapes[5].pW = 2;
    for(size_t i = 0; i < shapes.size(); ++i)
    {
        SCOPED_TRACE(i);
        const auto fixture = fixtureOf(shapes[i]);
        EXPECT_TRUE(matchesGraph(GFX950_CONV_DGRAD_AOT, fixture.context()));
    }
}

bool matchesShape(const DgradShape& shape,
                  const KernelDefinition& kernel,
                  data_objects::DataType dtype = data_objects::DataType::HALF)
{
    const auto fixture = fixtureOf(shape, dtype);
    const auto bound = matchesGraph(GFX950_CONV_DGRAD_AOT, fixture.context());
    EXPECT_TRUE(bound);
    return bound && matchesKernel(GFX950_CONV_DGRAD_AOT, fixture.context(), kernel, *bound);
}

TEST(TestGfx950ConvDgradKernelMatcher, EachFamilyServesItsOwnProblemsInItsOwnDtype)
{
    auto kernels = std::vector<KernelDefinition>{kernelOf(implicitEntry()),
                                                 kernelOf(depthwiseEntry(3, 1)),
                                                 kernelOf(fusedEntry(16)),
                                                 kernelOf(variantEntry("grouped_dgrad_mfma"))};
    for(const auto* helper : helperEntries())
    {
        kernels.push_back(kernelOf(*helper));
    }
    prepare(kernels);
    const auto& implicit = kernels[0];
    const auto& depthwise = kernels[1];
    const auto& fused = kernels[2];
    const auto& mfma = kernels[3];
    const DgradShape dense;
    const auto grouped = groupedShape(16, 8);
    EXPECT_TRUE(matchesShape(dense, implicit));
    EXPECT_FALSE(matchesShape(dense, depthwise));
    EXPECT_FALSE(matchesShape(dense, fused));
    EXPECT_FALSE(matchesShape(depthwiseShape(), implicit));
    EXPECT_TRUE(matchesShape(depthwiseShape(), depthwise));
    EXPECT_FALSE(matchesShape(depthwiseShape(), fused));
    EXPECT_TRUE(matchesShape(grouped, implicit));
    EXPECT_FALSE(matchesShape(grouped, depthwise));
    EXPECT_TRUE(matchesShape(grouped, fused));
    EXPECT_TRUE(matchesShape(mfmaShape(), mfma));
    EXPECT_FALSE(matchesShape(grouped, mfma));
    // The dtype is pinned: an fp16 kernel never serves a bf16 graph.
    EXPECT_FALSE(matchesShape(dense, implicit, data_objects::DataType::BFLOAT16));
    EXPECT_FALSE(matchesShape(depthwiseShape(), depthwise, data_objects::DataType::BFLOAT16));
    EXPECT_FALSE(matchesShape(grouped, fused, data_objects::DataType::BFLOAT16));
    // Without the bound token the matcher matches the graph itself, with the same answer.
    const auto fixture = fixtureOf(grouped);
    EXPECT_TRUE(matchesKernel(GFX950_CONV_DGRAD_AOT, fixture.context(), fused));
    // The helpers are never admitted, whatever the graph.
    for(size_t i = 4; i < kernels.size(); ++i)
    {
        EXPECT_FALSE(matchesShape(mfmaShape(), kernels[i])) << kernels[i].name;
        EXPECT_FALSE(matchesShape(dense, kernels[i])) << kernels[i].name;
    }
}

TEST(TestGfx950ConvDgradKernelMatcher, ALabelCarriedInstanceServesAsItsImplicitGemmBase)
{
    // instance_id names a rocKE label (conv_aot::isLabelCarried) and block_q its catalog
    // ordinal: the instance launches as its base, which must be an implicit-GEMM one.
    const auto labelled = [](KernelDefinition kernel, int64_t ordinal) {
        kernel.metadata["instance_id"] = std::string("dgrad-implicit_gemm-test-label");
        kernel.metadata["block_q"] = ordinal;
        return kernel;
    };
    const auto implicit = kernelOf(implicitEntry());
    const auto depthwise = kernelOf(depthwiseEntry(3, 1));
    auto kernels = std::vector<KernelDefinition>{
        implicit, labelled(implicit, 3), labelled(implicit, 0), depthwise, labelled(depthwise, 3)};
    for(const auto* helper : helperEntries())
    {
        kernels.push_back(kernelOf(*helper));
    }
    prepare(kernels);
    const DgradShape dense;
    EXPECT_TRUE(matchesShape(dense, kernels[0]));
    EXPECT_TRUE(matchesShape(dense, kernels[1]));
    EXPECT_EQ(matchesShape(groupedShape(16, 8), kernels[1]),
              matchesShape(groupedShape(16, 8), kernels[0]));
    // No catalog ordinal: not a label-carried instance of any base.
    EXPECT_FALSE(matchesShape(dense, kernels[2]));
    // A direct base is refused: only implicit-GEMM instances are label-carried.
    EXPECT_TRUE(matchesShape(depthwiseShape(), kernels[3]));
    EXPECT_FALSE(matchesShape(depthwiseShape(), kernels[4]));
}

TEST(TestGfx950ConvDgradKernelMatcher, AnMfmaInstanceNeedsItsHelpersInItsOwnPack)
{
    const auto fixture = fixtureOf(mfmaShape());
    const auto bound = matchesGraph(GFX950_CONV_DGRAD_AOT, fixture.context());
    ASSERT_TRUE(bound);
    // The c4k320 rows split K over two waves: they read the reorganized weights, so the
    // pipeline runs the transpose and the reorganize of its fold_k32.
    const auto& coalesced = variantEntry(
        "grouped_dgrad_mfma", [](const catalog::Entry& e) { return e.integer("waves_k") > 1; });
    const auto fold = coalesced.integer("fold_k32");
    const auto helpersOf
        = [&](uint8_t pack, bool transpose, bool reorganize, int64_t reorganizeFold) {
              std::vector<KernelDefinition> kernels{kernelOf(coalesced, pack)};
              for(const auto* helper : helperEntries())
              {
                  const auto& variant = helper->text("direct_variant");
                  if((variant == "transpose" && transpose)
                     || (variant == "reorganize" && reorganize
                         && helper->integer("fold_k32") == reorganizeFold))
                  {
                      kernels.push_back(kernelOf(*helper, pack));
                  }
                  // A bf16 helper in the same pack is not this fp16 instance's.
                  for(const auto* other : helperEntries("bf16"))
                  {
                      if(other->text("direct_variant") == variant)
                      {
                          kernels.push_back(kernelOf(*other, pack));
                      }
                  }
              }
              prepare(kernels);
              return kernels;
          };
    const auto lonely = helpersOf(7, false, false, fold);
    EXPECT_FALSE(matchesKernel(GFX950_CONV_DGRAD_AOT, fixture.context(), lonely[0], *bound));
    const auto half = helpersOf(8, true, false, fold);
    EXPECT_FALSE(matchesKernel(GFX950_CONV_DGRAD_AOT, fixture.context(), half[0], *bound));
    const auto wrongFold = helpersOf(9, true, true, 1 - fold);
    EXPECT_FALSE(matchesKernel(GFX950_CONV_DGRAD_AOT, fixture.context(), wrongFold[0], *bound));
    const auto full = helpersOf(10, true, true, fold);
    EXPECT_TRUE(matchesKernel(GFX950_CONV_DGRAD_AOT, fixture.context(), full[0], *bound));
    // The runtime-channel pipeline takes the runtime-channel transforms.
    const auto& rtc = variantEntry("dgrad_mfma_rtc");
    std::vector<KernelDefinition> rtcPack{kernelOf(rtc, 11)};
    for(const auto* helper : helperEntries())
    {
        rtcPack.push_back(kernelOf(*helper, 11));
    }
    prepare(rtcPack);
    DgradShape rtcShape = mfmaShape();
    rtcShape.c = 12;
    EXPECT_TRUE(matchesShape(rtcShape, rtcPack[0]));
    std::vector<KernelDefinition> plainHelpers{kernelOf(rtc, 12)};
    for(const auto* helper : helperEntries())
    {
        if(helper->text("direct_variant").find("_rtc") == std::string::npos)
        {
            plainHelpers.push_back(kernelOf(*helper, 12));
        }
    }
    prepare(plainHelpers);
    EXPECT_FALSE(matchesShape(rtcShape, plainHelpers[0]));
}

/// Every served-matrix row a graph can state, in its own dtype: the matcher admits exactly
/// the adapter's instances, scores exactly those, and the other dtype's catalog admits none.
TEST(TestGfx950ConvDgradKernelMatcher, ServesExactlyWhatTheAdapterServesOverTheCatalog)
{
    const std::map<std::string, std::vector<KernelDefinition>> packs{
        {"fp16", catalogPack("fp16", 1)}, {"bf16", catalogPack("bf16", 2)}};
    size_t rows = 0;
    size_t served = 0;
    for(const auto& row : vectors::servedMatrix())
    {
        const auto problem = catalog::toProblem(row.problem);
        if(!dgrad::deriveGeometry(problem))
        {
            // No graph states this problem; GraphMatcher tests cover its refusal.
            EXPECT_EQ(std::string_view(row.served).find('1'), std::string_view::npos);
            continue;
        }
        // Graphs past 2^31 elements take seconds to build here; the geometry test covers them.
        if(dgrad::deriveGeometry(problem)->tensorBytes[2] > dgrad::I32_MAX)
        {
            continue;
        }
        ++rows;
        const std::string dtypeName = row.dtype;
        const auto dtype
            = dtypeName == "fp16" ? data_objects::DataType::HALF : data_objects::DataType::BFLOAT16;
        const auto shape = shapeOf(row.problem);
        const auto fixture = fixtureOf(shape, dtype);
        const auto bound = matchesGraph(GFX950_CONV_DGRAD_AOT, fixture.context());
        ASSERT_TRUE(bound);
        const auto& own = packs.at(dtypeName);
        const auto& other = packs.at(dtypeName == "fp16" ? "bf16" : "fp16");
        for(size_t i = 0; i < own.size(); ++i)
        {
            const bool expected = row.served[i] == '1';
            const bool actual
                = matchesKernel(GFX950_CONV_DGRAD_AOT, fixture.context(), own[i], *bound);
            EXPECT_EQ(actual, expected) << own[i].name << " on " << shape;
            // A served kernel scores, a refused one ranks last.
            const auto score
                = scoreKernel(GFX950_CONV_DGRAD_AOT, fixture.context(), own[i], *bound);
            EXPECT_EQ(score >= 0.0, expected) << own[i].name << " score " << score;
            served += actual ? 1 : 0;
        }
        for(const auto& kernel : other)
        {
            EXPECT_FALSE(matchesKernel(GFX950_CONV_DGRAD_AOT, fixture.context(), kernel, *bound))
                << kernel.name;
        }
    }
    EXPECT_GT(rows, 240U);
    // 20000 was the floor for the pre-prune catalog; the 640 -> 406 instance prune took
    // the real count to 16715, and the brad-corpus reduction (with the depthwise gap
    // additions) to 1760 over 246 rows. A floor below that still catches a
    // served-candidates regression without chasing every catalog-size change.
    EXPECT_GT(served, 1600U);
}

TEST(TestGfx950ConvDgradKernelMatcher, RefusesOutOfContractOrIncompleteMetadata)
{
    const std::vector<std::pair<DgradShape, const catalog::Entry*>> cases{
        {DgradShape{}, &implicitEntry()},
        {depthwiseShape(), &depthwiseEntry(3, 1)},
        {groupedShape(16, 8), &fusedEntry(16)},
        {mfmaShape(), &variantEntry("grouped_dgrad_mfma")}};
    for(const auto& [shape, entry] : cases)
    {
        SCOPED_TRACE(entry->text("direct_variant"));
        const auto fixture = fixtureOf(shape);
        const auto bound = matchesGraph(GFX950_CONV_DGRAD_AOT, fixture.context());
        ASSERT_TRUE(bound);
        std::vector<KernelDefinition> base{kernelOf(*entry, 20)};
        for(const auto* helper : helperEntries())
        {
            base.push_back(kernelOf(*helper, 20));
        }
        prepare(base);
        ASSERT_TRUE(matchesKernel(GFX950_CONV_DGRAD_AOT, fixture.context(), base[0], *bound));
        const bool direct = entry->integer("kernel_family") == 1;
        const std::vector<std::pair<const char*, MetadataValue>> outOfContract{
            {"layout", std::string("NCHW")},
            {"wave_size", int64_t{32}},
            {"kernel_family", int64_t{3}},
            {"kernel_family", int64_t{2}},
            {"kernel_family", int64_t{direct ? 0 : 1}},
            {"kernel_family", std::string("0")},
            {"direct_variant", std::string("std")},
            {"direct_variant", std::string(direct ? "none" : "depthwise_dgrad")},
            {"pipeline", std::string(direct ? "mem" : "direct")},
            {"pipeline", std::string("wavelet")},
            {"epilogue", std::string(direct ? "cshuffle" : "none")},
            {"tile_k", int64_t{direct ? 32 : 0}},
            {"vector_size_a", int64_t{direct ? 1 : 3}},
            {"lds_k_outer", int64_t{2}},
            {"max_sub_gemms", int64_t{direct ? 1024 : 0}},
            {"grouped", int64_t{direct ? 1 : 2}},
            {"filter_h", int64_t{direct ? 5 : 3}},
            {"dilation_w", int64_t{2}},
            {"stride_w", int64_t{direct ? 2 : 1}},
            {"halo_max_wo", int64_t{17}},
            {"fold_k32", int64_t{2}},
            {"persistent_grid", int64_t{2}},
            {"stage_rows", int64_t{2}}};
        for(const auto& [field, value] : outOfContract)
        {
            SCOPED_TRACE(field);
            std::vector<KernelDefinition> kernel{base[0]};
            kernel[0].metadata[field] = value;
            kernel[0].prepared = nullptr;
            prepare(kernel);
            EXPECT_FALSE(
                matchesKernel(GFX950_CONV_DGRAD_AOT, fixture.context(), kernel[0], *bound));
        }
        for(const auto& field : base[0].metadata)
        {
            if(field.first == "instance_id")
            {
                continue; // Tracking only; the launch never reads it.
            }
            SCOPED_TRACE(field.first);
            auto kernel = base[0];
            kernel.metadata.erase(field.first);
            kernel.prepared = nullptr;
            kernel.preparedBy = nullptr;
            EXPECT_FALSE(matchesKernel(GFX950_CONV_DGRAD_AOT, fixture.context(), kernel, *bound));
        }
        auto embedded = base[0];
        embedded.source.kind = KernelSourceKind::EMBEDDED_SOURCE;
        embedded.prepared = nullptr;
        embedded.preparedBy = nullptr;
        EXPECT_FALSE(matchesKernel(GFX950_CONV_DGRAD_AOT, fixture.context(), embedded, *bound));
    }
}

TEST(TestGfx950ConvDgradScore, DirectPipelinesThenMfmaThenImplicitGemmAndRefusalsLast)
{
    auto kernels = catalogPack("fp16", 30);
    const auto& entries = catalog::catalog("fp16");
    // Per family (0 implicit GEMM, 1 a single-kernel direct pipeline, 2 an MFMA pipeline),
    // the (min, max) score of the kernels serving the shape.
    const auto scores = [&](const DgradShape& shape) {
        const auto fixture = fixtureOf(shape);
        const auto bound = matchesGraph(GFX950_CONV_DGRAD_AOT, fixture.context());
        EXPECT_TRUE(bound);
        std::map<int64_t, std::pair<double, double>> range;
        for(size_t i = 0; i < kernels.size(); ++i)
        {
            const auto score
                = scoreKernel(GFX950_CONV_DGRAD_AOT, fixture.context(), kernels[i], *bound);
            if(!matchesKernel(GFX950_CONV_DGRAD_AOT, fixture.context(), kernels[i], *bound))
            {
                EXPECT_EQ(score, -1.0) << kernels[i].name;
                continue;
            }
            const auto& variant = entries[i].text("direct_variant");
            int64_t family = 1;
            if(variant == "none")
            {
                family = 0;
            }
            else if(variant.find("mfma") != std::string::npos)
            {
                family = 2;
            }
            auto [it, inserted] = range.emplace(family, std::make_pair(score, score));
            it->second.first = std::min(it->second.first, score);
            it->second.second = std::max(it->second.second, score);
        }
        return range;
    };
    const auto depthwise = scores(depthwiseShape());
    ASSERT_TRUE(depthwise.count(1));
    EXPECT_GE(depthwise.at(1).first, 3.0);
    const auto grouped = scores(groupedShape(16, 8));
    ASSERT_TRUE(grouped.count(0));
    ASSERT_TRUE(grouped.count(1));
    EXPECT_GT(grouped.at(1).first, grouped.at(0).second);
    EXPECT_GE(grouped.at(0).first, 0.0);
    EXPECT_LT(grouped.at(0).second, 1.01);
    const auto mfma = scores(mfmaShape());
    ASSERT_TRUE(mfma.count(2));
    EXPECT_GE(mfma.at(2).first, 2.0);
    EXPECT_LT(mfma.at(2).second, 3.0);
    EXPECT_GT(mfma.at(2).first, mfma.at(0).second);
}

TEST(TestGfx950ConvDgradDispatch, WorkspaceFollowsThePlanAndPrepareReachesCodeLoading)
{
    auto kernels = std::vector<KernelDefinition>{
        kernelOf(implicitEntry(), 40),
        kernelOf(depthwiseEntry(3, 2), 40),
        kernelOf(variantEntry("grouped_dgrad_mfma",
                              [](const catalog::Entry& e) { return e.integer("waves_k") > 1; }),
                 40),
        kernelOf(fusedEntry(16), 40)};
    for(const auto* helper : helperEntries())
    {
        kernels.push_back(kernelOf(*helper, 40));
    }
    kernels.push_back(tableUploadKernelOf(dgrad::GFX950, 40));
    prepare(kernels);
    const auto& handler = dispatchHandler(GFX950_CONV_DGRAD_AOT);
    const auto reachesLoading =
        [&](const GraphFixture& fixture, const BoundTokens& bound, const KernelDefinition& kernel) {
            try
            {
                // The descriptor names no archive, so loading is the first step that can fail.
                handler.prepare(fixture.context(), bound, kernel);
                ADD_FAILURE() << "preparation loaded a kernel from an empty archive path";
            }
            catch(const std::exception& error)
            {
                const std::string message = error.what();
                EXPECT_EQ(message.find("convolution contract"), std::string::npos) << message;
                EXPECT_EQ(message.find("weight-transform helper"), std::string::npos) << message;
                EXPECT_EQ(message.find("table-upload kernel"), std::string::npos) << message;
            }
        };

    // Implicit GEMM, strided: the record tables live in the caller's workspace, so building
    // and destroying a plan allocates nothing ((22 + 8) * 4 bytes for each of the 2x2 tilde
    // sub-GEMMs).
    DgradShape strided;
    strided.h = strided.w = 15;
    strided.sH = strided.sW = 2;
    const auto stridedFixture = fixtureOf(strided);
    const auto stridedBound = matchesGraph(GFX950_CONV_DGRAD_AOT, stridedFixture.context());
    ASSERT_TRUE(stridedBound);
    EXPECT_EQ(handler.workspaceBytes(stridedFixture.context(), *stridedBound, kernels[0]),
              4U * (22U + 8U) * 4U);
    reachesLoading(stridedFixture, *stridedBound, kernels[0]);
    // Refused before any code loads.
    EXPECT_EQ(handler.workspaceBytes(stridedFixture.context(), *stridedBound, kernels[1]), 0U);
    EXPECT_THROW(handler.prepare(stridedFixture.context(), *stridedBound, kernels[1]),
                 hipdnn_plugin_sdk::HipdnnPluginException);
    EXPECT_THROW(handler.prepare(stridedFixture.context(), *stridedBound, kernels[4]),
                 hipdnn_plugin_sdk::HipdnnPluginException);

    // Depthwise and fused: no workspace.
    DgradShape depthwise = depthwiseShape(64);
    depthwise.h = 29;
    depthwise.w = 27;
    depthwise.sH = depthwise.sW = 2;
    const auto depthwiseFixture = fixtureOf(depthwise);
    const auto depthwiseBound = matchesGraph(GFX950_CONV_DGRAD_AOT, depthwiseFixture.context());
    ASSERT_TRUE(depthwiseBound);
    EXPECT_EQ(handler.workspaceBytes(depthwiseFixture.context(), *depthwiseBound, kernels[1]), 0U);
    reachesLoading(depthwiseFixture, *depthwiseBound, kernels[1]);
    const auto fusedFixture = fixtureOf(groupedShape(16, 8));
    const auto fusedBound = matchesGraph(GFX950_CONV_DGRAD_AOT, fusedFixture.context());
    ASSERT_TRUE(fusedBound);
    EXPECT_EQ(handler.workspaceBytes(fusedFixture.context(), *fusedBound, kernels[3]), 0U);
    reachesLoading(fusedFixture, *fusedBound, kernels[3]);

    // MFMA with the reorganize step: ws_t, then ws_coa at ws_t rounded up to 256.
    const auto mfmaFixture = fixtureOf(mfmaShape());
    const auto mfmaBound = matchesGraph(GFX950_CONV_DGRAD_AOT, mfmaFixture.context());
    ASSERT_TRUE(mfmaBound);
    EXPECT_EQ(handler.workspaceBytes(mfmaFixture.context(), *mfmaBound, kernels[2]),
              23040U + 92160U);
    reachesLoading(mfmaFixture, *mfmaBound, kernels[2]);
    // The same instance on a grouped graph is served too: both workspaces scale with groups.
    auto grouped = mfmaShape();
    grouped.c *= 2;
    grouped.k *= 2;
    grouped.groups = 2;
    const auto groupedFixture = fixtureOf(grouped);
    const auto groupedBound = matchesGraph(GFX950_CONV_DGRAD_AOT, groupedFixture.context());
    ASSERT_TRUE(groupedBound);
    EXPECT_EQ(handler.workspaceBytes(groupedFixture.context(), *groupedBound, kernels[2]),
              2U * (23040U + 92160U));
    reachesLoading(groupedFixture, *groupedBound, kernels[2]);
    // Bindings other than the graph matcher's are refused.
    auto otherBound = *mfmaBound;
    otherBound[std::string(GFX950_CONV_DGRAD_AOT.outputToken)] = int64_t{7};
    EXPECT_THROW(handler.prepare(mfmaFixture.context(), otherBound, kernels[2]),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

/// An operand the graph holds NCHW runs through an NHWC copy in the caller's workspace,
/// after the plan's own regions, each copy aligned to 256 bytes; a kernel serves such a
/// graph only where its engine ships the transposes in the kernel's archive. The plan
/// itself is the NHWC one.
TEST(TestGfx950ConvDgradDispatch, NchwOperandsRunThroughNhwcCopiesInTheWorkspace)
{
    // A process-wide registry files transposes by archive: this test's own.
    const std::string archive = "test_gfx950_conv_dgrad_nchw.kpack";
    auto kernels = std::vector<KernelDefinition>{kernelOf(implicitEntry(), 60),
                                                 kernelOf(depthwiseEntry(3, 2), 60),
                                                 tableUploadKernelOf(dgrad::GFX950, 60)};
    for(auto& kernel : kernels)
    {
        kernel.source.library = archive;
    }
    prepare(kernels);
    const auto& handler = dispatchHandler(GFX950_CONV_DGRAD_AOT);
    const auto nchwSpec = [](const DgradShape& shape, std::array<bool, 3> layouts) {
        auto spec = graphSpec(shape);
        for(size_t i = 0; i < layouts.size(); ++i)
        {
            if(layouts[i])
            {
                const auto& dims = spec.tensors[i].dims;
                spec.tensors[i].strides = nchw(dims[0], dims[1], dims[2], dims[3]).strides;
            }
        }
        return spec;
    };

    // Depthwise 29x27, stride 2: dY 2x64x15x14 (53760 bytes), W 64x1x3x3 (1152), dX
    // 2x64x29x27 (200448); the direct plan has no workspace of its own.
    DgradShape depthwise = depthwiseShape(64);
    depthwise.h = 29;
    depthwise.w = 27;
    depthwise.sH = depthwise.sW = 2;
    const GraphFixture fixture(buildGraph(nchwSpec(depthwise, {true, true, true})),
                               gfx950Properties());
    const auto bound = matchesGraph(GFX950_CONV_DGRAD_AOT, fixture.context());
    ASSERT_TRUE(bound);
    // No transpose in the kernel's archive yet: not served.
    EXPECT_FALSE(matchesKernel(GFX950_CONV_DGRAD_AOT, fixture.context(), kernels[1], *bound));
    EXPECT_EQ(handler.workspaceBytes(fixture.context(), *bound, kernels[1]), 0U);
    EXPECT_THROW(handler.prepare(fixture.context(), *bound, kernels[1]),
                 hipdnn_plugin_sdk::HipdnnPluginException);

    std::vector<KernelDefinition> transposes;
    for(const int64_t width : {1, 2, 4, 8})
    {
        transposes.push_back(nchwTransposeKernelOf(dgrad::GFX950, 60, width, archive));
    }
    prepare(transposes);
    EXPECT_TRUE(matchesKernel(GFX950_CONV_DGRAD_AOT, fixture.context(), kernels[1], *bound));
    // dY at 0, then dX at 53760. A depthwise filter [64, 1, 3, 3] is the same bytes in KCYX
    // and KYXC, so it needs no copy.
    EXPECT_EQ(handler.workspaceBytes(fixture.context(), *bound, kernels[1]), 53760U + 200448U);
    try
    {
        handler.prepare(fixture.context(), *bound, kernels[1]);
        ADD_FAILURE() << "preparation loaded a kernel from a missing archive";
    }
    catch(const std::exception& error)
    {
        // The contract checks passed; the convolution kernel's own load is what fails,
        // ahead of the transposes (TestConvNchwTranspose prepares those).
        const std::string message = error.what();
        EXPECT_EQ(message.find("convolution contract"), std::string::npos) << message;
    }

    // Implicit GEMM, strided, KCYX W and NCHW dX: its 480 bytes of record tables, then W's
    // copy (32x32x3x3, 18432 bytes) at 512, then dX's (2x32x15x15, 28800 bytes) at 18944.
    DgradShape strided;
    strided.h = strided.w = 15;
    strided.sH = strided.sW = 2;
    const GraphFixture stridedFixture(buildGraph(nchwSpec(strided, {false, true, true})),
                                      gfx950Properties());
    const auto stridedBound = matchesGraph(GFX950_CONV_DGRAD_AOT, stridedFixture.context());
    ASSERT_TRUE(stridedBound);
    EXPECT_EQ(handler.workspaceBytes(stridedFixture.context(), *stridedBound, kernels[0]),
              18944U + 28800U);
    // The same graph in NHWC needs only the tables.
    const auto nhwcFixture = fixtureOf(strided);
    const auto nhwcBound = matchesGraph(GFX950_CONV_DGRAD_AOT, nhwcFixture.context());
    ASSERT_TRUE(nhwcBound);
    EXPECT_EQ(handler.workspaceBytes(nhwcFixture.context(), *nhwcBound, kernels[0]), 480U);
}

/// An implicit-GEMM plan writes its record tables with its engine's table-upload kernel:
/// the instance still matches without one (the kernel ships beside every implicit-GEMM
/// one), but preparation refuses before any code loads. The table-upload kernel is
/// looked up by archive and dispatch, so an instance of another dispatch finds none.
TEST(TestGfx950ConvDgradDispatch, ImplicitGemmPreparationRequiresTheTableUploadKernel)
{
    auto implicit = kernelOf(implicitEntry(), 41);
    implicit.dispatchId = idOf(0xFEEDU, 41);
    auto kernels = std::vector<KernelDefinition>{implicit};
    prepare(kernels);
    const auto& handler = dispatchHandler(GFX950_CONV_DGRAD_AOT);

    DgradShape strided;
    strided.h = strided.w = 15;
    strided.sH = strided.sW = 2;
    const auto fixture = fixtureOf(strided);
    const auto bound = matchesGraph(GFX950_CONV_DGRAD_AOT, fixture.context());
    ASSERT_TRUE(bound);
    EXPECT_TRUE(matchesKernel(GFX950_CONV_DGRAD_AOT, fixture.context(), kernels[0], *bound));
    try
    {
        handler.prepare(fixture.context(), *bound, kernels[0]);
        ADD_FAILURE() << "an implicit-GEMM plan prepared without a table-upload kernel";
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& error)
    {
        EXPECT_NE(std::string(error.what()).find("table-upload kernel"), std::string::npos)
            << error.what();
    }
}

#ifdef HIPKERNELPROVIDER_PRODUCT_DESCRIPTOR_RELDIR
namespace shipped = hip_kernel_provider::kernel_ingestor_engine::conv_aot_shipped_catalog;

/// The shipped bundle's state manager, built once, or null when it is not staged.
const shipped::StateManager* shippedManager(std::vector<std::string>* knobs = nullptr)
{
    const auto& loaded = shipped::shippedCatalog(
        "gfx950", GFX950_CONV_DGRAD_AOT.engineName, "gfx950_conv_dgrad_aot");
    if(knobs != nullptr)
    {
        *knobs = loaded.knobs;
    }
    return loaded.manager.get();
}

const std::string NOT_STAGED = shipped::notStaged("gfx950", GFX950_CONV_DGRAD_AOT.engineName);

TEST(TestGfx950ConvDgradCatalog, EveryGraphsCandidatesHaveDistinctKnobTuples)
{
    std::vector<std::string> knobs;
    const auto* manager = shippedManager(&knobs);
    if(manager == nullptr)
    {
        GTEST_SKIP() << NOT_STAGED;
    }
    ASSERT_EQ(knobs.size(), 49U);
    const auto catalogPacks = shipped::catalogShardPackIds("gfx950", "gfx950_conv_dgrad_aot");
    ASSERT_FALSE(catalogPacks.empty());
    // Per dtype, in served-matrix order: whether each catalog instance's kernel id is in the
    // cold-refusal table.
    const auto kernelIds = shipped::catalogKernelIdsByInstance("gfx950", "gfx950_conv_dgrad_aot");
    const auto& refused
        = hip_kernel_provider::kernel_ingestor_engine::conv_cold_refusal::refusedIds();
    std::map<std::string, std::vector<bool>> refusedByDtype;
    for(const auto& instance : vectors::catalogInstances())
    {
        const std::string_view fields = instance.fields;
        const std::string_view key = "instance_id=";
        auto begin = fields.find(key);
        bool isRefused = false;
        if(begin != std::string_view::npos)
        {
            begin += key.size();
            const auto end = fields.find(';', begin);
            const auto found = kernelIds.find(std::string(fields.substr(
                begin, end == std::string_view::npos ? std::string_view::npos : end - begin)));
            isRefused = found != kernelIds.end() && refused.count(found->second) != 0;
        }
        refusedByDtype[instance.dtype].push_back(isRefused);
    }

    // Each served-matrix problem a graph can state, in its own dtype: the candidate set is
    // what the real matchers, the shipped metadata (with its KMD defaults) and the helper
    // lookup admit, and its size is the adapter's count.
    size_t graphs = 0;
    size_t candidates = 0;
    for(const auto& row : vectors::servedMatrix())
    {
        const auto shape = shapeOf(row.problem);
        const auto geometry = dgrad::deriveGeometry(catalog::toProblem(row.problem));
        if(!geometry || geometry->tensorBytes[2] > dgrad::I32_MAX)
        {
            continue;
        }
        const auto expected = static_cast<size_t>(
            std::count(row.served, row.served + std::string_view(row.served).size(), '1'));
        const std::string dtypeName = row.dtype;
        const auto dtype
            = dtypeName == "fp16" ? data_objects::DataType::HALF : data_objects::DataType::BFLOAT16;
        const auto fixture = fixtureOf(shape, dtype);
        const auto shipped = manager->unsortedCatalog(fixture.context());
        // The served matrix counts the catalog shards; the label-carried packs add to them.
        // On 3x3 stride-1 graphs the candidate filter also drops the cold-refusal table's
        // ids, so the catalog share can fall short of the matrix by the refused ids among
        // this graph's served catalog instances.
        const auto fromCatalog = static_cast<size_t>(
            std::count_if(shipped.entries.begin(), shipped.entries.end(), [&](const auto* kernel) {
                return catalogPacks.count(kernel->packId) != 0;
            }));
        const bool refusalScope = shape.y == 3 && shape.x == 3 && shape.sH == 1 && shape.sW == 1
                                  && shape.dH == 1 && shape.dW == 1;
        EXPECT_LE(fromCatalog, expected) << shape;
        size_t refusedServed = 0;
        if(refusalScope)
        {
            const auto& flags = refusedByDtype[dtypeName];
            const std::string_view served = row.served;
            for(size_t i = 0; i < served.size() && i < flags.size(); ++i)
            {
                refusedServed += (served[i] == '1' && flags[i]) ? 1 : 0;
            }
        }
        EXPECT_GE(fromCatalog + refusedServed, expected) << shape;
        std::set<std::vector<int64_t>> tuples;
        for(const auto& kernel : shipped.entries)
        {
            EXPECT_EQ(std::get<std::string>(kernel->metadata.at("dtype")), dtypeName);
            EXPECT_NE(std::get<int64_t>(kernel->metadata.at("kernel_family")), 2) << kernel->name;
            std::vector<int64_t> tuple;
            for(const auto& knob : knobs)
            {
                const auto ordinal = manager->knobOrdinal(knob, kernel->metadata.at(knob));
                ASSERT_TRUE(ordinal) << knob;
                tuple.push_back(*ordinal);
            }
            EXPECT_TRUE(tuples.insert(tuple).second)
                << kernel->name << " repeats another candidate's knob tuple";
        }
        ++graphs;
        candidates += shipped.entries.size();
    }
    EXPECT_GT(graphs, 240U);
    // See ServesExactlyWhatTheAdapterServesOverTheCatalog: 20000 was the pre-prune floor;
    // the 640 -> 406 instance prune took the real count to 16715, the brad-corpus
    // reduction (with the depthwise gap additions) to 2404 over 246 graphs.
    EXPECT_GT(candidates, 2200U);
}

TEST(TestGfx950ConvDgradCatalog, ShippedKernelsMatchThePacksSignaturesAndLoad)
{
    // One shipped kernel of each family through prepare(): requireSignatureMatch compares
    // the ABI this pack marshals (names, kinds, sizes) with what hkp_pack recorded, before
    // any device is needed; with a gfx950 device the code objects then load, the MFMA
    // instance's transpose and reorganize helpers and implicit GEMM's table-upload kernel
    // too.
    const auto* manager = shippedManager();
    if(manager == nullptr)
    {
        GTEST_SKIP() << NOT_STAGED;
    }
    DgradShape strided;
    strided.h = strided.w = 15;
    strided.sH = strided.sW = 2;
    DgradShape windowed = depthwiseShape(96);
    const auto device = currentDeviceProperties();
    const bool loadable = device.gcnArchName.rfind("gfx950", 0) == 0;
    const auto& handler = dispatchHandler(GFX950_CONV_DGRAD_AOT);
    for(const auto& row : std::vector<std::tuple<DgradShape, int64_t, std::string>>{
            {strided, 0, "none"},
            {depthwiseShape(96), 1, "depthwise_dgrad"},
            {windowed, 1, "depthwise_dgrad_win"},
            {groupedShape(16, 8), 1, "grouped_dgrad_fused"},
            {groupedShape(4, 64), 1, "grouped_dgrad_4c"},
            {mfmaShape(), 1, "grouped_dgrad_mfma"}})
    {
        const auto& shape = std::get<0>(row);
        const auto family = std::get<1>(row);
        const auto& variant = std::get<2>(row);
        SCOPED_TRACE(variant);
        const GraphFixture fixture(buildGraph(graphSpec(shape)),
                                   loadable ? device : gfx950Properties());
        const auto catalog = manager->unsortedCatalog(fixture.context());
        const auto kernel = std::find_if(
            catalog.entries.begin(), catalog.entries.end(), [&](const auto& candidate) {
                return std::get<int64_t>(candidate->metadata.at("kernel_family")) == family
                       && std::get<std::string>(candidate->metadata.at("direct_variant"))
                              == variant;
            });
        ASSERT_NE(kernel, catalog.entries.end());
        const auto bound = matchesGraph(GFX950_CONV_DGRAD_AOT, fixture.context());
        ASSERT_TRUE(bound);
        shipped::expectPreparesOnItsDeviceOnly(handler,
                                               fixture.context(),
                                               *bound,
                                               **kernel,
                                               loadable,
                                               {"is packaged with arguments",
                                                "convolution contract",
                                                "weight-transform helper",
                                                "table-upload kernel"});
    }
}
#endif

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
