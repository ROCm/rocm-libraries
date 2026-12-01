// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_flatbuffers_sdk/utilities/Uuid.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/NativeHooks.hpp>

#include "engines/kernel_ingestor_engine/packs/ConvDepthwiseGenericDetail.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/ConvFwdTestGraphs.hpp"

/**
 * @file TestConvDepthwiseGenericPack.cpp
 * @brief The generic depthwise forward pack's graph matcher, token binding, kernel matcher
 *        and variant score. CPU only: the cases never compile or launch the kernel.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using hipdnn_plugin_sdk::ingestor::BoundTokens;
using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::MatchContext;
using hipdnn_plugin_sdk::ingestor::tryGetBoundInt;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;

constexpr PackSymbols CONV_DEPTHWISE_GENERIC{"hipkernel:CONV_DEPTHWISE_GENERIC_FWD",
                                             "hipkernel.conv_depthwise_generic_fwd.graph_match",
                                             "",
                                             "hipkernel.conv_depthwise_generic.kernel_match",
                                             "hipkernel.conv_depthwise_generic.score",
                                             "hipkernel.conv_depthwise_generic.dispatch",
                                             "conv_depthwise_generic.in.uid",
                                             "conv_depthwise_generic.filter.uid",
                                             "conv_depthwise_generic.out.uid"};

/// One 2D depthwise forward problem: x is n x c x hi x wi, w is c x 1 x kh x kw.
struct DepthwiseShape
{
    int64_t n;
    int64_t c;
    int64_t hi;
    int64_t wi;
    int64_t kh;
    int64_t kw;
    int64_t sh = 1;
    int64_t sw = 1;
    int64_t dh = 1;
    int64_t dw = 1;
    int64_t ph = 0;
    int64_t pw = 0;

    int64_t ho() const
    {
        return (hi + 2 * ph - dh * (kh - 1) - 1) / sh + 1;
    }

    int64_t wo() const
    {
        return (wi + 2 * pw - dw * (kw - 1) - 1) / sw + 1;
    }
};

// The shapes the MIOpen solver's own tests run (ROCm/rocm-libraries#13683).
const std::vector<DepthwiseShape>& solverShapes()
{
    static const std::vector<DepthwiseShape> s_shapes{
        {3, 13, 24, 24, 3, 3, 1, 1, 1, 1, 1, 1},
        {2, 5, 19, 19, 5, 5, 1, 1, 1, 1, 2, 2},
        {1, 8, 28, 28, 3, 3, 2, 2, 1, 1, 0, 0},
        {2, 5, 29, 38, 5, 3, 2, 1, 2, 1, 2, 0},
        {64, 64, 9, 9, 7, 7, 1, 1, 1, 1, 3, 3},
        {1, 2, 6, 700, 5, 5, 1, 1, 1, 1, 2, 2},
        {1, 1, 113, 113, 15, 15, 1, 1, 8, 8, 0, 0},
    };
    return s_shapes;
}

flatbuffers::FlatBufferBuilder
    buildDepthwiseGraph(const DepthwiseShape& s,
                        data_objects::DataType dataType = data_objects::DataType::HALF,
                        std::optional<data_objects::DataType> wDataType = std::nullopt)
{
    return buildConvFwdGraph(dataType,
                             data_objects::ConvMode::CROSS_CORRELATION,
                             {s.sh, s.sw},
                             {s.dh, s.dw},
                             {s.ph, s.pw},
                             {s.ph, s.pw},
                             {s.n, s.c, s.hi, s.wi},
                             std::vector<int64_t>{s.c, 1, s.kh, s.kw},
                             std::vector<int64_t>{s.n, s.c, s.ho(), s.wo()},
                             wDataType);
}

bool matches(const MatchContext& context)
{
    return matchesGraph(CONV_DEPTHWISE_GENERIC, context).has_value();
}

/// A catalog kernel of this pack, with the metadata its descriptors carry.
KernelDefinition makeDepthwiseKernel(const std::string& dtype,
                                     const std::string& variant,
                                     const std::string& direction = "FWD")
{
    KernelDefinition kernel;
    kernel.kernelId
        = hipdnn_flatbuffers_sdk::utilities::parseUuid("00000000-0000-4000-8000-000000000011");
    kernel.packId
        = hipdnn_flatbuffers_sdk::utilities::parseUuid("00000000-0000-4000-8000-000000000012");
    kernel.dispatchId
        = hipdnn_flatbuffers_sdk::utilities::parseUuid("00000000-0000-4000-8000-000000000013");
    kernel.source.sourceFile = "kernels/ConvDepthwiseGeneric.cpp";
    kernel.source.entryPoint = "ConvDepthwiseGenericFwd";
    kernel.metadata = {{"dtype", dtype}, {"direction", direction}, {"variant", variant}};
    return kernel;
}

std::optional<std::string> boundString(const BoundTokens& bound, std::string_view token)
{
    const auto entry = bound.find(std::string(token));
    if(entry == bound.end())
    {
        return std::nullopt;
    }
    const auto* value = std::get_if<std::string>(&entry->second);
    return value == nullptr ? std::nullopt : std::make_optional(*value);
}

// ---------------------------------------------------------------------------
// Graph matcher: accepted problems
// ---------------------------------------------------------------------------

TEST(TestConvDepthwiseGenericGraphMatcher, AcceptsEverySolverShapeInHalfAndBfloat16)
{
    for(const auto dataType : {data_objects::DataType::HALF, data_objects::DataType::BFLOAT16})
    {
        for(size_t i = 0; i < solverShapes().size(); ++i)
        {
            const GraphFixture fixture(buildDepthwiseGraph(solverShapes()[i], dataType),
                                       gfx950Properties());
            EXPECT_TRUE(matches(fixture.context()))
                << "shape " << i << " dtype " << data_objects::EnumNameDataType(dataType);
        }
    }
}

TEST(TestConvDepthwiseGenericGraphMatcher, AcceptsAGfx950ArchWithFeatureSuffix)
{
    const GraphFixture fixture(buildDepthwiseGraph(solverShapes()[0]),
                               gfx950Properties("gfx950:sramecc+:xnack-"));

    EXPECT_TRUE(matches(fixture.context()));
}

// ---------------------------------------------------------------------------
// Graph matcher: refused problems
// ---------------------------------------------------------------------------

TEST(TestConvDepthwiseGenericGraphMatcher, RefusesOtherArchitectures)
{
    for(const char* arch : {"gfx942", "gfx9500", "gfx1250"})
    {
        const GraphFixture fixture(buildDepthwiseGraph(solverShapes()[0]), gfx950Properties(arch));
        EXPECT_FALSE(matches(fixture.context())) << arch;
    }
}

TEST(TestConvDepthwiseGenericGraphMatcher, RefusesFloat32)
{
    const GraphFixture fixture(
        buildDepthwiseGraph(solverShapes()[0], data_objects::DataType::FLOAT), gfx950Properties());

    EXPECT_FALSE(matches(fixture.context()));
}

TEST(TestConvDepthwiseGenericGraphMatcher, RefusesMixedOperandTypes)
{
    const GraphFixture fixture(buildDepthwiseGraph(solverShapes()[0],
                                                   data_objects::DataType::HALF,
                                                   data_objects::DataType::BFLOAT16),
                               gfx950Properties());

    EXPECT_FALSE(matches(fixture.context()));
}

TEST(TestConvDepthwiseGenericGraphMatcher, RefusesConvolutionMode)
{
    const GraphFixture fixture(buildConvFwdGraph(data_objects::DataType::HALF,
                                                 data_objects::ConvMode::CONVOLUTION,
                                                 {1, 1},
                                                 {1, 1},
                                                 {1, 1},
                                                 {1, 1},
                                                 {1, 4, 8, 8},
                                                 std::vector<int64_t>{4, 1, 3, 3},
                                                 std::vector<int64_t>{1, 4, 8, 8}),
                               gfx950Properties());

    EXPECT_FALSE(matches(fixture.context()));
}

TEST(TestConvDepthwiseGenericGraphMatcher, RefusesAsymmetricPadding)
{
    const GraphFixture fixture(buildConvFwdGraph(data_objects::DataType::HALF,
                                                 data_objects::ConvMode::CROSS_CORRELATION,
                                                 {1, 1},
                                                 {1, 1},
                                                 {1, 1},
                                                 {0, 0},
                                                 {1, 4, 8, 8},
                                                 std::vector<int64_t>{4, 1, 3, 3},
                                                 std::vector<int64_t>{1, 4, 7, 7}),
                               gfx950Properties());

    EXPECT_FALSE(matches(fixture.context()));
}

TEST(TestConvDepthwiseGenericGraphMatcher, RefusesDenseAndGroupedFilters)
{
    // Dense: every output channel reads every input channel.
    const GraphFixture dense(buildConvFwdGraph(data_objects::DataType::HALF,
                                               data_objects::ConvMode::CROSS_CORRELATION,
                                               {1, 1},
                                               {1, 1},
                                               {0, 0},
                                               {0, 0},
                                               {1, 4, 8, 8},
                                               std::vector<int64_t>{4, 4, 3, 3},
                                               std::vector<int64_t>{1, 4, 6, 6}),
                             gfx950Properties());
    EXPECT_FALSE(matches(dense.context()));

    // Two channels per group.
    const GraphFixture grouped(buildConvFwdGraph(data_objects::DataType::HALF,
                                                 data_objects::ConvMode::CROSS_CORRELATION,
                                                 {1, 1},
                                                 {1, 1},
                                                 {0, 0},
                                                 {0, 0},
                                                 {1, 4, 8, 8},
                                                 std::vector<int64_t>{4, 2, 3, 3},
                                                 std::vector<int64_t>{1, 4, 6, 6}),
                               gfx950Properties());
    EXPECT_FALSE(matches(grouped.context()));

    // Channel multiplier 2: two filters per input channel.
    const GraphFixture multiplier(buildConvFwdGraph(data_objects::DataType::HALF,
                                                    data_objects::ConvMode::CROSS_CORRELATION,
                                                    {1, 1},
                                                    {1, 1},
                                                    {0, 0},
                                                    {0, 0},
                                                    {1, 4, 8, 8},
                                                    std::vector<int64_t>{8, 1, 3, 3},
                                                    std::vector<int64_t>{1, 8, 6, 6}),
                                  gfx950Properties());
    EXPECT_FALSE(matches(multiplier.context()));
}

TEST(TestConvDepthwiseGenericGraphMatcher, RefusesFilterStrideAndDilationAboveTheKernelLimits)
{
    // Each just past one limit: filter 15, stride 8, dilation 8.
    const std::vector<DepthwiseShape> outside{
        {1, 2, 40, 40, 16, 3},
        {1, 2, 40, 40, 3, 16},
        {1, 2, 40, 40, 3, 3, 9, 1},
        {1, 2, 40, 40, 3, 3, 1, 9},
        {1, 2, 40, 40, 3, 3, 1, 1, 9, 1},
        {1, 2, 40, 40, 3, 3, 1, 1, 1, 9},
    };
    for(size_t i = 0; i < outside.size(); ++i)
    {
        const GraphFixture fixture(buildDepthwiseGraph(outside[i]), gfx950Properties());
        EXPECT_FALSE(matches(fixture.context())) << "case " << i;
    }

    // At the limits.
    const GraphFixture atLimits(buildDepthwiseGraph({1, 2, 200, 200, 15, 15, 8, 8, 8, 8}),
                                gfx950Properties());
    EXPECT_TRUE(matches(atLimits.context()));
}

TEST(TestConvDepthwiseGenericGraphMatcher, RefusesAPlaneAboveThirtyTwoBits)
{
    // 46341 * 46341 input elements in one plane is past INT32_MAX.
    const GraphFixture fixture(buildDepthwiseGraph({1, 1, 46341, 46341, 1, 1}), gfx950Properties());

    EXPECT_FALSE(matches(fixture.context()));
}

TEST(TestConvDepthwiseGenericGraphMatcher, RefusesAnOutputShapeThatDisagreesWithTheGeometry)
{
    const GraphFixture fixture(buildConvFwdGraph(data_objects::DataType::HALF,
                                                 data_objects::ConvMode::CROSS_CORRELATION,
                                                 {1, 1},
                                                 {1, 1},
                                                 {1, 1},
                                                 {1, 1},
                                                 {1, 4, 8, 8},
                                                 std::vector<int64_t>{4, 1, 3, 3},
                                                 std::vector<int64_t>{1, 4, 6, 6}),
                               gfx950Properties());

    EXPECT_FALSE(matches(fixture.context()));
}

TEST(TestConvDepthwiseGenericGraphMatcher, RefusesNonPackedInput)
{
    const GraphFixture fixture(buildConvFwdGraph(data_objects::DataType::HALF,
                                                 data_objects::ConvMode::CROSS_CORRELATION,
                                                 {1, 1},
                                                 {1, 1},
                                                 {0, 0},
                                                 {0, 0},
                                                 {1, 4, 8, 8},
                                                 std::vector<int64_t>{4, 1, 3, 3},
                                                 std::vector<int64_t>{1, 4, 6, 6},
                                                 std::nullopt,
                                                 // NHWC strides on NCHW dims.
                                                 std::vector<int64_t>{256, 1, 32, 4}),
                               gfx950Properties());

    EXPECT_FALSE(matches(fixture.context()));
}

// ---------------------------------------------------------------------------
// Token binding
// ---------------------------------------------------------------------------

TEST(TestConvDepthwiseGenericBinding, BindsOperandsTypeDirectionAndFlops)
{
    // x 2x5x19x19, 5x5 filter, padding 2: y is 2x5x19x19.
    const GraphFixture fixture(
        buildDepthwiseGraph(solverShapes()[1], data_objects::DataType::BFLOAT16),
        gfx950Properties());

    const auto bound = matchesGraph(CONV_DEPTHWISE_GENERIC, fixture.context());
    ASSERT_TRUE(bound.has_value());

    EXPECT_EQ(tryGetBoundInt(*bound, CONV_DEPTHWISE_GENERIC.inputAToken), CONV_X_UID);
    EXPECT_EQ(tryGetBoundInt(*bound, CONV_DEPTHWISE_GENERIC.inputBToken), CONV_W_UID);
    EXPECT_EQ(tryGetBoundInt(*bound, CONV_DEPTHWISE_GENERIC.outputToken), CONV_Y_UID);
    EXPECT_EQ(boundString(*bound, "conv_depthwise_generic.dtype"), "BFLOAT16");
    EXPECT_EQ(boundString(*bound, "conv_depthwise_generic.direction"), "FWD");
    EXPECT_EQ(tryGetBoundInt(*bound, "conv_depthwise_generic.flops"),
              int64_t{2} * 2 * 5 * 19 * 19 * 5 * 5);
}

// ---------------------------------------------------------------------------
// Kernel matcher and variant score
// ---------------------------------------------------------------------------

TEST(TestConvDepthwiseGenericKernelMatcher, AdmitsOnlyKernelsOfTheGraphTypeAndDirection)
{
    const GraphFixture fixture(buildDepthwiseGraph(solverShapes()[0]), gfx950Properties());
    const auto context = fixture.context();

    EXPECT_TRUE(
        matchesKernel(CONV_DEPTHWISE_GENERIC, context, makeDepthwiseKernel("HALF", "direct")));
    EXPECT_TRUE(matchesKernel(CONV_DEPTHWISE_GENERIC, context, makeDepthwiseKernel("HALF", "lds")));
    EXPECT_FALSE(
        matchesKernel(CONV_DEPTHWISE_GENERIC, context, makeDepthwiseKernel("BFLOAT16", "direct")));
    EXPECT_FALSE(matchesKernel(
        CONV_DEPTHWISE_GENERIC, context, makeDepthwiseKernel("HALF", "direct", "BWD")));
    EXPECT_FALSE(
        matchesKernel(CONV_DEPTHWISE_GENERIC, context, makeDepthwiseKernel("HALF", "other")));
}

TEST(TestConvDepthwiseGenericKernelMatcher, RefusesAKernelWithoutVariantMetadata)
{
    const GraphFixture fixture(buildDepthwiseGraph(solverShapes()[0]), gfx950Properties());
    auto kernel = makeDepthwiseKernel("HALF", "direct");
    kernel.metadata.erase("variant");

    EXPECT_FALSE(matchesKernel(CONV_DEPTHWISE_GENERIC, fixture.context(), kernel));
    EXPECT_EQ(scoreKernel(CONV_DEPTHWISE_GENERIC, fixture.context(), kernel), 0.0);
}

TEST(TestConvDepthwiseGenericScore, ScoresExactlyOneVariantPerSolverShape)
{
    for(size_t i = 0; i < solverShapes().size(); ++i)
    {
        const GraphFixture fixture(buildDepthwiseGraph(solverShapes()[i]), gfx950Properties());
        const auto direct = scoreKernel(
            CONV_DEPTHWISE_GENERIC, fixture.context(), makeDepthwiseKernel("HALF", "direct"));
        const auto lds = scoreKernel(
            CONV_DEPTHWISE_GENERIC, fixture.context(), makeDepthwiseKernel("HALF", "lds"));
        EXPECT_EQ(direct + lds, 1.0) << "shape " << i;
    }
}

TEST(TestConvDepthwiseGenericScore, PrefersDirectForASmallThreeByThreeProblem)
{
    // 3x13x24x24 with a 3x3 filter: the solver reads through the cache.
    const GraphFixture fixture(buildDepthwiseGraph(solverShapes()[0]), gfx950Properties());

    EXPECT_EQ(scoreKernel(
                  CONV_DEPTHWISE_GENERIC, fixture.context(), makeDepthwiseKernel("HALF", "direct")),
              1.0);
    EXPECT_EQ(
        scoreKernel(CONV_DEPTHWISE_GENERIC, fixture.context(), makeDepthwiseKernel("HALF", "lds")),
        0.0);
}

TEST(TestConvDepthwiseGenericScore, PrefersLdsForASevenBySevenFilter)
{
    // 64x64x9x9 with a 7x7 filter: 49 taps per output, so the solver stages the input in LDS.
    const GraphFixture fixture(buildDepthwiseGraph(solverShapes()[4]), gfx950Properties());

    EXPECT_EQ(
        scoreKernel(CONV_DEPTHWISE_GENERIC, fixture.context(), makeDepthwiseKernel("HALF", "lds")),
        1.0);
    EXPECT_EQ(scoreKernel(
                  CONV_DEPTHWISE_GENERIC, fixture.context(), makeDepthwiseKernel("HALF", "direct")),
              0.0);
}

// ---------------------------------------------------------------------------
// Launch rules (host arithmetic only)
// ---------------------------------------------------------------------------

namespace rules = hip_kernel_provider::kernel_ingestor_engine::conv_depthwise_generic::detail;

/// A problem of @p planes planes (n = 1, c = planes) with the given output extents, filter,
/// stride and dilation. The input extents follow from them, with no padding.
rules::DepthwiseArgs makeRuleArgs(int64_t planes,
                                  int64_t ho,
                                  int64_t wo,
                                  int fy,
                                  int fx,
                                  int sh = 1,
                                  int sw = 1,
                                  int dh = 1,
                                  int dw = 1)
{
    rules::DepthwiseArgs a;
    a.n = 1;
    a.c = static_cast<int>(planes);
    a.ho = static_cast<int>(ho);
    a.wo = static_cast<int>(wo);
    a.kh = fy;
    a.kw = fx;
    a.sh = sh;
    a.sw = sw;
    a.dh = dh;
    a.dw = dw;
    a.hi = static_cast<int>((ho - 1) * sh + int64_t{fy - 1} * dh + 1);
    a.wi = static_cast<int>((wo - 1) * sw + int64_t{fx - 1} * dw + 1);
    return a;
}

std::string describeRuleArgs(const rules::DepthwiseArgs& a, bool useLds)
{
    return std::string(useLds ? "lds" : "direct") + " planes=" + std::to_string(int64_t{a.n} * a.c)
           + " ho=" + std::to_string(a.ho) + " wo=" + std::to_string(a.wo)
           + " filter=" + std::to_string(a.kh) + "x" + std::to_string(a.kw)
           + " stride=" + std::to_string(a.sh) + "x" + std::to_string(a.sw)
           + " dilation=" + std::to_string(a.dh) + "x" + std::to_string(a.dw);
}

/// The invariants the kernel relies on, as a list of the ones @p cfg breaks (empty when it
/// keeps them all). The LDS pitch and tile rules are the ones ConvDepthwiseGeneric.cpp states
/// as its host contract.
std::string configViolations(const rules::DepthwiseArgs& a, const rules::GenericConfig& cfg)
{
    std::string broken;
    const auto require = [&](bool holds, const char* rule) {
        if(!holds)
        {
            broken += std::string(rule) + "; ";
        }
    };
    const int64_t planes = int64_t{a.n} * a.c;

    require(cfg.vo == 2 || cfg.vo == 4 || cfg.vo == 8, "vo is 2, 4 or 8");
    require(cfg.grid >= 1 && cfg.grid * rules::BLOCK_SIZE <= rules::INT_LIMIT,
            "grid * BLOCK_SIZE <= INT32_MAX");
    if(!cfg.useLds)
    {
        require(cfg.strips >= 1 && int64_t{cfg.strips} * cfg.vo >= a.wo, "strips * vo >= wo");
        require(cfg.grid * rules::BLOCK_SIZE >= planes * a.ho * cfg.strips,
                "grid covers every strip");
        return broken;
    }

    const int64_t cols = int64_t{cfg.tileW - 1} * a.sw + int64_t{a.kw - 1} * a.dw + 1;
    const int64_t strip = (cfg.tileW / cfg.vo - 1) * int64_t{cfg.vo} * a.sw
                          + rules::span4(cfg.vo, a.sw, a.kw, a.dw);
    const int64_t inRows = int64_t{cfg.tileH - 1} * a.sh + int64_t{a.kh - 1} * a.dh + 1;
    const int64_t ldsNeed = cfg.tilePlanes * (inRows * cfg.ldsPitch + int64_t{a.kh} * a.kw);

    require(cfg.tileW >= cfg.vo && cfg.tileW % cfg.vo == 0, "tileW % vo == 0");
    require(cfg.tileH >= 1 && cfg.tilePlanes >= 1, "tileH and tilePlanes >= 1");
    require(cfg.ldsPitch % 4 == 0, "ldsPitch % 4 == 0");
    require(cfg.ldsPitch >= cols, "ldsPitch >= cols");
    require(cfg.ldsPitch >= strip, "ldsPitch >= (tileW / vo - 1) * vo * sw + span4");
    require(ldsNeed <= rules::LDS_FLOATS, "LDS need <= LDS_FLOATS");
    require(int64_t{cfg.tilesW} * cfg.tileW >= a.wo, "tilesW * tileW >= wo");
    require(int64_t{cfg.tilesH} * cfg.tileH >= a.ho, "tilesH * tileH >= ho");
    require(cfg.grid == int64_t{cfg.tilesW} * cfg.tilesH * rules::ceilDiv(planes, cfg.tilePlanes),
            "grid == tilesW * tilesH * plane tiles");
    return broken;
}

TEST(TestConvDepthwiseGenericLaunchRules, EveryConfigKeepsTheKernelsTileAndGridInvariants)
{
    constexpr int MAX_REPORTED = 5;
    int reported = 0;
    std::array<int64_t, 2> checked{};
    for(const int fy : {1, 3, 5, 7, rules::MAX_FILTER})
    {
        for(const int fx : {1, 3, 5, 7, rules::MAX_FILTER})
        {
            for(const int sh : {1, 2, rules::MAX_STRIDE})
            {
                for(const int sw : {1, 2, rules::MAX_STRIDE})
                {
                    for(const int dh : {1, 2})
                    {
                        for(const int dw : {1, 2})
                        {
                            for(const int wo : {1, 8, 9, 16, 17, 31, 32, 33, 64, 1000})
                            {
                                for(const int ho : {1, 7, 64})
                                {
                                    for(const int planes : {1, 64, 4096})
                                    {
                                        const auto a
                                            = makeRuleArgs(planes, ho, wo, fy, fx, sh, sw, dh, dw);
                                        for(const bool useLds : {false, true})
                                        {
                                            const auto cfg = rules::makeGenericConfig(a, useLds);
                                            if(!cfg.has_value())
                                            {
                                                continue;
                                            }
                                            ++checked[useLds ? 1 : 0];
                                            const auto broken = configViolations(a, *cfg);
                                            if(!broken.empty() && reported++ < MAX_REPORTED)
                                            {
                                                ADD_FAILURE() << describeRuleArgs(a, useLds)
                                                              << " breaks: " << broken;
                                            }
                                            EXPECT_EQ(cfg->useLds, useLds);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    // Both variants launched many of the swept problems, so the sweep did check something.
    EXPECT_GT(checked[0], 10000);
    EXPECT_GT(checked[1], 10000);
}

TEST(TestConvDepthwiseGenericLaunchRules, RefusesAnLdsTileThatCannotFitTheLdsBudget)
{
    // 15x15 filter at dilation 8: even a one-row, one-strip tile needs more than LDS_FLOATS.
    const auto a = makeRuleArgs(4, 64, 64, 15, 15, 1, 1, 8, 8);

    EXPECT_FALSE(rules::makeGenericConfig(a, true).has_value());
    EXPECT_TRUE(rules::makeGenericConfig(a, false).has_value());
}

// ---------------------------------------------------------------------------
// Variant heuristic
// ---------------------------------------------------------------------------

TEST(TestConvDepthwiseGenericVariantHeuristic, ReadsThroughTheCacheForRowsOfEightOrFewer)
{
    // A 7x7 filter would otherwise prefer LDS.
    EXPECT_FALSE(rules::genericPrefersLds(makeRuleArgs(64, 64, 8, 7, 7)));
    EXPECT_TRUE(rules::genericPrefersLds(makeRuleArgs(64, 64, 9, 7, 7)));
}

TEST(TestConvDepthwiseGenericVariantHeuristic, SwitchesAtRowWidth33ForA3x3FilterOnABigProblem)
{
    // 2^20 outputs with wo = 32 stays on the direct variant. wo = 33 with 1048608 outputs does
    // not.
    EXPECT_FALSE(rules::genericPrefersLds(makeRuleArgs(1, 32768, 32, 3, 3)));
    EXPECT_TRUE(rules::genericPrefersLds(makeRuleArgs(1, 31776, 33, 3, 3)));
}

TEST(TestConvDepthwiseGenericVariantHeuristic, SwitchesAtTenTapsOnASmallProblem)
{
    // wo = 64 and 4096 outputs: up to 9 taps stay direct, 10 taps stage in LDS.
    EXPECT_FALSE(rules::genericPrefersLds(makeRuleArgs(1, 64, 64, 3, 3)));
    EXPECT_FALSE(rules::genericPrefersLds(makeRuleArgs(1, 64, 64, 1, 9)));
    EXPECT_TRUE(rules::genericPrefersLds(makeRuleArgs(1, 64, 64, 2, 5)));
    EXPECT_TRUE(rules::genericPrefersLds(makeRuleArgs(1, 64, 64, 5, 2)));
    EXPECT_TRUE(rules::genericPrefersLds(makeRuleArgs(1, 64, 64, 1, 10)));
}

TEST(TestConvDepthwiseGenericVariantHeuristic, SwitchesAtTwoToTheTwentyOutputsForA3x3Filter)
{
    // wo = 64, so the output count is 64 * planes.
    EXPECT_FALSE(rules::genericPrefersLds(makeRuleArgs((1 << 14) - 1, 1, 64, 3, 3)));
    EXPECT_TRUE(rules::genericPrefersLds(makeRuleArgs(1 << 14, 1, 64, 3, 3)));
    // Exactly 2^20 - 1 outputs (33 * 31775).
    EXPECT_FALSE(rules::genericPrefersLds(makeRuleArgs(1, 31775, 33, 3, 3)));
}

TEST(TestConvDepthwiseGenericVariantHeuristic, ReadsThroughTheCacheForAStridedThreeByThreeFilter)
{
    // 2^20 outputs, wo = 64, 9 taps: stride 2 keeps it direct, stride 1 does not.
    EXPECT_FALSE(rules::genericPrefersLds(makeRuleArgs(1 << 14, 1, 64, 3, 3, 1, 2)));
    EXPECT_TRUE(rules::genericPrefersLds(makeRuleArgs(1 << 14, 1, 64, 3, 3)));
    // Ten taps are LDS even with stride.
    EXPECT_TRUE(rules::genericPrefersLds(makeRuleArgs(1 << 14, 1, 64, 2, 5, 1, 2)));
}

TEST(TestConvDepthwiseGenericVariantHeuristic, FallsBackToDirectWhenTheLdsLaunchIsUnavailable)
{
    const auto a = makeRuleArgs(4, 64, 64, 15, 15, 1, 1, 8, 8);
    ASSERT_TRUE(rules::genericPrefersLds(a));
    ASSERT_FALSE(rules::makeGenericConfig(a, true).has_value());

    EXPECT_TRUE(rules::isPreferredVariant(a, false));
    EXPECT_FALSE(rules::isPreferredVariant(a, true));
}

TEST(TestConvDepthwiseGenericVariantHeuristic, FallsBackToLdsWhenTheDirectLaunchIsUnavailable)
{
    // Eight columns at stride 2: direct wants one work-item per two outputs, which is past
    // 2^31 work-items here. LDS needs a quarter as many work-items.
    const auto a = makeRuleArgs(1 << 15, (1 << 14) + 1, 8, 1, 1, 1, 2);
    ASSERT_FALSE(rules::genericPrefersLds(a));
    ASSERT_FALSE(rules::makeGenericConfig(a, false).has_value());
    ASSERT_TRUE(rules::makeGenericConfig(a, true).has_value());

    EXPECT_TRUE(rules::isPreferredVariant(a, true));
    EXPECT_FALSE(rules::isPreferredVariant(a, false));
}

TEST(TestConvDepthwiseGenericScore, FallsBackToDirectWhenLdsCannotLaunchTheProblem)
{
    // x 1x4x176x176, 15x15 filter at dilation 8: y is 1x4x64x64. The heuristic prefers LDS and
    // the LDS tile does not fit, so only the direct kernel is admitted and scored.
    const GraphFixture fixture(buildDepthwiseGraph({1, 4, 176, 176, 15, 15, 1, 1, 8, 8}),
                               gfx950Properties());
    const auto context = fixture.context();
    const auto direct = makeDepthwiseKernel("HALF", "direct");
    const auto lds = makeDepthwiseKernel("HALF", "lds");

    EXPECT_TRUE(matches(context));
    EXPECT_TRUE(matchesKernel(CONV_DEPTHWISE_GENERIC, context, direct));
    EXPECT_FALSE(matchesKernel(CONV_DEPTHWISE_GENERIC, context, lds));
    EXPECT_EQ(scoreKernel(CONV_DEPTHWISE_GENERIC, context, direct), 1.0);
    EXPECT_EQ(scoreKernel(CONV_DEPTHWISE_GENERIC, context, lds), 0.0);
}

// ---------------------------------------------------------------------------
// Shape gate: 32-bit limits
// ---------------------------------------------------------------------------

rules::DepthwiseArgs unitArgs()
{
    rules::DepthwiseArgs a;
    a.n = 1;
    a.c = 1;
    a.hi = 1;
    a.wi = 1;
    a.ho = 1;
    a.wo = 1;
    a.kh = 1;
    a.kw = 1;
    a.sh = 1;
    a.sw = 1;
    a.dh = 1;
    a.dw = 1;
    return a;
}

TEST(TestConvDepthwiseGenericShapeGate, RefusesAPlaneCountAboveThirtyTwoBits)
{
    auto a = unitArgs();
    a.n = 65536;
    a.c = 32768; // n * c = 2^31
    EXPECT_FALSE(rules::shapeSupported(a));
    a.c = 32767; // 2^31 - 65536
    EXPECT_TRUE(rules::shapeSupported(a));
    a.n = std::numeric_limits<int32_t>::max();
    a.c = 1; // 2^31 - 1
    EXPECT_TRUE(rules::shapeSupported(a));
    a.c = 2;
    EXPECT_FALSE(rules::shapeSupported(a));

    // Through the graph matcher: 2^31 planes are refused, 2^30 planes are served.
    const GraphFixture tooMany(buildDepthwiseGraph({65536, 32768, 1, 1, 1, 1}), gfx950Properties());
    EXPECT_FALSE(matches(tooMany.context()));
    const GraphFixture fits(buildDepthwiseGraph({32768, 32768, 1, 1, 1, 1}), gfx950Properties());
    EXPECT_TRUE(matches(fits.context()));
}

TEST(TestConvDepthwiseGenericShapeGate, RefusesAnInputIndexAboveThirtyTwoBits)
{
    // The last output row reads input row (ho - 1) * sh + (kh - 1) * dh - ph.
    auto rows = unitArgs();
    rows.sh = 2;
    rows.ho = (1 << 30) + 1; // (ho - 1) * sh = 2^31
    EXPECT_FALSE(rules::shapeSupported(rows));
    rows.ho = 1 << 30; // 2^31 - 2
    EXPECT_TRUE(rules::shapeSupported(rows));
    rows.kh = 3;
    rows.dh = 2; // 2^31 - 2 + 4
    EXPECT_FALSE(rules::shapeSupported(rows));

    auto cols = unitArgs();
    cols.sw = 2;
    cols.wo = (1 << 30) + 1;
    EXPECT_FALSE(rules::shapeSupported(cols));
    cols.wo = 1 << 30;
    EXPECT_TRUE(rules::shapeSupported(cols));
    cols.kw = 3;
    cols.dw = 2;
    EXPECT_FALSE(rules::shapeSupported(cols));
}

TEST(TestConvDepthwiseGenericShapeGate, RefusesAPaddedInputExtentAboveThirtyTwoBits)
{
    auto height = unitArgs();
    height.hi = std::numeric_limits<int32_t>::max();
    EXPECT_TRUE(rules::shapeSupported(height));
    height.ph = 1;
    EXPECT_FALSE(rules::shapeSupported(height));

    auto width = unitArgs();
    width.wi = std::numeric_limits<int32_t>::max();
    EXPECT_TRUE(rules::shapeSupported(width));
    width.pw = 1;
    EXPECT_FALSE(rules::shapeSupported(width));
}

TEST(TestConvDepthwiseGenericShapeGate, RefusesAnInputPlaneAboveThirtyTwoBits)
{
    // 1x1 filter at stride 2: the input plane is past INT32_MAX while the output plane
    // (23171 * 23171) is not, so only the input half of the per-plane check can refuse it.
    auto a = unitArgs();
    a.sh = 2;
    a.sw = 2;
    a.hi = 46341; // 46341 * 46341 = 2147488281
    a.wi = 46341;
    a.ho = 23171;
    a.wo = 23171;
    EXPECT_FALSE(rules::shapeSupported(a));
    a.hi = 46340; // 46340 * 46340 = 2147395600
    a.wi = 46340;
    a.ho = 23170;
    a.wo = 23170;
    EXPECT_TRUE(rules::shapeSupported(a));
}

TEST(TestConvDepthwiseGenericShapeGate, RefusesAnOutputPlaneAboveThirtyTwoBits)
{
    // A 1x1 input with 23170 rows and columns of padding gives a 46341x46341 output plane. The
    // input plane is a single element, so only the output half of the per-plane check can
    // refuse it.
    auto a = unitArgs();
    a.ph = 23170;
    a.pw = 23170;
    a.ho = 46341; // 46341 * 46341 = 2147488281
    a.wo = 46341;
    EXPECT_FALSE(rules::shapeSupported(a));
    a.ph = 23169;
    a.pw = 23169;
    a.ho = 46339; // 46339 * 46339 = 2147302921
    a.wo = 46339;
    EXPECT_TRUE(rules::shapeSupported(a));
}

TEST(TestConvDepthwiseGenericGraphMatcher, RefusesAPaddedInputRowAboveThirtyTwoBits)
{
    // x is 1x1x2^30x1 with a 1x1 filter at stride 2. Padding 2^29 makes the padded height
    // 2^31, one past what a 32-bit row index holds. Padding 2^29 - 1 stays inside.
    constexpr int64_t HEIGHT = int64_t{1} << 30;
    const GraphFixture tooTall(buildDepthwiseGraph({1, 1, HEIGHT, 1, 1, 1, 2, 1, 1, 1, 1 << 29, 0}),
                               gfx950Properties());
    EXPECT_FALSE(matches(tooTall.context()));

    const GraphFixture fits(
        buildDepthwiseGraph({1, 1, HEIGHT, 1, 1, 1, 2, 1, 1, 1, (1 << 29) - 1, 0}),
        gfx950Properties());
    EXPECT_TRUE(matches(fits.context()));
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
