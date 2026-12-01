// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cstdint>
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

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
