// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_data_sdk/utilities/EngineNames.hpp>

#include "core/ApplicabilityManager.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/jitkc/conv/depthwise/JitkcConvDepthwise.hpp"
#include "engines/jitkc/conv/depthwise/JitkcConvDepthwiseTestSupport.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestJitkcConvDepthwiseValu.cpp
 * @brief Host-only checks of the depthwise parse (JitkcConvDepthwise.hpp) and of
 *        jitkc:conv_depthwise_valu_{fwd,bwd}: what the graph match takes, one refusal per gated
 *        field, the kernel matcher against the real descriptors (one decline per applicability
 *        field, without compiling), the score, and the order after the provider's other conv
 *        engines and before the naive floor. No device is used.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_dw_test;
using jitkc_conv::ConvDirection;

const char* const FWD = "conv_depthwise_valu_fwd";
const char* const BWD = "conv_depthwise_valu_bwd";

std::string nameOf(ConvDirection direction)
{
    return direction == ConvDirection::FORWARD ? FWD : BWD;
}

ConvShape nhwc3x3()
{
    return depthwiseShape(2, 8, {9, 10}, {3, 3}, {1, 1}, {1, 1}, {1, 1}, {1, 1}, true);
}

std::optional<jitkc_conv::ConvProblem> parse(const ConvShape& shape, ConvDirection direction)
{
    const GraphFixture fixture(buildGraph(specFor(shape, direction)));
    return jitkc_conv::parseConvProblem(fixture.context(), direction);
}

// ---------------------------------------------------------------------------
// The depthwise parse
// ---------------------------------------------------------------------------

TEST(TestJitkcConvDepthwiseParse, FindsThePackedLayout)
{
    for(const bool channelsLast : {true, false})
    {
        auto shape = nhwc3x3();
        shape.channelsLast = channelsLast;
        const auto problem = parse(shape, ConvDirection::FORWARD);
        ASSERT_TRUE(problem.has_value());
        const auto layout = jitkc_conv::depthwiseLayoutOf(*problem);
        ASSERT_TRUE(layout.has_value());
        EXPECT_EQ(*layout,
                  channelsLast ? jitkc_conv::DepthwiseLayout::CHANNELS_LAST
                               : jitkc_conv::DepthwiseLayout::CHANNELS_FIRST);
        EXPECT_EQ(jitkc_conv::depthwiseRefusal(*problem), "");
    }
}

TEST(TestJitkcConvDepthwiseParse, AcceptsOneTwoAndThreeD)
{
    for(const auto& shape :
        {depthwiseShape(2, 4, {17}, {3}, {1}, {1}, {2}, {1}, false),
         depthwiseShape(
             1, 6, {4, 5, 6}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, true)})
    {
        const auto problem = parse(shape, ConvDirection::BACKWARD_DATA);
        ASSERT_TRUE(problem.has_value());
        EXPECT_EQ(jitkc_conv::depthwiseRefusal(*problem), "");
    }
}

struct Refusal
{
    std::string name;
    std::function<void(ConvGraphSpec&)> mutate;
};

/// One refusal per field the depthwise parse gates on top of parseConvProblem.
std::vector<Refusal> refusals()
{
    return {
        {"NotGrouped",
         [](ConvGraphSpec& spec) {
             // groups 1: the filter reads every input channel.
             spec.w.dims[1] = spec.x.dims[1];
             spec.w.strides = packedStrides(spec.w.dims, false);
         }},
        {"MultiplierTwo",
         [](ConvGraphSpec& spec) {
             spec.w.dims[0] *= 2;
             spec.w.strides = packedStrides(spec.w.dims, false);
             spec.y.dims[1] *= 2;
             spec.y.strides = packedStrides(spec.y.dims, true);
         }},
        {"XNotPacked",
         [](ConvGraphSpec& spec) {
             // channels-last with a padded channel pitch.
             spec.x.strides = {spec.x.dims[2] * spec.x.dims[3] * 12, 1, spec.x.dims[3] * 12, 12};
         }},
        {"YOtherLayout",
         [](ConvGraphSpec& spec) { spec.y.strides = packedStrides(spec.y.dims, false); }},
        {"FilterNotPacked",
         [](ConvGraphSpec& spec) { spec.w.strides = {9, 9, 1, 3}; }}, // transposed taps
        {"ExtentPast32Bits",
         [](ConvGraphSpec& spec) {
             spec.x.dims[3] = int64_t{1} << 31;
             spec.x.strides = packedStrides(spec.x.dims, true);
             spec.y.dims[3] = int64_t{1} << 31;
             spec.y.strides = packedStrides(spec.y.dims, true);
         }},
    };
}

class TestJitkcConvDepthwiseRefusal : public ::testing::TestWithParam<Refusal>
{
};

TEST_P(TestJitkcConvDepthwiseRefusal, DeclinesInBothDirections)
{
    for(const auto direction : {ConvDirection::FORWARD, ConvDirection::BACKWARD_DATA})
    {
        auto spec = specFor(nhwc3x3(), direction);
        // Unchanged, the parse and both engines take it.
        {
            const GraphFixture fixture(buildGraph(spec));
            const auto problem = jitkc_conv::parseConvProblem(fixture.context(), direction);
            ASSERT_TRUE(problem.has_value());
            ASSERT_EQ(jitkc_conv::depthwiseRefusal(*problem), "");
            ASSERT_TRUE(matchesGraph(packOf(nameOf(direction)), fixture.context()).has_value());
        }
        GetParam().mutate(spec);
        const GraphFixture fixture(buildGraph(spec));
        const auto problem = jitkc_conv::parseConvProblem(fixture.context(), direction);
        if(problem.has_value())
        {
            EXPECT_NE(jitkc_conv::depthwiseRefusal(*problem), "");
        }
        EXPECT_FALSE(matchesGraph(packOf(nameOf(direction)), fixture.context()).has_value());
    }
}

INSTANTIATE_TEST_SUITE_P(,
                         TestJitkcConvDepthwiseRefusal,
                         ::testing::ValuesIn(refusals()),
                         [](const auto& info) { return info.param.name; });

// ---------------------------------------------------------------------------
// Engine wiring
// ---------------------------------------------------------------------------

TEST(TestJitkcConvDepthwiseValuEngine, EachGraphMatcherServesOnlyItsDirection)
{
    for(const auto built :
        {ConvDirection::FORWARD, ConvDirection::BACKWARD_DATA, ConvDirection::BACKWARD_WEIGHTS})
    {
        const GraphFixture fixture(buildGraph(specFor(nhwc3x3(), built)));
        for(const auto asked : {ConvDirection::FORWARD, ConvDirection::BACKWARD_DATA})
        {
            const auto pack = packOf(nameOf(asked));
            const auto bound = matchesGraph(pack, fixture.context());
            EXPECT_EQ(bound.has_value(), built == asked);
            if(bound.has_value())
            {
                EXPECT_EQ(hipdnn_plugin_sdk::ingestor::tryGetBoundInt(*bound, pack.inputAToken),
                          X_UID);
                EXPECT_EQ(hipdnn_plugin_sdk::ingestor::tryGetBoundInt(*bound, pack.inputBToken),
                          W_UID);
                EXPECT_EQ(hipdnn_plugin_sdk::ingestor::tryGetBoundInt(*bound, pack.outputToken),
                          Y_UID);
            }
        }
    }
}

/// The knob vector of a variant from its tile fields (kh: the baked filter; wstrip / th, tw /
/// bh, bw, bk, rh, rw / bk alone: the tile code the descriptor names), every other knob 0.
nlohmann::json vector(const std::string& dtype,
                      const std::string& layout,
                      int64_t ndims,
                      const std::string& variant,
                      std::map<std::string, int64_t> f)
{
    const auto n = [&f](const char* k) { return std::to_string(f.count(k) != 0 ? f[k] : 0); };
    std::string tile = "none";
    if(f.count("wstrip") != 0)
    {
        tile = "w" + n("wstrip");
    }
    else if(f.count("th") != 0)
    {
        tile = "t" + n("th") + "x" + n("tw");
    }
    else if(f.count("bh") != 0)
    {
        tile = "b" + n("bh") + "x" + n("bw") + "x" + n("bk") + "r" + n("rh") + "x" + n("rw");
    }
    else if(f.count("bk") != 0)
    {
        tile = "c" + n("bk");
    }
    return {{"dtype", dtype},
            {"layout", layout},
            {"ndims", ndims},
            {"variant", variant},
            {"k", f.count("kh") != 0 ? f["kh"] : 0},
            {"stride", f.count("stride") != 0 ? f["stride"] : 0},
            {"tile", tile},
            {"vec", f.count("vec") != 0 ? f["vec"] : 0}};
}

/// Whether descriptor `name`'s UKD @p knobs serves @p shape on gfx942 (descriptor constraints,
/// facts and applicability, no compile).
bool serves(ConvDirection direction, const ConvShape& shape, const nlohmann::json& knobs)
{
    const GraphFixture fixture(buildGraph(specFor(shape, direction)), gfx950Properties("gfx942"));
    const auto pack = packOf(nameOf(direction));
    const auto bound = matchesGraph(pack, fixture.context());
    return bound.has_value()
           && matchesKernel(pack, fixture.context(), kernelOf(nameOf(direction), knobs), *bound);
}

#define REQUIRE_TREE()                                                     \
    if(descriptorDirectory(FWD).empty())                                   \
    {                                                                      \
        GTEST_SKIP() << "the jitkc source tree is not beside this binary"; \
    }

TEST(TestJitkcConvDepthwiseValuKernel, AcceptsTheVariantsOfItsProblem)
{
    REQUIRE_TREE();
    const auto shape = nhwc3x3();
    EXPECT_TRUE(
        serves(ConvDirection::FORWARD, shape, vector("f32", "NHWC", 2, "floor", {{"wstrip", 4}})));
    EXPECT_TRUE(serves(ConvDirection::FORWARD,
                       shape,
                       vector("f32",
                              "NHWC",
                              2,
                              "microtile",
                              {{"kh", 3}, {"kw", 3}, {"stride", 1}, {"th", 2}, {"tw", 4}})));
    EXPECT_TRUE(
        serves(ConvDirection::FORWARD,
               shape,
               vector("f32",
                      "NHWC",
                      2,
                      "rowtile",
                      {{"kh", 3}, {"kw", 3}, {"stride", 1}, {"th", 4}, {"tw", 4}, {"vec", 2}})));
    EXPECT_TRUE(
        serves(ConvDirection::BACKWARD_DATA, shape, vector("f32", "NHWC", 2, "gather", {})));
}

/// One decline per applicability field: each case changes one field of an accepted problem or
/// vector.
TEST(TestJitkcConvDepthwiseValuKernel, DeclinesOneFieldAtATime)
{
    REQUIRE_TREE();
    const auto shape = nhwc3x3();
    const auto floor = vector("f32", "NHWC", 2, "floor", {{"wstrip", 4}});
    const auto micro = vector(
        "f32", "NHWC", 2, "microtile", {{"kh", 3}, {"kw", 3}, {"stride", 1}, {"th", 2}, {"tw", 4}});
    const auto row
        = vector("f32",
                 "NHWC",
                 2,
                 "rowtile",
                 {{"kh", 3}, {"kw", 3}, {"stride", 1}, {"th", 4}, {"tw", 4}, {"vec", 2}});
    ASSERT_TRUE(serves(ConvDirection::FORWARD, shape, floor));
    ASSERT_TRUE(serves(ConvDirection::FORWARD, shape, micro));
    ASSERT_TRUE(serves(ConvDirection::FORWARD, shape, row));

    // dtype
    EXPECT_FALSE(
        serves(ConvDirection::FORWARD, shape, vector("f16", "NHWC", 2, "floor", {{"wstrip", 4}})));
    // layout
    EXPECT_FALSE(serves(ConvDirection::FORWARD, shape, vector("f32", "NCHW", 2, "floor", {})));
    // rank
    EXPECT_FALSE(
        serves(ConvDirection::FORWARD, shape, vector("f32", "NHWC", 3, "floor", {{"wstrip", 4}})));
    // the baked filter
    auto fiveByFive = shape;
    fiveByFive.filter = {5, 5};
    fiveByFive.prePadding = {2, 2};
    fiveByFive.postPadding = {2, 2};
    EXPECT_TRUE(serves(ConvDirection::FORWARD, fiveByFive, floor));
    EXPECT_FALSE(serves(ConvDirection::FORWARD, fiveByFive, micro));
    // unit stride (tile cores)
    auto strided = shape;
    strided.stride = {2, 2};
    EXPECT_TRUE(serves(ConvDirection::FORWARD, strided, floor));
    EXPECT_FALSE(serves(ConvDirection::FORWARD, strided, micro));
    EXPECT_FALSE(serves(ConvDirection::FORWARD, strided, row)); // rowtile bakes stride 1
    // unit dilation (tile cores, rowtile)
    auto dilated = shape;
    dilated.dilation = {2, 2};
    dilated.prePadding = {2, 2};
    dilated.postPadding = {2, 2};
    EXPECT_TRUE(serves(ConvDirection::FORWARD, dilated, floor));
    EXPECT_FALSE(serves(ConvDirection::FORWARD, dilated, micro));
    EXPECT_FALSE(serves(ConvDirection::FORWARD, dilated, row));
    // whole channel groups (rowtile vec 2)
    auto odd = shape;
    odd.c = 7;
    odd.k = 7;
    odd.groups = 7;
    EXPECT_TRUE(serves(ConvDirection::FORWARD, odd, floor));
    EXPECT_FALSE(serves(ConvDirection::FORWARD, odd, row));
    // 32-bit tensors (tile cores): x and y past 2^31 bytes, the floor's 64-bit body takes them
    auto large = shape;
    large.n = 1;
    large.c = 64;
    large.k = 64;
    large.groups = 64;
    large.input = {6000, 6000};
    EXPECT_TRUE(serves(ConvDirection::FORWARD, large, floor));
    EXPECT_FALSE(serves(ConvDirection::FORWARD, large, micro));
    // backward data at a stride: only the gather and the phase blocks
    EXPECT_TRUE(
        serves(ConvDirection::BACKWARD_DATA, strided, vector("f32", "NHWC", 2, "gather", {})));
    EXPECT_FALSE(serves(ConvDirection::BACKWARD_DATA, strided, floor));
    EXPECT_TRUE(serves(ConvDirection::BACKWARD_DATA,
                       strided,
                       vector("f32",
                              "NHWC",
                              2,
                              "phase",
                              {{"kh", 3}, {"kw", 3}, {"stride", 2}, {"bk", 8}, {"vec", 4}})));
    EXPECT_FALSE(serves(ConvDirection::BACKWARD_DATA,
                        shape,
                        vector("f32",
                               "NHWC",
                               2,
                               "phase",
                               {{"kh", 3}, {"kw", 3}, {"stride", 2}, {"bk", 8}, {"vec", 4}})));
}

TEST(TestJitkcConvDepthwiseValuKernel, TheShippedCatalogIsTheConvBranchSet)
{
    REQUIRE_TREE();
    // 54 forward and 60 backward data configs of the conv branch, x 3 dtypes.
    EXPECT_EQ(catalogVectors(FWD).size(), 162u);
    EXPECT_EQ(catalogVectors(BWD).size(),
              207u); // before constraints: phase vec 4 and 8 for every dtype
}

TEST(TestJitkcConvDepthwiseValuEngine, NoWorkspaceAndTheFloorsFirst)
{
    REQUIRE_TREE();
    const GraphFixture fixture(buildGraph(specFor(nhwc3x3(), ConvDirection::FORWARD)),
                               gfx950Properties("gfx942"));
    const auto pack = packOf(FWD);
    const auto bound = matchesGraph(pack, fixture.context());
    ASSERT_TRUE(bound.has_value());
    const auto floor = kernelOf(FWD, vector("f32", "NHWC", 2, "floor", {{"wstrip", 4}}));
    const auto micro
        = kernelOf(FWD,
                   vector("f32",
                          "NHWC",
                          2,
                          "microtile",
                          {{"kh", 3}, {"kw", 3}, {"stride", 1}, {"th", 2}, {"tw", 4}}));
    EXPECT_EQ(dispatchHandler(pack).workspaceBytes(fixture.context(), *bound, floor), 0u);
    EXPECT_GT(scoreKernel(pack, fixture.context(), floor, *bound),
              scoreKernel(pack, fixture.context(), micro, *bound));
}

// ---------------------------------------------------------------------------
// Order. The names are literals, so no constant or spec edit can make these pass.
// ---------------------------------------------------------------------------

std::ptrdiff_t position(const std::vector<int64_t>& ids, int64_t id)
{
    return std::find(ids.begin(), ids.end(), id) - ids.begin();
}

TEST(TestJitkcConvDepthwiseValuOrder, AfterTheProviderEnginesAndBeforeTheNaiveFloor)
{
    using hipdnn_data_sdk::utilities::engineNameToId;
    const auto fwd = engineNameToId("jitkc:conv_depthwise_valu_fwd");
    const auto bwd = engineNameToId("jitkc:conv_depthwise_valu_bwd");
    const auto naiveFwd = engineNameToId("jitkc:conv_naive_fwd");
    const auto naiveBwd = engineNameToId("jitkc:conv_naive_bwd");
    const auto aot = engineNameToId("hipkernel:Gfx950ConvFwdAot");
    const auto dgrad = engineNameToId("hipkernel:Gfx950ConvDgradAot");
    std::vector<int64_t> ids{naiveFwd, fwd, 0x41, aot, naiveBwd, bwd, dgrad};
    hip_kernel_provider::core::applyEngineOrderRules(ids);
    EXPECT_LT(position(ids, aot), position(ids, fwd));
    EXPECT_LT(position(ids, fwd), position(ids, naiveFwd));
    EXPECT_LT(position(ids, dgrad), position(ids, bwd));
    EXPECT_LT(position(ids, bwd), position(ids, naiveBwd));
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
