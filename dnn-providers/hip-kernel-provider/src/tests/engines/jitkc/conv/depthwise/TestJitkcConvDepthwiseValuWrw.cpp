// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_data_sdk/utilities/EngineNames.hpp>

#include "core/ApplicabilityManager.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/jitkc/conv/depthwise/JitkcConvDepthwiseTestSupport.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestJitkcConvDepthwiseValuWrw.cpp
 * @brief Host-only checks of jitkc:conv_depthwise_valu_wrw: the graph match (depthwise backward
 *        weights, multiplier 1 or 2, a device that reports its units), one kernel-match decline
 *        per applicability field against the real descriptor (dtype, layout, multiplier, baked
 *        filter, the vector tile's rank, width stride, channel count and alignments), the plan
 *        (one partition writes dw directly; more add the fold and a workspace of the partition
 *        sums), the catalog, the score and the order. No device is used.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_dw_test;
using jitkc_conv::ConvDirection;

const char* const NAME = "conv_depthwise_valu_wrw";
constexpr int DEVICE_UNITS = 304;

hipdnn_plugin_sdk::ingestor::DeviceProperties deviceWithUnits(int units = DEVICE_UNITS)
{
    auto properties = gfx950Properties("gfx942");
    properties.multiProcessorCount = units;
    return properties;
}

nlohmann::json vector(const std::string& dtype,
                      const std::string& layout,
                      const std::string& variant,
                      int64_t mult,
                      const std::string& filter,
                      const std::string& vtile)
{
    return {{"dtype", dtype},
            {"layout", layout},
            {"variant", variant},
            {"mult", mult},
            {"filter", filter},
            {"vtile", vtile},
            {"bpc", 0},
            {"fill", 0}};
}

/// Channels-last 3x3 stride 1 pad 1 over 2 x 8 x 12 x 16.
ConvShape plane3x3(int64_t mult = 1)
{
    auto shape = depthwiseShape(2, 8, {12, 16}, {3, 3}, {1, 1}, {1, 1}, {1, 1}, {1, 1}, true);
    shape.k = mult * shape.c;
    return shape;
}

bool servesSpec(const jitkc_conv_test::ConvGraphSpec& spec, const nlohmann::json& knobs)
{
    const GraphFixture fixture(buildGraph(spec), deviceWithUnits());
    const auto pack = packOf(NAME);
    const auto bound = matchesGraph(pack, fixture.context());
    return bound.has_value()
           && matchesKernel(pack, fixture.context(), kernelOf(NAME, knobs), *bound);
}

bool serves(const ConvShape& shape, const nlohmann::json& knobs)
{
    return servesSpec(specFor(shape, ConvDirection::BACKWARD_WEIGHTS), knobs);
}

#define REQUIRE_TREE()                                                     \
    if(descriptorDirectory(NAME).empty())                                  \
    {                                                                      \
        GTEST_SKIP() << "the jitkc source tree is not beside this binary"; \
    }

TEST(TestJitkcConvDepthwiseValuWrwEngine, GraphMatchServesDepthwiseBackwardWeights)
{
    for(const auto built :
        {ConvDirection::FORWARD, ConvDirection::BACKWARD_DATA, ConvDirection::BACKWARD_WEIGHTS})
    {
        const GraphFixture fixture(buildGraph(specFor(plane3x3(), built)), deviceWithUnits());
        EXPECT_EQ(matchesGraph(packOf(NAME), fixture.context()).has_value(),
                  built == ConvDirection::BACKWARD_WEIGHTS);
    }
    const auto accepts = [](const ConvShape& shape, int units = DEVICE_UNITS) {
        const GraphFixture fixture(buildGraph(specFor(shape, ConvDirection::BACKWARD_WEIGHTS)),
                                   deviceWithUnits(units));
        return matchesGraph(packOf(NAME), fixture.context()).has_value();
    };
    EXPECT_TRUE(accepts(plane3x3(2)));
    EXPECT_FALSE(accepts(plane3x3(3)));
    // The partitions are sized from the device's units: none reported, declined.
    EXPECT_FALSE(accepts(plane3x3(), 0));
    // Not depthwise: one group.
    auto dense = plane3x3();
    dense.groups = 1;
    EXPECT_FALSE(accepts(dense));
    // 3-D serves.
    EXPECT_TRUE(accepts(depthwiseShape(
        1, 4, {4, 5, 6}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, false)));
}

TEST(TestJitkcConvDepthwiseValuWrwKernel, DeclinesOneFieldAtATime)
{
    REQUIRE_TREE();
    const auto floor = vector("f32", "NHWC", "floor", 1, "none", "none");
    const auto tile = vector("f32", "NHWC", "tile", 1, "k3x3", "none");
    const auto vtile = vector("f32", "NHWC", "vtile", 1, "k3x3", "v4s4");
    const auto shape = plane3x3();
    ASSERT_TRUE(serves(shape, floor));
    ASSERT_TRUE(serves(shape, tile));
    ASSERT_TRUE(serves(shape, vtile));
    // dtype
    EXPECT_FALSE(serves(shape, vector("f16", "NHWC", "floor", 1, "none", "none")));
    // layout
    EXPECT_FALSE(serves(shape, vector("f32", "NCHW", "floor", 1, "none", "none")));
    // the multiplier, both ways
    EXPECT_FALSE(serves(shape, vector("f32", "NHWC", "floor", 2, "none", "none")));
    EXPECT_FALSE(serves(plane3x3(2), floor));
    EXPECT_TRUE(serves(plane3x3(2), vector("f32", "NHWC", "floor", 2, "none", "none")));
    // the tile's baked filter
    auto five = shape;
    five.filter = {5, 5};
    five.prePadding = {2, 2};
    five.postPadding = {2, 2};
    EXPECT_FALSE(serves(five, tile));
    EXPECT_TRUE(serves(five, vector("f32", "NHWC", "tile", 1, "k5x5", "none")));
    EXPECT_TRUE(serves(five, floor));
    // vtile: width stride 1 (the tile takes any)
    auto strided = shape;
    strided.stride = {1, 2};
    EXPECT_FALSE(serves(strided, vtile));
    EXPECT_TRUE(serves(strided, tile));
    // vtile: width dilation 1
    auto dilated = shape;
    dilated.dilation = {1, 2};
    dilated.prePadding = {1, 2};
    dilated.postPadding = {1, 2};
    EXPECT_FALSE(serves(dilated, vtile));
    EXPECT_TRUE(serves(dilated, tile));
    // vtile: channels a multiple of its vector
    auto six = shape;
    six.c = 6;
    six.k = 6;
    six.groups = 6;
    EXPECT_FALSE(serves(six, vtile));
    EXPECT_TRUE(serves(six, vector("f32", "NHWC", "vtile", 1, "k3x3", "v2s4")));
    // vtile: 2-D only
    const auto threeD = depthwiseShape(
        1, 8, {4, 5, 6}, {1, 3, 3}, {0, 1, 1}, {0, 1, 1}, {1, 1, 1}, {1, 1, 1}, true);
    EXPECT_FALSE(serves(threeD, vtile));
    EXPECT_TRUE(serves(threeD, floor));
    // vtile: x and dy aligned to its vector (4 f32 = 16 bytes)
    auto xAligned8 = specFor(shape, ConvDirection::BACKWARD_WEIGHTS);
    xAligned8.x.alignment = 8;
    EXPECT_FALSE(servesSpec(xAligned8, vtile));
    EXPECT_TRUE(servesSpec(xAligned8, vector("f32", "NHWC", "vtile", 1, "k3x3", "v2s4")));
    auto dyAligned8 = specFor(shape, ConvDirection::BACKWARD_WEIGHTS);
    dyAligned8.y.alignment = 8;
    EXPECT_FALSE(servesSpec(dyAligned8, vtile));
    // vtile is channels-last and multiplier 1 only (constraints)
    EXPECT_FALSE(serves(shape, vector("f32", "NCHW", "vtile", 1, "k3x3", "v4s4")));
    EXPECT_FALSE(serves(plane3x3(2), vector("f32", "NHWC", "vtile", 2, "k3x3", "v4s4")));
}

/// The plan of one UKD on one shape, through the engine's workspace query and launch count.
struct PlanView
{
    size_t workspaceBytes = 0;
};

PlanView planOf(const ConvShape& shape, const nlohmann::json& knobs, int units = DEVICE_UNITS)
{
    const GraphFixture fixture(buildGraph(specFor(shape, ConvDirection::BACKWARD_WEIGHTS)),
                               deviceWithUnits(units));
    const auto pack = packOf(NAME);
    const auto bound = matchesGraph(pack, fixture.context());
    EXPECT_TRUE(bound.has_value());
    PlanView view;
    if(bound.has_value())
    {
        view.workspaceBytes = dispatchHandler(pack).workspaceBytes(
            fixture.context(), *bound, kernelOf(NAME, knobs));
    }
    return view;
}

TEST(TestJitkcConvDepthwiseValuWrwEngine, OnePartitionWritesDwDirectlyMoreUseTheWorkspace)
{
    REQUIRE_TREE();
    const auto floor = vector("f32", "NHWC", "floor", 1, "none", "none");
    // Rows 2 x 12 = 24; 304 units x 4 blocks over 1 channel block: 24 partitions of 1 row, one
    // fp32 sum per (partition, channel, tap).
    EXPECT_EQ(planOf(plane3x3(), floor).workspaceBytes, size_t{24} * 8 * 9 * sizeof(float));
    // One unit at bpc 1 with one channel block: one partition, dw written directly, no workspace.
    auto one = floor;
    one["bpc"] = 1;
    EXPECT_EQ(planOf(plane3x3(), one, 1).workspaceBytes, 0u);
    // Multiplier 2: K = 16 output channels.
    EXPECT_EQ(planOf(plane3x3(2), vector("f32", "NHWC", "floor", 2, "none", "none")).workspaceBytes,
              size_t{24} * 16 * 9 * sizeof(float));
}

TEST(TestJitkcConvDepthwiseValuWrwKernel, TheCatalogIsEveryLegalVector)
{
    REQUIRE_TREE();
    // Before the constraints, per dtype: floor 2 layouts x 2 multipliers x 4 bpc; tile 2 x 2 x 6
    // filters x 4 bpc x 2 fill; vtile 3 filters x 12 codes x 4 bpc x 2 fill. Plus the conv branch's
    // 504 hankel configs (f16 and bf16 only).
    EXPECT_EQ(catalogVectors(NAME).size(), 3u * (16u + 192u + 288u) + 504u);
}

TEST(TestJitkcConvDepthwiseValuWrwEngine, FloorsScoreFirst)
{
    REQUIRE_TREE();
    const GraphFixture fixture(buildGraph(specFor(plane3x3(), ConvDirection::BACKWARD_WEIGHTS)),
                               deviceWithUnits());
    const auto pack = packOf(NAME);
    const auto bound = matchesGraph(pack, fixture.context());
    ASSERT_TRUE(bound.has_value());
    EXPECT_GT(scoreKernel(pack,
                          fixture.context(),
                          kernelOf(NAME, vector("f32", "NHWC", "floor", 1, "none", "none")),
                          *bound),
              scoreKernel(pack,
                          fixture.context(),
                          kernelOf(NAME, vector("f32", "NHWC", "tile", 1, "k3x3", "none")),
                          *bound));
}

std::ptrdiff_t position(const std::vector<int64_t>& ids, int64_t id)
{
    return std::find(ids.begin(), ids.end(), id) - ids.begin();
}

TEST(TestJitkcConvDepthwiseValuWrwOrder, BeforeTheNaiveFloor)
{
    using hipdnn_data_sdk::utilities::engineNameToId;
    const auto wrw = engineNameToId("jitkc:conv_depthwise_valu_wrw");
    const auto naive = engineNameToId("jitkc:conv_naive_wrw");
    std::vector<int64_t> ids{naive, 0x41, wrw};
    hip_kernel_provider::core::applyEngineOrderRules(ids);
    EXPECT_LT(position(ids, wrw), position(ids, naive));
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
