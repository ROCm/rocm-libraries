// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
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
 * @file TestJitkcConvDepthwiseRows.cpp
 * @brief Host-only checks of jitkc:conv_depthwise_rows_{fwd,bwd}: the graph match (depthwise, 1-D
 *        and 2-D, its direction), one kernel-match decline per applicability field against the real
 *        descriptors (dtype, layout, baked filter, LDS halo, unit stride for the forward forms in
 *        backward data, row separability, the phases' stride and tap bound), the shipped catalog,
 *        the score and the order. No device is used.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_dw_test;
using jitkc_conv::ConvDirection;

const char* const FWD = "conv_depthwise_rows_fwd";
const char* const BWD = "conv_depthwise_rows_bwd";

std::string nameOf(ConvDirection direction)
{
    return direction == ConvDirection::FORWARD ? FWD : BWD;
}

nlohmann::json vector(const std::string& dtype,
                      const std::string& layout,
                      const std::string& variant,
                      int64_t kh,
                      int64_t kw,
                      int64_t stride,
                      const std::string& tile)
{
    return {{"dtype", dtype},
            {"layout", layout},
            {"variant", variant},
            {"kh", kh},
            {"kw", kw},
            {"stride", stride},
            {"tile", tile}};
}

bool serves(ConvDirection direction, const ConvShape& shape, const nlohmann::json& knobs)
{
    const GraphFixture fixture(buildGraph(specFor(shape, direction)), gfx950Properties("gfx942"));
    const auto pack = packOf(nameOf(direction));
    const auto bound = matchesGraph(pack, fixture.context());
    return bound.has_value()
           && matchesKernel(pack, fixture.context(), kernelOf(nameOf(direction), knobs), *bound);
}

ConvShape plane3x3()
{
    return depthwiseShape(2, 4, {20, 22}, {3, 3}, {1, 1}, {1, 1}, {1, 1}, {1, 1}, false);
}

/// A depthwise ConvTranspose1d in backward-data terms: dx of width 100, 12 taps, stride 2, pad 5.
ConvShape transpose1d(bool channelsLast)
{
    return depthwiseShape(2, 6, {1, 100}, {1, 12}, {0, 5}, {0, 5}, {1, 2}, {1, 1}, channelsLast);
}

#define REQUIRE_TREE()                                                     \
    if(descriptorDirectory(FWD).empty())                                   \
    {                                                                      \
        GTEST_SKIP() << "the jitkc source tree is not beside this binary"; \
    }

TEST(TestJitkcConvDepthwiseRowsEngine, GraphMatchServesItsDirectionUpToTwoD)
{
    for(const auto built :
        {ConvDirection::FORWARD, ConvDirection::BACKWARD_DATA, ConvDirection::BACKWARD_WEIGHTS})
    {
        const GraphFixture fixture(buildGraph(specFor(plane3x3(), built)));
        for(const auto asked : {ConvDirection::FORWARD, ConvDirection::BACKWARD_DATA})
        {
            EXPECT_EQ(matchesGraph(packOf(nameOf(asked)), fixture.context()).has_value(),
                      built == asked);
        }
    }
    const auto threeD = depthwiseShape(
        1, 4, {4, 5, 6}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, false);
    const GraphFixture fixture(buildGraph(specFor(threeD, ConvDirection::FORWARD)));
    EXPECT_FALSE(matchesGraph(packOf(FWD), fixture.context()).has_value());
}

TEST(TestJitkcConvDepthwiseRowsKernel, DeclinesOneFieldAtATime)
{
    REQUIRE_TREE();
    const auto tile = vector("f32", "NCHW", "tile", 3, 3, 0, "tx32_ty8_rh4_rw2_lds8192");
    const auto band = vector("f32", "NCHW", "band", 3, 3, 0, "bh24_rh8_t512_lds8192");
    const auto shape = plane3x3();
    ASSERT_TRUE(serves(ConvDirection::FORWARD, shape, tile));
    ASSERT_TRUE(serves(ConvDirection::FORWARD, shape, band));
    ASSERT_TRUE(serves(ConvDirection::BACKWARD_DATA, shape, band));
    // dtype
    EXPECT_FALSE(serves(ConvDirection::FORWARD,
                        shape,
                        vector("f16", "NCHW", "tile", 3, 3, 0, "tx32_ty8_rh4_rw2_lds8192")));
    // layout: the forward forms are channels-first
    auto nhwc = shape;
    nhwc.channelsLast = true;
    EXPECT_FALSE(serves(ConvDirection::FORWARD, nhwc, tile));
    // the baked filter; a runtime filter takes any
    auto five = shape;
    five.filter = {5, 5};
    five.prePadding = {2, 2};
    five.postPadding = {2, 2};
    EXPECT_FALSE(serves(ConvDirection::FORWARD, five, tile));
    EXPECT_TRUE(serves(ConvDirection::FORWARD,
                       five,
                       vector("f32", "NCHW", "tile", 0, 0, 0, "tx32_ty8_rh2_rw2_lds8192")));
    // the LDS halo: a band of whole rows of a wide image does not fit
    auto wide = shape;
    wide.input = {20, 400};
    EXPECT_TRUE(serves(ConvDirection::FORWARD, wide, tile));
    EXPECT_FALSE(serves(ConvDirection::FORWARD, wide, band));
    // backward data at a stride: not the forward forms (forward takes it in a tile whose stride-2
    // halo fits its LDS: 33 x 129 floats; 32 x 8 outputs of 4 x 2 need 65 x 129, past 8192)
    auto strided = shape;
    strided.stride = {2, 2};
    EXPECT_TRUE(serves(ConvDirection::FORWARD,
                       strided,
                       vector("f32", "NCHW", "tile", 3, 3, 0, "tx64_ty4_rh4_rw1_lds8192")));
    EXPECT_FALSE(serves(ConvDirection::FORWARD, strided, tile));
    EXPECT_FALSE(serves(ConvDirection::BACKWARD_DATA, strided, band));
}

TEST(TestJitkcConvDepthwiseRowsKernel, ThePhasesTakeRowSeparableStridedBackwardData)
{
    REQUIRE_TREE();
    const auto phase = vector("f32", "NCHW", "phase", 0, 12, 2, "q1_t256");
    const auto phaseRuntime = vector("f32", "NCHW", "phase", 0, 0, 2, "q1_t256");
    const auto lanes = vector("f32", "NHWC", "lanes", 0, 12, 2, "t256");
    ASSERT_TRUE(serves(ConvDirection::BACKWARD_DATA, transpose1d(false), phase));
    ASSERT_TRUE(serves(ConvDirection::BACKWARD_DATA, transpose1d(false), phaseRuntime));
    ASSERT_TRUE(serves(ConvDirection::BACKWARD_DATA, transpose1d(true), lanes));
    // layout
    EXPECT_FALSE(serves(ConvDirection::BACKWARD_DATA, transpose1d(true), phase));
    EXPECT_FALSE(serves(ConvDirection::BACKWARD_DATA, transpose1d(false), lanes));
    // the baked taps
    auto taps = transpose1d(false);
    taps.filter = {1, 10};
    EXPECT_FALSE(serves(ConvDirection::BACKWARD_DATA, taps, phase));
    EXPECT_TRUE(serves(ConvDirection::BACKWARD_DATA, taps, phaseRuntime));
    // the baked stride
    auto stride3 = transpose1d(false);
    stride3.stride = {1, 3};
    EXPECT_FALSE(serves(ConvDirection::BACKWARD_DATA, stride3, phaseRuntime));
    // row separability: a filter of height 2
    auto tall = transpose1d(false);
    tall.input = {4, 100};
    tall.filter = {2, 12};
    tall.prePadding = {0, 5};
    tall.postPadding = {1, 5};
    EXPECT_FALSE(serves(ConvDirection::BACKWARD_DATA, tall, phaseRuntime));
    // width dilation
    auto dilated = transpose1d(false);
    dilated.dilation = {1, 2};
    dilated.prePadding = {0, 11};
    dilated.postPadding = {0, 11};
    EXPECT_FALSE(serves(ConvDirection::BACKWARD_DATA, dilated, phaseRuntime));
    // more taps a phase than a runtime-filter block holds (32)
    auto long1d = transpose1d(false);
    long1d.input = {1, 400};
    long1d.filter = {1, 66};
    long1d.prePadding = {0, 32};
    long1d.postPadding = {0, 32};
    EXPECT_FALSE(serves(ConvDirection::BACKWARD_DATA, long1d, phaseRuntime));
    // forward is no phase's
    EXPECT_FALSE(serves(ConvDirection::FORWARD, transpose1d(false), phase));
}

TEST(TestJitkcConvDepthwiseRowsKernel, TheShippedCatalogIsTheConvBranchSet)
{
    REQUIRE_TREE();
    // 25 forward-form configs; backward data adds 16 phase and 8 lanes configs; x 3 dtypes.
    EXPECT_EQ(catalogVectors(FWD).size(), 75u);
    EXPECT_EQ(catalogVectors(BWD).size(), 147u);
}

TEST(TestJitkcConvDepthwiseRowsEngine, NoWorkspaceAndOneScore)
{
    REQUIRE_TREE();
    const GraphFixture fixture(buildGraph(specFor(plane3x3(), ConvDirection::FORWARD)),
                               gfx950Properties("gfx942"));
    const auto pack = packOf(FWD);
    const auto bound = matchesGraph(pack, fixture.context());
    ASSERT_TRUE(bound.has_value());
    const auto kernel
        = kernelOf(FWD, vector("f32", "NCHW", "tile", 3, 3, 0, "tx32_ty8_rh4_rw2_lds8192"));
    EXPECT_EQ(dispatchHandler(pack).workspaceBytes(fixture.context(), *bound, kernel), 0u);
    EXPECT_EQ(scoreKernel(pack, fixture.context(), kernel, *bound), 1.0);
}

std::ptrdiff_t position(const std::vector<int64_t>& ids, int64_t id)
{
    return std::find(ids.begin(), ids.end(), id) - ids.begin();
}

TEST(TestJitkcConvDepthwiseRowsOrder, AfterTheProviderEnginesAndBeforeTheNaiveFloor)
{
    using hipdnn_data_sdk::utilities::engineNameToId;
    const auto fwd = engineNameToId("jitkc:conv_depthwise_rows_fwd");
    const auto bwd = engineNameToId("jitkc:conv_depthwise_rows_bwd");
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
