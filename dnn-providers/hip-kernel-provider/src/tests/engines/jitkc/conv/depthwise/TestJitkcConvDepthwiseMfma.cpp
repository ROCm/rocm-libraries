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
 * @file TestJitkcConvDepthwiseMfma.cpp
 * @brief Host-only checks of jitkc:conv_depthwise_mfma_{fwd,bwd}: the graph match (16-bit
 *        depthwise up to 2-D, its direction), one kernel-match decline per applicability field and
 *        constraint against the real descriptors (dtype, layout, filter, stride, dilation, the
 *        channels-last block's channels, the folded image bytes, the atom on the device), the
 *        shipped catalog, the score and the order. No device is used.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_dw_test;
using jitkc_conv::ConvDirection;

const char* const FWD = "conv_depthwise_mfma_fwd";
const char* const BWD = "conv_depthwise_mfma_bwd";

std::string nameOf(ConvDirection direction)
{
    return direction == ConvDirection::FORWARD ? FWD : BWD;
}

nlohmann::json vector(const std::string& dtype,
                      const std::string& layout,
                      int64_t atom,
                      int64_t k,
                      int64_t stride,
                      int64_t waves,
                      int64_t fold)
{
    return {{"dtype", dtype},
            {"layout", layout},
            {"atom", atom},
            {"k", k},
            {"stride", stride},
            {"waves", waves},
            {"depth", 2},
            {"fold", fold},
            {"rows", 32}};
}

bool serves(ConvDirection direction,
            ConvShape shape,
            const nlohmann::json& knobs,
            const std::string& arch = "gfx942")
{
    shape.dataType = knobs.at("dtype") == "bf16" ? data_objects::DataType::BFLOAT16
                                                 : data_objects::DataType::HALF;
    const GraphFixture fixture(buildGraph(specFor(shape, direction)), gfx950Properties(arch));
    const auto pack = packOf(nameOf(direction));
    const auto bound = matchesGraph(pack, fixture.context());
    return bound.has_value()
           && matchesKernel(pack, fixture.context(), kernelOf(nameOf(direction), knobs), *bound);
}

ConvShape nhwc3x3()
{
    return depthwiseShape(2, 64, {20, 22}, {3, 3}, {1, 1}, {1, 1}, {1, 1}, {1, 1}, true);
}

#define REQUIRE_TREE()                                                     \
    if(descriptorDirectory(FWD).empty())                                   \
    {                                                                      \
        GTEST_SKIP() << "the jitkc source tree is not beside this binary"; \
    }

TEST(TestJitkcConvDepthwiseMfmaEngine, GraphMatchServesSixteenBitUpToTwoD)
{
    auto shape = nhwc3x3();
    shape.dataType = data_objects::DataType::HALF;
    for(const auto built :
        {ConvDirection::FORWARD, ConvDirection::BACKWARD_DATA, ConvDirection::BACKWARD_WEIGHTS})
    {
        const GraphFixture fixture(buildGraph(specFor(shape, built)));
        for(const auto asked : {ConvDirection::FORWARD, ConvDirection::BACKWARD_DATA})
        {
            EXPECT_EQ(matchesGraph(packOf(nameOf(asked)), fixture.context()).has_value(),
                      built == asked);
        }
    }
    auto f32 = shape;
    f32.dataType = data_objects::DataType::FLOAT;
    const GraphFixture f32Fixture(buildGraph(specFor(f32, ConvDirection::FORWARD)));
    EXPECT_FALSE(matchesGraph(packOf(FWD), f32Fixture.context()).has_value());
    auto threeD = depthwiseShape(
        1, 8, {4, 5, 6}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, true);
    threeD.dataType = data_objects::DataType::HALF;
    const GraphFixture fixture(buildGraph(specFor(threeD, ConvDirection::FORWARD)));
    EXPECT_FALSE(matchesGraph(packOf(FWD), fixture.context()).has_value());
}

TEST(TestJitkcConvDepthwiseMfmaKernel, DeclinesOneFieldAtATime)
{
    REQUIRE_TREE();
    const auto base = vector("f16", "NHWC", 16, 3, 1, 8, 1);
    const auto shape = nhwc3x3();
    ASSERT_TRUE(serves(ConvDirection::FORWARD, shape, base));
    ASSERT_TRUE(serves(ConvDirection::BACKWARD_DATA, shape, base));
    ASSERT_TRUE(serves(ConvDirection::FORWARD, shape, vector("bf16", "NHWC", 16, 3, 1, 8, 1)));
    // dtype: a UKD of the other element type
    auto bf16Graph = shape;
    bf16Graph.dataType = data_objects::DataType::BFLOAT16;
    {
        const GraphFixture fixture(buildGraph(specFor(bf16Graph, ConvDirection::FORWARD)),
                                   gfx950Properties("gfx942"));
        const auto pack = packOf(FWD);
        const auto bound = matchesGraph(pack, fixture.context());
        ASSERT_TRUE(bound.has_value());
        EXPECT_FALSE(matchesKernel(pack, fixture.context(), kernelOf(FWD, base), *bound));
    }
    // layout
    auto nchw = shape;
    nchw.channelsLast = false;
    EXPECT_FALSE(serves(ConvDirection::FORWARD, nchw, base));
    EXPECT_TRUE(serves(ConvDirection::FORWARD, nchw, vector("f16", "NCHW", 16, 3, 1, 4, 1)));
    EXPECT_FALSE(serves(ConvDirection::FORWARD, shape, vector("f16", "NCHW", 16, 3, 1, 4, 1)));
    // filter (square, baked); a non-square filter
    auto five = shape;
    five.filter = {5, 5};
    five.prePadding = {2, 2};
    five.postPadding = {2, 2};
    EXPECT_FALSE(serves(ConvDirection::FORWARD, five, base));
    EXPECT_TRUE(serves(ConvDirection::FORWARD, five, vector("f16", "NHWC", 16, 5, 1, 8, 1)));
    auto oblong = shape;
    oblong.filter = {3, 5};
    oblong.prePadding = {1, 2};
    oblong.postPadding = {1, 2};
    EXPECT_FALSE(serves(ConvDirection::FORWARD, oblong, base));
    // stride: both axes the baked one; backward data at unit stride only
    auto strided = shape;
    strided.stride = {2, 2};
    EXPECT_FALSE(serves(ConvDirection::FORWARD, strided, base));
    EXPECT_TRUE(serves(ConvDirection::FORWARD, strided, vector("f16", "NHWC", 16, 3, 2, 8, 1)));
    auto mixed = shape;
    mixed.stride = {1, 2};
    EXPECT_FALSE(serves(ConvDirection::FORWARD, mixed, vector("f16", "NHWC", 16, 3, 2, 8, 1)));
    EXPECT_FALSE(serves(ConvDirection::FORWARD, mixed, base));
    EXPECT_FALSE(serves(ConvDirection::BACKWARD_DATA, strided, base));
    // dilation
    auto dilated = shape;
    dilated.dilation = {2, 2};
    dilated.prePadding = {2, 2};
    dilated.postPadding = {2, 2};
    EXPECT_FALSE(serves(ConvDirection::FORWARD, dilated, base));
    // channels-last: C a multiple of the block's 8 x waves channels
    EXPECT_FALSE(serves(ConvDirection::FORWARD, shape, vector("f16", "NHWC", 16, 3, 1, 16, 1)));
    auto c40 = shape;
    c40.c = c40.k = c40.groups = 40;
    EXPECT_FALSE(serves(ConvDirection::FORWARD, c40, base));
    EXPECT_TRUE(serves(ConvDirection::FORWARD, c40, vector("f16", "NHWC", 16, 3, 1, 1, 1)));
    // a folded image group past 2^31 - 1 bytes: one image of 2 x 1024 x 1024 x 520 bytes
    auto big = depthwiseShape(2, 520, {1024, 1024}, {3, 3}, {1, 1}, {1, 1}, {1, 1}, {1, 1}, true);
    EXPECT_TRUE(serves(ConvDirection::FORWARD, big, vector("f16", "NHWC", 16, 3, 1, 1, 1)));
    EXPECT_FALSE(serves(ConvDirection::FORWARD, big, vector("f16", "NHWC", 16, 3, 1, 1, 2)));
    // the atom on the device: 32 is gfx950 (dense) or gfx942 channels-last (2:4-sparse); 16 is
    // gfx908 (f16 only), gfx90a, gfx942, gfx950; no RDNA
    const auto x32 = vector("f16", "NHWC", 32, 3, 1, 8, 1);
    EXPECT_TRUE(serves(ConvDirection::FORWARD, shape, x32, "gfx942"));
    EXPECT_TRUE(serves(ConvDirection::FORWARD, shape, x32, "gfx950"));
    EXPECT_FALSE(serves(ConvDirection::FORWARD, shape, x32, "gfx90a"));
    EXPECT_FALSE(serves(ConvDirection::FORWARD, nchw, vector("f16", "NCHW", 32, 3, 1, 4, 1)));
    EXPECT_TRUE(
        serves(ConvDirection::FORWARD, nchw, vector("f16", "NCHW", 32, 3, 1, 4, 1), "gfx950"));
    EXPECT_TRUE(serves(ConvDirection::FORWARD, shape, base, "gfx908"));
    EXPECT_FALSE(
        serves(ConvDirection::FORWARD, shape, vector("bf16", "NHWC", 16, 3, 1, 8, 1), "gfx908"));
    EXPECT_TRUE(serves(ConvDirection::FORWARD, shape, base, "gfx90a"));
    EXPECT_FALSE(serves(ConvDirection::FORWARD, shape, base, "gfx1100"));
    EXPECT_FALSE(serves(ConvDirection::FORWARD, shape, base, "gfx906"));
}

TEST(TestJitkcConvDepthwiseMfmaKernel, TheShippedCatalogIsTheConvBranchSet)
{
    REQUIRE_TREE();
    // 384 forward and 256 backward-data configs (both atoms, both 16-bit dtypes).
    EXPECT_EQ(catalogVectors(FWD).size(), 384u);
    EXPECT_EQ(catalogVectors(BWD).size(), 256u);
}

TEST(TestJitkcConvDepthwiseMfmaEngine, NoWorkspaceAndOneScore)
{
    REQUIRE_TREE();
    auto shape = nhwc3x3();
    shape.dataType = data_objects::DataType::HALF;
    const GraphFixture fixture(buildGraph(specFor(shape, ConvDirection::FORWARD)),
                               gfx950Properties("gfx942"));
    const auto pack = packOf(FWD);
    const auto bound = matchesGraph(pack, fixture.context());
    ASSERT_TRUE(bound.has_value());
    const auto kernel = kernelOf(FWD, vector("f16", "NHWC", 16, 3, 1, 8, 1));
    EXPECT_EQ(dispatchHandler(pack).workspaceBytes(fixture.context(), *bound, kernel), 0u);
    EXPECT_EQ(scoreKernel(pack, fixture.context(), kernel, *bound), 1.0);
}

std::ptrdiff_t position(const std::vector<int64_t>& ids, int64_t id)
{
    return std::find(ids.begin(), ids.end(), id) - ids.begin();
}

TEST(TestJitkcConvDepthwiseMfmaOrder, AfterTheProviderEnginesAndBeforeTheNaiveFloor)
{
    using hipdnn_data_sdk::utilities::engineNameToId;
    const auto fwd = engineNameToId("jitkc:conv_depthwise_mfma_fwd");
    const auto bwd = engineNameToId("jitkc:conv_depthwise_mfma_bwd");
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
