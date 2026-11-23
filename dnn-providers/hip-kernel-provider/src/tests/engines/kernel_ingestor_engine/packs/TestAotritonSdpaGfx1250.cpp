// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>

#include <gtest/gtest.h>

#include "engines/kernel_ingestor_engine/packs/FlydslSdpaRdnaTestGraphs.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine::testing
{
namespace
{
using namespace hipdnn_plugin_sdk::ingestor;

constexpr PackSymbols AOTRITON{"hipkernel:aotriton_sdpa_gfx1250",
                               "hipkernel.aotriton_sdpa_gfx1250.graph_match",
                               "",
                               "hipkernel.aotriton_sdpa_gfx1250.kernel_match",
                               "hipkernel.aotriton_sdpa_gfx1250.score",
                               "hipkernel.aotriton_sdpa_gfx1250.dispatch",
                               "",
                               "",
                               ""};

DeviceProperties testGfx1250()
{
    DeviceProperties properties;
    properties.gcnArchName = "gfx1250:xnack-";
    properties.warpSize = 32;
    properties.multiProcessorCount = 64;
    properties.sharedMemPerBlock = 65536;
    return properties;
}

bool graphSupported(const SdpaGraphSpec& spec)
{
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec), testGfx1250());
    return matchesGraph(AOTRITON, fixture.context()).has_value();
}

TEST(TestAotritonSdpaGfx1250, OnlyMatchesGfx1250AndDoesNotFlattenIndependentWidths)
{
    SdpaGraphSpec spec;
    spec.heads = 12;
    spec.kvHeads = 4;
    spec.headDim = 80;
    spec.valueHeadDim = 192;
    spec.stats = SdpaStats::LSE;
    spec.statsSequenceMajor = true;
    spec.scaleKind = SdpaScale::RUNTIME_TENSOR;
    EXPECT_TRUE(graphSupported(spec));
    auto props = testGfx1250();
    props.gcnArchName = "gfx1251";
    const GraphFixture otherArch(buildFlydslSdpaRdnaGraph(spec), std::move(props));
    EXPECT_FALSE(matchesGraph(AOTRITON, otherArch.context()).has_value());
    spec.valueHeads = 6; // Both divide Hq, but this kernel uses K's head index for V.
    EXPECT_FALSE(graphSupported(spec));
    spec.valueHeads.reset();
    spec.kvHeads = 5;
    EXPECT_FALSE(graphSupported(spec));
    spec.kvHeads = 4;
    spec.valueHeadDim = 257;
    EXPECT_FALSE(graphSupported(spec));
}

TEST(TestAotritonSdpaGfx1250, RejectsUnsupportedBoundsScaleStatsAndStorage)
{
    SdpaGraphSpec spec;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.seqLenQ = 37;
    spec.seqLenKv = 21;
    spec.scale = -0.125F;
    spec.stats = SdpaStats::LSE;
    ASSERT_TRUE(graphSupported(spec));
    for(const int64_t bound : {-2, 1})
    {
        auto bad = spec;
        bad.rightBound = bound;
        EXPECT_FALSE(graphSupported(bad));
    }
    auto bad = spec;
    bad.leftBound = 3;
    EXPECT_FALSE(graphSupported(bad));
    bad = spec;
    bad.withBias = true;
    EXPECT_FALSE(graphSupported(bad));
    bad = spec;
    bad.stats = SdpaStats::LSE_WRONG_SHAPE;
    EXPECT_FALSE(graphSupported(bad));
    bad = spec;
    bad.statsBatchStride = 1;
    EXPECT_FALSE(graphSupported(bad));
    bad = spec;
    bad.outputSequenceStride = 1;
    EXPECT_FALSE(graphSupported(bad));
    bad = spec;
    bad.querySequenceStride = std::numeric_limits<int64_t>::max();
    EXPECT_FALSE(graphSupported(bad));
    bad = spec;
    bad.scale = std::numeric_limits<float>::infinity();
    EXPECT_FALSE(graphSupported(bad));
    bad = spec;
    bad.scaleKind = SdpaScale::DEVICE_TENSOR;
    EXPECT_FALSE(graphSupported(bad));
}

TEST(TestAotritonSdpaGfx1250, SelectsSmallestWidthAndRectangularSequenceBinAndValidatesAbi)
{
    SdpaGraphSpec spec;
    spec.seqLenQ = 256;
    spec.seqLenKv = 64;
    spec.headDim = 64;
    spec.valueHeadDim = 73;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec), testGfx1250());
    const auto ctx = fixture.context();
    const auto bound = matchesGraph(AOTRITON, ctx);
    ASSERT_TRUE(bound.has_value());

    KernelDefinition candidate;
    candidate.source.kind = KernelSourceKind::KPACK;
    candidate.metadata = {{"dtype", std::string("bf16")},
                          {"head_dim_max", int64_t{128}},
                          {"padded_head", int64_t{1}},
                          {"causal_type", int64_t{1}},
                          {"persistent_type", int64_t{2}},
                          {"grid_cu_multip", int64_t{2}},
                          {"seq_bins", int64_t{1} << 3},
                          {"block_m", int64_t{32}},
                          {"block_n", int64_t{32}},
                          {"block_size", int64_t{256}},
                          {"shared_bytes", int64_t{4096}},
                          {"kernarg_size", int64_t{224}}};
    ASSERT_TRUE(matchesKernel(AOTRITON, ctx, candidate, *bound));
    auto aligned = candidate;
    aligned.metadata["vector_aligned"] = int64_t{1};
    // With Dv=73 the token-major pitches are not 16-byte aligned.
    EXPECT_FALSE(matchesKernel(AOTRITON, ctx, aligned, *bound));
    EXPECT_EQ(dispatchHandler(AOTRITON).workspaceBytes(ctx, *bound, candidate), sizeof(int32_t));
    // A wrong record must be rejected at selection, not produce a bad launch.
    constexpr std::array<std::pair<const char*, int64_t>, 9> incompatibleFields{{
        {"head_dim_max", 64},
        {"head_dim_max", 256},
        {"padded_head", 0},
        {"seq_bins", 1 << 1}, // Swapped Q/K bins.
        {"causal_type", 2},
        {"persistent_type", 0},
        {"block_size", 512},
        {"shared_bytes", 65537},
        {"kernarg_size", 208}, // Drops the two Triton scratch slots.
    }};
    for(const auto& [name, wrong] : incompatibleFields)
    {
        SCOPED_TRACE(name);
        auto incompatible = candidate;
        incompatible.metadata[name] = wrong;
        EXPECT_FALSE(matchesKernel(AOTRITON, ctx, incompatible, *bound));
    }

    auto unavailable = testGfx1250();
    unavailable.multiProcessorCount = 0;
    const GraphFixture noGeometry(buildFlydslSdpaRdnaGraph(spec), std::move(unavailable));
    EXPECT_FALSE(matchesKernel(AOTRITON, noGeometry.context(), candidate, *bound));
}

TEST(TestAotritonSdpaGfx1250, FourWaveCausalOnlyMatchesQualifiedShapesAndAbi)
{
    SdpaGraphSpec spec;
    spec.headDim = 128;
    spec.seqLenQ = 1024;
    spec.seqLenKv = 1025;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    KernelDefinition candidate;
    candidate.source.kind = KernelSourceKind::KPACK;
    candidate.metadata = {{"dtype", std::string("bf16")},
                          {"head_dim_max", int64_t{128}},
                          {"padded_head", int64_t{0}},
                          {"causal_type", int64_t{2}},
                          {"persistent_type", int64_t{0}},
                          {"grid_cu_multip", int64_t{2}},
                          {"seq_bins", int64_t{1} << 8},
                          {"block_m", int64_t{64}},
                          {"block_n", int64_t{64}},
                          {"block_size", int64_t{128}},
                          {"shared_bytes", int64_t{16384}},
                          {"vector_aligned", int64_t{1}},
                          {"kernarg_size", int64_t{200}}};
    const GraphFixture qualified(buildFlydslSdpaRdnaGraph(spec), testGfx1250());
    const auto ctx = qualified.context();
    const auto bound = matchesGraph(AOTRITON, ctx);
    ASSERT_TRUE(bound.has_value());
    ASSERT_TRUE(matchesKernel(AOTRITON, ctx, candidate, *bound));
    EXPECT_EQ(dispatchHandler(AOTRITON).workspaceBytes(ctx, *bound, candidate), 0U);

    auto wrongAbi = candidate;
    wrongAbi.metadata["persistent_type"] = int64_t{2};
    wrongAbi.metadata["kernarg_size"] = int64_t{216};
    EXPECT_FALSE(matchesKernel(AOTRITON, ctx, wrongAbi, *bound));

    for(const auto len : {1023, 8193})
    {
        auto outsideWindow = spec;
        outsideWindow.seqLenQ = len; // Still in the same upstream LUT bin.
        const GraphFixture graph(buildFlydslSdpaRdnaGraph(outsideWindow), testGfx1250());
        EXPECT_FALSE(matchesKernel(AOTRITON, graph.context(), candidate, *bound));
    }
    auto unaligned = spec;
    unaligned.queryBatchStride = spec.seqLenQ * spec.heads * spec.headDim + 1;
    const GraphFixture graph(buildFlydslSdpaRdnaGraph(unaligned), testGfx1250());
    EXPECT_FALSE(matchesKernel(AOTRITON, graph.context(), candidate, *bound));
}
} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine::testing
