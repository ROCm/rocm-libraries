// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_FLYDSL)

#include <gtest/gtest.h>

#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdSchemaGate.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaObjectTestSupport.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaRdnaTestGraphs.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{
using namespace hipdnn_plugin_sdk::ingestor;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using hipdnn_flatbuffers_sdk::data_objects::DataType;

bool installedSupports(const PackSymbols& engine, const SdpaGraphSpec& spec)
{
    const auto& set = loadedSet(engine.engineName);
    const GraphFixture graph(buildFlydslSdpaRdnaGraph(spec), devicePropertiesFor("gfx1250"));
    const auto bound = matchesGraph(engine, graph.context());
    if(!bound.has_value())
    {
        return false;
    }
    for(const auto& pack : set.packs)
    {
        for(const auto& descriptor : pack.kernels)
        {
            KernelDefinition kernel{descriptor.id,
                                    pack.id,
                                    pack.dispatchId,
                                    descriptor.source,
                                    descriptor.metadata,
                                    descriptor.priority,
                                    descriptor.arch.empty() ? pack.arch : descriptor.arch,
                                    descriptor.originDirectory,
                                    descriptor.name,
                                    descriptor.treeRoot,
                                    descriptor.sources,
                                    nullptr,
                                    nullptr};
            fillStagedMetadataDefaults(kernel, set.schema);
            if(matchesKernel(engine, graph.context(), kernel, *bound))
            {
                return true;
            }
        }
    }
    return false;
}

TEST(TestFlydslSdpaGfx1250Packs, InstalledCatalogCoversIndependentPairsAndArbitraryGqa)
{
    SdpaGraphSpec spec;
    spec.heads = 60;
    spec.kvHeads = 12;
    spec.valueHeads = 20;
    for(const auto type : {DataType::HALF, DataType::BFLOAT16})
    {
        spec.dataType = type;
        for(int64_t qk = 8; qk <= 512; qk += 8)
        {
            spec.headDim = qk;
            for(const int64_t value : {8, 64, 248, 512})
            {
                spec.valueHeadDim = value;
                EXPECT_TRUE(installedSupports(FLYDSL_SDPA_GFX1250, spec))
                    << "qk=" << qk << " v=" << value;
            }
        }
    }
}

TEST(TestFlydslSdpaGfx1250Packs, InstalledMlaCatalogCoversRuntimeWidthsAndRejectsOutOfTierPairs)
{
    SdpaGraphSpec spec;
    spec.valueHeadDim = 512;
    for(const auto type : {DataType::HALF, DataType::BFLOAT16})
    {
        spec.dataType = type;
        for(int64_t qk = 520; qk <= 1024; qk += 8)
        {
            spec.headDim = qk;
            EXPECT_TRUE(installedSupports(FLYDSL_SDPA_GFX1250, spec)) << qk;
        }
        spec.headDim = 1032;
        EXPECT_FALSE(installedSupports(FLYDSL_SDPA_GFX1250, spec));
        spec.headDim = 640;
        spec.valueHeadDim = 504;
        EXPECT_FALSE(installedSupports(FLYDSL_SDPA_GFX1250, spec));
        spec.valueHeadDim = 512;
        auto dropping = spec;
        setDropout(dropping, 0.2F);
        EXPECT_FALSE(installedSupports(FLYDSL_SDPA_GFX1250, dropping));
    }
}

TEST(TestFlydslSdpaGfx1250Packs, InstalledFloatCatalogBoundsEachWidthIndependently)
{
    SdpaGraphSpec spec;
    spec.dataType = DataType::FLOAT;
    for(int64_t width = 8; width < 512; width += 8)
    {
        spec.headDim = width;
        spec.valueHeadDim = 512;
        EXPECT_TRUE(installedSupports(FLYDSL_SDPA_GFX1250, spec)) << width;
        spec.headDim = 512;
        spec.valueHeadDim = width;
        EXPECT_TRUE(installedSupports(FLYDSL_SDPA_GFX1250, spec)) << width;
    }
    spec.headDim = 520;
    EXPECT_FALSE(installedSupports(FLYDSL_SDPA_GFX1250, spec));
    spec.headDim = 128;
    spec.valueHeadDim = 520;
    EXPECT_FALSE(installedSupports(FLYDSL_SDPA_GFX1250, spec));

    spec.headDim = 400;
    spec.valueHeadDim = 512;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    EXPECT_TRUE(installedSupports(FLYDSL_SDPA_GFX1250, spec));
    auto dropping = spec;
    setDropout(dropping, 0.2F);
    EXPECT_FALSE(installedSupports(FLYDSL_SDPA_GFX1250, dropping));

    spec.headDim = 128;
    spec.valueHeadDim = 64;
    spec.withBias = true;
    spec.biasDims = {spec.batch, spec.heads, spec.seqLenQ, spec.seqLenKv};
    spec.biasStrides = {spec.seqLenKv, 0, 0, 1};
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    setDropout(spec, 0.2F);
    EXPECT_TRUE(installedSupports(FLYDSL_SDPA_GFX1250, spec));
}

TEST(TestFlydslSdpaGfx1250Packs, InstalledCatalogServesExpandedBiasInBothBiasPrecisions)
{
    SdpaGraphSpec spec;
    spec.heads = spec.kvHeads = 32;
    spec.seqLenQ = spec.seqLenKv = 256;
    spec.withBias = true;
    spec.biasDims = {2, 32, 256, 256};
    spec.biasStrides = {256, 0, 0, 1};
    for(const auto biasType : {DataType::BFLOAT16, DataType::FLOAT})
    {
        spec.biasDataType = biasType;
        EXPECT_TRUE(installedSupports(FLYDSL_SDPA_GFX1250, spec));
        EXPECT_FALSE(installedSupports(FLYDSL_SDPA_GFX1250_PREFILL, spec));
    }
}

TEST(TestFlydslSdpaGfx1250Packs, InstalledCatalogPreservesScaleDropoutBiasPaddingAndHeadPadCoverage)
{
    for(const auto type : {DataType::HALF, DataType::BFLOAT16, DataType::FLOAT})
    {
        SdpaGraphSpec spec;
        spec.dataType = type;
        spec.headDim = 55;
        spec.stats = SdpaStats::LSE;
        spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
        setPadding(spec, {0, 19}, {0, 37});
        spec.scaleKind = SdpaScale::RUNTIME_TENSOR;
        EXPECT_TRUE(installedSupports(FLYDSL_SDPA_GFX1250, spec));
        spec.withBias = true;
        spec.biasDims = {1, 1, 1, 128};
        EXPECT_TRUE(installedSupports(FLYDSL_SDPA_GFX1250, spec));
        spec.withBias = false;
        spec.headDim = 80;
        if(type != DataType::FLOAT)
        {
            spec.valueHeadDim = 128;
        }
        spec.dropoutProbability = 0.2F;
        spec.withDropoutSeed = true;
        spec.withDropoutOffset = true;
        spec.withRngDump = true;
        EXPECT_TRUE(installedSupports(FLYDSL_SDPA_GFX1250, spec));
    }
}

TEST(TestFlydslSdpaGfx1250PrefillPacks, InstalledPerformanceCohortsHonorExactPairsRatiosAndMasks)
{
    for(const auto type : {DataType::HALF, DataType::BFLOAT16})
    {
        for(const auto pair :
            {std::pair<int64_t, int64_t>{64, 64}, {128, 128}, {192, 128}, {256, 256}})
        {
            for(const int64_t ratio : {1, 4, 8})
            {
                SdpaGraphSpec spec;
                spec.dataType = type;
                spec.headDim = pair.first;
                spec.valueHeadDim = pair.second;
                spec.kvHeads = 2;
                spec.heads = ratio * spec.kvHeads;
                EXPECT_TRUE(installedSupports(FLYDSL_SDPA_GFX1250_PREFILL, spec));
                spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
                spec.leftBound = 9;
                spec.rightBound = 3;
                spec.stats = SdpaStats::LSE;
                EXPECT_TRUE(installedSupports(FLYDSL_SDPA_GFX1250_PREFILL, spec));
                if(pair.first == 128 && pair.second == 128)
                {
                    spec.withSink = true;
                    EXPECT_TRUE(installedSupports(FLYDSL_SDPA_GFX1250_PREFILL, spec));
                }
            }
        }
    }
    SdpaGraphSpec unsupported;
    unsupported.heads = 12;
    unsupported.kvHeads = 4;
    EXPECT_FALSE(installedSupports(FLYDSL_SDPA_GFX1250_PREFILL, unsupported));
    EXPECT_TRUE(installedSupports(FLYDSL_SDPA_GFX1250, unsupported));
}

TEST(TestFlydslSdpaGfx1250Packs, CumulativeLengthsReachTheMatcher)
{
    const auto buffer = schema_gate::buildStampedCumulativeLengthForwardGraph();
    const schema_gate::GraphWrapper graph(buffer.GetBufferPointer(), buffer.GetSize());
    for(const auto* name : {"hipkernel:flydsl_sdpa_gfx1250",
                            "hipkernel:flydsl_sdpa_gfx1250_prefill",
                            "hipkernel:flydsl_sdpa_rdna_decode"})
    {
        SCOPED_TRACE(name);
        const auto& set = loadedSet(name);
        EXPECT_EQ(set.engine.sdkVersion.str(), "1.6.0");
        schema_gate::GatedEngine engine(set, "gfx1250");
        const auto recorder
            = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
#ifdef HIPDNN_GFX1250_SDPA_ALGORITHMS
        if(std::string_view(name) == "hipkernel:flydsl_sdpa_gfx1250")
        {
            EXPECT_TRUE(engine.applicable(graph));
            EXPECT_TRUE(engine.providerApplicable(graph));
        }
        else
#endif
        {
            EXPECT_FALSE(engine.applicable(graph));
            EXPECT_FALSE(engine.providerApplicable(graph));
        }
        EXPECT_FALSE(recorder.hasLogContaining(HIPDNN_SEV_INFO, schema_gate::SCHEMA_GATE_LOG));
    }
}
} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_FLYDSL
