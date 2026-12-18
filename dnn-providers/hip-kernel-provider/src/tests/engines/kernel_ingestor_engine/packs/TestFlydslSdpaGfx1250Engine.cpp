// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_FLYDSL)

#include <algorithm>
#include <array>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslNormDeviceTestSupport.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaGfx1250Common.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaObjectTestSupport.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaRdnaCommon.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaRdnaTestGraphs.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaRngDump.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{
using namespace hipdnn_plugin_sdk::ingestor;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using hipdnn_flatbuffers_sdk::data_objects::DataType;

KernelDefinition generalCandidate(const SdpaGraphSpec& spec)
{
    const bool f32 = spec.dataType == DataType::FLOAT;
    const bool drops = spec.dropoutProbability.value_or(0.0F) > 0;
    const bool wide = !f32 && !drops && spec.headDim > 512;
    int64_t width = 512;
    if(wide)
    {
        width = 1024;
    }
    else if(f32 || drops)
    {
        width = 256;
    }
    std::string dtype = "bf16";
    if(f32)
    {
        dtype = "f32";
    }
    else if(spec.dataType == DataType::HALF)
    {
        dtype = "f16";
    }
    KernelDefinition kernel;
    kernel.metadata = {
        {"dtype", dtype},
        {"head_dim", int64_t{0}},
        {"head_dim_v", wide ? int64_t{512} : int64_t{0}},
        {"head_dim_max", width},
        {"v_mask", wide ? int64_t{0} : int64_t{1}},
        {"causal",
         spec.rightBound.value_or(spec.mask == SdpaMask::NONE ? -1 : 0) >= 0 ? int64_t{1}
                                                                             : int64_t{0}},
        {"block_m", int64_t{32}},
        {"block_n", int64_t{32}},
        {"dv_split", wide ? int64_t{4} : width / (f32 ? 64 : 128)},
        {"hd_pair", f32 ? int64_t{0} : int64_t{1}},
        {"has_bias", spec.withBias ? int64_t{1} : int64_t{0}},
        {"bias_q", spec.withBias && spec.biasDataType != DataType::FLOAT ? int64_t{1} : int64_t{0}},
        {"has_sink", spec.withSink ? int64_t{1} : int64_t{0}},
        {"has_dropout", drops ? int64_t{1} : int64_t{0}}};
    return kernel;
}

KernelDefinition fastCandidate(const SdpaGraphSpec& spec)
{
    auto kernel = generalCandidate(spec);
    const auto v = spec.valueHeadDim.value_or(spec.headDim);
    const auto tiles = v == 256 ? int64_t{1} : int64_t{2};
    kernel.metadata["head_dim"] = spec.headDim;
    kernel.metadata["head_dim_v"] = v;
    kernel.metadata["head_dim_max"] = spec.headDim;
    kernel.metadata["gqa_ratio"] = spec.heads / spec.kvHeads;
    kernel.metadata["query_tiles"] = tiles;
    kernel.metadata["block_m"] = 128 * tiles;
    kernel.metadata["block_n"] = spec.headDim <= 128 && v <= 128 ? int64_t{128} : int64_t{64};
    kernel.metadata["block_threads"] = int64_t{256};
    kernel.metadata["aligned_causal"] = int64_t{0};
    kernel.metadata["causal"]
        = spec.mask != SdpaMask::NONE || spec.leftBound.has_value() || spec.rightBound.has_value()
              ? int64_t{1}
              : int64_t{0};
    return kernel;
}

bool supports(const PackSymbols& engine, const SdpaGraphSpec& spec, const KernelDefinition& kernel)
{
    const GraphFixture graph(buildFlydslSdpaRdnaGraph(spec), devicePropertiesFor("gfx1250"));
    const auto bound = matchesGraph(engine, graph.context());
    return bound.has_value() && matchesKernel(engine, graph.context(), kernel, *bound);
}

TEST(TestFlydslSdpaGfx1250Graph, TargetsOnlyConcreteGfx1250)
{
    for(const auto* engine : {&FLYDSL_SDPA_GFX1250, &FLYDSL_SDPA_GFX1250_PREFILL})
    {
        for(const auto* arch : {"gfx1201", "gfx12-generic", "gfx1151", "gfx950"})
        {
            const GraphFixture graph(buildFlydslSdpaRdnaGraph(), devicePropertiesFor(arch));
            EXPECT_FALSE(matchesGraph(*engine, graph.context()).has_value()) << arch;
        }
        const GraphFixture graph(buildFlydslSdpaRdnaGraph(), devicePropertiesFor("gfx1250:xnack-"));
        EXPECT_TRUE(matchesGraph(*engine, graph.context()).has_value());
    }
}

TEST(TestFlydslSdpaGfx1250Graph, WideTransportGeneralizesAcrossBatchGqaLayoutScaleAndStats)
{
    SdpaGraphSpec spec;
    spec.batch = 1;
    spec.heads = 16;
    spec.kvHeads = 4;
    spec.headDim = 256;
    spec.seqLenQ = 2048;
    spec.seqLenKv = 3072;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    spec.statsSequenceMajor = true;
    spec.scale = 0.0625F;
    const auto incumbent = generalCandidate(spec);
    auto candidate = incumbent;
    candidate.metadata["head_dim_max"] = int64_t{256};
    candidate.metadata["dv_split"] = int64_t{1};
    candidate.metadata["q_resident"] = int64_t{1};
    candidate.metadata["wide_transport"] = int64_t{1};
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250, spec, candidate));
    // Generalized across KV tails, non-compact strides, BHSD, multi-batch,
    // different GQA ratios, absent stats, arbitrary scales, and sliding windows.
    auto generalized = spec;
    generalized.batch = 4;
    generalized.heads = 32;
    generalized.kvHeads = 2;
    generalized.seqLenQ = 512;
    generalized.seqLenKv = 777;
    generalized.layout = SdpaLayout::BHSD;
    generalized.stats = SdpaStats::NONE;
    generalized.scale = 0.125F;
    generalized.leftBound = 63;
    generalized.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250, generalized, candidate));
    auto strided = spec;
    strided.keySequenceStride = 1025;
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250, strided, candidate));

    // True kernel invariants still enforced: Sq >= 512, causal, exact (D, Dv), BF16 at D=256.
    auto shortQ = spec;
    shortQ.seqLenQ = 511;
    EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250, shortQ, candidate));
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250, shortQ, incumbent));
    auto unmasked = spec;
    unmasked.mask = SdpaMask::NONE;
    EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250, unmasked, candidate));
    auto fp16Wide = spec;
    fp16Wide.dataType = DataType::HALF;
    EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250, fp16Wide, candidate));
    auto unequalV = spec;
    unequalV.valueHeadDim = 128;
    EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250, unequalV, candidate));
}

TEST(TestFlydslSdpaGfx1250Graph, MixedAndSmallWideTransportMatchTrueInvariants)
{
    SdpaGraphSpec spec;
    spec.batch = 2;
    spec.heads = 32;
    spec.kvHeads = 8;
    spec.dataType = DataType::HALF;
    spec.headDim = 192;
    spec.valueHeadDim = 128;
    spec.seqLenQ = 1536;
    spec.seqLenKv = 2304;
    spec.layout = SdpaLayout::BHSD;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.stats = SdpaStats::NONE;
    spec.scale = 0.1F;
    const auto fallback = generalCandidate(spec);
    auto transport = fallback;
    transport.metadata["head_dim"] = int64_t{192};
    transport.metadata["head_dim_max"] = int64_t{192};
    transport.metadata["head_dim_v"] = int64_t{128};
    transport.metadata["v_mask"] = int64_t{0};
    transport.metadata["dv_split"] = int64_t{1};
    transport.metadata["wide_transport"] = int64_t{1};
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250, spec, transport));
    spec.seqLenQ = 512;
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250, spec, transport));
    spec.seqLenQ = 511;
    EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250, spec, transport));
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250, spec, fallback));

    SdpaGraphSpec d64;
    d64.batch = 4;
    d64.heads = 16;
    d64.kvHeads = 16;
    d64.dataType = DataType::BFLOAT16;
    d64.headDim = 64;
    d64.seqLenQ = 512;
    d64.seqLenKv = 640;
    d64.layout = SdpaLayout::BHSD;
    d64.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    d64.stats = SdpaStats::NONE;
    auto d64Transport = generalCandidate(d64);
    d64Transport.metadata["head_dim_max"] = int64_t{64};
    d64Transport.metadata["dv_split"] = int64_t{1};
    d64Transport.metadata["wide_transport"] = int64_t{1};
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250, d64, d64Transport));
    d64.seqLenQ = 511;
    EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250, d64, d64Transport));
}

TEST(TestFlydslSdpaGfx1250Graph, FloatWmmaDeclinesRowDependentMaskAndHeadPadding)
{
    SdpaGraphSpec spec;
    spec.dataType = DataType::FLOAT;
    spec.headDim = 32;
    spec.mask = SdpaMask::NONE;
    auto kernel = generalCandidate(spec);
    kernel.metadata["head_dim"] = spec.headDim;
    kernel.metadata["head_dim_v"] = spec.headDim;
    kernel.metadata["head_dim_max"] = spec.headDim;
    kernel.metadata["v_mask"] = int64_t{0};
    kernel.metadata["dv_split"] = int64_t{1};
    kernel.metadata["fp32_wmma"] = int64_t{1};
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250, spec, kernel));

    // A left-only window still uses the noncausal object family.
    spec.leftBound = 31;
    EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250, spec, kernel));
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250, spec, generalCandidate(spec)));

    spec.leftBound.reset();
    spec.headDim = 31;
    EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250, spec, kernel));
}

TEST(TestFlydslSdpaGfx1250Graph, DirectFloatWmmaServesPlainUnequalAndNonExactHeads)
{
    SdpaGraphSpec spec;
    spec.dataType = DataType::FLOAT;
    spec.mask = SdpaMask::NONE;
    spec.batch = 2;
    spec.heads = 12;
    spec.kvHeads = 3;
    spec.seqLenQ = 159;
    spec.seqLenKv = 613;
    spec.headDim = 219;
    spec.stats = SdpaStats::LSE;
    auto kernel = generalCandidate(spec);
    kernel.metadata["direct_odd"] = int64_t{1};
    kernel.metadata["fp32_wmma"] = int64_t{1};
    kernel.metadata["block_m"] = int64_t{64};
    kernel.metadata["block_n"] = int64_t{64};
    kernel.metadata["dv_split"] = int64_t{2};

    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250, spec, kernel));
    spec.layout = SdpaLayout::BHSD;
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250, spec, kernel));
    auto masked = spec;
    masked.leftBound = 63;
    EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250, masked, kernel));
    auto strided = spec;
    strided.keySequenceStride = 224;
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250, strided, kernel));
    auto differentValue = spec;
    differentValue.valueHeadDim = 203;
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250, differentValue, kernel));
    auto longKv = spec;
    longKv.seqLenKv = 705;
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250, longKv, kernel));

    // Plain FP32 unequal-D pairs with max(D, Dv) > 64 (e.g. 192, 128) match direct FP32 WMMA
    // in both BSHD and BHSD, while small <=64 pairs (64, 32), causal, bias, exact equal-width,
    // and >256 decline.
    for(const auto& [qk, v] : std::array{std::pair{192, 128}, std::pair{64, 32}})
    {
        for(const auto layout : {SdpaLayout::BSHD, SdpaLayout::BHSD})
        {
            SdpaGraphSpec pairSpec;
            pairSpec.dataType = DataType::FLOAT;
            pairSpec.mask = SdpaMask::NONE;
            pairSpec.layout = layout;
            pairSpec.batch = 2;
            pairSpec.heads = 8;
            pairSpec.kvHeads = 2;
            pairSpec.seqLenQ = 128;
            pairSpec.seqLenKv = 128;
            pairSpec.headDim = qk;
            pairSpec.valueHeadDim = v;
            EXPECT_EQ(supports(FLYDSL_SDPA_GFX1250, pairSpec, kernel), std::max(qk, v) > 64);

            auto causalSpec = pairSpec;
            causalSpec.mask = SdpaMask::TOP_LEFT_CAUSAL;
            EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250, causalSpec, kernel));

            auto biasSpec = pairSpec;
            biasSpec.withBias = true;
            EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250, biasSpec, kernel));
        }
    }

    SdpaGraphSpec exactSpec;
    exactSpec.dataType = DataType::FLOAT;
    exactSpec.mask = SdpaMask::NONE;
    exactSpec.headDim = 128;
    EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250, exactSpec, kernel));
    exactSpec.headDim = 64;
    EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250, exactSpec, kernel));
    exactSpec.headDim = 264;
    EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250, exactSpec, kernel));
}

TEST(TestFlydslSdpaGfx1250Graph, SixteenBitSinkFallsThroughFromPrefillToGeneral)
{
    for(const auto type : {DataType::BFLOAT16, DataType::HALF})
    {
        SdpaGraphSpec spec;
        spec.dataType = type;
        spec.headDim = 128;
        spec.heads = 8;
        spec.kvHeads = 2;
        spec.seqLenQ = 256;
        spec.seqLenKv = 256;
        spec.withSink = true;
        spec.sinkDataType = type;
        EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250_PREFILL, spec, fastCandidate(spec)));
        EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250, spec, generalCandidate(spec)));

        spec.sinkDataType = DataType::FLOAT;
        EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250_PREFILL, spec, fastCandidate(spec)));
        EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250, spec, generalCandidate(spec)));
    }
}

TEST(TestFlydslSdpaGfx1250Graph, IndependentHeadsAndAllRuntimeHeadPairsRemainSupported)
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
            for(const int64_t v : {8, 64, 248, 512})
            {
                spec.valueHeadDim = v;
                EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250, spec, generalCandidate(spec)))
                    << "qk=" << qk << " v=" << v;
            }
        }
    }
    spec.valueHeads = 7;
    EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250, spec, generalCandidate(spec)));
}

TEST(TestFlydslSdpaGfx1250Graph, ExpandedBiasAllowsZeroButNotNegativeOrOversizedStrides)
{
    SdpaGraphSpec spec;
    spec.heads = spec.kvHeads = 32;
    spec.seqLenQ = spec.seqLenKv = 256;
    spec.withBias = true;
    spec.biasDims = {2, 32, 256, 256};
    spec.biasStrides = {256, 0, 0, 1};
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250, spec, generalCandidate(spec)));
    EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250_PREFILL, spec, fastCandidate(spec)));
    spec.biasStrides[2] = -1;
    EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250, spec, generalCandidate(spec)));
    spec.biasStrides[2] = 0;
    spec.biasDims[1] = 16; // A non-unit axis must have the full extent even at stride zero.
    EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250, spec, generalCandidate(spec)));

    spec.seqLenQ = spec.seqLenKv = 2;
    spec.biasDims = {2, 32, 2, 2};
    const int64_t lastSafeRowStride
        = std::numeric_limits<int32_t>::max() / static_cast<int64_t>(sizeof(float)) - 2;
    spec.biasStrides = {0, 0, lastSafeRowStride, 1};
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250, spec, generalCandidate(spec)));
    ++spec.biasStrides[2];
    EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250, spec, generalCandidate(spec)));
}

TEST(TestFlydslSdpaGfx1250Graph, RuntimeMlaRowDoesNotEncroachOnTheNarrowerTier)
{
    SdpaGraphSpec spec;
    spec.headDim = 520;
    spec.valueHeadDim = 512;
    const auto wide = generalCandidate(spec);
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250, spec, wide));
    spec.headDim = 512;
    EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250, spec, wide));
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250, spec, generalCandidate(spec)));
}

TEST(TestFlydslSdpaGfx1250Graph, FiniteScaleUsesPlainCandidateIncludingDynamicHostScalar)
{
    SdpaGraphSpec spec;
    for(const auto scale : {0.0F, -0.5F, std::numeric_limits<float>::denorm_min(), 1.0F})
    {
        spec.scale = scale;
        EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250, spec, generalCandidate(spec)));
        EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250_PREFILL, spec, fastCandidate(spec)));
    }
    spec.scaleKind = SdpaScale::RUNTIME_TENSOR;
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250, spec, generalCandidate(spec)));
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250_PREFILL, spec, fastCandidate(spec)));
    spec.scaleKind = SdpaScale::ABSENT;
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250, spec, generalCandidate(spec)));
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250_PREFILL, spec, fastCandidate(spec)));
    spec.scaleKind = SdpaScale::VALUE;
    spec.scale = std::numeric_limits<float>::infinity();
    EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250, spec, generalCandidate(spec)));
}

TEST(TestFlydslSdpaGfx1250Graph, PerformanceRefusalsNeverRemoveGeneralCoverage)
{
    std::vector<SdpaGraphSpec> cases;
    SdpaGraphSpec independent;
    independent.heads = 12;
    independent.kvHeads = 4;
    independent.valueHeads = 6;
    cases.push_back(independent);
    SdpaGraphSpec oddGqa;
    oddGqa.heads = 12;
    oddGqa.kvHeads = 4;
    cases.push_back(oddGqa);
    SdpaGraphSpec padded;
    setPadding(padded, {0, 17}, {0, 31});
    cases.push_back(padded);
    SdpaGraphSpec used;
    setPacked(used, {19, 31}, {37, 13});
    used.seqLenQ = 31;
    used.seqLenKv = 37;
    setPadding(used, {12, 20}, {17, 0});
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250, used, generalCandidate(used)));
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250_PREFILL, used, fastCandidate(used)));
    SdpaGraphSpec bias;
    bias.withBias = true;
    bias.biasDims = {1, 1, 1, 128};
    cases.push_back(bias);
    SdpaGraphSpec dropout;
    dropout.dropoutProbability = 0.2F;
    dropout.withDropoutSeed = true;
    dropout.withDropoutOffset = true;
    dropout.valueHeadDim = 128;
    cases.push_back(dropout);
    SdpaGraphSpec fp32;
    fp32.dataType = DataType::FLOAT;
    cases.push_back(fp32);
    for(size_t i = 0; i < cases.size(); ++i)
    {
        const auto& spec = cases[i];
        EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250, spec, generalCandidate(spec))) << i;
        EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250_PREFILL, spec, fastCandidate(spec))) << i;
    }
}

TEST(TestFlydslSdpaGfx1250Graph, PerformanceHonorsIndependentStridesAndMasksWithinTdmBounds)
{
    SdpaGraphSpec spec;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.headDim = 128;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.leftBound = 17;
    spec.rightBound = 3;
    spec.seqLenQ = 71;
    spec.seqLenKv = 35;
    spec.querySequenceStride = 1104;
    spec.keySequenceStride = 304;
    spec.valueSequenceStride = 320;
    spec.outputSequenceStride = 1120;
    spec.queryBatchStride = 1104 * spec.seqLenQ;
    spec.keyBatchStride = 320 * spec.seqLenKv;
    spec.valueBatchStride = 320 * spec.seqLenKv;
    spec.outputBatchStride = 1120 * spec.seqLenQ;
    spec.stats = SdpaStats::LSE;
    spec.statsSequenceMajor = true;
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250_PREFILL, spec, fastCandidate(spec)));
    spec.keySequenceStride = 305;
    EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250_PREFILL, spec, fastCandidate(spec)));
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250, spec, generalCandidate(spec)));
    spec.keySequenceStride = (int64_t{1} << 30);
    EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250_PREFILL, spec, fastCandidate(spec)));
    spec.keySequenceStride.reset();
    spec.outputBatchStride = std::numeric_limits<int64_t>::max();
    EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250, spec, generalCandidate(spec)));
}

TEST(TestFlydslSdpaGfx1250Graph, PrefillDeclinesPackedSingleTokenWithUnalignedOrOversizedSeqStride)
{
    SdpaGraphSpec spec;
    spec.batch = 2;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.headDim = 128;
    spec.seqLenQ = 1;
    spec.seqLenKv = 1;
    spec.stats = SdpaStats::LSE;
    setPacked(spec, {1, 1}, {1, 1});
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250_PREFILL, spec, fastCandidate(spec)));

    const auto expectPrefillDeclinesAfterGraphMatch = [](const SdpaGraphSpec& declined) {
        const GraphFixture graph(buildFlydslSdpaRdnaGraph(declined),
                                 devicePropertiesFor("gfx1250"));
        const auto bound = matchesGraph(FLYDSL_SDPA_GFX1250_PREFILL, graph.context());
        ASSERT_TRUE(bound.has_value());
        EXPECT_FALSE(matchesKernel(
            FLYDSL_SDPA_GFX1250_PREFILL, graph.context(), fastCandidate(declined), *bound));
    };

    auto unalignedKey = spec;
    unalignedKey.keySequenceStride = 305;
    expectPrefillDeclinesAfterGraphMatch(unalignedKey);

    auto unalignedQuery = spec;
    unalignedQuery.querySequenceStride = 1025;
    expectPrefillDeclinesAfterGraphMatch(unalignedQuery);

    auto oversizedKey = spec;
    oversizedKey.keySequenceStride = (int64_t{1} << 31);
    expectPrefillDeclinesAfterGraphMatch(oversizedKey);

    auto oversizedStats = spec;
    oversizedStats.statsSequenceStride = (int64_t{1} << 31);
    expectPrefillDeclinesAfterGraphMatch(oversizedStats);
}

TEST(TestFlydslSdpaGfx1250Graph, StreamingD128AdmitsWindowedPackedAndBottomRightAboveSingleTile)
{
    SdpaGraphSpec spec;
    spec.headDim = 128;
    spec.seqLenQ = 129;
    spec.seqLenKv = 512;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    auto candidate = fastCandidate(spec);
    candidate.metadata["query_tiles"] = int64_t{1};
    candidate.metadata["block_m"] = int64_t{128};
    candidate.metadata["block_n"] = int64_t{64};
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250_PREFILL, spec, candidate));
    spec.leftBound = 63;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250_PREFILL, spec, candidate));
    auto packed = spec;
    setPacked(packed, {129, 64}, {256, 128});
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250_PREFILL, packed, candidate));
    spec.seqLenQ = 128;
    EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250_PREFILL, spec, candidate));
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250_PREFILL, spec, fastCandidate(spec)));
}

TEST(TestFlydslSdpaGfx1250Graph,
     ResidentD256GeneralizesAcrossWindowsBottomRightAndIndependentVHeads)
{
    SdpaGraphSpec spec;
    spec.dataType = DataType::BFLOAT16;
    spec.headDim = 256;
    spec.heads = 12;
    spec.kvHeads = 4;
    spec.valueHeads = 6;
    spec.seqLenQ = 256;
    spec.seqLenKv = 512;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.leftBound = 63;
    auto candidate = generalCandidate(spec);
    candidate.metadata["head_dim_max"] = int64_t{256};
    candidate.metadata["dv_split"] = int64_t{1};
    candidate.metadata["q_resident"] = int64_t{1};
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250, spec, candidate));
    spec.seqLenQ = 255;
    EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250, spec, candidate));
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250, spec, generalCandidate(spec)));
    spec.seqLenQ = 256;
    spec.valueHeadDim = 128;
    EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250, spec, candidate));
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250, spec, generalCandidate(spec)));
}

TEST(TestFlydslSdpaGfx1250Graph, SingleKvTileRequiresDenseTopLeftPrefixWithinN128)
{
    for(const auto width : {64, 128})
    {
        SCOPED_TRACE(width);
        SdpaGraphSpec spec;
        spec.heads = 8;
        spec.kvHeads = width == 64 ? 8 : 1;
        spec.headDim = width;
        spec.dataType = width == 64 ? DataType::HALF : DataType::BFLOAT16;
        spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
        spec.seqLenKv = 131072;
        spec.seqLenQ = 1;
        auto kernel = fastCandidate(spec);
        kernel.metadata["query_tiles"] = int64_t{1};
        kernel.metadata["block_m"] = int64_t{128};
        kernel.metadata["single_kv_tile"] = int64_t{1};
        EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250_PREFILL, spec, kernel));
        spec.seqLenQ = 128;
        EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250_PREFILL, spec, kernel));
        spec.seqLenQ = 129;
        EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250_PREFILL, spec, kernel));
        spec.seqLenQ = 128;
        spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
        EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250_PREFILL, spec, kernel));
        spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
        spec.leftBound = 31;
        EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250_PREFILL, spec, kernel));
    }
}

TEST(TestFlydslSdpaGfx1250Graph, WideSingleKvTileAdmitsUpToBlockNQueries)
{
    SdpaGraphSpec spec;
    spec.heads = 8;
    spec.kvHeads = 1;
    spec.headDim = 256;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.seqLenKv = 131072;
    spec.seqLenQ = 1;
    auto kernel = fastCandidate(spec);
    kernel.metadata["single_kv_tile"] = int64_t{1};
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250_PREFILL, spec, kernel));
    spec.seqLenQ = 64;
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250_PREFILL, spec, kernel));
    spec.seqLenQ = 65;
    EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250_PREFILL, spec, kernel));
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250_PREFILL, spec, fastCandidate(spec)));
}

TEST(TestFlydslSdpaGfx1250Graph, AlignedCausalGeneralizesAcrossBatchLayoutsAndBakedScales)
{
    SdpaGraphSpec spec;
    spec.batch = 4;
    spec.heads = 32;
    spec.kvHeads = 8;
    spec.headDim = 256;
    spec.seqLenQ = spec.seqLenKv = 512;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.scale = 0.125F;
    auto kernel = fastCandidate(spec);
    kernel.metadata["aligned_causal"] = int64_t{1};
    for(const auto layout : {SdpaLayout::BSHD, SdpaLayout::BHSD})
    {
        spec.layout = layout;
        EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250_PREFILL, spec, kernel));
    }
    // Kernel matches any multiple of 32; engine preference stays at Sq >= 256.
    spec.seqLenQ = spec.seqLenKv = 64;
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250_PREFILL, spec, kernel));
    spec.seqLenQ = spec.seqLenKv = 2048;
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250_PREFILL, spec, kernel));

    // True kernel invariants still enforced.
    auto odd = spec;
    odd.seqLenQ = odd.seqLenKv = 528;
    EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250_PREFILL, odd, kernel));
    auto rect = spec;
    rect.seqLenKv = 1024;
    EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250_PREFILL, rect, kernel));
    auto wrongRatio = spec;
    wrongRatio.kvHeads = 4;
    auto wrongRatioKernel = fastCandidate(wrongRatio);
    wrongRatioKernel.metadata["aligned_causal"] = int64_t{1};
    EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250_PREFILL, wrongRatio, wrongRatioKernel));
    auto windowed = spec;
    windowed.leftBound = 128;
    EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250_PREFILL, windowed, kernel));
    auto bottomRight = spec;
    bottomRight.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250_PREFILL, bottomRight, kernel));
    auto packed = spec;
    packed.batch = 2;
    packed.seqLenQ = packed.seqLenKv = 64;
    setPacked(packed, {64, 64}, {64, 64});
    EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250_PREFILL, packed, kernel));
}

TEST(TestFlydslSdpaGfx1250Graph, CarryZeroRankingRequiresMatchingInstalledRow)
{
    SdpaGraphSpec spec;
    spec.batch = 2;
    spec.heads = 32;
    spec.kvHeads = 8;
    spec.seqLenQ = spec.seqLenKv = 16384;
    spec.headDim = 128;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    spec.statsSequenceMajor = true;
    spec.scale = 0.125F;
    auto candidate = fastCandidate(spec);
    candidate.metadata["carry_zero"] = int64_t{1};
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250_PREFILL, spec, candidate));

    // Generalized across BHSD, absent stats, packed, arbitrary scales, and windows.
    auto bhsd = spec;
    bhsd.layout = SdpaLayout::BHSD;
    bhsd.stats = SdpaStats::NONE;
    bhsd.leftBound = 63;
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250_PREFILL, bhsd, candidate));
    auto packed = spec;
    setPacked(packed, {16384, 512}, {16384, 512});
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250_PREFILL, packed, candidate));

    // gqa in {1,4,8} keeps Sq < 16384 on the carry_zero=0 / M128 N64 incumbent;
    // unaligned TDM strides still decline.
    auto shorter = spec;
    shorter.seqLenQ = 16383;
    EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250_PREFILL, shorter, candidate));
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250_PREFILL, shorter, fastCandidate(shorter)));
    auto unaligned = spec;
    unaligned.keySequenceStride = 1025;
    EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250_PREFILL, unaligned, candidate));

    // gqa=16 unblocks all BF16 D128 causal graphs (any Sq) in kernelMatches,
    // while shouldPreferCarryZeroGfx1250Prefill activates at Sq >= 512.
    spec.heads = 64;
    spec.seqLenQ = spec.seqLenKv = 1024;
    spec.layout = SdpaLayout::BHSD;
    spec.stats = SdpaStats::LSE;
    for(const auto ratio : {8, 16})
    {
        SCOPED_TRACE(ratio);
        spec.kvHeads = spec.heads / ratio;
        candidate = fastCandidate(spec);
        candidate.metadata["carry_zero"] = int64_t{1};
        if(ratio == 16)
        {
            EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250_PREFILL, spec, candidate));
            auto shortGqa16 = spec;
            shortGqa16.seqLenQ = shortGqa16.seqLenKv = 64;
            EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250_PREFILL, shortGqa16, candidate));
            auto unmaskedGqa16 = spec;
            unmaskedGqa16.mask = SdpaMask::NONE;
            auto unmaskedCand = fastCandidate(unmaskedGqa16);
            unmaskedCand.metadata["carry_zero"] = int64_t{1};
            EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250_PREFILL, unmaskedGqa16, unmaskedCand));
        }
        else
        {
            EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250_PREFILL, spec, candidate));
            auto longGqa8 = spec;
            longGqa8.seqLenQ = longGqa8.seqLenKv = 16384;
            EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250_PREFILL, longGqa8, candidate));
        }
        candidate.metadata["carry_zero"] = int64_t{0};
        EXPECT_EQ(supports(FLYDSL_SDPA_GFX1250_PREFILL, spec, candidate), ratio == 8);
    }
}

TEST(TestFlydslSdpaGfx1250Graph, DecodeGeneralizesAcrossMultiQueryShortOddKvLargeGqaAndStats)
{
    const auto makeDecodeKernel = [](int64_t headDim) {
        KernelDefinition kernel;
        kernel.arch = {"gfx1250"};
        kernel.metadata = {{"dtype", std::string("bf16")},
                           {"head_dim", headDim},
                           {"head_dim_v", headDim},
                           {"head_dim_max", headDim},
                           {"causal", int64_t{0}},
                           {"block_m", int64_t{16}},
                           {"block_n", int64_t{32}},
                           {"dv_split", headDim / 128},
                           {"has_bias", int64_t{0}},
                           {"bias_q", int64_t{0}},
                           {"has_sink", int64_t{0}},
                           {"merge_symbol", std::string("flash_attn_decode_merge_rdna_kernel_1")}};
        return kernel;
    };
    for(const int64_t headDim : {128, 256})
    {
        const auto kernel = makeDecodeKernel(headDim);
        SdpaGraphSpec spec;
        spec.dataType = DataType::BFLOAT16;
        spec.headDim = headDim;
        spec.batch = 2;
        spec.heads = 32;
        spec.kvHeads = 1; // gqa = 32 -> multiple 16-row tiles
        spec.seqLenQ = 1;
        spec.seqLenKv = 101; // short and odd KV length
        spec.stats = SdpaStats::LSE;
        spec.layout = SdpaLayout::BHSD;
        EXPECT_TRUE(supports(FLYDSL_SDPA_RDNA_DECODE, spec, kernel));

        spec.seqLenQ = 16;
        spec.seqLenKv = 64;
        spec.layout = SdpaLayout::BSHD;
        EXPECT_TRUE(supports(FLYDSL_SDPA_RDNA_DECODE, spec, kernel));

        spec.stats = SdpaStats::NONE;
        spec.seqLenKv = 256;
        EXPECT_TRUE(supports(FLYDSL_SDPA_RDNA_DECODE, spec, kernel));

        auto tooManyQueries = spec;
        tooManyQueries.seqLenQ = 17;
        EXPECT_FALSE(supports(FLYDSL_SDPA_RDNA_DECODE, tooManyQueries, kernel));

        auto tooShortKv = spec;
        tooShortKv.seqLenKv = 63;
        EXPECT_FALSE(supports(FLYDSL_SDPA_RDNA_DECODE, tooShortKv, kernel));

        auto causal = spec;
        causal.mask = SdpaMask::TOP_LEFT_CAUSAL;
        EXPECT_FALSE(supports(FLYDSL_SDPA_RDNA_DECODE, causal, kernel));

        auto fp16 = spec;
        fp16.dataType = DataType::HALF;
        EXPECT_FALSE(supports(FLYDSL_SDPA_RDNA_DECODE, fp16, kernel));

        auto strided = spec;
        strided.keySequenceStride = headDim + 16;
        EXPECT_FALSE(supports(FLYDSL_SDPA_RDNA_DECODE, strided, kernel));
    }
}

TEST(TestFlydslSdpaGfx1250Graph, DecodeSupportsHalfHeadDim64AndCausalVariants)
{
    const auto makeDecodeKernel
        = [](std::string dtype, int64_t headDim, int64_t causal, int64_t dvSplit) {
              KernelDefinition kernel;
              kernel.arch = {"gfx1250"};
              kernel.metadata
                  = {{"dtype", std::move(dtype)},
                     {"head_dim", headDim},
                     {"head_dim_v", headDim},
                     {"head_dim_max", headDim},
                     {"causal", causal},
                     {"block_m", int64_t{16}},
                     {"block_n", int64_t{32}},
                     {"dv_split", dvSplit},
                     {"has_bias", int64_t{0}},
                     {"bias_q", int64_t{0}},
                     {"has_sink", int64_t{0}},
                     {"merge_symbol", std::string("flash_attn_decode_merge_rdna_kernel_1")}};
              return kernel;
          };

    // Plain BF16 D64 and F16 D64/D128/D256
    for(const auto& [dtypeName, dataType, headDim] :
        {std::tuple{"bf16", DataType::BFLOAT16, int64_t{64}},
         std::tuple{"f16", DataType::HALF, int64_t{64}},
         std::tuple{"f16", DataType::HALF, int64_t{128}},
         std::tuple{"f16", DataType::HALF, int64_t{256}}})
    {
        const int64_t dvSplit = headDim <= 128 ? 1 : headDim / 128;
        const auto kernel = makeDecodeKernel(dtypeName, headDim, 0, dvSplit);
        SdpaGraphSpec spec;
        spec.dataType = dataType;
        spec.headDim = headDim;
        spec.batch = 2;
        spec.heads = 16;
        spec.kvHeads = 2;
        spec.seqLenQ = 4;
        spec.seqLenKv = 128;
        spec.stats = SdpaStats::NONE;
        spec.layout = SdpaLayout::BHSD;
        EXPECT_TRUE(supports(FLYDSL_SDPA_RDNA_DECODE, spec, kernel));

        auto wrongDtype = spec;
        wrongDtype.dataType = dataType == DataType::HALF ? DataType::BFLOAT16 : DataType::HALF;
        EXPECT_FALSE(supports(FLYDSL_SDPA_RDNA_DECODE, wrongDtype, kernel));

        auto causalSpec = spec;
        causalSpec.mask = SdpaMask::TOP_LEFT_CAUSAL;
        EXPECT_FALSE(supports(FLYDSL_SDPA_RDNA_DECODE, causalSpec, kernel));
    }

    // D64 rejects invalid dv_split != 1
    {
        const auto badSplitKernel = makeDecodeKernel("bf16", 64, 0, 2);
        SdpaGraphSpec spec;
        spec.dataType = DataType::BFLOAT16;
        spec.headDim = 64;
        spec.seqLenQ = 1;
        spec.seqLenKv = 128;
        EXPECT_FALSE(supports(FLYDSL_SDPA_RDNA_DECODE, spec, badSplitKernel));
    }

    // Causal=1 BF16 D128/D256 matches causal masks and declines plain graphs
    for(const int64_t headDim : {128, 256})
    {
        const auto causalKernel = makeDecodeKernel("bf16", headDim, 1, headDim / 128);
        SdpaGraphSpec spec;
        spec.dataType = DataType::BFLOAT16;
        spec.headDim = headDim;
        spec.batch = 2;
        spec.heads = 16;
        spec.kvHeads = 2;
        spec.seqLenQ = 4;
        spec.seqLenKv = 256;
        spec.stats = SdpaStats::LSE;
        spec.layout = SdpaLayout::BSHD;
        EXPECT_FALSE(supports(FLYDSL_SDPA_RDNA_DECODE, spec, causalKernel));

        spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
        EXPECT_TRUE(supports(FLYDSL_SDPA_RDNA_DECODE, spec, causalKernel));

        spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
        EXPECT_TRUE(supports(FLYDSL_SDPA_RDNA_DECODE, spec, causalKernel));
    }
}

TEST(TestFlydslSdpaGfx1250Graph, CompactBottomRightBandsMatchButSchemaOnlyFeaturesDecline)
{
    SdpaGraphSpec spec;
    spec.stats = SdpaStats::LSE;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.leftBound = 9;
    spec.rightBound = 2;
    setPacked(spec, {0, 19}, {0, 37});
    EXPECT_TRUE(supports(FLYDSL_SDPA_GFX1250_PREFILL, spec, fastCandidate(spec)));
    for(const auto* engine : {&FLYDSL_SDPA_GFX1250, &FLYDSL_SDPA_GFX1250_PREFILL})
    {
        auto unsupported = spec;
        unsupported.alibiMask = true;
        const GraphFixture alibi(buildFlydslSdpaRdnaGraph(unsupported),
                                 devicePropertiesFor("gfx1250"));
        EXPECT_FALSE(matchesGraph(*engine, alibi.context()).has_value());
        unsupported = spec;
        unsupported.extraAttributes = [](auto& attributes) {
            attributes.add_cu_seq_len_q_tensor_uid(FLYDSL_SDPA_RDNA_AUX_UID);
        };
        const GraphFixture cumulative(buildFlydslSdpaRdnaGraph(unsupported),
                                      devicePropertiesFor("gfx1250"));
        EXPECT_FALSE(matchesGraph(*engine, cumulative.context()).has_value());
    }
}

TEST(TestFlydslSdpaGfx1250Graph, CuSeqLenAdmitsValidShapesAndComputesWorkspace)
{
    const auto makeCuSeqLenGraph = [](SdpaGraphSpec spec,
                                      bool addCuQ,
                                      bool addCuKv,
                                      const std::vector<int64_t>& cuDims,
                                      DataType cuType = DataType::INT32) {
        constexpr int64_t CU_Q_UID = 191;
        constexpr int64_t CU_KV_UID = 192;
        spec.extraAttributes = [=](auto& attributes) {
            if(addCuQ)
            {
                attributes.add_cu_seq_len_q_tensor_uid(CU_Q_UID);
            }
            if(addCuKv)
            {
                attributes.add_cu_seq_len_kv_tensor_uid(CU_KV_UID);
            }
        };
        const auto buffer = buildFlydslSdpaRdnaGraph(spec);
        const auto graph
            = hipdnn_flatbuffers_sdk::data_objects::UnPackGraph(buffer.GetBufferPointer());
        const auto appendCuTensor = [&](int64_t uid, const char* name) {
            auto tensor
                = std::make_unique<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT>();
            tensor->uid = uid;
            tensor->name = name;
            tensor->data_type = cuType;
            tensor->dims = cuDims;
            tensor->strides = {1, 1, 1, 1};
            graph->tensors.push_back(std::move(tensor));
        };
        if(addCuQ)
        {
            appendCuTensor(CU_Q_UID, "cu_seq_len_q");
        }
        if(addCuKv)
        {
            appendCuTensor(CU_KV_UID, "cu_seq_len_kv");
        }
        flatbuffers::FlatBufferBuilder builder;
        builder.Finish(hipdnn_flatbuffers_sdk::data_objects::Graph::Pack(builder, graph.get()));
        return builder;
    };

    // 1. Unpacked (no ragged_offset_tensor_uid) with cu_seq_len_q/kv and padding_mask=true.
    {
        SdpaGraphSpec spec;
        spec.batch = 3;
        spec.seqLenQ = 64;
        spec.seqLenKv = 64;
        spec.paddingMask = true;
        const GraphFixture graph(makeCuSeqLenGraph(spec, true, true, {spec.batch + 1, 1, 1, 1}),
                                 devicePropertiesFor("gfx1250"));
        const auto bound = matchesGraph(FLYDSL_SDPA_GFX1250, graph.context());
        ASSERT_TRUE(bound.has_value());
        const auto binding = flydsl_sdpa_rdna::flydslSdpaRdnaBinding(*bound);
        EXPECT_TRUE(binding.padded());
        EXPECT_FALSE(binding.packed());
        EXPECT_EQ(binding.seqLenQ, 191);
        EXPECT_EQ(binding.seqLenKv, 192);
        EXPECT_TRUE(binding.queryCumulative);
        EXPECT_TRUE(binding.keyCumulative);
        EXPECT_TRUE(
            matchesKernel(FLYDSL_SDPA_GFX1250, graph.context(), generalCandidate(spec), *bound));

        // Non-gfx1250 arches must not admit cu_seq_len.
        const GraphFixture rdnaGraph(makeCuSeqLenGraph(spec, true, true, {spec.batch + 1, 1, 1, 1}),
                                     devicePropertiesFor("gfx1201"));
        EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_GFX1250, rdnaGraph.context()).has_value());

        // Native cu_seq_len requires 0 workspace bytes.
        const size_t ws = dispatchHandler(FLYDSL_SDPA_GFX1250)
                              .workspaceBytes(graph.context(), *bound, generalCandidate(spec));
        EXPECT_EQ(ws, 0U);
    }

    // 2. Packed (THD with ragged_offset_tensor_uid) + cu_seq_len_q/kv + padding_mask=true.
    {
        SdpaGraphSpec spec;
        spec.seqLenQ = 39;
        spec.seqLenKv = 23;
        setPacked(spec, {39, 19}, {23, 11});
        spec.paddingMask = true;
        const GraphFixture graph(makeCuSeqLenGraph(spec, true, true, {spec.batch + 1, 1, 1, 1}),
                                 devicePropertiesFor("gfx1250"));
        const auto bound = matchesGraph(FLYDSL_SDPA_GFX1250, graph.context());
        ASSERT_TRUE(bound.has_value());
        const auto binding = flydsl_sdpa_rdna::flydslSdpaRdnaBinding(*bound);
        EXPECT_TRUE(binding.padded());
        EXPECT_TRUE(binding.packed());
        EXPECT_EQ(binding.seqLenQ, 191);
        EXPECT_EQ(binding.seqLenKv, 192);
        EXPECT_TRUE(binding.queryCumulative);
        EXPECT_TRUE(binding.keyCumulative);
    }

    // 3. Reject invalid shapes ([B, 1, 1, 1]), non-INT32, padding_mask=false, or both seq_len + cu_seq_len.
    {
        SdpaGraphSpec spec;
        spec.batch = 3;
        spec.seqLenQ = 64;
        spec.seqLenKv = 64;
        spec.paddingMask = true;

        const GraphFixture badDims(makeCuSeqLenGraph(spec, true, true, {spec.batch, 1, 1, 1}),
                                   devicePropertiesFor("gfx1250"));
        EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_GFX1250, badDims.context()).has_value());

        const GraphFixture badType(
            makeCuSeqLenGraph(spec, true, true, {spec.batch + 1, 1, 1, 1}, DataType::INT64),
            devicePropertiesFor("gfx1250"));
        EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_GFX1250, badType.context()).has_value());

        auto noPad = spec;
        noPad.paddingMask = false;
        const GraphFixture badPad(makeCuSeqLenGraph(noPad, true, true, {spec.batch + 1, 1, 1, 1}),
                                  devicePropertiesFor("gfx1250"));
        EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_GFX1250, badPad.context()).has_value());

        auto bothLengths = spec;
        setPadding(bothLengths, {32, 16, 8}, {32, 16, 8});
        const GraphFixture badBoth(
            makeCuSeqLenGraph(bothLengths, true, true, {bothLengths.batch + 1, 1, 1, 1}),
            devicePropertiesFor("gfx1250"));
        EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_GFX1250, badBoth.context()).has_value());
    }
}

TEST(TestFlydslSdpaGfx1250Graph, HelperSelectionCannotEscapeItsSiblingDirectory)
{
    KernelDefinition attention;
    attention.originDirectory = "/descriptors/FlyDSL/sdpa_gfx1250/gfx1250";
    attention.metadata["head_pad_op"] = std::string("../../other");
    EXPECT_TRUE(
        flydsl_sdpa::helperPackPath(attention, "sdpa_head_pad", "flydsl_sdpa_head_pad.kdp.json")
            .empty());
    attention.metadata["dropout_mask_op"] = int64_t{7};
    EXPECT_FALSE(flydsl_sdpa::hasDropoutMaskWriter(attention));
}

TEST(TestFlydslSdpaGfx1250Buffers, DevicePhiloxCannotAliasAnyOutput)
{
    using namespace flydsl_sdpa_rdna;
    alignas(16) std::array<std::array<uint64_t, 2>, 8> storage{};
    FlydslSdpaRdnaBinding binding;
    binding.q = 1;
    binding.k = 2;
    binding.v = 3;
    binding.o = 4;
    binding.stats = 5;
    binding.rngDump = 6;
    binding.dropoutSeed = 7;
    binding.dropoutOffset = 8;
    binding.dropoutProbability = 0.2F;
    std::array<hipdnnPluginDeviceBuffer_t, 8> buffers{};
    for(size_t i = 0; i < buffers.size(); ++i)
    {
        buffers[i].uid = static_cast<int64_t>(i + 1);
        buffers[i].ptr = storage[i].data();
    }
    EXPECT_NO_THROW(flydsl_sdpa_gfx1250::validateBuffers(
        binding, buffers.data(), static_cast<uint32_t>(buffers.size())));
    for(const size_t input : {size_t{6}, size_t{7}})
    {
        for(const size_t output : {size_t{3}, size_t{4}, size_t{5}})
        {
            SCOPED_TRACE(::testing::Message() << "input uid=" << buffers[input].uid
                                              << " output uid=" << buffers[output].uid);
            buffers[input].ptr = buffers[output].ptr;
            EXPECT_THROW(flydsl_sdpa_gfx1250::validateBuffers(
                             binding, buffers.data(), static_cast<uint32_t>(buffers.size())),
                         hipdnn_plugin_sdk::HipdnnPluginException);
            buffers[input].ptr = storage[input].data();
        }
    }
}

TEST(TestFlydslSdpaGfx1250Buffers, SixteenBitSinkRequiresTwoByteAlignment)
{
    using namespace flydsl_sdpa_rdna;
    alignas(16) std::array<std::array<uint64_t, 2>, 5> storage{};
    FlydslSdpaRdnaBinding binding;
    binding.q = 1;
    binding.k = 2;
    binding.v = 3;
    binding.o = 4;
    binding.sink = 5;
    binding.sinkFloat = false;
    std::array<hipdnnPluginDeviceBuffer_t, 5> buffers{};
    for(size_t i = 0; i < 4; ++i)
    {
        buffers[i].uid = static_cast<int64_t>(i + 1);
        buffers[i].ptr = storage[i].data();
    }
    buffers[4].uid = 5;
    // 2-byte aligned, not 4-byte aligned: valid for 16-bit sink, rejected for FLOAT sink.
    buffers[4].ptr = reinterpret_cast<uint8_t*>(storage[4].data()) + 2;
    EXPECT_NO_THROW(flydsl_sdpa_gfx1250::validateBuffers(
        binding, buffers.data(), static_cast<uint32_t>(buffers.size())));

    binding.sinkFloat = true;
    EXPECT_THROW(flydsl_sdpa_gfx1250::validateBuffers(
                     binding, buffers.data(), static_cast<uint32_t>(buffers.size())),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestFlydslSdpaGfx1250Buffers, PhiloxValidationUsesOnlyActiveDeviceSources)
{
    using namespace flydsl_sdpa_rdna;
    alignas(16) std::array<std::array<uint64_t, 2>, 6> storage{};
    FlydslSdpaRdnaBinding binding;
    binding.q = 1;
    binding.k = 2;
    binding.v = 3;
    binding.o = 4;
    binding.dropoutSeed = 5;
    binding.dropoutOffset = 6;
    binding.dropoutProbability = 0.2F;
    std::array<hipdnnPluginDeviceBuffer_t, 6> buffers{};
    for(size_t i = 0; i < buffers.size(); ++i)
    {
        buffers[i].uid = static_cast<int64_t>(i + 1);
        buffers[i].ptr = storage[i].data();
    }
    for(const size_t input : {size_t{4}, size_t{5}})
    {
        for(void* invalid :
            std::array<void*, 2>{nullptr, reinterpret_cast<char*>(storage[input].data()) + 4})
        {
            buffers[input].ptr = invalid;
            EXPECT_THROW(flydsl_sdpa_gfx1250::validateBuffers(
                             binding, buffers.data(), static_cast<uint32_t>(buffers.size())),
                         hipdnn_plugin_sdk::HipdnnPluginException);
        }
        buffers[input].ptr = storage[input].data();
    }
    PhiloxSources sources;
    sources.seedValue = hipdnn_plugin_sdk::ScalarOperand{5, DataType::INT32, true, 0.0};
    sources.offsetValue = hipdnn_plugin_sdk::ScalarOperand{6, DataType::INT32, true, 0.0};
    // Host scalar storage is not a device input, even at an output address.
    buffers[4].ptr = buffers[3].ptr;
    buffers[5].ptr = buffers[3].ptr;
    EXPECT_NO_THROW(flydsl_sdpa_gfx1250::validateBuffers(
        binding, buffers.data(), static_cast<uint32_t>(buffers.size()), sources));
    sources.seedValue.reset();
    EXPECT_THROW(flydsl_sdpa_gfx1250::validateBuffers(
                     binding, buffers.data(), static_cast<uint32_t>(buffers.size()), sources),
                 hipdnn_plugin_sdk::HipdnnPluginException);
    sources.seedValue = hipdnn_plugin_sdk::ScalarOperand{5, DataType::INT32, true, 0.0};
    sources.offsetValue.reset();
    EXPECT_THROW(flydsl_sdpa_gfx1250::validateBuffers(
                     binding, buffers.data(), static_cast<uint32_t>(buffers.size()), sources),
                 hipdnn_plugin_sdk::HipdnnPluginException);
    sources.offsetValue = hipdnn_plugin_sdk::ScalarOperand{6, DataType::INT32, true, 0.0};
    buffers[4].ptr = reinterpret_cast<char*>(storage[4].data()) + 4;
    buffers[5].ptr = reinterpret_cast<char*>(storage[5].data()) + 4;
    EXPECT_NO_THROW(flydsl_sdpa_gfx1250::validateBuffers(
        binding, buffers.data(), static_cast<uint32_t>(buffers.size()), sources));
    binding.dropoutProbability = 0.0F;
    buffers[4].ptr = nullptr;
    buffers[5].ptr = nullptr;
    EXPECT_NO_THROW(flydsl_sdpa_gfx1250::validateBuffers(
        binding, buffers.data(), static_cast<uint32_t>(buffers.size())));
}

void expectStagedMatchesReference(const SdpaGraphSpec& spec, bool fast, bool captureReplay = false)
{
    const auto& engine = fast ? FLYDSL_SDPA_GFX1250_PREFILL : FLYDSL_SDPA_GFX1250;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec), packedArchDeviceProperties());
    const auto bound = matchesGraph(engine, fixture.context());
    ASSERT_TRUE(bound.has_value());
    const auto& schema = loadedSet(engine.engineName).schema;
    std::optional<KernelDefinition> best;
    for(auto& kernel : stagedKernels(engine.engineName))
    {
        fillStagedMetadataDefaults(kernel, schema);
        if(matchesKernel(engine, fixture.context(), kernel, *bound)
           && (!best.has_value() || kernel.priority > best->priority))
        {
            best = kernel;
        }
    }
    ASSERT_TRUE(best.has_value()) << engine.engineName
                                  << " has no staged candidate for a promised graph";
    expectRdnaObjectMatchesReference(spec,
                                     fast ? RdnaObjectEngine::GFX1250_PREFILL
                                          : RdnaObjectEngine::GFX1250,
                                     *best,
                                     captureReplay);
}

TEST(TestGpuFlydslSdpaGfx1250Dispatch, BothAbisExecuteDenseMasksGqaAndNullStats)
{
    SKIP_IF_NO_DEVICES();
    if(packedArchDeviceProperties().gcnArchName != "gfx1250")
    {
        GTEST_SKIP() << "the gfx1250 objects require gfx1250";
    }
    for(const bool fast : {false, true})
    {
        for(const auto type : {DataType::HALF, DataType::BFLOAT16})
        {
            SdpaGraphSpec spec;
            spec.dataType = type;
            spec.heads = 8;
            spec.kvHeads = 2;
            spec.headDim = 128;
            spec.seqLenQ = 37;
            spec.seqLenKv = 71;
            spec.scaleKind = SdpaScale::RUNTIME_TENSOR;
            spec.scale = -0.125F;
            spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
            spec.leftBound = 9;
            spec.rightBound = 2;
            spec.stats = SdpaStats::LSE;
            spec.statsSequenceMajor = true;
            spec.crossCheckWithCpuReference = true;
            expectStagedMatchesReference(spec, fast);
            spec.stats = SdpaStats::NONE;
            spec.mask = SdpaMask::NONE;
            spec.leftBound.reset();
            spec.rightBound.reset();
            spec.scale = 0;
            expectStagedMatchesReference(spec, fast);
            spec.scale = std::numeric_limits<float>::denorm_min();
            spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
            spec.stats = SdpaStats::LSE;
            expectStagedMatchesReference(spec, fast);
            spec.scaleKind = SdpaScale::ABSENT;
            expectStagedMatchesReference(spec, fast);
        }
    }
}

TEST(TestGpuFlydslSdpaGfx1250Dispatch, CapturedGeneralDropoutReplaysHeadPadAndPhiloxStaging)
{
    SKIP_IF_NO_DEVICES();
    if(packedArchDeviceProperties().gcnArchName != "gfx1250")
    {
        GTEST_SKIP() << "the gfx1250 objects require gfx1250";
    }
    SdpaGraphSpec spec;
    spec.headDim = 55;
    spec.valueHeadDim = 73;
    spec.seqLenQ = 17;
    spec.seqLenKv = 31;
    spec.dropoutProbability = 0.2F;
    spec.withDropoutSeed = true;
    spec.withDropoutOffset = true;
    spec.dropoutSeed = 0xFEDCBA9876543210ULL;
    spec.dropoutOffset = 77;
    spec.passByValueTensors.insert(FLYDSL_SDPA_RDNA_DROPOUT_SEED_UID);
    spec.passByValueTensors.insert(FLYDSL_SDPA_RDNA_DROPOUT_OFFSET_UID);
    spec.withRngDump = true;
    spec.stats = SdpaStats::LSE;
    expectStagedMatchesReference(spec, false, true);
}

TEST(TestGpuFlydslSdpaGfx1250Dispatch,
     BroadParityIncludesPaddingRaggedIndependentWidthsDropoutAndFloat)
{
    SKIP_IF_NO_DEVICES();
    if(packedArchDeviceProperties().gcnArchName != "gfx1250")
    {
        GTEST_SKIP() << "the gfx1250 objects require gfx1250";
    }
    SdpaGraphSpec spec;
    spec.heads = 12;
    spec.kvHeads = 4;
    spec.valueHeads = 6;
    spec.headDim = 55;
    spec.valueHeadDim = 73;
    spec.seqLenQ = 39;
    spec.seqLenKv = 23;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    spec.crossCheckWithCpuReference = true;
    setPadding(spec, {0, 31}, {0, 17});
    expectStagedMatchesReference(spec, false);
    spec.headDim = 248;
    spec.valueHeadDim = 512;
    spec.leftBound = 7;
    setPacked(spec, {39, 19}, {23, 11});
    setPadding(spec, {31, 15}, {17, 0});
    expectStagedMatchesReference(spec, false);
    spec = SdpaGraphSpec{};
    spec.headDim = 80;
    spec.valueHeadDim = 128;
    spec.seqLenQ = 17;
    spec.seqLenKv = 31;
    spec.dropoutProbability = 0.2F;
    spec.withDropoutSeed = true;
    spec.withDropoutOffset = true;
    spec.dropoutSeed = 0xFEDCBA9876543210ULL;
    spec.dropoutOffset = 77;
    spec.passByValueTensors.insert(FLYDSL_SDPA_RDNA_DROPOUT_SEED_UID);
    spec.passByValueTensors.insert(FLYDSL_SDPA_RDNA_DROPOUT_OFFSET_UID);
    spec.withRngDump = true;
    spec.stats = SdpaStats::LSE;
    expectStagedMatchesReference(spec, false);
    spec = SdpaGraphSpec{};
    spec.dataType = DataType::FLOAT;
    spec.headDim = 72;
    spec.seqLenQ = 19;
    spec.seqLenKv = 35;
    spec.withBias = true;
    spec.biasDims = {1, 1, 1, 35};
    spec.stats = SdpaStats::LSE;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.crossCheckWithCpuReference = true;
    expectStagedMatchesReference(spec, false);
}

TEST(TestGpuFlydslSdpaGfx1250Dispatch, RuntimeMlaMasksQkTailsWithBakedV512)
{
    SKIP_IF_NO_DEVICES();
    if(packedArchDeviceProperties().gcnArchName != "gfx1250")
    {
        GTEST_SKIP() << "the gfx1250 objects require gfx1250";
    }
    for(const auto type : {DataType::HALF, DataType::BFLOAT16})
    {
        for(const int64_t qk : {512, 520, 576, 640, 1016, 1024})
        {
            SCOPED_TRACE(::testing::Message()
                         << "QK=" << qk << " dtype=" << static_cast<int>(type));
            SdpaGraphSpec spec;
            spec.dataType = type;
            spec.batch = 1;
            spec.heads = 2;
            spec.kvHeads = 1;
            spec.seqLenQ = 3;
            spec.seqLenKv = 37; // Two tiles, including a KV tail.
            spec.headDim = qk;
            spec.valueHeadDim = 512;
            spec.stats = SdpaStats::LSE;
            spec.crossCheckWithCpuReference = true;
            // Poison gaps on both sides of QK. Eight-column boundaries 520
            // and 1016 split the 32-wide contraction as well as vector loads.
            spec.nanGaps = true;
            spec.querySequenceStride = spec.heads * qk + 16;
            spec.keySequenceStride = qk + 16;
            spec.valueSequenceStride = 512 + 16;
            spec.outputSequenceStride = spec.heads * 512 + 16;
            spec.mask = qk == 640 ? SdpaMask::BOTTOM_RIGHT_CAUSAL : SdpaMask::NONE;
            expectStagedMatchesReference(spec, false);
        }
    }
}

TEST(TestGpuFlydslSdpaGfx1250Dispatch, ExpandedBiasUsesPhysicalStridesOnAllFourAxes)
{
    SKIP_IF_NO_DEVICES();
    if(packedArchDeviceProperties().gcnArchName != "gfx1250")
    {
        GTEST_SKIP() << "the gfx1250 objects require gfx1250";
    }
    SdpaGraphSpec spec;
    spec.headDim = 64;
    spec.seqLenQ = 17;
    spec.seqLenKv = 37;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    spec.withBias = true;
    spec.crossCheckWithCpuReference = true;
    spec.biasDims = {spec.batch, spec.heads, spec.seqLenQ, spec.seqLenKv};
    for(const auto biasType : {DataType::BFLOAT16, DataType::FLOAT})
    {
        SCOPED_TRACE(static_cast<int>(biasType));
        spec.biasDataType = biasType;
        // CDNA's expanded layout: a different key vector per batch.
        spec.biasStrides = {spec.seqLenKv, 0, 0, 1};
        expectStagedMatchesReference(spec, false);
        // Broadcast batch and key instead. The per-query scalar changes LSE,
        // even though it cancels out of the normalized attention weights.
        spec.biasStrides = {0, spec.seqLenQ, 1, 0};
        expectStagedMatchesReference(spec, false);
    }
}

TEST(TestGpuFlydslSdpaGfx1250Dispatch, FloatAsymmetricWidthsUseFullMantissasWithMasksBiasAndDropout)
{
    SKIP_IF_NO_DEVICES();
    if(packedArchDeviceProperties().gcnArchName != "gfx1250")
    {
        GTEST_SKIP() << "the gfx1250 objects require gfx1250";
    }
    constexpr std::array WIDTHS{std::pair{64, 32},
                                std::pair{128, 64},
                                std::pair{64, 128},
                                std::pair{248, 256},
                                std::pair{256, 248}};
    for(const auto& [qk, v] : WIDTHS)
    {
        SCOPED_TRACE(::testing::Message() << "QK=" << qk << " V=" << v);
        SdpaGraphSpec spec;
        spec.dataType = DataType::FLOAT;
        spec.batch = 1;
        spec.heads = 2;
        spec.kvHeads = 1;
        spec.headDim = qk;
        spec.valueHeadDim = v;
        spec.seqLenQ = 39;
        spec.seqLenKv = 35;
        spec.stats = SdpaStats::LSE;
        spec.crossCheckWithCpuReference = true;
        // The f32 harness supplies full-mantissa Q/K/V and checks O at 1e-5.
        // Check Q/K and V tails independently and that O's gaps are untouched.
        spec.nanGaps = true;
        spec.querySequenceStride = spec.heads * qk + 8;
        spec.keySequenceStride = qk + 8;
        spec.valueSequenceStride = v + 8;
        spec.outputSequenceStride = spec.heads * v + 8;
        expectStagedMatchesReference(spec, false);

        spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
        spec.leftBound = 9;
        spec.rightBound = 2; // Includes keyless rows and a two-sided band across tiles.
        spec.withBias = true;
        spec.biasDims = {spec.batch, spec.heads, spec.seqLenQ, spec.seqLenKv};
        if(qk == 256)
        {
            // Also exercise width-masked stores when writing padded O rows.
            setPadding(spec, {37}, {34});
        }
        expectStagedMatchesReference(spec, false);
        setDropoutWithRngDump(spec, 0.2F, 0xFEDCBA9876543210ULL, 77U);
        expectStagedMatchesReference(spec, false);
    }
}

TEST(TestGpuFlydslSdpaGfx1250Dispatch, FloatAsymmetricPvDoesNotUseAnotherRowsVisibleKey)
{
    SKIP_IF_NO_DEVICES();
    if(packedArchDeviceProperties().gcnArchName != "gfx1250")
    {
        GTEST_SKIP() << "the gfx1250 objects require gfx1250";
    }
    SdpaGraphSpec spec;
    spec.dataType = DataType::FLOAT;
    spec.batch = 1;
    spec.heads = spec.kvHeads = 1;
    spec.headDim = 64;
    spec.valueHeadDim = 128;
    spec.seqLenQ = 19;
    spec.seqLenKv = 35;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    // Key 9 belongs to the peer half of the first score fragment. It is
    // visible for some rows of the same wave, not just the same block.
    spec.valueNanPosition = 9;
    expectStagedMatchesReference(spec, false);
    // Use the row-wise Philox oracle here. The generic explicit-dropout CPU
    // oracle multiplies by zero rather than skipping dropped NaN values.
    setDropout(spec, 0.25F, 1234, 77);
    expectStagedMatchesReference(spec, false);
}

TEST(TestGpuFlydslSdpaGfx1250Dispatch, BothAbisExecuteCompactBottomRightBandAndSink)
{
    SKIP_IF_NO_DEVICES();
    if(packedArchDeviceProperties().gcnArchName != "gfx1250")
    {
        GTEST_SKIP() << "the gfx1250 objects require gfx1250";
    }
    SdpaGraphSpec spec;
    spec.headDim = 128;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 39;
    spec.seqLenKv = 23;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.leftBound = 9;
    spec.rightBound = 3;
    spec.withSink = true;
    spec.stats = SdpaStats::LSE;
    setPacked(spec, {39, 19}, {23, 11});
    spec.crossCheckWithCpuReference = true;
    expectStagedMatchesReference(spec, false);
    expectStagedMatchesReference(spec, true);
}

TEST(TestFlydslSdpaGfx1250Graph, CandidateGridDeclinesThreadCountOverflow)
{
    SdpaGraphSpec spec;
    spec.dataType = DataType::BFLOAT16;
    spec.headDim = 128;
    spec.batch = 65536;
    spec.heads = 256;
    spec.kvHeads = 256;
    spec.seqLenQ = 1024;
    spec.seqLenKv = 1024;
    const auto kernel = generalCandidate(spec);
    EXPECT_FALSE(supports(FLYDSL_SDPA_GFX1250, spec, kernel));
}

TEST(TestFlydslSdpaGfx1250Graph, OneSidedCumulativeSequenceLengthIsDeclined)
{
    const auto buildOneSided = [](bool addCuQ, bool addCuKv) {
        SdpaGraphSpec spec;
        spec.dataType = DataType::BFLOAT16;
        spec.headDim = 128;
        spec.batch = 2;
        spec.heads = 4;
        spec.kvHeads = 4;
        spec.seqLenQ = 64;
        spec.seqLenKv = 64;
        spec.paddingMask = true;
        constexpr int64_t CU_Q_UID = 191;
        constexpr int64_t CU_KV_UID = 192;
        spec.extraAttributes = [=](auto& attributes) {
            if(addCuQ)
            {
                attributes.add_cu_seq_len_q_tensor_uid(CU_Q_UID);
            }
            if(addCuKv)
            {
                attributes.add_cu_seq_len_kv_tensor_uid(CU_KV_UID);
            }
        };
        const auto buffer = buildFlydslSdpaRdnaGraph(spec);
        const auto graph
            = hipdnn_flatbuffers_sdk::data_objects::UnPackGraph(buffer.GetBufferPointer());
        const auto appendCu = [&](int64_t uid, const char* name) {
            auto tensor
                = std::make_unique<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT>();
            tensor->uid = uid;
            tensor->name = name;
            tensor->data_type = DataType::INT32;
            tensor->dims = {spec.batch + 1, 1, 1, 1};
            tensor->strides = {1, 1, 1, 1};
            graph->tensors.push_back(std::move(tensor));
        };
        if(addCuQ)
        {
            appendCu(CU_Q_UID, "cu_seq_len_q");
        }
        if(addCuKv)
        {
            appendCu(CU_KV_UID, "cu_seq_len_kv");
        }
        flatbuffers::FlatBufferBuilder builder;
        builder.Finish(hipdnn_flatbuffers_sdk::data_objects::Graph::Pack(builder, graph.get()));
        return builder;
    };

    const GraphFixture qOnly(buildOneSided(true, false), devicePropertiesFor("gfx1250"));
    EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_GFX1250, qOnly.context()).has_value());

    const GraphFixture kvOnly(buildOneSided(false, true), devicePropertiesFor("gfx1250"));
    EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_GFX1250, kvOnly.context()).has_value());
}

TEST(TestFlydslSdpaGfx1250Graph, PrefillDeclinesUnalignedOrOverflowingUnitExtentStrides)
{
    SdpaGraphSpec baseSpec;
    baseSpec.dataType = DataType::BFLOAT16;
    baseSpec.headDim = 128;
    baseSpec.batch = 1;
    baseSpec.heads = 1;
    baseSpec.kvHeads = 1;
    baseSpec.seqLenQ = 1;
    baseSpec.seqLenKv = 64;
    const auto candidate = fastCandidate(baseSpec);

    const auto matchesWithQStrides = [&](std::vector<int64_t> qStrides) {
        const auto buffer = buildFlydslSdpaRdnaGraph(baseSpec);
        const auto graph
            = hipdnn_flatbuffers_sdk::data_objects::UnPackGraph(buffer.GetBufferPointer());
        bool mutated = false;
        for(auto& tensor : graph->tensors)
        {
            if(tensor->uid == FLYDSL_SDPA_RDNA_Q_UID)
            {
                tensor->strides = std::move(qStrides);
                mutated = true;
                break;
            }
        }
        EXPECT_TRUE(mutated);
        flatbuffers::FlatBufferBuilder builder;
        builder.Finish(hipdnn_flatbuffers_sdk::data_objects::Graph::Pack(builder, graph.get()));
        const GraphFixture fixture(std::move(builder), devicePropertiesFor("gfx1250"));
        const auto bound = matchesGraph(FLYDSL_SDPA_GFX1250_PREFILL, fixture.context());
        return bound.has_value()
               && matchesKernel(FLYDSL_SDPA_GFX1250_PREFILL, fixture.context(), candidate, *bound);
    };

    // Control: unit-extent Q with 8-element aligned, int32-fitting strides is accepted.
    EXPECT_TRUE(matchesWithQStrides({128, 128, 128, 1}));
    // Unaligned unit-extent SEQ_AXIS stride (not a multiple of 8 elements) must be declined.
    EXPECT_FALSE(matchesWithQStrides({128, 128, 130, 1}));
    // Unaligned unit-extent HEAD_AXIS stride must be declined.
    EXPECT_FALSE(matchesWithQStrides({128, 130, 128, 1}));
    // Overflowing (>INT32_MAX) unit-extent SEQ_AXIS stride must be declined.
    EXPECT_FALSE(matchesWithQStrides({128, 128, int64_t{1} << 32, 1}));
}
TEST(TestFlydslSdpaGfx1250Graph, BroadcastStridesRoutingBetweenPrefillAndGeneral)
{
    const auto buildWithMutatedStrides = [](const SdpaGraphSpec& baseSpec,
                                            std::optional<std::vector<int64_t>> qStrides,
                                            std::optional<std::vector<int64_t>> kStrides,
                                            std::optional<std::vector<int64_t>> vStrides,
                                            std::optional<std::vector<int64_t>> oStrides) {
        const auto buffer = buildFlydslSdpaRdnaGraph(baseSpec);
        const auto graph
            = hipdnn_flatbuffers_sdk::data_objects::UnPackGraph(buffer.GetBufferPointer());
        for(auto& tensor : graph->tensors)
        {
            if(tensor->uid == FLYDSL_SDPA_RDNA_Q_UID && qStrides.has_value())
            {
                tensor->strides = std::move(*qStrides);
            }
            else if(tensor->uid == FLYDSL_SDPA_RDNA_K_UID && kStrides.has_value())
            {
                tensor->strides = std::move(*kStrides);
            }
            else if(tensor->uid == FLYDSL_SDPA_RDNA_V_UID && vStrides.has_value())
            {
                tensor->strides = std::move(*vStrides);
            }
            else if(tensor->uid == FLYDSL_SDPA_RDNA_O_UID && oStrides.has_value())
            {
                tensor->strides = std::move(*oStrides);
            }
        }
        flatbuffers::FlatBufferBuilder builder;
        builder.Finish(hipdnn_flatbuffers_sdk::data_objects::Graph::Pack(builder, graph.get()));
        return builder;
    };

    SdpaGraphSpec baseSpec;
    baseSpec.dataType = DataType::BFLOAT16;
    baseSpec.headDim = 128;
    baseSpec.batch = 2;
    baseSpec.heads = 8;
    baseSpec.kvHeads = 2;
    baseSpec.seqLenQ = 64;
    baseSpec.seqLenKv = 64;
    const auto prefillCandidate = fastCandidate(baseSpec);
    const auto general = generalCandidate(baseSpec);

    const auto matchesPrefill = [&](flatbuffers::FlatBufferBuilder builder) {
        const GraphFixture fixture(std::move(builder), devicePropertiesFor("gfx1250"));
        const auto bound = matchesGraph(FLYDSL_SDPA_GFX1250_PREFILL, fixture.context());
        return bound.has_value()
               && matchesKernel(
                   FLYDSL_SDPA_GFX1250_PREFILL, fixture.context(), prefillCandidate, *bound);
    };
    const auto matchesGeneral = [&](flatbuffers::FlatBufferBuilder builder) {
        const GraphFixture fixture(std::move(builder), devicePropertiesFor("gfx1250"));
        const auto bound = matchesGraph(FLYDSL_SDPA_GFX1250, fixture.context());
        return bound.has_value()
               && matchesKernel(FLYDSL_SDPA_GFX1250, fixture.context(), general, *bound);
    };

    // Prefill declines Q head broadcast (QManagerV2 3-D TDM), falling back to non-TDM general.
    EXPECT_FALSE(matchesPrefill(buildWithMutatedStrides(
        baseSpec, std::vector<int64_t>{0, 0, 128, 1}, std::nullopt, std::nullopt, std::nullopt)));
    EXPECT_TRUE(matchesGeneral(buildWithMutatedStrides(
        baseSpec, std::vector<int64_t>{0, 0, 128, 1}, std::nullopt, std::nullopt, std::nullopt)));

    // Prefill accepts Q batch broadcast (non-zero head stride) and K/V batch+head broadcast.
    EXPECT_TRUE(matchesPrefill(buildWithMutatedStrides(baseSpec,
                                                       std::vector<int64_t>{0, 8192, 128, 1},
                                                       std::vector<int64_t>{0, 0, 128, 1},
                                                       std::vector<int64_t>{0, 0, 128, 1},
                                                       std::nullopt)));

    // Direct FP32 WMMA path (direct_odd=1, fp32_wmma=1) accepts Q/K/V batch+head broadcast
    // and declines O broadcast / seq 0. Odd head dim 219 guarantees only matchesDirectFp32Wmma
    // can serve this kernel.
    SdpaGraphSpec fp32Spec;
    fp32Spec.dataType = DataType::FLOAT;
    fp32Spec.mask = SdpaMask::NONE;
    fp32Spec.batch = 2;
    fp32Spec.heads = 8;
    fp32Spec.kvHeads = 2;
    fp32Spec.seqLenQ = 128;
    fp32Spec.seqLenKv = 128;
    fp32Spec.headDim = 219;
    fp32Spec.valueHeadDim = 203;
    auto fp32Kernel = generalCandidate(fp32Spec);
    fp32Kernel.metadata["direct_odd"] = int64_t{1};
    fp32Kernel.metadata["fp32_wmma"] = int64_t{1};
    fp32Kernel.metadata["block_m"] = int64_t{64};
    fp32Kernel.metadata["block_n"] = int64_t{64};
    fp32Kernel.metadata["dv_split"] = int64_t{2};
    const auto matchesFp32 = [&](flatbuffers::FlatBufferBuilder builder) {
        const GraphFixture fixture(std::move(builder), devicePropertiesFor("gfx1250"));
        const auto bound = matchesGraph(FLYDSL_SDPA_GFX1250, fixture.context());
        return bound.has_value()
               && matchesKernel(FLYDSL_SDPA_GFX1250, fixture.context(), fp32Kernel, *bound);
    };
    EXPECT_TRUE(matchesFp32(buildWithMutatedStrides(fp32Spec,
                                                    std::vector<int64_t>{0, 0, 219, 1},
                                                    std::vector<int64_t>{0, 0, 219, 1},
                                                    std::vector<int64_t>{0, 0, 203, 1},
                                                    std::nullopt)));
    EXPECT_FALSE(matchesFp32(buildWithMutatedStrides(
        fp32Spec, std::vector<int64_t>{0, 0, 0, 1}, std::nullopt, std::nullopt, std::nullopt)));
    EXPECT_FALSE(matchesFp32(buildWithMutatedStrides(fp32Spec,
                                                     std::nullopt,
                                                     std::nullopt,
                                                     std::nullopt,
                                                     std::vector<int64_t>{0, 25984, 203, 1})));
}

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_FLYDSL
