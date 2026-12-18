// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// Redundant with the CMake gate on purpose: a future edit that puts this file back on
// an ungated source list then yields an empty translation unit rather than a suite that
// reads a staged shard nothing produced.
#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_FLYDSL)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <hip/hip_runtime_api.h>

#include <hipdnn_data_sdk/types/Bfloat16.hpp>
#include <hipdnn_data_sdk/types/Half.hpp>
#include <hipdnn_plugin_sdk/PluginApiDataTypes.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "core/Handle.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslNormDeviceTestSupport.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslRmsNormTestGraphs.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaCpuReferenceTestSupport.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaDropout.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaHeadPad.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaObjectTestSupport.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaPhiloxOracle.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaRdnaCommon.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaRdnaTestGraphs.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaRngDump.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaRngDumpTestSupport.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaShared.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaVarlen.hpp"
#include "tests/engines/kernel_ingestor_engine/EmptyDescriptorTree.hpp"

/**
 * @file TestFlydslSdpaRdnaEngine.cpp
 * @brief The hipkernel:flydsl_sdpa_rdna pack's seams: what its graph matcher accepts and
 *        declines, what it binds, which candidate a graph selects, and real launches of
 *        the staged objects checked against a host reference.
 *
 * The census over the staged shard lives in TestFlydslSdpaRdnaPacks.cpp, in the census
 * binary. Everything here builds its graph in-process.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{

using namespace hipdnn_plugin_sdk::ingestor;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using hipdnn_flatbuffers_sdk::data_objects::DataType;

/// Runs the graph match over @p spec, which every binding case below needs to succeed.
BoundTokens bindingsFor(const SdpaGraphSpec& spec = {})
{
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    const auto bound = matchesGraph(FLYDSL_SDPA_RDNA, fixture.context());
    if(!bound.has_value())
    {
        throw std::runtime_error("flydsl_sdpa_rdna graph match declined a graph it must serve");
    }
    return *bound;
}

int64_t boundInt(const BoundTokens& bound, const char* token)
{
    const auto value = tryGetBoundInt(bound, token);
    if(!value.has_value())
    {
        throw std::runtime_error(std::string("no integer bound for ") + token);
    }
    return *value;
}

float boundScale(const BoundTokens& bound)
{
    const auto bits = static_cast<int32_t>(boundInt(bound, FLYDSL_SDPA_RDNA_SCALE_TOKEN));
    float scale = 0.0F;
    std::memcpy(&scale, &bits, sizeof(scale));
    return scale;
}

/// The engine whose objects a test's kernel stands for: the decode kernel's, or the prefill
/// kernel's. One kernel family each, sharing the graph matcher and its bindings.
const PackSymbols& engineFor(bool decode)
{
    return decode ? FLYDSL_SDPA_RDNA_DECODE : FLYDSL_SDPA_RDNA;
}

/// A kernel carrying exactly the metadata its engine's KMD declares: a decode object (@p decode
/// nonzero) names its merge kernel and has no hd_pair; a prefill object the reverse.
KernelDefinition makeFlydslSdpaRdnaKernel(const std::string& dtype,
                                          int64_t headDim,
                                          int64_t causal,
                                          int64_t blockM = 128,
                                          int64_t blockN = 32,
                                          int64_t dvSplit = 1,
                                          int64_t hasBias = 0,
                                          std::optional<int64_t> headDimMax = std::nullopt,
                                          int64_t decode = 0,
                                          int64_t hdPair = 0,
                                          int64_t biasQ = 0,
                                          std::optional<int64_t> headDimV = std::nullopt,
                                          int64_t hasSink = 0,
                                          int64_t vMask = 0)
{
    KernelDefinition kernel;
    kernel.name = "sdpa_" + dtype + "_d" + std::to_string(headDim);
    kernel.metadata = {{FLYDSL_SDPA_RDNA_DTYPE_FIELD, dtype},
                       {FLYDSL_SDPA_RDNA_HEAD_DIM_FIELD, headDim},
                       {FLYDSL_SDPA_RDNA_CAUSAL_FIELD, causal},
                       {FLYDSL_SDPA_RDNA_BLOCK_M_FIELD, blockM},
                       {FLYDSL_SDPA_RDNA_BLOCK_N_FIELD, blockN},
                       {FLYDSL_SDPA_RDNA_DV_SPLIT_FIELD, dvSplit},
                       {FLYDSL_SDPA_RDNA_HAS_BIAS_FIELD, hasBias},
                       {FLYDSL_SDPA_RDNA_HEAD_DIM_MAX_FIELD, headDimMax.value_or(headDim)},
                       {FLYDSL_SDPA_RDNA_BIAS_Q_FIELD, biasQ},
                       {FLYDSL_SDPA_RDNA_HEAD_DIM_V_FIELD, headDimV.value_or(headDim)},
                       {FLYDSL_SDPA_RDNA_HAS_SINK_FIELD, hasSink}};
    if(decode != 0)
    {
        kernel.metadata[FLYDSL_SDPA_RDNA_MERGE_SYMBOL_FIELD]
            = std::string("flash_attn_decode_merge_rdna_kernel_1");
    }
    else
    {
        kernel.metadata[FLYDSL_SDPA_RDNA_HD_PAIR_FIELD] = hdPair;
        kernel.metadata[FLYDSL_SDPA_RDNA_V_MASK_FIELD] = vMask;
    }
    kernel.priority = 100;
    return kernel;
}

// ---------------------------------------------------------------------------
// graph_match: what this pack accepts
// ---------------------------------------------------------------------------

/// A spec the graph match must accept, named for what it exercises.
struct AcceptedCase
{
    std::string name;
    SdpaGraphSpec spec;
};

class TestFlydslSdpaRdnaGraphAccepts : public ::testing::TestWithParam<AcceptedCase>
{
};

TEST_P(TestFlydslSdpaRdnaGraphAccepts, BindsTheGraph)
{
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(GetParam().spec));
    EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_RDNA, fixture.context()).has_value());
}

SdpaGraphSpec accepted(void (*edit)(SdpaGraphSpec&))
{
    SdpaGraphSpec spec;
    edit(spec);
    return spec;
}

INSTANTIATE_TEST_SUITE_P(
    ,
    TestFlydslSdpaRdnaGraphAccepts,
    ::testing::Values(
        AcceptedCase{"Bf16Bshd", accepted([](SdpaGraphSpec&) {})},
        AcceptedCase{"F16Bhsd", accepted([](SdpaGraphSpec& s) {
                         s.dataType = DataType::HALF;
                         s.layout = SdpaLayout::BHSD;
                     })},
        AcceptedCase{"HeadDim128", accepted([](SdpaGraphSpec& s) { s.headDim = 128; })},
        // The kernel takes any head_dim that is a multiple of 32 from 64 up. Whether
        // an object was SHIPPED for one is kernel_match's question, not this one's.
        AcceptedCase{"HeadDim96", accepted([](SdpaGraphSpec& s) { s.headDim = 96; })},
        AcceptedCase{"HeadDim256", accepted([](SdpaGraphSpec& s) { s.headDim = 256; })},
        // Served by the generic tier, which reads head_dim at runtime.
        AcceptedCase{"HeadDim80", accepted([](SdpaGraphSpec& s) { s.headDim = 80; })},
        // Multi-head latent attention, un-absorbed: V narrower than Q and K.
        AcceptedCase{"ValueHeadDimNarrower", accepted([](SdpaGraphSpec& s) {
                         s.headDim = 192;
                         s.valueHeadDim = 128;
                     })},
        // V wider than Q and K: the aiw padded tiers take both widths at runtime; the RDNA
        // objects decline it by their baked head_dim_v.
        AcceptedCase{"ValueHeadDimWider", accepted([](SdpaGraphSpec& s) { s.valueHeadDim = 128; })},
        // K and V may have different head counts, each dividing Q's.
        AcceptedCase{"ValueHeadsDifferFromKeyHeads", accepted([](SdpaGraphSpec& s) {
                         s.heads = 8;
                         s.kvHeads = 2;
                         s.valueHeads = 4;
                     })},
        AcceptedCase{"PackedQkv", accepted([](SdpaGraphSpec& s) { s.packedQkv = true; })},
        // An additive f32 bias, broadcast the ways the reference reads it.
        AcceptedCase{"AdditiveBias", accepted([](SdpaGraphSpec& s) { s.withBias = true; })},
        AcceptedCase{"BiasPerBatchAndHead", accepted([](SdpaGraphSpec& s) {
                         s.withBias = true;
                         s.biasDims = {s.batch, s.heads, s.seqLenQ, s.seqLenKv};
                     })},
        AcceptedCase{"BiasRankTwo", accepted([](SdpaGraphSpec& s) {
                         s.withBias = true;
                         s.biasDims = {s.seqLenQ, s.seqLenKv};
                     })},
        AcceptedCase{"BiasInTheQueryDtype", accepted([](SdpaGraphSpec& s) {
                         s.withBias = true;
                         s.biasDataType = s.dataType;
                     })},
        AcceptedCase{"BiasOverKeysOnly", accepted([](SdpaGraphSpec& s) {
                         s.withBias = true;
                         s.biasDims = {s.seqLenKv};
                     })},
        // An attention sink per query head, rank 1 and rank 4.
        AcceptedCase{"AttentionSink", accepted([](SdpaGraphSpec& s) { s.withSink = true; })},
        AcceptedCase{"AttentionSinkRank4", accepted([](SdpaGraphSpec& s) {
                         s.withSink = true;
                         s.sinkRank4 = true;
                     })},
        // The sink is FLOAT, cuDNN's and hipDNN's dtype (SEM-022; kernel modifications 31 and
        // 11), strided across heads too.
        AcceptedCase{"SinkStridedAcrossHeads", accepted([](SdpaGraphSpec& s) {
                         s.withSink = true;
                         s.sinkHeadStride = 3;
                     })},
        // The int32 offset bound counts 16-bit halves, two a FLOAT element: 2^24 per head over
        // 64 heads stays inside it, 2^25 declines (the shared decline table).
        AcceptedCase{"SinkHeadOffsetsAtTheInt32Limit", accepted([](SdpaGraphSpec& s) {
                         s.withSink = true;
                         s.heads = 64;
                         s.kvHeads = 8;
                         s.sinkHeadStride = int64_t{1} << 24;
                     })},
        // A 16-bit sink in the query's dtype (the stride argument's bit 32 clear), strided
        // across heads too.
        AcceptedCase{"SinkInTheQueryDtype", accepted([](SdpaGraphSpec& s) {
                         s.withSink = true;
                         s.sinkDataType = s.dataType;
                     })},
        AcceptedCase{"SinkInTheQueryDtypeStridedAcrossHeads", accepted([](SdpaGraphSpec& s) {
                         s.withSink = true;
                         s.sinkDataType = s.dataType;
                         s.sinkHeadStride = 3;
                     })},
        AcceptedCase{"GroupedQueryHeads", accepted([](SdpaGraphSpec& s) {
                         s.heads = 8;
                         s.kvHeads = 2;
                     })},
        AcceptedCase{"MultiQuery", accepted([](SdpaGraphSpec& s) { s.kvHeads = 1; })},
        AcceptedCase{"SequenceNotAMultipleOfAnyTile", accepted([](SdpaGraphSpec& s) {
                         s.seqLenQ = 77;
                         s.seqLenKv = 77;
                     })},
        AcceptedCase{"CrossAttention", accepted([](SdpaGraphSpec& s) {
                         s.seqLenQ = 64;
                         s.seqLenKv = 300;
                     })},
        AcceptedCase{"SingleTokenDecode", accepted([](SdpaGraphSpec& s) {
                         s.seqLenQ = 1;
                         s.seqLenKv = 513;
                     })},
        AcceptedCase{"TopLeftCausal",
                     accepted([](SdpaGraphSpec& s) { s.mask = SdpaMask::TOP_LEFT_CAUSAL; })},
        AcceptedCase{"BottomRightCausalWithMoreKeys", accepted([](SdpaGraphSpec& s) {
                         s.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
                         s.seqLenQ = 64;
                         s.seqLenKv = 300;
                     })},
        // A row no key reaches gets O = 0 and LSE = -inf, as the reference defines it.
        AcceptedCase{"BottomRightCausalWithMoreQueries", accepted([](SdpaGraphSpec& s) {
                         s.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
                         s.seqLenQ = 300;
                         s.seqLenKv = 64;
                     })},
        AcceptedCase{"SlidingWindow",
                     accepted([](SdpaGraphSpec& s) { s.mask = SdpaMask::SLIDING_WINDOW; })},
        AcceptedCase{"LeftOnlyWindow", accepted([](SdpaGraphSpec& s) { s.leftBound = 32; })},
        AcceptedCase{"RightBoundBand", accepted([](SdpaGraphSpec& s) {
                         s.mask = SdpaMask::TOP_LEFT_CAUSAL;
                         s.rightBound = 16;
                     })},
        AcceptedCase{"DeprecatedTopLeftCausal",
                     accepted([](SdpaGraphSpec& s) { s.deprecatedCausalTopLeft = true; })},
        AcceptedCase{"DeprecatedBottomRightCausalWithItsOwnRightBound",
                     accepted([](SdpaGraphSpec& s) {
                         s.deprecatedCausalBottomRight = true;
                         s.rightBound = 0;
                     })},
        // A deprecated boolean with a left_bound keeps the window (gpt-oss SWA graphs), and
        // an explicit right_bound wins over the boolean's 0.
        AcceptedCase{"DeprecatedCausalWithAWindow", accepted([](SdpaGraphSpec& s) {
                         s.deprecatedCausalBottomRight = true;
                         s.leftBound = 32;
                     })},
        AcceptedCase{"DeprecatedCausalWithABand", accepted([](SdpaGraphSpec& s) {
                         s.deprecatedCausalTopLeft = true;
                         s.rightBound = 16;
                     })},
        AcceptedCase{"SoftmaxStats", accepted([](SdpaGraphSpec& s) { s.stats = SdpaStats::LSE; })},
        AcceptedCase{"ScaleAbsent",
                     accepted([](SdpaGraphSpec& s) { s.scaleKind = SdpaScale::ABSENT; })},
        AcceptedCase{"ScaleConstantTensor",
                     accepted([](SdpaGraphSpec& s) { s.scaleKind = SdpaScale::CONSTANT_TENSOR; })},
        AcceptedCase{"ScaleRuntimeTensor",
                     accepted([](SdpaGraphSpec& s) { s.scaleKind = SdpaScale::RUNTIME_TENSOR; })},
        // Every value a field can take that the kernels do handle, beside the declines.
        AcceptedCase{"ComputeTypeUnset",
                     accepted([](SdpaGraphSpec& s) { s.computeDataType = DataType::UNSET; })},
        AcceptedCase{"ComputeTypeHalf",
                     accepted([](SdpaGraphSpec& s) { s.computeDataType = DataType::HALF; })},
        AcceptedCase{"ComputeTypeBfloat16",
                     accepted([](SdpaGraphSpec& s) { s.computeDataType = DataType::BFLOAT16; })},
        AcceptedCase{"OperandsAlignedTo256", accepted([](SdpaGraphSpec& s) {
                         for(const auto uid : {FLYDSL_SDPA_RDNA_Q_UID,
                                               FLYDSL_SDPA_RDNA_K_UID,
                                               FLYDSL_SDPA_RDNA_V_UID,
                                               FLYDSL_SDPA_RDNA_O_UID})
                         {
                             s.alignment[uid] = 256;
                         }
                     })},
        AcceptedCase{"MmaCoreModeHalf",
                     accepted([](SdpaGraphSpec& s) { s.mmaCoreMode = DataType::HALF; })},
        AcceptedCase{"MmaCoreModeBfloat16",
                     accepted([](SdpaGraphSpec& s) { s.mmaCoreMode = DataType::BFLOAT16; })},
        AcceptedCase{"GenerateStatsFalseWithoutATensor",
                     accepted([](SdpaGraphSpec& s) { s.generateStats = false; })},
        AcceptedCase{"StatsTensorWithGenerateStatsUnset", accepted([](SdpaGraphSpec& s) {
                         s.stats = SdpaStats::LSE;
                         s.generateStats = std::nullopt;
                     })},
        AcceptedCase{"ScaleTensorOfRankFour", accepted([](SdpaGraphSpec& s) {
                         s.scaleKind = SdpaScale::RUNTIME_TENSOR;
                         s.scaleDims = {1, 1, 1, 1};
                     })},
        AcceptedCase{"ScaleTensorInHalf", accepted([](SdpaGraphSpec& s) {
                         s.scaleKind = SdpaScale::RUNTIME_TENSOR;
                         s.scaleDataType = DataType::HALF;
                     })},
        // Exact f32 (prefill kernel modification 34; TestFlydslSdpaRdnaF32Graph).
        AcceptedCase{"Fp32", accepted([](SdpaGraphSpec& s) { s.dataType = DataType::FLOAT; })}),
    [](const ::testing::TestParamInfo<AcceptedCase>& info) { return info.param.name; });

// ---------------------------------------------------------------------------
// graph_match: every field, each value no kernel handles declined by all three engines that
// share this matcher
// ---------------------------------------------------------------------------

class TestFlydslSdpaRdnaFieldDeclines : public ::testing::TestWithParam<SdpaFieldDecline>
{
};

TEST_P(TestFlydslSdpaRdnaFieldDeclines, DeclinesTheField)
{
    SdpaGraphSpec spec;
    {
        const GraphFixture base(buildFlydslSdpaRdnaGraph(spec));
        ASSERT_TRUE(matchesGraph(FLYDSL_SDPA_RDNA, base.context()).has_value())
            << "the spec the case edits must be accepted on its own";
    }
    if(GetParam().control)
    {
        auto control = spec;
        GetParam().control(control);
        const GraphFixture accepted(buildFlydslSdpaRdnaGraph(control));
        ASSERT_TRUE(matchesGraph(FLYDSL_SDPA_RDNA, accepted.context()).has_value())
            << "the case's feature without its defect must be accepted";
    }
    GetParam().apply(spec);
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    for(const auto* engine : {&FLYDSL_SDPA_RDNA, &FLYDSL_SDPA_RDNA_DECODE, &FLYDSL_SDPA_AIW})
    {
        EXPECT_FALSE(matchesGraph(*engine, fixture.context()).has_value()) << engine->engineName;
    }
}

/// The shared table without the f32 case: the RDNA prefill engine serves f32 graphs (kernel
/// modification 34; TestFlydslSdpaRdnaF32Graph, which checks the decode and aiw engines decline
/// them).
std::vector<SdpaFieldDecline> rdnaFieldDeclines()
{
    auto cases = sdpaFieldDeclines();
    cases.erase(std::remove_if(cases.begin(),
                               cases.end(),
                               [](const SdpaFieldDecline& c) { return c.name == "Fp32"; }),
                cases.end());
    return cases;
}

INSTANTIATE_TEST_SUITE_P(,
                         TestFlydslSdpaRdnaFieldDeclines,
                         ::testing::ValuesIn(rdnaFieldDeclines()),
                         [](const auto& info) { return info.param.name; });

/// The shared pass-by-value table, plus the bias in the shape a host scalar has: rank 1, one
/// element. The RDNA engines accept that bias as a device tensor (it broadcasts over every
/// axis); the CDNA engines decline it for its broadcast key axis, so it is RDNA's case only.
std::vector<SdpaFieldDecline> passByValueDeclines()
{
    auto cases = sdpaPassByValueDeclines();
    const auto scalarBias = [](SdpaGraphSpec& s) {
        s.withBias = true;
        s.biasDataType = s.dataType;
        s.biasDims = {1};
        s.biasStrides = {1};
    };
    cases.push_back({"PassByValueScalarBias",
                     [scalarBias](SdpaGraphSpec& s) {
                         scalarBias(s);
                         s.passByValueTensors.insert(FLYDSL_SDPA_RDNA_BIAS_UID);
                     },
                     scalarBias});
    return cases;
}

INSTANTIATE_TEST_SUITE_P(PassByValue,
                         TestFlydslSdpaRdnaFieldDeclines,
                         ::testing::ValuesIn(passByValueDeclines()),
                         [](const auto& info) { return info.param.name; });

// ---------------------------------------------------------------------------
// graph_match: what this pack declines, each for the reason the kernel cannot serve it
// ---------------------------------------------------------------------------

class TestFlydslSdpaRdnaGraphDeclines : public ::testing::TestWithParam<AcceptedCase>
{
};

TEST_P(TestFlydslSdpaRdnaGraphDeclines, DeclinesTheGraph)
{
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(GetParam().spec));
    EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_RDNA, fixture.context()).has_value());
}

INSTANTIATE_TEST_SUITE_P(
    ,
    TestFlydslSdpaRdnaGraphDeclines,
    ::testing::Values(
        // One element type throughout the kernel.
        AcceptedCase{"MixedDtypes",
                     accepted([](SdpaGraphSpec& s) { s.keyDataType = DataType::HALF; })},
        // Each lane reads a row's head-dim values as one contiguous vector.
        AcceptedCase{"StridedHeadDim",
                     accepted([](SdpaGraphSpec& s) { s.queryHeadDimStride = 2; })},
        // The kv head is the query head divided by the group size.
        AcceptedCase{"HeadsNotAMultipleOfKvHeads", accepted([](SdpaGraphSpec& s) {
                         s.heads = 6;
                         s.kvHeads = 4;
                     })},
        AcceptedCase{"HeadsNotAMultipleOfValueHeads", accepted([](SdpaGraphSpec& s) {
                         s.heads = 6;
                         s.kvHeads = 2;
                         s.valueHeads = 4;
                     })},
        AcceptedCase{"BothDeprecatedBooleans", accepted([](SdpaGraphSpec& s) {
                         s.deprecatedCausalTopLeft = true;
                         s.deprecatedCausalBottomRight = true;
                     })},
        AcceptedCase{"UnknownDiagonalAlignment", accepted([](SdpaGraphSpec& s) {
                         s.mask = SdpaMask::TOP_LEFT_CAUSAL;
                         s.diagonalAlignment
                             = static_cast<hipdnn_flatbuffers_sdk::data_objects::DiagonalAlignment>(
                                 7);
                     })},
        // A bound below -1 has no meaning in the reference's convention.
        AcceptedCase{"LeftBoundBelowMinusOne",
                     accepted([](SdpaGraphSpec& s) { s.leftBound = -2; })},
        // left_bound = 0 keeps no key at or before the diagonal (cuDNN's convention), and the
        // kernel's window, one less, would read it as unbounded.
        AcceptedCase{"LeftBoundZero", accepted([](SdpaGraphSpec& s) { s.leftBound = 0; })},
        // The kernel reads a bias in f32 or the query's dtype, and only one that broadcasts
        // to [B, H, Sq, Skv].
        AcceptedCase{"BiasInAThirdDtype", accepted([](SdpaGraphSpec& s) {
                         s.withBias = true;
                         s.biasDataType = DataType::HALF;
                     })},
        AcceptedCase{"BiasThatDoesNotBroadcast", accepted([](SdpaGraphSpec& s) {
                         s.withBias = true;
                         s.biasDims = {1, 1, s.seqLenQ, s.seqLenKv + 1};
                     })},
        AcceptedCase{"BiasOfRankFive", accepted([](SdpaGraphSpec& s) {
                         s.withBias = true;
                         s.biasDims = {1, 1, 1, s.seqLenQ, s.seqLenKv};
                     })},
        // The LSE output the kernel writes is f32 [B, H, Sq, 1], and only when named.
        AcceptedCase{"StatsBf16",
                     accepted([](SdpaGraphSpec& s) { s.stats = SdpaStats::LSE_BF16; })},
        AcceptedCase{"StatsWrongShape",
                     accepted([](SdpaGraphSpec& s) { s.stats = SdpaStats::LSE_WRONG_SHAPE; })},
        AcceptedCase{"StatsRequestedWithoutTensor", accepted([](SdpaGraphSpec& s) {
                         s.stats = SdpaStats::REQUESTED_WITHOUT_TENSOR;
                     })},
        // A ragged (THD) operand would be read as one dense batch.
        AcceptedCase{"RaggedQuery", accepted([](SdpaGraphSpec& s) { s.raggedQuery = true; })},
        AcceptedCase{"Dropout", accepted([](SdpaGraphSpec& s) { s.withDropout = true; })},
        // A scale behind a device pointer is not a kernel argument.
        AcceptedCase{"ScaleDeviceTensor",
                     accepted([](SdpaGraphSpec& s) { s.scaleKind = SdpaScale::DEVICE_TENSOR; })}),
    [](const ::testing::TestParamInfo<AcceptedCase>& info) { return info.param.name; });

// ---------------------------------------------------------------------------
// Exact f32 (prefill kernel modification 34): only the prefill engine builds f32 objects
// ---------------------------------------------------------------------------

SdpaGraphSpec f32Spec()
{
    SdpaGraphSpec spec;
    spec.dataType = DataType::FLOAT;
    return spec;
}

TEST(TestFlydslSdpaRdnaF32Graph, OnlyThePrefillEngineTakesAnF32Graph)
{
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(f32Spec()));
    EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_RDNA, fixture.context()).has_value());
    EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_RDNA_DECODE, fixture.context()).has_value());
    EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_AIW, fixture.context()).has_value());
}

class TestFlydslSdpaRdnaF32GraphAccepts : public ::testing::TestWithParam<AcceptedCase>
{
};

TEST_P(TestFlydslSdpaRdnaF32GraphAccepts, BindsTheGraph)
{
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(GetParam().spec));
    EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_RDNA, fixture.context()).has_value());
}

SdpaGraphSpec f32Accepted(void (*edit)(SdpaGraphSpec&))
{
    auto spec = f32Spec();
    edit(spec);
    return spec;
}

INSTANTIATE_TEST_SUITE_P(
    ,
    TestFlydslSdpaRdnaF32GraphAccepts,
    ::testing::Values(
        AcceptedCase{"MmaCoreModeFloat",
                     f32Accepted([](SdpaGraphSpec& s) { s.mmaCoreMode = DataType::FLOAT; })},
        AcceptedCase{"ComputeTypeUnset",
                     f32Accepted([](SdpaGraphSpec& s) { s.computeDataType = DataType::UNSET; })},
        AcceptedCase{"CausalWithTheLse", f32Accepted([](SdpaGraphSpec& s) {
                         s.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
                         s.stats = SdpaStats::LSE;
                     })},
        // An f32 bias is the query's dtype too.
        AcceptedCase{"Bias", f32Accepted([](SdpaGraphSpec& s) { s.withBias = true; })},
        AcceptedCase{"Dropout", f32Accepted([](SdpaGraphSpec& s) { setDropout(s, 0.1F); })},
        AcceptedCase{"PackedAndDropping", f32Accepted([](SdpaGraphSpec& s) {
                         setDropout(s, 0.1F);
                         setPacked(s, {128, 37}, {100, 128});
                     })},
        AcceptedCase{"GenericHeadDim", f32Accepted([](SdpaGraphSpec& s) { s.headDim = 136; })},
        // The slices' 32-bit reach counted in f32 bytes: just inside.
        AcceptedCase{"SlicesJustInsideTwoGiB", f32Accepted([](SdpaGraphSpec& s) {
                         s.querySequenceStride = int64_t{1} << 22;
                         s.keySequenceStride = int64_t{1} << 22;
                         s.valueSequenceStride = int64_t{1} << 22;
                     })}),
    [](const ::testing::TestParamInfo<AcceptedCase>& info) { return info.param.name; });

/// What an f32 graph declines that a 16-bit one need not, each with the accepted control.
std::vector<SdpaFieldDecline> f32Declines()
{
    // (Skv - 1) * 6'000'000 + D elements is past 2^31 bytes in f32 but not in 16 bits; at
    // 2^22 it is inside in f32 too.
    static constexpr int64_t PAST_IN_F32 = 6'000'000;
    static constexpr int64_t INSIDE_IN_F32 = int64_t{1} << 22;
    return {
        // The f32 objects compute exact f32 products: a reduced-precision MMA is not theirs.
        {"MmaCoreModeHalf",
         [](SdpaGraphSpec& s) { s.mmaCoreMode = DataType::HALF; },
         [](SdpaGraphSpec& s) { s.mmaCoreMode = DataType::FLOAT; }},
        {"MmaCoreModeBfloat16",
         [](SdpaGraphSpec& s) { s.mmaCoreMode = DataType::BFLOAT16; },
         [](SdpaGraphSpec& s) { s.mmaCoreMode = DataType::UNSET; }},
        // No f32 object adds a sink.
        {"Sink",
         [](SdpaGraphSpec& s) {
             s.withSink = true;
             s.sinkDataType = DataType::FLOAT;
         },
         nullptr},
        // Q is read through a bounds-checked range by the f32 objects only.
        {"QuerySlicePastTwoGiB",
         [](SdpaGraphSpec& s) { s.querySequenceStride = PAST_IN_F32; },
         [](SdpaGraphSpec& s) { s.querySequenceStride = INSIDE_IN_F32; }},
        {"KeySlicePastTwoGiB",
         [](SdpaGraphSpec& s) { s.keySequenceStride = PAST_IN_F32; },
         [](SdpaGraphSpec& s) { s.keySequenceStride = INSIDE_IN_F32; }},
        {"ValueSlicePastTwoGiB",
         [](SdpaGraphSpec& s) { s.valueSequenceStride = PAST_IN_F32; },
         [](SdpaGraphSpec& s) { s.valueSequenceStride = INSIDE_IN_F32; }},
    };
}

class TestFlydslSdpaRdnaF32Declines : public ::testing::TestWithParam<SdpaFieldDecline>
{
};

TEST_P(TestFlydslSdpaRdnaF32Declines, DeclinesTheField)
{
    auto spec = f32Spec();
    if(GetParam().control)
    {
        auto control = spec;
        GetParam().control(control);
        const GraphFixture accepted(buildFlydslSdpaRdnaGraph(control));
        ASSERT_TRUE(matchesGraph(FLYDSL_SDPA_RDNA, accepted.context()).has_value())
            << "the case's feature without its defect must be accepted";
    }
    GetParam().apply(spec);
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_RDNA, fixture.context()).has_value());
}

INSTANTIATE_TEST_SUITE_P(,
                         TestFlydslSdpaRdnaF32Declines,
                         ::testing::ValuesIn(f32Declines()),
                         [](const auto& info) { return info.param.name; });

TEST(TestFlydslSdpaRdnaF32Graph, A16BitGraphKeepsItsSliceBoundsInTwoByteElements)
{
    // The stride an f32 graph declines (f32Declines) is inside 2^31 bytes in 16 bits, and a
    // 16-bit object reads Q without a bounds-checked range.
    SdpaGraphSpec spec;
    spec.querySequenceStride = 6'000'000;
    spec.keySequenceStride = 6'000'000;
    spec.valueSequenceStride = 6'000'000;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_RDNA, fixture.context()).has_value());
}

TEST(TestFlydslSdpaRdnaF32KernelMatch, RunsAnF32GraphOnTheF32ObjectsOnly)
{
    const auto f32Object = makeFlydslSdpaRdnaKernel("f32", 0, 0, 128, 32, 1, 0, 64);
    const auto bf16Object = makeFlydslSdpaRdnaKernel("bf16", 0, 0, 128, 32, 1, 0, 64);
    const auto f32Graph = f32Spec();
    const GraphFixture f32Fixture(buildFlydslSdpaRdnaGraph(f32Graph));
    const auto f32Bound = bindingsFor(f32Graph);
    EXPECT_TRUE(matchesKernel(FLYDSL_SDPA_RDNA, f32Fixture.context(), f32Object, f32Bound));
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA, f32Fixture.context(), bf16Object, f32Bound));
    const SdpaGraphSpec bf16Graph;
    const GraphFixture bf16Fixture(buildFlydslSdpaRdnaGraph(bf16Graph));
    const auto bf16Bound = bindingsFor(bf16Graph);
    EXPECT_TRUE(matchesKernel(FLYDSL_SDPA_RDNA, bf16Fixture.context(), bf16Object, bf16Bound));
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA, bf16Fixture.context(), f32Object, bf16Bound));
}

TEST(TestFlydslSdpaRdnaF32KernelMatch, RunsANonPositiveScaleOnTheF32BiasObject)
{
    // The zero bias is in the query's dtype: f32, so an f32-bias object reads it (the 16-bit
    // graphs' bias_q objects: TestFlydslSdpaRdnaScaleKernelMatch).
    const auto plain = makeFlydslSdpaRdnaKernel("f32", 0, 0, 128, 32, 1, 0, 64);
    const auto biasF32 = makeFlydslSdpaRdnaKernel("f32", 0, 0, 128, 32, 1, 1, 64);
    const auto biasQ = makeFlydslSdpaRdnaKernel("f32", 0, 0, 128, 32, 1, 1, 64, 0, 0, 1);
    auto spec = f32Spec();
    spec.scale = 0.0F;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    const auto bound = bindingsFor(spec);
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA, fixture.context(), plain, bound));
    EXPECT_TRUE(matchesKernel(FLYDSL_SDPA_RDNA, fixture.context(), biasF32, bound));
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA, fixture.context(), biasQ, bound));
}

// ---------------------------------------------------------------------------
// graph_match: what it binds
// ---------------------------------------------------------------------------

TEST(TestFlydslSdpaRdnaBinding, BindsTheFourOperandsByUid)
{
    const auto bound = bindingsFor();
    EXPECT_EQ(boundInt(bound, std::string(FLYDSL_SDPA_RDNA.inputAToken).c_str()),
              FLYDSL_SDPA_RDNA_Q_UID);
    EXPECT_EQ(boundInt(bound, std::string(FLYDSL_SDPA_RDNA.inputBToken).c_str()),
              FLYDSL_SDPA_RDNA_K_UID);
    EXPECT_EQ(boundInt(bound, FLYDSL_SDPA_RDNA_V_TOKEN), FLYDSL_SDPA_RDNA_V_UID);
    EXPECT_EQ(boundInt(bound, std::string(FLYDSL_SDPA_RDNA.outputToken).c_str()),
              FLYDSL_SDPA_RDNA_O_UID);
}

TEST(TestFlydslSdpaRdnaBinding, AnUnmaskedGraphSelectsTheNonCausalVariant)
{
    const auto bound = bindingsFor();
    EXPECT_EQ(boundInt(bound, FLYDSL_SDPA_RDNA_CAUSAL_TOKEN), 0);
    EXPECT_EQ(boundInt(bound, FLYDSL_SDPA_RDNA_RIGHT_BOUND_TOKEN), -1);
    EXPECT_EQ(boundInt(bound, FLYDSL_SDPA_RDNA_LEFT_BOUND_TOKEN), -1);
    EXPECT_EQ(boundInt(bound, FLYDSL_SDPA_RDNA_STATS_TOKEN), FLYDSL_SDPA_RDNA_NO_STATS);
}

TEST(TestFlydslSdpaRdnaBinding, TopLeftCausalIsARightBoundOfZeroAtTheTopLeft)
{
    SdpaGraphSpec spec;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.seqLenQ = 64;
    spec.seqLenKv = 300;
    const auto bound = bindingsFor(spec);
    EXPECT_EQ(boundInt(bound, FLYDSL_SDPA_RDNA_CAUSAL_TOKEN), 1);
    EXPECT_EQ(boundInt(bound, FLYDSL_SDPA_RDNA_RIGHT_BOUND_TOKEN), 0);
    EXPECT_EQ(boundInt(bound, FLYDSL_SDPA_RDNA_ALIGN_BOTTOM_RIGHT_TOKEN), 0);
}

TEST(TestFlydslSdpaRdnaBinding, BottomRightCausalLeavesTheOffsetToTheKernel)
{
    SdpaGraphSpec spec;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.seqLenQ = 64;
    spec.seqLenKv = 300;
    const auto bound = bindingsFor(spec);
    EXPECT_EQ(boundInt(bound, FLYDSL_SDPA_RDNA_CAUSAL_TOKEN), 1);
    // The kernel derives Skv - Sq itself, so per-batch lengths can move it later.
    EXPECT_EQ(boundInt(bound, FLYDSL_SDPA_RDNA_RIGHT_BOUND_TOKEN), 0);
    EXPECT_EQ(boundInt(bound, FLYDSL_SDPA_RDNA_ALIGN_BOTTOM_RIGHT_TOKEN), 1);
}

TEST(TestFlydslSdpaRdnaBinding, TheDeprecatedBottomRightBooleanIsCausalAtTheBottomRight)
{
    // The graph's alignment field says top-left; the boolean overrides it, as in the
    // reference.
    SdpaGraphSpec spec;
    spec.deprecatedCausalBottomRight = true;
    spec.seqLenQ = 64;
    spec.seqLenKv = 300;
    const auto bound = bindingsFor(spec);
    EXPECT_EQ(boundInt(bound, FLYDSL_SDPA_RDNA_CAUSAL_TOKEN), 1);
    EXPECT_EQ(boundInt(bound, FLYDSL_SDPA_RDNA_RIGHT_BOUND_TOKEN), 0);
    EXPECT_EQ(boundInt(bound, FLYDSL_SDPA_RDNA_ALIGN_BOTTOM_RIGHT_TOKEN), 1);
    // With a left_bound too, the window is kept (cuDNN and #13065), not dropped, as the
    // kernel's window: one less than the graph's bound.
    spec.leftBound = 32;
    EXPECT_EQ(boundInt(bindingsFor(spec), FLYDSL_SDPA_RDNA_LEFT_BOUND_TOKEN), 31);
}

TEST(TestFlydslSdpaRdnaBinding, TheDeprecatedTopLeftBooleanIsCausalAtTheStoredAlignment)
{
    // causal_mask is right 0 at the alignment the graph stores: top-left by default, and
    // bottom-right when diagonal_alignment says so, as the reference resolves it.
    SdpaGraphSpec spec;
    spec.deprecatedCausalTopLeft = true;
    spec.seqLenQ = 64;
    spec.seqLenKv = 300;
    const auto topLeft = bindingsFor(spec);
    EXPECT_EQ(boundInt(topLeft, FLYDSL_SDPA_RDNA_CAUSAL_TOKEN), 1);
    EXPECT_EQ(boundInt(topLeft, FLYDSL_SDPA_RDNA_RIGHT_BOUND_TOKEN), 0);
    EXPECT_EQ(boundInt(topLeft, FLYDSL_SDPA_RDNA_ALIGN_BOTTOM_RIGHT_TOKEN), 0);
    spec.diagonalAlignment = hipdnn_flatbuffers_sdk::data_objects::DiagonalAlignment::BOTTOM_RIGHT;
    const auto bottomRight = bindingsFor(spec);
    EXPECT_EQ(boundInt(bottomRight, FLYDSL_SDPA_RDNA_CAUSAL_TOKEN), 1);
    EXPECT_EQ(boundInt(bottomRight, FLYDSL_SDPA_RDNA_RIGHT_BOUND_TOKEN), 0);
    EXPECT_EQ(boundInt(bottomRight, FLYDSL_SDPA_RDNA_ALIGN_BOTTOM_RIGHT_TOKEN), 1);
    // A right_bound the graph sets wins over the boolean's 0: a band, not plain causal.
    spec.diagonalAlignment.reset();
    spec.rightBound = 16;
    const auto band = bindingsFor(spec);
    EXPECT_EQ(boundInt(band, FLYDSL_SDPA_RDNA_CAUSAL_TOKEN), 1);
    EXPECT_EQ(boundInt(band, FLYDSL_SDPA_RDNA_RIGHT_BOUND_TOKEN), 16);
    EXPECT_EQ(boundInt(band, FLYDSL_SDPA_RDNA_ALIGN_BOTTOM_RIGHT_TOKEN), 0);
}

TEST(TestFlydslSdpaRdnaBinding, ALeftBoundCountsTheDiagonalKey)
{
    // cuDNN's left_bound L keeps L keys up to and including the diagonal; the kernels take
    // the keys before it, L - 1: 1 is the diagonal alone (0 before it), 2 one key more.
    SdpaGraphSpec spec;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.leftBound = 1;
    EXPECT_EQ(boundInt(bindingsFor(spec), FLYDSL_SDPA_RDNA_LEFT_BOUND_TOKEN), 0);
    spec.leftBound = 2;
    EXPECT_EQ(boundInt(bindingsFor(spec), FLYDSL_SDPA_RDNA_LEFT_BOUND_TOKEN), 1);
    spec.leftBound.reset();
    EXPECT_EQ(boundInt(bindingsFor(spec), FLYDSL_SDPA_RDNA_LEFT_BOUND_TOKEN), -1);
}

TEST(TestFlydslSdpaRdnaBinding, AWindowBindsItsLeftBoundAndClampsAnOversizedOne)
{
    // left_bound = L keeps the L keys ending at the diagonal (cuDNN); the kernel keeps
    // left_bound + 1, so it is bound one less, and 1 binds 0, the diagonal alone.
    SdpaGraphSpec spec;
    spec.mask = SdpaMask::SLIDING_WINDOW;
    EXPECT_EQ(boundInt(bindingsFor(spec), FLYDSL_SDPA_RDNA_LEFT_BOUND_TOKEN), 63);
    spec.leftBound = 1;
    EXPECT_EQ(boundInt(bindingsFor(spec), FLYDSL_SDPA_RDNA_LEFT_BOUND_TOKEN), 0);

    // Past Sq + Skv a window masks nothing more, and the kernel's int32 sums need the
    // bound kept in range.
    spec.leftBound = int64_t{1} << 40;
    EXPECT_EQ(boundInt(bindingsFor(spec), FLYDSL_SDPA_RDNA_LEFT_BOUND_TOKEN),
              spec.seqLenQ + spec.seqLenKv);
}

TEST(TestFlydslSdpaRdnaBinding, ClampsAnOversizedRightBoundPastBothLengths)
{
    // Bottom-right with more queries than keys: the diagonal starts at Skv - Sq, so a
    // bound clamped to Skv would hide keys the first rows reach.
    SdpaGraphSpec spec;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.seqLenQ = 300;
    spec.seqLenKv = 64;
    spec.rightBound = 250;
    EXPECT_EQ(boundInt(bindingsFor(spec), FLYDSL_SDPA_RDNA_RIGHT_BOUND_TOKEN), 250);

    spec.rightBound = int64_t{1} << 40;
    EXPECT_EQ(boundInt(bindingsFor(spec), FLYDSL_SDPA_RDNA_RIGHT_BOUND_TOKEN),
              spec.seqLenQ + spec.seqLenKv);
}

TEST(TestFlydslSdpaRdnaBinding, ABandSelectsTheCausalVariantWithItsRightBound)
{
    SdpaGraphSpec spec;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.rightBound = 16;
    const auto bound = bindingsFor(spec);
    EXPECT_EQ(boundInt(bound, FLYDSL_SDPA_RDNA_CAUSAL_TOKEN), 1);
    EXPECT_EQ(boundInt(bound, FLYDSL_SDPA_RDNA_RIGHT_BOUND_TOKEN), 16);
}

TEST(TestFlydslSdpaRdnaBinding, BindsTheStatsOutputByUid)
{
    SdpaGraphSpec spec;
    spec.stats = SdpaStats::LSE;
    EXPECT_EQ(boundInt(bindingsFor(spec), FLYDSL_SDPA_RDNA_STATS_TOKEN),
              FLYDSL_SDPA_RDNA_STATS_UID);
}

TEST(TestFlydslSdpaRdnaBinding, BindsAnExplicitScaleAsItsBitPattern)
{
    // As an integer, 0.0625 would read on the device as a denormal near zero.
    SdpaGraphSpec spec;
    spec.scale = 0.0625F;
    const auto bound = bindingsFor(spec);
    EXPECT_EQ(boundInt(bound, FLYDSL_SDPA_RDNA_SCALE_SOURCE_TOKEN), FLYDSL_SDPA_RDNA_SCALE_BAKED);
    EXPECT_EQ(boundScale(bound), 0.0625F);
}

TEST(TestFlydslSdpaRdnaBinding, AnAbsentScaleDefaultsToOne)
{
    // cuDNN's default, which hipDNN's CPU reference applies too (CpuFpReferenceSdpa.hpp).
    SdpaGraphSpec spec;
    spec.scaleKind = SdpaScale::ABSENT;
    spec.headDim = 128;
    const auto bound = bindingsFor(spec);
    EXPECT_EQ(boundInt(bound, FLYDSL_SDPA_RDNA_SCALE_SOURCE_TOKEN), FLYDSL_SDPA_RDNA_SCALE_BAKED);
    EXPECT_FLOAT_EQ(boundScale(bound), 1.0F);
}

TEST(TestFlydslSdpaRdnaBinding, AScaleTensorIsBoundByUidForExecuteToResolve)
{
    SdpaGraphSpec spec;
    spec.scaleKind = SdpaScale::RUNTIME_TENSOR;
    const auto bound = bindingsFor(spec);
    EXPECT_EQ(boundInt(bound, FLYDSL_SDPA_RDNA_SCALE_SOURCE_TOKEN), FLYDSL_SDPA_RDNA_SCALE_TENSOR);
    EXPECT_EQ(boundInt(bound, FLYDSL_SDPA_RDNA_SCALE_TOKEN), FLYDSL_SDPA_RDNA_SCALE_UID);
}

// ---------------------------------------------------------------------------
// kernel_match: which candidate a graph selects
// ---------------------------------------------------------------------------

TEST(TestFlydslSdpaRdnaKernelMatch, AdmitsTheCandidateBuiltForTheGraphsClass)
{
    SdpaGraphSpec spec;
    spec.headDim = 128;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    const auto bound = bindingsFor(spec);
    EXPECT_TRUE(matchesKernel(
        FLYDSL_SDPA_RDNA, fixture.context(), makeFlydslSdpaRdnaKernel("bf16", 128, 1), bound));
}

TEST(TestFlydslSdpaRdnaKernelMatch, DeclinesEachBakedAxisThatDisagrees)
{
    SdpaGraphSpec spec;
    spec.headDim = 128;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    const auto bound = bindingsFor(spec);

    EXPECT_FALSE(matchesKernel(
        FLYDSL_SDPA_RDNA, fixture.context(), makeFlydslSdpaRdnaKernel("f16", 128, 1), bound));
    EXPECT_FALSE(matchesKernel(
        FLYDSL_SDPA_RDNA, fixture.context(), makeFlydslSdpaRdnaKernel("bf16", 64, 1), bound));
    EXPECT_FALSE(matchesKernel(
        FLYDSL_SDPA_RDNA, fixture.context(), makeFlydslSdpaRdnaKernel("bf16", 128, 0), bound));
}

TEST(TestFlydslSdpaRdnaKernelMatch, DeclinesACandidateWhoseTileIsNotOneTheKernelBuilds)
{
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph());
    const auto bound = bindingsFor();

    // block_m is whole waves of 16 rows; block_n whole 32-key sub-tiles.
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA,
                               fixture.context(),
                               makeFlydslSdpaRdnaKernel("bf16", 64, 0, 120, 32),
                               bound));
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA,
                               fixture.context(),
                               makeFlydslSdpaRdnaKernel("bf16", 64, 0, 128, 48),
                               bound));
}

TEST(TestFlydslSdpaRdnaKernelMatch, AdmitsHeadDimPairsAndDeclinesAnyOtherWaveCount)
{
    SdpaGraphSpec spec;
    spec.headDim = 256;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    const auto bound = bindingsFor(spec);

    // hd_pair is 0 or 1: the dispatcher launches block_m / 16 waves, or twice that.
    EXPECT_TRUE(
        matchesKernel(FLYDSL_SDPA_RDNA,
                      fixture.context(),
                      makeFlydslSdpaRdnaKernel("bf16", 256, 0, 64, 32, 1, 0, std::nullopt, 0, 1),
                      bound));
    EXPECT_FALSE(
        matchesKernel(FLYDSL_SDPA_RDNA,
                      fixture.context(),
                      makeFlydslSdpaRdnaKernel("bf16", 256, 0, 64, 32, 1, 0, std::nullopt, 0, 2),
                      bound));
}

TEST(TestFlydslSdpaRdnaKernelMatch, AdmitsAColumnSplitThatDividesTheHead)
{
    SdpaGraphSpec spec;
    spec.headDim = 256;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    const auto bound = bindingsFor(spec);

    EXPECT_TRUE(matchesKernel(FLYDSL_SDPA_RDNA,
                              fixture.context(),
                              makeFlydslSdpaRdnaKernel("bf16", 256, 0, 128, 32, 2),
                              bound));
}

TEST(TestFlydslSdpaRdnaKernelMatch, DeclinesAColumnSplitThatDoesNotDivideTheHead)
{
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph());
    const auto bound = bindingsFor();

    // head_dim 64 into 3 column tiles, and a split of none at all.
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA,
                               fixture.context(),
                               makeFlydslSdpaRdnaKernel("bf16", 64, 0, 128, 32, 3),
                               bound));
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA,
                               fixture.context(),
                               makeFlydslSdpaRdnaKernel("bf16", 64, 0, 128, 32, 0),
                               bound));
}

TEST(TestFlydslSdpaRdnaKernelMatch, AGenericObjectServesMultiplesOfEightUpToItsLargest)
{
    // head_dim 0 is the generic object's: it reads the real one at runtime.
    const auto generic128 = makeFlydslSdpaRdnaKernel("bf16", 0, 0, 128, 32, 1, 0, 128);
    const auto generic256 = makeFlydslSdpaRdnaKernel("bf16", 0, 0, 128, 32, 4, 0, 256);
    const auto matches = [](int64_t headDim, const KernelDefinition& kernel) {
        SdpaGraphSpec spec;
        spec.headDim = headDim;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        return matchesKernel(FLYDSL_SDPA_RDNA, fixture.context(), kernel, bindingsFor(spec));
    };

    EXPECT_TRUE(matches(8, generic128));
    EXPECT_TRUE(matches(80, generic128));
    EXPECT_TRUE(matches(128, generic128));
    EXPECT_FALSE(matches(84, generic128)) << "not a multiple of 8";
    EXPECT_FALSE(matches(136, generic128)) << "past its largest";
    EXPECT_TRUE(matches(136, generic256));
    EXPECT_TRUE(matches(248, generic256));
}

TEST(TestFlydslSdpaRdnaKernelMatch, ASpecializedObjectServesOnlyItsOwnHead)
{
    SdpaGraphSpec spec;
    spec.headDim = 80;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    // A record claiming head_dim 64 but a larger maximum is malformed, not generic.
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA,
                               fixture.context(),
                               makeFlydslSdpaRdnaKernel("bf16", 64, 0, 128, 32, 1, 0, 128),
                               bindingsFor(spec)));
}

TEST(TestFlydslSdpaRdnaKernelMatch, AnMlaObjectServesOnlyItsHeadDimPair)
{
    SdpaGraphSpec mla;
    mla.headDim = 192;
    mla.valueHeadDim = 128;
    const GraphFixture narrowV(buildFlydslSdpaRdnaGraph(mla));
    const auto narrowBound = bindingsFor(mla);
    SdpaGraphSpec square;
    square.headDim = 192;
    const GraphFixture sameV(buildFlydslSdpaRdnaGraph(square));
    const auto squareBound = bindingsFor(square);

    const auto mlaKernel
        = makeFlydslSdpaRdnaKernel("bf16", 192, 0, 64, 32, 1, 0, 192, 0, 1, 0, int64_t{128});
    const auto generic
        = makeFlydslSdpaRdnaKernel("bf16", 0, 0, 64, 32, 1, 0, int64_t{224}, 0, 1, 0, int64_t{0});
    EXPECT_TRUE(matchesKernel(FLYDSL_SDPA_RDNA, narrowV.context(), mlaKernel, narrowBound));
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA, sameV.context(), mlaKernel, squareBound));
    // A generic object's V is its runtime head_dim, so it serves only the square graph.
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA, narrowV.context(), generic, narrowBound));
    EXPECT_TRUE(matchesKernel(FLYDSL_SDPA_RDNA, sameV.context(), generic, squareBound));

    // An MLA graph with a bias runs on the MLA bias objects, of the bias's dtype; the
    // plain MLA object declines it, and a bias MLA object a graph without one.
    auto biased = mla;
    biased.withBias = true;
    const GraphFixture withBias(buildFlydslSdpaRdnaGraph(biased));
    const auto biasBound = bindingsFor(biased);
    const auto mlaBias
        = makeFlydslSdpaRdnaKernel("bf16", 192, 0, 64, 32, 1, 1, 192, 0, 1, 0, int64_t{128});
    const auto mlaBiasQ
        = makeFlydslSdpaRdnaKernel("bf16", 192, 0, 64, 32, 1, 1, 192, 0, 1, 1, int64_t{128});
    EXPECT_TRUE(matchesKernel(FLYDSL_SDPA_RDNA, withBias.context(), mlaBias, biasBound));
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA, withBias.context(), mlaBiasQ, biasBound));
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA, withBias.context(), mlaKernel, biasBound));
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA, narrowV.context(), mlaBias, narrowBound));
}

TEST(TestFlydslSdpaRdnaKernelMatch, DeclinesAValueHeadDimWiderThanTheQueryOne)
{
    // The graph match admits V wider than Q/K (the aiw padded tiers and the RDNA pair tiers
    // serve it, APairTierServesHeadDimsThatDiffer); every other RDNA prefill and decode object
    // declines it: a generic one's V is its runtime head_dim, a specialized or MLA one's its
    // baked head_dim_v.
    SdpaGraphSpec wide;
    wide.headDim = 96;
    wide.valueHeadDim = 128;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(wide));
    const auto bound = matchesGraph(FLYDSL_SDPA_RDNA, fixture.context());
    ASSERT_TRUE(bound.has_value());
    const auto generic
        = makeFlydslSdpaRdnaKernel("bf16", 0, 0, 64, 32, 1, 0, int64_t{128}, 0, 1, 0, int64_t{0});
    const auto genericDecode
        = makeFlydslSdpaRdnaKernel("bf16", 0, 0, 16, 32, 1, 0, int64_t{128}, 1, 0, 0, int64_t{0});
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA, fixture.context(), generic, *bound));
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA_DECODE, fixture.context(), genericDecode, *bound));
    const auto specialized
        = makeFlydslSdpaRdnaKernel("bf16", 96, 0, 64, 32, 1, 0, int64_t{96}, 0, 1, 0, int64_t{96});
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA, fixture.context(), specialized, *bound));

    // The square graph at the same tier still runs (the control).
    SdpaGraphSpec square;
    square.headDim = 96;
    const GraphFixture squareFixture(buildFlydslSdpaRdnaGraph(square));
    EXPECT_TRUE(
        matchesKernel(FLYDSL_SDPA_RDNA, squareFixture.context(), generic, bindingsFor(square)));
    EXPECT_TRUE(matchesKernel(
        FLYDSL_SDPA_RDNA_DECODE, squareFixture.context(), genericDecode, bindingsFor(square)));
}

TEST(TestFlydslSdpaRdnaKernelMatch, APairTierServesHeadDimsThatDiffer)
{
    // A pair tier (kernel modification 32): a generic object whose V width is its own runtime
    // width, each a multiple of 8 up to the tier, serving only graphs whose two widths differ.
    const auto pair128 = makeFlydslSdpaRdnaKernel(
        "bf16", 0, 0, 128, 32, 1, 0, int64_t{128}, 0, 0, 0, int64_t{0}, 0, 1);
    const auto pair256 = makeFlydslSdpaRdnaKernel(
        "bf16", 0, 0, 64, 32, 2, 0, int64_t{256}, 0, 1, 0, int64_t{0}, 0, 1);
    const auto matches = [](int64_t headDim, int64_t headDimV, const KernelDefinition& kernel) {
        SdpaGraphSpec spec;
        spec.headDim = headDim;
        spec.valueHeadDim = headDimV;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto bound = matchesGraph(FLYDSL_SDPA_RDNA, fixture.context());
        return bound.has_value()
               && matchesKernel(FLYDSL_SDPA_RDNA, fixture.context(), kernel, *bound);
    };
    EXPECT_TRUE(matches(96, 64, pair128)) << "MiniCPM3";
    EXPECT_TRUE(matches(64, 128, pair128)) << "V wider than Q/K";
    EXPECT_TRUE(matches(8, 128, pair128));
    EXPECT_TRUE(matches(128, 8, pair128));
    EXPECT_TRUE(matches(200, 136, pair256));
    EXPECT_TRUE(matches(136, 256, pair256));
    EXPECT_FALSE(matches(96, 96, pair128)) << "equal widths keep the generic tiers";
    EXPECT_FALSE(matches(96, 60, pair128)) << "V not a multiple of 8";
    EXPECT_FALSE(matches(100, 64, pair128)) << "Q/K not a multiple of 8";
    EXPECT_FALSE(matches(96, 136, pair128)) << "V past the tier";
    EXPECT_FALSE(matches(136, 96, pair128)) << "Q/K past the tier";
    EXPECT_FALSE(matches(264, 128, pair256)) << "past 256, AOTriton's gfx11 cap";
    // With a bias: the pair tiers' bias objects, f32 or the query's
    // dtype, on gfx11; the plain pair tier declines it.
    for(const int64_t biasQ : {0, 1})
    {
        SdpaGraphSpec spec;
        spec.headDim = 96;
        spec.valueHeadDim = 64;
        spec.withBias = true;
        spec.biasDataType = biasQ != 0 ? spec.dataType : DataType::FLOAT;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto bound = matchesGraph(FLYDSL_SDPA_RDNA, fixture.context());
        ASSERT_TRUE(bound.has_value());
        const auto pairBias = makeFlydslSdpaRdnaKernel(
            "bf16", 0, 0, 128, 32, 1, 1, int64_t{128}, 0, 0, biasQ, int64_t{0}, 0, 1);
        EXPECT_TRUE(matchesKernel(FLYDSL_SDPA_RDNA, fixture.context(), pairBias, *bound))
            << "bias_q " << biasQ;
        EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA, fixture.context(), pair128, *bound))
            << "bias_q " << biasQ;
    }
    // The generic tiers serve no pair; a pair tier must be generic; v_mask is 0 or 1.
    const auto generic = makeFlydslSdpaRdnaKernel(
        "bf16", 0, 0, 128, 32, 1, 0, int64_t{128}, 0, 0, 0, int64_t{0}, 0, 0);
    EXPECT_FALSE(matches(96, 64, generic));
    EXPECT_FALSE(
        matches(128,
                64,
                makeFlydslSdpaRdnaKernel(
                    "bf16", 128, 0, 128, 32, 1, 0, int64_t{128}, 0, 0, 0, int64_t{128}, 0, 1)));
    // A specialized head_dim with a generic V width is no pair tier either.
    EXPECT_FALSE(
        matches(128,
                64,
                makeFlydslSdpaRdnaKernel(
                    "bf16", 128, 0, 128, 32, 1, 0, int64_t{128}, 0, 0, 0, int64_t{0}, 0, 1)));
    // v_mask is 0 or 1: any other value declines even the graph a generic tier serves.
    const auto vMaskTwo = makeFlydslSdpaRdnaKernel(
        "bf16", 0, 0, 128, 32, 1, 0, int64_t{128}, 0, 0, 0, int64_t{0}, 0, 2);
    EXPECT_FALSE(matches(96, 64, vMaskTwo));
    EXPECT_FALSE(matches(96, 96, vMaskTwo));
    EXPECT_TRUE(matches(96, 96, generic)) << "the control";
    // A pair with a bias or a sink runs on no RDNA object: the pair tiers are plain.
    SdpaGraphSpec biased;
    biased.headDim = 96;
    biased.valueHeadDim = 64;
    biased.withBias = true;
    const GraphFixture withBias(buildFlydslSdpaRdnaGraph(biased));
    const auto biasBound = matchesGraph(FLYDSL_SDPA_RDNA, withBias.context());
    ASSERT_TRUE(biasBound.has_value());
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA, withBias.context(), pair128, *biasBound));
    // The decode engine's objects carry no v_mask and serve no pair.
    const auto genericDecode
        = makeFlydslSdpaRdnaKernel("bf16", 0, 0, 16, 32, 1, 0, int64_t{128}, 1, 0, 0, int64_t{0});
    SdpaGraphSpec pairGraph;
    pairGraph.headDim = 96;
    pairGraph.valueHeadDim = 64;
    const GraphFixture pairFixture(buildFlydslSdpaRdnaGraph(pairGraph));
    EXPECT_FALSE(matchesKernel(
        FLYDSL_SDPA_RDNA_DECODE, pairFixture.context(), genericDecode, bindingsFor(pairGraph)));
}

TEST(TestFlydslSdpaRdnaKernelMatch, ADecodeObjectServesEveryRowCountItsGridHolds)
{
    const auto decode = makeFlydslSdpaRdnaKernel("bf16", 128, 1, 16, 32, 1, 0, 128, 1);
    const auto matches = [&decode](int64_t heads, int64_t kvHeads, int64_t seqLenQ) {
        SdpaGraphSpec spec;
        spec.headDim = 128;
        spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
        spec.heads = heads;
        spec.kvHeads = kvHeads;
        spec.seqLenQ = seqLenQ;
        spec.seqLenKv = 300;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        return matchesKernel(FLYDSL_SDPA_RDNA_DECODE, fixture.context(), decode, bindingsFor(spec));
    };

    EXPECT_TRUE(matches(32, 8, 1)) << "group of 4, one position";
    EXPECT_TRUE(matches(16, 1, 1)) << "MQA, group of 16";
    EXPECT_TRUE(matches(8, 2, 4)) << "group of 4, four positions";
    EXPECT_TRUE(matches(32, 1, 1)) << "MQA, group of 32: two row tiles";
    EXPECT_TRUE(matches(8, 2, 32)) << "group of 4, 32 positions: 128 rows";
    // Past a few tiles the prefill engine is usually faster, but which engine runs a graph
    // both serve is the heuristic's to say: this one declines only what it cannot compute.
    EXPECT_TRUE(matches(8, 2, 33)) << "132 rows";
    EXPECT_TRUE(matches(64, 1, 3)) << "MQA, group of 64, three positions: 192 rows";
    EXPECT_FALSE(matches(64, 1, 16384)) << "65536 row tiles: past the grid's second dimension";
}

TEST(TestFlydslSdpaRdnaKernelMatch, APrefillObjectDeclinesALaunchPastThirtyTwoBitWorkItems)
{
    // One head and one-row sequences: one workgroup per batch. A 64-row tile is four row groups
    // of one 32-lane wave, 128 threads, so x holds 2^25 - 1 workgroups before it passes 2^32
    // work-items.
    const auto prefill = makeFlydslSdpaRdnaKernel("bf16", 64, 0, 64);
    const auto batches = [](int64_t batch) {
        SdpaGraphSpec spec;
        spec.batch = batch;
        spec.heads = 1;
        spec.kvHeads = 1;
        spec.seqLenQ = 1;
        spec.seqLenKv = 1;
        return spec;
    };
    const auto matches = [&prefill](const SdpaGraphSpec& spec) {
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        return matchesKernel(FLYDSL_SDPA_RDNA, fixture.context(), prefill, bindingsFor(spec));
    };
    EXPECT_TRUE(matches(batches((int64_t{1} << 25) - 1)));
    EXPECT_FALSE(matches(batches(int64_t{1} << 25)));
}

TEST(TestFlydslSdpaRdnaKernelMatch, ADecodeObjectDeclinesAMainLaunchPastThirtyTwoBitWorkItems)
{
    // One head and one-row sequences make one split, so x is batch * dv_split workgroups of
    // four 32-lane waves, 128 threads: with two column tiles it holds 2^25 - 2 workgroups
    // before it passes 2^32 work-items.
    const auto decode = makeFlydslSdpaRdnaKernel("bf16", 64, 0, 16, 32, 2, 0, 64, 1);
    const auto batches = [](int64_t batch) {
        SdpaGraphSpec spec;
        spec.batch = batch;
        spec.heads = 1;
        spec.kvHeads = 1;
        spec.seqLenQ = 1;
        spec.seqLenKv = 1;
        return spec;
    };
    const auto matches = [&decode](const SdpaGraphSpec& spec) {
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        return matchesKernel(FLYDSL_SDPA_RDNA_DECODE, fixture.context(), decode, bindingsFor(spec));
    };
    EXPECT_TRUE(matches(batches((int64_t{1} << 24) - 1)));
    EXPECT_FALSE(matches(batches(int64_t{1} << 24)));
}

TEST(TestFlydslSdpaRdnaKernelMatch, ADecodeObjectDeclinesAMergeLaunchPastThirtyTwoBitWorkItems)
{
    // 16 query heads over one KV head and one-row sequences: one split, so the main grid is
    // the batch (128 threads, far inside 2^32 work-items) and the merge grid is batch * 16
    // workgroups of 64 threads, which holds 2^26 - 1 before it passes 2^32 work-items: a batch
    // of 2^22 declines and 2^22 - 1 is served.
    const auto decode = makeFlydslSdpaRdnaKernel("bf16", 16, 0, 16, 32, 1, 0, 16, 1);
    const auto matches = [&decode](int64_t batch) {
        SdpaGraphSpec spec;
        spec.batch = batch;
        spec.heads = 16;
        spec.kvHeads = 1;
        spec.seqLenQ = 1;
        spec.seqLenKv = 1;
        spec.headDim = 16;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto bound = matchesGraph(FLYDSL_SDPA_RDNA_DECODE, fixture.context());
        return bound.has_value()
               && matchesKernel(FLYDSL_SDPA_RDNA_DECODE, fixture.context(), decode, *bound);
    };
    EXPECT_TRUE(matches((int64_t{1} << 22) - 1));
    EXPECT_FALSE(matches(int64_t{1} << 22));
}

TEST(TestFlydslSdpaRdnaKernelMatch, AWideGenericDecodeTierServesMultiplesOfEightUpTo512)
{
    // Kernel modification 30: the generic decode tier up to 512, its columns split four
    // ways, serves every multiple of 8 past 256 at any query length; V as wide as Q/K. A bias
    // runs on the tier's bias objects, its columns split eight ways.
    const auto wide
        = makeFlydslSdpaRdnaKernel("bf16", 0, 1, 16, 32, 4, 0, int64_t{512}, 1, 0, 0, int64_t{0});
    const auto matches = [&wide](int64_t headDim, int64_t seqLenQ) {
        SdpaGraphSpec spec;
        spec.headDim = headDim;
        spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
        spec.heads = 8;
        spec.kvHeads = 2;
        spec.seqLenQ = seqLenQ;
        spec.seqLenKv = 600;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        return matchesKernel(FLYDSL_SDPA_RDNA_DECODE, fixture.context(), wide, bindingsFor(spec));
    };
    for(const int64_t headDim : {264, 320, 384, 448, 504, 512})
    {
        EXPECT_TRUE(matches(headDim, 1)) << headDim;
        EXPECT_TRUE(matches(headDim, 37)) << headDim << " at 37 query rows";
    }
    EXPECT_TRUE(matches(64, 1)) << "below 256 too, ranked under the narrower tiers";
    EXPECT_FALSE(matches(520, 1)) << "past the tier";
    EXPECT_FALSE(matches(260, 1)) << "not a multiple of 8";

    SdpaGraphSpec biased;
    biased.headDim = 384;
    biased.seqLenQ = 1;
    biased.withBias = true;
    const GraphFixture biasFixture(buildFlydslSdpaRdnaGraph(biased));
    EXPECT_FALSE(
        matchesKernel(FLYDSL_SDPA_RDNA_DECODE, biasFixture.context(), wide, bindingsFor(biased)))
        << "the plain object";
    for(const int64_t biasQ : {0, 1})
    {
        auto bias = biased;
        bias.biasDataType = biasQ != 0 ? bias.dataType : DataType::FLOAT;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(bias));
        const auto wideBias = makeFlydslSdpaRdnaKernel(
            "bf16", 0, 0, 16, 32, 8, 1, int64_t{512}, 1, 0, biasQ, int64_t{0});
        EXPECT_TRUE(
            matchesKernel(FLYDSL_SDPA_RDNA_DECODE, fixture.context(), wideBias, bindingsFor(bias)))
            << "bias_q " << biasQ;
        const auto otherDtype = makeFlydslSdpaRdnaKernel(
            "bf16", 0, 0, 16, 32, 8, 1, int64_t{512}, 1, 0, 1 - biasQ, int64_t{0});
        EXPECT_FALSE(matchesKernel(
            FLYDSL_SDPA_RDNA_DECODE, fixture.context(), otherDtype, bindingsFor(bias)))
            << "bias_q " << biasQ;
    }
    SdpaGraphSpec mla;
    mla.headDim = 384;
    mla.valueHeadDim = 256;
    mla.seqLenQ = 1;
    const GraphFixture mlaFixture(buildFlydslSdpaRdnaGraph(mla));
    EXPECT_FALSE(
        matchesKernel(FLYDSL_SDPA_RDNA_DECODE, mlaFixture.context(), wide, bindingsFor(mla)))
        << "V is the runtime head_dim";
}

TEST(TestFlydslSdpaRdnaKernelMatch, ADecodeObjectDeclinesWhatItsTileCannotHold)
{
    const auto decode = makeFlydslSdpaRdnaKernel("bf16", 128, 1, 16, 32, 1, 0, 128, 1);
    SdpaGraphSpec spec;
    spec.headDim = 128;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.valueHeads = 4;
    spec.seqLenQ = 1;
    spec.seqLenKv = 300;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    EXPECT_FALSE(
        matchesKernel(FLYDSL_SDPA_RDNA_DECODE, fixture.context(), decode, bindingsFor(spec)))
        << "a tile shares one KV head, so K and V must group alike";

    auto unnamed = decode;
    unnamed.metadata[FLYDSL_SDPA_RDNA_MERGE_SYMBOL_FIELD] = std::string();
    spec.valueHeads.reset();
    const GraphFixture plain(buildFlydslSdpaRdnaGraph(spec));
    EXPECT_FALSE(
        matchesKernel(FLYDSL_SDPA_RDNA_DECODE, plain.context(), unnamed, bindingsFor(spec)))
        << "a decode object must name its merge kernel";
}

TEST(TestFlydslSdpaRdnaKernelMatch, ADecodeObjectDeclinesAnOutputItsMergeCannotAddress)
{
    // The merge kernel stores O and the LSE at one 32-bit element offset over the whole
    // tensor: an O whose second batch starts past 2^31 elements is declined, one just
    // inside is served.
    const auto decode = makeFlydslSdpaRdnaKernel("bf16", 128, 1, 16, 32, 1, 0, 128, 1);
    SdpaGraphSpec spec;
    spec.headDim = 128;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 1;
    spec.seqLenKv = 300;
    spec.outputBatchStride = (int64_t{1} << 31) - 4096;
    {
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        EXPECT_TRUE(
            matchesKernel(FLYDSL_SDPA_RDNA_DECODE, fixture.context(), decode, bindingsFor(spec)))
            << "O's last element just inside int32";
    }
    spec.outputBatchStride = int64_t{1} << 31;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    EXPECT_FALSE(
        matchesKernel(FLYDSL_SDPA_RDNA_DECODE, fixture.context(), decode, bindingsFor(spec)))
        << "O's second batch past int32";
}

TEST(TestFlydslSdpaRdnaKernelMatch, ADecodeBiasObjectServesABiasItsOffsetsReach)
{
    const auto plain = makeFlydslSdpaRdnaKernel("bf16", 128, 1, 16, 32, 1, 0, 128, 1);
    const auto bias = makeFlydslSdpaRdnaKernel("bf16", 128, 1, 16, 32, 1, 1, 128, 1);
    SdpaGraphSpec spec;
    spec.headDim = 128;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 1;
    spec.seqLenKv = 300;
    spec.withBias = true;
    const GraphFixture biased(buildFlydslSdpaRdnaGraph(spec));
    EXPECT_TRUE(matchesKernel(FLYDSL_SDPA_RDNA_DECODE, biased.context(), bias, bindingsFor(spec)));
    EXPECT_FALSE(
        matchesKernel(FLYDSL_SDPA_RDNA_DECODE, biased.context(), plain, bindingsFor(spec)));

    // A bias object is built for one 16-row tile, so it declines an MQA group of 32.
    SdpaGraphSpec mqa = spec;
    mqa.heads = 32;
    mqa.kvHeads = 1;
    const GraphFixture wide(buildFlydslSdpaRdnaGraph(mqa));
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA_DECODE, wide.context(), bias, bindingsFor(mqa)));

    // One tile spans the four heads of a group; a head stride that puts the last of them
    // past the 32-bit offsets declines, though each (batch, head) slice alone fits.
    spec.biasDims = {1, spec.heads, 1, spec.seqLenKv};
    spec.biasStrides = {spec.heads * (int64_t{1} << 29), int64_t{1} << 29, spec.seqLenKv, 1};
    const GraphFixture farHeads(buildFlydslSdpaRdnaGraph(spec));
    EXPECT_FALSE(
        matchesKernel(FLYDSL_SDPA_RDNA_DECODE, farHeads.context(), bias, bindingsFor(spec)));
}

TEST(TestFlydslSdpaRdnaKernelMatch, PairsTheBiasVariantWithAGraphThatHasABias)
{
    SdpaGraphSpec biased;
    biased.withBias = true;
    const GraphFixture withBias(buildFlydslSdpaRdnaGraph(biased));
    const auto biasBound = bindingsFor(biased);
    const GraphFixture without(buildFlydslSdpaRdnaGraph());
    const auto plainBound = bindingsFor();

    const auto plain = makeFlydslSdpaRdnaKernel("bf16", 64, 0);
    const auto bias = makeFlydslSdpaRdnaKernel("bf16", 64, 0, 128, 32, 1, 1);
    const auto biasQ = makeFlydslSdpaRdnaKernel("bf16", 64, 0, 128, 32, 1, 1, 64, 0, 0, 1);
    EXPECT_TRUE(matchesKernel(FLYDSL_SDPA_RDNA, withBias.context(), bias, biasBound));
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA, withBias.context(), plain, biasBound));
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA, withBias.context(), biasQ, biasBound));
    EXPECT_TRUE(matchesKernel(FLYDSL_SDPA_RDNA, without.context(), plain, plainBound));
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA, without.context(), bias, plainBound));

    // A bias in the query's dtype pairs with the `bias_q` object instead.
    biased.biasDataType = biased.dataType;
    const GraphFixture withBiasQ(buildFlydslSdpaRdnaGraph(biased));
    const auto biasQBound = bindingsFor(biased);
    EXPECT_TRUE(matchesKernel(FLYDSL_SDPA_RDNA, withBiasQ.context(), biasQ, biasQBound));
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA, withBiasQ.context(), bias, biasQBound));
}

TEST(TestFlydslSdpaRdnaKernelMatch, PairsAGenericTiersBiasVariantWithAGraphThatHasABias)
{
    // head_dim 80 has no specialized object: the generic tier up to 96 serves it, and a bias
    // runs on that tier's bias object in the bias's dtype, as at a specialized head_dim.
    SdpaGraphSpec biased;
    biased.headDim = 80;
    biased.withBias = true;
    const GraphFixture withBias(buildFlydslSdpaRdnaGraph(biased));
    const auto biasBound = bindingsFor(biased);
    SdpaGraphSpec plainSpec;
    plainSpec.headDim = 80;
    const GraphFixture without(buildFlydslSdpaRdnaGraph(plainSpec));
    const auto plainBound = bindingsFor(plainSpec);

    const auto plain = makeFlydslSdpaRdnaKernel("bf16", 0, 0, 128, 32, 1, 0, int64_t{96});
    const auto bias = makeFlydslSdpaRdnaKernel("bf16", 0, 0, 128, 32, 1, 1, int64_t{96});
    const auto biasQ = makeFlydslSdpaRdnaKernel("bf16", 0, 0, 128, 32, 1, 1, int64_t{96}, 0, 0, 1);
    EXPECT_TRUE(matchesKernel(FLYDSL_SDPA_RDNA, withBias.context(), bias, biasBound));
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA, withBias.context(), plain, biasBound));
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA, withBias.context(), biasQ, biasBound));
    EXPECT_TRUE(matchesKernel(FLYDSL_SDPA_RDNA, without.context(), plain, plainBound));
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA, without.context(), bias, plainBound));
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA, without.context(), biasQ, plainBound));

    biased.biasDataType = biased.dataType;
    const GraphFixture withBiasQ(buildFlydslSdpaRdnaGraph(biased));
    const auto biasQBound = bindingsFor(biased);
    EXPECT_TRUE(matchesKernel(FLYDSL_SDPA_RDNA, withBiasQ.context(), biasQ, biasQBound));
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA, withBiasQ.context(), bias, biasQBound));

    // The tier's head-dim range holds with a bias as without: past its largest declines.
    biased.headDim = 104;
    const GraphFixture wider(buildFlydslSdpaRdnaGraph(biased));
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA, wider.context(), biasQ, bindingsFor(biased)));
}

TEST(TestFlydslSdpaRdnaKernelMatch, AGenericDecodeBiasObjectServesOneTileAtAnyHeadItCovers)
{
    const auto plain = makeFlydslSdpaRdnaKernel("bf16", 0, 1, 16, 32, 1, 0, int64_t{96}, 1);
    const auto bias = makeFlydslSdpaRdnaKernel("bf16", 0, 1, 16, 32, 1, 1, int64_t{96}, 1);
    SdpaGraphSpec spec;
    spec.headDim = 80;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 1;
    spec.seqLenKv = 300;
    spec.withBias = true;
    const GraphFixture biased(buildFlydslSdpaRdnaGraph(spec));
    EXPECT_TRUE(matchesKernel(FLYDSL_SDPA_RDNA_DECODE, biased.context(), bias, bindingsFor(spec)));
    EXPECT_FALSE(
        matchesKernel(FLYDSL_SDPA_RDNA_DECODE, biased.context(), plain, bindingsFor(spec)));

    // One 16-row tile, as every decode bias object: an MQA group of 32 declines.
    SdpaGraphSpec mqa = spec;
    mqa.heads = 32;
    mqa.kvHeads = 1;
    const GraphFixture wide(buildFlydslSdpaRdnaGraph(mqa));
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA_DECODE, wide.context(), bias, bindingsFor(mqa)));

    SdpaGraphSpec plainSpec = spec;
    plainSpec.withBias = false;
    const GraphFixture without(buildFlydslSdpaRdnaGraph(plainSpec));
    EXPECT_FALSE(
        matchesKernel(FLYDSL_SDPA_RDNA_DECODE, without.context(), bias, bindingsFor(plainSpec)));
    EXPECT_TRUE(
        matchesKernel(FLYDSL_SDPA_RDNA_DECODE, without.context(), plain, bindingsFor(plainSpec)));
}

TEST(TestFlydslSdpaRdnaKernelMatch, PairsTheSinkVariantWithAGraphThatHasASink)
{
    SdpaGraphSpec sunk;
    sunk.withSink = true;
    const GraphFixture withSink(buildFlydslSdpaRdnaGraph(sunk));
    const auto sinkBound = bindingsFor(sunk);
    const GraphFixture without(buildFlydslSdpaRdnaGraph());
    const auto plainBound = bindingsFor();

    const auto plain = makeFlydslSdpaRdnaKernel("bf16", 64, 0);
    const auto sink
        = makeFlydslSdpaRdnaKernel("bf16", 64, 0, 128, 32, 1, 0, 64, 0, 0, 0, std::nullopt, 1);
    EXPECT_TRUE(matchesKernel(FLYDSL_SDPA_RDNA, withSink.context(), sink, sinkBound));
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA, withSink.context(), plain, sinkBound));
    EXPECT_TRUE(matchesKernel(FLYDSL_SDPA_RDNA, without.context(), plain, plainBound));
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA, without.context(), sink, plainBound));
}

TEST(TestFlydslSdpaRdnaKernelMatch, ServesAFloatSinkOnTheSinkObjects)
{
    // A FLOAT sink (kernel modifications 31 and 11) binds its head stride in f32 elements and
    // runs on the sink objects, prefill and decode. The kernels take the FLOAT dtype in bit 32
    // of the stride argument; a launch without a sink passes the stride alone.
    SdpaGraphSpec sunk;
    sunk.withSink = true;
    sunk.sinkHeadStride = 3;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(sunk));
    const auto bound = bindingsFor(sunk);
    EXPECT_EQ(boundInt(bound, FLYDSL_SDPA_RDNA_SINK_STRIDE_TOKEN), 3);
    const auto sink
        = makeFlydslSdpaRdnaKernel("bf16", 64, 0, 128, 32, 1, 0, 64, 0, 0, 0, std::nullopt, 1);
    EXPECT_TRUE(matchesKernel(FLYDSL_SDPA_RDNA, fixture.context(), sink, bound));
    EXPECT_FALSE(matchesKernel(
        FLYDSL_SDPA_RDNA, fixture.context(), makeFlydslSdpaRdnaKernel("bf16", 64, 0), bound));

    EXPECT_EQ(flydsl_sdpa::rdnaSinkStrideArgument(3, true), (int64_t{1} << 32) | 3);
    EXPECT_EQ(flydsl_sdpa::rdnaSinkStrideArgument(0, true), int64_t{1} << 32);
    EXPECT_EQ(flydsl_sdpa::rdnaSinkStrideArgument(0, false), 0);
    EXPECT_TRUE(flydsl_sdpa_rdna::flydslSdpaRdnaBinding(bound).sinkFloat);
}

TEST(TestFlydslSdpaRdnaKernelMatch, ServesASixteenBitSinkInTheQueryDtypeWithTheFloatBitClear)
{
    // A sink in the query's dtype binds its head stride in 16-bit elements and runs on the
    // same sink objects; the kernels read it in the query's dtype when bit 32 of the stride
    // argument is clear.
    SdpaGraphSpec sunk;
    sunk.withSink = true;
    sunk.sinkDataType = sunk.dataType;
    sunk.sinkHeadStride = 3;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(sunk));
    const auto bound = bindingsFor(sunk);
    EXPECT_EQ(boundInt(bound, FLYDSL_SDPA_RDNA_SINK_STRIDE_TOKEN), 3);
    const auto binding = flydsl_sdpa_rdna::flydslSdpaRdnaBinding(bound);
    EXPECT_FALSE(binding.sinkFloat);
    EXPECT_EQ(flydsl_sdpa::rdnaSinkStrideArgument(binding.sinkStride, binding.sinkFloat), 3);
    const auto sink
        = makeFlydslSdpaRdnaKernel("bf16", 64, 0, 128, 32, 1, 0, 64, 0, 0, 0, std::nullopt, 1);
    EXPECT_TRUE(matchesKernel(FLYDSL_SDPA_RDNA, fixture.context(), sink, bound));
    EXPECT_FALSE(matchesKernel(
        FLYDSL_SDPA_RDNA, fixture.context(), makeFlydslSdpaRdnaKernel("bf16", 64, 0), bound));
}

TEST(TestFlydslSdpaRdnaGraphMatch, ServesASixteenBitSinkOnlyInTheQueryDtype)
{
    // A BFLOAT16 or HALF sink equal to the query's dtype is served wherever a FLOAT sink is on
    // the RDNA prefill, decode and aiw engines; the 16-bit dtype the query is not declines.
    for(const auto query : {DataType::HALF, DataType::BFLOAT16})
    {
        for(const auto sinkType : {DataType::HALF, DataType::BFLOAT16})
        {
            SdpaGraphSpec sunk;
            sunk.dataType = query;
            sunk.withSink = true;
            sunk.sinkDataType = sinkType;
            auto floatSunk = sunk;
            floatSunk.sinkDataType = DataType::FLOAT;
            const GraphFixture fixture(buildFlydslSdpaRdnaGraph(sunk));
            const GraphFixture floatFixture(buildFlydslSdpaRdnaGraph(floatSunk));
            for(const auto* engine :
                {&FLYDSL_SDPA_RDNA, &FLYDSL_SDPA_RDNA_DECODE, &FLYDSL_SDPA_AIW})
            {
                const bool matched = matchesGraph(*engine, fixture.context()).has_value();
                const bool floatMatched = matchesGraph(*engine, floatFixture.context()).has_value();
                if(sinkType != query)
                {
                    EXPECT_FALSE(matched)
                        << engine->engineName << " query " << EnumNameDataType(query) << " sink "
                        << EnumNameDataType(sinkType);
                }
                else
                {
                    EXPECT_EQ(matched, floatMatched)
                        << engine->engineName << " query " << EnumNameDataType(query);
                    if(engine == &FLYDSL_SDPA_RDNA)
                    {
                        EXPECT_TRUE(matched) << "query " << EnumNameDataType(query);
                    }
                }
            }
        }
    }
}

TEST(TestFlydslSdpaRdnaGraphMatch, BoundsASixteenBitSinksHeadOffsetsAsOneHalfPerElement)
{
    // The kernels read h * stride 16-bit halves in 32 bits: a 16-bit sink is one half an element,
    // so over 64 heads 2^25 per head stays inside int32 and 2^26 does not.
    SdpaGraphSpec sunk;
    sunk.withSink = true;
    sunk.sinkDataType = sunk.dataType;
    sunk.heads = 64;
    sunk.kvHeads = 8;
    sunk.sinkHeadStride = int64_t{1} << 25;
    const GraphFixture inside(buildFlydslSdpaRdnaGraph(sunk));
    EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_RDNA, inside.context()).has_value());
    sunk.sinkHeadStride = int64_t{1} << 26;
    const GraphFixture past(buildFlydslSdpaRdnaGraph(sunk));
    EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_RDNA, past.context()).has_value());
}

TEST(TestFlydslSdpaRdnaKernelMatch, PairsABiasWithASinkWithTheObjectBuiltForBoth)
{
    // A bias and a sink together run on the objects built with both, prefill and decode;
    // an object with only one of them declines the graph.
    SdpaGraphSpec both;
    both.withBias = true;
    both.withSink = true;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(both));
    const auto bound = bindingsFor(both);
    const auto biasAndSink
        = makeFlydslSdpaRdnaKernel("bf16", 64, 0, 128, 32, 1, 1, 64, 0, 0, 0, std::nullopt, 1);
    const auto sinkOnly
        = makeFlydslSdpaRdnaKernel("bf16", 64, 0, 128, 32, 1, 0, 64, 0, 0, 0, std::nullopt, 1);
    const auto biasOnly = makeFlydslSdpaRdnaKernel("bf16", 64, 0, 128, 32, 1, 1);
    EXPECT_TRUE(matchesKernel(FLYDSL_SDPA_RDNA, fixture.context(), biasAndSink, bound));
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA, fixture.context(), sinkOnly, bound));
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA, fixture.context(), biasOnly, bound));

    auto decode = both;
    decode.seqLenQ = 1;
    const GraphFixture decodeFixture(buildFlydslSdpaRdnaGraph(decode));
    const auto decodeBound = bindingsFor(decode);
    const auto decodeBoth
        = makeFlydslSdpaRdnaKernel("bf16", 64, 0, 16, 32, 1, 1, 64, 1, 0, 0, std::nullopt, 1);
    const auto decodeSinkOnly
        = makeFlydslSdpaRdnaKernel("bf16", 64, 0, 16, 32, 1, 0, 64, 1, 0, 0, std::nullopt, 1);
    EXPECT_TRUE(
        matchesKernel(FLYDSL_SDPA_RDNA_DECODE, decodeFixture.context(), decodeBoth, decodeBound));
    EXPECT_FALSE(matchesKernel(
        FLYDSL_SDPA_RDNA_DECODE, decodeFixture.context(), decodeSinkOnly, decodeBound));
}

TEST(TestFlydslSdpaRdnaKernelMatch, DeclinesARecordMissingAFieldRatherThanThrowing)
{
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph());
    const auto bound = bindingsFor();

    auto kernel = makeFlydslSdpaRdnaKernel("bf16", 64, 0);
    kernel.metadata.erase(FLYDSL_SDPA_RDNA_BLOCK_M_FIELD);
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA, fixture.context(), kernel, bound));

    kernel = makeFlydslSdpaRdnaKernel("bf16", 64, 0);
    kernel.metadata[FLYDSL_SDPA_RDNA_HEAD_DIM_FIELD] = std::string("64");
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA, fixture.context(), kernel, bound));

    kernel = makeFlydslSdpaRdnaKernel("bf16", 64, 0);
    kernel.metadata.erase(FLYDSL_SDPA_RDNA_DV_SPLIT_FIELD);
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA, fixture.context(), kernel, bound));

    kernel = makeFlydslSdpaRdnaKernel("bf16", 64, 0);
    kernel.metadata.erase(FLYDSL_SDPA_RDNA_HAS_BIAS_FIELD);
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA, fixture.context(), kernel, bound));

    kernel = makeFlydslSdpaRdnaKernel("bf16", 64, 0);
    kernel.metadata.erase(FLYDSL_SDPA_RDNA_HEAD_DIM_MAX_FIELD);
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA, fixture.context(), kernel, bound));

    kernel = makeFlydslSdpaRdnaKernel("bf16", 64, 0);
    kernel.metadata.erase(FLYDSL_SDPA_RDNA_HAS_SINK_FIELD);
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA, fixture.context(), kernel, bound));
}

TEST(TestFlydslSdpaRdnaKernelMatch, ScoresByDescriptorPriority)
{
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph());
    auto kernel = makeFlydslSdpaRdnaKernel("bf16", 64, 0);
    kernel.priority = 37;
    EXPECT_EQ(scoreKernel(FLYDSL_SDPA_RDNA, fixture.context(), kernel), 37.0);
}

// ---------------------------------------------------------------------------
// dispatch: the seams that need no device
// ---------------------------------------------------------------------------

TEST(TestFlydslSdpaRdnaDispatch, ResolvesFromTheDispatchRegistry)
{
    EXPECT_NO_THROW(static_cast<void>(dispatchHandler(FLYDSL_SDPA_RDNA)));
}

TEST(TestFlydslSdpaRdnaDispatch, NeedsNoWorkspace)
{
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph());
    EXPECT_EQ(dispatchHandler(FLYDSL_SDPA_RDNA)
                  .workspaceBytes(
                      fixture.context(), bindingsFor(), makeFlydslSdpaRdnaKernel("bf16", 64, 0)),
              0U);
}

TEST(TestFlydslSdpaRdnaDispatch, RefusesToPrepareWithoutTheMatcherSBindings)
{
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph());
    EXPECT_THROW(
        dispatchHandler(FLYDSL_SDPA_RDNA)
            .prepare(fixture.context(), BoundTokens{}, makeFlydslSdpaRdnaKernel("bf16", 64, 0)),
        hipdnn_plugin_sdk::HipdnnPluginException);
}

// The decode kernel's engine: the same seams, through its own symbols.
TEST(TestFlydslSdpaRdnaDecodeDispatch, ResolvesFromTheDispatchRegistry)
{
    EXPECT_NO_THROW(static_cast<void>(dispatchHandler(FLYDSL_SDPA_RDNA_DECODE)));
}

TEST(TestFlydslSdpaRdnaDecodeDispatch, SharesThePrefillEnginesGraphMatch)
{
    SdpaGraphSpec spec;
    spec.seqLenQ = 1;
    spec.seqLenKv = 300;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    const auto prefill = matchesGraph(FLYDSL_SDPA_RDNA, fixture.context());
    const auto decode = matchesGraph(FLYDSL_SDPA_RDNA_DECODE, fixture.context());
    ASSERT_TRUE(prefill.has_value());
    ASSERT_TRUE(decode.has_value());
    EXPECT_TRUE(*prefill == *decode) << "the two engines bind a graph alike";
}

TEST(TestFlydslSdpaRdnaDecodeDispatch, ScoresByDescriptorPriority)
{
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph());
    auto kernel = makeFlydslSdpaRdnaKernel("bf16", 128, 1, 16, 32, 1, 0, 128, 1);
    kernel.priority = 41;
    EXPECT_EQ(scoreKernel(FLYDSL_SDPA_RDNA_DECODE, fixture.context(), kernel), 41.0);
}

TEST(TestFlydslSdpaRdnaDecodeDispatch, RefusesToPrepareWithoutTheMatcherSBindings)
{
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph());
    EXPECT_THROW(dispatchHandler(FLYDSL_SDPA_RDNA_DECODE)
                     .prepare(fixture.context(),
                              BoundTokens{},
                              makeFlydslSdpaRdnaKernel("bf16", 128, 1, 16, 32, 1, 0, 128, 1)),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestFlydslSdpaRdnaDecodeDispatch, SizesTheSplitWorkspaceForEachPartialAndItsMaxAndSum)
{
    // The launch lays the split workspace out as the f32 partial O, Dv per (batch, query
    // head, query position, split), then each split row's max and sum: B * H * Sq * splits *
    // (Dv + 2) f32s, and the caller allocates what workspaceBytes reports. The split count is
    // the engine's own choice, so the size must be a whole number of splits of that row,
    // between 2 and 64. One stat short per row is not: Dv + 1 and Dv + 2 are coprime and
    // Dv + 2 > 64.
    struct Shape
    {
        int64_t batch;
        int64_t heads;
        int64_t kvHeads;
        int64_t seqLenQ;
        int64_t seqLenKv;
        int64_t headDim;
        int computeUnits;
    };
    for(const auto& shape : {Shape{1, 8, 2, 1, 4096, 128, 0},
                             Shape{2, 16, 2, 2, 20000, 64, 0},
                             Shape{1, 1, 1, 1, 2049, 128, 40},
                             Shape{3, 4, 4, 3, 70000, 64, 60}})
    {
        SCOPED_TRACE("B " + std::to_string(shape.batch) + ", H " + std::to_string(shape.heads)
                     + ", Sq " + std::to_string(shape.seqLenQ) + ", Skv "
                     + std::to_string(shape.seqLenKv) + ", D " + std::to_string(shape.headDim));
        SdpaGraphSpec spec;
        spec.batch = shape.batch;
        spec.heads = shape.heads;
        spec.kvHeads = shape.kvHeads;
        spec.seqLenQ = shape.seqLenQ;
        spec.seqLenKv = shape.seqLenKv;
        spec.headDim = shape.headDim;
        auto properties = testDeviceProperties();
        properties.multiProcessorCount = shape.computeUnits;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec), properties);
        const auto bound = matchesGraph(FLYDSL_SDPA_RDNA_DECODE, fixture.context());
        ASSERT_TRUE(bound.has_value());
        const auto kernel
            = makeFlydslSdpaRdnaKernel("bf16", shape.headDim, 0, 16, 32, 1, 0, shape.headDim, 1);
        ASSERT_TRUE(matchesKernel(FLYDSL_SDPA_RDNA_DECODE, fixture.context(), kernel, *bound));
        const auto bytes = dispatchHandler(FLYDSL_SDPA_RDNA_DECODE)
                               .workspaceBytes(fixture.context(), *bound, kernel);
        const auto perSplit
            = static_cast<size_t>(shape.batch * shape.heads * shape.seqLenQ * (shape.headDim + 2))
              * sizeof(float);
        EXPECT_EQ(bytes % perSplit, 0U) << bytes << " bytes";
        EXPECT_GE(bytes / perSplit, 2U) << bytes << " bytes";
        EXPECT_LE(bytes / perSplit, 64U) << bytes << " bytes";
    }
}

// ---------------------------------------------------------------------------
// dispatch on device: a real launch out of the staged archive
// ---------------------------------------------------------------------------

// packedArchDeviceProperties() and reportUnstaged() come from FlydslNormDeviceTestSupport.hpp:
// a case on a device this build ships the engine's objects for fails when it finds none
// staged, rather than skipping.

/// The shipped-arch list (HIPKERNELPROVIDER_FLYDSL_ARCHS_<op>) each engine's objects are
/// built for, by the op name the build gives it.
const char* shippedOpFor(const PackSymbols& engine)
{
    if(&engine == &FLYDSL_SDPA_AIW)
    {
        return "sdpa_aiw";
    }
    return &engine == &FLYDSL_SDPA_RDNA_DECODE ? "sdpa_rdna_decode" : "sdpa_rdna";
}

/// The staged candidate for (@p dtype, @p headDim, @p causal, @p hasBias), if this build
/// packed one: the object built for that head_dim, else the narrowest generic one serving it.
std::optional<KernelDefinition> findStagedKernel(const std::string& dtype,
                                                 int64_t headDim,
                                                 int64_t causal,
                                                 int64_t hasBias,
                                                 int64_t decode = 0,
                                                 int64_t biasQ = 0,
                                                 std::optional<int64_t> headDimV = std::nullopt,
                                                 int64_t hasSink = 0,
                                                 int64_t hasDropout = 0)
{
    // A build for CDNA targets only stages no RDNA set at all.
    const auto* staged = findLoadedSet(engineFor(decode != 0).engineName);
    if(staged == nullptr)
    {
        return std::nullopt;
    }
    const auto& set = *staged;
    // A build for several arches loads every arch's shard: pass over another device's.
    const auto device = packedArchDeviceProperties().gcnArchName;
    std::optional<KernelDefinition> best;
    int64_t bestMax = 0;
    for(const auto& pack : set.packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            const auto& arches = kernel.arch.empty() ? pack.arch : kernel.arch;
            if(!device.empty() && !arches.empty()
               && std::find(arches.begin(), arches.end(), device) == arches.end())
            {
                continue;
            }
            const auto* name
                = tryGetMetadataField<std::string>(kernel.metadata, FLYDSL_SDPA_RDNA_DTYPE_FIELD);
            const auto* dim
                = tryGetMetadataField<int64_t>(kernel.metadata, FLYDSL_SDPA_RDNA_HEAD_DIM_FIELD);
            const auto* isCausal
                = tryGetMetadataField<int64_t>(kernel.metadata, FLYDSL_SDPA_RDNA_CAUSAL_FIELD);
            const auto* bias
                = tryGetMetadataField<int64_t>(kernel.metadata, FLYDSL_SDPA_RDNA_HAS_BIAS_FIELD);
            const auto* dimMax = tryGetMetadataField<int64_t>(kernel.metadata,
                                                              FLYDSL_SDPA_RDNA_HEAD_DIM_MAX_FIELD);
            const auto* inQueryType
                = tryGetMetadataField<int64_t>(kernel.metadata, FLYDSL_SDPA_RDNA_BIAS_Q_FIELD);
            const auto* dimV
                = tryGetMetadataField<int64_t>(kernel.metadata, FLYDSL_SDPA_RDNA_HEAD_DIM_V_FIELD);
            const auto* sink
                = tryGetMetadataField<int64_t>(kernel.metadata, FLYDSL_SDPA_RDNA_HAS_SINK_FIELD);
            if(sink == nullptr || *sink != hasSink)
            {
                continue;
            }
            // Absent is a plain object: no decode object drops.
            const auto* dropout
                = tryGetMetadataField<int64_t>(kernel.metadata, FLYDSL_SDPA_AIW_HAS_DROPOUT_FIELD);
            if((dropout == nullptr ? 0 : *dropout) != hasDropout)
            {
                continue;
            }
            // A pair tier (kernel modification 32) serves only V head dims apart from Q/K's.
            const auto* pairTier
                = tryGetMetadataField<int64_t>(kernel.metadata, FLYDSL_SDPA_RDNA_V_MASK_FIELD);
            const bool vMask = pairTier != nullptr && *pairTier == 1;
            const int64_t widthV = headDimV.value_or(headDim);
            if(name == nullptr || dim == nullptr || isCausal == nullptr || bias == nullptr
               || dimMax == nullptr || inQueryType == nullptr || dimV == nullptr || *name != dtype
               || *isCausal != causal || *bias != hasBias || *inQueryType != biasQ)
            {
                continue;
            }
            // A generic object's V is its runtime head_dim, any other's its baked head_dim_v.
            const int64_t servedV = *dimV == 0 ? headDim : *dimV;
            if(vMask ? widthV == headDim || widthV % 8 != 0 || widthV > *dimMax : servedV != widthV)
            {
                continue;
            }
            const bool exact = *dim == headDim;
            const bool generic = *dim == 0 && headDim % 8 == 0 && headDim <= *dimMax;
            if(!exact && !generic)
            {
                continue;
            }
            KernelDefinition definition{kernel.id,
                                        pack.id,
                                        pack.dispatchId,
                                        kernel.source,
                                        kernel.metadata,
                                        kernel.priority,
                                        kernel.arch.empty() ? pack.arch : kernel.arch,
                                        kernel.originDirectory,
                                        kernel.name,
                                        kernel.treeRoot,
                                        kernel.sources,
                                        nullptr,
                                        nullptr};
            if(exact)
            {
                return definition;
            }
            if(!best.has_value() || *dimMax < bestMax)
            {
                best = definition;
                bestMax = *dimMax;
            }
        }
    }
    return best;
}

/// One operand's host values and device copy, laid out per the graph spec's strides.
template <typename T>
class DeviceTensor
{
public:
    /// @p fullMantissa adds 16 random low bits below each k/32 value (under 2^-6), so the
    /// operands hold values no 16-bit dtype does: an f32 object that narrowed an operand or P
    /// to 16 bits misses the f32 budget by orders of magnitude.
    /// @p endGuarded allocates it where the next page is unmapped (EndGuardedAllocation).
    DeviceTensor(const std::vector<int64_t>& dims,
                 const std::vector<int64_t>& strides,
                 uint32_t seed,
                 bool fill,
                 bool fullMantissa = false,
                 bool endGuarded = false)
        : _dims(dims)
        , _strides(strides)
    {
        int64_t span = 1;
        for(size_t axis = 0; axis < dims.size(); ++axis)
        {
            span += (dims[axis] - 1) * strides[axis];
        }
        _host.assign(static_cast<size_t>(span), T(0.0F));

        if(fill)
        {
            // k/32 for |k| <= 32: exact in both bf16 and f16, so the reference reads the
            // same values the device does and input rounding stays out of the budget.
            uint32_t state = seed;
            for(auto& value : _host)
            {
                state = state * 1664525U + 1013904223U;
                const auto k = static_cast<int32_t>((state >> 16) % 65U) - 32;
                const float low
                    = fullMantissa ? std::ldexp(static_cast<float>(state & 0xFFFFU), -22) : 0.0F;
                value = T(static_cast<float>(k) / 32.0F + low);
            }
        }

        if(endGuarded)
        {
            _guard = std::make_unique<EndGuardedAllocation>(bytes());
            _device = _guard->get();
        }
        else
        {
            EXPECT_EQ(hipSuccess, hipMalloc(&_device, bytes()));
        }
        EXPECT_EQ(hipSuccess, hipMemcpy(_device, _host.data(), bytes(), hipMemcpyHostToDevice));
    }

    ~DeviceTensor()
    {
        if(_guard == nullptr)
        {
            static_cast<void>(hipFree(_device));
        }
    }

    DeviceTensor(const DeviceTensor&) = delete;
    DeviceTensor& operator=(const DeviceTensor&) = delete;

    void* device() const
    {
        return _device;
    }

    /// Element (b, h, s, d) as the reference reads it.
    double at(int64_t b, int64_t h, int64_t s, int64_t d) const
    {
        const auto index = b * _strides[0] + h * _strides[1] + s * _strides[2] + d * _strides[3];
        return static_cast<double>(static_cast<float>(_host[static_cast<size_t>(index)]));
    }

    /// Sets element (b, h, s, d) on the host; upload() copies it to the device.
    void set(int64_t b, int64_t h, int64_t s, int64_t d, T value)
    {
        const auto index = b * _strides[0] + h * _strides[1] + s * _strides[2] + d * _strides[3];
        _host[static_cast<size_t>(index)] = value;
    }

    /// Sets every element, so an element the kernel never writes reads back as @p value.
    void fillWith(T value)
    {
        std::fill(_host.begin(), _host.end(), value);
        upload();
    }

    /// Sets every element to the next value @p next gives, in storage order.
    void fillFrom(const std::function<float()>& next)
    {
        for(auto& value : _host)
        {
            value = T(next());
        }
        upload();
    }

    void upload()
    {
        EXPECT_EQ(hipSuccess, hipMemcpy(_device, _host.data(), bytes(), hipMemcpyHostToDevice));
    }

    /// Every byte of the device copy set to @p byte; the host copy is unchanged.
    void fillDeviceBytes(unsigned char byte)
    {
        EXPECT_EQ(hipSuccess, hipMemset(_device, byte, bytes()));
    }

    /// Copies the device contents back over the host values.
    void readBack()
    {
        EXPECT_EQ(hipSuccess, hipMemcpy(_host.data(), _device, bytes(), hipMemcpyDeviceToHost));
    }

    /// Sets every element no (b, h, s, d) addresses -- a row pitch's gap past the head dim --
    /// to @p value on the host and the device.
    void fillGaps(T value)
    {
        const auto used = addressed();
        for(size_t index = 0; index < _host.size(); ++index)
        {
            if(!used[index])
            {
                _host[index] = value;
            }
        }
        upload();
    }

    /// The gap elements (fillGaps()) that do not read as NaN on the host.
    size_t gapsNotNan() const
    {
        const auto used = addressed();
        size_t count = 0;
        for(size_t index = 0; index < _host.size(); ++index)
        {
            count += !used[index] && !std::isnan(static_cast<float>(_host[index])) ? 1 : 0;
        }
        return count;
    }

private:
    size_t bytes() const
    {
        return _host.size() * sizeof(T);
    }

    /// Which host elements some (b, h, s, d) addresses.
    std::vector<bool> addressed() const
    {
        std::vector<bool> used(_host.size(), false);
        for(int64_t b = 0; b < _dims[0]; ++b)
        {
            for(int64_t h = 0; h < _dims[1]; ++h)
            {
                for(int64_t s = 0; s < _dims[2]; ++s)
                {
                    for(int64_t d = 0; d < _dims[3]; ++d)
                    {
                        used[static_cast<size_t>(b * _strides[0] + h * _strides[1] + s * _strides[2]
                                                 + d * _strides[3])]
                            = true;
                    }
                }
            }
        }
        return used;
    }

    std::vector<int64_t> _dims;
    std::vector<int64_t> _strides;
    std::vector<T> _host;
    void* _device = nullptr;
    std::unique_ptr<EndGuardedAllocation> _guard;
};

/// A constant, N(0, 1) draws or U[0, 1) draws in Q, K and V when @p spec asks for one (separate
/// tensors only).
template <typename T>
void fillInputValues(const SdpaGraphSpec& spec,
                     std::optional<DeviceTensor<T>>& q,
                     std::optional<DeviceTensor<T>>& k,
                     std::optional<DeviceTensor<T>>& v)
{
    if(!spec.inputValue.has_value() && !spec.normalInputs && !spec.uniformInputs)
    {
        return;
    }
    ASSERT_FALSE(spec.packedQkv);
    q->fillFrom(sdpaInputValueSource(spec, 1U));
    k->fillFrom(sdpaInputValueSource(spec, 2U));
    v->fillFrom(sdpaInputValueSource(spec, 3U));
}

/// With @p spec's nanGaps, NaN in every gap Q's, K's and V's row pitches leave past the head dim
/// (separate tensors only).
template <typename T>
void fillNanGaps(const SdpaGraphSpec& spec,
                 std::optional<DeviceTensor<T>>& q,
                 std::optional<DeviceTensor<T>>& k,
                 std::optional<DeviceTensor<T>>& v)
{
    if(!spec.nanGaps)
    {
        return;
    }
    ASSERT_TRUE(q.has_value() && k.has_value() && v.has_value())
        << "nanGaps needs separate Q, K, V";
    const T nan(std::numeric_limits<float>::quiet_NaN());
    q->fillGaps(nan);
    k->fillGaps(nan);
    v->fillGaps(nan);
}

/// With @p spec's unseenValue, that value at every V key no row of its batch sees
/// (sdpaSomeRowSeesKey), every head and column, uploaded (separate tensors only; SEM-027).
template <typename T>
void fillUnseenValues(const SdpaGraphSpec& spec,
                      std::optional<DeviceTensor<T>>& v,
                      int64_t valueHeads,
                      int64_t dv)
{
    if(!spec.unseenValue.has_value())
    {
        return;
    }
    ASSERT_TRUE(v.has_value()) << "unseenValue needs a separate V";
    const T unseen(*spec.unseenValue);
    for(int64_t b = 0; b < spec.batch; ++b)
    {
        for(int64_t j = 0; j < spec.seqLenKv; ++j)
        {
            if(sdpaSomeRowSeesKey(spec, b, j))
            {
                continue;
            }
            for(int64_t h = 0; h < valueHeads; ++h)
            {
                for(int64_t e = 0; e < dv; ++e)
                {
                    v->set(b, h, j, e, unseen);
                }
            }
        }
    }
    v->upload();
}

/// With @p spec's nanGaps, O's gaps still hold the NaN fill: nothing is stored past O's head dim.
template <typename T>
void expectGapsUnwritten(const SdpaGraphSpec& spec, const DeviceTensor<T>& o)
{
    if(spec.nanGaps)
    {
        EXPECT_EQ(o.gapsNotNan(), 0U) << "O was written past its head dim";
    }
}

/// The staged object of AOTriton's gfx1201 kernel for a graph, if this build packed one: the
/// object built for the head_dim, else the narrowest padded tier serving it. @p masked is
/// whether any bound applies (the object that applies a window), @p biasF32 whether the
/// mask is f32 rather than the query's dtype.
std::optional<KernelDefinition> findStagedAiwKernel(const std::string& dtype,
                                                    int64_t headDim,
                                                    int64_t masked,
                                                    int64_t hasBias,
                                                    int64_t biasF32,
                                                    std::optional<int64_t> headDimV,
                                                    int64_t hasSink,
                                                    int64_t hasDropout = 0,
                                                    int64_t biasKstrided = 0)
{
    const auto* staged = findLoadedSet(FLYDSL_SDPA_AIW.engineName);
    if(staged == nullptr)
    {
        return std::nullopt;
    }
    const auto device = packedArchDeviceProperties().gcnArchName;
    std::optional<KernelDefinition> best;
    int64_t bestMax = 0;
    for(const auto& pack : staged->packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            const auto& arches = kernel.arch.empty() ? pack.arch : kernel.arch;
            if(!device.empty() && !arches.empty()
               && std::find(arches.begin(), arches.end(), device) == arches.end())
            {
                continue;
            }
            const auto field = [&kernel](const char* name) {
                const auto* value = tryGetMetadataField<int64_t>(kernel.metadata, name);
                return value == nullptr ? int64_t{-1} : *value;
            };
            const auto* name
                = tryGetMetadataField<std::string>(kernel.metadata, FLYDSL_SDPA_RDNA_DTYPE_FIELD);
            const auto dim = field(FLYDSL_SDPA_RDNA_HEAD_DIM_FIELD);
            const auto dimMax = field(FLYDSL_SDPA_RDNA_HEAD_DIM_MAX_FIELD);
            const auto dimV = field(FLYDSL_SDPA_RDNA_HEAD_DIM_V_FIELD);
            if(name == nullptr || *name != dtype || field(FLYDSL_SDPA_RDNA_CAUSAL_FIELD) != masked
               || field(FLYDSL_SDPA_RDNA_HAS_BIAS_FIELD) != hasBias
               || (hasBias != 0 && field(FLYDSL_SDPA_AIW_BIAS_F32_FIELD) != biasF32)
               || field(FLYDSL_SDPA_RDNA_HAS_SINK_FIELD) != hasSink
               || std::max<int64_t>(field(FLYDSL_SDPA_AIW_HAS_DROPOUT_FIELD), 0) != hasDropout
               || std::max<int64_t>(field(FLYDSL_SDPA_AIW_BIAS_KSTRIDED_FIELD), 0) != biasKstrided)
            {
                continue;
            }
            const auto widthV = headDimV.value_or(headDim);
            const bool exact = dim == headDim && dimV == widthV;
            // A padded tier takes both widths at runtime.
            const bool padded = dim == 0 && headDim % 8 == 0 && widthV % 8 == 0
                                && std::max(headDim, widthV) <= dimMax;
            if(!exact && !padded)
            {
                continue;
            }
            KernelDefinition definition{kernel.id,
                                        pack.id,
                                        pack.dispatchId,
                                        kernel.source,
                                        kernel.metadata,
                                        kernel.priority,
                                        arches,
                                        kernel.originDirectory,
                                        kernel.name,
                                        kernel.treeRoot,
                                        kernel.sources,
                                        nullptr,
                                        nullptr};
            if(exact)
            {
                return definition;
            }
            if(!best.has_value() || dimMax < bestMax)
            {
                best = definition;
                bestMax = dimMax;
            }
        }
    }
    return best;
}

/// Which RDNA engine's staged object a GPU case runs.
enum class RdnaFamily
{
    PREFILL,
    DECODE,
    AIW,
    GFX1250,
    GFX1250_PREFILL,
};

/// Runs the staged kernel for @p spec through prepare() and launch(), and checks every
/// output element against a double-precision reference computed from the same inputs.
///
/// When the staged set holds no kernel for the spec's class this fails on a device the build
/// ships the engine's objects for, where the shard must hold one, and skips elsewhere: on an
/// arch this build packed nothing for, there is no kernel to be wrong about.
///
/// @p forced, when given, is launched instead of the object the metadata search picks: the
/// per-object suite (TestFlydslSdpaObjects.cpp) names each staged object itself.
template <typename T>
void expectSdpaMatchesReference(const SdpaGraphSpec& spec,
                                double absoluteTolerance,
                                RdnaFamily family,
                                const KernelDefinition* forced = nullptr,
                                int launches = 1,
                                bool captureReplay = false);

template <typename T>
void expectSdpaMatchesReference(const SdpaGraphSpec& spec,
                                double absoluteTolerance,
                                bool decode = false)
{
    expectSdpaMatchesReference<T>(
        spec, absoluteTolerance, decode ? RdnaFamily::DECODE : RdnaFamily::PREFILL);
}

/// A packed (THD) device case's operands (RDNA prefill modifications 29 and 37): Q, K, V, O
/// and the LSE token-major ([T, H, D]), and the token tables Q/O and K/V go through.
template <typename T>
struct RdnaPackedOperands
{
    std::vector<int32_t> offsetsQ{0};
    std::vector<int32_t> offsetsKv{0};
    int64_t tokensQ = 1;
    /// 0 for the token-major [T, H] LSE; else the element stride between heads of the
    /// head-major (H, T) one, whose runs hold statsHeadStride tokens.
    int64_t statsHeadStride = 0;
    std::optional<DeviceTensor<T>> q;
    std::optional<DeviceTensor<T>> k;
    std::optional<DeviceTensor<T>> v;
    std::optional<DeviceTensor<T>> o;
    std::optional<DeviceTensor<float>> stats;
    std::optional<DeviceTensor<int32_t>> tableQ;
    std::optional<DeviceTensor<int32_t>> tableKv;
};

/// Token-major strides of a packed [1, heads, tokens, width] operand.
inline std::vector<int64_t> rdnaTokenMajor(int64_t tokens, int64_t heads, int64_t width)
{
    return {tokens * heads * width, width, heads * width, 1};
}

/// Stages @p spec's packed operands in @p packed: each sequence's slot of the dense values
/// (@p qAt, @p kAt, @p vAt) at its table entry -- end to end, or at its own origin in any
/// order (packedOrigins*) -- and O and the LSE filled with @p unwritten.
template <typename T, typename QAt, typename KAt, typename VAt>
void stageRdnaPacked(const SdpaGraphSpec& spec,
                     int64_t d,
                     int64_t dv,
                     int64_t valueHeads,
                     float unwritten,
                     const QAt& qAt,
                     const KAt& kAt,
                     const VAt& vAt,
                     RdnaPackedOperands<T>& packed)
{
    packed.offsetsQ = sdpaPackedTable(spec.packedOriginsQ, spec.packedSeqLensQ);
    packed.offsetsKv = sdpaPackedTable(spec.packedOriginsKv, spec.packedSeqLensKv);
    const bool headMajor = spec.layout == SdpaLayout::BHSD;
    packed.tokensQ = std::max<int64_t>(sdpaPackedTokens(packed.offsetsQ, spec.packedSeqLensQ),
                                       headMajor ? spec.seqLenQ : int64_t{1});
    const int64_t tokensKv
        = std::max<int64_t>(sdpaPackedTokens(packed.offsetsKv, spec.packedSeqLensKv),
                            headMajor ? spec.seqLenKv : int64_t{1});
    const int64_t tokensQ = packed.tokensQ;
    const auto packedStrides = [headMajor](int64_t tokens, int64_t heads, int64_t width) {
        return headMajor ? sdpaStrides(SdpaLayout::BHSD, heads, tokens, width)
                         : rdnaTokenMajor(tokens, heads, width);
    };
    // Exact buffers end where the next page is unmapped (exactPackedBuffers).
    const bool guard = spec.exactPackedBuffers;
    packed.q.emplace(std::vector<int64_t>{1, spec.heads, tokensQ, d},
                     packedStrides(tokensQ, spec.heads, d),
                     0U,
                     false,
                     false,
                     guard);
    packed.k.emplace(std::vector<int64_t>{1, spec.kvHeads, tokensKv, d},
                     packedStrides(tokensKv, spec.kvHeads, d),
                     0U,
                     false,
                     false,
                     guard);
    packed.v.emplace(std::vector<int64_t>{1, valueHeads, tokensKv, dv},
                     packedStrides(tokensKv, valueHeads, dv),
                     0U,
                     false,
                     false,
                     guard);
    packed.o.emplace(std::vector<int64_t>{1, spec.heads, tokensQ, dv},
                     packedStrides(tokensQ, spec.heads, dv),
                     0U,
                     false,
                     false,
                     guard);
    packed.o->fillWith(T(unwritten));
    // The LSE token-major [T, H], or head-major (H, T) at the spec's head stride (a token count
    // or more, the one the graph declares), each head's run of headStride elements.
    if(!spec.statsSequenceMajor)
    {
        packed.statsHeadStride = spec.statsHeadStride.value_or(tokensQ);
        ASSERT_GE(packed.statsHeadStride, tokensQ);
        packed.stats.emplace(
            std::vector<int64_t>{1, spec.heads, packed.statsHeadStride, 1},
            std::vector<int64_t>{spec.heads * packed.statsHeadStride, packed.statsHeadStride, 1, 1},
            0U,
            false,
            false,
            guard);
    }
    else
    {
        packed.stats.emplace(std::vector<int64_t>{1, spec.heads, tokensQ, 1},
                             std::vector<int64_t>{tokensQ * spec.heads, 1, spec.heads, 1},
                             0U,
                             false,
                             false,
                             guard);
    }
    packed.stats->fillWith(unwritten);
    for(int64_t b = 0; b < spec.batch; ++b)
    {
        const auto at = static_cast<size_t>(b);
        const auto rowQ = static_cast<int64_t>(packed.offsetsQ[at]);
        const auto rowKv = static_cast<int64_t>(packed.offsetsKv[at]);
        for(int64_t h = 0; h < spec.heads; ++h)
        {
            for(int64_t s = 0; s < spec.packedSeqLensQ[at]; ++s)
            {
                for(int64_t e = 0; e < d; ++e)
                {
                    packed.q->set(0, h, rowQ + s, e, T(static_cast<float>(qAt(b, h, s, e))));
                }
            }
        }
        for(int64_t j = 0; j < spec.packedSeqLensKv[at]; ++j)
        {
            for(int64_t h = 0; h < spec.kvHeads; ++h)
            {
                for(int64_t e = 0; e < d; ++e)
                {
                    packed.k->set(0, h, rowKv + j, e, T(static_cast<float>(kAt(b, h, j, e))));
                }
            }
            for(int64_t h = 0; h < valueHeads; ++h)
            {
                for(int64_t e = 0; e < dv; ++e)
                {
                    packed.v->set(0, h, rowKv + j, e, T(static_cast<float>(vAt(b, h, j, e))));
                }
            }
        }
    }
    packed.q->upload();
    packed.k->upload();
    packed.v->upload();
    packed.tableQ.emplace(
        std::vector<int64_t>{spec.batch + 1, 1, 1, 1}, std::vector<int64_t>{1, 1, 1, 1}, 0U, false);
    packed.tableKv.emplace(
        std::vector<int64_t>{spec.batch + 1, 1, 1, 1}, std::vector<int64_t>{1, 1, 1, 1}, 0U, false);
    for(int64_t b = 0; b <= spec.batch; ++b)
    {
        packed.tableQ->set(b, 0, 0, 0, packed.offsetsQ[static_cast<size_t>(b)]);
        packed.tableKv->set(b, 0, 0, 0, packed.offsetsKv[static_cast<size_t>(b)]);
    }
    packed.tableQ->upload();
    packed.tableKv->upload();
}

/// A packed launch's O and LSE unpacked into the dense @p o and @p stats. A sequence owns its
/// query rows (sdpaPackedQueryRows); a slot's rows past them are no outputs (modification 37),
/// which the dense tensors hold as the reference's padded rows (O = 0, LSE = -inf). With
/// @p checkUnowned, every token no sequence owns must still hold @p unwritten.
template <typename T>
void unpackRdnaPacked(const SdpaGraphSpec& spec,
                      int64_t dv,
                      float unwritten,
                      bool checkUnowned,
                      RdnaPackedOperands<T>& packed,
                      DeviceTensor<T>& o,
                      DeviceTensor<float>& stats)
{
    packed.o->readBack();
    packed.stats->readBack();
    std::vector<bool> owned(static_cast<size_t>(packed.tokensQ), false);
    for(int64_t b = 0; b < spec.batch; ++b)
    {
        const auto rowQ = static_cast<int64_t>(packed.offsetsQ[static_cast<size_t>(b)]);
        const int64_t rows = sdpaPackedQueryRows(spec, b);
        for(int64_t s = 0; s < rows; ++s)
        {
            owned[static_cast<size_t>(rowQ + s)] = true;
        }
        for(int64_t h = 0; h < spec.heads; ++h)
        {
            for(int64_t s = 0; s < spec.packedSeqLensQ[static_cast<size_t>(b)]; ++s)
            {
                const bool ownedRow = s < rows;
                for(int64_t e = 0; e < dv; ++e)
                {
                    o.set(b,
                          h,
                          s,
                          e,
                          ownedRow ? T(static_cast<float>(packed.o->at(0, h, rowQ + s, e)))
                                   : T(0.0F));
                }
                stats.set(b,
                          h,
                          s,
                          0,
                          ownedRow ? static_cast<float>(packed.stats->at(0, h, rowQ + s, 0))
                                   : -std::numeric_limits<float>::infinity());
            }
        }
    }
    if(!checkUnowned)
    {
        return;
    }
    const auto unwrittenValue = [unwritten](float value) {
        return std::isnan(unwritten) ? std::isnan(value) : value == unwritten;
    };
    int64_t strayWrites = 0;
    for(int64_t t = 0; t < packed.tokensQ; ++t)
    {
        if(owned[static_cast<size_t>(t)])
        {
            continue;
        }
        for(int64_t h = 0; h < spec.heads; ++h)
        {
            for(int64_t e = 0; e < dv; ++e)
            {
                strayWrites += unwrittenValue(static_cast<float>(packed.o->at(0, h, t, e))) ? 0 : 1;
            }
        }
    }
    // The LSE: every element of each head's run the sequences do not own, a head-major one's
    // gap past the last token included.
    const int64_t statsTokens
        = packed.statsHeadStride > 0 ? packed.statsHeadStride : packed.tokensQ;
    for(int64_t t = 0; t < statsTokens; ++t)
    {
        if(t < packed.tokensQ && owned[static_cast<size_t>(t)])
        {
            continue;
        }
        for(int64_t h = 0; h < spec.heads; ++h)
        {
            strayWrites += unwrittenValue(static_cast<float>(packed.stats->at(0, h, t, 0))) ? 0 : 1;
        }
    }
    EXPECT_EQ(strayWrites, 0) << "packed O or LSE written at a token no sequence owns";
}

bool isGfx1250DecodeAdmitted(const SdpaGraphSpec& spec)
{
    const auto device = packedArchDeviceProperties();
    if(device.gcnArchName != "gfx1250")
    {
        return true;
    }
    const auto& engine = engineFor(true);
    const auto candidates = stagedKernels(engine.engineName);
    if(candidates.empty())
    {
        reportUnstaged(shippedOpFor(engine), "no concrete gfx1250 decode objects staged");
        return false;
    }
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec), device);
    const auto bound = matchesGraph(engine, fixture.context());
    for(const auto& kernel : candidates)
    {
        if(bound && matchesKernel(engine, fixture.context(), kernel, *bound))
        {
            return true;
        }
    }
    // Generic RDNA feature witnesses (causal, bias, sink, f16, narrow heads, etc.)
    // remain outside the concrete gfx1250 decode contract.
    return false;
}

const auto& rdnaEngineFor(RdnaFamily family, bool decode)
{
    switch(family)
    {
    case RdnaFamily::GFX1250:
        return FLYDSL_SDPA_GFX1250;
    case RdnaFamily::GFX1250_PREFILL:
        return FLYDSL_SDPA_GFX1250_PREFILL;
    case RdnaFamily::AIW:
        return FLYDSL_SDPA_AIW;
    default:
        return engineFor(decode);
    }
}

std::optional<KernelDefinition> resolveStagedRdnaKernel(const SdpaGraphSpec& spec,
                                                        RdnaFamily family,
                                                        bool decode,
                                                        bool f32,
                                                        bool zeroBias,
                                                        const std::string& dtype,
                                                        int64_t left,
                                                        int64_t right,
                                                        const KernelDefinition* forced)
{
    if(forced != nullptr)
    {
        return *forced;
    }
    const bool causal = right >= 0;
    // A bias whose keys are strided (broadcast along them, or a key stride other than 1) runs on
    // the aiw objects that read it one key at a time.
    const bool biasKeyStrided
        = spec.withBias
          && ((!spec.biasDims.empty() && spec.biasDims.back() == 1 && spec.seqLenKv > 1)
              || (!spec.biasStrides.empty() && spec.biasStrides.back() != 1));
    // A graph with a head dim off 8 runs on the objects for its padded widths, over padded
    // copies (FlydslSdpaHeadPad.hpp); every other searches its own.
    const bool headPadded = spec.headDim % 8 != 0 || spec.valueHeadDim.value_or(8) % 8 != 0;
    const int64_t searchedDim = headPadded ? flydsl_sdpa::headPadWidth(spec.headDim) : spec.headDim;
    const std::optional<int64_t> searchedDimV
        = spec.valueHeadDim.has_value() && headPadded
              ? std::optional<int64_t>(flydsl_sdpa::headPadWidth(*spec.valueHeadDim))
              : spec.valueHeadDim;
    if(family == RdnaFamily::AIW)
    {
        return findStagedAiwKernel(dtype,
                                   searchedDim,
                                   right >= 0 || left >= 0 ? 1 : 0,
                                   spec.withBias ? 1 : 0,
                                   spec.withBias && spec.biasDataType == DataType::FLOAT ? 1 : 0,
                                   searchedDimV,
                                   spec.withSink ? 1 : 0,
                                   spec.dropoutProbability.value_or(0.0F) > 0.0F ? 1 : 0,
                                   biasKeyStrided ? 1 : 0);
    }
    return findStagedKernel(
        dtype,
        searchedDim,
        causal ? 1 : 0,
        spec.withBias || zeroBias ? 1 : 0,
        decode ? 1 : 0,
        // An f32 graph's bias, the zero one included, is f32.
        !f32 && (zeroBias || (spec.withBias && spec.biasDataType != DataType::FLOAT)) ? 1 : 0,
        searchedDimV,
        spec.withSink ? 1 : 0,
        spec.dropoutProbability.value_or(0.0F) > 0.0F ? 1 : 0);
}

void updateWorstLseRow(bool withSink,
                       bool hasKeys,
                       double lseShift,
                       double sum,
                       double sinkLogit,
                       double actualLse,
                       int64_t b,
                       int64_t h,
                       int64_t s,
                       double& worstLse,
                       std::string& whereLse)
{
    double expectedLse = -std::numeric_limits<double>::infinity();
    if(hasKeys)
    {
        expectedLse = lseShift + std::log(sum);
    }
    else if(withSink)
    {
        expectedLse = sinkLogit;
    }
    // A keyless row without a sink must be exactly -inf; any other value is a full miss.
    const bool negativeInfinity = std::isinf(actualLse) && actualLse < 0.0;
    double lseError = std::numeric_limits<double>::max();
    if(std::isinf(expectedLse) && expectedLse < 0.0)
    {
        // A keyless row without a sink, or with a sink of -inf.
        lseError = negativeInfinity ? 0.0 : lseError;
    }
    else if(std::isnan(expectedLse))
    {
        // A NaN row: NaN, not the keyless -inf or a finite value.
        lseError = std::isnan(actualLse) ? 0.0 : lseError;
    }
    else if(std::isfinite(actualLse))
    {
        lseError = std::abs(actualLse - expectedLse);
    }
    // A keyless row's LSE is the sink itself, exactly (a FLOAT sink's bits, so
    // one read as 16-bit is a full miss; a 16-bit sink widened).
    if(withSink && !hasKeys && std::isfinite(expectedLse)
       && static_cast<float>(actualLse) != static_cast<float>(expectedLse))
    {
        lseError = std::numeric_limits<double>::max();
    }
    if(lseError > worstLse)
    {
        worstLse = lseError;
        whereLse = "b=" + std::to_string(b) + " h=" + std::to_string(h) + " s=" + std::to_string(s)
                   + ": got " + std::to_string(actualLse) + ", expected "
                   + std::to_string(expectedLse);
    }
}

template <typename SlotQ,
          typename SlotKv,
          typename LengthQ,
          typename LengthKv,
          typename QAt,
          typename KAt,
          typename VAt,
          typename BiasAt,
          typename SinkAt,
          typename OTensor,
          typename StatsTensor>
void maybeCrossCheckWithCpuReference(const SdpaGraphSpec& spec,
                                     bool packed,
                                     bool padded,
                                     bool alignBottomRight,
                                     bool drops,
                                     bool expectsNan,
                                     bool wantStats,
                                     int64_t valueHeads,
                                     int64_t d,
                                     int64_t dv,
                                     double scale,
                                     int64_t left,
                                     int64_t right,
                                     double absoluteTolerance,
                                     const SlotQ& slotQ,
                                     const SlotKv& slotKv,
                                     const LengthQ& lengthQ,
                                     const LengthKv& lengthKv,
                                     const QAt& qAt,
                                     const KAt& kAt,
                                     const VAt& vAt,
                                     const BiasAt& biasAt,
                                     const SinkAt& sinkAt,
                                     const OTensor& o,
                                     const StatsTensor& stats)
{
    const auto withinSlots = [&](const std::vector<int32_t>& lengths, const auto& slot) {
        for(int64_t b = 0; b < spec.batch; ++b)
        {
            const auto length = static_cast<int64_t>(lengths[static_cast<size_t>(b)]);
            if(length < 0 || length > slot(b))
            {
                return false;
            }
        }
        return true;
    };
    const bool densifiable = packed && padded && withinSlots(spec.seqLensQ, slotQ)
                             && withinSlots(spec.seqLensKv, slotKv);
    const bool shouldCrossCheck = (spec.withSink || sdpaSpecNeedsScaledScores(spec) || densifiable
                                   || spec.crossCheckWithCpuReference)
                                  && (!packed || densifiable) && !drops && !expectsNan;
    if(!shouldCrossCheck)
    {
        return;
    }
    SdpaCpuReferenceProblem reference;
    reference.batch = spec.batch;
    reference.heads = spec.heads;
    reference.kvHeads = spec.kvHeads;
    reference.valueHeads = valueHeads;
    reference.seqLenQ = spec.seqLenQ;
    reference.seqLenKv = spec.seqLenKv;
    reference.headDim = d;
    reference.headDimV = dv;
    reference.scale = static_cast<float>(scale);
    reference.leftBound = left;
    reference.rightBound = right;
    reference.topLeft = !alignBottomRight;
    if(padded)
    {
        for(int64_t b = 0; b < spec.batch; ++b)
        {
            reference.seqLensQ.push_back(static_cast<int32_t>(lengthQ(b)));
            reference.seqLensKv.push_back(static_cast<int32_t>(lengthKv(b)));
        }
    }
    for(int64_t h = 0; spec.withSink && h < spec.heads; ++h)
    {
        reference.sink.push_back(static_cast<float>(sinkAt(h)));
    }
    reference.withBias = spec.withBias;
    reference.withLse = wantStats;
    expectSdpaIsTheCpuReference(
        reference,
        qAt,
        kAt,
        vAt,
        biasAt,
        // A packed graph's rows past a slot are no outputs (the dense rewrite packs back
        // only slot rows): they read as the reference's padded rows.
        [&](int64_t b, int64_t h, int64_t s, int64_t e) {
            return s >= slotQ(b) ? 0.0 : o.at(b, h, s, e);
        },
        [&](int64_t b, int64_t h, int64_t s) {
            return s >= slotQ(b) ? -std::numeric_limits<double>::infinity() : stats.at(b, h, s, 0);
        },
        absoluteTolerance,
        1e-3);
}

template <typename MeanBias>
void updateWorstOutputElement(bool exposeDropoutMask,
                              bool hasKeys,
                              double actual,
                              double expected,
                              int64_t b,
                              int64_t h,
                              int64_t s,
                              int64_t e,
                              MeanBias& meanBias,
                              double& worst,
                              std::string& where)
{
    // NaN or inf (an unwritten element reads as NaN) is a full miss.
    double error
        = std::isfinite(actual) ? std::abs(actual - expected) : std::numeric_limits<double>::max();
    if(std::isnan(expected))
    {
        // A NaN row must read NaN (the fill is 7 when NaN is expected).
        error = std::isnan(actual) ? 0.0 : std::numeric_limits<double>::max();
    }
    else if(exposeDropoutMask && (actual != 0.0) != (expected != 0.0))
    {
        // The mask read off O: a key kept or dropped against the oracle's bit
        // is a full miss, however small the probability.
        error = std::numeric_limits<double>::max();
    }
    else if(hasKeys && std::isfinite(actual))
    {
        meanBias.add(actual, expected);
    }
    if(error > worst)
    {
        worst = error;
        where = "b=" + std::to_string(b) + " h=" + std::to_string(h) + " s=" + std::to_string(s)
                + " d=" + std::to_string(e) + ": got " + std::to_string(actual) + ", expected "
                + std::to_string(expected);
    }
}

struct RowSoftmaxResult
{
    double sum = 0.0;
    double lseShift = 0.0;
    double sinkLogit = 0.0;
    bool hasKeys = false;
};

template <typename OTensor, typename StatsTensor>
void checkPaddedRow(int64_t b,
                    int64_t h,
                    int64_t s,
                    int64_t dv,
                    bool wantStats,
                    const OTensor& o,
                    const StatsTensor& stats,
                    double& worst,
                    std::string& where,
                    double& worstLse,
                    std::string& whereLse)
{
    for(int64_t e = 0; e < dv; ++e)
    {
        const double actual = o.at(b, h, s, e);
        if(actual != 0.0)
        {
            worst = std::numeric_limits<double>::max();
            where = "padded row b=" + std::to_string(b) + " h=" + std::to_string(h)
                    + " s=" + std::to_string(s) + " is not 0: " + std::to_string(actual);
        }
    }
    const double actualLse = stats.at(b, h, s, 0);
    const bool negativeInfinity = std::isinf(actualLse) && actualLse < 0.0;
    if(wantStats && !negativeInfinity)
    {
        worstLse = std::numeric_limits<double>::max();
        whereLse = "padded row b=" + std::to_string(b) + " h=" + std::to_string(h)
                   + " s=" + std::to_string(s) + " LSE is not -inf: " + std::to_string(actualLse);
    }
}

template <typename IsMasked, typename QAt, typename KAt, typename BiasAt, typename SinkAt>
RowSoftmaxResult computeRowSoftmax(const SdpaGraphSpec& spec,
                                   int64_t b,
                                   int64_t h,
                                   int64_t kvHead,
                                   int64_t s,
                                   int64_t d,
                                   double scale,
                                   const IsMasked& isMasked,
                                   const QAt& qAt,
                                   const KAt& kAt,
                                   const BiasAt& biasAt,
                                   const SinkAt& sinkAt,
                                   std::vector<double>& scores)
{
    double maxScore = -std::numeric_limits<double>::infinity();
    for(int64_t j = 0; j < spec.seqLenKv; ++j)
    {
        if(isMasked(b, s, j))
        {
            continue;
        }
        double dot = 0.0;
        for(int64_t e = 0; e < d; ++e)
        {
            dot += qAt(b, h, s, e) * kAt(b, kvHead, j, e);
        }
        scores[static_cast<size_t>(j)] = dot * scale + (spec.withBias ? biasAt(b, h, s, j) : 0.0);
        maxScore = std::max(maxScore, scores[static_cast<size_t>(j)]);
    }
    // A row whose every reachable key a bias masks with -inf has a max of -inf; its
    // scores are then exp(-inf) = 0, not exp(-inf - -inf), so it is keyless.
    const double shift = std::isinf(maxScore) && maxScore < 0.0 ? 0.0 : maxScore;
    double sum = 0.0;
    for(int64_t j = 0; j < spec.seqLenKv; ++j)
    {
        scores[static_cast<size_t>(j)]
            = isMasked(b, s, j) ? 0.0 : std::exp(scores[static_cast<size_t>(j)] - shift);
        sum += scores[static_cast<size_t>(j)];
    }
    // A row no key reaches: O = 0 and LSE = -inf, as the reference defines it.
    // Only a sum of exactly 0: a NaN sum (NaN in Q, or in a key the row sees)
    // keeps O and the LSE NaN, as PyTorch's softmax and logsumexp do.
    const bool hasKeys = !(sum == 0.0);
    // The sink's logit joins the denominator of a row that reaches keys, as a key
    // with no value; a row that reaches none has O = 0 and LSE = the sink.
    const double sinkLogit = spec.withSink ? sinkAt(h) : 0.0;
    // The terms are taken against the row's max, or against a sink above it, so a
    // sink far above a row at the mask's lowest finite value does not overflow.
    double lseShift = maxScore;
    if(spec.withSink && hasKeys)
    {
        if(sinkLogit > maxScore)
        {
            const double rescale = std::exp(maxScore - sinkLogit);
            for(auto& term : scores)
            {
                term *= rescale;
            }
            sum *= rescale;
            lseShift = sinkLogit;
        }
        sum += std::exp(sinkLogit - lseShift);
    }
    return {sum, lseShift, sinkLogit, hasKeys};
}

template <typename T>
void expectSdpaMatchesReference(const SdpaGraphSpec& spec,
                                double absoluteTolerance,
                                RdnaFamily family,
                                const KernelDefinition* forced,
                                int launches,
                                bool captureReplay)
{
    const bool decode = family == RdnaFamily::DECODE;
    if(decode && forced == nullptr && !isGfx1250DecodeAdmitted(spec))
    {
        return;
    }
    // The bounds the graph builder writes for this spec, in CpuFpReferenceSdpa's terms: a
    // left bound L keeps the L keys ending at the diagonal, as cuDNN's does.
    int64_t left = -1;
    int64_t right = -1;
    if(spec.mask == SdpaMask::TOP_LEFT_CAUSAL || spec.mask == SdpaMask::BOTTOM_RIGHT_CAUSAL)
    {
        right = 0;
    }
    if(spec.mask == SdpaMask::SLIDING_WINDOW)
    {
        left = 64;
        right = 0;
    }
    left = spec.leftBound.value_or(left);
    right = spec.rightBound.value_or(right);
    // Under padding each batch has its own lengths (TEST-LOCAL ORACLE for padding and for
    // packed sequences, until hipDNN's references serve them): rows past a batch's query length
    // are padding, keys past its key length are masked, and a bottom-right diagonal sits at its
    // own Skv_b - Sq_b. Packed (THD), sequence b is the same problem stored end to end.
    const bool packed = spec.packed();
    // Both lengths are padding with or without padding_mask (hipDNN's SEM-008).
    const bool padded = !spec.seqLensQ.empty() && !spec.seqLensKv.empty();
    // Each batch's slot: the rows it owns in its operands, the sequence extent unless packed.
    // A padded length outside [0, the slot] is clamped to it, as hipDNN's GPU reference clamps
    // one to [0, S]; packed with lengths (cuDNN's form), each slot's rows past its length are
    // padded rows.
    const auto slotQ = [&](int64_t b) {
        return packed ? static_cast<int64_t>(spec.packedSeqLensQ[static_cast<size_t>(b)])
                      : spec.seqLenQ;
    };
    const auto slotKv = [&](int64_t b) {
        return packed ? static_cast<int64_t>(spec.packedSeqLensKv[static_cast<size_t>(b)])
                      : spec.seqLenKv;
    };
    const auto lengthQ = [&](int64_t b) {
        return padded ? std::clamp<int64_t>(spec.seqLensQ[static_cast<size_t>(b)], 0, slotQ(b))
                      : slotQ(b);
    };
    const auto lengthKv = [&](int64_t b) {
        return padded ? std::clamp<int64_t>(spec.seqLensKv[static_cast<size_t>(b)], 0, slotKv(b))
                      : slotKv(b);
    };

    // The diagonal's corner: the graph's diagonal_alignment, or the mask's when unset (a left
    // bound alone states it on its own).
    const bool alignBottomRight
        = spec.diagonalAlignment.value_or(
              spec.mask == SdpaMask::BOTTOM_RIGHT_CAUSAL
                  ? hipdnn_flatbuffers_sdk::data_objects::DiagonalAlignment::BOTTOM_RIGHT
                  : hipdnn_flatbuffers_sdk::data_objects::DiagonalAlignment::TOP_LEFT)
          == hipdnn_flatbuffers_sdk::data_objects::DiagonalAlignment::BOTTOM_RIGHT;
    // A left_bound L keeps L keys up to and including the diagonal (cuDNN, SEM-001).
    const auto isMasked = [&](int64_t b, int64_t row, int64_t key) {
        const int64_t align = alignBottomRight ? lengthKv(b) - lengthQ(b) : 0;
        return key >= lengthKv(b) || (right >= 0 && key >= row + 1 + align + right)
               || (left > 0 && key <= row + align - left);
    };

    // Exact f32 (prefill kernel modification 34): Q, K and V with full mantissas.
    const bool f32 = spec.dataType == DataType::FLOAT;
    std::string dtype = spec.dataType == DataType::BFLOAT16 ? "bf16" : "f16";
    if(f32)
    {
        dtype = "f32";
    }
    const bool causal = right >= 0;
    // A scale that needs scaled scores runs, without a bias of its own, on the RDNA engines'
    // query-dtype bias objects with a zero bias; the aiw objects scale first, and take it plain.
    const bool zeroBias = family != RdnaFamily::AIW && family != RdnaFamily::GFX1250
                          && family != RdnaFamily::GFX1250_PREFILL && sdpaSpecRunsOnAZeroBias(spec);
    const auto kernel
        = resolveStagedRdnaKernel(spec, family, decode, f32, zeroBias, dtype, left, right, forced);
    const auto& engine = rdnaEngineFor(family, decode);
    if(!kernel.has_value())
    {
        reportUnstaged(
            shippedOpFor(engine),
            "nothing staged for dtype=" + dtype + " head_dim=" + std::to_string(spec.headDim)
                + " causal=" + std::to_string(causal ? 1 : 0)
                + " bias=" + std::to_string(spec.withBias ? 1 : 0) + " sink="
                + std::to_string(spec.withSink ? 1 : 0) + " in this build's descriptor root");
        return;
    }

    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec), packedArchDeviceProperties());
    const auto bound = matchesGraph(engine, fixture.context());
    ASSERT_TRUE(bound.has_value());
    ASSERT_TRUE(matchesKernel(engine, fixture.context(), *kernel, *bound));

    const auto& handler = dispatchHandler(engine);
    const auto prepared = handler.prepare(fixture.context(), *bound, *kernel);
    ASSERT_NE(prepared, nullptr);

    const int64_t d = spec.headDim;
    // V's and O's head dim: Q/K's, or narrower (MLA).
    const int64_t dv = spec.valueHeadDim.value_or(d);
    const int64_t valueHeads = spec.valueHeads.value_or(spec.kvHeads);
    // Packed: one [B, S, 3, H, D] buffer, read as a (B, 3H, S, D) tensor whose head ranges
    // [0, H), [H, 2H) and [2H, 3H) are Q, K and V.
    std::optional<DeviceTensor<T>> qkv;
    std::optional<DeviceTensor<T>> qTensor;
    std::optional<DeviceTensor<T>> kTensor;
    std::optional<DeviceTensor<T>> vTensor;
    if(spec.packedQkv)
    {
        qkv.emplace(std::vector<int64_t>{spec.batch, 3 * spec.heads, spec.seqLenQ, d},
                    sdpaPackedQkvStrides(spec),
                    1U,
                    true,
                    f32);
    }
    else
    {
        // Q's and K's row pitches as the graph states them, the layout's otherwise.
        auto qDeviceStrides = sdpaStrides(spec.layout, spec.heads, spec.seqLenQ, d);
        if(spec.querySequenceStride.has_value())
        {
            qDeviceStrides[2] = *spec.querySequenceStride;
        }
        auto kDeviceStrides = sdpaStrides(spec.layout, spec.kvHeads, spec.seqLenKv, d);
        if(spec.keySequenceStride.has_value())
        {
            kDeviceStrides[2] = *spec.keySequenceStride;
        }
        qTensor.emplace(std::vector<int64_t>{spec.batch, spec.heads, spec.seqLenQ, d},
                        qDeviceStrides,
                        1U,
                        true,
                        f32);
        kTensor.emplace(std::vector<int64_t>{spec.batch, spec.kvHeads, spec.seqLenKv, d},
                        kDeviceStrides,
                        2U,
                        true,
                        f32);
        // V's row pitch as the graph states it (valueSequenceStride), the layout's otherwise.
        auto vDeviceStrides
            = sdpaStrides(spec.valueLayout.value_or(spec.layout), valueHeads, spec.seqLenKv, dv);
        if(spec.valueSequenceStride.has_value())
        {
            vDeviceStrides[2] = *spec.valueSequenceStride;
        }
        vTensor.emplace(std::vector<int64_t>{spec.batch, valueHeads, spec.seqLenKv, dv},
                        vDeviceStrides,
                        3U,
                        true,
                        f32);
    }
    fillInputValues(spec, qTensor, kTensor, vTensor);
    const auto qAt = [&](int64_t b, int64_t h, int64_t s, int64_t e) {
        return spec.packedQkv ? qkv->at(b, h, s, e) : qTensor->at(b, h, s, e);
    };
    const auto kAt = [&](int64_t b, int64_t h, int64_t s, int64_t e) {
        return spec.packedQkv ? qkv->at(b, spec.heads + h, s, e) : kTensor->at(b, h, s, e);
    };
    const auto vAt = [&](int64_t b, int64_t h, int64_t s, int64_t e) {
        return spec.packedQkv ? qkv->at(b, 2 * spec.heads + h, s, e) : vTensor->at(b, h, s, e);
    };
    // Device-value overrides: a step in V, NaN in Q or K, or the dropout mask exposed (Q zero,
    // V the identity on its first keys) (separate tensors only).
    if(spec.valueOnesBelowKey || spec.queryNanPosition || spec.keyNanPosition
       || spec.exposeDropoutMask)
    {
        ASSERT_FALSE(spec.packedQkv);
        const T nan(std::numeric_limits<float>::quiet_NaN());
        for(int64_t b = 0; b < spec.batch; ++b)
        {
            if(spec.valueOnesBelowKey)
            {
                for(int64_t h = 0; h < valueHeads; ++h)
                {
                    for(int64_t j = 0; j < spec.seqLenKv; ++j)
                    {
                        for(int64_t e = 0; e < dv; ++e)
                        {
                            vTensor->set(b, h, j, e, T(j < *spec.valueOnesBelowKey ? 1.0F : 0.0F));
                        }
                    }
                }
            }
            for(int64_t h = 0; spec.exposeDropoutMask && h < valueHeads; ++h)
            {
                for(int64_t j = 0; j < spec.seqLenKv; ++j)
                {
                    for(int64_t e = 0; e < dv; ++e)
                    {
                        vTensor->set(b, h, j, e, T(j == e ? 1.0F : 0.0F));
                    }
                }
            }
            for(int64_t h = 0; spec.exposeDropoutMask && h < spec.heads; ++h)
            {
                for(int64_t i = 0; i < spec.seqLenQ; ++i)
                {
                    for(int64_t e = 0; e < d; ++e)
                    {
                        qTensor->set(b, h, i, e, T(0.0F));
                    }
                }
            }
            for(int64_t h = 0; spec.queryNanPosition && h < spec.heads; ++h)
            {
                qTensor->set(b, h, *spec.queryNanPosition, 0, nan);
            }
            for(int64_t h = 0; spec.keyNanPosition && h < spec.kvHeads; ++h)
            {
                kTensor->set(b, h, *spec.keyNanPosition, 0, nan);
            }
        }
        qTensor->upload();
        kTensor->upload();
        vTensor->upload();
    }
    // NaN in every gap a row pitch leaves past Q's, K's and V's head dims: no output may see it
    // (a padded copy reads only the head dims).
    fillNanGaps(spec, qTensor, kTensor, vTensor);
    // SEM-027: a value (NaN or infinity) at every V key no row sees, which no output may see.
    fillUnseenValues(spec, vTensor, valueHeads, dv);
    if(spec.valueNanPosition.has_value())
    {
        ASSERT_TRUE(vTensor.has_value());
        ASSERT_GE(*spec.valueNanPosition, 0);
        ASSERT_LT(*spec.valueNanPosition, spec.seqLenKv);
        const T nan(std::numeric_limits<float>::quiet_NaN());
        for(int64_t b = 0; b < spec.batch; ++b)
        {
            for(int64_t h = 0; h < valueHeads; ++h)
            {
                for(int64_t e = 0; e < dv; ++e)
                {
                    vTensor->set(b, h, *spec.valueNanPosition, e, nan);
                }
            }
        }
        vTensor->upload();
    }
    // Packed with lengths (PyTorch's seqused_k): NaN in every slot's keys past its length,
    // which the packed K and V below then hold; no output may see them.
    if(spec.slotTailNan)
    {
        ASSERT_TRUE(packed && padded && !spec.packedQkv);
        const T nan(std::numeric_limits<float>::quiet_NaN());
        for(int64_t b = 0; b < spec.batch; ++b)
        {
            for(int64_t j = lengthKv(b); j < slotKv(b); ++j)
            {
                for(int64_t h = 0; h < spec.kvHeads; ++h)
                {
                    for(int64_t e = 0; e < d; ++e)
                    {
                        kTensor->set(b, h, j, e, nan);
                    }
                }
                for(int64_t h = 0; h < valueHeads; ++h)
                {
                    for(int64_t e = 0; e < dv; ++e)
                    {
                        vTensor->set(b, h, j, e, nan);
                    }
                }
            }
        }
    }
    const auto third = static_cast<size_t>(spec.heads * d) * sizeof(T);
    void* qPtr = spec.packedQkv ? qkv->device() : qTensor->device();
    void* kPtr = spec.packedQkv ? static_cast<void*>(static_cast<char*>(qkv->device()) + third)
                                : kTensor->device();
    void* vPtr = spec.packedQkv ? static_cast<void*>(static_cast<char*>(qkv->device()) + 2 * third)
                                : vTensor->device();
    // O's row pitch and batch stride as the graph states them, the layout's otherwise.
    auto oDeviceStrides = sdpaStrides(spec.layout, spec.heads, spec.seqLenQ, dv);
    if(spec.outputBatchStride.has_value())
    {
        oDeviceStrides[0] = *spec.outputBatchStride;
    }
    if(spec.outputSequenceStride.has_value())
    {
        oDeviceStrides[2] = *spec.outputSequenceStride;
    }
    DeviceTensor<T> o({spec.batch, spec.heads, spec.seqLenQ, dv}, oDeviceStrides, 4U, false);
    // NaN until written: an output row the kernel skips fails rather than reading as a zero.
    // A case that expects NaN fills with 7 instead, a value no O or LSE here takes.
    const bool expectsNan = spec.queryNanPosition.has_value() || spec.keyNanPosition.has_value()
                            || spec.valueNanPosition.has_value()
                            || (spec.withBias && spec.biasNanRows);
    const float unwritten = expectsNan ? 7.0F : std::numeric_limits<float>::quiet_NaN();
    o.fillWith(T(unwritten));

    // f32 [B, H, Sq, 1], packed BHSD or laid out [B, Sq, H]: the layout the graph builder
    // declares.
    DeviceTensor<float> stats(
        {spec.batch, spec.heads, spec.seqLenQ, 1},
        spec.statsSequenceMajor
            ? std::vector<int64_t>{spec.heads * spec.seqLenQ, 1, spec.heads, 1}
            : std::vector<int64_t>{spec.heads * spec.seqLenQ, spec.seqLenQ, 1, 1},
        5U,
        false);
    stats.fillWith(unwritten);
    const bool wantStats = spec.stats == SdpaStats::LSE;

    // Packed (THD): each operand's sequences token-major ([T, H, D]) with the values the dense
    // tensors hold, at their entries of the token tables Q/O and K/V go through: end to end,
    // or each sequence's own origin in any order (packedOrigins*, modification 37). O and the
    // LSE come back the same way and are unpacked into the dense tensors (unpackRdnaPacked).
    RdnaPackedOperands<T> packedOperands;
    if(packed)
    {
        ASSERT_FALSE(spec.packedQkv);
        ASSERT_EQ(sdpaPackedLengthsOutsideRegions(spec), "");
        stageRdnaPacked(spec, d, dv, valueHeads, unwritten, qAt, kAt, vAt, packedOperands);
        qPtr = packedOperands.q->device();
        kPtr = packedOperands.k->device();
        vPtr = packedOperands.v->device();
    }

    // The bias as the device holds it, indexed as [B, H, Sq, Skv]: the graph's right-aligned
    // dims padded with 1s, and stride 0 on every broadcast axis.
    std::vector<int64_t> biasDims4{1, 1, 1, 1};
    std::vector<int64_t> biasStrides4{0, 0, 0, 0};
    if(spec.withBias)
    {
        const auto [dims, strides] = sdpaBiasLayout(spec);
        for(size_t axis = 0; axis < dims.size(); ++axis)
        {
            const auto target = 4 - dims.size() + axis;
            biasDims4[target] = dims[axis];
            biasStrides4[target] = dims[axis] == 1 ? 0 : strides[axis];
        }
    }
    // In f32, or in the query's dtype (the `bias_q` objects); one of the two is bound.
    const bool biasInQueryType = spec.withBias && spec.biasDataType != DataType::FLOAT;
    DeviceTensor<float> bias(biasDims4, biasStrides4, 6U, true);
    DeviceTensor<T> biasQ(biasDims4, biasStrides4, 6U, true);
    if(spec.biasMasksRows || spec.biasNegativeInfinityLeadingKeys > 0
       || spec.biasNegativeInfinityRows)
    {
        // Every third query row masked on every key with the dtype's lowest finite value,
        // as a padding mask writes it: the row's softmax is uniform over its keys. Then -inf:
        // on the leading keys of every row (whole KV tiles when it spans them), as a boolean
        // key-padding mask cast to the bias writes it, or on every key of every third row, a
        // row no key reaches.
        for(int64_t b = 0; b < biasDims4[0]; ++b)
        {
            for(int64_t h = 0; h < biasDims4[1]; ++h)
            {
                for(int64_t s = 0; s < biasDims4[2]; ++s)
                {
                    if(spec.biasMasksRows && s % 3 == 0)
                    {
                        for(int64_t j = 0; j < biasDims4[3]; ++j)
                        {
                            bias.set(b, h, s, j, std::numeric_limits<float>::lowest());
                            biasQ.set(b, h, s, j, std::numeric_limits<T>::lowest());
                        }
                    }
                    const int64_t masked
                        = spec.biasNegativeInfinityRows && s % 3 == 0
                              ? biasDims4[3]
                              : std::min(spec.biasNegativeInfinityLeadingKeys, biasDims4[3]);
                    for(int64_t j = 0; j < masked; ++j)
                    {
                        bias.set(b, h, s, j, -std::numeric_limits<float>::infinity());
                        biasQ.set(b, h, s, j, T(-std::numeric_limits<float>::infinity()));
                    }
                }
            }
        }
        bias.upload();
        biasQ.upload();
    }
    if(spec.withBias && (spec.biasNanRows || spec.biasNanPastKeys))
    {
        // NaN on every key of every third row from the second, a row whose O and LSE are NaN;
        // and under padding NaN at and past each batch's key length, which the kernels must
        // mask whatever the bias holds there. That needs a bias of its own per batch.
        ASSERT_TRUE(!spec.biasNanPastKeys
                    || (!spec.seqLensKv.empty() && biasDims4[0] == spec.batch));
        const float nan = std::numeric_limits<float>::quiet_NaN();
        for(int64_t b = 0; b < biasDims4[0]; ++b)
        {
            const int64_t firstPast
                = spec.biasNanPastKeys
                      ? std::clamp<int64_t>(spec.seqLensKv[static_cast<size_t>(b)], 0, biasDims4[3])
                      : biasDims4[3];
            for(int64_t h = 0; h < biasDims4[1]; ++h)
            {
                for(int64_t s = 0; s < biasDims4[2]; ++s)
                {
                    const bool nanRow = spec.biasNanRows && s % 3 == 1;
                    for(int64_t j = nanRow ? 0 : firstPast; j < biasDims4[3]; ++j)
                    {
                        bias.set(b, h, s, j, nan);
                        biasQ.set(b, h, s, j, T(nan));
                    }
                }
            }
        }
        bias.upload();
        biasQ.upload();
    }
    const auto biasAt = [&](int64_t b, int64_t h, int64_t s, int64_t j) {
        return biasInQueryType ? biasQ.at(b, h, s, j) : bias.at(b, h, s, j);
    };

    // The attention sink, one FLOAT logit per query head, read as [1, H, 1, 1] (kernel
    // modifications 31 and 11), whose random values carry low bits no 16-bit dtype holds, so a
    // sink read as 16-bit is caught.
    DeviceTensor<float> sinkFloat({1, spec.heads, 1, 1}, {0, 1, 0, 0}, 7U, true);
    for(int64_t h = 0; h < spec.heads; ++h)
    {
        sinkFloat.set(0,
                      h,
                      0,
                      0,
                      static_cast<float>(sinkFloat.at(0, h, 0, 0))
                          + static_cast<float>((h % 7) + 1) * 1.0e-3F);
    }
    sinkFloat.upload();
    if(spec.sinkNegativeInfinity)
    {
        sinkFloat.fillWith(-std::numeric_limits<float>::infinity());
    }
    else if(spec.sinkValue.has_value())
    {
        sinkFloat.fillWith(*spec.sinkValue);
    }
    // A graph whose sinkDataType is the query's binds the same logits rounded to it instead,
    // a 16-bit sink the kernels read in the query's dtype (bit 32 of the stride clear; kernel
    // modifications 33 and 12); the reference sees the rounded values.
    const bool sinkInQueryType
        = spec.sinkDataType.has_value() && *spec.sinkDataType == spec.dataType;
    DeviceTensor<T> sinkQuery({1, spec.heads, 1, 1}, {0, 1, 0, 0}, 7U, false);
    if(sinkInQueryType)
    {
        for(int64_t h = 0; h < spec.heads; ++h)
        {
            sinkQuery.set(0, h, 0, 0, T(static_cast<float>(sinkFloat.at(0, h, 0, 0))));
        }
        sinkQuery.upload();
    }
    const auto sinkAt = [&](int64_t h) -> double {
        return sinkInQueryType ? sinkQuery.at(0, h, 0, 0) : sinkFloat.at(0, h, 0, 0);
    };
    const auto sinkDevice
        = [&]() -> void* { return sinkInQueryType ? sinkQuery.device() : sinkFloat.device(); };

    float runtimeScale = spec.scale;
    std::vector<hipdnnPluginDeviceBuffer_t> buffers{
        {FLYDSL_SDPA_RDNA_Q_UID, qPtr},
        {FLYDSL_SDPA_RDNA_K_UID, kPtr},
        {FLYDSL_SDPA_RDNA_V_UID, vPtr},
        {FLYDSL_SDPA_RDNA_O_UID, packed ? packedOperands.o->device() : o.device()}};
    if(wantStats)
    {
        buffers.push_back(
            {FLYDSL_SDPA_RDNA_STATS_UID, packed ? packedOperands.stats->device() : stats.device()});
    }
    if(packed)
    {
        buffers.push_back({FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID, packedOperands.tableQ->device()});
        buffers.push_back(
            {FLYDSL_SDPA_RDNA_RAGGED_OFFSET_KV_UID, packedOperands.tableKv->device()});
    }
    if(spec.withBias)
    {
        buffers.push_back(
            {FLYDSL_SDPA_RDNA_BIAS_UID, biasInQueryType ? biasQ.device() : bias.device()});
    }
    if(spec.withSink)
    {
        buffers.push_back({FLYDSL_SDPA_RDNA_SINK_UID, sinkDevice()});
    }
    if(spec.scaleKind == SdpaScale::RUNTIME_TENSOR)
    {
        buffers.push_back({FLYDSL_SDPA_RDNA_SCALE_UID, &runtimeScale});
    }
    // The RNG dump, FLOAT [B, Hq, Sq, Skv] packed, NaN until written: an element the writer
    // skips fails the 0/1 check.
    const RngDumpExtents dumpExtents{spec.batch, spec.heads, spec.seqLenQ, spec.seqLenKv};
    std::optional<DeviceTensor<float>> rngDump;
    if(spec.withRngDump)
    {
        const std::vector<int64_t> dims{spec.batch, spec.heads, spec.seqLenQ, spec.seqLenKv};
        rngDump.emplace(dims, rowMajorStrides(dims), 0U, false);
        rngDump->fillWith(std::numeric_limits<float>::quiet_NaN());
        buffers.push_back({FLYDSL_SDPA_RDNA_RNG_DUMP_UID, rngDump->device()});
    }
    // The per-batch lengths, as INT32 [B, 1, 1, 1] device arrays.
    DeviceTensor<int32_t> seqLensQ({spec.batch, 1, 1, 1}, {1, 1, 1, 1}, 0U, false);
    DeviceTensor<int32_t> seqLensKv({spec.batch, 1, 1, 1}, {1, 1, 1, 1}, 0U, false);
    for(int64_t b = 0; b < spec.batch && !spec.seqLensQ.empty(); ++b)
    {
        seqLensQ.set(b, 0, 0, 0, spec.seqLensQ[static_cast<size_t>(b)]);
    }
    for(int64_t b = 0; b < spec.batch && !spec.seqLensKv.empty(); ++b)
    {
        seqLensKv.set(b, 0, 0, 0, spec.seqLensKv[static_cast<size_t>(b)]);
    }
    seqLensQ.upload();
    seqLensKv.upload();
    // The Philox seed and offset: INT64 device values, or host values given at execute.
    DeviceTensor<int64_t> dropoutSeed({1, 1, 1, 1}, {1, 1, 1, 1}, 0U, false);
    DeviceTensor<int64_t> dropoutOffset({1, 1, 1, 1}, {1, 1, 1, 1}, 0U, false);
    dropoutSeed.set(0, 0, 0, 0, static_cast<int64_t>(spec.dropoutSeed));
    dropoutOffset.set(0, 0, 0, 0, static_cast<int64_t>(spec.dropoutOffset));
    dropoutSeed.upload();
    dropoutOffset.upload();
    auto hostSeed64 = static_cast<int64_t>(spec.dropoutSeed);
    auto hostOffset64 = static_cast<int64_t>(spec.dropoutOffset);
    auto hostSeed32 = static_cast<int32_t>(spec.dropoutSeed);
    auto hostOffset32 = static_cast<int32_t>(spec.dropoutOffset);
    for(const auto& [present, uid, device, dataType, host64, host32] :
        {std::tuple{spec.withDropoutSeed,
                    FLYDSL_SDPA_RDNA_DROPOUT_SEED_UID,
                    dropoutSeed.device(),
                    spec.dropoutSeedDataType.value_or(DataType::INT64),
                    &hostSeed64,
                    &hostSeed32},
         std::tuple{spec.withDropoutOffset,
                    FLYDSL_SDPA_RDNA_DROPOUT_OFFSET_UID,
                    dropoutOffset.device(),
                    spec.dropoutOffsetDataType.value_or(DataType::INT64),
                    &hostOffset64,
                    &hostOffset32}})
    {
        if(!present)
        {
            continue;
        }
        void* host
            = dataType == DataType::INT32 ? static_cast<void*>(host32) : static_cast<void*>(host64);
        buffers.push_back({uid, spec.passByValueTensors.count(uid) != 0 ? host : device});
    }
    if(!spec.seqLensQ.empty() && !spec.omitSeqLenQ)
    {
        buffers.push_back({FLYDSL_SDPA_RDNA_SEQ_LEN_Q_UID, seqLensQ.device()});
    }
    if(!spec.seqLensKv.empty())
    {
        buffers.push_back({FLYDSL_SDPA_RDNA_SEQ_LEN_KV_UID, seqLensKv.device()});
    }

    // A decode launch with more than one KV split writes its partials to workspace: exactly
    // the size the engine reports, so a launch that writes past it fails the case.
    const auto workspaceBytes = handler.workspaceBytes(fixture.context(), *bound, *kernel);
    const GuardedWorkspace workspace(workspaceBytes);
    // The zero bias, at the workspace's end, past what the launch writes itself: zeroed by the
    // launch, so the canary there must be gone.
    const bool readsZeroBias = zeroBias && forced == nullptr;
    if(launches > 1 && !readsZeroBias)
    {
        workspace.fill(repeatLaunchFill(0));
    }
    workspace.poisonForTheZeroBias(readsZeroBias);
    struct CapturedLaunch
    {
        hipStream_t stream = nullptr;
        hipGraph_t graph = nullptr;
        hipGraphExec_t executable = nullptr;
        ~CapturedLaunch()
        {
            if(executable != nullptr)
            {
                (void)hipGraphExecDestroy(executable);
            }
            if(graph != nullptr)
            {
                (void)hipGraphDestroy(graph);
            }
            if(stream != nullptr)
            {
                (void)hipStreamDestroy(stream);
            }
        }
    } captured;
    Handle handle;
    if(captureReplay)
    {
        ASSERT_EQ(hipSuccess, hipStreamCreate(&captured.stream));
        handle.setStream(captured.stream);
    }
    // The workspace starts as NaN in every dtype (0xFF bytes), written on the launch's own
    // stream, so what a rebase or split reads before writing shows in the answer.
    if(spec.nanWorkspace && !readsZeroBias && workspace.get() != nullptr)
    {
        ASSERT_EQ(hipSuccess,
                  hipMemsetAsync(workspace.get(), 0xFF, workspaceBytes, handle.getStream()));
        ASSERT_EQ(hipSuccess, hipGetLastError());
    }
    handler.launch(
        handle, *prepared, buffers.data(), static_cast<uint32_t>(buffers.size()), workspace.get());
    ASSERT_EQ(hipSuccess, hipDeviceSynchronize());
    if(captureReplay)
    {
        ASSERT_EQ(hipSuccess, hipStreamBeginCapture(captured.stream, hipStreamCaptureModeGlobal));
        handler.launch(handle,
                       *prepared,
                       buffers.data(),
                       static_cast<uint32_t>(buffers.size()),
                       workspace.get());
        ASSERT_EQ(hipSuccess, hipStreamEndCapture(captured.stream, &captured.graph));
        ASSERT_EQ(hipSuccess,
                  hipGraphInstantiate(&captured.executable, captured.graph, nullptr, nullptr, 0));
        launches = std::max(launches, 3);
    }
    EXPECT_EQ(workspace.overwrittenGuardBytes(), 0U)
        << "the launch wrote past the " << workspaceBytes << "-byte workspace it reported";
    workspace.expectTheZeroBiasAtTheEnd(readsZeroBias, flydsl_sdpa::zeroBiasBytes(spec.seqLenKv));
    // O and the LSE as the launch left them; packed, unpacked into the dense tensors
    // (unpackRdnaPacked, which checks on the first launch that every token no sequence owns
    // still holds the fill).
    const auto readOutputs = [&](bool checkUnowned) {
        o.readBack();
        stats.readBack();
        if(packed)
        {
            unpackRdnaPacked(spec, dv, unwritten, checkUnowned, packedOperands, o, stats);
        }
    };
    readOutputs(true);
    expectGapsUnwritten(spec, o);
    // Each further launch, on outputs and a workspace holding other bytes, gives the first
    // launch's O and LSE bit for bit: a split decode's merge reads each split's partial from
    // its own slot in split order, so a difference is a race or a read of memory the launch
    // did not write.
    std::vector<double> firstO;
    std::vector<double> firstStats;
    const auto outputValues = [&](std::vector<double>& values, std::vector<double>& lse) {
        values.clear();
        lse.clear();
        for(int64_t b = 0; b < spec.batch; ++b)
        {
            for(int64_t h = 0; h < spec.heads; ++h)
            {
                for(int64_t s = 0; s < spec.seqLenQ; ++s)
                {
                    for(int64_t e = 0; e < dv; ++e)
                    {
                        values.push_back(o.at(b, h, s, e));
                    }
                    lse.push_back(stats.at(b, h, s, 0));
                }
            }
        }
    };
    if(launches > 1)
    {
        outputValues(firstO, firstStats);
    }
    for(int launch = 1; launch < launches; ++launch)
    {
        const auto fill = repeatLaunchFill(launch);
        if(packed)
        {
            packedOperands.o->fillDeviceBytes(fill);
            packedOperands.stats->fillDeviceBytes(fill);
        }
        else
        {
            o.fillDeviceBytes(fill);
            stats.fillDeviceBytes(fill);
        }
        if(!readsZeroBias)
        {
            workspace.fill(fill);
        }
        if(captureReplay && rngDump.has_value())
        {
            rngDump->fillWith(std::numeric_limits<float>::quiet_NaN());
        }
        if(captureReplay)
        {
            ASSERT_EQ(hipSuccess, hipGraphLaunch(captured.executable, captured.stream));
        }
        else
        {
            handler.launch(handle,
                           *prepared,
                           buffers.data(),
                           static_cast<uint32_t>(buffers.size()),
                           workspace.get());
        }
        ASSERT_EQ(hipSuccess, hipDeviceSynchronize());
        EXPECT_EQ(workspace.overwrittenGuardBytes(), 0U)
            << "replay wrote past the reported workspace";
        readOutputs(false);
        std::vector<double> againO;
        std::vector<double> againStats;
        outputValues(againO, againStats);
        const auto oDifference = bitwiseDifference(firstO, againO);
        const auto lseDifference
            = wantStats ? bitwiseDifference(firstStats, againStats) : BitwiseDifference{};
        EXPECT_EQ(oDifference.count + lseDifference.count, 0U)
            << "launch " << launch << " of the same inputs differs from the first in "
            << oDifference.count << " O element(s), first at flat (b, h, s, d) index "
            << oDifference.first << " (" << firstO[oDifference.first] << " then "
            << againO[oDifference.first] << "), and in " << lseDifference.count
            << " LSE element(s)";
    }

    const double scale
        = spec.scaleKind == SdpaScale::ABSENT ? 1.0 : static_cast<double>(spec.scale);
    // The RNG dump: the oracle's mask bit for bit with hipDNN's keep-rate check, and O as
    // hipDNN's CPU reference computes it with the dump as its explicit mask.
    if(rngDump.has_value())
    {
        ASSERT_FALSE(spec.withSink);
        rngDump->readBack();
        std::vector<float> dumped(dumpExtents.elements());
        for(int64_t b = 0; b < spec.batch; ++b)
        {
            for(int64_t h = 0; h < spec.heads; ++h)
            {
                for(int64_t i = 0; i < spec.seqLenQ; ++i)
                {
                    for(int64_t j = 0; j < spec.seqLenKv; ++j)
                    {
                        dumped[dumpExtents.index(b, h, i, j)]
                            = static_cast<float>(rngDump->at(b, h, i, j));
                    }
                }
            }
        }
        const float p = spec.dropoutProbability.value_or(0.0F);
        expectRngDumpIsTheOracleMask(dumped, dumpExtents, p, spec.dropoutSeed, spec.dropoutOffset);
        RngDumpReferenceProblem reference;
        reference.extents = dumpExtents;
        reference.kvHeads = spec.kvHeads;
        reference.valueHeads = valueHeads;
        reference.headDim = d;
        reference.headDimV = dv;
        reference.scale = static_cast<float>(scale);
        reference.p = p;
        reference.leftBound = left;
        reference.rightBound = right;
        reference.topLeft = !alignBottomRight;
        // Padded or packed, each sequence's own lengths: a packed graph is the dense padded
        // one (hipDNN's executors run it so, RaggedSdpaDensify.hpp), and its dump the dense
        // graph's. The rows past a packed slot are no outputs; the reference holds 0 there.
        if(padded || packed)
        {
            for(int64_t b = 0; b < spec.batch; ++b)
            {
                reference.seqLensQ.push_back(static_cast<int32_t>(lengthQ(b)));
                reference.seqLensKv.push_back(static_cast<int32_t>(lengthKv(b)));
            }
        }
        expectOutputIsTheReferenceUnderTheDumpAndBias(
            reference,
            dumped,
            qAt,
            kAt,
            vAt,
            spec.withBias ? std::optional<decltype(biasAt)>(biasAt) : std::nullopt,
            [&](int64_t b, int64_t h, int64_t s, int64_t e) {
                return packed && s >= slotQ(b)
                           ? 0.0
                           : static_cast<double>(static_cast<float>(o.at(b, h, s, e)));
            },
            absoluteTolerance);
    }
    const int64_t group = spec.heads / spec.kvHeads;
    // Dropout (TEST-LOCAL ORACLE, FlydslSdpaPhiloxOracle.hpp, until hipDNN's reference serves
    // it): a key's probability is kept with its Philox bit and scaled by 1 / (1 - p) in O;
    // the softmax's normaliser and the LSE stay undropped.
    const float dropoutP = spec.dropoutProbability.value_or(0.0F);
    const bool drops = dropoutP > 0.0F;
    const auto dropThreshold = flydsl_sdpa::dropoutThreshold(dropoutP);
    const double dropScale = drops ? static_cast<double>(flydsl_sdpa::dropoutScale(dropoutP)) : 1.0;
    const auto keeps = [&](int64_t b, int64_t h, int64_t i, int64_t j) {
        return !drops
               || philox_oracle::keeps(spec.dropoutSeed,
                                       spec.dropoutOffset,
                                       philox_oracle::MaskCoordinates{
                                           b, h, i, j, spec.heads, spec.seqLenQ, spec.seqLenKv},
                                       dropThreshold);
    };

    double worst = 0.0;
    std::string where;
    double worstLse = 0.0;
    std::string whereLse;
    SdpaMeanBias meanBias;
    std::vector<double> scores(static_cast<size_t>(spec.seqLenKv));
    for(int64_t b = 0; b < spec.batch; ++b)
    {
        for(int64_t h = 0; h < spec.heads; ++h)
        {
            const int64_t kvHead = h / group;
            const int64_t vHead = h / (spec.heads / valueHeads);
            for(int64_t s = 0; s < spec.seqLenQ; ++s)
            {
                if(s >= lengthQ(b))
                {
                    // A padded row: O = 0 and LSE = -inf exactly, sink objects included,
                    // hipDNN's reference contract (RDNA kernel modification 28, aiw 10). A
                    // packed graph's rows past a sequence's slot are not outputs; packed with
                    // lengths, the slot's rows past the length are none either (modification
                    // 37: unwritten, which readOutputs checks) and read as padded rows here.
                    if(s >= slotQ(b))
                    {
                        continue;
                    }
                    checkPaddedRow(
                        b, h, s, dv, wantStats, o, stats, worst, where, worstLse, whereLse);
                    continue;
                }
                const auto [sum, lseShift, sinkLogit, hasKeys] = computeRowSoftmax(
                    spec, b, h, kvHead, s, d, scale, isMasked, qAt, kAt, biasAt, sinkAt, scores);
                if(wantStats)
                {
                    updateWorstLseRow(spec.withSink,
                                      hasKeys,
                                      lseShift,
                                      sum,
                                      sinkLogit,
                                      stats.at(b, h, s, 0),
                                      b,
                                      h,
                                      s,
                                      worstLse,
                                      whereLse);
                }
                for(int64_t e = 0; e < dv; ++e)
                {
                    double expected = 0.0;
                    // Keys past the batch's length, and keys the mask removes, are never read
                    // (hipDNN's references, SEM-027), so whatever a packed slot or V holds
                    // there stays out of O.
                    for(int64_t j = 0; j < lengthKv(b); ++j)
                    {
                        if(!isMasked(b, s, j) && keeps(b, h, s, j))
                        {
                            expected += scores[static_cast<size_t>(j)] * vAt(b, vHead, j, e);
                        }
                    }
                    expected = hasKeys ? expected * dropScale / sum : 0.0;
                    updateWorstOutputElement(spec.exposeDropoutMask,
                                             hasKeys,
                                             o.at(b, h, s, e),
                                             expected,
                                             b,
                                             h,
                                             s,
                                             e,
                                             meanBias,
                                             worst,
                                             where);
                }
            }
        }
    }
    EXPECT_LE(worst, absoluteTolerance) << where;
    // LSE is computed in f32 from f32 accumulators, so it is far tighter than O.
    EXPECT_LE(worstLse, 1e-3) << whereLse;
    EXPECT_EQ(meanBias.failure(spec.meanBiasBound), "");

    // A sink, or a scale that needs scaled scores, against hipDNN's CPU reference as well
    // (FLOAT [1, Hq, 1, 1], SEM-022): with the bias, the band and padding the graph has. And
    // packed slots with every length inside its slot (PyTorch's seqused_k), which hipDNN's
    // executors run as the dense padded graph (RaggedSdpaDensify.hpp: the slots unpacked, the
    // lengths the graph's own, a length past its slot an error): the reference then sees the
    // dense tensors this harness packed from, slot tails included. Not other packed graphs,
    // dropped or NaN: their forms are checked above.
    maybeCrossCheckWithCpuReference(spec,
                                    packed,
                                    padded,
                                    alignBottomRight,
                                    drops,
                                    expectsNan,
                                    wantStats,
                                    valueHeads,
                                    d,
                                    dv,
                                    scale,
                                    left,
                                    right,
                                    absoluteTolerance,
                                    slotQ,
                                    slotKv,
                                    lengthQ,
                                    lengthKv,
                                    qAt,
                                    kAt,
                                    vAt,
                                    biasAt,
                                    sinkAt,
                                    o,
                                    stats);
}

// P is rounded to the input dtype before the second product, so bf16's 8-bit mantissa
// sets its budget; f16's 11 bits allow an order of magnitude less.
constexpr double BF16_TOLERANCE = 3e-2;
constexpr double F16_TOLERANCE = 4e-3;
// Exact f32 (prefill kernel modification 34): f32 products and accumulation, P in f32, so the
// error is the accumulation's and exp2's, about 1e-6 on these values.
constexpr double F32_TOLERANCE = 1e-5;

TEST(TestGpuFlydslSdpaRdnaDispatch, ComputesBf16Bshd)
{
    SKIP_IF_NO_DEVICES();
    const SdpaGraphSpec spec;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, ComputesF16BhsdAtHeadDim128)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.dataType = DataType::HALF;
    spec.layout = SdpaLayout::BHSD;
    spec.headDim = 128;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, ComputesCausalGroupedQueryAttentionAtARaggedLength)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.dataType = DataType::HALF;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 77;
    spec.seqLenKv = 77;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, ComputesBottomRightCausalCrossAttention)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.headDim = 128;
    spec.seqLenQ = 64;
    spec.seqLenKv = 300;
    spec.kvHeads = 2;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, ComputesTheDeprecatedCausalBooleanAtABottomRightAlignment)
{
    // causal_mask with diagonal_alignment BOTTOM_RIGHT is bottom-right causal, so with fewer
    // queries than keys each row sees Skv - Sq more keys than top-left would give it.
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.seqLenQ = 64;
    spec.seqLenKv = 300;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.deprecatedCausalTopLeft = true;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, ComputesSingleTokenDecodeOverALongCache)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.dataType = DataType::HALF;
    spec.seqLenQ = 1;
    spec.seqLenKv = 513;
    spec.kvHeads = 1;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, ReadsARuntimeScaleAtExecute)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.dataType = DataType::HALF;
    spec.scaleKind = SdpaScale::RUNTIME_TENSOR;
    spec.scale = 0.07F;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
}

/**
 * Zero and negative softmax scales on one RDNA-family engine, against the harness's double
 * reference and, for every case but dropout and packed sequences, hipDNN's CPU reference: a
 * causal mask, a band, the graph's own bias, a sink, padding, packed sequences and dropout
 * (its keep mask bit for bit through the RNG dump); on the decode engine, a long cache across
 * several splits. At zero every kept key weighs the same (O the mean of V over them, the LSE
 * the log of their count); a negative scale reverses the scores' order. The RDNA prefill and
 * decode engines run these on their bias objects with a zero bias, the aiw engine on its plain
 * ones. Small shapes, in the comprehensive tier; TestGpuFlydslSdpaCdnaDispatch runs the
 * standard-tier case on the CDNA objects.
 */
void expectZeroAndNegativeScalesMatchTheReference(RdnaFamily family)
{
    const auto run = [family](const SdpaGraphSpec& spec) {
        if(spec.dataType == DataType::HALF)
        {
            expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE, family);
        }
        else
        {
            expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
                spec, BF16_TOLERANCE, family);
        }
    };
    std::vector<std::pair<std::string, SdpaGraphSpec>> cases;
    if(family == RdnaFamily::DECODE)
    {
        SdpaGraphSpec spec;
        spec.headDim = 128;
        spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
        spec.batch = 1;
        spec.heads = 8;
        spec.kvHeads = 2;
        spec.seqLenQ = 1;
        spec.seqLenKv = 2100;
        spec.stats = SdpaStats::LSE;
        cases.emplace_back("AcrossSplits", spec);
        auto sink = spec;
        sink.headDim = 64;
        sink.withSink = true;
        cases.emplace_back("WithASinkAcrossSplits", sink);
        auto biased = spec;
        biased.withBias = true;
        cases.emplace_back("WithItsOwnBiasAcrossSplits", biased);
        auto padded = spec;
        padded.batch = 3;
        setPadding(padded, {1, 1, 0}, {2100, 700, 33});
        cases.emplace_back("PaddedAcrossSplits", padded);
    }
    else
    {
        SdpaGraphSpec base;
        base.heads = 4;
        base.kvHeads = 2;
        base.seqLenQ = 77;
        base.seqLenKv = 77;
        base.stats = SdpaStats::LSE;
        auto causal = base;
        causal.mask = SdpaMask::TOP_LEFT_CAUSAL;
        cases.emplace_back("Causal", causal);
        auto band = base;
        band.mask = SdpaMask::SLIDING_WINDOW;
        band.leftBound = 16;
        cases.emplace_back("Band", band);
        auto biased = base;
        biased.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
        biased.withBias = true;
        // An f32 bias as every family reads it: the aiw objects read its rows 8 keys at a
        // time from a 32-byte base, so a row pitch that is a multiple of 8.
        biased.seqLenKv = 80;
        biased.alignment[FLYDSL_SDPA_RDNA_BIAS_UID] = 32;
        cases.emplace_back("ItsOwnBias", biased);
        auto sink = base;
        sink.heads = 8;
        sink.mask = SdpaMask::TOP_LEFT_CAUSAL;
        sink.withSink = true;
        cases.emplace_back("Sink", sink);
        auto padded = base;
        padded.batch = 3;
        setPadding(padded, {77, 30, 0}, {77, 50, 20});
        cases.emplace_back("Padded", padded);
        auto packed = base;
        packed.batch = 3;
        setPacked(packed, {77, 30, 1}, {77, 50, 20});
        cases.emplace_back("Packed", packed);
        // The RDNA dropout objects are gfx11-generic; gfx12 drops on the aiw objects.
        if(family == RdnaFamily::AIW
           || packedArchDeviceProperties().gcnArchName.rfind("gfx11", 0) == 0)
        {
            SdpaGraphSpec dropout;
            dropout.dataType = DataType::HALF;
            dropout.heads = 4;
            dropout.kvHeads = 2;
            dropout.seqLenQ = 40;
            dropout.seqLenKv = 70;
            dropout.stats = SdpaStats::LSE;
            setDropoutWithRngDump(dropout, 0.25F, 0x0123456789ABCDEFULL, 99U);
            cases.emplace_back("DropoutWithItsRngDump", dropout);
        }
    }
    for(const float scale : {0.0F, -0.3F})
    {
        for(auto [name, spec] : cases)
        {
            SCOPED_TRACE(name + " at scale " + std::to_string(scale));
            spec.scale = scale;
            run(spec);
        }
    }
    // A scale far enough below zero to reverse the order sharply, its constant-tensor form,
    // and a subnormal one (which a raw-score object would flush to zero).
    auto spec = cases.front().second;
    for(const float scale : {-2.0F, 1.0e-40F})
    {
        SCOPED_TRACE("first case at scale " + std::to_string(scale));
        spec.scale = scale;
        run(spec);
    }
    spec.scaleKind = SdpaScale::CONSTANT_TENSOR;
    spec.scale = -0.5F;
    SCOPED_TRACE("first case at a constant scale tensor of -0.5");
    run(spec);
}

/// The comprehensive (nightly) tier's RDNA dispatch cases: the remainders of the tests whose
/// standard-tier case keeps one point of a sweep (HoldsAotritonsBoundAtScale1Point2,
/// DropsThroughABias, DropsTheOraclesMaskBitForBit, DropsTheDenseMaskUnderPadding,
/// DropsPackedSequencesWithTheDenseMask, AddsASinkFarAboveTheScores and the MLA shapes), cases
/// whose standard-tier sibling runs the same check on another family or form
/// (ServesZeroAndNegativeScales, AppliesALeftOnlyWindowWithTheNonCausalObject and the frontend
/// lane's LeftOnlyWindow cases), and the dispatch cases beside a feature's standard one that
/// take half a second or more in CI (each feature keeps one TestGpuFlydslSdpaRdnaDispatch
/// case, and the frontend lanes keep theirs; COVERAGE.md lists the families).
/// TestGpuFlydslSdpaObjects selects one object per form (OnePerForm) in the standard tier;
/// dropout and head_dim are not form axes, so it does not launch every dropout object.
class TestGpuFlydslSdpaRdnaComprehensiveTier : public ::testing::TestWithParam<int>
{
};

INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuFlydslSdpaRdnaComprehensiveTier,
                         ::testing::Values(0),
                         [](const ::testing::TestParamInfo<int>&) { return std::string("Sweep"); });

/// The comprehensive (nightly) tier's aiw dispatch cases: the remainders of the tests whose
/// standard-tier case keeps one point of a sweep, and the zero-scale, float-sink and
/// padded-bias checks, whose standard-tier case runs on the CDNA objects
/// (TestGpuFlydslSdpaCdnaDispatch). TestGpuFlydslSdpaObjects launches one object per aiw form
/// (OnePerForm) in the standard tier.
class TestGpuFlydslSdpaAiwComprehensiveTier : public ::testing::TestWithParam<int>
{
};

INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuFlydslSdpaAiwComprehensiveTier,
                         ::testing::Values(0),
                         [](const ::testing::TestParamInfo<int>&) { return std::string("Sweep"); });

TEST_P(TestGpuFlydslSdpaRdnaComprehensiveTier, ServesZeroAndNegativeScales)
{
    SKIP_IF_NO_DEVICES();
    expectZeroAndNegativeScalesMatchTheReference(RdnaFamily::PREFILL);
}

TEST_P(TestGpuFlydslSdpaRdnaComprehensiveTier, DecodesZeroAndNegativeScalesAcrossSplits)
{
    SKIP_IF_NO_DEVICES();
    expectZeroAndNegativeScalesMatchTheReference(RdnaFamily::DECODE);
}

TEST_P(TestGpuFlydslSdpaAiwComprehensiveTier, ServesZeroAndNegativeScales)
{
    SKIP_IF_NO_DEVICES();
    expectZeroAndNegativeScalesMatchTheReference(RdnaFamily::AIW);
}

/**
 * AOTriton's test_large_bf16_nan_values on one RDNA-family engine: every Q, K and V element
 * 133,120, so each raw score is head_dim * 133,120^2 (2.8e11 at head_dim 16) and every key
 * weighs the same: O is V, 133,120 exactly. An object that exponentiates
 * fma(s, c, -fl(c * m)) keeps the rounding error of c * m, about 2,000 there, in the max
 * key's exponent: exp2 overflows and O is inf * 0 = NaN (prefill kernel modification 35 takes
 * s - m first). AOTriton's shape, several keys, causal, and on the prefill engine f32 (no LSE:
 * a natural-log LSE near 3.5e10 holds no f32 digits below 2,048); at 133,120 and at 132,096,
 * where c * m rounds the other way.
 */
void expectLargeBf16ScoresFinite(RdnaFamily family, float value)
{
    SCOPED_TRACE("every element " + std::to_string(value));
    SdpaGraphSpec base;
    base.batch = 1;
    base.heads = 1;
    base.kvHeads = 1;
    base.seqLenQ = 1;
    base.seqLenKv = 1;
    base.headDim = family == RdnaFamily::PREFILL ? 16 : 64;
    base.scale = 0.125F;
    base.inputValue = value;
    // O is exactly V's value; anything but a correct softmax misses it by orders of magnitude.
    constexpr double TOLERANCE = 1.0;
    using Bf16 = hipdnn_data_sdk::types::bfloat16;
    {
        SCOPED_TRACE("one query, one key");
        expectSdpaMatchesReference<Bf16>(base, TOLERANCE, family);
    }
    {
        SCOPED_TRACE("head_dim 64, 77 queries and keys");
        auto spec = base;
        spec.headDim = 64;
        spec.seqLenQ = 77;
        spec.seqLenKv = 77;
        expectSdpaMatchesReference<Bf16>(spec, TOLERANCE, family);
    }
    {
        SCOPED_TRACE("head_dim 128, causal, 300 queries and keys");
        auto spec = base;
        spec.headDim = 128;
        spec.heads = 2;
        spec.kvHeads = 2;
        spec.seqLenQ = family == RdnaFamily::DECODE ? 4 : 300;
        spec.seqLenKv = 300;
        spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
        expectSdpaMatchesReference<Bf16>(spec, TOLERANCE, family);
    }
    if(family == RdnaFamily::DECODE)
    {
        SCOPED_TRACE("one query over 2,100 keys, split");
        auto spec = base;
        spec.heads = 8;
        spec.kvHeads = 2;
        spec.seqLenKv = 2100;
        expectSdpaMatchesReference<Bf16>(spec, TOLERANCE, family);
    }
    if(family == RdnaFamily::PREFILL)
    {
        // 32 keys: 1/l is exact at a power of two, so f32's own budget holds O to V exactly.
        SCOPED_TRACE("f32, head_dim 64");
        auto spec = base;
        spec.dataType = DataType::FLOAT;
        spec.headDim = 64;
        spec.seqLenQ = 32;
        spec.seqLenKv = 32;
        expectSdpaMatchesReference<float>(spec, F32_TOLERANCE, family);
    }
}

TEST(TestGpuFlydslSdpaRdnaDispatch, KeepsLargeBf16ScoresFinite)
{
    SKIP_IF_NO_DEVICES();
    for(const float value : {133120.0F, 132096.0F})
    {
        expectLargeBf16ScoresFinite(RdnaFamily::PREFILL, value);
    }
}

TEST(TestGpuFlydslSdpaRdnaDispatch, DecodesLargeBf16ScoresFinite)
{
    SKIP_IF_NO_DEVICES();
    for(const float value : {133120.0F, 132096.0F})
    {
        expectLargeBf16ScoresFinite(RdnaFamily::DECODE, value);
    }
}

TEST(TestGpuFlydslSdpaAiwDispatch, KeepsLargeBf16ScoresFinite)
{
    SKIP_IF_NO_DEVICES();
    for(const float value : {133120.0F, 132096.0F})
    {
        expectLargeBf16ScoresFinite(RdnaFamily::AIW, value);
    }
}

/// The points of expectAotritonBoundAtScale1Point2 a case runs: every one, the standard tier's
/// (bf16, head_dim 64 with both masks and head_dim 256 without one), or the rest.
enum class AotritonSlice
{
    EVERY,
    STANDARD,
    REMAINDER,
};

bool inStandardAotritonSlice(int64_t headDim, DataType dataType, SdpaMask mask)
{
    return dataType == DataType::BFLOAT16
           && (headDim == 64 || (headDim == 256 && mask == SdpaMask::NONE));
}

/**
 * AOTriton's test_sm_scale_magnitude on one RDNA-family engine at the head dims it serves of
 * the test's 64, 256 and 512: B 1, H 4, BSHD, N(0, 1) inputs, scale 1.2, (289 x 289, no mask)
 * and (289 x 400, top-left causal), held to its absolute bound on O against the harness's
 * double reference: 0.03 in bf16, 0.01 in f16. At scale 1.2 the softmax is sharp, its max key's
 * probability 1; an exponent off at the max key moves O by a whole bf16 step.
 */
void expectAotritonBoundAtScale1Point2(RdnaFamily family, AotritonSlice slice)
{
    SdpaGraphSpec base;
    base.batch = 1;
    base.heads = 4;
    base.kvHeads = 4;
    base.layout = SdpaLayout::BSHD;
    base.scale = 1.2F;
    base.normalInputs = true;
    std::vector<int64_t> headDims{64, 256};
    if(family == RdnaFamily::DECODE)
    {
        headDims.push_back(512);
    }
    for(const int64_t headDim : headDims)
    {
        for(const auto dataType : {DataType::BFLOAT16, DataType::HALF})
        {
            for(const auto& [seqLenKv, mask] : {std::pair{int64_t{289}, SdpaMask::NONE},
                                                std::pair{int64_t{400}, SdpaMask::TOP_LEFT_CAUSAL}})
            {
                if(slice != AotritonSlice::EVERY
                   && inStandardAotritonSlice(headDim, dataType, mask)
                          != (slice == AotritonSlice::STANDARD))
                {
                    continue;
                }
                SCOPED_TRACE("head_dim " + std::to_string(headDim)
                             + (dataType == DataType::HALF ? " f16" : " bf16") + " 289x"
                             + std::to_string(seqLenKv)
                             + (mask == SdpaMask::NONE ? " no mask" : " top-left causal"));
                auto spec = base;
                spec.headDim = headDim;
                spec.dataType = dataType;
                spec.seqLenQ = 289;
                spec.seqLenKv = seqLenKv;
                spec.mask = mask;
                if(dataType == DataType::HALF)
                {
                    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, 0.01, family);
                }
                else
                {
                    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
                        spec, 0.03, family);
                }
            }
        }
    }
}

TEST(TestGpuFlydslSdpaRdnaDispatch, HoldsAotritonsBoundAtScale1Point2)
{
    SKIP_IF_NO_DEVICES();
    expectAotritonBoundAtScale1Point2(RdnaFamily::PREFILL, AotritonSlice::STANDARD);
}

TEST_P(TestGpuFlydslSdpaRdnaComprehensiveTier, HoldsAotritonsBoundAtScale1Point2InF16AndCausalAt256)
{
    SKIP_IF_NO_DEVICES();
    expectAotritonBoundAtScale1Point2(RdnaFamily::PREFILL, AotritonSlice::REMAINDER);
}

TEST_P(TestGpuFlydslSdpaRdnaComprehensiveTier, DecodesWithinAotritonsBoundAtScale1Point2)
{
    SKIP_IF_NO_DEVICES();
    expectAotritonBoundAtScale1Point2(RdnaFamily::DECODE, AotritonSlice::EVERY);
}

TEST(TestGpuFlydslSdpaAiwDispatch, HoldsAotritonsBoundAtScale1Point2)
{
    SKIP_IF_NO_DEVICES();
    expectAotritonBoundAtScale1Point2(RdnaFamily::AIW, AotritonSlice::STANDARD);
}

TEST_P(TestGpuFlydslSdpaAiwComprehensiveTier, HoldsAotritonsBoundAtScale1Point2InF16AndCausalAt256)
{
    SKIP_IF_NO_DEVICES();
    expectAotritonBoundAtScale1Point2(RdnaFamily::AIW, AotritonSlice::REMAINDER);
}

/// The values expectUnseenValuesStayOutOfO plants at the keys no row sees: NaN, +inf and -inf,
/// NaN alone, or the two infinities.
enum class UnseenValues
{
    EVERY,
    NAN_ONLY,
    INFINITIES,
};

/// The shapes of expectOUnbiasedOverOneSignedValues a case runs.
enum class OneSignedShapes
{
    EVERY,
    BF16_NO_MASK, // the pre-merge shape: a truncated P fails it, O 2.8e-3 low
    EVERY_OTHER,
    AIW_STANDARD, // bf16 without a mask, and bf16 with dropout
    AIW_REMAINDER, // every shape AIW_STANDARD leaves out
};

/**
 * AOTriton's test_common_mistakes[one_signed_values] (its lesson 16; AOTriton #259 and #266) on
 * one RDNA-family engine: Q, K and V drawn from U[0, 1), head_dim 128. P is never negative, so a
 * P truncated to bf16 before the second product rounds every probability down, and over a V of
 * nonzero mean O comes out about 2^-8.5 (2.8e-3) of its magnitude low; N(0, 1) values average
 * that away. O's mean signed error is held to 2^-11 of its mean magnitude in bf16 and 2^-13 in
 * f16 (aiw modification 15). Prefill: AOTriton's 143 x 579, no mask, bottom-right causal, a
 * bias and dropout; decode: 4 queries over 579 keys, causal, and one over 2,100.
 */
void expectOUnbiasedOverOneSignedValues(RdnaFamily family,
                                        OneSignedShapes shapes = OneSignedShapes::EVERY)
{
    SdpaGraphSpec base;
    base.batch = 1;
    base.heads = 4;
    base.kvHeads = 4;
    base.headDim = 128;
    base.seqLenQ = family == RdnaFamily::DECODE ? 4 : 143;
    base.seqLenKv = 579;
    base.uniformInputs = true;
    for(const auto dataType : {DataType::BFLOAT16, DataType::HALF})
    {
        base.dataType = dataType;
        base.meanBiasBound = dataType == DataType::HALF ? 0x1p-13 : 0x1p-11;
        const auto run = [dataType, family](const SdpaGraphSpec& spec) {
            if(dataType == DataType::HALF)
            {
                expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, 4e-3, family);
            }
            else
            {
                expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, 2e-2, family);
            }
        };
        const std::string dtype = dataType == DataType::HALF ? "f16" : "bf16";
        const bool bf16 = dataType == DataType::BFLOAT16;
        const bool aiwStandard = shapes == OneSignedShapes::AIW_STANDARD;
        const bool preMerge = shapes == OneSignedShapes::BF16_NO_MASK || aiwStandard;
        if(shapes == OneSignedShapes::EVERY || preMerge == bf16)
        {
            SCOPED_TRACE(dtype + ", no mask");
            run(base);
        }
        if(shapes == OneSignedShapes::BF16_NO_MASK || (aiwStandard && !bf16))
        {
            continue;
        }
        if(!aiwStandard)
        {
            SCOPED_TRACE(dtype + ", bottom-right causal");
            auto spec = base;
            spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
            run(spec);
        }
        if(family != RdnaFamily::DECODE)
        {
            if(!aiwStandard)
            {
                // A bias in the query's dtype (aiw's f32 mask needs a 32-byte base the
                // harness does not declare), over 576 keys: the aiw objects read the bias's
                // rows 8 keys at a time, so each row must start on an 8-element boundary.
                SCOPED_TRACE(dtype + ", a bias in the query's dtype, 576 keys");
                auto spec = base;
                spec.withBias = true;
                spec.biasDataType = dataType;
                spec.seqLenKv = 576;
                run(spec);
            }
            // gfx12's 16-bit dropout is aiw's alone (the prefill engine drops f32 there).
            const bool dropoutRuns
                = family == RdnaFamily::AIW
                  || packedArchDeviceProperties().gcnArchName.rfind("gfx12", 0) != 0;
            const bool skippedRemainder = shapes == OneSignedShapes::AIW_REMAINDER && bf16;
            if(dropoutRuns && !skippedRemainder)
            {
                SCOPED_TRACE(dtype + ", dropout 0.2");
                auto spec = base;
                setDropout(spec, 0.2F);
                run(spec);
            }
        }
        if(family == RdnaFamily::DECODE)
        {
            SCOPED_TRACE(dtype + ", one query over 2,100 keys, split");
            auto spec = base;
            spec.heads = 8;
            spec.kvHeads = 2;
            spec.seqLenQ = 1;
            spec.seqLenKv = 2100;
            run(spec);
        }
    }
}

TEST(TestGpuFlydslSdpaRdnaDispatch, KeepsOUnbiasedOverOneSignedValues)
{
    SKIP_IF_NO_DEVICES();
    expectOUnbiasedOverOneSignedValues(RdnaFamily::PREFILL, OneSignedShapes::BF16_NO_MASK);
}

TEST_P(TestGpuFlydslSdpaRdnaComprehensiveTier, KeepsOUnbiasedOverOneSignedValues)
{
    SKIP_IF_NO_DEVICES();
    expectOUnbiasedOverOneSignedValues(RdnaFamily::PREFILL, OneSignedShapes::EVERY_OTHER);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, DecodesOUnbiasedOverOneSignedValues)
{
    SKIP_IF_NO_DEVICES();
    expectOUnbiasedOverOneSignedValues(RdnaFamily::DECODE);
}

TEST(TestGpuFlydslSdpaAiwDispatch, KeepsOUnbiasedOverOneSignedValues)
{
    SKIP_IF_NO_DEVICES();
    expectOUnbiasedOverOneSignedValues(RdnaFamily::AIW, OneSignedShapes::AIW_STANDARD);
}

TEST_P(TestGpuFlydslSdpaAiwComprehensiveTier, KeepsOUnbiasedOverOneSignedValues)
{
    SKIP_IF_NO_DEVICES();
    expectOUnbiasedOverOneSignedValues(RdnaFamily::AIW, OneSignedShapes::AIW_REMAINDER);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, ABiasObjectTakesANegativeRuntimeScale)
{
    // A runtime scale is read after the object is chosen: a bias object (the graph's own bias
    // here) scales first, so it takes a negative one; the plain objects refuse it
    // (RefusesANonPositiveRuntimeScaleAtLaunch).
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    spec.withBias = true;
    spec.scaleKind = SdpaScale::RUNTIME_TENSOR;
    spec.scale = -0.3F;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaAiwDispatch, TakesANegativeRuntimeScaleOnAPlainObject)
{
    // Every aiw object scales first, so a plain one takes a negative runtime scale too.
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    spec.scaleKind = SdpaScale::RUNTIME_TENSOR;
    spec.scale = -0.3F;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, WritesTheLogSumExpOfEachRow)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.dataType = DataType::HALF;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 150;
    spec.seqLenKv = 150;
    spec.stats = SdpaStats::LSE;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, AppliesASlidingWindowNarrowerThanATile)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.mask = SdpaMask::SLIDING_WINDOW;
    spec.leftBound = 37;
    spec.seqLenQ = 300;
    spec.seqLenKv = 300;
    spec.kvHeads = 2;
    spec.stats = SdpaStats::LSE;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, KeepsLeftBoundKeysUpToAndIncludingTheDiagonal)
{
    SKIP_IF_NO_DEVICES();
    // cuDNN's left_bound counts the diagonal key: 1 keeps the diagonal alone, so each row's
    // O is its own V row; 2 adds the key before it. Both corners, more keys than queries.
    for(const int64_t left : {int64_t{1}, int64_t{2}})
    {
        SCOPED_TRACE("left_bound " + std::to_string(left));
        SdpaGraphSpec spec;
        spec.leftBound = left;
        spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
        spec.seqLenQ = 40;
        spec.seqLenKv = 40;
        spec.stats = SdpaStats::LSE;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
        spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
        spec.seqLenKv = 72;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
    }
}

TEST(TestGpuFlydslSdpaRdnaDispatch, AppliesALeftOnlyWindowWithTheNonCausalObject)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.dataType = DataType::HALF;
    spec.leftBound = 64;
    spec.seqLenQ = 129;
    spec.seqLenKv = 129;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
}

TEST_P(TestGpuFlydslSdpaRdnaComprehensiveTier, AppliesALeftOnlyWindowAsTheCpuReferenceDoes)
{
    SKIP_IF_NO_DEVICES();
    // The cross-family case list CDNA serves (leftOnlyWindowSpecs), on the RDNA
    // prefill objects; on gfx12 the aiw objects too, but padded bottom-right (§5.9).
    for(const auto& [name, spec] : leftOnlyWindowSpecs())
    {
        SCOPED_TRACE(name);
        expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
    }
}

/**
 * SEM-027: NaN, infinity and -infinity in V at every key no row of a batch sees -- a key a
 * window or the causal side removes for every row, or one past the batch's key length -- never
 * reach O, as hipDNN's references never read such a key (unseenValueSpecs, on @p family). A P
 * of 0 times NaN or infinity is NaN, so a kernel that multiplies V there by the masked P fails
 * this: the prefill and decode objects' V descriptor spans only the keys some row of the
 * workgroup sees (kernel modification 36); the aiw objects zero V there in their masked tiles
 * (aiw modification 14). The prefill engine's exact f32 objects too.
 */
void expectUnseenValuesStayOutOfO(RdnaFamily family, UnseenValues values = UnseenValues::EVERY)
{
    const bool decode = family == RdnaFamily::DECODE;
    for(const auto& [name, base] : unseenValueSpecs(decode))
    {
        // The aiw objects decline a bottom-right window under padding or packing (§5.9); the
        // prefill objects serve those on gfx12, the top-left cases run here.
        if(family == RdnaFamily::AIW && (base.packed() || !base.seqLensQ.empty())
           && base.mask == SdpaMask::BOTTOM_RIGHT_CAUSAL)
        {
            continue;
        }
        for(const float value : {std::numeric_limits<float>::quiet_NaN(),
                                 std::numeric_limits<float>::infinity(),
                                 -std::numeric_limits<float>::infinity()})
        {
            if((values == UnseenValues::NAN_ONLY && !std::isnan(value))
               || (values == UnseenValues::INFINITIES && std::isnan(value)))
            {
                continue;
            }
            SCOPED_TRACE(name + " with " + std::to_string(value) + " at the keys no row sees");
            auto spec = base;
            spec.unseenValue = value;
            if(spec.dataType == DataType::BFLOAT16)
            {
                expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
                    spec, BF16_TOLERANCE, family);
            }
            else
            {
                expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(
                    spec, F16_TOLERANCE, family);
            }
        }
    }
    if(family != RdnaFamily::PREFILL)
    {
        return;
    }
    size_t f32CasesRun = 0;
    for(const auto& [name, base] : unseenValueSpecs())
    {
        if(name != "RightOnlyTopLeft" && name != "BothSidesBottomRight"
           && name != "LeftOnlyBottomRight")
        {
            continue;
        }
        ++f32CasesRun;
        SCOPED_TRACE("f32 " + name);
        auto spec = base;
        spec.dataType = DataType::FLOAT;
        expectSdpaMatchesReference<float>(spec, F32_TOLERANCE, family);
    }
    ASSERT_EQ(f32CasesRun, size_t{3});
}

TEST_P(TestGpuFlydslSdpaRdnaComprehensiveTier, KeepsValuesAtKeysNoRowSeesOutOfO)
{
    SKIP_IF_NO_DEVICES();
    expectUnseenValuesStayOutOfO(RdnaFamily::PREFILL);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, DecodesWithoutValuesAtKeysNoRowSees)
{
    SKIP_IF_NO_DEVICES();
    expectUnseenValuesStayOutOfO(RdnaFamily::DECODE);
}

TEST(TestGpuFlydslSdpaAiwDispatch, KeepsValuesAtKeysNoRowSeesOutOfO)
{
    SKIP_IF_NO_DEVICES();
    expectUnseenValuesStayOutOfO(RdnaFamily::AIW, UnseenValues::NAN_ONLY);
}

TEST_P(TestGpuFlydslSdpaAiwComprehensiveTier, KeepsInfinitiesAtKeysNoRowSeesOutOfO)
{
    SKIP_IF_NO_DEVICES();
    expectUnseenValuesStayOutOfO(RdnaFamily::AIW, UnseenValues::INFINITIES);
}

TEST_P(TestGpuFlydslSdpaRdnaComprehensiveTier, ServesValueHeadsOfTheirOwnAsTheCpuReferenceDoes)
{
    SKIP_IF_NO_DEVICES();
    // The cross-family V-heads case list CDNA serves (valueHeadsSpecs), on the RDNA prefill
    // objects, which take V's own group as an argument.
    for(const auto& [name, spec] : valueHeadsSpecs())
    {
        SCOPED_TRACE(name);
        expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
    }
    // Dropout, on the gfx11 twins: the dump against the oracle and O against the reference
    // run with it.
    if(packedArchDeviceProperties().gcnArchName.rfind("gfx11", 0) == 0)
    {
        auto dropping = valueHeadsSpecs().front().spec;
        setDropoutWithRngDump(dropping, 0.2F, 0x0123456789ABCDEFULL, 9U);
        expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(dropping, F16_TOLERANCE);
    }
}

TEST_P(TestGpuFlydslSdpaRdnaComprehensiveTier, ServesTheParityExtrasAsTheCpuReferenceDoes)
{
    SKIP_IF_NO_DEVICES();
    // The cross-family case list (parityExtrasSpecs), on the family that serves each here. gfx11:
    // the prefill objects (dropout on the twins, the pair tiers' bias objects), a head past 256
    // on the decode engine's wide tier. gfx12: the aiw objects serve every case (the dropout and
    // pair-with-a-bias rows are gfx11's), and a head past 256 the decode engine's wide tier too.
    const bool gfx11 = packedArchDeviceProperties().gcnArchName.rfind("gfx11", 0) == 0;
    for(const auto& [name, spec] : parityExtrasSpecs())
    {
        SCOPED_TRACE(name);
        if(gfx11 || spec.headDim > 256)
        {
            expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(
                spec, F16_TOLERANCE, spec.headDim > 256 ? RdnaFamily::DECODE : RdnaFamily::PREFILL);
        }
        if(!gfx11)
        {
            expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(
                spec, F16_TOLERANCE, RdnaFamily::AIW);
        }
    }
}

TEST(TestGpuFlydslSdpaRdnaDispatch, ReadsAndWritesRowsAtAPitchNotAMultipleOf8)
{
    SKIP_IF_NO_DEVICES();
    // The RDNA prefill matcher takes any positive row pitch from a 16-byte base, so Q's, K's,
    // V's and O's rows may start 4- or 8-byte aligned, not 16 (the CDNA and aiw objects decline
    // such pitches): served right, against hipDNN's CPU reference.
    for(const int64_t headDim : {64, 128})
    {
        SCOPED_TRACE("head_dim " + std::to_string(headDim));
        SdpaGraphSpec spec;
        // One batch: the graph builder keeps the layout's batch stride beside a pitch override.
        spec.dataType = DataType::HALF;
        spec.batch = 1;
        spec.heads = 2;
        spec.kvHeads = 2;
        spec.headDim = headDim;
        spec.seqLenQ = 70;
        spec.seqLenKv = 90;
        spec.stats = SdpaStats::LSE;
        spec.crossCheckWithCpuReference = true;
        spec.valueSequenceStride = spec.kvHeads * headDim + 4;
        spec.outputSequenceStride = spec.heads * headDim + 4;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
        // Q's and K's rows too, at 8n + 4 and 8n + 2 elements.
        spec.querySequenceStride = spec.heads * headDim + 4;
        spec.keySequenceStride = spec.kvHeads * headDim + 2;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
        spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
    }
}

TEST(TestGpuFlydslSdpaRdnaDispatch, AppliesABandToTheRightOfTheDiagonal)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.dataType = DataType::HALF;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.rightBound = 5;
    spec.seqLenQ = 200;
    spec.seqLenKv = 200;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, AppliesAWideBandWithMoreQueriesThanKeys)
{
    SKIP_IF_NO_DEVICES();
    // Bottom-right, Sq > Skv, a right bound past Skv: the band still reaches back to the
    // first rows, which a bound cut to Skv would leave keyless.
    SdpaGraphSpec spec;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.rightBound = 250;
    spec.seqLenQ = 300;
    spec.seqLenKv = 64;
    spec.stats = SdpaStats::LSE;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, ServesAValueHeadDimNarrowerThanTheQueryOne)
{
    SKIP_IF_NO_DEVICES();
    // Multi-head latent attention, un-absorbed: Q and K 192 wide, V and O 128.
    SdpaGraphSpec spec;
    spec.headDim = 192;
    spec.valueHeadDim = 128;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.heads = 4;
    spec.kvHeads = 4;
    spec.seqLenQ = 300;
    spec.seqLenKv = 300;
    spec.stats = SdpaStats::LSE;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);

    // Non-causal cross-attention with GQA, the last tile partial, in f16.
    spec.dataType = DataType::HALF;
    spec.mask = SdpaMask::NONE;
    spec.kvHeads = 2;
    spec.seqLenQ = 150;
    spec.seqLenKv = 333;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
}

// The same MLA widths over a longer cache in BHSD, and on the bias objects.
TEST_P(TestGpuFlydslSdpaRdnaComprehensiveTier,
       ServesAValueHeadDimNarrowerThanTheQueryOneOverALongerCacheAndABias)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.headDim = 192;
    spec.valueHeadDim = 128;
    spec.heads = 4;
    spec.kvHeads = 2;
    spec.stats = SdpaStats::LSE;

    // Bottom-right causal over a longer cache, BHSD.
    spec.dataType = DataType::BFLOAT16;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.layout = SdpaLayout::BHSD;
    spec.seqLenQ = 64;
    spec.seqLenKv = 257;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);

    // MLA with an additive bias, f32 and in the query's dtype, rows the bias masks whole
    // with -inf (keyless: O = 0, LSE = -inf).
    spec.withBias = true;
    spec.biasNegativeInfinityRows = true;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
    spec.biasNegativeInfinityRows = false;
    spec.biasDataType = DataType::BFLOAT16;
    spec.mask = SdpaMask::NONE;
    spec.layout = SdpaLayout::BSHD;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
}

/// A small GQA shape at Q/K head dim @p headDim and V head dim @p headDimV: a ragged last query
/// tile and more keys than queries.
SdpaGraphSpec rdnaPairSpec(int64_t headDim, int64_t headDimV)
{
    SdpaGraphSpec spec;
    spec.headDim = headDim;
    spec.valueHeadDim = headDimV;
    spec.heads = 4;
    spec.kvHeads = 2;
    spec.seqLenQ = 150;
    spec.seqLenKv = 200;
    spec.stats = SdpaStats::LSE;
    return spec;
}

TEST(TestGpuFlydslSdpaRdnaDispatch, ServesQkAndVHeadDimsThatDiffer)
{
    SKIP_IF_NO_DEVICES();
    // The pair tiers (kernel modification 32): V narrower than Q/K (MiniCPM3's 96/64), wider,
    // and on the 256 tier's head-dim pairs with its column split. Every tier's edges are in
    // Full/TestGpuFlydslSdpaRdnaFullTier.
    auto narrower = rdnaPairSpec(96, 64);
    narrower.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(narrower, BF16_TOLERANCE);
    auto wider = rdnaPairSpec(64, 128);
    wider.dataType = DataType::HALF;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(wider, F16_TOLERANCE);
    auto wide = rdnaPairSpec(200, 136);
    wide.mask = SdpaMask::TOP_LEFT_CAUSAL;
    wide.layout = SdpaLayout::BHSD;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(wide, BF16_TOLERANCE);
}

class TestGpuFlydslSdpaRdnaFullTier : public ::testing::TestWithParam<int>
{
};

TEST_P(TestGpuFlydslSdpaRdnaFullTier, ServesQkAndVHeadDimsThatDiffer)
{
    SKIP_IF_NO_DEVICES();
    // Each pair tier's edges, both ways, in both dtypes and with and without a causal bound,
    // then padded batches (one with no keys) and packed sequences once each.
    const std::vector<std::pair<int64_t, int64_t>> pairs{{8, 64},
                                                         {64, 8},
                                                         {72, 128},
                                                         {128, 72},
                                                         {96, 64},
                                                         {136, 256},
                                                         {256, 136},
                                                         {200, 128},
                                                         {248, 256}};
    for(const auto& [headDim, headDimV] : pairs)
    {
        for(const auto mask : {SdpaMask::NONE, SdpaMask::BOTTOM_RIGHT_CAUSAL})
        {
            SCOPED_TRACE(std::to_string(headDim) + "/" + std::to_string(headDimV) + " mask "
                         + std::to_string(static_cast<int>(mask)));
            auto spec = rdnaPairSpec(headDim, headDimV);
            spec.mask = mask;
            expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
            spec.dataType = DataType::HALF;
            expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
        }
    }
    {
        SCOPED_TRACE("padded 96/64, a batch with no keys");
        auto padded = rdnaPairSpec(96, 64);
        padded.batch = 2;
        padded.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
        setPadding(padded, {150, 120}, {200, 0});
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(padded, BF16_TOLERANCE);
    }
    {
        SCOPED_TRACE("packed 64/128");
        auto packed = rdnaPairSpec(64, 128);
        packed.batch = 3;
        setPacked(packed, {150, 77, 0}, {200, 63, 120});
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(packed, BF16_TOLERANCE);
    }
}

INSTANTIATE_TEST_SUITE_P(Full,
                         TestGpuFlydslSdpaRdnaFullTier,
                         ::testing::Values(0),
                         [](const ::testing::TestParamInfo<int>&) { return std::string("Sweep"); });

TEST(TestGpuFlydslSdpaRdnaDispatch, DecodesAbsorbedMlaWithOneKvHead)
{
    SKIP_IF_NO_DEVICES();
    // Absorbed multi-head latent attention: every query head reads one KV head whose
    // keys are 576 wide (a 512 latent and a 64 rotary part) and whose values are the
    // 512-wide latent. A two-token speculative step across row tiles, in f16.
    SdpaGraphSpec spec;
    spec.headDim = 576;
    spec.valueHeadDim = 512;
    spec.kvHeads = 1;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    spec.dataType = DataType::HALF;
    spec.heads = 32;
    spec.seqLenQ = 2;
    spec.seqLenKv = 777;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE, true);
}

// The same object over a cache long enough to split, and a chunk of prefill.
TEST_P(TestGpuFlydslSdpaRdnaComprehensiveTier, DecodesAbsorbedMlaWithOneKvHeadOverALongCache)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.headDim = 576;
    spec.valueHeadDim = 512;
    spec.heads = 16;
    spec.kvHeads = 1;
    spec.seqLenQ = 1;
    spec.seqLenKv = 3000;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE, true);

    // A chunk of prefill (16 heads x 40 positions): no prefill object exists at this width,
    // so the decode engine serves it.
    spec.seqLenQ = 40;
    spec.seqLenKv = 300;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE, true);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, DecodesHeadDim512WithOneKvHead)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.headDim = 512;
    spec.heads = 8;
    spec.kvHeads = 1;
    spec.seqLenQ = 1;
    spec.seqLenKv = 1500;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE, true);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, ZeroesRowsNoKeyReaches)
{
    SKIP_IF_NO_DEVICES();
    // Bottom-right causal with more queries than keys: the first Sq - Skv rows see none.
    SdpaGraphSpec spec;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.seqLenQ = 300;
    spec.seqLenKv = 64;
    spec.stats = SdpaStats::LSE;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, ZeroesRowsATopLeftWindowStartsPastTheKeys)
{
    SKIP_IF_NO_DEVICES();
    // Top-left with Sq > Skv + left: rows past Skv + left have a window that starts after
    // the last key, so they see none (O = 0, LSE = -inf), causal and left-only, prefill and
    // decode objects alike.
    SdpaGraphSpec spec;
    spec.mask = SdpaMask::SLIDING_WINDOW;
    spec.leftBound = 40;
    spec.seqLenQ = 300;
    spec.seqLenKv = 128;
    spec.stats = SdpaStats::LSE;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE, true);
    spec.rightBound = -1;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE, true);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, AddsABiasThatMasksWholeRowsAtTheLowestFiniteValue)
{
    SKIP_IF_NO_DEVICES();
    // A padding mask's fully masked rows: every key's score is about -FLT_MAX, so the row's
    // softmax is uniform rather than NaN. f32 and query-dtype biases, prefill and decode, on a
    // specialized head_dim (64) and a generic tier (80, the tiers up to 96).
    for(const int64_t headDim : {64, 80})
    {
        SCOPED_TRACE("head_dim " + std::to_string(headDim));
        SdpaGraphSpec spec;
        spec.headDim = headDim;
        spec.withBias = true;
        spec.biasMasksRows = true;
        spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
        spec.seqLenQ = 77;
        spec.seqLenKv = 99;
        spec.stats = SdpaStats::LSE;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
        spec.biasDataType = DataType::BFLOAT16;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
        // Decode: a few rows per head, the first of them masked, over a cache.
        spec.heads = 8;
        spec.kvHeads = 2;
        spec.seqLenQ = 2;
        spec.seqLenKv = 300;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE, true);
        spec.biasDataType = DataType::FLOAT;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE, true);
    }
}

TEST(TestGpuFlydslSdpaRdnaDispatch, AddsABiasThatMasksWholeRowsAndTilesWithNegativeInfinity)
{
    SKIP_IF_NO_DEVICES();
    // COVERAGE §5.7, as the CDNA suite checks it: every third row -inf on every key (O = 0,
    // LSE = -inf), and the other rows -inf on their first 64 keys, two whole 32-key tiles.
    // Bottom-right with 22 more keys than queries, so rows below 42 see only -inf keys and are
    // keyless too, while the rest take their softmax over the keys past 64. f32 and
    // query-dtype biases, prefill and decode, on a specialized head_dim (64) and a generic
    // tier (80).
    for(const int64_t headDim : {64, 80})
    {
        SCOPED_TRACE("head_dim " + std::to_string(headDim));
        SdpaGraphSpec spec;
        spec.headDim = headDim;
        spec.withBias = true;
        spec.biasNegativeInfinityRows = true;
        spec.biasNegativeInfinityLeadingKeys = 64;
        spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
        spec.seqLenQ = 77;
        spec.seqLenKv = 99;
        spec.stats = SdpaStats::LSE;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
        spec.biasDataType = DataType::BFLOAT16;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
        spec.heads = 8;
        spec.kvHeads = 2;
        spec.seqLenQ = 2;
        spec.seqLenKv = 300;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE, true);
        spec.biasDataType = DataType::FLOAT;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE, true);
    }
}

TEST(TestGpuFlydslSdpaRdnaDispatch, WeighsDecodeSplitsByKeyCountUnderALowestFiniteBias)
{
    SKIP_IF_NO_DEVICES();
    // Every key's score rounds to the bias, -FLT_MAX, so the softmax is uniform and O is the
    // mean of V. 2049 keys are 65 tiles, two splits (decodeSplits: 65 / 32 by work): the
    // first split holds 33 tiles, keys [0, 1056), the second 993 keys. With V = 1 on the
    // first split's keys and 0 on the second's, O = 1056 / 2049 = 0.515. A merge weighing the
    // splits by exp(m + ln l - M) loses ln l to rounding at m ~ -3.4e38 and gives 0.5.
    SdpaGraphSpec spec;
    spec.batch = 1;
    spec.heads = 1;
    spec.kvHeads = 1;
    spec.seqLenQ = 1;
    spec.seqLenKv = 2049;
    spec.withBias = true;
    spec.biasMasksRows = true; // row 0, the only one
    spec.stats = SdpaStats::LSE;
    spec.valueOnesBelowKey = 1056;
    // V is 0 or 1 and P uniform, so only O's bf16 rounding (< 2e-3 at 0.5) is left; the
    // equal-weight error is 0.0154. A specialized head_dim (64) and a generic tier (80).
    constexpr double TOLERANCE = 5e-3;
    for(const int64_t headDim : {64, 80})
    {
        SCOPED_TRACE("head_dim " + std::to_string(headDim));
        spec.headDim = headDim;
        spec.biasDataType = DataType::FLOAT;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, TOLERANCE, true);
        spec.biasDataType = DataType::BFLOAT16;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, TOLERANCE, true);
    }
}

TEST_P(TestGpuFlydslSdpaRdnaComprehensiveTier, AddsABiasThatMasksWholeRowsWithMinusInfinity)
{
    SKIP_IF_NO_DEVICES();
    // Every third row's bias is -inf on every key, so the row reaches no key: O = 0 and
    // LSE = -inf, not NaN, as hipDNN's CPU reference and the CDNA kernels give (COVERAGE.md
    // 5.7). f32 and query-dtype biases, prefill and decode.
    SdpaGraphSpec spec;
    spec.withBias = true;
    spec.biasNegativeInfinityRows = true;
    spec.headDim = 64;
    spec.heads = 4;
    spec.kvHeads = 4;
    spec.seqLenQ = 200;
    spec.seqLenKv = 300;
    spec.stats = SdpaStats::LSE;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
    spec.biasDataType = DataType::BFLOAT16;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
    // Decode, one split: rows 0 and 3 of each head's four masked.
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 4;
    spec.biasDataType = DataType::FLOAT;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE, true);
    // Decode over 2085 keys, two splits: every split of a masked row sees only -inf.
    spec.seqLenKv = 2085;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE, true);
    spec.biasDataType = DataType::BFLOAT16;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE, true);
}

TEST_P(TestGpuFlydslSdpaRdnaComprehensiveTier, AddsABiasThatMasksLeadingKeysWithMinusInfinity)
{
    SKIP_IF_NO_DEVICES();
    // A boolean key-padding mask cast to the bias: the first 40 keys of every row -inf, part
    // of a KV tile, and the softmax is over the rest (COVERAGE.md 5.7). Prefill, plain and
    // bottom-right causal, and decode.
    SdpaGraphSpec spec;
    spec.withBias = true;
    spec.biasNegativeInfinityLeadingKeys = 40;
    spec.headDim = 64;
    spec.heads = 4;
    spec.kvHeads = 4;
    spec.seqLenQ = 200;
    spec.seqLenKv = 300;
    spec.stats = SdpaStats::LSE;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.biasDataType = DataType::BFLOAT16;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
    // Decode over 2085 keys, two splits (the first holds keys [0, 1056)).
    spec.mask = SdpaMask::NONE;
    spec.biasDataType = DataType::FLOAT;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 4;
    spec.seqLenKv = 2085;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE, true);
    // The whole first split -inf: its partial reaches no key, and the merge must give it no
    // weight rather than a NaN.
    spec.biasNegativeInfinityLeadingKeys = 1100;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE, true);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, AddsASinkFarAboveTheScores)
{
    SKIP_IF_NO_DEVICES();
    // A sink 200 above scores of at most a few units: exp(sink - max) alone overflows f32
    // (past ~88.7), so the sink must join the row's max. O ~ 0 and LSE = the sink, as the
    // CDNA kernels give (COVERAGE.md 5.7).
    SdpaGraphSpec spec;
    spec.headDim = 64;
    spec.heads = 16;
    spec.kvHeads = 2;
    spec.withSink = true;
    spec.sinkValue = 200.0F;
    spec.stats = SdpaStats::LSE;
    // 300 x 300 bottom-right causal in bf16:
    // Comprehensive/TestGpuFlydslSdpaRdnaComprehensiveTier.AddsASinkFarAboveTheScoresAtAPrefillShape.
    // Non-causal, f16.
    spec.mask = SdpaMask::NONE;
    spec.dataType = DataType::HALF;
    spec.seqLenQ = 129;
    spec.seqLenKv = 333;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
    // Rows no key reaches next to rows that reach keys: LSE = the sink for both.
    spec.dataType = DataType::BFLOAT16;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.seqLenQ = 300;
    spec.seqLenKv = 64;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
    // Decode over 2085 keys, two splits: the merge adds the sink against the max.
    spec.mask = SdpaMask::NONE;
    spec.heads = 8;
    spec.seqLenQ = 4;
    spec.seqLenKv = 2085;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE, true);
}

TEST_P(TestGpuFlydslSdpaRdnaComprehensiveTier, AddsASinkFarAboveTheScoresAtAPrefillShape)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.headDim = 64;
    spec.heads = 16;
    spec.kvHeads = 2;
    spec.withSink = true;
    spec.sinkValue = 200.0F;
    spec.stats = SdpaStats::LSE;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.seqLenQ = 300;
    spec.seqLenKv = 300;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, GivesANanRowANanLse)
{
    SKIP_IF_NO_DEVICES();
    // PyTorch: a row whose softmax sum is NaN has O = NaN and logsumexp NaN, not the -inf of
    // a row no key reaches. Prefill, with and without a sink: NaN in one query row.
    SdpaGraphSpec spec;
    spec.stats = SdpaStats::LSE;
    spec.queryNanPosition = 5;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
    spec.withSink = true;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
    // Decode with one split: NaN in one of the GQA group's rows.
    spec = SdpaGraphSpec{};
    spec.stats = SdpaStats::LSE;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 2;
    spec.seqLenKv = 300;
    spec.queryNanPosition = 1;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE, true);
    // Decode with two splits (2049 keys, as above): NaN in a key of the first split makes
    // every row NaN; the merge must not report the other split's finite LSE.
    spec = SdpaGraphSpec{};
    spec.stats = SdpaStats::LSE;
    spec.batch = 1;
    spec.heads = 2;
    spec.kvHeads = 1;
    spec.seqLenQ = 1;
    spec.seqLenKv = 2049;
    spec.keyNanPosition = 5;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE, true);
    spec.withSink = true;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE, true);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, ComputesHeadDim96)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.headDim = 96;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 113;
    spec.seqLenKv = 113;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
}

// head_dim 256 runs a schedule of its own: Q re-read per K-step and the output columns
// split across two workgroups, so the grid doubles. Cover both variants, GQA, a ragged
// length, the LSE output and a bottom-right decode step against the reference.
TEST(TestGpuFlydslSdpaRdnaDispatch, ComputesHeadDim256CausalGroupedQueryAttention)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.headDim = 256;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 150;
    spec.seqLenKv = 150;
    spec.stats = SdpaStats::LSE;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, ComputesHeadDim256NonCausalBhsd)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.dataType = DataType::HALF;
    spec.layout = SdpaLayout::BHSD;
    spec.headDim = 256;
    spec.seqLenQ = 70;
    spec.seqLenKv = 200;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, ComputesHeadDim256BottomRightDecode)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.headDim = 256;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.batch = 2;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 1;
    spec.seqLenKv = 500;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
}

// An additive f32 bias, added to the scaled scores before the mask, in each broadcast shape
// the reference reads: one [Sq, Skv] plane for every batch and head, one per head, a rank-2
// tensor read through a transposed view, and with a window and the LSE output.
TEST(TestGpuFlydslSdpaRdnaDispatch, AddsABiasBroadcastOverBatchAndHeads)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.withBias = true;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 77;
    spec.seqLenKv = 77;
    spec.stats = SdpaStats::LSE;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, AddsABiasInTheQueryDtype)
{
    SKIP_IF_NO_DEVICES();
    // What PyTorch passes as a float attn_mask: the query's dtype. Prefill at head_dim 64 and
    // 128, and a decode.
    SdpaGraphSpec spec;
    spec.withBias = true;
    spec.biasDataType = DataType::BFLOAT16;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.seqLenQ = 77;
    spec.seqLenKv = 99;
    spec.biasDims = {1, spec.heads, spec.seqLenQ, spec.seqLenKv};
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
    spec.dataType = DataType::HALF;
    spec.biasDataType = DataType::HALF;
    spec.headDim = 128;
    spec.biasDims = {spec.seqLenKv};
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
    spec.seqLenQ = 1;
    spec.seqLenKv = 300;
    spec.biasDims = {spec.seqLenKv};
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, AddsAPerHeadBiasAtHeadDim128)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.withBias = true;
    spec.dataType = DataType::HALF;
    spec.layout = SdpaLayout::BHSD;
    spec.headDim = 128;
    spec.seqLenQ = 70;
    spec.seqLenKv = 150;
    spec.biasDims = {1, spec.heads, spec.seqLenQ, spec.seqLenKv};
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, AddsARankTwoTransposedBiasAtHeadDim256)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.withBias = true;
    spec.headDim = 256;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.seqLenQ = 90;
    spec.seqLenKv = 130;
    spec.biasDims = {spec.seqLenQ, spec.seqLenKv};
    spec.biasStrides = {1, spec.seqLenQ};
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, AddsABiasWithinASlidingWindow)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.withBias = true;
    spec.headDim = 96;
    spec.mask = SdpaMask::SLIDING_WINDOW;
    spec.seqLenQ = 200;
    spec.seqLenKv = 200;
    spec.biasDims = {spec.batch, spec.heads, spec.seqLenQ, spec.seqLenKv};
    spec.stats = SdpaStats::LSE;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
}

// A head_dim no specialized object is built for runs on the generic tier, which reads it at
// runtime from tensors that really are that wide: any read past a row would show up here.
TEST(TestGpuFlydslSdpaRdnaDispatch, ComputesAGenericHeadDim80)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.headDim = 80;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 133;
    spec.seqLenKv = 133;
    spec.stats = SdpaStats::LSE;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, ComputesAGenericHeadDim40Bhsd)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.dataType = DataType::HALF;
    spec.layout = SdpaLayout::BHSD;
    spec.headDim = 40;
    spec.seqLenQ = 70;
    spec.seqLenKv = 190;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
}

// The up-to-160 tier: a 160-wide K/V row does not tile the block's threads, so each KV tile
// is loaded in passes whose last one overruns the tile and stores only the rows inside it.
TEST_P(TestGpuFlydslSdpaRdnaComprehensiveTier, ComputesAGenericHeadDim152)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.dataType = DataType::HALF;
    spec.headDim = 152;
    spec.heads = 4;
    spec.kvHeads = 4;
    spec.seqLenQ = 150;
    spec.seqLenKv = 301;
    spec.stats = SdpaStats::LSE;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, ComputesAGenericHeadDim192)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.headDim = 192;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.seqLenQ = 90;
    spec.seqLenKv = 150;
    spec.kvHeads = 2;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
}

// Past 224 the widest tier serves, its output columns split four ways.
TEST(TestGpuFlydslSdpaRdnaDispatch, ComputesAGenericHeadDim240)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.headDim = 240;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.heads = 4;
    spec.kvHeads = 2;
    spec.seqLenQ = 140;
    spec.seqLenKv = 140;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
}

// A bias on a head_dim no specialized object serves runs on the narrowest generic tier's bias
// object: 40 up to 64, 80 up to 96, 112 up to 128, 152 up to 160, 200 up to 224, 240 up to
// 256. Each tier with an f32 bias (bf16 operands) and with one in the query's dtype (f16),
// a per-head bias, both causal variants across the tiers, and the LSE.
TEST_P(TestGpuFlydslSdpaRdnaComprehensiveTier, AddsABiasAtEveryGenericHeadDimTier)
{
    SKIP_IF_NO_DEVICES();
    struct TierCase
    {
        int64_t headDim;
        SdpaMask mask;
    };
    for(const auto& [headDim, mask] : {TierCase{40, SdpaMask::TOP_LEFT_CAUSAL},
                                       TierCase{80, SdpaMask::NONE},
                                       TierCase{112, SdpaMask::BOTTOM_RIGHT_CAUSAL},
                                       TierCase{152, SdpaMask::NONE},
                                       TierCase{200, SdpaMask::TOP_LEFT_CAUSAL},
                                       TierCase{240, SdpaMask::BOTTOM_RIGHT_CAUSAL}})
    {
        SCOPED_TRACE("head_dim " + std::to_string(headDim));
        SdpaGraphSpec spec;
        spec.headDim = headDim;
        spec.mask = mask;
        spec.heads = 4;
        spec.kvHeads = 2;
        spec.seqLenQ = 77;
        spec.seqLenKv = 99;
        spec.stats = SdpaStats::LSE;
        spec.withBias = true;
        spec.biasDims = {1, spec.heads, spec.seqLenQ, spec.seqLenKv};
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
        spec.dataType = DataType::HALF;
        spec.biasDataType = DataType::HALF;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
    }
}

// K and V with different head counts: each query head reads its own K head and V head.
TEST(TestGpuFlydslSdpaRdnaDispatch, ReadsKAndVThroughTheirOwnHeadGroups)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.valueHeads = 4;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.seqLenQ = 100;
    spec.seqLenKv = 100;
    spec.stats = SdpaStats::LSE;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
}

// Q, K and V as strided views into one fused-QKV buffer: no copies, just strides.
TEST(TestGpuFlydslSdpaRdnaDispatch, ComputesPackedQkvViews)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.dataType = DataType::HALF;
    spec.packedQkv = true;
    spec.headDim = 128;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.seqLenQ = 150;
    spec.seqLenKv = 150;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
}

// The decode objects: the GQA group packed into one 16-row tile, KV split across
// workgroups and merged. One KV head across a long cache splits several ways; short ones
// write O directly. Windows, several query positions and LSE run through both paths.
TEST(TestGpuFlydslSdpaRdnaDispatch, DecodesOneTokenAcrossSplits)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.headDim = 128;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.batch = 1;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 1;
    spec.seqLenKv = 2100;
    spec.stats = SdpaStats::LSE;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE, true);
}

/// Launches of one object on the same inputs in a determinism case: one on outputs and a
/// workspace of each repeat fill (NaN, zero, a large finite value).
constexpr int DETERMINISM_LAUNCHES = 3;

/// The same O and LSE, bit for bit, on every launch of one @p family object on the same
/// inputs, whatever its outputs and workspace held before: bf16 at the default shape, f16
/// under a causal mask with the LSE, a single-token step over a long cache, which the
/// decode objects split (each split's partial in the workspace, merged in split order), and
/// for the aiw objects, which read them, packed sequences.
void expectTheSameBitsOnEveryLaunch(RdnaFamily family)
{
    SdpaGraphSpec spec;
    spec.stats = SdpaStats::LSE;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, family, nullptr, DETERMINISM_LAUNCHES);

    spec.dataType = DataType::HALF;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.seqLenQ = 200;
    spec.seqLenKv = 200;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(
        spec, F16_TOLERANCE, family, nullptr, DETERMINISM_LAUNCHES);

    spec.dataType = DataType::BFLOAT16;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 1;
    spec.seqLenKv = 2100;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, family, nullptr, DETERMINISM_LAUNCHES);

    if(family == RdnaFamily::AIW)
    {
        SdpaGraphSpec packed;
        packed.stats = SdpaStats::LSE;
        setPacked(packed, {128, 37}, {100, 128});
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
            packed, BF16_TOLERANCE, family, nullptr, DETERMINISM_LAUNCHES);
    }
}

TEST(TestGpuFlydslSdpaRdnaDispatch, GivesTheSameBitsOnEveryLaunch)
{
    SKIP_IF_NO_DEVICES();
    expectTheSameBitsOnEveryLaunch(RdnaFamily::PREFILL);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, DecodesTheSameBitsOnEveryLaunch)
{
    SKIP_IF_NO_DEVICES();
    expectTheSameBitsOnEveryLaunch(RdnaFamily::DECODE);
}

TEST(TestGpuFlydslSdpaAiwDispatch, GivesTheSameBitsOnEveryLaunch)
{
    SKIP_IF_NO_DEVICES();
    expectTheSameBitsOnEveryLaunch(RdnaFamily::AIW);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, DecodesSeveralPositionsInOneSplit)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.dataType = DataType::HALF;
    spec.headDim = 64;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 4;
    spec.seqLenKv = 300;
    spec.stats = SdpaStats::LSE;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE, true);
}

// The window spans several splits. The LSE is checked too: one key more or less at the
// window's left edge moves O by less than bf16's budget over 128 keys, but moves the LSE
// past its 1e-3 one, so an edge the split path gets wrong cannot pass.
TEST(TestGpuFlydslSdpaRdnaDispatch, DecodesWithinASlidingWindow)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.headDim = 96;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.leftBound = 127;
    spec.batch = 1;
    spec.heads = 16;
    spec.kvHeads = 1;
    spec.seqLenQ = 1;
    spec.seqLenKv = 3000;
    spec.stats = SdpaStats::LSE;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE, true);
}

// More rows than one tile holds: MQA's group of 32, and a speculative step of several
// positions, each split across row tiles along the grid's second dimension.
TEST(TestGpuFlydslSdpaRdnaDispatch, DecodesAnMqaGroupAcrossRowTiles)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.headDim = 128;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.batch = 2;
    spec.heads = 32;
    spec.kvHeads = 1;
    spec.seqLenQ = 1;
    spec.seqLenKv = 2100;
    spec.stats = SdpaStats::LSE;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE, true);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, DecodesASpeculativeStepAcrossRowTiles)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.dataType = DataType::HALF;
    spec.headDim = 64;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 7;
    spec.seqLenKv = 900;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE, true);
}

// A head_dim off the specialized set on the decode path: columns past it are never read,
// and the split workspace's rows are that wide.
TEST(TestGpuFlydslSdpaRdnaDispatch, DecodesAGenericHeadDim80AcrossSplits)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.headDim = 80;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.batch = 1;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 1;
    spec.seqLenKv = 2100;
    spec.stats = SdpaStats::LSE;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE, true);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, DecodesAGenericHeadDim160)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.dataType = DataType::HALF;
    spec.headDim = 160;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.heads = 8;
    spec.kvHeads = 4;
    spec.seqLenQ = 2;
    spec.seqLenKv = 700;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE, true);
}

// Kernel modification 30: the generic decode tier up to 512, for head dims no RDNA
// prefill object serves: across splits and column tiles, at a short prefill chunk too.
TEST_P(TestGpuFlydslSdpaRdnaComprehensiveTier, DecodesGenericHeadDimsPast256)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.headDim = 264;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 1;
    spec.seqLenKv = 700;
    spec.stats = SdpaStats::LSE;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE, true);
    spec.headDim = 384;
    spec.seqLenQ = 3;
    spec.dataType = DataType::HALF;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE, true);
    spec.headDim = 504;
    spec.mask = SdpaMask::NONE;
    spec.seqLenQ = 20;
    spec.seqLenKv = 300;
    spec.dataType = DataType::BFLOAT16;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE, true);
}

// A bias on the decode path: each lane reads its own (head, position) row of the GQA
// group's slice, broadcast over the batch here, across splits and with LSE.
TEST(TestGpuFlydslSdpaRdnaDispatch, DecodesWithABiasAcrossSplits)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.headDim = 128;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.batch = 2;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 2;
    spec.seqLenKv = 2100;
    spec.stats = SdpaStats::LSE;
    spec.withBias = true;
    spec.biasDims = {1, spec.heads, spec.seqLenQ, spec.seqLenKv};
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE, true);
}

// A bias on a head_dim no specialized decode object serves: the generic decode tier up to 96
// (80) and the one up to 256 with its column split (200), an f32 bias and one in the query's
// dtype, in one split and across several.
TEST(TestGpuFlydslSdpaRdnaDispatch, DecodesWithABiasAtAGenericHeadDim)
{
    SKIP_IF_NO_DEVICES();
    for(const int64_t headDim : {80, 200})
    {
        SCOPED_TRACE("head_dim " + std::to_string(headDim));
        SdpaGraphSpec spec;
        spec.headDim = headDim;
        spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
        spec.heads = 8;
        spec.kvHeads = 2;
        spec.seqLenQ = 2;
        spec.seqLenKv = 300;
        spec.stats = SdpaStats::LSE;
        spec.withBias = true;
        spec.biasDims = {1, spec.heads, spec.seqLenQ, spec.seqLenKv};
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE, true);
        spec.seqLenQ = 1;
        spec.seqLenKv = 2100;
        spec.biasDataType = DataType::BFLOAT16;
        spec.biasDims = {1, spec.heads, spec.seqLenQ, spec.seqLenKv};
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE, true);
    }
}

// d256 splits its output columns across two workgroups per KV split; LSE is written by
// one of them, and the merge combines the partials across the full head.
TEST(TestGpuFlydslSdpaRdnaDispatch, DecodesHeadDim256AcrossSplitsAndColumnTiles)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.dataType = DataType::HALF;
    spec.headDim = 256;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.batch = 1;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 2;
    spec.seqLenKv = 2500;
    spec.stats = SdpaStats::LSE;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE, true);
}

// gpt-oss: head_dim 64, GQA, a sink logit per query head, causal with and without a
// sliding window; the LSE includes the sink.
TEST(TestGpuFlydslSdpaRdnaDispatch, AddsAnAttentionSink)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 150;
    spec.seqLenKv = 150;
    spec.stats = SdpaStats::LSE;
    spec.withSink = true;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
    spec.mask = SdpaMask::SLIDING_WINDOW;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
}

// A row no key reaches keeps only the sink: O = 0 and LSE = the sink's logit.
TEST(TestGpuFlydslSdpaRdnaDispatch, AddsASinkToRowsNoKeyReaches)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.dataType = DataType::HALF;
    spec.headDim = 128;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.heads = 4;
    spec.kvHeads = 4;
    spec.seqLenQ = 80;
    spec.seqLenKv = 48;
    spec.stats = SdpaStats::LSE;
    spec.withSink = true;
    spec.sinkRank4 = true;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
}

// A bias and a sink together, each in the natural-log domain: a row every key of which the
// bias masks with -inf gets O = 0 and LSE = the sink; a row the bias holds at the lowest finite
// value with a sink far above it takes the whole softmax from the sink; f32 and query-dtype
// biases, prefill and decode (one split and several).
TEST_P(TestGpuFlydslSdpaRdnaComprehensiveTier, AddsABiasAndASinkTogether)
{
    SKIP_IF_NO_DEVICES();
    for(const int64_t headDim : {64, 128})
    {
        SdpaGraphSpec spec;
        spec.headDim = headDim;
        spec.heads = 4;
        spec.kvHeads = 2;
        spec.seqLenQ = 96;
        spec.seqLenKv = 112;
        spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
        spec.stats = SdpaStats::LSE;
        spec.withBias = true;
        spec.withSink = true;
        spec.biasNegativeInfinityRows = true;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
        spec.biasNegativeInfinityRows = false;
        spec.biasMasksRows = true;
        spec.sinkValue = 1.0e30F;
        spec.biasDataType = DataType::BFLOAT16;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
        spec.sinkValue.reset();
        spec.biasMasksRows = false;
        spec.mask = SdpaMask::NONE;
        spec.dataType = DataType::HALF;
        spec.biasDataType = DataType::FLOAT;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
        // Decode: one split, then a long cache split several ways (the merge adds the sink).
        spec.seqLenQ = 1;
        spec.seqLenKv = 64;
        spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE, true);
        spec.seqLenKv = 4096;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE, true);
    }
}

// With one KV split the decode kernel adds the sink itself; with several the partials leave
// it out and the merge adds it.
TEST(TestGpuFlydslSdpaRdnaDispatch, DecodesWithASinkInOneSplitAndAcrossSplits)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 1;
    spec.seqLenKv = 60;
    spec.stats = SdpaStats::LSE;
    spec.withSink = true;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE, true);
    spec.seqLenKv = 2100;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE, true);
    spec.dataType = DataType::HALF;
    spec.headDim = 128;
    spec.seqLenQ = 4;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE, true);
}

/// A FLOAT sink, cuDNN's and hipDNN's dtype (SEM-022; kernel modifications 31 and 11), on
/// @p family's sink objects, against the harness's reference and hipDNN's CPU reference: rank 1
/// and rank 4, rows no key reaches (LSE = the sink's widened bits), a sink
/// far above the scores, a sink of -inf, a bias and a sink together (f32 and query-dtype
/// biases, a row the bias holds at -inf or its lowest value), and padding. Decode runs one
/// split and several.
void expectFloatSinksMatchTheReference(RdnaFamily family)
{
    using hipdnn_data_sdk::types::bfloat16;
    using hipdnn_data_sdk::types::half;
    const bool decode = family == RdnaFamily::DECODE;
    const auto base = [decode]() {
        SdpaGraphSpec spec;
        spec.headDim = 64;
        spec.heads = 8;
        spec.kvHeads = 2;
        spec.seqLenQ = decode ? 1 : 150;
        spec.seqLenKv = decode ? 2100 : 150;
        spec.mask = decode ? SdpaMask::BOTTOM_RIGHT_CAUSAL : SdpaMask::TOP_LEFT_CAUSAL;
        spec.stats = SdpaStats::LSE;
        spec.withSink = true;
        return spec;
    };
    // Far above every score.
    const float hugeSink = 1.0e30F;
    {
        SCOPED_TRACE("rank 1");
        auto spec = base();
        expectSdpaMatchesReference<bfloat16>(spec, BF16_TOLERANCE, family);
        if(decode)
        {
            // One split: the main kernel adds the sink; above, the merge did.
            spec.seqLenKv = 60;
            expectSdpaMatchesReference<bfloat16>(spec, BF16_TOLERANCE, family);
        }
    }
    {
        SCOPED_TRACE("rank 4, rows no key reaches, then a sink of -inf");
        auto spec = base();
        spec.sinkRank4 = true;
        spec.dataType = DataType::HALF;
        spec.headDim = 128;
        spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
        spec.seqLenQ = decode ? 4 : 80;
        spec.seqLenKv = decode ? 2 : 48;
        expectSdpaMatchesReference<half>(spec, F16_TOLERANCE, family);
        spec.sinkNegativeInfinity = true;
        expectSdpaMatchesReference<half>(spec, F16_TOLERANCE, family);
    }
    {
        // 200 + 2^-7: bf16 and f16 both round it to 200, past the LSE's tolerance.
        SCOPED_TRACE("a sink far above the scores");
        auto spec = base();
        spec.sinkValue = 200.0078125F;
        expectSdpaMatchesReference<bfloat16>(spec, BF16_TOLERANCE, family);
    }
    for(const int64_t headDim : {64, 128})
    {
        SCOPED_TRACE("a bias and a sink, head_dim " + std::to_string(headDim));
        auto spec = base();
        spec.headDim = headDim;
        spec.withBias = true;
        spec.biasNegativeInfinityRows = true;
        if(!decode)
        {
            // aiw reads the mask's rows in 8-key vectors, an f32 one 32-byte aligned.
            spec.seqLenQ = 160;
            spec.seqLenKv = 160;
            spec.alignment[FLYDSL_SDPA_RDNA_BIAS_UID] = 32;
        }
        expectSdpaMatchesReference<bfloat16>(spec, BF16_TOLERANCE, family);
        spec.biasNegativeInfinityRows = false;
        spec.biasMasksRows = true;
        spec.sinkValue = hugeSink;
        spec.biasDataType = DataType::BFLOAT16;
        expectSdpaMatchesReference<bfloat16>(spec, BF16_TOLERANCE, family);
    }
    {
        SCOPED_TRACE("padding");
        auto spec = base();
        spec.batch = 3;
        if(decode)
        {
            spec.seqLenKv = 600;
            setPadding(spec, {1, 1, 0}, {600, 0, 300});
        }
        else
        {
            spec.seqLenQ = 80;
            spec.seqLenKv = 96;
            setPadding(spec, {80, 33, 5}, {64, 96, 17});
        }
        expectSdpaMatchesReference<bfloat16>(spec, BF16_TOLERANCE, family);
    }
}

TEST_P(TestGpuFlydslSdpaRdnaComprehensiveTier, AddsAFloatSink)
{
    SKIP_IF_NO_DEVICES();
    expectFloatSinksMatchTheReference(RdnaFamily::PREFILL);
}

TEST_P(TestGpuFlydslSdpaRdnaComprehensiveTier, DecodesWithAFloatSink)
{
    SKIP_IF_NO_DEVICES();
    expectFloatSinksMatchTheReference(RdnaFamily::DECODE);
}

/// A BFLOAT16 or HALF sink equal to the query's dtype (kernel modifications 33 and 12: bit 32 of
/// the stride argument clear), on @p family's sink objects, against the harness's reference and
/// hipDNN's CPU reference: rank 1 with a bf16 query and rank 4 with an f16 query over rows no
/// key reaches (LSE = the sink, widened exactly), a sink far above the scores, a bias with a
/// sink, and padding. Decode runs one split and several.
void expectSixteenBitSinksMatchTheReference(RdnaFamily family)
{
    using hipdnn_data_sdk::types::bfloat16;
    using hipdnn_data_sdk::types::half;
    const bool decode = family == RdnaFamily::DECODE;
    const auto base = [decode]() {
        SdpaGraphSpec spec;
        spec.headDim = 64;
        spec.heads = 8;
        spec.kvHeads = 2;
        spec.seqLenQ = decode ? 1 : 150;
        spec.seqLenKv = decode ? 2100 : 150;
        spec.mask = decode ? SdpaMask::BOTTOM_RIGHT_CAUSAL : SdpaMask::TOP_LEFT_CAUSAL;
        spec.stats = SdpaStats::LSE;
        spec.withSink = true;
        spec.sinkDataType = spec.dataType;
        return spec;
    };
    {
        SCOPED_TRACE("bf16 query and sink, rank 1");
        auto spec = base();
        expectSdpaMatchesReference<bfloat16>(spec, BF16_TOLERANCE, family);
        if(decode)
        {
            spec.seqLenKv = 60;
            expectSdpaMatchesReference<bfloat16>(spec, BF16_TOLERANCE, family);
        }
    }
    {
        SCOPED_TRACE("f16 query and sink, rank 4, rows no key reaches");
        auto spec = base();
        spec.sinkRank4 = true;
        spec.dataType = DataType::HALF;
        spec.sinkDataType = DataType::HALF;
        spec.headDim = 128;
        spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
        spec.seqLenQ = decode ? 4 : 80;
        spec.seqLenKv = decode ? 2 : 48;
        expectSdpaMatchesReference<half>(spec, F16_TOLERANCE, family);
    }
    {
        SCOPED_TRACE("a sink far above the scores");
        auto spec = base();
        spec.sinkValue = 200.0F;
        expectSdpaMatchesReference<bfloat16>(spec, BF16_TOLERANCE, family);
    }
    {
        SCOPED_TRACE("a bias and a sink");
        auto spec = base();
        spec.withBias = true;
        spec.biasNegativeInfinityRows = true;
        if(!decode)
        {
            // aiw reads the mask's rows in 8-key vectors, an f32 one 32-byte aligned.
            spec.seqLenQ = 160;
            spec.seqLenKv = 160;
            spec.alignment[FLYDSL_SDPA_RDNA_BIAS_UID] = 32;
        }
        expectSdpaMatchesReference<bfloat16>(spec, BF16_TOLERANCE, family);
    }
    {
        SCOPED_TRACE("padding");
        auto spec = base();
        spec.batch = 3;
        if(decode)
        {
            spec.seqLenKv = 600;
            setPadding(spec, {1, 1, 0}, {600, 0, 300});
        }
        else
        {
            spec.seqLenQ = 80;
            spec.seqLenKv = 96;
            setPadding(spec, {80, 33, 5}, {64, 96, 17});
        }
        expectSdpaMatchesReference<bfloat16>(spec, BF16_TOLERANCE, family);
    }
}

TEST_P(TestGpuFlydslSdpaRdnaComprehensiveTier, AddsASixteenBitSinkInTheQueryDtype)
{
    SKIP_IF_NO_DEVICES();
    expectSixteenBitSinksMatchTheReference(RdnaFamily::PREFILL);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, DecodesWithASixteenBitSinkInTheQueryDtype)
{
    SKIP_IF_NO_DEVICES();
    expectSixteenBitSinksMatchTheReference(RdnaFamily::DECODE);
}

// V and the LSE in layouts of their own.
TEST(TestGpuFlydslSdpaRdnaDispatch, ReadsVAndWritesTheLseThroughTheirOwnLayouts)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 150;
    spec.seqLenKv = 200;
    spec.valueLayout = SdpaLayout::BHSD;
    spec.stats = SdpaStats::LSE;
    spec.statsSequenceMajor = true;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
    spec.seqLenQ = 1;
    spec.seqLenKv = 2100;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE, true);
}

// The runtime scale is read from host memory at launch; one the kernels cannot take (not
// positive, not finite, or past the shared 2^20 bound) is refused there. Every operand is
// bound to real device memory, so the scale is the only thing a launch can refuse, and a
// servable scale with the same buffers launches.
TEST(TestGpuFlydslSdpaRdnaDispatch, RefusesANonPositiveRuntimeScaleAtLaunch)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.scaleKind = SdpaScale::RUNTIME_TENSOR;
    const auto kernel = findStagedKernel("bf16", spec.headDim, 0, 0);
    if(!kernel.has_value())
    {
        reportUnstaged(shippedOpFor(FLYDSL_SDPA_RDNA), "nothing staged for bf16 non-causal");
        return;
    }
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec), packedArchDeviceProperties());
    const auto bound = matchesGraph(FLYDSL_SDPA_RDNA, fixture.context());
    ASSERT_TRUE(bound.has_value());
    ASSERT_TRUE(matchesKernel(FLYDSL_SDPA_RDNA, fixture.context(), *kernel, *bound));
    const auto& handler = dispatchHandler(FLYDSL_SDPA_RDNA);
    const auto prepared = handler.prepare(fixture.context(), *bound, *kernel);
    ASSERT_NE(prepared, nullptr);

    using Bf16 = hipdnn_data_sdk::types::bfloat16;
    const std::vector<int64_t> qDims{spec.batch, spec.heads, spec.seqLenQ, spec.headDim};
    const std::vector<int64_t> kvDims{spec.batch, spec.kvHeads, spec.seqLenKv, spec.headDim};
    const auto qStrides = sdpaStrides(spec.layout, spec.heads, spec.seqLenQ, spec.headDim);
    const auto kvStrides = sdpaStrides(spec.layout, spec.kvHeads, spec.seqLenKv, spec.headDim);
    const DeviceTensor<Bf16> q(qDims, qStrides, 1U, true);
    const DeviceTensor<Bf16> k(kvDims, kvStrides, 2U, true);
    const DeviceTensor<Bf16> v(kvDims, kvStrides, 3U, true);
    const DeviceTensor<Bf16> o(qDims, qStrides, 0U, false);
    const auto buffersWith = [&](float& scale) {
        return std::vector<hipdnnPluginDeviceBuffer_t>{{FLYDSL_SDPA_RDNA_SCALE_UID, &scale},
                                                       {FLYDSL_SDPA_RDNA_Q_UID, q.device()},
                                                       {FLYDSL_SDPA_RDNA_K_UID, k.device()},
                                                       {FLYDSL_SDPA_RDNA_V_UID, v.device()},
                                                       {FLYDSL_SDPA_RDNA_O_UID, o.device()}};
    };

    const Handle handle;
    // Zero, negative and subnormal: a plain object keeps raw scores (rawScoresServe), and a
    // runtime scale arrives after it was chosen. The rest no object takes.
    for(float scale : {0.0F,
                       -0.0F,
                       -0.125F,
                       1.0e-40F,
                       std::numeric_limits<float>::quiet_NaN(),
                       std::numeric_limits<float>::infinity(),
                       -std::numeric_limits<float>::infinity(),
                       2097152.0F /* 2^21, past the 2^20 bound */,
                       -2097152.0F})
    {
        const auto buffers = buffersWith(scale);
        EXPECT_THROW(
            handler.launch(
                handle, *prepared, buffers.data(), static_cast<uint32_t>(buffers.size()), nullptr),
            hipdnn_plugin_sdk::HipdnnPluginException)
            << scale;
    }

    // The control: with the same buffers, a servable scale launches.
    float servable = 0.125F;
    const auto buffers = buffersWith(servable);
    EXPECT_NO_THROW(handler.launch(
        handle, *prepared, buffers.data(), static_cast<uint32_t>(buffers.size()), nullptr));
    EXPECT_EQ(hipSuccess, hipDeviceSynchronize());
}

TEST(TestGpuFlydslSdpaRdnaDispatch, AppliesTheDefaultScaleWhenTheGraphGivesNone)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.dataType = DataType::HALF;
    spec.scaleKind = SdpaScale::ABSENT;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
}

// ---------------------------------------------------------------------------
// hipkernel:flydsl_sdpa_aiw: AOTriton's gfx1201 kernel, its own engine
// ---------------------------------------------------------------------------

/// An aiw object carrying exactly the metadata its KMD declares.
KernelDefinition makeAiwKernel(const std::string& dtype,
                               int64_t headDim,
                               int64_t masked,
                               std::optional<int64_t> headDimMax = std::nullopt,
                               int64_t hasBias = 0,
                               int64_t biasF32 = 0,
                               std::optional<int64_t> headDimV = std::nullopt,
                               int64_t hasSink = 0)
{
    KernelDefinition kernel;
    kernel.name = "sdpa_aiw_" + dtype + "_d" + std::to_string(headDim);
    kernel.metadata
        = {{FLYDSL_SDPA_RDNA_DTYPE_FIELD, dtype},
           {FLYDSL_SDPA_RDNA_HEAD_DIM_FIELD, headDim},
           {FLYDSL_SDPA_RDNA_CAUSAL_FIELD, masked},
           {FLYDSL_SDPA_RDNA_HEAD_DIM_MAX_FIELD, headDimMax.value_or(headDim)},
           {FLYDSL_SDPA_RDNA_HEAD_DIM_V_FIELD, headDimV.value_or(headDim)},
           {FLYDSL_SDPA_RDNA_HAS_BIAS_FIELD, hasBias},
           {FLYDSL_SDPA_AIW_BIAS_F32_FIELD, biasF32},
           {FLYDSL_SDPA_AIW_BIAS_KSTRIDED_FIELD, int64_t{0}},
           {FLYDSL_SDPA_RDNA_HAS_SINK_FIELD, hasSink},
           {FLYDSL_SDPA_RDNA_BLOCK_M_FIELD, int64_t{128}},
           {FLYDSL_SDPA_AIW_BLOCK_THREADS_FIELD, int64_t{256}},
           {FLYDSL_SDPA_AIW_FILL_SYMBOL_FIELD, std::string("flash_attn_aiw_padfill_kernel_1")}};
    kernel.priority = 100;
    return kernel;
}

bool aiwMatches(const SdpaGraphSpec& spec, const KernelDefinition& kernel)
{
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    const auto bound = matchesGraph(FLYDSL_SDPA_AIW, fixture.context());
    return bound.has_value() && matchesKernel(FLYDSL_SDPA_AIW, fixture.context(), kernel, *bound);
}

TEST(TestFlydslSdpaAiwKernelMatch, AdmitsTheObjectBuiltForTheGraphAndDeclinesOtherAxes)
{
    const SdpaGraphSpec spec;
    EXPECT_TRUE(aiwMatches(spec, makeAiwKernel("bf16", 64, 0)));
    EXPECT_FALSE(aiwMatches(spec, makeAiwKernel("f16", 64, 0)));
    EXPECT_FALSE(aiwMatches(spec, makeAiwKernel("bf16", 128, 0)));
    EXPECT_FALSE(aiwMatches(spec, makeAiwKernel("bf16", 64, 1)));
    EXPECT_FALSE(aiwMatches(spec, makeAiwKernel("bf16", 64, 0, 64, 0, 0, int64_t{64}, 1)));
}

TEST(TestFlydslSdpaAiwKernelMatch, DeclinesAMainLaunchPastThirtyTwoBitWorkItemsInX)
{
    // One batch, one K head and one-row sequences: x is Hq workgroups of 256 threads, and
    // holds 2^24 - 1 of them before it passes 2^32 work-items.
    const auto object = makeAiwKernel("bf16", 64, 0);
    const auto heads = [](int64_t numHeads) {
        SdpaGraphSpec spec;
        spec.batch = 1;
        spec.heads = numHeads;
        spec.kvHeads = 1;
        spec.seqLenQ = 1;
        spec.seqLenKv = 1;
        return spec;
    };
    EXPECT_TRUE(aiwMatches(heads((int64_t{1} << 24) - 1), object));
    EXPECT_FALSE(aiwMatches(heads(int64_t{1} << 24), object));
}

// ---------------------------------------------------------------------------
// The softmax scale: any finite one up to 2^20 in magnitude, zero and negative included
// (PyTorch's and AOTriton's contract). The RDNA prefill and decode objects without a bias keep
// raw scores, so a scale that needs scaled scores runs on their bias objects with a zero bias;
// every aiw object scales first.
// ---------------------------------------------------------------------------

class TestFlydslSdpaRdnaScale : public ::testing::TestWithParam<SdpaScaleAccept>
{
};

TEST_P(TestFlydslSdpaRdnaScale, TakesTheScaleAndSaysWhetherItRunsOnTheZeroBias)
{
    SdpaGraphSpec spec;
    spec.scaleKind = GetParam().kind;
    spec.scale = GetParam().scale;
    const auto bound = bindingsFor(spec);
    EXPECT_EQ(boundInt(bound, FLYDSL_SDPA_RDNA_ZERO_BIAS_TOKEN), GetParam().scaledScores ? 1 : 0);
    // A graph with its own bias already runs on the bias objects.
    spec.withBias = true;
    EXPECT_EQ(boundInt(bindingsFor(spec), FLYDSL_SDPA_RDNA_ZERO_BIAS_TOKEN), 0);
}

INSTANTIATE_TEST_SUITE_P(,
                         TestFlydslSdpaRdnaScale,
                         ::testing::ValuesIn(sdpaScaleAccepts()),
                         [](const auto& info) { return info.param.name; });

TEST(TestFlydslSdpaRdnaScaleBinding, ARuntimeScaleIsNotKnownAtMatchAndRunsOnThePlainObjects)
{
    // Its value arrives at execute, after the object is chosen: the plain objects take it and
    // refuse there one they cannot serve.
    SdpaGraphSpec spec;
    spec.scaleKind = SdpaScale::RUNTIME_TENSOR;
    spec.scale = -0.5F;
    EXPECT_EQ(boundInt(bindingsFor(spec), FLYDSL_SDPA_RDNA_ZERO_BIAS_TOKEN), 0);
}

TEST(TestFlydslSdpaRdnaScaleKernelMatch, RunsANonPositiveScaleOnTheQueryDtypeBiasObject)
{
    for(const bool decode : {false, true})
    {
        SCOPED_TRACE(decode ? "decode" : "prefill");
        const auto& engine = engineFor(decode);
        const int64_t decodeFlag = decode ? 1 : 0;
        // A decode object's tile is 16 rows.
        const int64_t blockM = decode ? 16 : 128;
        const auto plain
            = makeFlydslSdpaRdnaKernel("bf16", 64, 0, blockM, 32, 1, 0, 64, decodeFlag);
        const auto biasF32
            = makeFlydslSdpaRdnaKernel("bf16", 64, 0, blockM, 32, 1, 1, 64, decodeFlag);
        const auto biasQ
            = makeFlydslSdpaRdnaKernel("bf16", 64, 0, blockM, 32, 1, 1, 64, decodeFlag, 0, 1);
        for(const float scale : {0.0F, -0.0F, -0.125F, 1.0e-40F})
        {
            SCOPED_TRACE(scale);
            SdpaGraphSpec spec;
            // One row: the decode bias objects take one 16-row tile.
            spec.seqLenQ = decode ? 1 : spec.seqLenQ;
            spec.scale = scale;
            const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
            const auto bound = bindingsFor(spec);
            EXPECT_FALSE(matchesKernel(engine, fixture.context(), plain, bound));
            EXPECT_FALSE(matchesKernel(engine, fixture.context(), biasF32, bound));
            EXPECT_TRUE(matchesKernel(engine, fixture.context(), biasQ, bound));
        }
        // A normal positive scale stays on the plain object.
        SdpaGraphSpec spec;
        spec.seqLenQ = decode ? 1 : spec.seqLenQ;
        spec.scale = std::numeric_limits<float>::min();
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto bound = bindingsFor(spec);
        EXPECT_TRUE(matchesKernel(engine, fixture.context(), plain, bound));
        EXPECT_FALSE(matchesKernel(engine, fixture.context(), biasQ, bound));
    }
}

TEST(TestFlydslSdpaRdnaScaleKernelMatch, ANonPositiveScaleWithItsOwnBiasKeepsTheBiasDtype)
{
    SdpaGraphSpec spec;
    spec.scale = -0.125F;
    spec.withBias = true;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    const auto bound = bindingsFor(spec);
    const auto biasF32 = makeFlydslSdpaRdnaKernel("bf16", 64, 0, 128, 32, 1, 1);
    const auto biasQ = makeFlydslSdpaRdnaKernel("bf16", 64, 0, 128, 32, 1, 1, 64, 0, 0, 1);
    EXPECT_TRUE(matchesKernel(FLYDSL_SDPA_RDNA, fixture.context(), biasF32, bound));
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA, fixture.context(), biasQ, bound));
}

TEST(TestFlydslSdpaRdnaScaleKernelMatch, PackedSequencesRunANonPositiveScaleOnTheZeroBias)
{
    // The zero bias is read at stride 0 on every axis, so packed sequences (which a graph's own
    // bias declines) run on the bias object too.
    SdpaGraphSpec spec;
    setPacked(spec, {100, 28}, {100, 28});
    spec.scale = -0.125F;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    const auto bound = matchesGraph(FLYDSL_SDPA_RDNA, fixture.context());
    ASSERT_TRUE(bound.has_value());
    EXPECT_EQ(boundInt(*bound, FLYDSL_SDPA_RDNA_ZERO_BIAS_TOKEN), 1);
    EXPECT_TRUE(matchesKernel(FLYDSL_SDPA_RDNA,
                              fixture.context(),
                              makeFlydslSdpaRdnaKernel("bf16", 64, 0, 128, 32, 1, 1, 64, 0, 0, 1),
                              *bound));
}

TEST(TestFlydslSdpaAiwScaleKernelMatch, RunsANonPositiveScaleOnThePlainObject)
{
    // Every aiw object scales its scores before the max, so it ignores the zero bias.
    for(const float scale : {0.0F, -0.125F, 1.0e-40F})
    {
        SCOPED_TRACE(scale);
        SdpaGraphSpec spec;
        spec.scale = scale;
        EXPECT_TRUE(aiwMatches(spec, makeAiwKernel("bf16", 64, 0)));
        EXPECT_FALSE(aiwMatches(spec, makeAiwKernel("bf16", 64, 0, 64, 1)));
    }
}

TEST(TestFlydslSdpaRdnaScaleWorkspace, HoldsTheZeroBiasAfterWhatTheLaunchTakesAlready)
{
    namespace sdpa = hip_kernel_provider::kernel_ingestor_engine::flydsl_sdpa;
    SdpaGraphSpec spec;
    spec.scale = -0.125F;
    spec.seqLenKv = 77;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    const auto bound = bindingsFor(spec);
    const auto biasQ = makeFlydslSdpaRdnaKernel("bf16", 64, 0, 128, 32, 1, 1, 64, 0, 0, 1);
    // 77 keys of 2 bytes, padded to 16.
    EXPECT_EQ(sdpa::zeroBiasBytes(77), 160U);
    EXPECT_EQ(dispatchHandler(FLYDSL_SDPA_RDNA).workspaceBytes(fixture.context(), bound, biasQ),
              160U);
    // A graph's own bias needs none.
    SdpaGraphSpec biased = spec;
    biased.withBias = true;
    biased.biasDataType = biased.dataType;
    const GraphFixture biasedFixture(buildFlydslSdpaRdnaGraph(biased));
    EXPECT_EQ(dispatchHandler(FLYDSL_SDPA_RDNA)
                  .workspaceBytes(biasedFixture.context(), bindingsFor(biased), biasQ),
              0U);
    // A decode launch: after its split partials (what the plain object takes), rounded up to
    // 16 bytes.
    spec.seqLenQ = 1;
    spec.seqLenKv = 4099;
    const GraphFixture decodeFixture(buildFlydslSdpaRdnaGraph(spec));
    const auto decodeBound = bindingsFor(spec);
    const auto& decode = dispatchHandler(FLYDSL_SDPA_RDNA_DECODE);
    const auto splitBytes
        = decode.workspaceBytes(decodeFixture.context(),
                                decodeBound,
                                makeFlydslSdpaRdnaKernel("bf16", 64, 0, 16, 32, 1, 0, 64, 1));
    EXPECT_GT(splitBytes, 0U);
    EXPECT_EQ(
        decode.workspaceBytes(decodeFixture.context(),
                              decodeBound,
                              makeFlydslSdpaRdnaKernel("bf16", 64, 0, 16, 32, 1, 1, 64, 1, 0, 1)),
        sdpa::zeroBiasOffset(splitBytes) + sdpa::zeroBiasBytes(4099));
}

TEST(TestFlydslSdpaAiwKernelMatch, RunsTheMaskedObjectForAnyBound)
{
    // The non-masked object applies no window, so every bound -- causal, a band, a left-only
    // window -- runs on the masked one.
    SdpaGraphSpec spec;
    for(const auto mask :
        {SdpaMask::TOP_LEFT_CAUSAL, SdpaMask::BOTTOM_RIGHT_CAUSAL, SdpaMask::SLIDING_WINDOW})
    {
        spec.mask = mask;
        EXPECT_TRUE(aiwMatches(spec, makeAiwKernel("bf16", 64, 1)));
        EXPECT_FALSE(aiwMatches(spec, makeAiwKernel("bf16", 64, 0)));
    }
    spec.mask = SdpaMask::NONE;
    spec.leftBound = 16;
    EXPECT_TRUE(aiwMatches(spec, makeAiwKernel("bf16", 64, 1))) << "a left-only window";
    EXPECT_FALSE(aiwMatches(spec, makeAiwKernel("bf16", 64, 0))) << "a left-only window";
}

TEST(TestFlydslSdpaAiwKernelMatch, APaddedTierServesMultiplesOfEightUpToItsTile)
{
    SdpaGraphSpec spec;
    const auto tier = makeAiwKernel("bf16", 0, 0, int64_t{96}, 0, 0, int64_t{0});
    for(const int64_t headDim : {16, 72, 80, 96})
    {
        spec.headDim = headDim;
        EXPECT_TRUE(aiwMatches(spec, tier)) << headDim;
    }
    for(const int64_t headDim : {100, 104, 128})
    {
        spec.headDim = headDim;
        EXPECT_FALSE(aiwMatches(spec, tier)) << headDim;
    }
}

TEST(TestFlydslSdpaAiwKernelMatch, APaddedTierServesAnyHeadDimPairUpToItsTile)
{
    // hdim_qk and hdim_vo are two runtime widths, so a padded tier serves V narrower or
    // wider than Q/K, each a multiple of 8 and the wider one within the tile.
    const auto tier
        = [](int64_t tile) { return makeAiwKernel("bf16", 0, 0, tile, 0, 0, int64_t{0}); };
    const auto pair = [](int64_t headDim, int64_t headDimV) {
        SdpaGraphSpec spec;
        spec.headDim = headDim;
        spec.valueHeadDim = headDimV;
        return spec;
    };
    EXPECT_TRUE(aiwMatches(pair(128, 64), tier(128)));
    EXPECT_TRUE(aiwMatches(pair(96, 128), tier(128))) << "V wider than Q/K";
    EXPECT_TRUE(aiwMatches(pair(200, 128), tier(224)));
    EXPECT_TRUE(aiwMatches(pair(256, 64), tier(256)));
    EXPECT_TRUE(aiwMatches(pair(64, 256), tier(256)));
    EXPECT_FALSE(aiwMatches(pair(96, 136), tier(128))) << "V past the tile";
    EXPECT_FALSE(aiwMatches(pair(136, 96), tier(128))) << "Q/K past the tile";
    EXPECT_FALSE(aiwMatches(pair(84, 64), tier(128))) << "Q/K not a multiple of 8";

    // V's width not a multiple of 8, on rows the vector loads still reach aligned (one batch,
    // one head, a padded row pitch), so only the width gate can decline it.
    auto oddV = pair(64, 60);
    oddV.batch = 1;
    oddV.heads = 1;
    oddV.kvHeads = 1;
    oddV.valueSequenceStride = 64;
    oddV.outputSequenceStride = 64;
    EXPECT_FALSE(aiwMatches(oddV, tier(128))) << "V not a multiple of 8";
    auto evenV = oddV;
    evenV.valueHeadDim = 56;
    EXPECT_TRUE(aiwMatches(evenV, tier(128))) << "the control";

    // An exact object serves only its own pair (MLA 192/128 is one).
    EXPECT_FALSE(aiwMatches(pair(96, 128), makeAiwKernel("bf16", 96, 0)));
    EXPECT_FALSE(aiwMatches(pair(192, 96), makeAiwKernel("bf16", 192, 0, 192, 0, 0, 128)));
    EXPECT_TRUE(aiwMatches(pair(192, 128), makeAiwKernel("bf16", 192, 0, 192, 0, 0, 128)));
}

TEST(TestFlydslSdpaAiwKernelMatch, PairsTheMaskObjectWithTheMasksDtype)
{
    SdpaGraphSpec spec;
    spec.withBias = true;
    spec.biasDataType = DataType::FLOAT;
    spec.alignment[FLYDSL_SDPA_RDNA_BIAS_UID] = 32;
    EXPECT_TRUE(aiwMatches(spec, makeAiwKernel("bf16", 64, 0, 64, 1, 1)));
    EXPECT_FALSE(aiwMatches(spec, makeAiwKernel("bf16", 64, 0, 64, 1, 0)));
    EXPECT_FALSE(aiwMatches(spec, makeAiwKernel("bf16", 64, 0)));
    spec.biasDataType = DataType::BFLOAT16;
    EXPECT_TRUE(aiwMatches(spec, makeAiwKernel("bf16", 64, 0, 64, 1, 0)));
    EXPECT_FALSE(aiwMatches(spec, makeAiwKernel("bf16", 64, 0, 64, 1, 1)));
}

TEST(TestFlydslSdpaAiwKernelMatch, PairsAPaddedTiersMaskVariantWithTheMasksDtype)
{
    // head_dim 80 runs on the padded tier up to 96, a mask on that tier's mask object in the
    // mask's dtype, as at an exact head_dim.
    const auto plain = makeAiwKernel("bf16", 0, 0, int64_t{96}, 0, 0, int64_t{0});
    const auto mask = makeAiwKernel("bf16", 0, 0, int64_t{96}, 1, 0, int64_t{0});
    const auto maskF32 = makeAiwKernel("bf16", 0, 0, int64_t{96}, 1, 1, int64_t{0});
    SdpaGraphSpec spec;
    spec.headDim = 80;
    EXPECT_TRUE(aiwMatches(spec, plain));
    EXPECT_FALSE(aiwMatches(spec, mask));
    EXPECT_FALSE(aiwMatches(spec, maskF32));
    spec.withBias = true;
    spec.biasDataType = DataType::FLOAT;
    spec.alignment[FLYDSL_SDPA_RDNA_BIAS_UID] = 32;
    EXPECT_TRUE(aiwMatches(spec, maskF32));
    EXPECT_FALSE(aiwMatches(spec, mask));
    EXPECT_FALSE(aiwMatches(spec, plain));
    spec.biasDataType = DataType::BFLOAT16;
    EXPECT_TRUE(aiwMatches(spec, mask));
    EXPECT_FALSE(aiwMatches(spec, maskF32));
    // The tier's head-dim range holds with a mask as without.
    spec.headDim = 104;
    EXPECT_FALSE(aiwMatches(spec, mask));
}

TEST(TestFlydslSdpaAiwKernelMatch, DeclinesRowsItsVectorLoadsCannotReachAligned)
{
    // The kernel moves rows as 16-byte vectors and promises LLVM that alignment: a row
    // pitch that is not a multiple of 8 elements would be read misaligned.
    SdpaGraphSpec spec;
    spec.valueSequenceStride = spec.kvHeads * spec.headDim + 8;
    EXPECT_TRUE(aiwMatches(spec, makeAiwKernel("bf16", 64, 0))) << "a padded, aligned pitch";
    spec.valueSequenceStride = spec.kvHeads * spec.headDim + 4;
    EXPECT_FALSE(aiwMatches(spec, makeAiwKernel("bf16", 64, 0))) << "a pitch of 8n + 4 elements";
}

TEST(TestFlydslSdpaAiwKernelMatch, DeclinesAMaskWhoseRowsItsVectorLoadsCannotReachAligned)
{
    // The mask is read 8 keys at a time at the vector's alignment: a packed mask's row
    // pitch is Skv, so 77 keys would start rows misaligned; 80, or 77 padded to 80, do not.
    SdpaGraphSpec spec;
    spec.withBias = true;
    spec.alignment[FLYDSL_SDPA_RDNA_BIAS_UID] = 32;
    spec.seqLenKv = 80;
    EXPECT_TRUE(aiwMatches(spec, makeAiwKernel("bf16", 64, 0, 64, 1, 1))) << "Skv 80";
    spec.seqLenKv = 77;
    EXPECT_FALSE(aiwMatches(spec, makeAiwKernel("bf16", 64, 0, 64, 1, 1))) << "Skv 77";
    spec.biasDims = {1, 1, spec.seqLenQ, spec.seqLenKv};
    spec.biasStrides = {spec.seqLenQ * 80, spec.seqLenQ * 80, 80, 1};
    EXPECT_TRUE(aiwMatches(spec, makeAiwKernel("bf16", 64, 0, 64, 1, 1))) << "Skv 77, pitch 80";
    // A mask that broadcasts over the queries steps no row at all.
    spec.biasDims = {spec.seqLenKv};
    spec.biasStrides = {1};
    EXPECT_TRUE(aiwMatches(spec, makeAiwKernel("bf16", 64, 0, 64, 1, 1))) << "[Skv] mask";
}

TEST(TestFlydslSdpaAiwKernelMatch, DeclinesAnF32MaskWhoseBaseIsNotAlignedTo32Bytes)
{
    // An f32 mask is loaded 8 x f32 at a time at that type's natural alignment, 32 bytes:
    // the schema's default 16 is not enough. A query-dtype mask needs only 16.
    SdpaGraphSpec spec;
    spec.withBias = true;
    spec.biasDataType = DataType::FLOAT;
    EXPECT_FALSE(aiwMatches(spec, makeAiwKernel("bf16", 64, 0, 64, 1, 1))) << "f32, 16 bytes";
    spec.alignment[FLYDSL_SDPA_RDNA_BIAS_UID] = 32;
    EXPECT_TRUE(aiwMatches(spec, makeAiwKernel("bf16", 64, 0, 64, 1, 1))) << "f32, 32 bytes";
    spec.alignment.clear();
    spec.biasDataType = DataType::BFLOAT16;
    EXPECT_TRUE(aiwMatches(spec, makeAiwKernel("bf16", 64, 0, 64, 1, 0))) << "bf16, 16 bytes";
}

TEST(TestFlydslSdpaAiwKernelMatch, DeclinesAMaskWhoseKeyAxisIsNotContiguous)
{
    // A mask stored key-major: the object reads eight adjacent keys per load.
    SdpaGraphSpec spec;
    spec.withBias = true;
    spec.biasDims = {1, 1, spec.seqLenQ, spec.seqLenKv};
    spec.biasStrides
        = {spec.seqLenQ * spec.seqLenKv, spec.seqLenQ * spec.seqLenKv, 1, spec.seqLenQ};
    EXPECT_FALSE(aiwMatches(spec, makeAiwKernel("bf16", 64, 0, 64, 1, 1)));
}

// ---------------------------------------------------------------------------
// Padding (per-batch lengths under padding_mask): the graph matcher binds it, only the aiw
// objects serve it
// ---------------------------------------------------------------------------

/// A padded graph every gate accepts: two batches of their own lengths.
SdpaGraphSpec paddedSpec()
{
    SdpaGraphSpec spec;
    setPadding(spec, {128, 37}, {100, 128});
    return spec;
}

TEST(TestFlydslSdpaVarlenGraph, BindsTheLengthTensorsUnderThePaddingMask)
{
    const GraphFixture padded(buildFlydslSdpaRdnaGraph(paddedSpec()));
    const auto bound = matchesGraph(FLYDSL_SDPA_RDNA, padded.context());
    ASSERT_TRUE(bound.has_value());
    EXPECT_EQ(boundInt(*bound, FLYDSL_SDPA_RDNA_SEQ_LEN_Q_TOKEN), FLYDSL_SDPA_RDNA_SEQ_LEN_Q_UID);
    EXPECT_EQ(boundInt(*bound, FLYDSL_SDPA_RDNA_SEQ_LEN_KV_TOKEN), FLYDSL_SDPA_RDNA_SEQ_LEN_KV_UID);

    const GraphFixture dense(buildFlydslSdpaRdnaGraph());
    const auto denseBound = matchesGraph(FLYDSL_SDPA_RDNA, dense.context());
    ASSERT_TRUE(denseBound.has_value());
    EXPECT_EQ(boundInt(*denseBound, FLYDSL_SDPA_RDNA_SEQ_LEN_Q_TOKEN), -1);
    EXPECT_EQ(boundInt(*denseBound, FLYDSL_SDPA_RDNA_SEQ_LEN_KV_TOKEN), -1);
}

TEST(TestFlydslSdpaVarlenGraph, ReadsBothLengthsWithoutThePaddingMaskAsPadding)
{
    // hipDNN's references read both length tensors as padding with padding_mask false (their
    // SEM-008); cuDNN would refuse the graph. Bound as padding, on every engine.
    auto spec = paddedSpec();
    spec.paddingMask = false;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    for(const auto* engine : {&FLYDSL_SDPA_RDNA, &FLYDSL_SDPA_RDNA_DECODE, &FLYDSL_SDPA_AIW})
    {
        const auto bound = matchesGraph(*engine, fixture.context());
        ASSERT_TRUE(bound.has_value()) << engine->engineName;
        EXPECT_EQ(boundInt(*bound, FLYDSL_SDPA_RDNA_SEQ_LEN_Q_TOKEN),
                  FLYDSL_SDPA_RDNA_SEQ_LEN_Q_UID);
        EXPECT_EQ(boundInt(*bound, FLYDSL_SDPA_RDNA_SEQ_LEN_KV_TOKEN),
                  FLYDSL_SDPA_RDNA_SEQ_LEN_KV_UID);
    }
}

TEST(TestFlydslSdpaVarlenGraph, BindsLengthsOfOneBatchWhateverTheirStride)
{
    SdpaGraphSpec spec;
    spec.batch = 1;
    setPadding(spec, {100}, {50});
    spec.seqLenBatchStride = 7;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_RDNA, fixture.context()).has_value());
}

/// The shared padding decline table (sdpaPaddingDeclines), on a padded graph the matcher
/// accepts.
std::vector<SdpaFieldDecline> paddingDeclines()
{
    return sdpaPaddingDeclines(paddedSpec);
}

INSTANTIATE_TEST_SUITE_P(Padding,
                         TestFlydslSdpaRdnaFieldDeclines,
                         ::testing::ValuesIn(paddingDeclines()),
                         [](const auto& info) { return info.param.name; });

TEST(TestFlydslSdpaVarlenKernelMatch, AdmitsAPaddedGraphOnEveryRdnaEngine)
{
    // Every object reads the per-batch lengths at runtime (RDNA kernel modification 26; the
    // aiw kernel's varlen path), so the objects that serve a graph dense serve it padded.
    struct Case
    {
        const PackSymbols* engine;
        KernelDefinition kernel;
        int64_t seqLenQ;
    };
    for(const auto& c :
        {Case{&FLYDSL_SDPA_RDNA, makeFlydslSdpaRdnaKernel("bf16", 64, 0), 128},
         Case{&FLYDSL_SDPA_RDNA_DECODE,
              makeFlydslSdpaRdnaKernel("bf16", 64, 0, 16, 32, 1, 0, std::nullopt, 1),
              1},
         Case{&FLYDSL_SDPA_AIW, makeAiwKernel("bf16", 64, 0), 128}})
    {
        SdpaGraphSpec padded;
        padded.seqLenQ = c.seqLenQ;
        setPadding(padded, {static_cast<int32_t>(c.seqLenQ), 1}, {100, 128});
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(padded));
        const auto bound = matchesGraph(*c.engine, fixture.context());
        ASSERT_TRUE(bound.has_value());
        EXPECT_TRUE(matchesKernel(*c.engine, fixture.context(), c.kernel, *bound))
            << c.engine->engineName;
    }
}

TEST(TestFlydslSdpaVarlenKernelMatch, DeclinesAPaddedGraphOnAnAiwObjectWithoutAFillKernel)
{
    // A padded graph's padded rows are written by the object's fill kernel (aiw modification
    // 10): an object that names none declines it, and still serves the graph dense.
    auto kernel = makeAiwKernel("bf16", 64, 0);
    kernel.metadata.erase(FLYDSL_SDPA_AIW_FILL_SYMBOL_FIELD);
    EXPECT_FALSE(aiwMatches(paddedSpec(), kernel));
    EXPECT_TRUE(aiwMatches(SdpaGraphSpec{}, kernel));
    EXPECT_TRUE(aiwMatches(paddedSpec(), makeAiwKernel("bf16", 64, 0)));

    // A fill grid of more than 65,535 tiles of 16 rows (its y extent) declines too; the main
    // kernel's tiles of 128 rows still fit, so the graph is served dense.
    auto longPadded = paddedSpec();
    longPadded.seqLenQ = 1100000;
    EXPECT_FALSE(aiwMatches(longPadded, makeAiwKernel("bf16", 64, 0)));
    longPadded.paddingMask = false;
    longPadded.seqLensQ.clear();
    longPadded.seqLensKv.clear();
    EXPECT_TRUE(aiwMatches(longPadded, makeAiwKernel("bf16", 64, 0)));
}

TEST(TestFlydslSdpaVarlenKernelMatch, AdmitsABottomRightWindowUnderPaddingOnRdna)
{
    // The RDNA kernels compute each batch's diagonal from its own lengths for every bound;
    // only the aiw kernel takes one literal window per launch.
    auto window = paddedSpec();
    window.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    window.leftBound = 16;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(window));
    const auto bound = matchesGraph(FLYDSL_SDPA_RDNA, fixture.context());
    ASSERT_TRUE(bound.has_value());
    EXPECT_TRUE(matchesKernel(
        FLYDSL_SDPA_RDNA, fixture.context(), makeFlydslSdpaRdnaKernel("bf16", 64, 1), *bound));
    EXPECT_FALSE(aiwMatches(window, makeAiwKernel("bf16", 64, 1)));
}

TEST(TestFlydslSdpaVarlenKernelMatch, AdmitsEveryMaskTheAiwKernelResolvesPerSequence)
{
    for(const auto mask :
        {SdpaMask::TOP_LEFT_CAUSAL, SdpaMask::BOTTOM_RIGHT_CAUSAL, SdpaMask::SLIDING_WINDOW})
    {
        auto spec = paddedSpec();
        spec.mask = mask;
        EXPECT_TRUE(aiwMatches(spec, makeAiwKernel("bf16", 64, 1)));
    }
    // A top-left band: one literal bound is right for every sequence.
    auto band = paddedSpec();
    band.rightBound = 5;
    EXPECT_TRUE(aiwMatches(band, makeAiwKernel("bf16", 64, 1)));
}

TEST(TestFlydslSdpaVarlenKernelMatch, DeclinesABottomRightWindowOrBandUnderPadding)
{
    // A bottom-right diagonal at each batch's own Skv_b - Sq_b: the kernel resolves only
    // bottom-right causal per sequence, so any other bottom-right bound declines padded and
    // is served dense.
    auto window = paddedSpec();
    window.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    window.leftBound = 16;
    auto band = paddedSpec();
    band.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    band.rightBound = 3;
    auto leftOnly = paddedSpec();
    leftOnly.diagonalAlignment
        = hipdnn_flatbuffers_sdk::data_objects::DiagonalAlignment::BOTTOM_RIGHT;
    leftOnly.leftBound = 16;
    for(auto* spec : {&window, &band, &leftOnly})
    {
        EXPECT_FALSE(aiwMatches(*spec, makeAiwKernel("bf16", 64, 1)));
        spec->paddingMask = false;
        spec->seqLensQ.clear();
        spec->seqLensKv.clear();
        EXPECT_TRUE(aiwMatches(*spec, makeAiwKernel("bf16", 64, 1)));
    }
}

// ---------------------------------------------------------------------------
// Packed (THD) sequences, compact: Q/O and K/V ragged through cumulative token tables. The
// graph matcher binds the tables; the aiw objects read them, the RDNA objects decline.
// ---------------------------------------------------------------------------

/// Two sequences packed end to end, the LSE packed alike.
SdpaGraphSpec packedSpec()
{
    SdpaGraphSpec spec;
    spec.stats = SdpaStats::LSE;
    setPacked(spec, {128, 37}, {100, 128});
    return spec;
}

TEST(TestFlydslSdpaPackedGraph, BindsTheTablesOfPackedOperands)
{
    const GraphFixture packed(buildFlydslSdpaRdnaGraph(packedSpec()));
    const auto bound = matchesGraph(FLYDSL_SDPA_AIW, packed.context());
    ASSERT_TRUE(bound.has_value());
    EXPECT_EQ(boundInt(*bound, FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_TOKEN),
              FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID);
    EXPECT_EQ(boundInt(*bound, FLYDSL_SDPA_RDNA_RAGGED_OFFSET_KV_TOKEN),
              FLYDSL_SDPA_RDNA_RAGGED_OFFSET_KV_UID);
    EXPECT_EQ(boundInt(*bound, FLYDSL_SDPA_RDNA_SEQ_LEN_Q_TOKEN), -1);
    EXPECT_EQ(boundInt(*bound, FLYDSL_SDPA_RDNA_STATS_TOKEN), FLYDSL_SDPA_RDNA_STATS_UID);

    const GraphFixture dense(buildFlydslSdpaRdnaGraph());
    const auto denseBound = matchesGraph(FLYDSL_SDPA_AIW, dense.context());
    ASSERT_TRUE(denseBound.has_value());
    EXPECT_EQ(boundInt(*denseBound, FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_TOKEN), -1);
    EXPECT_EQ(boundInt(*denseBound, FLYDSL_SDPA_RDNA_RAGGED_OFFSET_KV_TOKEN), -1);
}

TEST(TestFlydslSdpaPackedGraph, AcceptsOneTableForQueriesAndKeysAndNoLse)
{
    // Self-attention: one table for every operand.
    auto shared = packedSpec();
    setPacked(shared, {128, 37}, {128, 37});
    shared.raggedOffsetOf[FLYDSL_SDPA_RDNA_K_UID] = FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID;
    shared.raggedOffsetOf[FLYDSL_SDPA_RDNA_V_UID] = FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID;
    const GraphFixture sharedFixture(buildFlydslSdpaRdnaGraph(shared));
    const auto bound = matchesGraph(FLYDSL_SDPA_AIW, sharedFixture.context());
    ASSERT_TRUE(bound.has_value());
    EXPECT_EQ(boundInt(*bound, FLYDSL_SDPA_RDNA_RAGGED_OFFSET_KV_TOKEN),
              FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID);

    auto noLse = packedSpec();
    noLse.stats = SdpaStats::NONE;
    const GraphFixture noLseFixture(buildFlydslSdpaRdnaGraph(noLse));
    EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_AIW, noLseFixture.context()).has_value());
}

TEST(TestFlydslSdpaPackedGraph, BindsTheLengthsOfPackedSequencesWithOrWithoutThePaddingMask)
{
    // cuDNN's packed form with lengths: each table entry a slot, the lengths its rows and keys.
    for(const bool paddingMask : {true, false})
    {
        auto spec = packedSpec();
        setPadding(spec, {100, 37}, {90, 64});
        spec.paddingMask = paddingMask;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto bound = matchesGraph(FLYDSL_SDPA_RDNA, fixture.context());
        ASSERT_TRUE(bound.has_value()) << paddingMask;
        EXPECT_EQ(boundInt(*bound, FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_TOKEN),
                  FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID);
        EXPECT_EQ(boundInt(*bound, FLYDSL_SDPA_RDNA_RAGGED_OFFSET_KV_TOKEN),
                  FLYDSL_SDPA_RDNA_RAGGED_OFFSET_KV_UID);
        EXPECT_EQ(boundInt(*bound, FLYDSL_SDPA_RDNA_SEQ_LEN_Q_TOKEN),
                  FLYDSL_SDPA_RDNA_SEQ_LEN_Q_UID);
        EXPECT_EQ(boundInt(*bound, FLYDSL_SDPA_RDNA_SEQ_LEN_KV_TOKEN),
                  FLYDSL_SDPA_RDNA_SEQ_LEN_KV_UID);
    }
}

TEST(TestFlydslSdpaPackedKernelMatch, RunsPackedSequencesWithLengthsOnRdnaPrefillAndAiw)
{
    // The RDNA prefill and aiw kernels read both per-batch lengths and packed tables; the decode
    // objects decline packed graphs.
    auto spec = packedSpec();
    setPadding(spec, {100, 37}, {90, 64});
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    for(const auto* engine : {&FLYDSL_SDPA_RDNA, &FLYDSL_SDPA_RDNA_DECODE, &FLYDSL_SDPA_AIW})
    {
        const auto bound = matchesGraph(*engine, fixture.context());
        ASSERT_TRUE(bound.has_value()) << engine->engineName;
        const auto kernel
            = engine == &FLYDSL_SDPA_AIW
                  ? makeAiwKernel("bf16", 64, 0)
                  : makeFlydslSdpaRdnaKernel("bf16",
                                             64,
                                             0,
                                             engine == &FLYDSL_SDPA_RDNA ? 64 : 16,
                                             32,
                                             1,
                                             0,
                                             std::nullopt,
                                             engine == &FLYDSL_SDPA_RDNA_DECODE ? 1 : 0);
        EXPECT_EQ(matchesKernel(*engine, fixture.context(), kernel, *bound),
                  engine != &FLYDSL_SDPA_RDNA_DECODE)
            << engine->engineName;
    }
    // The aiw object serves either half alone (the controls).
    EXPECT_TRUE(aiwMatches(packedSpec(), makeAiwKernel("bf16", 64, 0)));
    const auto padded = paddedSpec();
    EXPECT_TRUE(aiwMatches(padded, makeAiwKernel("bf16", 64, 0)));
}

TEST(TestFlydslSdpaPackedGraph, ServesHeadMajorPackedOperands)
{
    struct Mode
    {
        const char* label;
        bool withLengths;
        bool omitSeqLenQ;
        bool expectAiw;
    };
    for(const Mode mode : {Mode{"compact", false, false, true},
                           Mode{"with lengths", true, false, true},
                           Mode{"seqused_k only", true, true, true}})
    {
        SCOPED_TRACE(mode.label);
        auto spec = packedSpec();
        spec.layout = SdpaLayout::BHSD;
        if(mode.withLengths)
        {
            setPadding(spec, {100, 37}, {90, 64});
            spec.omitSeqLenQ = mode.omitSeqLenQ;
        }
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto rdnaBound = matchesGraph(FLYDSL_SDPA_RDNA, fixture.context());
        ASSERT_TRUE(rdnaBound.has_value());
        EXPECT_TRUE(matchesKernel(FLYDSL_SDPA_RDNA,
                                  fixture.context(),
                                  makeFlydslSdpaRdnaKernel("bf16", 64, 0),
                                  *rdnaBound));
        const auto aiwBound = matchesGraph(FLYDSL_SDPA_AIW, fixture.context());
        ASSERT_TRUE(aiwBound.has_value());
        EXPECT_EQ(matchesKernel(
                      FLYDSL_SDPA_AIW, fixture.context(), makeAiwKernel("bf16", 64, 0), *aiwBound),
                  mode.expectAiw);
    }
    auto overlapping = packedSpec();
    overlapping.layout = SdpaLayout::BHSD;
    overlapping.querySequenceStride = 8;
    overlapping.raggedMultiplierOf[FLYDSL_SDPA_RDNA_Q_UID] = 8;
    const GraphFixture overlappingFixture(buildFlydslSdpaRdnaGraph(overlapping));
    EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_RDNA, overlappingFixture.context()).has_value());
    EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_AIW, overlappingFixture.context()).has_value());
    {
        SCOPED_TRACE("Sq == 1 valid token-major B=2");
        auto tokenMajorSingle = packedSpec();
        tokenMajorSingle.seqLenQ = 1;
        tokenMajorSingle.packedSeqLensQ = {1, 1};
        tokenMajorSingle.layout = SdpaLayout::BSHD;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(tokenMajorSingle));
        EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_RDNA, fixture.context()).has_value());
        EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_AIW, fixture.context()).has_value());
    }
    {
        SCOPED_TRACE("Sq == 1 valid head-major B=2");
        auto headMajorSingle = packedSpec();
        headMajorSingle.seqLenQ = 1;
        headMajorSingle.packedSeqLensQ = {1, 1};
        headMajorSingle.layout = SdpaLayout::BHSD;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(headMajorSingle));
        EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_RDNA, fixture.context()).has_value());
        EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_AIW, fixture.context()).has_value());
    }
    {
        SCOPED_TRACE("Sq == 1 single-batch head-major B=1");
        auto singleBatch = packedSpec();
        singleBatch.batch = 1;
        singleBatch.seqLenQ = 1;
        setPacked(singleBatch, {1}, {100});
        singleBatch.layout = SdpaLayout::BHSD;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(singleBatch));
        EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_RDNA, fixture.context()).has_value());
        EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_AIW, fixture.context()).has_value());
    }
}

/// The shared packed decline table (sdpaPackedDeclines), on a packed graph the matcher
/// accepts.
std::vector<SdpaFieldDecline> packedDeclines()
{
    return sdpaPackedDeclines(packedSpec);
}

INSTANTIATE_TEST_SUITE_P(Packed,
                         TestFlydslSdpaRdnaFieldDeclines,
                         ::testing::ValuesIn(packedDeclines()),
                         [](const auto& info) { return info.param.name; });

TEST(TestFlydslSdpaPackedKernelMatch, RunsOnTheAiwAndRdnaPrefillObjectsOnly)
{
    // The aiw kernel reads the tables (VarlenBits STACKED, CUMULATIVE, REUSE), and so does the
    // RDNA prefill kernel (modification 29: bit 3 of its flags); the decode kernel and its
    // merge index every operand by batch, so a decode object declines a packed graph it
    // serves dense.
    struct Case
    {
        const PackSymbols* engine;
        KernelDefinition kernel;
        int64_t seqLenQ;
        bool servesPacked;
    };
    for(const auto& c :
        {Case{&FLYDSL_SDPA_AIW, makeAiwKernel("bf16", 64, 0), 128, true},
         Case{&FLYDSL_SDPA_RDNA, makeFlydslSdpaRdnaKernel("bf16", 64, 0), 128, true},
         Case{&FLYDSL_SDPA_RDNA,
              makeFlydslSdpaRdnaKernel(
                  "bf16", 0, 0, 64, 32, 1, 0, int64_t{128}, 0, 1, 0, int64_t{0}),
              128,
              true},
         Case{&FLYDSL_SDPA_RDNA_DECODE,
              makeFlydslSdpaRdnaKernel("bf16", 64, 0, 16, 32, 1, 0, std::nullopt, 1),
              1,
              false}})
    {
        SdpaGraphSpec dense;
        dense.seqLenQ = c.seqLenQ;
        auto packed = dense;
        setPacked(packed, {static_cast<int32_t>(c.seqLenQ), 1}, {100, 128});
        for(const auto& [spec, served] :
            {std::pair{&dense, true}, std::pair{&packed, c.servesPacked}})
        {
            const GraphFixture fixture(buildFlydslSdpaRdnaGraph(*spec));
            const auto bound = matchesGraph(*c.engine, fixture.context());
            ASSERT_TRUE(bound.has_value()) << c.engine->engineName;
            EXPECT_EQ(matchesKernel(*c.engine, fixture.context(), c.kernel, *bound), served)
                << c.engine->engineName << (spec == &packed ? " packed" : " dense");
        }
    }
}

TEST(TestFlydslSdpaPackedKernelMatch, ResolvesOnlyBottomRightCausalPerSequence)
{
    // As under padding: each packed sequence has its own lengths, and the aiw kernel resolves
    // only bottom-right causal per sequence; top-left bounds are one literal for all.
    for(const auto mask :
        {SdpaMask::TOP_LEFT_CAUSAL, SdpaMask::BOTTOM_RIGHT_CAUSAL, SdpaMask::SLIDING_WINDOW})
    {
        auto spec = packedSpec();
        spec.mask = mask;
        EXPECT_TRUE(aiwMatches(spec, makeAiwKernel("bf16", 64, 1)));
    }
    auto window = packedSpec();
    window.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    window.leftBound = 16;
    EXPECT_FALSE(aiwMatches(window, makeAiwKernel("bf16", 64, 1)));
    window.packedSeqLensQ.clear();
    window.packedSeqLensKv.clear();
    window.packedStats = false;
    EXPECT_TRUE(aiwMatches(window, makeAiwKernel("bf16", 64, 1)));
}

TEST(TestFlydslSdpaPackedKernelMatch, ServesEveryMaskPackedOnTheRdnaPrefillObjects)
{
    // The RDNA prefill kernel moves every bottom-right bound with each sequence's own lengths
    // (modification 26), packed as padded, so a bottom-right window or band runs packed too.
    const auto causalKernel = makeFlydslSdpaRdnaKernel("bf16", 64, 1);
    for(const auto mask :
        {SdpaMask::TOP_LEFT_CAUSAL, SdpaMask::BOTTOM_RIGHT_CAUSAL, SdpaMask::SLIDING_WINDOW})
    {
        auto spec = packedSpec();
        spec.mask = mask;
        spec.leftBound = 16;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto bound = matchesGraph(FLYDSL_SDPA_RDNA, fixture.context());
        ASSERT_TRUE(bound.has_value());
        EXPECT_TRUE(matchesKernel(FLYDSL_SDPA_RDNA, fixture.context(), causalKernel, *bound));
    }
}

// ---------------------------------------------------------------------------
// Dropout: the graph matcher binds a probability with its seed and offset, only the aiw
// dropout objects apply it
// ---------------------------------------------------------------------------

/// A graph that drops with probability 0.1, from a device INT64 seed and offset.
SdpaGraphSpec droppingSpec()
{
    SdpaGraphSpec spec;
    setDropout(spec, 0.1F);
    return spec;
}

/// An aiw object built with dropout.
KernelDefinition makeAiwDropoutKernel(const std::string& dtype, int64_t headDim, int64_t masked)
{
    auto kernel = makeAiwKernel(dtype, headDim, masked);
    kernel.metadata[FLYDSL_SDPA_AIW_HAS_DROPOUT_FIELD] = int64_t{1};
    return kernel;
}

TEST(TestFlydslSdpaDropoutGraph, BindsTheProbabilitySeedAndOffset)
{
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(droppingSpec()));
    const auto bound = matchesGraph(FLYDSL_SDPA_RDNA, fixture.context());
    ASSERT_TRUE(bound.has_value());
    const auto bits = static_cast<int32_t>(boundInt(*bound, FLYDSL_SDPA_RDNA_DROPOUT_P_TOKEN));
    float probability = 0.0F;
    std::memcpy(&probability, &bits, sizeof(probability));
    EXPECT_EQ(probability, 0.1F);
    EXPECT_EQ(boundInt(*bound, FLYDSL_SDPA_RDNA_DROPOUT_SEED_TOKEN),
              FLYDSL_SDPA_RDNA_DROPOUT_SEED_UID);
    EXPECT_EQ(boundInt(*bound, FLYDSL_SDPA_RDNA_DROPOUT_OFFSET_TOKEN),
              FLYDSL_SDPA_RDNA_DROPOUT_OFFSET_UID);

    const GraphFixture dense(buildFlydslSdpaRdnaGraph());
    const auto denseBound = matchesGraph(FLYDSL_SDPA_RDNA, dense.context());
    ASSERT_TRUE(denseBound.has_value());
    EXPECT_EQ(boundInt(*denseBound, FLYDSL_SDPA_RDNA_DROPOUT_P_TOKEN), 0);
    EXPECT_EQ(boundInt(*denseBound, FLYDSL_SDPA_RDNA_DROPOUT_SEED_TOKEN), -1);
    EXPECT_EQ(boundInt(*denseBound, FLYDSL_SDPA_RDNA_DROPOUT_OFFSET_TOKEN), -1);
}

/// The seed and offset in every form the matcher takes.
std::vector<AcceptedCase> dropoutAccepts()
{
    const auto with = [](const std::function<void(SdpaGraphSpec&)>& edit) {
        auto spec = droppingSpec();
        edit(spec);
        return spec;
    };
    return {
        AcceptedCase{"DeviceInt64SeedAndOffset", droppingSpec()},
        AcceptedCase{"SeedAndOffsetPassedByValue", with([](SdpaGraphSpec& s) {
                         s.passByValueTensors.insert(FLYDSL_SDPA_RDNA_DROPOUT_SEED_UID);
                         s.passByValueTensors.insert(FLYDSL_SDPA_RDNA_DROPOUT_OFFSET_UID);
                     })},
        AcceptedCase{"Int32SeedAndOffsetPassedByValue", with([](SdpaGraphSpec& s) {
                         s.passByValueTensors.insert(FLYDSL_SDPA_RDNA_DROPOUT_SEED_UID);
                         s.passByValueTensors.insert(FLYDSL_SDPA_RDNA_DROPOUT_OFFSET_UID);
                         s.dropoutSeedDataType = DataType::INT32;
                         s.dropoutOffsetDataType = DataType::INT32;
                     })},
        AcceptedCase{"ProbabilityZeroAlone", with([](SdpaGraphSpec& s) {
                         s.withDropoutSeed = false;
                         s.withDropoutOffset = false;
                         s.dropoutProbability = 0.0F;
                     })},
        AcceptedCase{"ProbabilityZeroWithSeedAndOffset",
                     with([](SdpaGraphSpec& s) { s.dropoutProbability = 0.0F; })},
        AcceptedCase{"ProbabilityZeroUnderPadding", with([](SdpaGraphSpec& s) {
                         s.dropoutProbability = 0.0F;
                         setPadding(s, {128, 3}, {128, 40});
                     })},
        AcceptedCase{"ProbabilityJustBelowOne",
                     with([](SdpaGraphSpec& s) { s.dropoutProbability = 0.99F; })},
        // Under padding, as on CDNA: each batch's mask is drawn at the graph's declared
        // extents, so a padded graph drops as its dense form does.
        AcceptedCase{"UnderPadding",
                     with([](SdpaGraphSpec& s) { setPadding(s, {128, 3}, {128, 40}); })},
        AcceptedCase{"UnderPaddingWithoutThePaddingMask", with([](SdpaGraphSpec& s) {
                         setPadding(s, {128, 3}, {128, 40});
                         s.paddingMask = false;
                     })},
        AcceptedCase{"WithABiasUnderPadding", with([](SdpaGraphSpec& s) {
                         setPadding(s, {128, 3}, {128, 41});
                         s.withBias = true;
                         s.biasDataType = s.dataType;
                     })},
        AcceptedCase{"WithAnF32BiasUnderPadding", with([](SdpaGraphSpec& s) {
                         setPadding(s, {128, 3}, {128, 41});
                         s.withBias = true;
                         s.biasDataType = DataType::FLOAT;
                     })},
        AcceptedCase{"WithAnRngDumpUnderPadding", with([](SdpaGraphSpec& s) {
                         setDropoutWithRngDump(s, 0.1F);
                         setPadding(s, {128, 3}, {128, 40});
                     })},
        AcceptedCase{"WithGqaAndBottomRightCausalUnderPadding", with([](SdpaGraphSpec& s) {
                         s.kvHeads = 2;
                         s.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
                         setPadding(s, {128, 3}, {128, 40});
                     })},
        // Packed (THD): each sequence draws at the graph's extents and at positions within
        // the sequence, AOTriton's varlen counters, so a packed graph drops as its dense form
        // does: compact, with per-batch lengths, through one table, without the LSE, with
        // GQA and either corner, and with its (dense) RNG dump.
        AcceptedCase{"Packed", with([](SdpaGraphSpec& s) {
                         s.stats = SdpaStats::LSE;
                         setPacked(s, {128, 37}, {100, 128});
                     })},
        AcceptedCase{"PackedWithLengths", with([](SdpaGraphSpec& s) {
                         setPacked(s, {128, 37}, {100, 128});
                         setPadding(s, {100, 37}, {90, 64});
                     })},
        AcceptedCase{"PackedWithLengthsWithoutThePaddingMask", with([](SdpaGraphSpec& s) {
                         setPacked(s, {128, 37}, {100, 128});
                         setPadding(s, {100, 37}, {90, 64});
                         s.paddingMask = false;
                     })},
        AcceptedCase{"PackedThroughOneTable", with([](SdpaGraphSpec& s) {
                         setPacked(s, {128, 37}, {128, 37});
                         s.raggedOffsetOf[FLYDSL_SDPA_RDNA_K_UID]
                             = FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID;
                         s.raggedOffsetOf[FLYDSL_SDPA_RDNA_V_UID]
                             = FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID;
                     })},
        AcceptedCase{"PackedWithGqaAndBottomRightCausal", with([](SdpaGraphSpec& s) {
                         s.kvHeads = 2;
                         s.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
                         setPacked(s, {128, 37}, {100, 128});
                     })},
        AcceptedCase{"PackedWithAnRngDump", with([](SdpaGraphSpec& s) {
                         setDropoutWithRngDump(s, 0.1F);
                         setPacked(s, {128, 37}, {100, 128});
                     })},
    };
}

INSTANTIATE_TEST_SUITE_P(Dropout,
                         TestFlydslSdpaRdnaGraphAccepts,
                         ::testing::ValuesIn(dropoutAccepts()),
                         [](const auto& info) { return info.param.name; });

/// The shared dropout decline table (sdpaDropoutDeclines), with the RDNA cases, on a
/// dropping graph the matcher accepts.
std::vector<SdpaFieldDecline> dropoutDeclines()
{
    return sdpaDropoutDeclines(SdpaFamily::RDNA, droppingSpec);
}

INSTANTIATE_TEST_SUITE_P(Dropout,
                         TestFlydslSdpaRdnaFieldDeclines,
                         ::testing::ValuesIn(dropoutDeclines()),
                         [](const auto& info) { return info.param.name; });

/// Packed sequences (THD) that drop: the same packing, the LSE packed alike.
SdpaGraphSpec packedDroppingSpec()
{
    auto spec = packedSpec();
    setDropout(spec, 0.1F);
    return spec;
}

// Every dropout gate holds over packed sequences too.
INSTANTIATE_TEST_SUITE_P(PackedDropout,
                         TestFlydslSdpaRdnaFieldDeclines,
                         ::testing::ValuesIn(sdpaDropoutDeclines(SdpaFamily::RDNA,
                                                                 packedDroppingSpec)),
                         [](const auto& info) { return info.param.name; });

// Every packing gate holds when the packed graph drops, and so does every RNG dump gate over
// packed operands.
INSTANTIATE_TEST_SUITE_P(PackedAndDropping,
                         TestFlydslSdpaRdnaFieldDeclines,
                         ::testing::ValuesIn(sdpaPackedDeclines(packedDroppingSpec)),
                         [](const auto& info) { return info.param.name; });
INSTANTIATE_TEST_SUITE_P(PackedRngDump,
                         TestFlydslSdpaRdnaFieldDeclines,
                         ::testing::ValuesIn(sdpaDeclinesOver(sdpaPackedRngDumpDeclines(),
                                                              packedSpec)),
                         [](const auto& info) { return info.param.name; });

TEST(TestFlydslSdpaPackedKernelMatch, DropsOnTheAiwAndRdnaPrefillDropoutObjectsOnly)
{
    // A packed graph that drops runs where packed sequences and dropout both run: the aiw and
    // RDNA prefill dropout objects. Their plain twins and the decode objects (which never drop
    // and index by batch) decline it.
    auto spec = packedDroppingSpec();
    spec.kvHeads = 2;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    auto prefillDropout = makeFlydslSdpaRdnaKernel("bf16", 64, 1);
    prefillDropout.metadata[FLYDSL_SDPA_AIW_HAS_DROPOUT_FIELD] = int64_t{1};
    {
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto bound = matchesGraph(FLYDSL_SDPA_RDNA, fixture.context());
        ASSERT_TRUE(bound.has_value());
        EXPECT_TRUE(matchesKernel(FLYDSL_SDPA_RDNA, fixture.context(), prefillDropout, *bound));
        EXPECT_FALSE(matchesKernel(
            FLYDSL_SDPA_RDNA, fixture.context(), makeFlydslSdpaRdnaKernel("bf16", 64, 1), *bound));
    }
    {
        auto decode = spec;
        decode.seqLenQ = 1;
        setPacked(decode, {1, 1}, {100, 128});
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(decode));
        const auto bound = matchesGraph(FLYDSL_SDPA_RDNA_DECODE, fixture.context());
        ASSERT_TRUE(bound.has_value());
        EXPECT_FALSE(
            matchesKernel(FLYDSL_SDPA_RDNA_DECODE,
                          fixture.context(),
                          makeFlydslSdpaRdnaKernel("bf16", 64, 1, 16, 32, 1, 0, std::nullopt, 1),
                          *bound));
    }
    EXPECT_TRUE(aiwMatches(spec, makeAiwDropoutKernel("bf16", 64, 1)));
    EXPECT_FALSE(aiwMatches(spec, makeAiwKernel("bf16", 64, 1)));
}

TEST(TestFlydslSdpaDropoutKernelMatch, LeavesADroppingGraphToTheAiwDropoutObjects)
{
    // Prefill and decode: the plain objects serve probability 0 and decline a drop.
    struct Case
    {
        const PackSymbols* engine;
        KernelDefinition kernel;
        int64_t seqLenQ;
    };
    for(const auto& c :
        {Case{&FLYDSL_SDPA_RDNA, makeFlydslSdpaRdnaKernel("bf16", 64, 0), 128},
         Case{&FLYDSL_SDPA_RDNA_DECODE,
              makeFlydslSdpaRdnaKernel("bf16", 64, 0, 16, 32, 1, 0, std::nullopt, 1),
              1}})
    {
        auto zero = droppingSpec();
        zero.seqLenQ = c.seqLenQ;
        zero.dropoutProbability = 0.0F;
        auto dropping = zero;
        dropping.dropoutProbability = 0.25F;
        const GraphFixture zeroFixture(buildFlydslSdpaRdnaGraph(zero));
        const GraphFixture droppingFixture(buildFlydslSdpaRdnaGraph(dropping));
        const auto zeroBound = matchesGraph(*c.engine, zeroFixture.context());
        const auto droppingBound = matchesGraph(*c.engine, droppingFixture.context());
        ASSERT_TRUE(zeroBound.has_value());
        ASSERT_TRUE(droppingBound.has_value());
        EXPECT_TRUE(matchesKernel(*c.engine, zeroFixture.context(), c.kernel, *zeroBound))
            << c.engine->engineName;
        EXPECT_FALSE(matchesKernel(*c.engine, droppingFixture.context(), c.kernel, *droppingBound))
            << c.engine->engineName;
    }

    // RDNA prefill (kernel modification 27): a dropping graph runs on a dropout object only.
    auto prefillDropout = makeFlydslSdpaRdnaKernel("bf16", 64, 0);
    prefillDropout.metadata[FLYDSL_SDPA_AIW_HAS_DROPOUT_FIELD] = int64_t{1};
    {
        auto zeroSpec = droppingSpec();
        zeroSpec.dropoutProbability = 0.0F;
        const GraphFixture droppingFixture(buildFlydslSdpaRdnaGraph(droppingSpec()));
        const GraphFixture zeroFixture(buildFlydslSdpaRdnaGraph(zeroSpec));
        const auto droppingBound = matchesGraph(FLYDSL_SDPA_RDNA, droppingFixture.context());
        const auto zeroBound = matchesGraph(FLYDSL_SDPA_RDNA, zeroFixture.context());
        ASSERT_TRUE(droppingBound.has_value());
        ASSERT_TRUE(zeroBound.has_value());
        EXPECT_TRUE(matchesKernel(
            FLYDSL_SDPA_RDNA, droppingFixture.context(), prefillDropout, *droppingBound));
        EXPECT_FALSE(
            matchesKernel(FLYDSL_SDPA_RDNA, zeroFixture.context(), prefillDropout, *zeroBound));
    }

    // aiw: a dropping graph runs on a dropout object only; probability 0 and no dropout on a
    // plain one only.
    auto zero = droppingSpec();
    zero.dropoutProbability = 0.0F;
    EXPECT_TRUE(aiwMatches(droppingSpec(), makeAiwDropoutKernel("bf16", 64, 0)));
    EXPECT_FALSE(aiwMatches(droppingSpec(), makeAiwKernel("bf16", 64, 0)));
    EXPECT_TRUE(aiwMatches(zero, makeAiwKernel("bf16", 64, 0)));
    EXPECT_FALSE(aiwMatches(zero, makeAiwDropoutKernel("bf16", 64, 0)));
    EXPECT_TRUE(aiwMatches(SdpaGraphSpec{}, makeAiwKernel("bf16", 64, 0)));
    EXPECT_FALSE(aiwMatches(SdpaGraphSpec{}, makeAiwDropoutKernel("bf16", 64, 0)));
}

TEST(TestFlydslSdpaDropoutKernelMatch, DropsUnderPaddingOnTheDropoutObjectsOnly)
{
    // A padded dropping graph runs on the gfx11 dropout twins and on aiw's dropout objects,
    // whatever their padding; the undropping objects and the decode objects (which never drop)
    // decline it.
    auto padded = droppingSpec();
    padded.kvHeads = 2;
    padded.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    setPadding(padded, {128, 3}, {128, 40});
    auto prefillDropout = makeFlydslSdpaRdnaKernel("bf16", 64, 1);
    prefillDropout.metadata[FLYDSL_SDPA_AIW_HAS_DROPOUT_FIELD] = int64_t{1};
    {
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(padded));
        const auto bound = matchesGraph(FLYDSL_SDPA_RDNA, fixture.context());
        ASSERT_TRUE(bound.has_value());
        EXPECT_TRUE(matchesKernel(FLYDSL_SDPA_RDNA, fixture.context(), prefillDropout, *bound));
        EXPECT_FALSE(matchesKernel(
            FLYDSL_SDPA_RDNA, fixture.context(), makeFlydslSdpaRdnaKernel("bf16", 64, 1), *bound));
    }
    {
        auto decode = padded;
        decode.seqLenQ = 1;
        setPadding(decode, {1, 1}, {128, 40});
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(decode));
        const auto bound = matchesGraph(FLYDSL_SDPA_RDNA_DECODE, fixture.context());
        ASSERT_TRUE(bound.has_value());
        EXPECT_FALSE(
            matchesKernel(FLYDSL_SDPA_RDNA_DECODE,
                          fixture.context(),
                          makeFlydslSdpaRdnaKernel("bf16", 64, 1, 16, 32, 1, 0, std::nullopt, 1),
                          *bound));
    }
    EXPECT_TRUE(aiwMatches(padded, makeAiwDropoutKernel("bf16", 64, 1)));
    EXPECT_FALSE(aiwMatches(padded, makeAiwKernel("bf16", 64, 1)));
    // Without the padding mask, the lengths alone pad too (SEM-008).
    auto lengthsOnly = padded;
    lengthsOnly.paddingMask = false;
    EXPECT_TRUE(aiwMatches(lengthsOnly, makeAiwDropoutKernel("bf16", 64, 1)));
}

TEST(TestFlydslSdpaDropoutKernelMatch, LeavesAPaddedBottomRightWindowWithDropoutUndroppedOnAiw)
{
    // The documented gfx12 residual (COVERAGE §5.10): aiw resolves only bottom-right causal per
    // sequence, and on gfx12 only aiw drops, so dropout + padding + a bottom-right window or
    // band declines there; dense, the same graph is served. gfx11's twins serve it.
    auto window = droppingSpec();
    window.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    window.leftBound = 16;
    setPadding(window, {128, 3}, {128, 40});
    auto band = window;
    band.leftBound.reset();
    band.rightBound = 3;
    for(auto* spec : {&window, &band})
    {
        EXPECT_FALSE(aiwMatches(*spec, makeAiwDropoutKernel("bf16", 64, 1)));
        auto prefillDropout = makeFlydslSdpaRdnaKernel("bf16", 64, 1);
        prefillDropout.metadata[FLYDSL_SDPA_AIW_HAS_DROPOUT_FIELD] = int64_t{1};
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(*spec));
        const auto bound = matchesGraph(FLYDSL_SDPA_RDNA, fixture.context());
        ASSERT_TRUE(bound.has_value());
        EXPECT_TRUE(matchesKernel(FLYDSL_SDPA_RDNA, fixture.context(), prefillDropout, *bound));
        spec->paddingMask = false;
        spec->seqLensQ.clear();
        spec->seqLensKv.clear();
        EXPECT_TRUE(aiwMatches(*spec, makeAiwDropoutKernel("bf16", 64, 1)));
    }
}

TEST(TestFlydslSdpaDropoutKernelMatch, DropsThroughAKeyStridedMaskOnlyOnTheStridedAiwObjects)
{
    // A mask whose keys are strided (here broadcast along them, [B, H, Sq, 1], so every
    // row steps by one element) runs on the aiw dropout objects that read the mask one
    // element at a time; those read every element alone, so neither the rows nor an f32
    // base need the vector's alignment. The contiguous twin declines it.
    auto spec = droppingSpec();
    spec.withBias = true;
    spec.biasDims = {spec.batch, spec.heads, spec.seqLenQ, 1};
    for(const auto biasType : {spec.dataType, DataType::FLOAT})
    {
        spec.biasDataType = biasType;
        const int64_t f32 = biasType == DataType::FLOAT ? 1 : 0;
        auto strided = makeAiwDropoutKernel("bf16", 64, 0);
        strided.metadata[FLYDSL_SDPA_RDNA_HAS_BIAS_FIELD] = int64_t{1};
        strided.metadata[FLYDSL_SDPA_AIW_BIAS_F32_FIELD] = f32;
        const auto contiguous = strided;
        strided.metadata[FLYDSL_SDPA_AIW_BIAS_KSTRIDED_FIELD] = int64_t{1};
        EXPECT_TRUE(aiwMatches(spec, strided)) << "f32 " << f32;
        EXPECT_FALSE(aiwMatches(spec, contiguous)) << "f32 " << f32;
        // A contiguous mask whose rows are 8 elements apart runs on both.
        auto full = spec;
        full.biasDims.clear();
        full.seqLenKv = 96;
        full.alignment[FLYDSL_SDPA_RDNA_BIAS_UID] = 32;
        EXPECT_TRUE(aiwMatches(full, strided)) << "f32 " << f32;
        EXPECT_TRUE(aiwMatches(full, contiguous)) << "f32 " << f32;
    }
}

TEST(TestFlydslSdpaDropoutKernelMatch, DropsThroughABiasOnlyOnTheTwinsBuiltForBoth)
{
    // A dropping graph with a bias runs on the dropout twins built with a bias; the
    // dropout twin without one and the bias object without dropout decline it.
    auto spec = droppingSpec();
    spec.withBias = true;
    spec.biasDataType = spec.dataType;
    const auto withDropout = [](KernelDefinition kernel, int64_t hasDropout) {
        kernel.metadata[FLYDSL_SDPA_AIW_HAS_DROPOUT_FIELD] = hasDropout;
        return kernel;
    };
    // aiw: the mask in the query's dtype (bias_f32 0).
    const auto aiwBoth = withDropout(makeAiwKernel("bf16", 64, 0, std::nullopt, 1, 0), 1);
    const auto aiwTwin = withDropout(makeAiwKernel("bf16", 64, 0), 1);
    const auto aiwMask = withDropout(makeAiwKernel("bf16", 64, 0, std::nullopt, 1, 0), 0);
    EXPECT_TRUE(aiwMatches(spec, aiwBoth));
    EXPECT_FALSE(aiwMatches(spec, aiwTwin));
    EXPECT_FALSE(aiwMatches(spec, aiwMask));
    // RDNA: an f32 bias (bias_q 0), so only the bias and dropout gates tell the objects apart.
    auto f32Bias = spec;
    f32Bias.biasDataType = DataType::FLOAT;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(f32Bias));
    const auto bound = bindingsFor(f32Bias);
    const auto rdnaBoth
        = withDropout(makeFlydslSdpaRdnaKernel("bf16", 64, 0, 128, 32, 1, 1, 64), 1);
    const auto rdnaTwin = withDropout(makeFlydslSdpaRdnaKernel("bf16", 64, 0), 1);
    const auto rdnaBias
        = withDropout(makeFlydslSdpaRdnaKernel("bf16", 64, 0, 128, 32, 1, 1, 64), 0);
    EXPECT_TRUE(matchesKernel(FLYDSL_SDPA_RDNA, fixture.context(), rdnaBoth, bound));
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA, fixture.context(), rdnaTwin, bound));
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA, fixture.context(), rdnaBias, bound));
}

TEST(TestFlydslSdpaDropoutKernelMatch, ServesOnlyTheShippedDropoutClasses)
{
    // COVERAGE §5.10: exact head dims 64, 128, 256, with or without a mask, contiguous or
    // read one key at a time, and the padded 96, 160 and 224 tiers (96 and AOTriton's
    // widths: any multiple of 8 up to 224, Q/K and V widths of their own), no sink. A drop with a
    // sink, at a padded head dim past 224, or a pair wider than 224 finds no staged object.
    const auto* staged = findLoadedSet(FLYDSL_SDPA_AIW.engineName);
    if(staged == nullptr)
    {
        GTEST_SKIP() << "this build staged no aiw objects";
    }
    const auto served = [staged](const SdpaGraphSpec& spec) {
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec), packedArchDeviceProperties());
        const auto bound = matchesGraph(FLYDSL_SDPA_AIW, fixture.context());
        if(!bound.has_value())
        {
            return false;
        }
        for(const auto& pack : staged->packs)
        {
            for(const auto& kernel : pack.kernels)
            {
                const KernelDefinition definition{kernel.id,
                                                  pack.id,
                                                  pack.dispatchId,
                                                  kernel.source,
                                                  kernel.metadata,
                                                  kernel.priority,
                                                  kernel.arch.empty() ? pack.arch : kernel.arch,
                                                  kernel.originDirectory,
                                                  kernel.name,
                                                  kernel.treeRoot,
                                                  kernel.sources,
                                                  nullptr,
                                                  nullptr};
                if(matchesKernel(FLYDSL_SDPA_AIW, fixture.context(), definition, *bound))
                {
                    return true;
                }
            }
        }
        return false;
    };
    for(const int64_t headDim : {64, 128, 256})
    {
        for(const auto mask : {SdpaMask::NONE, SdpaMask::TOP_LEFT_CAUSAL})
        {
            auto spec = droppingSpec();
            spec.headDim = headDim;
            spec.mask = mask;
            EXPECT_TRUE(served(spec)) << "head_dim " << headDim;
        }
    }
    auto bias = droppingSpec();
    bias.withBias = true;
    bias.biasDataType = bias.dataType;
    auto sink = droppingSpec();
    sink.withSink = true;
    for(const int64_t headDim : {80, 96})
    {
        auto narrow = droppingSpec();
        narrow.headDim = headDim;
        EXPECT_TRUE(served(narrow)) << "head_dim " << headDim;
        narrow.withBias = true;
        narrow.biasDataType = narrow.dataType;
        EXPECT_TRUE(served(narrow)) << "head_dim " << headDim << " with a mask";
    }
    for(const int64_t headDim : {120, 160, 192, 224})
    {
        auto padded = droppingSpec();
        padded.headDim = headDim;
        EXPECT_TRUE(served(padded)) << "head_dim " << headDim;
    }
    auto mlaInside = droppingSpec();
    mlaInside.headDim = 192;
    mlaInside.valueHeadDim = 128;
    EXPECT_TRUE(served(mlaInside)) << "MLA 192/128 on the padded 224 tier";
    auto padded = droppingSpec();
    padded.headDim = 232;
    auto mla = droppingSpec();
    mla.headDim = 240;
    mla.valueHeadDim = 128;
    // A mask in the query's dtype and an f32 one, both causal variants.
    for(const auto biasType : {bias.dataType, DataType::FLOAT})
    {
        for(const auto mask : {SdpaMask::NONE, SdpaMask::BOTTOM_RIGHT_CAUSAL})
        {
            auto masked = bias;
            masked.biasDataType = biasType;
            masked.mask = mask;
            // An f32 mask is loaded 32 bytes at a time (the aiw f32-mask objects' rule).
            masked.alignment[FLYDSL_SDPA_RDNA_BIAS_UID] = 32;
            EXPECT_TRUE(served(masked)) << "a drop with a mask";
            // Its keys strided (here broadcast: a [B, H, Sq, 1] mask).
            masked.biasDims = {masked.batch, masked.heads, masked.seqLenQ, 1};
            EXPECT_TRUE(served(masked)) << "a drop with a key-broadcast mask";
        }
    }
    for(const auto* spec : {&sink, &padded, &mla})
    {
        EXPECT_FALSE(served(*spec));
        auto plain = *spec;
        plain.dropoutProbability = 0.0F;
        EXPECT_TRUE(served(plain)) << "the same graph undropped is served";
    }
}

TEST(TestFlydslSdpaDropoutDispatch, NeedsWorkspaceOnlyForASeedGivenByValueOnRdnaToo)
{
    const auto& handler = dispatchHandler(FLYDSL_SDPA_RDNA);
    auto kernel = makeFlydslSdpaRdnaKernel("bf16", 64, 0);
    kernel.metadata[FLYDSL_SDPA_AIW_HAS_DROPOUT_FIELD] = int64_t{1};
    const auto workspace = [&handler, &kernel](const SdpaGraphSpec& spec) {
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto bound = matchesGraph(FLYDSL_SDPA_RDNA, fixture.context());
        EXPECT_TRUE(bound.has_value());
        return bound.has_value() ? handler.workspaceBytes(fixture.context(), *bound, kernel)
                                 : size_t{0};
    };
    EXPECT_EQ(workspace(droppingSpec()), 0U);
    auto seedByValue = droppingSpec();
    seedByValue.passByValueTensors.insert(FLYDSL_SDPA_RDNA_DROPOUT_SEED_UID);
    EXPECT_EQ(workspace(seedByValue), 8U);
}

TEST(TestFlydslSdpaDropoutKernelMatch, ServesTheShippedRdnaDropoutClassesOnGfx11Only)
{
    // Kernel modification 27's twins: the specialized head dims, no sink, on the gfx11-generic
    // shard, and the generic tiers' dropout builds (every multiple of 8 up to 256); on gfx12 a
    // dropping graph is the aiw objects' (COVERAGE §5.10).
    const auto* staged = findLoadedSet(FLYDSL_SDPA_RDNA.engineName);
    if(staged == nullptr)
    {
        GTEST_SKIP() << "this build staged no RDNA prefill objects";
    }
    // A member of each family this build staged: a build packs only its GPU_TARGETS.
    std::string gfx11;
    std::string gfx12;
    for(const auto& pack : staged->packs)
    {
        for(const auto& arch : pack.arch)
        {
            if(gfx11.empty() && arch.rfind("gfx11", 0) == 0)
            {
                gfx11 = arch;
            }
            if(gfx12.empty() && arch.rfind("gfx12", 0) == 0)
            {
                gfx12 = arch;
            }
        }
    }
    if(gfx11.empty())
    {
        GTEST_SKIP() << "this build staged no gfx11 RDNA shard";
    }
    const auto servedOn = [staged](const SdpaGraphSpec& spec, const std::string& arch) {
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto bound = matchesGraph(FLYDSL_SDPA_RDNA, fixture.context());
        if(!bound.has_value())
        {
            return false;
        }
        for(const auto& pack : staged->packs)
        {
            for(const auto& kernel : pack.kernels)
            {
                const auto& arches = kernel.arch.empty() ? pack.arch : kernel.arch;
                if(std::find(arches.begin(), arches.end(), arch) == arches.end())
                {
                    continue;
                }
                const KernelDefinition definition{kernel.id,
                                                  pack.id,
                                                  pack.dispatchId,
                                                  kernel.source,
                                                  kernel.metadata,
                                                  kernel.priority,
                                                  arches,
                                                  kernel.originDirectory,
                                                  kernel.name,
                                                  kernel.treeRoot,
                                                  kernel.sources,
                                                  nullptr,
                                                  nullptr};
                if(matchesKernel(FLYDSL_SDPA_RDNA, fixture.context(), definition, *bound))
                {
                    return true;
                }
            }
        }
        return false;
    };
    for(const int64_t headDim : {64, 96, 128, 256})
    {
        for(const auto mask : {SdpaMask::NONE, SdpaMask::TOP_LEFT_CAUSAL})
        {
            auto spec = droppingSpec();
            spec.headDim = headDim;
            spec.mask = mask;
            EXPECT_TRUE(servedOn(spec, gfx11)) << "head_dim " << headDim;
            if(!gfx12.empty())
            {
                EXPECT_FALSE(servedOn(spec, gfx12)) << "head_dim " << headDim;
            }
        }
    }
    auto bias = droppingSpec();
    bias.withBias = true;
    bias.biasDataType = bias.dataType;
    auto sink = droppingSpec();
    sink.withSink = true;
    for(const int64_t headDim : {48, 80, 120, 160, 200, 248})
    {
        auto generic = droppingSpec();
        generic.headDim = headDim;
        EXPECT_TRUE(servedOn(generic, gfx11)) << "generic head_dim " << headDim;
        generic.withBias = true;
        generic.biasDataType = DataType::FLOAT;
        EXPECT_TRUE(servedOn(generic, gfx11)) << "generic head_dim " << headDim << " with a bias";
        if(!gfx12.empty())
        {
            EXPECT_FALSE(servedOn(generic, gfx12)) << "generic head_dim " << headDim;
        }
    }
    // A bias in the query's dtype and an f32 one, at every specialized head dim, both causal
    // variants.
    for(const int64_t headDim : {64, 96, 128, 256})
    {
        for(const auto biasType : {bias.dataType, DataType::FLOAT})
        {
            for(const auto mask : {SdpaMask::NONE, SdpaMask::BOTTOM_RIGHT_CAUSAL})
            {
                auto biased = bias;
                biased.headDim = headDim;
                biased.biasDataType = biasType;
                biased.mask = mask;
                EXPECT_TRUE(servedOn(biased, gfx11)) << "a drop with a bias, head_dim " << headDim;
            }
        }
    }
    EXPECT_FALSE(servedOn(sink, gfx11));
    auto plain = sink;
    plain.dropoutProbability = 0.0F;
    EXPECT_TRUE(servedOn(plain, gfx11)) << "the same graph undropped is served";
}

TEST(TestFlydslSdpaRdnaF32KernelMatch, ServesTheShippedF32ClassesOnBothFamilies)
{
    // Kernel modification 34's objects: every multiple of 8 up to 256, causal or not, with an
    // f32 bias and with dropout, on the gfx11-generic and gfx12-generic shards alike.
    const auto* staged = findLoadedSet(FLYDSL_SDPA_RDNA.engineName);
    if(staged == nullptr)
    {
        GTEST_SKIP() << "this build staged no RDNA prefill objects";
    }
    std::vector<std::string> families;
    for(const auto& pack : staged->packs)
    {
        for(const auto& arch : pack.arch)
        {
            const auto family = arch.substr(0, 5);
            if((family == "gfx11" || family == "gfx12")
               && std::none_of(families.begin(), families.end(), [&arch](const std::string& a) {
                      return a.rfind(arch.substr(0, 5), 0) == 0;
                  }))
            {
                families.push_back(arch);
            }
        }
    }
    const auto servedOn = [staged](const SdpaGraphSpec& spec, const std::string& arch) {
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto bound = matchesGraph(FLYDSL_SDPA_RDNA, fixture.context());
        if(!bound.has_value())
        {
            return false;
        }
        for(const auto& pack : staged->packs)
        {
            for(const auto& kernel : pack.kernels)
            {
                const auto& arches = kernel.arch.empty() ? pack.arch : kernel.arch;
                if(std::find(arches.begin(), arches.end(), arch) == arches.end())
                {
                    continue;
                }
                const KernelDefinition definition{kernel.id,
                                                  pack.id,
                                                  pack.dispatchId,
                                                  kernel.source,
                                                  kernel.metadata,
                                                  kernel.priority,
                                                  arches,
                                                  kernel.originDirectory,
                                                  kernel.name,
                                                  kernel.treeRoot,
                                                  kernel.sources,
                                                  nullptr,
                                                  nullptr};
                if(matchesKernel(FLYDSL_SDPA_RDNA, fixture.context(), definition, *bound))
                {
                    return true;
                }
            }
        }
        return false;
    };
    for(const auto& arch : families)
    {
        SCOPED_TRACE(arch);
        for(const int64_t headDim : {8, 64, 72, 128, 136, 200, 256})
        {
            for(const auto mask : {SdpaMask::NONE, SdpaMask::BOTTOM_RIGHT_CAUSAL})
            {
                auto spec = f32Spec();
                spec.headDim = headDim;
                spec.mask = mask;
                EXPECT_TRUE(servedOn(spec, arch)) << "head_dim " << headDim;
                auto biased = spec;
                biased.withBias = true;
                EXPECT_TRUE(servedOn(biased, arch)) << "a bias, head_dim " << headDim;
                auto dropping = spec;
                setDropout(dropping, 0.1F);
                EXPECT_TRUE(servedOn(dropping, arch)) << "dropout, head_dim " << headDim;
                setDropout(biased, 0.1F);
                EXPECT_TRUE(servedOn(biased, arch)) << "both, head_dim " << headDim;
            }
        }
        // Past the widest tier, and a V head dim of its own: no f32 object.
        auto wide = f32Spec();
        wide.headDim = 264;
        EXPECT_FALSE(servedOn(wide, arch));
        auto pair = f32Spec();
        pair.valueHeadDim = 128;
        EXPECT_FALSE(servedOn(pair, arch));
    }
}

TEST(TestFlydslSdpaDropoutDispatch, NeedsWorkspaceOnlyForASeedGivenByValue)
{
    const auto& handler = dispatchHandler(FLYDSL_SDPA_AIW);
    const auto workspace = [&handler](const SdpaGraphSpec& spec) {
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto bound = matchesGraph(FLYDSL_SDPA_AIW, fixture.context());
        EXPECT_TRUE(bound.has_value());
        return bound.has_value() ? handler.workspaceBytes(fixture.context(),
                                                          *bound,
                                                          makeAiwDropoutKernel("bf16", 64, 0))
                                 : size_t{0};
    };
    EXPECT_EQ(workspace(droppingSpec()), 0U);
    auto seedByValue = droppingSpec();
    seedByValue.passByValueTensors.insert(FLYDSL_SDPA_RDNA_DROPOUT_SEED_UID);
    EXPECT_EQ(workspace(seedByValue), 8U);
    auto offsetByValue = droppingSpec();
    offsetByValue.passByValueTensors.insert(FLYDSL_SDPA_RDNA_DROPOUT_OFFSET_UID);
    EXPECT_EQ(workspace(offsetByValue), 0U);
    auto zero = seedByValue;
    zero.dropoutProbability = 0.0F;
    EXPECT_EQ(workspace(zero), 0U) << "nothing is drawn at probability 0";
}

// ---------------------------------------------------------------------------
// RNG dump: the keep mask a dropping launch applied, written out by the mask writer
// (FlydslSdpaRngDump.hpp)
// ---------------------------------------------------------------------------

INSTANTIATE_TEST_SUITE_P(RngDump,
                         TestFlydslSdpaRdnaFieldDeclines,
                         ::testing::ValuesIn(sdpaRngDumpDeclines()),
                         [](const auto& info) { return info.param.name; });

/// The writer's own engine, which serves no graph.
const PackSymbols FLYDSL_SDPA_DROPOUT_MASK{"hipkernel:flydsl_sdpa_dropout_mask",
                                           "hipkernel.flydsl_sdpa_dropout_mask.graph_match",
                                           "",
                                           "hipkernel.flydsl_sdpa_dropout_mask.kernel_match",
                                           "hipkernel.flydsl_sdpa_dropout_mask.score",
                                           "hipkernel.flydsl_sdpa_dropout_mask.dispatch",
                                           "",
                                           "",
                                           ""};

/// Every staged object of @p engine built with dropout.
std::vector<KernelDefinition> stagedDropoutKernels(const PackSymbols& engine)
{
    std::vector<KernelDefinition> kernels;
    const auto* staged = findLoadedSet(engine.engineName);
    for(const auto& pack : staged == nullptr ? decltype(staged->packs){} : staged->packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            const auto* dropout
                = tryGetMetadataField<int64_t>(kernel.metadata, FLYDSL_SDPA_AIW_HAS_DROPOUT_FIELD);
            if(dropout == nullptr || *dropout != 1)
            {
                continue;
            }
            kernels.push_back(KernelDefinition{kernel.id,
                                               pack.id,
                                               pack.dispatchId,
                                               kernel.source,
                                               kernel.metadata,
                                               kernel.priority,
                                               kernel.arch.empty() ? pack.arch : kernel.arch,
                                               kernel.originDirectory,
                                               kernel.name,
                                               kernel.treeRoot,
                                               kernel.sources,
                                               nullptr,
                                               nullptr});
        }
    }
    return kernels;
}

TEST(TestFlydslSdpaRngDumpGraph, BindsTheDumpOrNone)
{
    SdpaGraphSpec withDump;
    setDropoutWithRngDump(withDump, 0.2F);
    const GraphFixture dumping(buildFlydslSdpaRdnaGraph(withDump));
    const GraphFixture dropping(buildFlydslSdpaRdnaGraph(droppingSpec()));
    const GraphFixture dense(buildFlydslSdpaRdnaGraph());
    for(const auto* engine : {&FLYDSL_SDPA_RDNA, &FLYDSL_SDPA_RDNA_DECODE, &FLYDSL_SDPA_AIW})
    {
        const auto bound = matchesGraph(*engine, dumping.context());
        ASSERT_TRUE(bound.has_value()) << engine->engineName;
        EXPECT_EQ(boundInt(*bound, FLYDSL_SDPA_RDNA_RNG_DUMP_TOKEN), FLYDSL_SDPA_RDNA_RNG_DUMP_UID);
        for(const auto* fixture : {&dropping, &dense})
        {
            const auto none = matchesGraph(*engine, fixture->context());
            ASSERT_TRUE(none.has_value()) << engine->engineName;
            EXPECT_EQ(boundInt(*none, FLYDSL_SDPA_RDNA_RNG_DUMP_TOKEN), -1);
        }
    }
}

// An axis of one element: no index multiplies its stride, so any stride is the packed layout.
TEST(TestFlydslSdpaRngDumpGraph, TakesAnyStrideOnAUnitAxis)
{
    SdpaGraphSpec spec;
    setDropoutWithRngDump(spec, 0.2F);
    spec.batch = 1;
    spec.heads = 1;
    spec.kvHeads = 1;
    spec.rngDumpStrides = {7, 3, spec.seqLenKv, 1};
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    const auto bound = matchesGraph(FLYDSL_SDPA_RDNA, fixture.context());
    ASSERT_TRUE(bound.has_value());
    EXPECT_EQ(boundInt(*bound, FLYDSL_SDPA_RDNA_RNG_DUMP_TOKEN), FLYDSL_SDPA_RDNA_RNG_DUMP_UID);
}

// Packed (THD) operands draw each sequence's mask at the graph's extents and at positions
// within the sequence, so their dump is the dense graph's: dense FLOAT [B, Hq, Sq, Skv], bound
// as over dense operands, compact or with per-batch lengths. A ragged dump declines
// (sdpaRngDumpDeclines' RngDumpRagged, also run over packed operands).
TEST(TestFlydslSdpaRngDumpGraph, BindsADenseDumpOverPackedOperands)
{
    for(const bool withLengths : {false, true})
    {
        auto spec = packedSpec();
        setDropoutWithRngDump(spec, 0.2F);
        if(withLengths)
        {
            setPadding(spec, {100, 37}, {90, 64});
        }
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        for(const auto* engine : {&FLYDSL_SDPA_RDNA, &FLYDSL_SDPA_AIW})
        {
            const auto bound = matchesGraph(*engine, fixture.context());
            ASSERT_TRUE(bound.has_value()) << engine->engineName << " lengths " << withLengths;
            EXPECT_EQ(boundInt(*bound, FLYDSL_SDPA_RDNA_RNG_DUMP_TOKEN),
                      FLYDSL_SDPA_RDNA_RNG_DUMP_UID);
            EXPECT_EQ(boundInt(*bound, FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_TOKEN),
                      FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID);
        }
    }
}

// A dump is written by the writer beside the dropout object: an object whose shard does not
// ship it (its directory moved) declines the dump but still serves the dropping graph.
TEST(TestFlydslSdpaRngDumpKernelMatch, NeedsTheWriterInTheObjectsShard)
{
    SdpaGraphSpec withDump;
    setDropoutWithRngDump(withDump, 0.2F);
    const GraphFixture dumping(buildFlydslSdpaRdnaGraph(withDump));
    const GraphFixture dropping(buildFlydslSdpaRdnaGraph(droppingSpec()));
    size_t checked = 0;
    for(const auto* engine : {&FLYDSL_SDPA_RDNA, &FLYDSL_SDPA_AIW})
    {
        const auto dumpBound = matchesGraph(*engine, dumping.context());
        const auto dropBound = matchesGraph(*engine, dropping.context());
        ASSERT_TRUE(dumpBound.has_value() && dropBound.has_value());
        for(const auto& kernel : stagedDropoutKernels(*engine))
        {
            if(!matchesKernel(*engine, dropping.context(), kernel, *dropBound))
            {
                continue;
            }
            EXPECT_TRUE(matchesKernel(*engine, dumping.context(), kernel, *dumpBound))
                << kernel.name;
            auto moved = kernel;
            moved.originDirectory = emptyDescriptorTree() / "FlyDSL"
                                    / kernel.originDirectory.parent_path().filename()
                                    / kernel.originDirectory.filename();
            EXPECT_FALSE(matchesKernel(*engine, dumping.context(), moved, *dumpBound))
                << kernel.name;
            EXPECT_TRUE(matchesKernel(*engine, dropping.context(), moved, *dropBound))
                << kernel.name;
            ++checked;
        }
    }
    if(flydslShipsAnywhere("sdpa_rdna") || flydslShipsAnywhere("sdpa_aiw"))
    {
        EXPECT_GT(checked, 0U) << "no staged dropout object serves the bf16 d64 dropping graph";
    }
}

// Every staged dropout object's shard ships the writer, as the packer wrote it: a kpack object
// with the argument list the natives launch and its workgroup size.
TEST(TestFlydslSdpaRngDumpKernel, EveryDroppingShardShipsTheWriter)
{
    size_t checked = 0;
    for(const auto* engine : {&FLYDSL_SDPA_RDNA, &FLYDSL_SDPA_AIW})
    {
        for(const auto& kernel : stagedDropoutKernels(*engine))
        {
            ASSERT_TRUE(flydsl_sdpa::hasDropoutMaskWriter(kernel)) << kernel.name;
            for(const auto& arch : kernel.arch)
            {
                const auto mask = flydsl_sdpa::dropoutMaskKernel(kernel, arch);
                EXPECT_EQ(mask.source.kind, KernelSourceKind::KPACK) << arch;
                EXPECT_EQ(mask.source.symbol, "sdpa_dropout_mask_kernel_0") << arch;
                EXPECT_EQ(mask.getIntMetadata("block_threads"), 256) << arch;
                const auto& expected = flydsl_sdpa::dropoutMaskSignature();
                ASSERT_EQ(mask.source.signature.size(), expected.size()) << arch;
                for(size_t i = 0; i < expected.size(); ++i)
                {
                    EXPECT_EQ(mask.source.signature[i].kind, expected[i].kind) << arch << " " << i;
                    EXPECT_EQ(mask.source.signature[i].size, expected[i].size) << arch << " " << i;
                    EXPECT_EQ(mask.source.signature[i].offset, expected[i].offset)
                        << arch << " " << i;
                }
                ++checked;
            }
        }
    }
    if(flydslShipsAnywhere("sdpa_rdna") || flydslShipsAnywhere("sdpa_aiw"))
    {
        EXPECT_GT(checked, 0U);
    }
}

// The writer's engine serves no graph: no graph asks for a keep mask alone.
TEST(TestFlydslSdpaDropoutMaskEngine, ServesNoGraph)
{
    SdpaGraphSpec spec;
    setDropoutWithRngDump(spec, 0.2F);
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_DROPOUT_MASK, fixture.context()).has_value());
    const auto* staged = findLoadedSet(FLYDSL_SDPA_DROPOUT_MASK.engineName);
    if(staged == nullptr)
    {
        EXPECT_FALSE(flydslShipsAnywhere("sdpa_dropout_mask"));
        return;
    }
    for(const auto& pack : staged->packs)
    {
        ASSERT_EQ(pack.kernels.size(), 1U);
        const auto& kernel = pack.kernels.front();
        const KernelDefinition definition{kernel.id,
                                          pack.id,
                                          pack.dispatchId,
                                          kernel.source,
                                          kernel.metadata,
                                          kernel.priority,
                                          pack.arch,
                                          kernel.originDirectory,
                                          kernel.name,
                                          kernel.treeRoot,
                                          kernel.sources,
                                          nullptr,
                                          nullptr};
        EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_DROPOUT_MASK, fixture.context(), definition, {}));
        EXPECT_THROW(static_cast<void>(dispatchHandler(FLYDSL_SDPA_DROPOUT_MASK)
                                           .prepare(fixture.context(), {}, definition)),
                     hipdnn_plugin_sdk::HipdnnPluginException);
    }
}

TEST(TestGpuFlydslSdpaRdnaDispatch, WritesTheRngDumpItApplied)
{
    SKIP_IF_NO_DEVICES();
    // The RDNA dropout objects are gfx11-generic; gfx12 drops on the aiw objects.
    if(packedArchDeviceProperties().gcnArchName.rfind("gfx11", 0) != 0)
    {
        GTEST_SKIP() << "the RDNA 16-bit dropout objects ship for gfx11 only";
    }
    struct Case
    {
        int64_t headDim;
        SdpaMask mask;
        int64_t seqLenKv;
        float p;
    };
    // Keys not a multiple of 4 (a draw past the last key), masked keys (causal both ways),
    // GQA, and a seed past 32 bits with an offset that carries into the counter's high word.
    for(const auto& c : {Case{64, SdpaMask::NONE, 70, 0.25F},
                         Case{128, SdpaMask::TOP_LEFT_CAUSAL, 96, 0.1F},
                         Case{64, SdpaMask::BOTTOM_RIGHT_CAUSAL, 53, 0.5F}})
    {
        SdpaGraphSpec spec;
        spec.dataType = DataType::HALF;
        spec.batch = 2;
        spec.heads = 4;
        spec.kvHeads = 2;
        spec.headDim = c.headDim;
        spec.seqLenQ = 40;
        spec.seqLenKv = c.seqLenKv;
        spec.mask = c.mask;
        spec.stats = SdpaStats::LSE;
        setDropoutWithRngDump(spec, c.p, 0x0123456789ABCDEFULL, (uint64_t{1} << 32) - 7);
        expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
    }
    // The seed and the offset given by value: the seed through the engine's workspace, the
    // offset as offset2 with no offset1 pointer.
    SdpaGraphSpec byValue;
    byValue.seqLenQ = 33;
    byValue.seqLenKv = 77;
    byValue.stats = SdpaStats::LSE;
    setDropoutWithRngDump(byValue, 0.3F, 42U, 5U);
    byValue.passByValueTensors.insert(FLYDSL_SDPA_RDNA_DROPOUT_SEED_UID);
    byValue.passByValueTensors.insert(FLYDSL_SDPA_RDNA_DROPOUT_OFFSET_UID);
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(byValue, BF16_TOLERANCE);
}

TEST(TestFlydslSdpaAiwDispatch, ResolvesFromTheDispatchRegistry)
{
    EXPECT_NO_THROW(static_cast<void>(dispatchHandler(FLYDSL_SDPA_AIW)));
}

TEST(TestFlydslSdpaAiwDispatch, RefusesToPrepareWithoutTheMatcherSBindings)
{
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph());
    EXPECT_THROW(dispatchHandler(FLYDSL_SDPA_AIW)
                     .prepare(fixture.context(), BoundTokens{}, makeAiwKernel("bf16", 64, 0)),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

// On device: the staged aiw objects (gfx12 only; elsewhere every case skips) against the
// double-precision reference, across the features its vendoring added.
TEST(TestGpuFlydslSdpaAiwDispatch, ComputesCausalGqaWithTheLse)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.headDim = 128;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 200;
    spec.seqLenKv = 200;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
}

// 300 x 300 and f16 BHSD at head_dim 64, beside the standard case's bf16 BSHD 200 x 200.
TEST_P(TestGpuFlydslSdpaAiwComprehensiveTier, ComputesCausalGqaWithTheLseAtOtherShapes)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.headDim = 128;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 300;
    spec.seqLenKv = 300;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
    spec.layout = SdpaLayout::BHSD;
    spec.mask = SdpaMask::NONE;
    spec.dataType = DataType::HALF;
    spec.headDim = 64;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE, RdnaFamily::AIW);
}

TEST(TestGpuFlydslSdpaAiwDispatch, AddsAMaskWithACausalMaskOrAWindow)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.headDim = 128;
    spec.seqLenQ = 200;
    spec.seqLenKv = 200;
    spec.withBias = true;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.biasDataType = DataType::FLOAT;
    // hipMalloc'd: the 32-byte base the f32 mask's loads need.
    spec.alignment[FLYDSL_SDPA_RDNA_BIAS_UID] = 32;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
    spec.headDim = 64;
    spec.biasDataType = DataType::BFLOAT16;
    spec.mask = SdpaMask::SLIDING_WINDOW;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
    // The two cases above broadcast over batch and heads (the default {1, 1, Sq, Skv}, both
    // strides 0). A mask per (batch, head), then one per head shared across the batch: the
    // kernel must step by the batch and head strides the graph gives.
    ASSERT_GT(spec.batch, 1);
    ASSERT_GT(spec.heads, 1);
    spec.biasDims = {spec.batch, spec.heads, spec.seqLenQ, spec.seqLenKv};
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
    spec.biasDims = {1, spec.heads, spec.seqLenQ, spec.seqLenKv};
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
}

TEST(TestGpuFlydslSdpaAiwDispatch, AddsAMaskThatMasksWholeRowsAtTheLowestFiniteValue)
{
    SKIP_IF_NO_DEVICES();
    // A padding mask's fully masked rows (HF's convention): every third row's mask is the
    // mask dtype's lowest finite value on every key, so its scores are all about -FLT_MAX
    // and its softmax is uniform, O = mean(V), with an LSE at the mask value, as PyTorch
    // and the §5 kernels give. Upstream added mask * log2e to base-2 scores, which overflows
    // to -inf below -2.36e38 (O = 0, LSE = -inf); README modification 9. The f32 mask's
    // lowest is -FLT_MAX itself, which the kernel's m floor must not sit above.
    SdpaGraphSpec spec;
    spec.withBias = true;
    spec.biasMasksRows = true;
    spec.seqLenQ = 77;
    // A multiple of 8: the mask's rows must stay aligned for the object's vector loads.
    spec.seqLenKv = 104;
    spec.stats = SdpaStats::LSE;
    spec.biasDataType = DataType::FLOAT;
    spec.alignment[FLYDSL_SDPA_RDNA_BIAS_UID] = 32;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
    spec.alignment.clear();
    spec.biasDataType = DataType::BFLOAT16;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
    // Partly masked rows: the causal bound removes some of a masked row's keys (-inf) and
    // the mask's lowest value covers the rest, so O is the mean of V over the keys the
    // bound keeps. Top-left row 0 keeps one key; bottom-right rows keep Skv - Sq more.
    spec.headDim = 128;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
    spec.dataType = DataType::HALF;
    spec.headDim = 64;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.biasDataType = DataType::FLOAT;
    spec.alignment[FLYDSL_SDPA_RDNA_BIAS_UID] = 32;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE, RdnaFamily::AIW);
}

// A mask on a head_dim no exact object serves runs on the narrowest padded tier's mask object:
// 40 up to 64, 80 up to 96, 112 up to 128, 152 up to 160, 200 up to 224, 240 up to 256. Each
// tier with an f32 mask (bf16 operands) and with one in the query's dtype (f16), per head,
// with and without a bound across the tiers, and the LSE.
TEST(TestGpuFlydslSdpaAiwDispatch, AddsAMaskOnEveryPaddedTier)
{
    SKIP_IF_NO_DEVICES();
    struct TierCase
    {
        int64_t headDim;
        SdpaMask mask;
    };
    for(const auto& [headDim, mask] : {TierCase{40, SdpaMask::TOP_LEFT_CAUSAL},
                                       TierCase{80, SdpaMask::NONE},
                                       TierCase{112, SdpaMask::BOTTOM_RIGHT_CAUSAL},
                                       TierCase{152, SdpaMask::NONE},
                                       TierCase{200, SdpaMask::SLIDING_WINDOW},
                                       TierCase{240, SdpaMask::BOTTOM_RIGHT_CAUSAL}})
    {
        SCOPED_TRACE("head_dim " + std::to_string(headDim));
        SdpaGraphSpec spec;
        spec.headDim = headDim;
        spec.mask = mask;
        spec.heads = 4;
        spec.kvHeads = 2;
        spec.seqLenQ = 77;
        // A multiple of 8: the mask's rows must stay aligned for the object's vector loads.
        spec.seqLenKv = 104;
        spec.stats = SdpaStats::LSE;
        spec.withBias = true;
        spec.biasDims = {1, spec.heads, spec.seqLenQ, spec.seqLenKv};
        spec.biasDataType = DataType::FLOAT;
        spec.alignment[FLYDSL_SDPA_RDNA_BIAS_UID] = 32;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
            spec, BF16_TOLERANCE, RdnaFamily::AIW);
        spec.alignment.clear();
        spec.dataType = DataType::HALF;
        spec.biasDataType = DataType::HALF;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(
            spec, F16_TOLERANCE, RdnaFamily::AIW);
    }
}

TEST(TestGpuFlydslSdpaAiwDispatch, AddsAMaskWithTheEdgeCasesOnAPaddedTier)
{
    SKIP_IF_NO_DEVICES();
    // COVERAGE §5.7 on the padded tier up to 96 (head_dim 80), as §5's kernels give it: rows
    // at the mask dtype's lowest finite value (O = mean(V)); then -inf on every key of every
    // third row and on the first 64 keys of the others (bottom-right, so rows below 37 see
    // only -inf keys: O = 0, LSE = -inf). An f32 mask and one in the query's dtype.
    SdpaGraphSpec spec;
    spec.headDim = 80;
    spec.withBias = true;
    spec.biasMasksRows = true;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.seqLenQ = 77;
    spec.seqLenKv = 104;
    spec.stats = SdpaStats::LSE;
    spec.biasDataType = DataType::FLOAT;
    spec.alignment[FLYDSL_SDPA_RDNA_BIAS_UID] = 32;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
    spec.alignment.clear();
    spec.biasDataType = DataType::BFLOAT16;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
    spec.biasMasksRows = false;
    spec.biasNegativeInfinityRows = true;
    spec.biasNegativeInfinityLeadingKeys = 64;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
    spec.biasDataType = DataType::FLOAT;
    spec.alignment[FLYDSL_SDPA_RDNA_BIAS_UID] = 32;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
}

/// The aiw cases' mask: Skv a multiple of 8 (the mask's rows stay aligned for the object's
/// vector loads), an f32 mask declared 32-byte aligned.
SdpaGraphSpec aiwMaskSpec()
{
    SdpaGraphSpec spec;
    spec.withBias = true;
    spec.seqLenQ = 77;
    spec.seqLenKv = 104;
    spec.stats = SdpaStats::LSE;
    spec.biasDataType = DataType::FLOAT;
    spec.alignment[FLYDSL_SDPA_RDNA_BIAS_UID] = 32;
    return spec;
}

TEST(TestGpuFlydslSdpaAiwDispatch, AddsABiasThatMasksWholeRowsWithMinusInfinity)
{
    SKIP_IF_NO_DEVICES();
    // Every third row's mask is -inf on every key, so the row reaches no key: O = 0 and
    // LSE = -inf, not NaN, as the RDNA and CDNA kernels give (COVERAGE.md 5.7). The kernel
    // was built without fast math's no-infinities flag so that such a mask works (README
    // modification 9). f32 and query-dtype masks, plain and bottom-right causal.
    auto spec = aiwMaskSpec();
    spec.biasNegativeInfinityRows = true;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
    spec.alignment.clear();
    spec.biasDataType = DataType::BFLOAT16;
    spec.headDim = 128;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
    spec.dataType = DataType::HALF;
    spec.headDim = 64;
    spec.mask = SdpaMask::NONE;
    spec.biasDataType = DataType::HALF;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE, RdnaFamily::AIW);
}

TEST(TestGpuFlydslSdpaAiwDispatch, AddsABiasThatMasksLeadingKeysWithMinusInfinity)
{
    SKIP_IF_NO_DEVICES();
    // A boolean key-padding mask cast to the mask: the first 40 keys of every row -inf, part
    // of a KV tile, and the softmax is over the rest (COVERAGE.md 5.7). f32 and query-dtype
    // masks, plain and bottom-right causal.
    auto spec = aiwMaskSpec();
    spec.biasNegativeInfinityLeadingKeys = 40;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
    spec.alignment.clear();
    spec.biasDataType = DataType::BFLOAT16;
    spec.headDim = 128;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
}

TEST(TestGpuFlydslSdpaAiwDispatch, AddsASinkFarAboveTheScores)
{
    SKIP_IF_NO_DEVICES();
    // A sink 200 above scores of at most a few units: exp(sink - max) alone overflows f32,
    // so the sink must join the row's max. O ~ 0 and LSE = the sink, as the RDNA and CDNA
    // kernels give (COVERAGE.md 5.7). The 300 x 300 bottom-right case and the f16 case at 129
    // x 333: Comprehensive/TestGpuFlydslSdpaAiwComprehensiveTier.
    SdpaGraphSpec spec;
    spec.headDim = 64;
    spec.heads = 16;
    spec.kvHeads = 2;
    spec.withSink = true;
    spec.sinkValue = 200.0F;
    spec.stats = SdpaStats::LSE;
    // Non-causal, f16, at head_dim 128: several KV tiles with a ragged tail.
    spec.mask = SdpaMask::NONE;
    spec.dataType = DataType::HALF;
    spec.headDim = 128;
    spec.seqLenQ = 65;
    spec.seqLenKv = 133;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE, RdnaFamily::AIW);
    // Rows no key reaches next to rows that reach keys: LSE = the sink for both.
    spec.dataType = DataType::BFLOAT16;
    spec.headDim = 64;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.seqLenQ = 300;
    spec.seqLenKv = 64;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
}

TEST_P(TestGpuFlydslSdpaAiwComprehensiveTier, AddsASinkFarAboveTheScoresAtPrefillShapes)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.headDim = 64;
    spec.heads = 16;
    spec.kvHeads = 2;
    spec.withSink = true;
    spec.sinkValue = 200.0F;
    spec.stats = SdpaStats::LSE;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.seqLenQ = 300;
    spec.seqLenKv = 300;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
    // Non-causal, f16, at head_dim 128.
    spec.mask = SdpaMask::NONE;
    spec.dataType = DataType::HALF;
    spec.headDim = 128;
    spec.seqLenQ = 129;
    spec.seqLenKv = 333;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE, RdnaFamily::AIW);
}

TEST(TestGpuFlydslSdpaAiwDispatch, AppliesBottomRightWindowsAndBands)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.headDim = 64;
    spec.seqLenQ = 150;
    spec.seqLenKv = 400;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
    spec.leftBound = 40;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.leftBound.reset();
    spec.rightBound = 24;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
    // A left-only window, no causal bound.
    spec.mask = SdpaMask::NONE;
    spec.rightBound.reset();
    spec.leftBound = 32;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
}

TEST(TestGpuFlydslSdpaAiwDispatch, ZeroesRowsNoKeyReaches)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.headDim = 128;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.seqLenQ = 300;
    spec.seqLenKv = 64;
    spec.stats = SdpaStats::LSE;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
    spec.dataType = DataType::HALF;
    spec.withSink = true;
    spec.headDim = 64;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE, RdnaFamily::AIW);
}

TEST(TestGpuFlydslSdpaAiwDispatch, AddsAnAttentionSink)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.headDim = 64;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 256;
    spec.seqLenKv = 256;
    spec.withSink = true;
    spec.mask = SdpaMask::SLIDING_WINDOW;
    spec.stats = SdpaStats::LSE;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
}

TEST_P(TestGpuFlydslSdpaAiwComprehensiveTier, AddsAFloatSink)
{
    SKIP_IF_NO_DEVICES();
    expectFloatSinksMatchTheReference(RdnaFamily::AIW);
}

TEST(TestGpuFlydslSdpaAiwDispatch, AddsASixteenBitSinkInTheQueryDtype)
{
    SKIP_IF_NO_DEVICES();
    expectSixteenBitSinksMatchTheReference(RdnaFamily::AIW);
}

/// A sink logit of -inf contributes nothing: rows with keys are plain softmax, and a row no
/// key reaches (bottom-right, Sq > Skv) gets O = 0 and LSE = -inf, not NaN.
SdpaGraphSpec sinkOfMinusInfinitySpec()
{
    SdpaGraphSpec spec;
    spec.headDim = 64;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 300;
    spec.seqLenKv = 64;
    spec.withSink = true;
    spec.sinkNegativeInfinity = true;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    return spec;
}

TEST(TestGpuFlydslSdpaAiwDispatch, AddsASinkOfMinusInfinityToRowsNoKeyReaches)
{
    SKIP_IF_NO_DEVICES();
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        sinkOfMinusInfinitySpec(), BF16_TOLERANCE, RdnaFamily::AIW);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, AddsASinkOfMinusInfinityToRowsNoKeyReaches)
{
    SKIP_IF_NO_DEVICES();
    const auto spec = sinkOfMinusInfinitySpec();
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE, true);
}

TEST(TestGpuFlydslSdpaAiwDispatch, ServesMlaAPaddedHeadDimAndVHeadsOfTheirOwn)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.headDim = 192;
    spec.valueHeadDim = 128;
    spec.seqLenQ = 200;
    spec.seqLenKv = 200;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
    spec.valueHeadDim.reset();
    spec.headDim = 80;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
    spec.headDim = 136;
    spec.mask = SdpaMask::NONE;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
    spec.headDim = 64;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.valueHeads = 4;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
}

TEST(TestGpuFlydslSdpaAiwDispatch, ServesAnyHeadDimPairOnAPaddedTier)
{
    // V narrower and wider than Q/K on the padded tiers, the LSE included: (128, 64) and
    // (96, 128); the other pairs and f16: Comprehensive/TestGpuFlydslSdpaAiwComprehensiveTier.
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.seqLenQ = 150;
    spec.seqLenKv = 170;
    spec.stats = SdpaStats::LSE;
    const std::array<std::array<int64_t, 2>, 2> pairs{{{128, 64}, {96, 128}}};
    for(const auto& [headDim, headDimV] : pairs)
    {
        spec.headDim = headDim;
        spec.valueHeadDim = headDimV;
        spec.mask = headDim < headDimV ? SdpaMask::BOTTOM_RIGHT_CAUSAL : SdpaMask::NONE;
        SCOPED_TRACE(std::to_string(headDim) + "/" + std::to_string(headDimV));
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
            spec, BF16_TOLERANCE, RdnaFamily::AIW);
    }
}

TEST_P(TestGpuFlydslSdpaAiwComprehensiveTier, ServesTheOtherHeadDimPairsOnAPaddedTier)
{
    // (200, 128) runs on the 224 tier, below the exact MLA 192/128 object; the last two on
    // the 384 tier.
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.seqLenQ = 150;
    spec.seqLenKv = 170;
    spec.stats = SdpaStats::LSE;
    const std::array<std::array<int64_t, 2>, 4> pairs{
        {{200, 128}, {256, 64}, {320, 128}, {256, 384}}};
    for(const auto& [headDim, headDimV] : pairs)
    {
        spec.headDim = headDim;
        spec.valueHeadDim = headDimV;
        spec.mask = headDim < headDimV ? SdpaMask::BOTTOM_RIGHT_CAUSAL : SdpaMask::NONE;
        SCOPED_TRACE(std::to_string(headDim) + "/" + std::to_string(headDimV));
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
            spec, BF16_TOLERANCE, RdnaFamily::AIW);
    }
    spec.headDim = 64;
    spec.valueHeadDim = 128;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.dataType = DataType::HALF;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE, RdnaFamily::AIW);
}

TEST(TestGpuFlydslSdpaAiwDispatch, WritesTheLseThroughItsOwnLayoutAndReadsARuntimeScale)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.headDim = 256;
    spec.seqLenQ = 150;
    spec.seqLenKv = 150;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    spec.statsSequenceMajor = true;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
    spec.headDim = 64;
    spec.scaleKind = SdpaScale::RUNTIME_TENSOR;
    spec.scale = 0.07F;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
}

/// Dropout with a bias at @p headDim: the mask read off O bit for bit through an additive bias (Q
/// zero and V the identity, so each O element is one key's kept, scaled probability), with a full
/// bias and a key-broadcast one [B, 1, 1, Skv], f32 and in the query's dtype, both causal
/// variants; rows the bias masks whole with -inf stay O = 0 and LSE = -inf under dropout.
void expectDropsThroughABias(int64_t headDim)
{
    SCOPED_TRACE("head_dim " + std::to_string(headDim));
    for(const auto mask : {SdpaMask::NONE, SdpaMask::BOTTOM_RIGHT_CAUSAL})
    {
        SdpaGraphSpec spec;
        spec.dataType = DataType::HALF;
        spec.batch = 2;
        spec.heads = 3;
        spec.kvHeads = 3;
        spec.headDim = headDim;
        spec.seqLenQ = 80;
        spec.seqLenKv = headDim;
        spec.mask = mask;
        spec.stats = SdpaStats::LSE;
        spec.withBias = true;
        setDropout(spec, 0.2F, 0x0123456789ABCDEFULL, 99);
        spec.exposeDropoutMask = true;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
        spec.biasDims = {spec.batch, 1, 1, spec.seqLenKv};
        spec.biasDataType = DataType::HALF;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
        spec.biasDims.clear();
        spec.biasDataType = DataType::FLOAT;
        spec.exposeDropoutMask = false;
        spec.biasNegativeInfinityRows = true;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
    }
}

} // namespace

// The harness above, reached with a named object (FlydslSdpaObjectTestSupport.hpp).
// Dropout on the RDNA prefill objects (kernel modification 27; gfx11 objects only): the mask
// read off O bit for bit against the oracle, and the output and undropped LSE against the
// reference with the oracle's mask. The same oracle checks the aiw objects, so a graph gets one
// mask on either family.
TEST(TestGpuFlydslSdpaRdnaDispatch, DropsThroughABias)
{
    SKIP_IF_NO_DEVICES();
    if(packedArchDeviceProperties().gcnArchName.rfind("gfx11", 0) != 0)
    {
        GTEST_SKIP() << "the RDNA 16-bit dropout objects ship for gfx11 only";
    }
    // head_dim 64, 128 and 256: Comprehensive/TestGpuFlydslSdpaRdnaComprehensiveTier.
    expectDropsThroughABias(96);
}

TEST_P(TestGpuFlydslSdpaRdnaComprehensiveTier, DropsThroughABias)
{
    SKIP_IF_NO_DEVICES();
    if(packedArchDeviceProperties().gcnArchName.rfind("gfx11", 0) != 0)
    {
        GTEST_SKIP() << "the RDNA 16-bit dropout objects ship for gfx11 only";
    }
    for(const int64_t headDim : {64, 128, 256})
    {
        expectDropsThroughABias(headDim);
    }
}

namespace
{

struct DropBitForBitCase
{
    int64_t headDim;
    SdpaMask mask;
    float p;
};

/// The mask read off O bit for bit through each of @p cases, at the head dim of the twin that
/// serves it.
void expectDropsTheOraclesMaskBitForBit(std::initializer_list<DropBitForBitCase> cases)
{
    for(const auto& c : cases)
    {
        SdpaGraphSpec spec;
        spec.dataType = DataType::HALF;
        spec.batch = 2;
        spec.heads = 3;
        spec.kvHeads = 3;
        spec.headDim = c.headDim;
        spec.seqLenQ = 80;
        spec.seqLenKv = c.headDim;
        spec.mask = c.mask;
        spec.stats = SdpaStats::LSE;
        // A seed past 32 bits, and an offset that carries into the counter's high word.
        setDropout(spec, c.p, 0x0123456789ABCDEFULL, (uint64_t{1} << 32) - 7);
        spec.exposeDropoutMask = true;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
    }
}

} // namespace

TEST(TestGpuFlydslSdpaRdnaDispatch, DropsTheOraclesMaskBitForBit)
{
    SKIP_IF_NO_DEVICES();
    // The RDNA dropout twins are gfx11-generic objects; gfx12 drops on the aiw objects
    // (COVERAGE §5.10), so a gfx12 device has nothing here to run.
    if(packedArchDeviceProperties().gcnArchName.rfind("gfx11", 0) != 0)
    {
        GTEST_SKIP() << "the RDNA 16-bit dropout objects ship for gfx11 only";
    }
    // head_dim 128: Comprehensive/TestGpuFlydslSdpaRdnaComprehensiveTier.
    expectDropsTheOraclesMaskBitForBit({{64, SdpaMask::NONE, 0.25F},
                                        {96, SdpaMask::TOP_LEFT_CAUSAL, 0.1F},
                                        {256, SdpaMask::TOP_LEFT_CAUSAL, 0.5F}});
}

TEST_P(TestGpuFlydslSdpaRdnaComprehensiveTier, DropsTheOraclesMaskBitForBitAtHeadDim128)
{
    SKIP_IF_NO_DEVICES();
    if(packedArchDeviceProperties().gcnArchName.rfind("gfx11", 0) != 0)
    {
        GTEST_SKIP() << "the RDNA 16-bit dropout objects ship for gfx11 only";
    }
    expectDropsTheOraclesMaskBitForBit({{128, SdpaMask::NONE, 0.3F}});
}

TEST_P(TestGpuFlydslSdpaRdnaComprehensiveTier, DropsWithTheUndroppedLse)
{
    SKIP_IF_NO_DEVICES();
    // The RDNA dropout twins are gfx11-generic objects; gfx12 drops on the aiw objects
    // (COVERAGE §5.10), so a gfx12 device has nothing here to run.
    if(packedArchDeviceProperties().gcnArchName.rfind("gfx11", 0) != 0)
    {
        GTEST_SKIP() << "the RDNA 16-bit dropout objects ship for gfx11 only";
    }
    SdpaGraphSpec spec;
    spec.headDim = 128;
    spec.heads = 4;
    spec.kvHeads = 2;
    spec.seqLenQ = 150;
    spec.seqLenKv = 130;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    setDropout(spec, 0.2F, 42U, 5U);
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
    spec.mask = SdpaMask::NONE;
    spec.headDim = 64;
    spec.layout = SdpaLayout::BHSD;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, DropsWithASeedAndOffsetGivenByValue)
{
    SKIP_IF_NO_DEVICES();
    // The RDNA dropout twins are gfx11-generic objects; gfx12 drops on the aiw objects
    // (COVERAGE §5.10), so a gfx12 device has nothing here to run.
    if(packedArchDeviceProperties().gcnArchName.rfind("gfx11", 0) != 0)
    {
        GTEST_SKIP() << "the RDNA 16-bit dropout objects ship for gfx11 only";
    }
    SdpaGraphSpec spec;
    spec.dataType = DataType::HALF;
    spec.headDim = 64;
    spec.seqLenQ = 40;
    spec.seqLenKv = 64;
    spec.stats = SdpaStats::LSE;
    setDropout(spec, 0.3F, 0xFEDCBA9876543210ULL, 1000U);
    spec.exposeDropoutMask = true;
    spec.passByValueTensors.insert(FLYDSL_SDPA_RDNA_DROPOUT_SEED_UID);
    spec.passByValueTensors.insert(FLYDSL_SDPA_RDNA_DROPOUT_OFFSET_UID);
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
}

namespace
{

/// The mask read off O bit for bit (Q zero, V the identity) at each of @p headDims, both
/// corners: a full batch, one with odd lengths and one with no queries.
void expectDropsTheDenseMaskUnderPadding(std::initializer_list<int64_t> headDims)
{
    for(const int64_t headDim : headDims)
    {
        for(const auto mask : {SdpaMask::NONE, SdpaMask::BOTTOM_RIGHT_CAUSAL})
        {
            SCOPED_TRACE("head_dim " + std::to_string(headDim));
            SdpaGraphSpec spec;
            spec.dataType = DataType::HALF;
            spec.batch = 3;
            spec.heads = 2;
            spec.kvHeads = 2;
            spec.headDim = headDim;
            spec.seqLenQ = 48;
            spec.seqLenKv = headDim;
            spec.mask = mask;
            spec.stats = SdpaStats::LSE;
            setDropout(spec, 0.25F, 0x0123456789ABCDEFULL, (uint64_t{1} << 32) - 7);
            setPadding(spec,
                       {48, 29, 0},
                       {static_cast<int32_t>(headDim), static_cast<int32_t>(headDim / 2 + 3), 7});
            spec.exposeDropoutMask = true;
            expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
        }
    }
}

} // namespace

// Dropout under padding on the gfx11 twins: the kernels draw the mask at the launch's
// extents (AOTriton's max_seqlen_q/k), so a padded batch's real rows keep the dense graph's
// bits, and its padded rows are filled O = 0, LSE = -inf, as without dropout.
TEST(TestGpuFlydslSdpaRdnaDispatch, DropsTheDenseMaskUnderPadding)
{
    SKIP_IF_NO_DEVICES();
    if(packedArchDeviceProperties().gcnArchName.rfind("gfx11", 0) != 0)
    {
        GTEST_SKIP() << "the RDNA 16-bit dropout objects ship for gfx11 only";
    }
    // head_dim 96 and 256: Comprehensive/TestGpuFlydslSdpaRdnaComprehensiveTier.
    expectDropsTheDenseMaskUnderPadding({64, 128});
}

TEST_P(TestGpuFlydslSdpaRdnaComprehensiveTier, DropsTheDenseMaskUnderPaddingAtTheOtherTwinWidths)
{
    SKIP_IF_NO_DEVICES();
    if(packedArchDeviceProperties().gcnArchName.rfind("gfx11", 0) != 0)
    {
        GTEST_SKIP() << "the RDNA 16-bit dropout objects ship for gfx11 only";
    }
    expectDropsTheDenseMaskUnderPadding({96, 256});
}

TEST(TestGpuFlydslSdpaRdnaDispatch, DropsUnderPaddingWithTheUndroppedLse)
{
    SKIP_IF_NO_DEVICES();
    if(packedArchDeviceProperties().gcnArchName.rfind("gfx11", 0) != 0)
    {
        GTEST_SKIP() << "the RDNA 16-bit dropout objects ship for gfx11 only";
    }
    // GQA, a batch with no keys and one with no queries, lengths without padding_mask, in
    // both dtypes.
    SdpaGraphSpec spec;
    spec.batch = 3;
    spec.headDim = 128;
    spec.heads = 4;
    spec.kvHeads = 2;
    spec.seqLenQ = 70;
    spec.seqLenKv = 90;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    setDropout(spec, 0.2F, 42U, 5U);
    setPadding(spec, {70, 0, 33}, {0, 90, 61});
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
    spec.mask = SdpaMask::NONE;
    spec.headDim = 64;
    spec.paddingMask = false;
    spec.dataType = DataType::HALF;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, WritesTheRngDumpItAppliedUnderPadding)
{
    SKIP_IF_NO_DEVICES();
    if(packedArchDeviceProperties().gcnArchName.rfind("gfx11", 0) != 0)
    {
        GTEST_SKIP() << "the RDNA 16-bit dropout objects ship for gfx11 only";
    }
    // The dump is the oracle's mask at every element, padded rows included, and O is hipDNN's
    // CPU reference run with the dump as its mask and the graph's lengths.
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(crossFamilyPaddedDropoutSpec(),
                                                             F16_TOLERANCE);
    // The seed and offset by value, top-left, a key count not a multiple of 8.
    auto spec = crossFamilyPaddedDropoutSpec();
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.seqLenKv = 53;
    setPadding(spec, {40, 1, 25}, {53, 9, 0});
    spec.passByValueTensors.insert(FLYDSL_SDPA_RDNA_DROPOUT_SEED_UID);
    spec.passByValueTensors.insert(FLYDSL_SDPA_RDNA_DROPOUT_OFFSET_UID);
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
}

namespace
{

/// The cases of packedDropoutSpecs() a test runs: every one, all but the one-signed-values
/// cases (the standard tier's), or those alone.
enum class PackedDropoutSelection
{
    ALL,
    WITHOUT_ONE_SIGNED,
    ONLY_ONE_SIGNED,
};

/// packedDropoutSpecs() on @p family: O and the undropped LSE against the per-sequence oracle
/// with the oracle's mask (bit for bit read off O where Q is zero and V the identity), and the
/// RNG dump equal to the oracle's mask at every element with hipDNN's keep-rate check, O equal
/// to hipDNN's CPU reference run with it.
void expectPackedSequencesDropAsDense(RdnaFamily family, PackedDropoutSelection selection)
{
    size_t oneSignedCases = 0;
    for(const auto& [name, spec] : packedDropoutSpecs(family != RdnaFamily::AIW))
    {
        const bool oneSigned = name.rfind("OneSignedValues", 0) == 0;
        oneSignedCases += oneSigned ? 1 : 0;
        if((selection == PackedDropoutSelection::WITHOUT_ONE_SIGNED && oneSigned)
           || (selection == PackedDropoutSelection::ONLY_ONE_SIGNED && !oneSigned))
        {
            continue;
        }
        SCOPED_TRACE(name);
        if(spec.dataType == DataType::HALF)
        {
            expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE, family);
        }
        else
        {
            expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
                spec, BF16_TOLERANCE, family);
        }
    }
    // A renamed case would move a one-signed case between the tiers' slices unnoticed.
    ASSERT_EQ(oneSignedCases, size_t{2}); // OneSignedValuesBf16 and OneSignedValuesF16
}

} // namespace

// Packed (THD) sequences that drop, on the gfx11 twins: each sequence draws at the graph's
// extents and at positions within it (AOTriton's varlen counters), so its mask is the dense
// graph's, and its dump too.
TEST(TestGpuFlydslSdpaRdnaDispatch, DropsPackedSequencesWithTheDenseMask)
{
    SKIP_IF_NO_DEVICES();
    if(packedArchDeviceProperties().gcnArchName.rfind("gfx11", 0) != 0)
    {
        GTEST_SKIP() << "the RDNA 16-bit dropout objects ship for gfx11 only (gfx12 drops 16-bit "
                        "graphs on the aiw objects; f32: DropsF32PackedSequencesWithTheDenseMask)";
    }
    expectPackedSequencesDropAsDense(RdnaFamily::PREFILL,
                                     PackedDropoutSelection::WITHOUT_ONE_SIGNED);
}

// The one-signed-values cases of packedDropoutSpecs() on the same objects.
TEST_P(TestGpuFlydslSdpaRdnaComprehensiveTier, DropsPackedSequencesOverOneSignedValues)
{
    SKIP_IF_NO_DEVICES();
    if(packedArchDeviceProperties().gcnArchName.rfind("gfx11", 0) != 0)
    {
        GTEST_SKIP() << "the RDNA 16-bit dropout objects ship for gfx11 only";
    }
    expectPackedSequencesDropAsDense(RdnaFamily::PREFILL, PackedDropoutSelection::ONLY_ONE_SIGNED);
}

// The same packed, dropping cases in f32 (packedF32DropoutSpecs), on the exact-f32 dropout
// objects of both targets; on gfx12 these are the RDNA prefill engine's only dropout objects.
TEST(TestGpuFlydslSdpaRdnaDispatch, DropsF32PackedSequencesWithTheDenseMask)
{
    SKIP_IF_NO_DEVICES();
    for(const auto& [name, spec] : packedF32DropoutSpecs(true))
    {
        SCOPED_TRACE(name);
        expectSdpaMatchesReference<float>(spec, F32_TOLERANCE, RdnaFamily::PREFILL);
    }
}

TEST(TestGpuFlydslSdpaRdnaDispatch, WritesTheCrossFamilyPaddedRngDump)
{
    SKIP_IF_NO_DEVICES();
    if(packedArchDeviceProperties().gcnArchName.rfind("gfx11", 0) != 0)
    {
        GTEST_SKIP() << "the RDNA 16-bit dropout objects ship for gfx11 only";
    }
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(crossFamilyPaddedDropoutSpec(),
                                                             F16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, DropsThroughABiasUnderPadding)
{
    SKIP_IF_NO_DEVICES();
    if(packedArchDeviceProperties().gcnArchName.rfind("gfx11", 0) != 0)
    {
        GTEST_SKIP() << "the RDNA 16-bit dropout objects ship for gfx11 only";
    }
    // Dropout with a bias under padding: a bias in either dtype at a key length that is not a multiple of 8,
    // with NaN in every bias element past each batch's keys (never read).
    SdpaGraphSpec spec;
    spec.dataType = DataType::HALF;
    spec.batch = 2;
    spec.heads = 2;
    spec.kvHeads = 2;
    spec.headDim = 64;
    spec.seqLenQ = 40;
    spec.seqLenKv = 61;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    spec.withBias = true;
    spec.biasNanPastKeys = true;
    spec.biasDims = {spec.batch, spec.heads, spec.seqLenQ, spec.seqLenKv};
    setDropout(spec, 0.2F, 7U, 3U);
    setPadding(spec, {40, 19}, {61, 35});
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
    spec.biasDataType = DataType::HALF;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
}

// Padding on device, RDNA prefill and decode (kernel modifications 26 and 28): each batch's
// own lengths, padded rows written as O = 0 and LSE = -inf (sink objects too), keys past a
// batch's key length masked, every mask at each batch's own corner.
TEST(TestGpuFlydslSdpaRdnaDispatch, PadsEachBatchToItsOwnLengths)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.batch = 5;
    spec.headDim = 64;
    spec.seqLenQ = 130;
    spec.seqLenKv = 130;
    spec.stats = SdpaStats::LSE;
    // Full; one query row; no query row; odd lengths; no key, so every row is keyless.
    setPadding(spec, {130, 1, 0, 77, 30}, {130, 100, 33, 129, 0});
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.dataType = DataType::HALF;
    spec.layout = SdpaLayout::BHSD;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, PutsEachBatchsBottomRightMaskAtItsOwnCorner)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.batch = 4;
    spec.headDim = 64;
    spec.heads = 4;
    spec.kvHeads = 2;
    spec.seqLenQ = 96;
    spec.seqLenKv = 96;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    // More queries than keys (leading keyless rows), fewer, equal, one of each.
    setPadding(spec, {70, 20, 96, 1}, {37, 90, 96, 1});
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
    // A bottom-right window, each batch's own.
    spec.leftBound = 8;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
}

namespace
{

/// Padded graphs with a bias at every key length mod 8 (the aiw objects read the bias 8 keys at
/// a time), more queries than keys, a bias of its own per batch that is NaN past each batch's
/// keys (masked whatever it holds there), rows at the lowest finite value, -inf and NaN, and an
/// f32 bias. The CDNA vectorized objects read past a batch's bias view here until vendored-kernel
/// modification 37; the RDNA objects' bias view spans the launch's extents and they read one key
/// at a time, and the aiw objects read whole vectors only inside a batch's keys (its tail tile
/// one key at a time), so neither family has that hazard: this pins it.
void expectPaddedBiasAtEveryKeyLength(RdnaFamily family)
{
    using hipdnn_data_sdk::types::bfloat16;
    SdpaGraphSpec spec;
    spec.batch = 4;
    spec.heads = 4;
    spec.kvHeads = 2;
    spec.seqLenQ = 160;
    spec.seqLenKv = 296;
    spec.stats = SdpaStats::LSE;
    spec.withBias = true;
    spec.biasDataType = DataType::BFLOAT16;
    spec.biasDims = {4, 4, 160, 296};
    spec.biasNanPastKeys = true;
    struct Lengths
    {
        std::vector<int32_t> q;
        std::vector<int32_t> kv;
    };
    std::array<Lengths, 3> lengthSets{Lengths{{129, 70, 160, 3}, {57, 58, 59, 60}},
                                      Lengths{{129, 70, 160, 3}, {61, 62, 63, 64}},
                                      Lengths{{160, 1, 100, 159}, {293, 294, 295, 133}}};
    if(family == RdnaFamily::DECODE)
    {
        // A speculative step of up to 3 rows.
        spec.seqLenQ = 3;
        spec.biasDims = {4, 4, 3, 296};
        for(auto& lengths : lengthSets)
        {
            lengths.q = {3, 1, 2, 3};
        }
    }
    for(const auto& lengths : lengthSets)
    {
        setPadding(spec, lengths.q, lengths.kv);
        for(const int64_t headDim : {int64_t{64}, int64_t{128}})
        {
            for(const auto mask : {SdpaMask::NONE, SdpaMask::BOTTOM_RIGHT_CAUSAL})
            {
                SCOPED_TRACE("keys " + std::to_string(lengths.kv.front()) + ", head_dim "
                             + std::to_string(headDim)
                             + (mask == SdpaMask::NONE ? "" : ", bottom-right"));
                spec.headDim = headDim;
                spec.mask = mask;
                expectSdpaMatchesReference<bfloat16>(spec, BF16_TOLERANCE, family);
            }
        }
    }
    auto edge = spec;
    edge.headDim = 128;
    edge.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    setPadding(edge, lengthSets[1].q, lengthSets[1].kv);
    {
        SCOPED_TRACE("rows at the lowest finite value, -inf leading keys");
        auto rows = edge;
        rows.biasMasksRows = true;
        rows.biasNegativeInfinityLeadingKeys = 40;
        expectSdpaMatchesReference<bfloat16>(rows, BF16_TOLERANCE, family);
    }
    {
        SCOPED_TRACE("-inf rows");
        auto rows = edge;
        rows.biasNegativeInfinityRows = true;
        expectSdpaMatchesReference<bfloat16>(rows, BF16_TOLERANCE, family);
    }
    {
        SCOPED_TRACE("NaN rows");
        auto rows = edge;
        rows.biasNanRows = true;
        expectSdpaMatchesReference<bfloat16>(rows, BF16_TOLERANCE, family);
    }
    {
        SCOPED_TRACE("an f32 bias");
        auto f32 = edge;
        f32.biasDataType = DataType::FLOAT;
        f32.alignment[FLYDSL_SDPA_RDNA_BIAS_UID] = 32;
        expectSdpaMatchesReference<bfloat16>(f32, BF16_TOLERANCE, family);
    }
}

} // namespace

TEST_P(TestGpuFlydslSdpaRdnaComprehensiveTier, PadsWithABiasAtEveryKeyLength)
{
    SKIP_IF_NO_DEVICES();
    expectPaddedBiasAtEveryKeyLength(RdnaFamily::PREFILL);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, DecodesPaddedBatchesWithABiasAtEveryKeyLength)
{
    SKIP_IF_NO_DEVICES();
    expectPaddedBiasAtEveryKeyLength(RdnaFamily::DECODE);
}

TEST_P(TestGpuFlydslSdpaAiwComprehensiveTier, PadsWithABiasAtEveryKeyLength)
{
    SKIP_IF_NO_DEVICES();
    expectPaddedBiasAtEveryKeyLength(RdnaFamily::AIW);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, PadsWithABiasASinkAndAGenericHeadDim)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.batch = 3;
    spec.headDim = 64;
    spec.seqLenQ = 80;
    spec.seqLenKv = 96;
    spec.stats = SdpaStats::LSE;
    setPadding(spec, {80, 33, 5}, {64, 96, 17});
    spec.withBias = true;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
    spec.withBias = false;
    spec.withSink = true;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
    spec.withSink = false;
    spec.headDim = 80;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, DecodesEachBatchAgainstItsOwnCache)
{
    SKIP_IF_NO_DEVICES();
    // Batched decode with different context lengths: lengths 0, 1, short and full, splits
    // sized for the longest left empty for the shorter.
    SdpaGraphSpec spec;
    spec.batch = 4;
    spec.headDim = 64;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 1;
    spec.seqLenKv = 600;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    setPadding(spec, {1, 1, 1, 0}, {600, 1, 0, 300});
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE, true);
    // A speculative step of 3 rows, one batch with 2 of them.
    spec.seqLenQ = 3;
    setPadding(spec, {3, 2, 3, 1}, {600, 40, 3, 300});
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE, true);
    spec.withBias = true;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE, true);
    // A long cache split several ways, so the merge kernel runs: it fills the padded rows
    // (the second batch's last two).
    spec.withBias = false;
    spec.batch = 2;
    spec.seqLenKv = 4096;
    setPadding(spec, {3, 1}, {4096, 100});
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE, true);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, PadsWithLengthsAndNoPaddingMask)
{
    SKIP_IF_NO_DEVICES();
    // SEM-008: the lengths without padding_mask are padding, as hipDNN's references read them.
    SdpaGraphSpec spec;
    spec.batch = 3;
    spec.headDim = 64;
    spec.seqLenQ = 96;
    spec.seqLenKv = 96;
    spec.stats = SdpaStats::LSE;
    setPadding(spec, {96, 40, 0}, {50, 96, 7});
    spec.paddingMask = false;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
    spec.seqLenQ = 1;
    setPadding(spec, {1, 0, 1}, {96, 40, 0});
    spec.paddingMask = false;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE, true);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, ClampsLengthsOutsideTheSequence)
{
    SKIP_IF_NO_DEVICES();
    // A length below 0 reads as 0 and one past the sequence extent as the extent, as hipDNN's
    // GPU reference clamps them (modification 28): no row or key outside the batch's slice.
    SdpaGraphSpec spec;
    spec.batch = 3;
    spec.headDim = 64;
    spec.seqLenQ = 80;
    spec.seqLenKv = 96;
    spec.stats = SdpaStats::LSE;
    setPadding(spec, {-5, 500, 40}, {500, 30, -1});
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
    spec.seqLenQ = 2;
    spec.seqLenKv = 600;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    setPadding(spec, {7, -2, 1}, {9000, 300, -40});
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE, true);
}

// Padding on device: each batch's own lengths, rows past a batch's query length written as
// O = 0 and LSE = -inf (aiw modification 10; the harness fills them with NaN beforehand), keys
// past its key length masked, a bottom-right diagonal at each batch's Skv_b - Sq_b.
TEST(TestGpuFlydslSdpaAiwDispatch, PadsWithLengthsAndNoPaddingMask)
{
    SKIP_IF_NO_DEVICES();
    // SEM-008, as on RDNA.
    SdpaGraphSpec spec;
    spec.batch = 3;
    spec.headDim = 128;
    spec.seqLenQ = 96;
    spec.seqLenKv = 96;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    setPadding(spec, {96, 40, 0}, {50, 96, 7});
    spec.paddingMask = false;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
}

TEST(TestGpuFlydslSdpaAiwDispatch, ClampsLengthsOutsideTheSequence)
{
    SKIP_IF_NO_DEVICES();
    // As on RDNA: below 0 reads as 0, past the extent as the extent (aiw modification 10).
    SdpaGraphSpec spec;
    spec.batch = 3;
    spec.headDim = 64;
    spec.seqLenQ = 80;
    spec.seqLenKv = 96;
    spec.stats = SdpaStats::LSE;
    setPadding(spec, {-5, 500, 40}, {500, 30, -1});
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
}

TEST(TestGpuFlydslSdpaAiwDispatch, PadsEachBatchToItsOwnLengths)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.batch = 5;
    spec.headDim = 128;
    spec.seqLenQ = 200;
    spec.seqLenKv = 200;
    spec.stats = SdpaStats::LSE;
    // Full; one query row; no query row; an odd length; no key, so every row is keyless
    // (O = 0, LSE = -inf).
    setPadding(spec, {200, 1, 0, 77, 30}, {200, 150, 33, 129, 0});
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.dataType = DataType::HALF;
    spec.layout = SdpaLayout::BHSD;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE, RdnaFamily::AIW);
}

TEST(TestGpuFlydslSdpaAiwDispatch, PutsEachBatchsBottomRightDiagonalAtItsOwnCorner)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.batch = 4;
    spec.headDim = 64;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 160;
    spec.seqLenKv = 160;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    // More queries than keys (leading keyless rows), fewer, equal, and one of each.
    setPadding(spec, {100, 40, 160, 1}, {37, 150, 160, 1});
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
}

TEST(TestGpuFlydslSdpaAiwDispatch, PadsUnderATopLeftWindowAMaskAndASink)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.batch = 3;
    spec.headDim = 64;
    spec.seqLenQ = 192;
    spec.seqLenKv = 192;
    spec.mask = SdpaMask::SLIDING_WINDOW;
    spec.stats = SdpaStats::LSE;
    setPadding(spec, {192, 70, 5}, {150, 192, 64});
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);

    spec.mask = SdpaMask::NONE;
    spec.withBias = true;
    spec.biasDataType = spec.dataType;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);

    spec.withBias = false;
    spec.withSink = true;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
}

TEST(TestGpuFlydslSdpaAiwDispatch, PadsAPaddedHeadDimTier)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.batch = 2;
    spec.headDim = 80;
    spec.seqLenQ = 130;
    spec.seqLenKv = 170;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    setPadding(spec, {129, 17}, {170, 18});
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
}

// Packed (THD) on device: each sequence stored end to end through the cumulative token tables,
// against the same per-sequence reference as padding (the harness packs the dense values and
// unpacks O and the [T, H] LSE).
TEST(TestGpuFlydslSdpaAiwDispatch, PacksSequencesEndToEnd)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.batch = 5;
    spec.headDim = 128;
    spec.seqLenQ = 200;
    spec.seqLenKv = 200;
    spec.stats = SdpaStats::LSE;
    // The longest; one query token; none; an odd length; no key, so every row is keyless
    // (O = 0, LSE = -inf).
    setPacked(spec, {200, 1, 0, 77, 30}, {200, 150, 33, 129, 0});
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.dataType = DataType::HALF;
    spec.stats = SdpaStats::NONE;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE, RdnaFamily::AIW);
}

TEST(TestGpuFlydslSdpaAiwDispatch, PutsEachPackedSequencesBottomRightDiagonalAtItsOwnCorner)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.batch = 4;
    spec.headDim = 64;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 160;
    spec.seqLenKv = 160;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    // More queries than keys (leading keyless rows), fewer, equal, and one of each.
    setPacked(spec, {100, 40, 160, 1}, {37, 150, 160, 1});
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
}

TEST(TestGpuFlydslSdpaAiwDispatch, PacksUnderATopLeftWindowAndWithASink)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.batch = 3;
    spec.headDim = 64;
    spec.seqLenQ = 192;
    spec.seqLenKv = 192;
    spec.mask = SdpaMask::SLIDING_WINDOW;
    spec.stats = SdpaStats::LSE;
    setPacked(spec, {192, 70, 5}, {150, 192, 64});
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);

    spec.mask = SdpaMask::NONE;
    spec.withSink = true;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
}

TEST(TestGpuFlydslSdpaAiwDispatch, PacksAPaddedHeadDimTierThroughOneTable)
{
    SKIP_IF_NO_DEVICES();
    // Self-attention, every operand through one table.
    SdpaGraphSpec spec;
    spec.batch = 3;
    spec.headDim = 80;
    spec.seqLenQ = 170;
    spec.seqLenKv = 170;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    setPacked(spec, {170, 18, 99}, {170, 18, 99});
    spec.raggedOffsetOf[FLYDSL_SDPA_RDNA_K_UID] = FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID;
    spec.raggedOffsetOf[FLYDSL_SDPA_RDNA_V_UID] = FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
}

// Packed (THD) sequences on the RDNA prefill objects (kernel modification 29), through the
// same test-local per-sequence oracle as the aiw cases. The packed buffers hold exactly the
// sequences' tokens, so a load past the last sequence would leave the allocation.
TEST(TestGpuFlydslSdpaRdnaDispatch, PacksSequencesEndToEnd)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.batch = 5;
    spec.headDim = 128;
    spec.seqLenQ = 200;
    spec.seqLenKv = 200;
    spec.stats = SdpaStats::LSE;
    // The longest; one query token; none; an odd length; no key, so every row is keyless
    // (O = 0, LSE = -inf).
    setPacked(spec, {200, 1, 0, 77, 30}, {200, 150, 33, 129, 0});
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::PREFILL);
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.dataType = DataType::HALF;
    spec.stats = SdpaStats::NONE;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(
        spec, F16_TOLERANCE, RdnaFamily::PREFILL);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, PutsEachPackedSequencesBottomRightBoundsAtItsOwnCorner)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.batch = 4;
    spec.headDim = 64;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 160;
    spec.seqLenKv = 160;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    // More queries than keys (leading keyless rows), fewer, equal, and one of each.
    setPacked(spec, {100, 40, 160, 1}, {37, 150, 160, 1});
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::PREFILL);
    // A bottom-right window, which the aiw kernel cannot move per sequence.
    spec.leftBound = 24;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::PREFILL);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, PacksAGenericHeadDimWithASinkThroughOneTable)
{
    SKIP_IF_NO_DEVICES();
    // Self-attention, every operand through one table, on a generic tier.
    SdpaGraphSpec spec;
    spec.batch = 3;
    spec.headDim = 80;
    spec.seqLenQ = 170;
    spec.seqLenKv = 170;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    setPacked(spec, {170, 18, 99}, {170, 18, 99});
    spec.raggedOffsetOf[FLYDSL_SDPA_RDNA_K_UID] = FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID;
    spec.raggedOffsetOf[FLYDSL_SDPA_RDNA_V_UID] = FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::PREFILL);
    // A sink, at a head dim with sink objects.
    spec.headDim = 64;
    spec.mask = SdpaMask::NONE;
    spec.withSink = true;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::PREFILL);
}

TEST_P(TestGpuFlydslSdpaRdnaComprehensiveTier, PacksSequencesWithTrailingPaddingPerBatch)
{
    // cuDNN's packed form with lengths: each sequence is its per-batch length's rows and keys
    // from its table entry (modification 37). The slot's rows past the length are no outputs and
    // stay unwritten, and its keys past the length are never read (the packed buffer holds real
    // values there). Lengths 0, short and the whole slot.
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.batch = 4;
    spec.headDim = 64;
    spec.heads = 4;
    spec.kvHeads = 2;
    spec.seqLenQ = 160;
    spec.seqLenKv = 160;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    setPacked(spec, {160, 50, 1, 90}, {160, 70, 40, 33});
    setPadding(spec, {150, 50, 0, 90}, {100, 3, 40, 0});
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::PREFILL);
    // Without padding_mask (hipDNN's SEM-008), top-left, a generic tier, f16.
    spec.paddingMask = false;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.headDim = 80;
    spec.dataType = DataType::HALF;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(
        spec, F16_TOLERANCE, RdnaFamily::PREFILL);
    // A sink: a padded row is not a keyless row, so it is -inf, not the sink.
    spec.headDim = 64;
    spec.mask = SdpaMask::NONE;
    spec.dataType = DataType::BFLOAT16;
    spec.withSink = true;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::PREFILL);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, MirrorsSequsedKOnPackedKeySlots)
{
    // PyTorch's varlen seqused_k as a hipDNN graph: Q packed through cu_seqlens_q with
    // seq_len_q its own token counts, K and V packed through cu_seqlens_k slots with
    // seq_len_kv = seqused_k <= the slot. Each slot's keys past seqused_k hold NaN, so a read
    // of one turns rows NaN; a bottom-right diagonal sits at seqused_k - Sq_b; seqused_k = 0
    // leaves every row keyless (O = 0, LSE = -inf); GQA. Checked against the per-sequence
    // oracle and hipDNN's CPU reference (the dense rewrite its executors run).
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.batch = 4;
    spec.headDim = 64;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 64;
    spec.seqLenKv = 128;
    spec.stats = SdpaStats::LSE;
    // Fewer queries than used keys, one query (decode), more (leading keyless rows
    // bottom-right), and no used key at all.
    setPacked(spec, {48, 1, 64, 17}, {128, 96, 64, 80});
    setPadding(spec, {48, 1, 64, 17}, {100, 33, 20, 0});
    spec.slotTailNan = true;
    for(const auto mask :
        {SdpaMask::NONE, SdpaMask::TOP_LEFT_CAUSAL, SdpaMask::BOTTOM_RIGHT_CAUSAL})
    {
        SCOPED_TRACE(static_cast<int>(mask));
        spec.mask = mask;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
            spec, BF16_TOLERANCE, RdnaFamily::PREFILL);
    }
    spec.dataType = DataType::HALF;
    spec.stats = SdpaStats::NONE;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(
        spec, F16_TOLERANCE, RdnaFamily::PREFILL);
}

// Dropout on device: the mask read off O bit for bit against the oracle (Q zero, V the
// identity, so each O element is one key's kept-and-scaled probability), and the full
// output and the undropped LSE against the reference with the oracle's mask.
namespace
{

/// Dropout with a mask on the aiw objects at each of @p headDims: the mask read off O bit for
/// bit through an additive bias (Q zero and V the identity, so each O element is one key's
/// kept, scaled probability), with a full bias and a key-broadcast one [B, 1, 1, Skv], f32 and
/// in the query's dtype, both causal variants; rows the bias masks whole with -inf stay O = 0
/// and LSE = -inf under dropout.
void expectDropsThroughAMask(std::initializer_list<int64_t> headDims)
{
    for(const int64_t headDim : headDims)
    {
        for(const auto mask : {SdpaMask::NONE, SdpaMask::BOTTOM_RIGHT_CAUSAL})
        {
            SdpaGraphSpec spec;
            spec.dataType = DataType::HALF;
            spec.batch = 2;
            spec.heads = 3;
            spec.kvHeads = 3;
            spec.headDim = headDim;
            spec.seqLenQ = 80;
            spec.seqLenKv = headDim;
            spec.mask = mask;
            spec.stats = SdpaStats::LSE;
            spec.withBias = true;
            // The aiw f32-mask objects load the mask 32 bytes at a time.
            spec.alignment[FLYDSL_SDPA_RDNA_BIAS_UID] = 32;
            setDropout(spec, 0.2F, 0x0123456789ABCDEFULL, 99);
            spec.exposeDropoutMask = true;
            expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(
                spec, F16_TOLERANCE, RdnaFamily::AIW);
            spec.biasDims = {spec.batch, 1, 1, spec.seqLenKv};
            spec.biasDataType = DataType::HALF;
            expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(
                spec, F16_TOLERANCE, RdnaFamily::AIW);
            spec.biasDims.clear();
            spec.biasDataType = DataType::FLOAT;
            spec.exposeDropoutMask = false;
            spec.biasNegativeInfinityRows = true;
            expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(
                spec, F16_TOLERANCE, RdnaFamily::AIW);
        }
    }
}

} // namespace

TEST(TestGpuFlydslSdpaAiwDispatch, DropsThroughAMask)
{
    SKIP_IF_NO_DEVICES();
    // head_dim 128 and 256: Comprehensive/TestGpuFlydslSdpaAiwComprehensiveTier.
    expectDropsThroughAMask({64});
}

TEST_P(TestGpuFlydslSdpaAiwComprehensiveTier, DropsThroughAMaskAtHeadDims128And256)
{
    SKIP_IF_NO_DEVICES();
    expectDropsThroughAMask({128, 256});
}

namespace
{

/// The mask read off O bit for bit on the aiw objects through each of @p cases, at the head
/// dim of the object that serves it.
void expectAiwDropsTheOraclesMaskBitForBit(std::initializer_list<DropBitForBitCase> cases)
{
    for(const auto& c : cases)
    {
        SdpaGraphSpec spec;
        spec.dataType = DataType::HALF;
        spec.batch = 2;
        spec.heads = 3;
        spec.kvHeads = 3;
        spec.headDim = c.headDim;
        spec.seqLenQ = 150;
        spec.seqLenKv = c.headDim;
        spec.mask = c.mask;
        spec.stats = SdpaStats::LSE;
        // A seed past 32 bits, and an offset that carries into the counter's high word.
        setDropout(spec, c.p, 0x0123456789ABCDEFULL, (uint64_t{1} << 32) - 7);
        spec.exposeDropoutMask = true;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(
            spec, F16_TOLERANCE, RdnaFamily::AIW);
    }
}

} // namespace

TEST(TestGpuFlydslSdpaAiwDispatch, DropsTheOraclesMaskBitForBit)
{
    SKIP_IF_NO_DEVICES();
    // head_dim 128 and 256: Comprehensive/TestGpuFlydslSdpaAiwComprehensiveTier.
    expectAiwDropsTheOraclesMaskBitForBit({{64, SdpaMask::NONE, 0.25F}});
}

TEST_P(TestGpuFlydslSdpaAiwComprehensiveTier, DropsTheOraclesMaskBitForBitAtHeadDims128And256)
{
    SKIP_IF_NO_DEVICES();
    expectAiwDropsTheOraclesMaskBitForBit(
        {{128, SdpaMask::TOP_LEFT_CAUSAL, 0.1F}, {256, SdpaMask::NONE, 0.5F}});
}

TEST(TestGpuFlydslSdpaAiwDispatch, WritesTheRngDumpItApplied)
{
    SKIP_IF_NO_DEVICES();
    struct Case
    {
        int64_t headDim;
        SdpaMask mask;
        int64_t seqLenKv;
        float p;
    };
    // Keys not a multiple of 4, masked keys, GQA, a seed past 32 bits and an offset that
    // carries into the counter's high word.
    for(const auto& c :
        {Case{64, SdpaMask::NONE, 70, 0.25F}, Case{128, SdpaMask::TOP_LEFT_CAUSAL, 96, 0.1F}})
    {
        SdpaGraphSpec spec;
        spec.dataType = DataType::HALF;
        spec.batch = 2;
        spec.heads = 4;
        spec.kvHeads = 2;
        spec.headDim = c.headDim;
        spec.seqLenQ = 40;
        spec.seqLenKv = c.seqLenKv;
        spec.mask = c.mask;
        spec.stats = SdpaStats::LSE;
        setDropoutWithRngDump(spec, c.p, 0x0123456789ABCDEFULL, (uint64_t{1} << 32) - 7);
        expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(
            spec, F16_TOLERANCE, RdnaFamily::AIW);
    }
    // The seed and the offset given by value.
    SdpaGraphSpec byValue;
    byValue.seqLenQ = 33;
    byValue.seqLenKv = 77;
    byValue.stats = SdpaStats::LSE;
    setDropoutWithRngDump(byValue, 0.3F, 42U, 5U);
    byValue.passByValueTensors.insert(FLYDSL_SDPA_RDNA_DROPOUT_SEED_UID);
    byValue.passByValueTensors.insert(FLYDSL_SDPA_RDNA_DROPOUT_OFFSET_UID);
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        byValue, BF16_TOLERANCE, RdnaFamily::AIW);
}

TEST_P(TestGpuFlydslSdpaAiwComprehensiveTier, DropsWithTheUndroppedLse)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.headDim = 128;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 300;
    spec.seqLenKv = 270;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    setDropout(spec, 0.2F, 42U, 5U);
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
    spec.mask = SdpaMask::NONE;
    spec.headDim = 64;
    spec.layout = SdpaLayout::BHSD;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
}

TEST(TestGpuFlydslSdpaAiwDispatch, DropsWithASeedAndOffsetGivenByValue)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.dataType = DataType::HALF;
    spec.headDim = 64;
    spec.seqLenQ = 70;
    spec.seqLenKv = 64;
    spec.stats = SdpaStats::LSE;
    setDropout(spec, 0.3F, 0xFEDCBA9876543210ULL, 1000U);
    spec.exposeDropoutMask = true;
    spec.passByValueTensors.insert(FLYDSL_SDPA_RDNA_DROPOUT_SEED_UID);
    spec.passByValueTensors.insert(FLYDSL_SDPA_RDNA_DROPOUT_OFFSET_UID);
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE, RdnaFamily::AIW);
    // INT32 by value: widened on the host to the same counter.
    spec.dropoutSeed = 77U;
    spec.dropoutSeedDataType = DataType::INT32;
    spec.dropoutOffsetDataType = DataType::INT32;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE, RdnaFamily::AIW);
}

namespace
{

/// The mask read off O bit for bit on the aiw objects (Q zero, V the identity) at each of
/// @p headDims, both corners: a full batch, one with odd lengths and one with no queries.
void expectAiwDropsTheDenseMaskUnderPadding(std::initializer_list<int64_t> headDims)
{
    for(const int64_t headDim : headDims)
    {
        for(const auto mask : {SdpaMask::NONE, SdpaMask::BOTTOM_RIGHT_CAUSAL})
        {
            SCOPED_TRACE("head_dim " + std::to_string(headDim));
            SdpaGraphSpec spec;
            spec.dataType = DataType::HALF;
            spec.batch = 3;
            spec.heads = 2;
            spec.kvHeads = 2;
            spec.headDim = headDim;
            spec.seqLenQ = 48;
            spec.seqLenKv = headDim;
            spec.mask = mask;
            spec.stats = SdpaStats::LSE;
            setDropout(spec, 0.25F, 0x0123456789ABCDEFULL, (uint64_t{1} << 32) - 7);
            setPadding(spec,
                       {48, 29, 0},
                       {static_cast<int32_t>(headDim), static_cast<int32_t>(headDim / 2 + 3), 7});
            spec.exposeDropoutMask = true;
            expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(
                spec, F16_TOLERANCE, RdnaFamily::AIW);
        }
    }
}

} // namespace

// Dropout under padding on the aiw objects: the mask at the launch's extents, which the
// native passes as max_seqlen_q/k, padded rows filled by the fill kernel.
TEST(TestGpuFlydslSdpaAiwDispatch, DropsTheDenseMaskUnderPadding)
{
    SKIP_IF_NO_DEVICES();
    // head_dim 256: Comprehensive/TestGpuFlydslSdpaAiwComprehensiveTier.
    expectAiwDropsTheDenseMaskUnderPadding({64, 128});
}

TEST_P(TestGpuFlydslSdpaAiwComprehensiveTier, DropsTheDenseMaskUnderPaddingAtHeadDim256)
{
    SKIP_IF_NO_DEVICES();
    expectAiwDropsTheDenseMaskUnderPadding({256});
}

TEST(TestGpuFlydslSdpaAiwDispatch, DropsUnderPaddingWithTheUndroppedLse)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.batch = 3;
    spec.headDim = 128;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 150;
    spec.seqLenKv = 130;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    setDropout(spec, 0.2F, 42U, 5U);
    setPadding(spec, {150, 0, 77}, {0, 130, 61});
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
    spec.mask = SdpaMask::NONE;
    spec.headDim = 64;
    spec.paddingMask = false;
    spec.dataType = DataType::HALF;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE, RdnaFamily::AIW);
}

// Packed (THD) sequences that drop, on aiw's dropout objects: AOTriton's own varlen counters
// (the sequence's index, positions within it, Max_seqlen_q/k the graph's extents).
TEST(TestGpuFlydslSdpaAiwDispatch, DropsPackedSequencesWithTheDenseMask)
{
    SKIP_IF_NO_DEVICES();
    expectPackedSequencesDropAsDense(RdnaFamily::AIW, PackedDropoutSelection::WITHOUT_ONE_SIGNED);
}

// The one-signed-values cases of packedDropoutSpecs() on the aiw dropout objects.
TEST_P(TestGpuFlydslSdpaAiwComprehensiveTier, DropsPackedSequencesOverOneSignedValues)
{
    SKIP_IF_NO_DEVICES();
    expectPackedSequencesDropAsDense(RdnaFamily::AIW, PackedDropoutSelection::ONLY_ONE_SIGNED);
}

TEST(TestGpuFlydslSdpaAiwDispatch, WritesTheCrossFamilyPaddedRngDump)
{
    SKIP_IF_NO_DEVICES();
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(
        crossFamilyPaddedDropoutSpec(), F16_TOLERANCE, RdnaFamily::AIW);
    // The seed and offset by value, top-left, a key count not a multiple of 8.
    auto spec = crossFamilyPaddedDropoutSpec();
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.seqLenKv = 53;
    setPadding(spec, {40, 1, 25}, {53, 9, 0});
    spec.passByValueTensors.insert(FLYDSL_SDPA_RDNA_DROPOUT_SEED_UID);
    spec.passByValueTensors.insert(FLYDSL_SDPA_RDNA_DROPOUT_OFFSET_UID);
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE, RdnaFamily::AIW);
}

TEST(TestGpuFlydslSdpaAiwDispatch, DropsThroughAMaskUnderPadding)
{
    SKIP_IF_NO_DEVICES();
    // Dropout with a mask under padding: a mask in f32 and in the query's dtype, a batch whose key length is not
    // a multiple of 8, with NaN in every mask element past each batch's keys (never read).
    SdpaGraphSpec spec;
    spec.dataType = DataType::HALF;
    spec.batch = 2;
    spec.heads = 2;
    spec.kvHeads = 2;
    spec.headDim = 64;
    spec.seqLenQ = 40;
    spec.seqLenKv = 64;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    spec.withBias = true;
    spec.biasNanPastKeys = true;
    spec.biasDims = {spec.batch, spec.heads, spec.seqLenQ, spec.seqLenKv};
    // The aiw objects read an f32 mask's rows 8 keys at a time from a 32-byte base.
    spec.alignment[FLYDSL_SDPA_RDNA_BIAS_UID] = 32;
    setDropout(spec, 0.2F, 7U, 3U);
    setPadding(spec, {40, 19}, {64, 35});
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE, RdnaFamily::AIW);
    spec.biasDataType = DataType::HALF;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE, RdnaFamily::AIW);
}

TEST(TestGpuFlydslSdpaAiwDispatch, ComputesTheUndroppedResultAtProbabilityZero)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.headDim = 128;
    spec.seqLenQ = 200;
    spec.seqLenKv = 200;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    setDropout(spec, 0.0F);
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
}

void testing::expectRdnaObjectMatchesReference(const SdpaGraphSpec& spec,
                                               RdnaObjectEngine engine,
                                               const KernelDefinition& kernel,
                                               bool captureReplay)
{
    auto family = RdnaFamily::PREFILL;
    if(engine == RdnaObjectEngine::AIW)
    {
        family = RdnaFamily::AIW;
    }
    else if(engine == RdnaObjectEngine::DECODE)
    {
        family = RdnaFamily::DECODE;
    }
    else if(engine == RdnaObjectEngine::GFX1250)
    {
        family = RdnaFamily::GFX1250;
    }
    else if(engine == RdnaObjectEngine::GFX1250_PREFILL)
    {
        family = RdnaFamily::GFX1250_PREFILL;
    }
    if(spec.dataType == DataType::HALF)
    {
        expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(
            spec, F16_TOLERANCE, family, &kernel, 1, captureReplay);
    }
    else if(spec.dataType == DataType::FLOAT)
    {
        expectSdpaMatchesReference<float>(spec, F32_TOLERANCE, family, &kernel, 1, captureReplay);
    }
    else
    {
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
            spec, BF16_TOLERANCE, family, &kernel, 1, captureReplay);
    }
}

// ---------------------------------------------------------------------------
// seq_len_kv alone over packed sequences (PyTorch's seqused_k without seq_len_q, SEM-028): the
// query lengths are the packed sequences' own. The graph matcher binds Q's table as the query
// lengths; the RDNA prefill kernel takes each sequence's query rows from Q's table under flags
// bit 4 (modification 37), so each sequence keeps its slot's rows; the aiw kernel reads Q
// compact and K's used lengths (AOTriton's seqused_k bits).
// ---------------------------------------------------------------------------

namespace
{

/// packedSpec() with seq_len_kv alone: used keys inside each key slot.
SdpaGraphSpec sequsedKOnlySpec()
{
    auto spec = packedSpec();
    spec.seqLensKv = {90, 64};
    return spec;
}

/// MirrorsSequsedKOnPackedKeySlots' problem without seq_len_q: the oracle's query lengths are
/// the packed ones, the graph names none.
SdpaGraphSpec sequsedKOnlyGpuSpec()
{
    SdpaGraphSpec spec;
    spec.batch = 4;
    spec.headDim = 64;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 64;
    spec.seqLenKv = 128;
    spec.stats = SdpaStats::LSE;
    setPacked(spec, {48, 1, 64, 17}, {128, 96, 64, 80});
    setPadding(spec, {48, 1, 64, 17}, {100, 33, 20, 0});
    spec.omitSeqLenQ = true;
    spec.slotTailNan = true;
    return spec;
}

} // namespace

TEST(TestFlydslSdpaSequsedKGraph, BindsTheQueryTableAsTheQueryLengths)
{
    for(const bool paddingMask : {false, true})
    {
        auto spec = sequsedKOnlySpec();
        spec.paddingMask = paddingMask;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        for(const auto* engine : {&FLYDSL_SDPA_RDNA, &FLYDSL_SDPA_AIW})
        {
            const auto bound = matchesGraph(*engine, fixture.context());
            ASSERT_TRUE(bound.has_value()) << engine->engineName << " " << paddingMask;
            EXPECT_EQ(boundInt(*bound, FLYDSL_SDPA_RDNA_SEQ_LEN_Q_TOKEN),
                      FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID);
            EXPECT_EQ(boundInt(*bound, FLYDSL_SDPA_RDNA_SEQ_LEN_KV_TOKEN),
                      FLYDSL_SDPA_RDNA_SEQ_LEN_KV_UID);
            EXPECT_EQ(boundInt(*bound, FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_TOKEN),
                      FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID);
            EXPECT_EQ(boundInt(*bound, FLYDSL_SDPA_RDNA_RAGGED_OFFSET_KV_TOKEN),
                      FLYDSL_SDPA_RDNA_RAGGED_OFFSET_KV_UID);
        }
    }
}

TEST(TestFlydslSdpaSequsedKKernelMatch, RunsOnTheRdnaPrefillAndAiwObjects)
{
    // The decode objects decline packed graphs; the aiw objects still decline both lengths
    // (the control: their fill kernel addresses padded rows by batch).
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(sequsedKOnlySpec()));
    for(const auto* engine : {&FLYDSL_SDPA_RDNA, &FLYDSL_SDPA_RDNA_DECODE, &FLYDSL_SDPA_AIW})
    {
        const auto bound = matchesGraph(*engine, fixture.context());
        ASSERT_TRUE(bound.has_value()) << engine->engineName;
        const auto kernel
            = engine == &FLYDSL_SDPA_AIW
                  ? makeAiwKernel("bf16", 64, 0)
                  : makeFlydslSdpaRdnaKernel("bf16",
                                             64,
                                             0,
                                             engine == &FLYDSL_SDPA_RDNA ? 64 : 16,
                                             32,
                                             1,
                                             0,
                                             std::nullopt,
                                             engine == &FLYDSL_SDPA_RDNA_DECODE ? 1 : 0);
        EXPECT_EQ(matchesKernel(*engine, fixture.context(), kernel, *bound),
                  engine != &FLYDSL_SDPA_RDNA_DECODE)
            << engine->engineName;
    }
    auto both = sequsedKOnlySpec();
    both.seqLensQ = {100, 37};
    EXPECT_TRUE(aiwMatches(both, makeAiwKernel("bf16", 64, 0)));
}

TEST(TestFlydslSdpaSequsedKGraph, DeclinesWhatItCannotDeriveOrRead)
{
    // Each case changes one field of the accepted graph.
    ASSERT_TRUE(matchesGraph(FLYDSL_SDPA_RDNA,
                             GraphFixture(buildFlydslSdpaRdnaGraph(sequsedKOnlySpec())).context())
                    .has_value());
    std::vector<std::pair<std::string, std::function<void(SdpaGraphSpec&)>>> cases;
    // The key lengths must be ones the kernels read.
    cases.emplace_back("Int64KeyLengths",
                       [](SdpaGraphSpec& s) { s.seqLenDataType = DataType::INT64; });
    cases.emplace_back("VirtualKeyLengths", [](SdpaGraphSpec& s) {
        s.virtualTensors.insert(FLYDSL_SDPA_RDNA_SEQ_LEN_KV_UID);
    });
    cases.emplace_back("KeyLengthsOfAnotherBatch",
                       [](SdpaGraphSpec& s) { s.seqLenDims = {s.batch + 1, 1, 1, 1}; });
    // A dense K/V beside the ragged Q: the slot of no table to clamp to (the references serve
    // it through the dense rewrite; the kernels need every operand packed).
    cases.emplace_back("DenseKeyAndValue", [](SdpaGraphSpec& s) {
        s.unpackedTensors.insert(FLYDSL_SDPA_RDNA_K_UID);
        s.unpackedTensors.insert(FLYDSL_SDPA_RDNA_V_UID);
    });
    // seq_len_q alone: the key lengths are not derived.
    cases.emplace_back("QueryLengthsAlone", [](SdpaGraphSpec& s) {
        s.seqLensKv.clear();
        s.seqLensQ = {100, 37};
    });
    for(const auto& [name, edit] : cases)
    {
        auto spec = sequsedKOnlySpec();
        edit(spec);
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        for(const auto* engine : {&FLYDSL_SDPA_RDNA, &FLYDSL_SDPA_AIW})
        {
            EXPECT_FALSE(matchesGraph(*engine, fixture.context()).has_value())
                << name << " " << engine->engineName;
        }
    }
}

TEST(TestFlydslSdpaSequsedKGraph, ReadsTheQueryLengthsOneEntryIntoTheTable)
{
    namespace sdpa = hip_kernel_provider::kernel_ingestor_engine::flydsl_sdpa;
    std::array<int32_t, 4> table{0, 5, 5, 12};
    void* base = table.data();
    // Bound to the table: entry b + 1, a readable address (the kernels take the query counts
    // from the table itself under their query-from-table flag).
    EXPECT_EQ(sdpa::queryLengthsArgument(base, 7, 7), static_cast<void*>(table.data() + 1));
    // A seq_len_q tensor of its own, or none, is read as it is.
    EXPECT_EQ(sdpa::queryLengthsArgument(base, 6, 7), base);
    EXPECT_EQ(sdpa::queryLengthsArgument(nullptr, sdpa::NO_SEQ_LEN, sdpa::NO_SEQ_LEN), nullptr);
    EXPECT_FALSE(sdpa::queryLengthsFromOffsets(sdpa::NO_SEQ_LEN, sdpa::NO_SEQ_LEN));
    EXPECT_TRUE(sdpa::queryLengthsFromOffsets(7, 7));
}

// On device: the oracle's query lengths are the packed ones; keys past seq_len_kv hold NaN.
// Checked against the per-sequence oracle and hipDNN's CPU reference (the dense rewrite, which
// derives seq_len_q from Q's offsets).
TEST(TestGpuFlydslSdpaRdnaDispatch, MirrorsSequsedKWithoutSeqLenQ)
{
    SKIP_IF_NO_DEVICES();
    auto spec = sequsedKOnlyGpuSpec();
    for(const auto mask :
        {SdpaMask::NONE, SdpaMask::TOP_LEFT_CAUSAL, SdpaMask::BOTTOM_RIGHT_CAUSAL})
    {
        SCOPED_TRACE(static_cast<int>(mask));
        spec.mask = mask;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
            spec, BF16_TOLERANCE, RdnaFamily::PREFILL);
    }
    spec.dataType = DataType::HALF;
    spec.stats = SdpaStats::NONE;
    spec.paddingMask = false;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(
        spec, F16_TOLERANCE, RdnaFamily::PREFILL);
}

TEST(TestGpuFlydslSdpaAiwDispatch, MirrorsSequsedKWithoutSeqLenQ)
{
    SKIP_IF_NO_DEVICES();
    auto spec = sequsedKOnlyGpuSpec();
    for(const auto mask :
        {SdpaMask::NONE, SdpaMask::TOP_LEFT_CAUSAL, SdpaMask::BOTTOM_RIGHT_CAUSAL})
    {
        SCOPED_TRACE(static_cast<int>(mask));
        spec.mask = mask;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
            spec, BF16_TOLERANCE, RdnaFamily::AIW);
    }
    spec.dataType = DataType::HALF;
    spec.stats = SdpaStats::NONE;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE, RdnaFamily::AIW);
}

// The launch's flags: bit 4 (the query counts from Q's table, modification 37) exactly for
// seq_len_kv alone over packed sequences, beside bits 1 (lengths) and 3 (packed).
TEST(TestFlydslSdpaSequsedKGraph, SetsTheQueryFromTableFlagForSeqLenKvAlone)
{
    namespace rdna = hip_kernel_provider::kernel_ingestor_engine::flydsl_sdpa_rdna;
    const auto flagsOf = [](const SdpaGraphSpec& spec) {
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto bound = matchesGraph(FLYDSL_SDPA_RDNA, fixture.context());
        EXPECT_TRUE(bound.has_value());
        return bound.has_value() ? rdna::rdnaLaunchFlags(rdna::flydslSdpaRdnaBinding(*bound)) : 0;
    };
    const int32_t seqUsedK = flagsOf(sequsedKOnlySpec());
    EXPECT_EQ(seqUsedK & (2 | 8 | 16), 2 | 8 | 16);
    auto bothLengths = sequsedKOnlySpec();
    bothLengths.omitSeqLenQ = false;
    bothLengths.seqLensQ = bothLengths.packedSeqLensQ;
    EXPECT_EQ(flagsOf(bothLengths) & (2 | 8 | 16), 2 | 8);
    auto compact = sequsedKOnlySpec();
    compact.seqLensQ.clear();
    compact.seqLensKv.clear();
    compact.omitSeqLenQ = false;
    EXPECT_EQ(flagsOf(compact) & (2 | 8 | 16), 8);
}

namespace
{

/// Packed sequences at origins in any order (cuDNN's per-batch origins, RFC 0014): Q's and K's
/// tables list each sequence's first token out of order, with gaps between the regions, and
/// end in 0, which bounds no sequence; each sequence is its length's tokens from its entry.
SdpaGraphSpec originsInAnyOrderGpuSpec()
{
    SdpaGraphSpec spec;
    spec.batch = 4;
    spec.headDim = 64;
    spec.heads = 4;
    spec.kvHeads = 2;
    spec.seqLenQ = 160;
    spec.seqLenKv = 160;
    spec.stats = SdpaStats::LSE;
    setPacked(spec, {150, 64, 8, 90}, {160, 100, 40, 33});
    setPadding(spec, {150, 50, 0, 77}, {100, 3, 40, 33});
    // Q regions [400, 550), [10, 74), [600, 608), [100, 190); K [300, 460), [0, 100),
    // [520, 560), [120, 153).
    spec.packedOriginsQ = {400, 10, 600, 100};
    spec.packedOriginsKv = {300, 0, 520, 120};
    return spec;
}

/// sequsedKOnlyGpuSpec() with K's sequences at origins in any order (K regions [200, 328),
/// [0, 96), [400, 464), [100, 180)); Q's table stays end to end, its counts the query rows.
SdpaGraphSpec sequsedKAtKeyOriginsGpuSpec()
{
    auto spec = sequsedKOnlyGpuSpec();
    spec.packedOriginsKv = {200, 0, 400, 100};
    return spec;
}

} // namespace

// On device (modification 37): no token outside a sequence is read or written (the harness
// checks every other token of packed O and LSE keeps its fill).
TEST(TestGpuFlydslSdpaRdnaDispatch, PacksSequencesAtOriginsInAnyOrder)
{
    SKIP_IF_NO_DEVICES();
    auto spec = originsInAnyOrderGpuSpec();
    for(const auto mask : {SdpaMask::NONE, SdpaMask::BOTTOM_RIGHT_CAUSAL})
    {
        SCOPED_TRACE(static_cast<int>(mask));
        spec.mask = mask;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
            spec, BF16_TOLERANCE, RdnaFamily::PREFILL);
    }
    spec.dataType = DataType::HALF;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.paddingMask = false;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(
        spec, F16_TOLERANCE, RdnaFamily::PREFILL);
    spec.dataType = DataType::FLOAT;
    spec.stats = SdpaStats::NONE;
    expectSdpaMatchesReference<float>(spec, F32_TOLERANCE, RdnaFamily::PREFILL);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, MirrorsSequsedKAtKeyOriginsInAnyOrder)
{
    SKIP_IF_NO_DEVICES();
    auto spec = sequsedKAtKeyOriginsGpuSpec();
    for(const auto mask : {SdpaMask::NONE, SdpaMask::BOTTOM_RIGHT_CAUSAL})
    {
        SCOPED_TRACE(static_cast<int>(mask));
        spec.mask = mask;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
            spec, BF16_TOLERANCE, RdnaFamily::PREFILL);
    }
}

// The aiw kernel reads K at each sequence's origin for its used length (AOTriton's seqused_k
// bits: POSITION ARRAY, LENGTH INDIVIDUAL), so the same form runs there unchanged.
TEST(TestGpuFlydslSdpaAiwDispatch, MirrorsSequsedKAtKeyOriginsInAnyOrder)
{
    SKIP_IF_NO_DEVICES();
    auto spec = sequsedKAtKeyOriginsGpuSpec();
    for(const auto mask : {SdpaMask::NONE, SdpaMask::BOTTOM_RIGHT_CAUSAL})
    {
        SCOPED_TRACE(static_cast<int>(mask));
        spec.mask = mask;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
            spec, BF16_TOLERANCE, RdnaFamily::AIW);
    }
}

// The same forms at head dim 53, over the head-dim padding copies (FlydslSdpaHeadPad.hpp): each
// copy reads and writes a sequence's own length from its table entry, so with the origins out
// of order every sequence is copied in and its O copied back, and no token between them is
// written.
TEST(TestGpuFlydslSdpaRdnaDispatch, PacksSequencesAtOriginsInAnyOrderAtAHeadDimOffEight)
{
    SKIP_IF_NO_DEVICES();
    auto spec = originsInAnyOrderGpuSpec();
    spec.headDim = 53;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::PREFILL);
}

TEST(TestGpuFlydslSdpaRdnaDispatch, MirrorsSequsedKAtKeyOriginsInAnyOrderAtAHeadDimOffEight)
{
    SKIP_IF_NO_DEVICES();
    auto spec = sequsedKAtKeyOriginsGpuSpec();
    spec.headDim = 53;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::PREFILL);
}

TEST(TestGpuFlydslSdpaAiwDispatch, MirrorsSequsedKAtKeyOriginsInAnyOrderAtAHeadDimOffEight)
{
    SKIP_IF_NO_DEVICES();
    auto spec = sequsedKAtKeyOriginsGpuSpec();
    spec.headDim = 53;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
}

namespace
{

/// Packed sequences whose last is empty on the query side, the key side or both
/// (cu_seqlens [0, 5, 9, 9], vLLM's padded batch): its table entry is the tensor's end. Every
/// operand exactly as long as its regions, in a buffer whose next page is unmapped
/// (exactPackedBuffers), so a load at that entry faults.
std::vector<SdpaGraphSpec> trailingEmptySequenceSpecs(int64_t headDim)
{
    std::vector<SdpaGraphSpec> specs;
    for(const auto& [lensQ, lensKv] :
        {std::pair<std::vector<int32_t>, std::vector<int32_t>>{{5, 4, 0}, {7, 3, 0}},
         {{5, 4, 3}, {7, 3, 0}},
         {{5, 4, 0}, {7, 3, 2}}})
    {
        SdpaGraphSpec spec;
        spec.batch = 3;
        spec.headDim = headDim;
        spec.heads = 4;
        spec.kvHeads = 2;
        spec.seqLenQ = 8;
        spec.seqLenKv = 8;
        spec.stats = SdpaStats::LSE;
        setPacked(spec, lensQ, lensKv);
        spec.exactPackedBuffers = true;
        specs.push_back(spec);
    }
    return specs;
}

} // namespace

// Modification 38: an empty packed sequence reads at token 0, not at its table entry.
TEST(TestGpuFlydslSdpaRdnaDispatch, ReadsNothingPastExactBuffersForATrailingEmptySequence)
{
    SKIP_IF_NO_DEVICES();
    if(!endGuardedAllocationsAreGuarded())
    {
        GTEST_SKIP() << "no unmapped page past the buffers (no device virtual memory management)";
    }
    for(const int64_t headDim : {int64_t{64}, int64_t{128}})
    {
        for(auto spec : trailingEmptySequenceSpecs(headDim))
        {
            SCOPED_TRACE("head_dim " + std::to_string(headDim) + " lengths "
                         + std::to_string(spec.packedSeqLensQ.back()) + "/"
                         + std::to_string(spec.packedSeqLensKv.back()));
            expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
                spec, BF16_TOLERANCE, RdnaFamily::PREFILL);
            spec.dataType = DataType::HALF;
            spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
            expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(
                spec, F16_TOLERANCE, RdnaFamily::PREFILL);
        }
    }
    // Dropping, on the gfx11 16-bit dropout objects: those at head dims up to 96 issue their Q
    // loads before the empty KV loop's branch, so an empty sequence's row is loaded (gfx12 drops
    // 16-bit graphs on the aiw objects).
    if(packedArchDeviceProperties().gcnArchName.rfind("gfx11", 0) != 0)
    {
        return;
    }
    for(auto spec : trailingEmptySequenceSpecs(64))
    {
        SCOPED_TRACE("dropout, lengths " + std::to_string(spec.packedSeqLensQ.back()) + "/"
                     + std::to_string(spec.packedSeqLensKv.back()));
        setDropout(spec, 0.2F);
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
            spec, BF16_TOLERANCE, RdnaFamily::PREFILL);
        spec.dataType = DataType::HALF;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(
            spec, F16_TOLERANCE, RdnaFamily::PREFILL);
    }
}

// AOTriton's decode_addressing moves an empty sequence to token 0 on the aiw kernel.
TEST(TestGpuFlydslSdpaAiwDispatch, ReadsNothingPastExactBuffersForATrailingEmptySequence)
{
    SKIP_IF_NO_DEVICES();
    if(!endGuardedAllocationsAreGuarded())
    {
        GTEST_SKIP() << "no unmapped page past the buffers (no device virtual memory management)";
    }
    for(const auto& spec : trailingEmptySequenceSpecs(64))
    {
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
            spec, BF16_TOLERANCE, RdnaFamily::AIW);
    }
}

// The aiw padded-96 dropout objects read Q/K's and V's widths as two runtime arguments, so they
// drop on a Q/K and V head-dim pair that fit their tile (any multiples of 8 up to 96), as the
// padded objects without dropout do: the dump against the oracle, O against the reference.
TEST(TestGpuFlydslSdpaAiwDispatch, DropsWithQueryKeyAndValueHeadDimsThatDiffer)
{
    SKIP_IF_NO_DEVICES();
    for(const auto& [qk, v] : {std::pair<int64_t, int64_t>{64, 32},
                               std::pair<int64_t, int64_t>{96, 64},
                               std::pair<int64_t, int64_t>{32, 96}})
    {
        SCOPED_TRACE(std::to_string(qk) + "/" + std::to_string(v));
        SdpaGraphSpec spec;
        spec.dataType = DataType::HALF;
        spec.batch = 2;
        spec.heads = 4;
        spec.kvHeads = 2;
        spec.headDim = qk;
        spec.valueHeadDim = v;
        spec.seqLenQ = 40;
        spec.seqLenKv = 72;
        spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
        spec.stats = SdpaStats::LSE;
        setDropoutWithRngDump(spec, 0.25F, 0x0123456789ABCDEFULL, 9U);
        expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(
            spec, F16_TOLERANCE, RdnaFamily::AIW);
    }
}

// Dropout at AOTriton's widths past the exact ones: the gfx11 generic tiers' dropout builds (up to
// 64, 96, 160 and 256) and the aiw padded 160 and 224 tiers' (gfx12).

TEST(TestFlydslSdpaDropoutWidthsKernelMatch, RunsAGenericWidthOnTheGenericDropoutBuild)
{
    // A generic RDNA prefill object (head_dim 0, runtime width up to its max) with has_dropout
    // serves a dropping graph at a width inside it; its plain twin does not.
    auto spec = droppingSpec();
    spec.headDim = 80;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    const auto bound = matchesGraph(FLYDSL_SDPA_RDNA, fixture.context());
    ASSERT_TRUE(bound.has_value());
    auto generic = makeFlydslSdpaRdnaKernel("bf16", 0, 0, 128, 32, 1, 0, int64_t{96});
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA, fixture.context(), generic, *bound))
        << "the plain tier";
    generic.metadata["has_dropout"] = int64_t{1};
    EXPECT_TRUE(matchesKernel(FLYDSL_SDPA_RDNA, fixture.context(), generic, *bound));
    auto narrow = generic;
    narrow.metadata[FLYDSL_SDPA_RDNA_HEAD_DIM_MAX_FIELD] = int64_t{64};
    EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_RDNA, fixture.context(), narrow, *bound))
        << "a tier narrower than the width";
}

namespace
{

/// A dropping graph at @p headDim with the keep mask written to the RNG dump: f16, GQA, the LSE.
SdpaGraphSpec droppingWidthSpec(int64_t headDim, SdpaMask mask)
{
    SdpaGraphSpec spec;
    spec.dataType = DataType::HALF;
    spec.batch = 2;
    spec.heads = 4;
    spec.kvHeads = 2;
    spec.headDim = headDim;
    spec.seqLenQ = 48;
    spec.seqLenKv = 80;
    spec.mask = mask;
    spec.stats = SdpaStats::LSE;
    setDropoutWithRngDump(spec, 0.25F, 0x0123456789ABCDEFULL, 21U);
    return spec;
}

/// gfx11: the keep mask bit for bit and O against the reference at @p headDim on the generic
/// dropout builds, both causal variants, without a bias and with one in either dtype.
void expectDropsAtAGenericTierWidth(int64_t headDim)
{
    for(const auto mask : {SdpaMask::NONE, SdpaMask::BOTTOM_RIGHT_CAUSAL})
    {
        SCOPED_TRACE("head_dim " + std::to_string(headDim)
                     + (mask == SdpaMask::NONE ? "" : ", causal"));
        const auto spec = droppingWidthSpec(headDim, mask);
        expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
        for(const auto biasType : {DataType::FLOAT, DataType::HALF})
        {
            auto biased = spec;
            biased.withBias = true;
            biased.biasDataType = biasType;
            biased.biasDims = {spec.batch, spec.heads, spec.seqLenQ, spec.seqLenKv};
            expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(biased, F16_TOLERANCE);
        }
    }
}

} // namespace

// gfx11: widths only the generic dropout builds serve. Comprehensive tier; pre-merge,
// DropsThroughABias and DropsAtHeadDimsOffEight drop on the gfx11 dropout builds, and
// TestGpuFlydslSdpaObjects launches the dropout objects.
TEST_P(TestGpuFlydslSdpaRdnaComprehensiveTier, DropsAtTheGenericTiersWidths)
{
    SKIP_IF_NO_DEVICES();
    if(packedArchDeviceProperties().gcnArchName.rfind("gfx11", 0) != 0)
    {
        GTEST_SKIP() << "the RDNA 16-bit dropout objects ship for gfx11 only";
    }
    for(const int64_t headDim : {48, 80, 160, 192, 224})
    {
        expectDropsAtAGenericTierWidth(headDim);
    }
}

namespace
{

/// The aiw padded tiers' dropout builds at @p slice's widths: head_dim 136-224 without a mask
/// and with one in either dtype (an f32 mask's rows 32-byte aligned, as aiw reads them).
/// STANDARD is head_dim 192 under a bottom-right mask, REMAINDER the other widths and mask.
enum class PaddedTierSlice
{
    STANDARD,
    REMAINDER,
};

void expectDropsAtThePaddedTiersWidths(PaddedTierSlice slice)
{
    for(const int64_t headDim : {136, 160, 192, 224})
    {
        for(const auto mask : {SdpaMask::NONE, SdpaMask::BOTTOM_RIGHT_CAUSAL})
        {
            const bool standard = headDim == 192 && mask == SdpaMask::BOTTOM_RIGHT_CAUSAL;
            if(standard != (slice == PaddedTierSlice::STANDARD))
            {
                continue;
            }
            SCOPED_TRACE("head_dim " + std::to_string(headDim)
                         + (mask == SdpaMask::NONE ? "" : ", causal"));
            const auto spec = droppingWidthSpec(headDim, mask);
            expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(
                spec, F16_TOLERANCE, RdnaFamily::AIW);
            for(const auto biasType : {DataType::FLOAT, DataType::HALF})
            {
                auto biased = spec;
                biased.withBias = true;
                biased.biasDataType = biasType;
                biased.biasDims = {spec.batch, spec.heads, spec.seqLenQ, spec.seqLenKv};
                biased.alignment[FLYDSL_SDPA_RDNA_BIAS_UID] = 32;
                expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(
                    biased, F16_TOLERANCE, RdnaFamily::AIW);
            }
        }
    }
}

} // namespace

// gfx12: the aiw padded 160 and 224 tiers' dropout builds at 136-224 (160, 192, 224); the
// standard tier runs head_dim 192 under a bottom-right mask, and MLA 192/128. The other widths:
// Comprehensive/TestGpuFlydslSdpaAiwComprehensiveTier.
TEST(TestGpuFlydslSdpaAiwDispatch, DropsAtThePaddedTiersWidths)
{
    SKIP_IF_NO_DEVICES();
    expectDropsAtThePaddedTiersWidths(PaddedTierSlice::STANDARD);
    // MLA 192/128 on the padded 224 tier: V's width apart from Q/K's.
    auto mla = droppingWidthSpec(192, SdpaMask::BOTTOM_RIGHT_CAUSAL);
    mla.valueHeadDim = 128;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(mla, F16_TOLERANCE, RdnaFamily::AIW);
}

TEST_P(TestGpuFlydslSdpaAiwComprehensiveTier, DropsAtTheOtherPaddedTierWidths)
{
    SKIP_IF_NO_DEVICES();
    expectDropsAtThePaddedTiersWidths(PaddedTierSlice::REMAINDER);
}

// ---------------------------------------------------------------------------
// Exact f32 (prefill kernel modification 34): the f32 objects against the double reference at
// F32_TOLERANCE, on full-mantissa operands no 16-bit path holds (gfx11-generic and
// gfx12-generic).
// ---------------------------------------------------------------------------

namespace
{

SdpaGraphSpec rdnaF32Spec(int64_t headDim, SdpaMask mask)
{
    SdpaGraphSpec spec;
    spec.dataType = DataType::FLOAT;
    spec.batch = 1;
    spec.heads = 2;
    spec.kvHeads = 1;
    spec.seqLenQ = 77;
    spec.seqLenKv = 93;
    spec.headDim = headDim;
    spec.mask = mask;
    spec.stats = SdpaStats::LSE;
    spec.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(headDim)));
    return spec;
}

} // namespace

// Each generic tier (64, 128, 256) at its bound and at widths inside it, causal or not.
TEST(TestGpuFlydslSdpaRdnaDispatch, ComputesF32ExactlyOnEveryTier)
{
    SKIP_IF_NO_DEVICES();
    const std::vector<std::pair<int64_t, SdpaMask>> cases{
        {16, SdpaMask::BOTTOM_RIGHT_CAUSAL},
        {40, SdpaMask::NONE},
        {64, SdpaMask::TOP_LEFT_CAUSAL},
        {72, SdpaMask::BOTTOM_RIGHT_CAUSAL},
        {128, SdpaMask::NONE},
        {136, SdpaMask::TOP_LEFT_CAUSAL},
        {256, SdpaMask::NONE},
        {256, SdpaMask::BOTTOM_RIGHT_CAUSAL},
    };
    for(const auto& [headDim, mask] : cases)
    {
        SCOPED_TRACE("head_dim " + std::to_string(headDim)
                     + (mask == SdpaMask::NONE ? "" : ", causal"));
        expectSdpaMatchesReference<float>(rdnaF32Spec(headDim, mask), F32_TOLERANCE);
    }
}

// A bias (per batch and head), dropout, both, and the zero bias a zero or negative scale runs
// on, each also against hipDNN's CPU reference where it runs one.
TEST_P(TestGpuFlydslSdpaRdnaComprehensiveTier, ComputesF32WithABiasDropoutAndAZeroScale)
{
    SKIP_IF_NO_DEVICES();
    for(const int64_t headDim : {96, 200})
    {
        SCOPED_TRACE("head_dim " + std::to_string(headDim));
        auto biased = rdnaF32Spec(headDim, SdpaMask::BOTTOM_RIGHT_CAUSAL);
        biased.withBias = true;
        biased.biasDims = {biased.batch, biased.heads, biased.seqLenQ, biased.seqLenKv};
        biased.crossCheckWithCpuReference = true;
        expectSdpaMatchesReference<float>(biased, F32_TOLERANCE);

        auto dropping = rdnaF32Spec(headDim, SdpaMask::NONE);
        setDropout(dropping, 0.2F);
        expectSdpaMatchesReference<float>(dropping, F32_TOLERANCE);

        auto both = biased;
        both.crossCheckWithCpuReference = false;
        setDropout(both, 0.2F);
        expectSdpaMatchesReference<float>(both, F32_TOLERANCE);

        for(const float scale : {0.0F, -0.125F})
        {
            SCOPED_TRACE(scale);
            auto scaled = rdnaF32Spec(headDim, SdpaMask::NONE);
            scaled.scale = scale;
            expectSdpaMatchesReference<float>(scaled, F32_TOLERANCE);
        }
    }
}

// Per-batch lengths (padding) and packed sequences, which every prefill object reads.
TEST(TestGpuFlydslSdpaRdnaDispatch, ComputesF32PaddedAndPackedSequences)
{
    SKIP_IF_NO_DEVICES();
    auto padded = paddedSpec();
    padded.dataType = DataType::FLOAT;
    padded.stats = SdpaStats::LSE;
    expectSdpaMatchesReference<float>(padded, F32_TOLERANCE);
    auto packed = packedSpec();
    packed.dataType = DataType::FLOAT;
    packed.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    expectSdpaMatchesReference<float>(packed, F32_TOLERANCE);
}

// ---------------------------------------------------------------------------
// Head dims off 8 (FlydslSdpaHeadPad.hpp): AOTriton's prime head dims, allocated at their own
// width so the row pitch is odd too, run on the multiple-of-8 objects over padded copies.
// ---------------------------------------------------------------------------

namespace
{

/// AOTriton's prime head dims the suite runs (tests/test_forward.py), one per generic tier.
constexpr std::array<int64_t, 5> ODD_HEAD_DIMS{7, 23, 53, 113, 241};

/// A compact graph at @p headDim: every row pitch the head dim itself (odd), GQA, the LSE.
SdpaGraphSpec oddHeadDimSpec(int64_t headDim, DataType dataType, SdpaMask mask)
{
    SdpaGraphSpec spec;
    spec.dataType = dataType;
    spec.batch = 2;
    spec.heads = 2;
    spec.kvHeads = 1;
    spec.seqLenQ = 37;
    spec.seqLenKv = 61;
    spec.headDim = headDim;
    spec.mask = mask;
    spec.stats = SdpaStats::LSE;
    spec.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(headDim)));
    return spec;
}

bool deviceIsGfx11()
{
    return packedArchDeviceProperties().gcnArchName.rfind("gfx11", 0) == 0;
}

} // namespace

// Without a mask and with each causal corner, a bias in the query's dtype, a zero scale (the
// zero bias), and hipDNN's CPU reference beside the harness's on the plain case.
TEST_P(TestGpuFlydslSdpaRdnaComprehensiveTier, ServesHeadDimsOffEightOnPaddedCopies)
{
    SKIP_IF_NO_DEVICES();
    for(const int64_t headDim : ODD_HEAD_DIMS)
    {
        SCOPED_TRACE("head_dim " + std::to_string(headDim));
        auto plain = oddHeadDimSpec(headDim, DataType::BFLOAT16, SdpaMask::NONE);
        plain.crossCheckWithCpuReference = true;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(plain, BF16_TOLERANCE);
        expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(
            oddHeadDimSpec(headDim, DataType::HALF, SdpaMask::TOP_LEFT_CAUSAL), F16_TOLERANCE);
        auto biased = oddHeadDimSpec(headDim, DataType::HALF, SdpaMask::BOTTOM_RIGHT_CAUSAL);
        biased.withBias = true;
        biased.biasDataType = DataType::HALF;
        biased.biasDims = {biased.batch, biased.heads, biased.seqLenQ, biased.seqLenKv};
        expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(biased, F16_TOLERANCE);
        auto zeroScale = oddHeadDimSpec(headDim, DataType::BFLOAT16, SdpaMask::NONE);
        zeroScale.scale = 0.0F;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(zeroScale, BF16_TOLERANCE);
    }
}

// Exact f32 at the odd widths, with an f32 bias and with dropout.
TEST(TestGpuFlydslSdpaRdnaDispatch, ComputesF32AtHeadDimsOffEight)
{
    SKIP_IF_NO_DEVICES();
    for(const int64_t headDim : ODD_HEAD_DIMS)
    {
        SCOPED_TRACE("head_dim " + std::to_string(headDim));
        expectSdpaMatchesReference<float>(
            oddHeadDimSpec(headDim, DataType::FLOAT, SdpaMask::TOP_LEFT_CAUSAL), F32_TOLERANCE);
        auto biased = oddHeadDimSpec(headDim, DataType::FLOAT, SdpaMask::NONE);
        biased.withBias = true;
        biased.biasDims = {biased.batch, biased.heads, biased.seqLenQ, biased.seqLenKv};
        setDropoutWithRngDump(biased, 0.25F, 0x0123456789ABCDEFULL, 21U);
        expectSdpaMatchesReference<float>(biased, F32_TOLERANCE);
    }
}

// gfx11: dropout at the odd widths, the keep mask bit for bit through the RNG dump, without a
// bias and with one in the query's dtype (on gfx12 the aiw objects drop:
// TestGpuFlydslSdpaAiwDispatch.DropsAtHeadDimsOffEight).
TEST_P(TestGpuFlydslSdpaRdnaComprehensiveTier, DropsAtHeadDimsOffEight)
{
    SKIP_IF_NO_DEVICES();
    if(!deviceIsGfx11())
    {
        GTEST_SKIP() << "the RDNA 16-bit dropout objects ship for gfx11 only";
    }
    for(const int64_t headDim : ODD_HEAD_DIMS)
    {
        SCOPED_TRACE("head_dim " + std::to_string(headDim));
        auto spec = oddHeadDimSpec(headDim, DataType::HALF, SdpaMask::BOTTOM_RIGHT_CAUSAL);
        setDropoutWithRngDump(spec, 0.25F, 0x0123456789ABCDEFULL, 21U);
        expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
        auto biased = spec;
        biased.mask = SdpaMask::NONE;
        biased.withBias = true;
        biased.biasDataType = DataType::HALF;
        biased.biasDims = {spec.batch, spec.heads, spec.seqLenQ, spec.seqLenKv};
        expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(biased, F16_TOLERANCE);
    }
}

TEST_P(TestGpuFlydslSdpaAiwComprehensiveTier, DropsAtHeadDimsOffEight)
{
    SKIP_IF_NO_DEVICES();
    for(const int64_t headDim : ODD_HEAD_DIMS)
    {
        SCOPED_TRACE("head_dim " + std::to_string(headDim));
        auto spec = oddHeadDimSpec(headDim, DataType::HALF, SdpaMask::BOTTOM_RIGHT_CAUSAL);
        setDropoutWithRngDump(spec, 0.25F, 0x0123456789ABCDEFULL, 21U);
        expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(
            spec, F16_TOLERANCE, RdnaFamily::AIW);
        // AOTriton's bias: its rows at a pitch of ceil8(Skv), as aiw reads a mask.
        const int64_t pitch = (spec.seqLenKv + 7) / 8 * 8;
        auto biased = spec;
        biased.mask = SdpaMask::NONE;
        biased.withBias = true;
        biased.biasDataType = DataType::HALF;
        biased.biasDims = {spec.batch, spec.heads, spec.seqLenQ, spec.seqLenKv};
        biased.biasStrides = {spec.heads * spec.seqLenQ * pitch, spec.seqLenQ * pitch, pitch, 1};
        expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(
            biased, F16_TOLERANCE, RdnaFamily::AIW);
    }
}

// Per-batch lengths (padding) and packed sequences, whose copies go through the token tables.
TEST(TestGpuFlydslSdpaRdnaDispatch, ServesHeadDimsOffEightPaddedAndPacked)
{
    SKIP_IF_NO_DEVICES();
    for(const int64_t headDim : {int64_t{23}, int64_t{241}})
    {
        SCOPED_TRACE("head_dim " + std::to_string(headDim));
        auto padded = oddHeadDimSpec(headDim, DataType::BFLOAT16, SdpaMask::BOTTOM_RIGHT_CAUSAL);
        setPadding(padded, {37, 11}, {61, 29});
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(padded, BF16_TOLERANCE);
        auto packed = oddHeadDimSpec(headDim, DataType::BFLOAT16, SdpaMask::BOTTOM_RIGHT_CAUSAL);
        setPacked(packed, {37, 11}, {61, 29});
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(packed, BF16_TOLERANCE);
    }
}

// A V head dim off 8 beside a Q/K one that is not: V and O padded to the pair tier's width.
TEST(TestGpuFlydslSdpaRdnaDispatch, ServesAValueHeadDimOffEight)
{
    SKIP_IF_NO_DEVICES();
    auto spec = oddHeadDimSpec(64, DataType::BFLOAT16, SdpaMask::TOP_LEFT_CAUSAL);
    spec.valueHeadDim = 37;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(spec, BF16_TOLERANCE);
}

// Rows with a gap past the head dim, NaN in Q's, K's and V's gaps: the copies read only the
// head dims, and O's gaps stay unwritten.
TEST(TestGpuFlydslSdpaRdnaDispatch, PaddedCopiesReadAndWriteOnlyTheHeadDims)
{
    SKIP_IF_NO_DEVICES();
    for(const int64_t headDim : {int64_t{7}, int64_t{113}})
    {
        SCOPED_TRACE("head_dim " + std::to_string(headDim));
        auto spec = oddHeadDimSpec(headDim, DataType::HALF, SdpaMask::NONE);
        spec.batch = 1;
        spec.querySequenceStride = spec.heads * headDim + 3;
        spec.keySequenceStride = spec.kvHeads * headDim + 3;
        spec.valueSequenceStride = spec.kvHeads * headDim + 5;
        spec.outputSequenceStride = spec.heads * headDim + 3;
        spec.nanGaps = true;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::half>(spec, F16_TOLERANCE);
    }
}

// The 3317 graph over the head-dim padding copies: the workspace holds each sequence at
// b * S, not at its origin, so origins past B * S neither write out of the workspace nor read
// the wrong tokens. Controls: compact origins at the same head dim, and head dim 8, which runs
// on the attention object without copies, at the same gapped origins.
TEST(TestGpuFlydslSdpaRdnaDispatch, PacksGappedOriginsPastTheTokenCountAtAHeadDimOffEight)
{
    SKIP_IF_NO_DEVICES();
    struct Case
    {
        const char* name;
        int64_t headDim;
        std::vector<int32_t> origins;
    };
    for(const auto& [name, headDim, origins] : {Case{"gapped origins, head dim 7", 7, {16, 0}},
                                                Case{"compact origins, head dim 7", 7, {}},
                                                Case{"gapped origins, head dim 8", 8, {16, 0}}})
    {
        SCOPED_TRACE(name);
        auto spec = sdpaGappedOriginsSpec(headDim, origins);
        for(const auto mask : {SdpaMask::NONE, SdpaMask::BOTTOM_RIGHT_CAUSAL})
        {
            SCOPED_TRACE(static_cast<int>(mask));
            spec.mask = mask;
            expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
                spec, BF16_TOLERANCE, RdnaFamily::PREFILL);
        }
    }
}

// seq_len_kv alone (seqused_k): only K and V are rebased, Q and O keep their own table, copied
// as its differences say. K's sequences end at token 18 past B * S = 4.
TEST(TestGpuFlydslSdpaRdnaDispatch, PacksGappedKeyOriginsPastTheTokenCountAtAHeadDimOffEight)
{
    SKIP_IF_NO_DEVICES();
    auto spec = sdpaGappedOriginsSpec(7, {});
    spec.omitSeqLenQ = true;
    spec.packedOriginsKv = {16, 0};
    for(const auto mask : {SdpaMask::NONE, SdpaMask::BOTTOM_RIGHT_CAUSAL})
    {
        SCOPED_TRACE(static_cast<int>(mask));
        spec.mask = mask;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
            spec, BF16_TOLERANCE, RdnaFamily::PREFILL);
    }
}

// A batch of 300 sequences (head dim 7, four heads over two key heads, the LSE) at gapped origins
// past B * S, with lengths on both sides: the compact tables hold 301 entries, more than the 256
// threads that write them.
TEST(TestGpuFlydslSdpaRdnaDispatch, PacksGappedOriginsInABatchOf300AtAHeadDimOffEight)
{
    SKIP_IF_NO_DEVICES();
    auto spec = sdpaGappedBatchSpec(300, 4, 2, 7);
    for(const auto mask : {SdpaMask::NONE, SdpaMask::BOTTOM_RIGHT_CAUSAL})
    {
        SCOPED_TRACE(static_cast<int>(mask));
        spec.mask = mask;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
            spec, BF16_TOLERANCE, RdnaFamily::PREFILL);
    }
}

// ---------------------------------------------------------------------------
// The bias decline log: the one graph match of the RDNA prefill, decode and aiw engines says
// why it declined a bias graph at INFO. The size message appears only where the (batch,
// head) slice's elements are what failed.
// ---------------------------------------------------------------------------

namespace
{

/// A bf16 bias [1, 1, Sq, Skv] over the default graph at @p seqLenKv keys whose query rows are
/// @p queryPitch elements apart.
SdpaGraphSpec pitchedBiasSpec(int64_t queryPitch, int64_t seqLenKv = 128)
{
    SdpaGraphSpec spec;
    spec.seqLenKv = seqLenKv;
    spec.withBias = true;
    spec.biasDataType = DataType::BFLOAT16;
    spec.biasDims = {1, 1, spec.seqLenQ, spec.seqLenKv};
    spec.biasStrides = {queryPitch * spec.seqLenQ, queryPitch * spec.seqLenQ, queryPitch, 1};
    return spec;
}

constexpr std::array<const PackSymbols*, 3> RDNA_FAMILY_ENGINES{
    &FLYDSL_SDPA_RDNA, &FLYDSL_SDPA_RDNA_DECODE, &FLYDSL_SDPA_AIW};

TEST(TestFlydslSdpaRdnaBiasDeclineLog, NamesTheSliceElementsWhereThe32BitSizeCheckFailed)
{
    // 127 * 2^24 + 158 = 2130706590 elements, past the 2^30 - 1 limit; the same bias at a
    // pitch of 128 is served, so the slice's size is the only cause.
    const GraphFixture packed(buildFlydslSdpaRdnaGraph(pitchedBiasSpec(128)));
    const GraphFixture oversize(buildFlydslSdpaRdnaGraph(pitchedBiasSpec(int64_t{1} << 24)));
    for(const auto* engine : RDNA_FAMILY_ENGINES)
    {
        SCOPED_TRACE(engine->engineName);
        ASSERT_TRUE(matchesGraph(*engine, packed.context()).has_value());

        const auto recorder
            = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
        EXPECT_FALSE(matchesGraph(*engine, oversize.context()).has_value());
        EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO,
                                              "flydsl_sdpa_rdna declined the graph [bias]"));
        EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO,
                                              "one (batch, head) slice spans 2130706590 elements"));
        EXPECT_TRUE(recorder.hasLogContaining(
            HIPDNN_SEV_INFO, "past the 32-bit buffer limit of 1073741823 elements"));
    }
}

TEST(TestFlydslSdpaRdnaBiasDeclineLog, GivesAGenericReasonForABiasThatFailsAnotherCheck)
{
    // A key extent that is neither 1 nor Skv: no object reads it, whatever its size.
    auto spec = pitchedBiasSpec(128);
    spec.biasDims = {1, 1, spec.seqLenQ, spec.seqLenKv - 1};
    spec.biasStrides = {int64_t{128} * 127, int64_t{128} * 127, 127, 1};
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    for(const auto* engine : RDNA_FAMILY_ENGINES)
    {
        SCOPED_TRACE(engine->engineName);
        const auto recorder
            = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
        EXPECT_FALSE(matchesGraph(*engine, fixture.context()).has_value());
        EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO,
                                              "flydsl_sdpa_rdna declined the graph [bias]"));
        EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "bias (uid "));
        EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "is not one the kernels read"));
        EXPECT_FALSE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "past the 32-bit buffer limit"));
    }
}

TEST(TestFlydslSdpaRdnaBiasDeclineLog, LogsNoBiasDeclineForAServableBias)
{
    // 127 * 2^22 + 158 = 532676766 elements: served, so nothing is logged.
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(pitchedBiasSpec(int64_t{1} << 22)));
    for(const auto* engine : RDNA_FAMILY_ENGINES)
    {
        SCOPED_TRACE(engine->engineName);
        const auto recorder
            = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
        EXPECT_TRUE(matchesGraph(*engine, fixture.context()).has_value());
        EXPECT_FALSE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "declined the graph [bias]"));
    }
}

TEST(TestFlydslSdpaRdnaBiasDeclineLog, ServesASliceAtTheLimitAndNamesOneAnElementPastIt)
{
    // 127 * 8454656 + (Skv - 1 + 31): exactly 2^30 - 1 elements at Skv 481, one more at 482.
    const GraphFixture atLimit(buildFlydslSdpaRdnaGraph(pitchedBiasSpec(8454656, 481)));
    const GraphFixture pastLimit(buildFlydslSdpaRdnaGraph(pitchedBiasSpec(8454656, 482)));
    for(const auto* engine : RDNA_FAMILY_ENGINES)
    {
        SCOPED_TRACE(engine->engineName);
        const auto recorder
            = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
        EXPECT_TRUE(matchesGraph(*engine, atLimit.context()).has_value());
        EXPECT_FALSE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "declined the graph [bias]"));

        EXPECT_FALSE(matchesGraph(*engine, pastLimit.context()).has_value());
        EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO,
                                              "one (batch, head) slice spans 1073741824 elements"));
    }
}

TEST(TestFlydslSdpaRdnaBiasDeclineLog, NamesASliceWhoseReachOverflowsInt64)
{
    // 127 * 2^57 is past int64; the broadcast axes' strides are never read.
    auto spec = pitchedBiasSpec(128);
    spec.biasStrides = {1, 1, int64_t{1} << 57, 1};
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    for(const auto* engine : RDNA_FAMILY_ENGINES)
    {
        SCOPED_TRACE(engine->engineName);
        const auto recorder
            = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
        EXPECT_FALSE(matchesGraph(*engine, fixture.context()).has_value());
        EXPECT_TRUE(recorder.hasLogContaining(
            HIPDNN_SEV_INFO, "one (batch, head) slice spans more than 2^63 elements"));
    }
}

TEST(TestFlydslSdpaRdnaBiasDeclineLog, GivesAGenericReasonForAnOversizeBiasWithoutVectorAlignment)
{
    // The oversize bias of NamesTheSliceElementsWhereThe32BitSizeCheckFailed, declared 8-byte
    // aligned: the alignment check fails too, so the size is not named as the cause.
    auto spec = pitchedBiasSpec(int64_t{1} << 24);
    spec.alignment[FLYDSL_SDPA_RDNA_BIAS_UID] = 8;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    for(const auto* engine : RDNA_FAMILY_ENGINES)
    {
        SCOPED_TRACE(engine->engineName);
        const auto recorder
            = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
        EXPECT_FALSE(matchesGraph(*engine, fixture.context()).has_value());
        EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "is not one the kernels read"));
        EXPECT_FALSE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "past the 32-bit buffer limit"));
    }
}

TEST(TestFlydslSdpaRdnaBiasDeclineLog, SizesAKeyStridedSliceThroughItsKeyStride)
{
    // Query rows 1 apart and keys 2^23 apart: 127 + 158 * 2^23 = 1325400191 elements, past the
    // limit only through the key stride; keys 2^22 apart reach 662700159 and are served.
    const auto keyStrided = [](int64_t keyStride) {
        auto spec = pitchedBiasSpec(128);
        spec.biasStrides = {1, 1, 1, keyStride};
        return spec;
    };
    const GraphFixture served(buildFlydslSdpaRdnaGraph(keyStrided(int64_t{1} << 22)));
    const GraphFixture oversize(buildFlydslSdpaRdnaGraph(keyStrided(int64_t{1} << 23)));
    for(const auto* engine : RDNA_FAMILY_ENGINES)
    {
        SCOPED_TRACE(engine->engineName);
        const auto recorder
            = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
        EXPECT_TRUE(matchesGraph(*engine, served.context()).has_value());
        EXPECT_FALSE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "declined the graph [bias]"));

        EXPECT_FALSE(matchesGraph(*engine, oversize.context()).has_value());
        EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO,
                                              "one (batch, head) slice spans 1325400191 elements"));
    }
}

TEST(TestFlydslSdpaRdnaBiasDeclineLog, NamesTheUidOfABiasTheGraphDoesNotHold)
{
    EXPECT_EQ(flydsl_sdpa_rdna::describeBiasDecline(nullptr,
                                                    42,
                                                    1,
                                                    8,
                                                    128,
                                                    128,
                                                    DataType::HALF,
                                                    flydsl_sdpa_rdna::BiasAccess::LEGACY_TILE_LOAD),
              "bias tensor (uid 42) is not in the graph");
}

flatbuffers::FlatBufferBuilder buildCuSeqLenGraph(bool withCuSeqLenQ, bool withCuSeqLenKv)
{
    namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
    constexpr int64_t CU_SEQ_LEN_Q_UID = 9001;
    constexpr int64_t CU_SEQ_LEN_KV_UID = 9002;
    constexpr int64_t BATCH = 2;
    constexpr int64_t HEADS = 4;
    constexpr int64_t SEQ_LEN = 64;
    constexpr int64_t HEAD_DIM = 64;

    const std::vector<int64_t> dims = {BATCH, HEADS, SEQ_LEN, HEAD_DIM};
    const std::vector<int64_t> strides
        = {HEADS * SEQ_LEN * HEAD_DIM, SEQ_LEN * HEAD_DIM, HEAD_DIM, 1};
    const std::vector<int64_t> cuDims = {BATCH + 1, 1, 1, 1};
    const std::vector<int64_t> cuStrides = {1, 1, 1, 1};

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<data_objects::TensorAttributes>> tensors;
    const auto addTensor = [&](int64_t uid,
                               const char* name,
                               DataType dataType,
                               const std::vector<int64_t>& tensorStrides,
                               const std::vector<int64_t>& tensorDims) {
        tensors.push_back(
            data_objects::CreateTensorAttributesDirect(builder,
                                                       uid,
                                                       name,
                                                       dataType,
                                                       &tensorStrides,
                                                       &tensorDims,
                                                       false,
                                                       data_objects::TensorValue::NONE,
                                                       0,
                                                       false,
                                                       flatbuffers::nullopt,
                                                       16));
    };
    addTensor(FLYDSL_SDPA_RDNA_Q_UID, "q", DataType::HALF, strides, dims);
    addTensor(FLYDSL_SDPA_RDNA_K_UID, "k", DataType::HALF, strides, dims);
    addTensor(FLYDSL_SDPA_RDNA_V_UID, "v", DataType::HALF, strides, dims);
    addTensor(FLYDSL_SDPA_RDNA_O_UID, "o", DataType::HALF, strides, dims);
    if(withCuSeqLenQ)
    {
        addTensor(CU_SEQ_LEN_Q_UID, "cu_seq_len_q", DataType::INT32, cuStrides, cuDims);
    }
    if(withCuSeqLenKv)
    {
        addTensor(CU_SEQ_LEN_KV_UID, "cu_seq_len_kv", DataType::INT32, cuStrides, cuDims);
    }

    data_objects::SdpaAttributesBuilder attributesBuilder(builder);
    attributesBuilder.add_q_tensor_uid(FLYDSL_SDPA_RDNA_Q_UID);
    attributesBuilder.add_k_tensor_uid(FLYDSL_SDPA_RDNA_K_UID);
    attributesBuilder.add_v_tensor_uid(FLYDSL_SDPA_RDNA_V_UID);
    attributesBuilder.add_o_tensor_uid(FLYDSL_SDPA_RDNA_O_UID);
    attributesBuilder.add_padding_mask(true);
    if(withCuSeqLenQ)
    {
        attributesBuilder.add_cu_seq_len_q_tensor_uid(CU_SEQ_LEN_Q_UID);
    }
    if(withCuSeqLenKv)
    {
        attributesBuilder.add_cu_seq_len_kv_tensor_uid(CU_SEQ_LEN_KV_UID);
    }
    const auto attributes = attributesBuilder.Finish();

    std::vector<flatbuffers::Offset<data_objects::Node>> nodes;
    nodes.push_back(data_objects::CreateNodeDirect(builder,
                                                   "sdpa",
                                                   DataType::FLOAT,
                                                   data_objects::NodeAttributes::SdpaAttributes,
                                                   attributes.Union()));
    const auto name = builder.CreateString("flydsl_sdpa_rdna_cu_seq_len");
    const auto tensorsVector = builder.CreateVector(tensors);
    const auto nodesVector = builder.CreateVector(nodes);

    data_objects::GraphBuilder graphBuilder(builder);
    graphBuilder.add_name(name);
    graphBuilder.add_tensors(tensorsVector);
    graphBuilder.add_nodes(nodesVector);
    builder.Finish(graphBuilder.Finish());
    return builder;
}

TEST(TestFlydslSdpaRdnaCuSeqLenMatch, AcceptsPairedCuSeqLenQAndKv)
{
    const GraphFixture fixture(buildCuSeqLenGraph(/*withCuSeqLenQ=*/true, /*withCuSeqLenKv=*/true));
    EXPECT_TRUE(flydsl_sdpa_rdna::flydslSdpaRdnaGraphMatchesFor(
                    fixture.context(),
                    /*servesF32=*/false,
                    flydsl_sdpa_rdna::BiasAccess::LEGACY_TILE_LOAD,
                    /*allowCuSeqLen=*/true)
                    .has_value());
}

TEST(TestFlydslSdpaRdnaCuSeqLenMatch, DeclinesOneSidedCuSeqLenQWithoutKvLength)
{
    const GraphFixture fixture(
        buildCuSeqLenGraph(/*withCuSeqLenQ=*/true, /*withCuSeqLenKv=*/false));
    EXPECT_FALSE(flydsl_sdpa_rdna::flydslSdpaRdnaGraphMatchesFor(
                     fixture.context(),
                     /*servesF32=*/false,
                     flydsl_sdpa_rdna::BiasAccess::LEGACY_TILE_LOAD,
                     /*allowCuSeqLen=*/true)
                     .has_value());
}

TEST(TestFlydslSdpaRdnaCuSeqLenMatch, DeclinesDenseOneSidedCuSeqLenKvWithoutQLength)
{
    const GraphFixture fixture(
        buildCuSeqLenGraph(/*withCuSeqLenQ=*/false, /*withCuSeqLenKv=*/true));
    EXPECT_FALSE(flydsl_sdpa_rdna::flydslSdpaRdnaGraphMatchesFor(
                     fixture.context(),
                     /*servesF32=*/false,
                     flydsl_sdpa_rdna::BiasAccess::LEGACY_TILE_LOAD,
                     /*allowCuSeqLen=*/true)
                     .has_value());
}

TEST(TestFlydslSdpaRdnaCuSeqLenMatch, DeclinesCuSeqLenWhenAllowCuSeqLenIsFalse)
{
    const GraphFixture fixture(buildCuSeqLenGraph(/*withCuSeqLenQ=*/true, /*withCuSeqLenKv=*/true));
    EXPECT_FALSE(flydsl_sdpa_rdna::flydslSdpaRdnaGraphMatchesFor(
                     fixture.context(),
                     /*servesF32=*/false,
                     flydsl_sdpa_rdna::BiasAccess::LEGACY_TILE_LOAD,
                     /*allowCuSeqLen=*/false)
                     .has_value());
}

TEST(TestFlydslSdpaRdnaBiasAccess, ComputesBiasAccessElementLimitByDtypeAndMode)
{
    using flydsl_sdpa_rdna::BiasAccess;
    using flydsl_sdpa_rdna::biasAccessElementLimit;
    using flydsl_sdpa_rdna::biasSliceElementLimit;

    EXPECT_EQ(biasAccessElementLimit(DataType::FLOAT, BiasAccess::LEGACY_TILE_LOAD),
              biasSliceElementLimit(DataType::FLOAT));
    EXPECT_EQ(biasAccessElementLimit(DataType::BFLOAT16, BiasAccess::LEGACY_TILE_LOAD),
              biasSliceElementLimit(DataType::BFLOAT16));
    EXPECT_EQ(biasAccessElementLimit(DataType::HALF, BiasAccess::LEGACY_TILE_LOAD),
              biasSliceElementLimit(DataType::HALF));

    const int64_t expectedFloatScalar = flydsl_sdpa::INT32_LIMIT / 4 - 1;
    const int64_t expectedHalfScalar = flydsl_sdpa::INT32_LIMIT / 2 - 1;
    EXPECT_EQ(biasAccessElementLimit(DataType::FLOAT, BiasAccess::PREDICATED_SCALAR),
              expectedFloatScalar);
    EXPECT_EQ(biasAccessElementLimit(DataType::FLOAT, BiasAccess::QUERY_TILE_SCALAR),
              expectedFloatScalar);
    EXPECT_EQ(biasAccessElementLimit(DataType::BFLOAT16, BiasAccess::PREDICATED_SCALAR),
              expectedHalfScalar);
    EXPECT_EQ(biasAccessElementLimit(DataType::HALF, BiasAccess::QUERY_TILE_SCALAR),
              expectedHalfScalar);
}

TEST(TestFlydslSdpaRdnaBiasAccess, ComputesBiasSliceReachForScalarAndQueryTileModes)
{
    using flydsl_sdpa_rdna::BiasAccess;
    using flydsl_sdpa_rdna::biasSliceReach;
    using flydsl_sdpa_rdna::BiasStrides;

    const BiasStrides strides{0, 0, 1000, 1};
    const auto legacy
        = biasSliceReach(strides, /*seqLenQ=*/128, /*seqLenKv=*/64, BiasAccess::LEGACY_TILE_LOAD);
    const auto scalar
        = biasSliceReach(strides, /*seqLenQ=*/128, /*seqLenKv=*/64, BiasAccess::PREDICATED_SCALAR);
    const auto tile = biasSliceReach(strides,
                                     /*seqLenQ=*/128,
                                     /*seqLenKv=*/64,
                                     BiasAccess::QUERY_TILE_SCALAR,
                                     /*queryTileRows=*/16);

    ASSERT_TRUE(legacy.has_value());
    ASSERT_TRUE(scalar.has_value());
    ASSERT_TRUE(tile.has_value());
    EXPECT_EQ(*legacy, int64_t{127} * 1000 + (63 + flydsl_sdpa_rdna::KV_TILE_OVERREAD));
    EXPECT_EQ(*scalar, 127 * 1000 + 63);
    EXPECT_EQ(*tile, 15 * 1000 + 63);
}

TEST(TestFlydslSdpaRdnaBiasAccess, AcceptsExpandedBroadcastBiasOnlyForScalarModes)
{
    SdpaGraphSpec spec;
    spec.withBias = true;
    spec.biasDims = {spec.batch, spec.heads, spec.seqLenQ, spec.seqLenKv};
    // Expanded broadcast on the query axis: dim > 1 with stride 0.
    spec.biasStrides = {spec.heads * spec.seqLenKv, spec.seqLenKv, 0, 1};
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));

    EXPECT_FALSE(flydsl_sdpa_rdna::flydslSdpaRdnaGraphMatchesFor(
                     fixture.context(),
                     /*servesF32=*/false,
                     flydsl_sdpa_rdna::BiasAccess::LEGACY_TILE_LOAD)
                     .has_value());
    EXPECT_TRUE(flydsl_sdpa_rdna::flydslSdpaRdnaGraphMatchesFor(
                    fixture.context(),
                    /*servesF32=*/false,
                    flydsl_sdpa_rdna::BiasAccess::PREDICATED_SCALAR)
                    .has_value());
    EXPECT_TRUE(flydsl_sdpa_rdna::flydslSdpaRdnaGraphMatchesFor(
                    fixture.context(),
                    /*servesF32=*/false,
                    flydsl_sdpa_rdna::BiasAccess::QUERY_TILE_SCALAR)
                    .has_value());
}

TEST(TestFlydslSdpaRdnaBiasAccess, QueryTileScalarAcceptsLargeQuerySpanThatPredicatedScalarDeclines)
{
    SdpaGraphSpec spec;
    spec.batch = 1;
    spec.heads = 1;
    spec.kvHeads = 1;
    spec.seqLenQ = 64;
    spec.seqLenKv = 64;
    spec.withBias = true;
    spec.biasDims = {1, 1, spec.seqLenQ, spec.seqLenKv};
    // One query row fits well inside the 32-bit element limit, while 64 query rows exceed it.
    const int64_t largeQueryStride = 16000000;
    spec.biasStrides
        = {largeQueryStride * spec.seqLenQ, largeQueryStride * spec.seqLenQ, largeQueryStride, 1};
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));

    EXPECT_FALSE(flydsl_sdpa_rdna::flydslSdpaRdnaGraphMatchesFor(
                     fixture.context(),
                     /*servesF32=*/false,
                     flydsl_sdpa_rdna::BiasAccess::PREDICATED_SCALAR)
                     .has_value());
    EXPECT_TRUE(flydsl_sdpa_rdna::flydslSdpaRdnaGraphMatchesFor(
                    fixture.context(),
                    /*servesF32=*/false,
                    flydsl_sdpa_rdna::BiasAccess::QUERY_TILE_SCALAR)
                    .has_value());
}

TEST(TestFlydslSdpaRdnaPairTier, PairServesEqualWidthsControlsEqualHeadDimMatch)
{
    SdpaGraphSpec spec;
    spec.headDim = 64;
    spec.valueHeadDim = 64;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    const auto bound = matchesGraph(FLYDSL_SDPA_RDNA, fixture.context());
    ASSERT_TRUE(bound.has_value());

    const auto pairKernel = makeFlydslSdpaRdnaKernel("bf16",
                                                     /*headDim=*/0,
                                                     /*causal=*/0,
                                                     /*blockM=*/128,
                                                     /*blockN=*/32,
                                                     /*dvSplit=*/1,
                                                     /*hasBias=*/0,
                                                     /*headDimMax=*/128,
                                                     /*decode=*/0,
                                                     /*hdPair=*/0,
                                                     /*biasQ=*/0,
                                                     /*headDimV=*/0,
                                                     /*hasSink=*/0,
                                                     /*vMask=*/1);

    flydsl_sdpa_rdna::SdpaProblem problem;
    EXPECT_FALSE(flydsl_sdpa_rdna::familyMatches(
        fixture.context(), *bound, pairKernel, problem, /*pairServesEqualWidths=*/false));
    EXPECT_TRUE(flydsl_sdpa_rdna::familyMatches(
        fixture.context(), *bound, pairKernel, problem, /*pairServesEqualWidths=*/true));
}

TEST(TestFlydslSdpaHeadPadUseOriginal, BypassesHeadPadWorkspaceAndPrepareWhenUseOriginalReturnsTrue)
{
    constexpr size_t SENTINEL_WORKSPACE_BYTES = 128;
    class RecordingDispatchHandler final : public IKernelDispatchHandler<Handle>
    {
    public:
        size_t workspaceBytes(const MatchContext& context,
                              const BoundTokens& /*bound*/,
                              const KernelDefinition& /*kernel*/) const override
        {
            lastWorkspaceHeadDim = readQHeadDim(context);
            return SENTINEL_WORKSPACE_BYTES;
        }

        std::unique_ptr<PreparedDispatch> prepare(const MatchContext& context,
                                                  const BoundTokens& /*bound*/,
                                                  const KernelDefinition& /*kernel*/) const override
        {
            lastPrepareHeadDim = readQHeadDim(context);
            ++prepareCalls;
            return nullptr;
        }

        void launch(const Handle& /*handle*/,
                    const PreparedDispatch& /*prepared*/,
                    const hipdnnPluginDeviceBuffer_t* /*deviceBuffers*/,
                    uint32_t /*numDeviceBuffers*/,
                    void* /*workspace*/) const override
        {
        }

        mutable int64_t lastWorkspaceHeadDim = -1;
        mutable int64_t lastPrepareHeadDim = -1;
        mutable int prepareCalls = 0;

    private:
        static int64_t readQHeadDim(const MatchContext& context)
        {
            const auto* attrs = flydsl_sdpa::sdpaNode(context);
            const auto* q = flydsl_sdpa::findTensor(context, attrs->q_tensor_uid());
            return q->dims()->Get(flydsl_sdpa::HEAD_DIM_AXIS);
        }
    };

    SdpaGraphSpec spec;
    spec.headDim = 60;
    spec.valueHeadDim = 60;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    ASSERT_TRUE(flydsl_sdpa::needsHeadPad(fixture.context()));

    const BoundTokens bound;
    KernelDefinition bypassKernel;
    bypassKernel.name = "use_original_kernel";
    KernelDefinition paddedKernel;
    paddedKernel.name = "pad_me_kernel";

    const auto useOriginal
        = [](const KernelDefinition& kernel) { return kernel.name == "use_original_kernel"; };

    const RecordingDispatchHandler inner;
    compilation::KpackModuleCache moduleCache;
    const compilation::KpackKernelLoader kpackLoader(moduleCache);
    const auto graphMatch
        = [](const MatchContext&) -> std::optional<BoundTokens> { return BoundTokens{}; };
    const flydsl_sdpa::HeadPadDispatchHandler handler(inner, kpackLoader, useOriginal, graphMatch);

    EXPECT_EQ(handler.workspaceBytes(fixture.context(), bound, bypassKernel),
              SENTINEL_WORKSPACE_BYTES);
    EXPECT_EQ(inner.lastWorkspaceHeadDim, 60);

    EXPECT_EQ(handler.prepare(fixture.context(), bound, bypassKernel), nullptr);
    EXPECT_EQ(inner.prepareCalls, 1);
    EXPECT_EQ(inner.lastPrepareHeadDim, 60);

    const size_t paddedBytes = handler.workspaceBytes(fixture.context(), bound, paddedKernel);
    EXPECT_GT(paddedBytes, SENTINEL_WORKSPACE_BYTES);
    EXPECT_EQ(inner.lastWorkspaceHeadDim, 64);
}

TEST(TestFlydslSdpaHelperPackPath, HonorsMetadataOverridesAndFallsBackToDefaults)
{
    KernelDefinition attention;
    attention.originDirectory = "/staged/FlyDSL/sdpa_rdna/gfx1201";

    EXPECT_EQ(flydsl_sdpa::helperPackPath(
                  attention, flydsl_sdpa::HEAD_PAD_OP, flydsl_sdpa::HEAD_PAD_PACK_FILE),
              std::filesystem::path(
                  "/staged/FlyDSL/sdpa_head_pad/gfx1201/flydsl_sdpa_head_pad.kdp.json"));
    EXPECT_EQ(flydsl_sdpa::helperPackPath(
                  attention, flydsl_sdpa::DROPOUT_MASK_OP, flydsl_sdpa::DROPOUT_MASK_PACK_FILE),
              std::filesystem::path(
                  "/staged/FlyDSL/sdpa_dropout_mask/gfx1201/flydsl_sdpa_dropout_mask.kdp.json"));

    attention.metadata["head_pad_op"] = std::string("sdpa_head_pad_alt");
    EXPECT_EQ(flydsl_sdpa::helperPackPath(
                  attention, flydsl_sdpa::HEAD_PAD_OP, flydsl_sdpa::HEAD_PAD_PACK_FILE),
              std::filesystem::path(
                  "/staged/FlyDSL/sdpa_head_pad_alt/gfx1201/flydsl_sdpa_head_pad_alt.kdp.json"));
    EXPECT_EQ(flydsl_sdpa::helperPackPath(
                  attention, flydsl_sdpa::DROPOUT_MASK_OP, flydsl_sdpa::DROPOUT_MASK_PACK_FILE),
              std::filesystem::path(
                  "/staged/FlyDSL/sdpa_dropout_mask/gfx1201/flydsl_sdpa_dropout_mask.kdp.json"));

    attention.metadata["dropout_mask_op"] = std::string("sdpa_dropout_mask_alt");
    EXPECT_EQ(
        flydsl_sdpa::helperPackPath(
            attention, flydsl_sdpa::DROPOUT_MASK_OP, flydsl_sdpa::DROPOUT_MASK_PACK_FILE),
        std::filesystem::path(
            "/staged/FlyDSL/sdpa_dropout_mask_alt/gfx1201/flydsl_sdpa_dropout_mask_alt.kdp.json"));
}

TEST(TestFlydslSdpaHelperPackPath, RejectsInvalidMetadataOverrides)
{
    KernelDefinition attention;
    attention.originDirectory = "/staged/FlyDSL/sdpa_rdna/gfx1201";

    attention.metadata["head_pad_op"] = std::string("../escape");
    EXPECT_TRUE(flydsl_sdpa::helperPackPath(
                    attention, flydsl_sdpa::HEAD_PAD_OP, flydsl_sdpa::HEAD_PAD_PACK_FILE)
                    .empty());

    attention.metadata["head_pad_op"] = std::string("");
    EXPECT_TRUE(flydsl_sdpa::helperPackPath(
                    attention, flydsl_sdpa::HEAD_PAD_OP, flydsl_sdpa::HEAD_PAD_PACK_FILE)
                    .empty());

    attention.metadata["dropout_mask_op"] = int64_t{42};
    EXPECT_TRUE(flydsl_sdpa::helperPackPath(
                    attention, flydsl_sdpa::DROPOUT_MASK_OP, flydsl_sdpa::DROPOUT_MASK_PACK_FILE)
                    .empty());
}

} // namespace

// The same key-side form through the aiw engine, which declines a rebased query side: K's
// sequences end at token 18, past B * S = 4.
TEST(TestGpuFlydslSdpaAiwDispatch, PacksGappedKeyOriginsPastTheTokenCountAtAHeadDimOffEight)
{
    SKIP_IF_NO_DEVICES();
    auto spec = sdpaGappedOriginsSpec(7, {});
    spec.omitSeqLenQ = true;
    spec.packedOriginsKv = {16, 0};
    for(const auto mask : {SdpaMask::NONE, SdpaMask::BOTTOM_RIGHT_CAUSAL})
    {
        SCOPED_TRACE(static_cast<int>(mask));
        spec.mask = mask;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
            spec, BF16_TOLERANCE, RdnaFamily::AIW);
    }
}

// Two heads: the rebased Q's LSE is held in a scratch tensor at token-major strides
// {S*H, 1, H, 1} (H = 2 here, where one head cannot tell the layouts apart) and copied out
// through Q's own gapped table, so a real kernel writes and the copy reads those strides.
TEST(TestGpuFlydslSdpaRdnaDispatch, PacksGappedOriginsWithTwoHeadsAndTheLseAtAHeadDimOffEight)
{
    SKIP_IF_NO_DEVICES();
    auto spec = sdpaGappedOriginsSpec(7, {16, 0});
    spec.heads = 2;
    spec.kvHeads = 2;
    for(const auto mask : {SdpaMask::NONE, SdpaMask::BOTTOM_RIGHT_CAUSAL})
    {
        SCOPED_TRACE(static_cast<int>(mask));
        spec.mask = mask;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
            spec, BF16_TOLERANCE, RdnaFamily::PREFILL);
    }
}

// ---------------------------------------------------------------------------
// Packed (THD) operands on the RDNA family's graph matchers: the LSE in either layout, batch
// strides no kernel reads, the bias decline's reasons, an f32 bias's smaller slice limit, the
// decode engine's GQA-group bias span, and output uids that alias nothing.
// ---------------------------------------------------------------------------

namespace
{

/// packedSpec() at one query row per sequence, where a packed LSE's sequence stride is the
/// only thing that places a token.
SdpaGraphSpec oneQueryRowPackedSpec()
{
    auto spec = packedSpec();
    spec.seqLenQ = 1;
    setPacked(spec, {1, 1}, {100, 128});
    return spec;
}

/// The decode engine's shape: eight query heads over one key head at one query row, with a bf16
/// or f32 bias of its own per query head, @p headStride elements apart. One (batch, head) slice
/// reaches 158 elements, so only the GQA group's span (seven head strides more) can overflow.
SdpaGraphSpec gqaBiasSpec(DataType biasType, int64_t headStride)
{
    SdpaGraphSpec spec;
    spec.batch = 1;
    spec.heads = 8;
    spec.kvHeads = 1;
    spec.seqLenQ = 1;
    spec.seqLenKv = 128;
    spec.withBias = true;
    spec.biasDataType = biasType;
    spec.biasDims = {1, 8, 1, 128};
    spec.biasStrides = {8 * headStride, headStride, 128, 1};
    return spec;
}

/// Whether the graph match of @p engine serves @p spec.
bool engineServes(const PackSymbols& engine, const SdpaGraphSpec& spec)
{
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    return matchesGraph(engine, fixture.context()).has_value();
}

/// Whether an output uid of @p spec's graph aliases another operand's, as flydsl_sdpa's
/// hasAliasedOutputUid reads it.
bool hasAliasedOutput(const SdpaGraphSpec& spec)
{
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    const auto* node = sdpa_graph::sdpaNode(fixture.context());
    if(node == nullptr)
    {
        ADD_FAILURE() << "the graph is not a single SDPA node";
        return false;
    }
    return flydsl_sdpa::hasAliasedOutputUid(fixture.context(), *node);
}

TEST(TestFlydslSdpaRdnaPackedLse, AcceptsTheHeadMajorLayoutThroughQsTable)
{
    // [H, T]: a head's tokens one run apart, the sequence stride 1; with the sequences'
    // token count as the head stride, or a gap past it, with or without per-batch lengths.
    for(const bool withLengths : {false, true})
    {
        for(const auto headStride : {std::optional<int64_t>{}, std::optional<int64_t>{200}})
        {
            auto spec = packedSpec();
            spec.statsSequenceMajor = false;
            spec.statsHeadStride = headStride;
            if(withLengths)
            {
                padThePackedSlots(spec);
            }
            const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
            for(const auto* engine : RDNA_FAMILY_ENGINES)
            {
                SCOPED_TRACE(engine->engineName);
                const auto bound = matchesGraph(*engine, fixture.context());
                ASSERT_TRUE(bound.has_value());
                EXPECT_EQ(boundInt(*bound, FLYDSL_SDPA_RDNA_STATS_TOKEN),
                          FLYDSL_SDPA_RDNA_STATS_UID);
            }
        }
    }
}

TEST(TestFlydslSdpaRdnaPackedLse, DeclinesANonPositiveSequenceStrideAtOneQueryRow)
{
    // At one query row the sequence extent is 1, but a packed LSE steps tokens by its sequence
    // stride, which must be positive in either layout.
    for(const bool sequenceMajor : {true, false})
    {
        SCOPED_TRACE(sequenceMajor ? "token-major" : "head-major");
        auto spec = oneQueryRowPackedSpec();
        spec.statsSequenceMajor = sequenceMajor;
        for(const auto* engine : RDNA_FAMILY_ENGINES)
        {
            EXPECT_TRUE(engineServes(*engine, spec)) << engine->engineName;
        }
        for(const int64_t stride : {int64_t{0}, int64_t{-1}})
        {
            spec.statsSequenceStride = stride;
            for(const auto* engine : RDNA_FAMILY_ENGINES)
            {
                EXPECT_FALSE(engineServes(*engine, spec)) << engine->engineName << " " << stride;
            }
        }
    }
}

TEST(TestFlydslSdpaRdnaPackedBatchStride, IsNeverReadOnAPackedOperand)
{
    // A packed sequence starts at its table entry, so a batch stride of zero, a negative one
    // or one off the vector alignment places nothing: the LSE's and every operand's.
    using Edit = std::function<void(SdpaGraphSpec&, int64_t)>;
    const std::vector<std::pair<const char*, Edit>> operands{
        {"query", [](SdpaGraphSpec& s, int64_t v) { s.queryBatchStride = v; }},
        {"key", [](SdpaGraphSpec& s, int64_t v) { s.keyBatchStride = v; }},
        {"value", [](SdpaGraphSpec& s, int64_t v) { s.valueBatchStride = v; }},
        {"output", [](SdpaGraphSpec& s, int64_t v) { s.outputBatchStride = v; }},
        {"stats", [](SdpaGraphSpec& s, int64_t v) { s.statsBatchStride = v; }}};
    for(const auto& [name, edit] : operands)
    {
        for(const int64_t stride : {int64_t{0}, int64_t{-1}, int64_t{7}})
        {
            auto spec = packedSpec();
            edit(spec, stride);
            for(const auto* engine : RDNA_FAMILY_ENGINES)
            {
                EXPECT_TRUE(engineServes(*engine, spec))
                    << engine->engineName << " " << name << " " << stride;
            }
        }
    }
    // Dense read-only inputs allow zero batch stride (broadcast), while negative strides decline;
    // dense outputs (output, stats) decline both zero and negative batch strides.
    for(const auto& [name, edit] : operands)
    {
        const bool isOutput
            = std::string_view(name) == "output" || std::string_view(name) == "stats";
        SdpaGraphSpec dense;
        dense.stats = SdpaStats::LSE;
        for(const auto* engine : RDNA_FAMILY_ENGINES)
        {
            ASSERT_TRUE(engineServes(*engine, dense)) << engine->engineName;
        }
        for(const int64_t stride : {int64_t{0}, int64_t{-1}})
        {
            auto spec = dense;
            edit(spec, stride);
            const bool expectAccepted = !isOutput && stride == 0;
            for(const auto* engine : RDNA_FAMILY_ENGINES)
            {
                EXPECT_EQ(engineServes(*engine, spec), expectAccepted)
                    << engine->engineName << " " << name << " " << stride;
            }
        }
    }
}

TEST(TestFlydslSdpaAiwKernelMatch, ReadsNoBatchStrideOfAPackedOperandButItsTokenStride)
{
    const auto kernel = makeAiwKernel("bf16", 64, 0);
    // Batch strides off the 8-element vector alignment are no obstacle on a packed operand...
    auto packed = packedSpec();
    packed.queryBatchStride = 7;
    packed.keyBatchStride = 1;
    packed.valueBatchStride = 3;
    packed.outputBatchStride = 5;
    EXPECT_TRUE(aiwMatches(packed, kernel));
    // ... and are one on a dense operand.
    SdpaGraphSpec dense;
    EXPECT_TRUE(aiwMatches(dense, kernel));
    dense.queryBatchStride = 7;
    EXPECT_FALSE(aiwMatches(dense, kernel));

    // A packed operand's token stride steps tokens at any extent, one query row included.
    auto oneRow = oneQueryRowPackedSpec();
    EXPECT_TRUE(aiwMatches(oneRow, kernel));
    oneRow.querySequenceStride = 260;
    EXPECT_TRUE(engineServes(FLYDSL_SDPA_AIW, oneRow));
    EXPECT_FALSE(aiwMatches(oneRow, kernel));
    // A dense operand at one query row never steps its sequence axis.
    SdpaGraphSpec denseOneRow;
    denseOneRow.seqLenQ = 1;
    denseOneRow.querySequenceStride = 260;
    EXPECT_TRUE(aiwMatches(denseOneRow, kernel));
}

TEST(TestFlydslSdpaRdnaPackedBiasDeclineLog, NamesPackedSequencesAsTheCause)
{
    // The same bias is served over dense operands, so the packing is the only cause.
    auto dense = SdpaGraphSpec{};
    dense.withBias = true;
    dense.biasDataType = DataType::BFLOAT16;
    auto packed = packedSpec();
    packed.withBias = true;
    packed.biasDataType = DataType::BFLOAT16;
    for(const auto* engine : RDNA_FAMILY_ENGINES)
    {
        SCOPED_TRACE(engine->engineName);
        const auto recorder
            = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
        EXPECT_TRUE(engineServes(*engine, dense));
        EXPECT_FALSE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "declined the graph [bias]"));

        EXPECT_FALSE(engineServes(*engine, packed));
        EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO,
                                              "flydsl_sdpa_rdna declined the graph [bias]"));
        EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO,
                                              "packed sequences do not support an additive bias"));
    }
}

TEST(TestFlydslSdpaRdnaF32BiasLimit, ServesASliceAt2Pow29MinusOneElementsAndNamesOneMore)
{
    // 127 * 4227329 + (Skv - 1 + 31) = 2^29 - 1 elements at Skv 98, one more at 99: an f32
    // bias's byte size must stay below 2^32, so half the 16-bit limit's elements.
    const auto f32Spec = [](int64_t seqLenKv) {
        auto spec = pitchedBiasSpec(4227329, seqLenKv);
        spec.biasDataType = DataType::FLOAT;
        return spec;
    };
    for(const auto* engine : RDNA_FAMILY_ENGINES)
    {
        SCOPED_TRACE(engine->engineName);
        const auto recorder
            = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
        EXPECT_TRUE(engineServes(*engine, f32Spec(98)));
        EXPECT_FALSE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "declined the graph [bias]"));

        EXPECT_FALSE(engineServes(*engine, f32Spec(99)));
        EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO,
                                              "one (batch, head) slice spans 536870912 elements"));
        EXPECT_TRUE(recorder.hasLogContaining(
            HIPDNN_SEV_INFO, "past the 32-bit buffer limit of 536870911 elements"));

        // The same slice in a 16-bit bias is half the bytes, and served.
        const auto sixteenBit = pitchedBiasSpec(4227329, 99);
        EXPECT_TRUE(engineServes(*engine, sixteenBit));
    }
}

TEST(TestFlydslSdpaRdnaDecodeBiasDeclineLog, NamesTheGqaGroupSpanOnceWhereItsOffsetsOverflow)
{
    // Seven head strides of 2^28 more than a slice: 1879048350 elements, past the 16-bit limit
    // of 2^30 - 1, though no one slice is. The prefill and aiw engines read one slice at a time
    // and serve it.
    const auto spec = gqaBiasSpec(DataType::BFLOAT16, int64_t{1} << 28);
    EXPECT_TRUE(engineServes(FLYDSL_SDPA_RDNA, spec));
    EXPECT_TRUE(engineServes(FLYDSL_SDPA_AIW, spec));
    {
        const auto recorder
            = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
        EXPECT_TRUE(engineServes(FLYDSL_SDPA_RDNA, spec));
        EXPECT_FALSE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "GQA group"));
    }

    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    EXPECT_FALSE(engineServes(FLYDSL_SDPA_RDNA_DECODE, spec));
    EXPECT_TRUE(
        recorder.hasLogContaining(HIPDNN_SEV_INFO, "flydsl_sdpa_rdna declined the graph [bias]"));
    EXPECT_TRUE(recorder.hasLogContaining(
        HIPDNN_SEV_INFO, "one GQA group (8 query heads per KV head) spans 1879048350 elements"));
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO,
                                          "past the 32-bit buffer limit of 1073741823 elements"));
    // One log line for the graph.
    EXPECT_EQ(recorder.countLogsAtLevel(HIPDNN_SEV_INFO), 1U);

    // At half the head stride the group spans 939524254 elements: served.
    EXPECT_TRUE(engineServes(FLYDSL_SDPA_RDNA_DECODE, gqaBiasSpec(DataType::BFLOAT16, 1 << 27)));
}

TEST(TestFlydslSdpaRdnaDecodeBiasDeclineLog, NamesASpanThatOverflowsInt64)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    EXPECT_FALSE(
        engineServes(FLYDSL_SDPA_RDNA_DECODE, gqaBiasSpec(DataType::BFLOAT16, int64_t{1} << 61)));
    EXPECT_TRUE(recorder.hasLogContaining(
        HIPDNN_SEV_INFO,
        "one GQA group (8 query heads per KV head) spans more than 2^63 elements"));
}

TEST(TestFlydslSdpaRdnaDecodeBiasDeclineLog, HoldsAnF32BiasToItsSmallerLimit)
{
    // Seven head strides of 2^27 is 939524254 elements: within the 16-bit limit, past an f32
    // bias's 2^29 - 1.
    const auto f32 = gqaBiasSpec(DataType::FLOAT, 1 << 27);
    EXPECT_TRUE(engineServes(FLYDSL_SDPA_RDNA, f32));
    EXPECT_TRUE(engineServes(FLYDSL_SDPA_RDNA_DECODE, gqaBiasSpec(DataType::BFLOAT16, 1 << 27)));
    {
        const auto recorder
            = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
        EXPECT_FALSE(engineServes(FLYDSL_SDPA_RDNA_DECODE, f32));
        EXPECT_TRUE(recorder.hasLogContaining(
            HIPDNN_SEV_INFO, "one GQA group (8 query heads per KV head) spans 939524254 elements"));
        EXPECT_TRUE(recorder.hasLogContaining(
            HIPDNN_SEV_INFO, "past the 32-bit buffer limit of 536870911 elements"));
    }
    EXPECT_TRUE(engineServes(FLYDSL_SDPA_RDNA_DECODE, gqaBiasSpec(DataType::FLOAT, 1 << 26)));
}

TEST(TestFlydslSdpaRdnaOutputUids, DeclinesAnOutputBoundToAnInputsUid)
{
    // O named by Q's uid is one buffer the kernels read and write at once; the graph is
    // otherwise a servable one (O has Q's shape).
    for(const auto* engine : RDNA_FAMILY_ENGINES)
    {
        SCOPED_TRACE(engine->engineName);
        EXPECT_TRUE(engineServes(*engine, SdpaGraphSpec{}));
        SdpaGraphSpec aliased;
        aliased.outputTensorUid = FLYDSL_SDPA_RDNA_Q_UID;
        EXPECT_FALSE(engineServes(*engine, aliased));
    }
}

TEST(TestFlydslSdpaRdnaOutputUids, KeepsAKeyAndAValueSharingAUid)
{
    // Both are only read.
    SdpaGraphSpec shared;
    shared.valueTensorUid = FLYDSL_SDPA_RDNA_K_UID;
    EXPECT_FALSE(hasAliasedOutput(shared));
    for(const auto* engine : RDNA_FAMILY_ENGINES)
    {
        EXPECT_TRUE(engineServes(*engine, shared)) << engine->engineName;
    }
}

TEST(TestFlydslSdpaRdnaOutputUids, SeesEveryOutputThatSharesAUidWithAnotherOperandOrTable)
{
    using Builder = hipdnn_flatbuffers_sdk::data_objects::SdpaAttributesBuilder;
    EXPECT_FALSE(hasAliasedOutput(SdpaGraphSpec{}));
    EXPECT_FALSE(hasAliasedOutput(packedSpec()));

    SdpaGraphSpec outputIsInput;
    outputIsInput.outputTensorUid = FLYDSL_SDPA_RDNA_K_UID;
    EXPECT_TRUE(hasAliasedOutput(outputIsInput));

    // The LSE and O under one uid.
    SdpaGraphSpec outputIsStats;
    outputIsStats.stats = SdpaStats::LSE;
    outputIsStats.outputTensorUid = FLYDSL_SDPA_RDNA_STATS_UID;
    EXPECT_TRUE(hasAliasedOutput(outputIsStats));

    // O under a packed graph's Q table, whose entries the kernels read.
    auto outputIsTable = packedSpec();
    outputIsTable.outputTensorUid = FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID;
    EXPECT_TRUE(hasAliasedOutput(outputIsTable));

    // The RNG dump under Q's uid, and under the LSE's.
    SdpaGraphSpec dumpIsInput;
    dumpIsInput.extraAttributes
        = [](Builder& b) { b.add_rng_dump_tensor_uid(FLYDSL_SDPA_RDNA_Q_UID); };
    EXPECT_TRUE(hasAliasedOutput(dumpIsInput));
    SdpaGraphSpec dumpIsStats;
    dumpIsStats.stats = SdpaStats::LSE;
    dumpIsStats.extraAttributes
        = [](Builder& b) { b.add_rng_dump_tensor_uid(FLYDSL_SDPA_RDNA_STATS_UID); };
    EXPECT_TRUE(hasAliasedOutput(dumpIsStats));

    SdpaGraphSpec outputIsDump;
    outputIsDump.rngDumpUid = FLYDSL_SDPA_RDNA_O_UID;
    EXPECT_TRUE(hasAliasedOutput(outputIsDump));

    SdpaGraphSpec outputIsBias;
    outputIsBias.withBias = true;
    outputIsBias.outputTensorUid = FLYDSL_SDPA_RDNA_BIAS_UID;
    EXPECT_TRUE(hasAliasedOutput(outputIsBias));

    SdpaGraphSpec outputIsSink;
    outputIsSink.withSink = true;
    outputIsSink.outputTensorUid = FLYDSL_SDPA_RDNA_SINK_UID;
    EXPECT_TRUE(hasAliasedOutput(outputIsSink));

    SdpaGraphSpec outputIsSeqLenKv;
    outputIsSeqLenKv.seqLensKv = {1};
    outputIsSeqLenKv.outputTensorUid = FLYDSL_SDPA_RDNA_SEQ_LEN_KV_UID;
    EXPECT_TRUE(hasAliasedOutput(outputIsSeqLenKv));

    SdpaGraphSpec negativeOutputUid;
    negativeOutputUid.outputTensorUid = -1;
    EXPECT_FALSE(hasAliasedOutput(negativeOutputUid));

    SdpaGraphSpec negativeOutputAliasesStats;
    negativeOutputAliasesStats.outputTensorUid = -1;
    negativeOutputAliasesStats.extraAttributes = [](Builder& b) { b.add_stats_tensor_uid(-1); };
    EXPECT_TRUE(hasAliasedOutput(negativeOutputAliasesStats));
}

// ---------------------------------------------------------------------------
// Device cases: a sequence with no query rows over rebased operands, B * H past one grid axis's
// 65535 planes, and the LSE head-major (H, T) through each engine's served packed forms.
// ---------------------------------------------------------------------------

/// Two heads (where the LSE's two layouts differ) of @p spec, packed with the LSE head-major.
SdpaGraphSpec headMajorLse(SdpaGraphSpec spec, std::optional<int64_t> headStride = std::nullopt)
{
    spec.heads = 2;
    spec.kvHeads = 2;
    spec.statsSequenceMajor = false;
    spec.statsHeadStride = headStride;
    return spec;
}

constexpr std::array<SdpaMask, 2> RDNA_PACKED_MASKS{SdpaMask::NONE, SdpaMask::BOTTOM_RIGHT_CAUSAL};

} // namespace

// Head dim 7 pads to 8 on copies, and gapped origins rebase the sequences onto compact ones:
// the first sequence has no query rows (LEN_q = 0) and the second two. The workspace holds NaN
// when the launch starts, so a copy that reads a token it never wrote shows in O or the LSE.
TEST(TestGpuFlydslSdpaRdnaDispatch, PacksAnEmptyQuerySequenceOverRebasedOperandsInANanWorkspace)
{
    SKIP_IF_NO_DEVICES();
    auto spec = sdpaGappedOriginsSpec(7, {16, 0});
    spec.heads = 2;
    spec.kvHeads = 2;
    spec.seqLensQ = {0, 2};
    spec.crossCheckWithCpuReference = false;
    spec.nanWorkspace = true;
    for(const auto mask : RDNA_PACKED_MASKS)
    {
        SCOPED_TRACE(static_cast<int>(mask));
        spec.mask = mask;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
            spec, BF16_TOLERANCE, RdnaFamily::PREFILL);
    }
}

// 1025 batches of 64 heads at head dim 7: 65600 (batch, head) planes of the padded copies, past
// the 65535 one grid axis holds, with the LSE.
TEST(TestGpuFlydslSdpaRdnaDispatch, ComputesMoreThan65535BatchHeadPlanesAtAHeadDimOffEight)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.batch = 1025;
    spec.heads = 64;
    spec.kvHeads = 64;
    spec.seqLenQ = 2;
    spec.seqLenKv = 2;
    spec.headDim = 7;
    spec.stats = SdpaStats::LSE;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::PREFILL);
}

TEST(TestGpuFlydslSdpaAiwDispatch, ComputesMoreThan65535BatchHeadPlanesAtAHeadDimOffEight)
{
    SKIP_IF_NO_DEVICES();
    SdpaGraphSpec spec;
    spec.batch = 1025;
    spec.heads = 64;
    spec.kvHeads = 64;
    spec.seqLenQ = 2;
    spec.seqLenKv = 2;
    spec.headDim = 7;
    spec.stats = SdpaStats::LSE;
    expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
        spec, BF16_TOLERANCE, RdnaFamily::AIW);
}

// Head dim 64, compact packed with per-batch lengths: the LSE head-major (H, T) at the token
// count as its head stride, and at a stride with a gap past it, no element outside a sequence's
// rows written.
TEST(TestGpuFlydslSdpaRdnaDispatch, WritesAHeadMajorLseOfCompactPackedSequencesWithLengths)
{
    SKIP_IF_NO_DEVICES();
    for(const auto headStride : {std::optional<int64_t>{}, std::optional<int64_t>{9}})
    {
        auto spec = headMajorLse(sdpaGappedOriginsSpec(64, {}), headStride);
        for(const auto mask : RDNA_PACKED_MASKS)
        {
            SCOPED_TRACE(static_cast<int>(mask));
            spec.mask = mask;
            expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
                spec, BF16_TOLERANCE, RdnaFamily::PREFILL);
        }
    }
}

// Head dim 7 with Q's origins gapped past the token count: the rebased Q's LSE is held in a
// scratch tensor and copied out head-major through Q's own table.
TEST(TestGpuFlydslSdpaRdnaDispatch, WritesAHeadMajorLseThroughGappedQueryOriginsAtAHeadDimOffEight)
{
    SKIP_IF_NO_DEVICES();
    auto spec = headMajorLse(sdpaGappedOriginsSpec(7, {16, 0}));
    for(const auto mask : RDNA_PACKED_MASKS)
    {
        SCOPED_TRACE(static_cast<int>(mask));
        spec.mask = mask;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
            spec, BF16_TOLERANCE, RdnaFamily::PREFILL);
    }
}

// The aiw engine serves packed sequences compact, with seq_len_kv alone (seqused_k): the LSE
// head-major, with a gap past the token count.
TEST(TestGpuFlydslSdpaAiwDispatch, WritesAHeadMajorLseOfCompactPackedSequencesWithSeqUsedK)
{
    SKIP_IF_NO_DEVICES();
    for(const auto headStride : {std::optional<int64_t>{}, std::optional<int64_t>{9}})
    {
        auto spec = headMajorLse(sdpaGappedOriginsSpec(64, {}), headStride);
        spec.omitSeqLenQ = true;
        for(const auto mask : RDNA_PACKED_MASKS)
        {
            SCOPED_TRACE(static_cast<int>(mask));
            spec.mask = mask;
            expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
                spec, BF16_TOLERANCE, RdnaFamily::AIW);
        }
    }
}

// Head dim 7 with K's and V's origins gapped (seqused_k): the key side rebases; Q, O and the
// head-major LSE keep Q's compact table.
TEST(TestGpuFlydslSdpaAiwDispatch, WritesAHeadMajorLseThroughGappedKeyOriginsAtAHeadDimOffEight)
{
    SKIP_IF_NO_DEVICES();
    auto spec = headMajorLse(sdpaGappedOriginsSpec(7, {}));
    spec.omitSeqLenQ = true;
    spec.packedOriginsKv = {16, 0};
    for(const auto mask : RDNA_PACKED_MASKS)
    {
        SCOPED_TRACE(static_cast<int>(mask));
        spec.mask = mask;
        expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
            spec, BF16_TOLERANCE, RdnaFamily::AIW);
    }
}

// Head-major packed Q/K/V/O ([H, T, D] with ragged_offset_multiplier == D), direct (D=64) and
// through head-pad (D=7), compact and with per-batch lengths.
TEST(TestGpuFlydslSdpaRdnaDispatch, ServesHeadMajorPackedOperandsDirectAndHeadPadded)
{
    SKIP_IF_NO_DEVICES();
    for(const int64_t headDim : {int64_t{64}, int64_t{7}})
    {
        for(const bool withLengths : {false, true})
        {
            SCOPED_TRACE("D=" + std::to_string(headDim)
                         + (withLengths ? " with lengths" : " compact"));
            auto spec = headMajorLse(sdpaGappedOriginsSpec(headDim, {}));
            spec.layout = SdpaLayout::BHSD;
            if(!withLengths)
            {
                spec.paddingMask = false;
                spec.seqLensQ.clear();
                spec.seqLensKv.clear();
            }
            for(const auto mask : RDNA_PACKED_MASKS)
            {
                SCOPED_TRACE(static_cast<int>(mask));
                spec.mask = mask;
                expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
                    spec, BF16_TOLERANCE, RdnaFamily::PREFILL);
            }
        }
    }
}

// AIW serves head-major packed Q/K/V/O compact (D=64 and head-pad D=7) and with seqused_k (D=64).
TEST(TestGpuFlydslSdpaAiwDispatch, ServesHeadMajorPackedOperandsDirectAndHeadPadded)
{
    SKIP_IF_NO_DEVICES();
    for(const int64_t headDim : {int64_t{64}, int64_t{7}})
    {
        SCOPED_TRACE("compact D=" + std::to_string(headDim));
        auto spec = headMajorLse(sdpaGappedOriginsSpec(headDim, {}));
        spec.layout = SdpaLayout::BHSD;
        spec.paddingMask = false;
        spec.seqLensQ.clear();
        spec.seqLensKv.clear();
        for(const auto mask : RDNA_PACKED_MASKS)
        {
            SCOPED_TRACE(static_cast<int>(mask));
            spec.mask = mask;
            expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
                spec, BF16_TOLERANCE, RdnaFamily::AIW);
        }
    }
    {
        SCOPED_TRACE("seqused_k D=64");
        auto spec = headMajorLse(sdpaGappedOriginsSpec(64, {}));
        spec.layout = SdpaLayout::BHSD;
        spec.omitSeqLenQ = true;
        for(const auto mask : RDNA_PACKED_MASKS)
        {
            SCOPED_TRACE(static_cast<int>(mask));
            spec.mask = mask;
            expectSdpaMatchesReference<hipdnn_data_sdk::types::bfloat16>(
                spec, BF16_TOLERANCE, RdnaFamily::AIW);
        }
    }
}

// ---------------------------------------------------------------------------
// Unified forward varlen ABI and aiw per-sequence varlen matcher coverage
// ---------------------------------------------------------------------------

TEST(TestFlydslSdpaRdnaGraphMatch, BindsFiveTablesArbitraryMultipliersAndCuSeqLen)
{
    constexpr int64_t Q_TAB = 910;
    constexpr int64_t K_TAB = 911;
    constexpr int64_t V_TAB = 912;
    constexpr int64_t O_TAB = 913;
    constexpr int64_t S_TAB = 914;
    auto spec = packedSpec();
    spec.stats = SdpaStats::LSE;
    using hipdnn_flatbuffers_sdk::data_objects::GetGraph;
    using hipdnn_flatbuffers_sdk::data_objects::Graph;
    using hipdnn_flatbuffers_sdk::data_objects::GraphT;
    using hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT;
    const auto built = buildFlydslSdpaRdnaGraph(spec);
    const std::unique_ptr<GraphT> graph(GetGraph(built.GetBufferPointer())->UnPack());
    const auto addTable = [&](int64_t uid, const char* name) {
        auto t = std::make_unique<TensorAttributesT>();
        t->uid = uid;
        t->name = name;
        t->data_type = DataType::INT32;
        t->dims = {3, 1, 1, 1};
        t->strides = {1, 1, 1, 1};
        t->alignment = 4;
        graph->tensors.push_back(std::move(t));
    };
    addTable(Q_TAB, "q_tab");
    addTable(K_TAB, "k_tab");
    addTable(V_TAB, "v_tab");
    addTable(O_TAB, "o_tab");
    addTable(S_TAB, "s_tab");
    for(auto& tensor : graph->tensors)
    {
        if(tensor == nullptr)
        {
            continue;
        }
        if(tensor->uid == FLYDSL_SDPA_RDNA_Q_UID)
        {
            tensor->ragged_offset_tensor_uid = Q_TAB;
            tensor->ragged_offset_multiplier = 1;
        }
        else if(tensor->uid == FLYDSL_SDPA_RDNA_K_UID)
        {
            tensor->ragged_offset_tensor_uid = K_TAB;
            tensor->ragged_offset_multiplier = flydsl_sdpa::INT32_LIMIT + 1;
        }
        else if(tensor->uid == FLYDSL_SDPA_RDNA_V_UID)
        {
            tensor->ragged_offset_tensor_uid = V_TAB;
            tensor->ragged_offset_multiplier = 7;
        }
        else if(tensor->uid == FLYDSL_SDPA_RDNA_O_UID)
        {
            tensor->ragged_offset_tensor_uid = O_TAB;
            tensor->ragged_offset_multiplier = 1;
        }
        else if(tensor->uid == FLYDSL_SDPA_RDNA_STATS_UID)
        {
            tensor->ragged_offset_tensor_uid = S_TAB;
            tensor->ragged_offset_multiplier = 1;
        }
    }
    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(Graph::Pack(builder, graph.get()));
    const GraphFixture fixture(std::move(builder));
    for(const auto* engine : {&FLYDSL_SDPA_RDNA, &FLYDSL_SDPA_AIW})
    {
        const auto bound = matchesGraph(*engine, fixture.context());
        ASSERT_TRUE(bound.has_value()) << engine->engineName;
        const auto binding = flydsl_sdpa_rdna::flydslSdpaRdnaBinding(*bound);
        EXPECT_EQ(binding.raggedOffsetQ, Q_TAB);
        EXPECT_EQ(binding.raggedOffsetK, K_TAB);
        EXPECT_EQ(binding.raggedOffsetV, V_TAB);
        EXPECT_EQ(binding.raggedOffsetO, O_TAB);
        EXPECT_EQ(binding.raggedOffsetStats, S_TAB);
        EXPECT_EQ(binding.mulQ, 1);
        EXPECT_EQ(binding.mulK, flydsl_sdpa::INT32_LIMIT + 1);
        EXPECT_EQ(binding.mulV, 7);
    }
}

TEST(TestFlydslSdpaRdnaGraphMatch, ServesCuSeqLenFormsOnPrefillAndAiwAndDeclinesOnDecode)
{
    const auto buildCu = [](bool packed, bool cuQ, bool cuKv, bool seqQ, bool seqKv) {
        auto spec = packed ? packedSpec() : SdpaGraphSpec{};
        spec.batch = 2;
        using hipdnn_flatbuffers_sdk::data_objects::GetGraph;
        using hipdnn_flatbuffers_sdk::data_objects::Graph;
        using hipdnn_flatbuffers_sdk::data_objects::GraphT;
        using hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT;
        const auto built = buildFlydslSdpaRdnaGraph(spec);
        const std::unique_ptr<GraphT> graph(GetGraph(built.GetBufferPointer())->UnPack());
        const auto addAux = [&](int64_t uid, const char* name, int64_t batchDim) {
            auto t = std::make_unique<TensorAttributesT>();
            t->uid = uid;
            t->name = name;
            t->data_type = DataType::INT32;
            t->dims = {batchDim, 1, 1, 1};
            t->strides = {1, 1, 1, 1};
            t->alignment = 4;
            graph->tensors.push_back(std::move(t));
        };
        if(cuQ)
        {
            addAux(920, "cu_q", 3);
        }
        if(cuKv)
        {
            addAux(921, "cu_kv", 3);
        }
        if(seqQ)
        {
            addAux(922, "seq_q", 2);
        }
        if(seqKv)
        {
            addAux(923, "seq_kv", 2);
        }
        for(auto& node : graph->nodes)
        {
            if(auto* sdpa = node->attributes.AsSdpaAttributes())
            {
                sdpa->padding_mask = true;
                sdpa->cu_seq_len_q_tensor_uid = cuQ ? std::optional<int64_t>{920} : std::nullopt;
                sdpa->cu_seq_len_kv_tensor_uid = cuKv ? std::optional<int64_t>{921} : std::nullopt;
                sdpa->seq_len_q_tensor_uid = seqQ ? std::optional<int64_t>{922} : std::nullopt;
                sdpa->seq_len_kv_tensor_uid = seqKv ? std::optional<int64_t>{923} : std::nullopt;
            }
        }
        flatbuffers::FlatBufferBuilder builder;
        builder.Finish(Graph::Pack(builder, graph.get()));
        return builder;
    };
    const auto decodeKernel
        = makeFlydslSdpaRdnaKernel("bf16", 64, 0, 16, 32, 1, 0, std::nullopt, 1);
    const auto aiwKernel = makeAiwKernel("bf16", 64, 0);
    for(const bool packed : {false, true})
    {
        for(const auto& [cuQ, cuKv, seqQ, seqKv] : std::vector<std::tuple<bool, bool, bool, bool>>{
                {true, true, false, false}, {true, false, false, true}, {false, true, true, false}})
        {
            const GraphFixture fixture(buildCu(packed, cuQ, cuKv, seqQ, seqKv));
            const auto rdnaBound = matchesGraph(FLYDSL_SDPA_RDNA, fixture.context());
            ASSERT_TRUE(rdnaBound.has_value());
            EXPECT_EQ(flydsl_sdpa_rdna::flydslSdpaRdnaBinding(*rdnaBound).queryCumulative, cuQ);
            EXPECT_EQ(flydsl_sdpa_rdna::flydslSdpaRdnaBinding(*rdnaBound).keyCumulative, cuKv);
            const auto aiwBound = matchesGraph(FLYDSL_SDPA_AIW, fixture.context());
            ASSERT_TRUE(aiwBound.has_value());
            EXPECT_TRUE(matchesKernel(FLYDSL_SDPA_AIW, fixture.context(), aiwKernel, *aiwBound));
            const auto decodeBound = matchesGraph(FLYDSL_SDPA_RDNA_DECODE, fixture.context());
            if(decodeBound.has_value())
            {
                EXPECT_FALSE(matchesKernel(
                    FLYDSL_SDPA_RDNA_DECODE, fixture.context(), decodeKernel, *decodeBound));
            }
        }
    }
    std::array<int32_t, 2> dummy = {0, 0};
    EXPECT_EQ(flydsl_sdpa::queryLengthsArgument(dummy.data(), 7, 7, /*queryCumulative=*/true),
              dummy.data());
}

TEST(TestFlydslSdpaRdnaZeroStrideBroadcast, AcceptsInputsAndDeclinesOutputsAndSequence)
{
    const auto matchesWithStrides = [](const std::vector<int64_t>& qStrides,
                                       const std::vector<int64_t>& kStrides,
                                       const std::vector<int64_t>& vStrides,
                                       const std::vector<int64_t>& oStrides) {
        SdpaGraphSpec spec;
        spec.batch = 2;
        spec.heads = 4;
        spec.kvHeads = 2;
        spec.seqLenQ = 16;
        spec.seqLenKv = 16;
        spec.headDim = 64;
        const auto buffer = buildFlydslSdpaRdnaGraph(spec);
        const auto graph
            = hipdnn_flatbuffers_sdk::data_objects::UnPackGraph(buffer.GetBufferPointer());
        for(auto& tensor : graph->tensors)
        {
            if(tensor->uid == FLYDSL_SDPA_RDNA_Q_UID)
            {
                tensor->strides = qStrides;
            }
            else if(tensor->uid == FLYDSL_SDPA_RDNA_K_UID)
            {
                tensor->strides = kStrides;
            }
            else if(tensor->uid == FLYDSL_SDPA_RDNA_V_UID)
            {
                tensor->strides = vStrides;
            }
            else if(tensor->uid == FLYDSL_SDPA_RDNA_O_UID)
            {
                tensor->strides = oStrides;
            }
        }
        flatbuffers::FlatBufferBuilder builder;
        builder.Finish(hipdnn_flatbuffers_sdk::data_objects::Graph::Pack(builder, graph.get()));
        return builder;
    };

    const auto expectAllEngines = [&](bool expected,
                                      const std::vector<int64_t>& qStrides,
                                      const std::vector<int64_t>& kStrides,
                                      const std::vector<int64_t>& vStrides,
                                      const std::vector<int64_t>& oStrides) {
        const GraphFixture fixture(matchesWithStrides(qStrides, kStrides, vStrides, oStrides));
        for(const auto* engine : RDNA_FAMILY_ENGINES)
        {
            EXPECT_EQ(matchesGraph(*engine, fixture.context()).has_value(), expected)
                << engine->engineName;
        }
    };

    const std::vector<int64_t> qDense{4096, 1024, 64, 1};
    const std::vector<int64_t> kvDense{2048, 1024, 64, 1};
    expectAllEngines(true, {0, 0, 64, 1}, {0, 0, 64, 1}, {0, 0, 64, 1}, qDense);
    expectAllEngines(false, {4096, 1024, 0, 1}, kvDense, kvDense, qDense);
    expectAllEngines(false, qDense, {2048, 1024, 0, 1}, kvDense, qDense);
    expectAllEngines(false, qDense, kvDense, {2048, 1024, 0, 1}, qDense);
    expectAllEngines(false, qDense, kvDense, kvDense, {0, 1024, 64, 1});
    expectAllEngines(false, qDense, kvDense, kvDense, {4096, 0, 64, 1});
    expectAllEngines(false, {4096, -1, 64, 1}, kvDense, kvDense, qDense);
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_FLYDSL
