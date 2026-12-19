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
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <gtest/gtest.h>

#include <hip/hip_runtime_api.h>

#include <hipdnn_data_sdk/types/Bfloat16.hpp>
#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_plugin_sdk/EnginePluginApi.h>
#include <hipdnn_plugin_sdk/PluginApi.h>
#include <hipdnn_plugin_sdk/PluginApiDataTypes.h>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/interfaces/IPlan.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>
#include <hipdnn_test_sdk/utilities/MockEngineConfig.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "core/Container.hpp"
#include "core/Context.hpp"
#include "core/Handle.hpp"
// packedArchDeviceProperties() and reportUnstaged(): a device case that finds nothing staged
// fails on an arch this build ships the op for, and skips elsewhere.
#include "engines/kernel_ingestor_engine/packs/FlydslNormDeviceTestSupport.hpp"
// candidateGrid(): the launch's column slices, a host computation the device cases cannot
// tell apart when every slice is launched.
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaCdnaCommon.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaCpuReferenceTestSupport.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaDropout.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaObjectTestSupport.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaPhiloxOracle.hpp"
// The SDPA graph builder: plain hipDNN graph construction, shared with the RDNA suites.
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaRdnaTestGraphs.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaRngDump.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaRngDumpTestSupport.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaShared.hpp"
#include "tests/engines/kernel_ingestor_engine/EmptyDescriptorTree.hpp"

/**
 * @file TestFlydslSdpaCdnaEngine.cpp
 * @brief The hipkernel:flydsl_sdpa_cdna pack's seams: what its graph matcher accepts and
 *        declines, what it binds, which candidate a graph selects, and real launches of
 *        the staged gfx90a/gfx942/gfx950 objects checked against a host reference.
 *
 * The CDNA objects bake the dtype, head_dim (or a head-dim bucket), the causal flag and,
 * on the dual-wave kernel, the diagonal; head counts, lengths and strides are kernel
 * arguments, each within the 32-bit bounds the decline cases pin one by one. A GPU case that finds no object staged fails on a device
 * this build ships the CDNA ops for (HIPKERNELPROVIDER_FLYDSL_ARCHS_sdpa_cdna*), and skips
 * on any other.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{

using namespace hipdnn_plugin_sdk::ingestor;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using hipdnn_flatbuffers_sdk::data_objects::DataType;

// Restated rather than shared with the pack, so a rename on either side fails here.
constexpr PackSymbols FLYDSL_SDPA_CDNA{"hipkernel:flydsl_sdpa_cdna",
                                       "hipkernel.flydsl_sdpa_cdna.graph_match",
                                       "",
                                       "hipkernel.flydsl_sdpa_cdna.kernel_match",
                                       "hipkernel.flydsl_sdpa_cdna.score",
                                       "hipkernel.flydsl_sdpa_cdna.dispatch",
                                       "flydsl_sdpa_cdna.q.uid",
                                       "flydsl_sdpa_cdna.k.uid",
                                       "flydsl_sdpa_cdna.o.uid"};
/// The other two CDNA kernel families' engines, which share the generic engine's graph
/// matcher and bound tokens.
constexpr PackSymbols FLYDSL_SDPA_CDNA_DUALWAVE{"hipkernel:flydsl_sdpa_cdna_dualwave",
                                                "hipkernel.flydsl_sdpa_cdna_dualwave.graph_match",
                                                "",
                                                "hipkernel.flydsl_sdpa_cdna_dualwave.kernel_match",
                                                "hipkernel.flydsl_sdpa_cdna_dualwave.score",
                                                "hipkernel.flydsl_sdpa_cdna_dualwave.dispatch",
                                                "flydsl_sdpa_cdna.q.uid",
                                                "flydsl_sdpa_cdna.k.uid",
                                                "flydsl_sdpa_cdna.o.uid"};
constexpr PackSymbols FLYDSL_SDPA_CDNA_DECODE{"hipkernel:flydsl_sdpa_cdna_decode",
                                              "hipkernel.flydsl_sdpa_cdna_decode.graph_match",
                                              "",
                                              "hipkernel.flydsl_sdpa_cdna_decode.kernel_match",
                                              "hipkernel.flydsl_sdpa_cdna_decode.score",
                                              "hipkernel.flydsl_sdpa_cdna_decode.dispatch",
                                              "flydsl_sdpa_cdna.q.uid",
                                              "flydsl_sdpa_cdna.k.uid",
                                              "flydsl_sdpa_cdna.o.uid"};

/// The engine a kernel belongs to, read from its instance name -- `sdpa_cdna_dualwave_...`,
/// `sdpa_cdna_decode_...` or `sdpa_cdna_...` -- as the staged objects' names and the ones
/// makeCdnaKernel gives both spell it.
const PackSymbols& cdnaEngineFor(const KernelDefinition& kernel)
{
    if(kernel.name.rfind("sdpa_cdna_dualwave_", 0) == 0)
    {
        return FLYDSL_SDPA_CDNA_DUALWAVE;
    }
    if(kernel.name.rfind("sdpa_cdna_decode_", 0) == 0)
    {
        return FLYDSL_SDPA_CDNA_DECODE;
    }
    return FLYDSL_SDPA_CDNA;
}

/// A metadata field of type @p T, or nullptr when absent or of another type.
template <typename T>
const T* tryGetMetadataField(const MetadataValues& values, const char* field)
{
    const auto it = values.find(std::string(field));
    return it == values.end() ? nullptr : std::get_if<T>(&it->second);
}

constexpr const char* CDNA_CAUSAL_TOKEN = "flydsl_sdpa_cdna.causal";
constexpr const char* CDNA_SCALE_SOURCE_TOKEN = "flydsl_sdpa_cdna.scale_source";
constexpr const char* CDNA_SCALE_TOKEN = "flydsl_sdpa_cdna.scale";
constexpr const char* CDNA_STATS_TOKEN = "flydsl_sdpa_cdna.stats.uid";
constexpr const char* CDNA_DIAG_OFFSET_TOKEN = "flydsl_sdpa_cdna.diag_offset";
constexpr const char* CDNA_WINDOW_TOKEN = "flydsl_sdpa_cdna.window_lo";
constexpr const char* CDNA_SINK_STRIDE_TOKEN = "flydsl_sdpa_cdna.sink.stride";
constexpr const char* CDNA_SINK_FLOAT_TOKEN = "flydsl_sdpa_cdna.sink.float";
constexpr int64_t CDNA_NO_WINDOW = -(int64_t{1} << 30);

constexpr const char* CDNA_DTYPE_FIELD = "dtype";
constexpr const char* CDNA_HEAD_DIM_FIELD = "head_dim";
constexpr const char* CDNA_CAUSAL_FIELD = "causal";
constexpr const char* CDNA_BLOCK_M_FIELD = "block_m";
constexpr const char* CDNA_KV_ALIGN_FIELD = "kv_align";
constexpr const char* CDNA_ANY_DIAGONAL_FIELD = "any_diagonal";
constexpr const char* CDNA_HAS_BIAS_FIELD = "has_bias";
constexpr const char* CDNA_HEAD_DIM_V_FIELD = "head_dim_v";
constexpr const char* CDNA_QK_MASK_FIELD = "qk_mask";
constexpr const char* CDNA_MERGE_SYMBOL_FIELD = "merge_symbol";
constexpr const char* CDNA_PREFER_FEATURE_FIELD = "prefer_feature";
constexpr const char* CDNA_PREFER_MIN_FIELD = "prefer_min";
constexpr const char* CDNA_PREFER_MAX_FIELD = "prefer_max";
constexpr const char* CDNA_BIAS_TOKEN = "flydsl_sdpa_cdna.bias.uid";
constexpr const char* CDNA_BIAS_KSTRIDED_FIELD = "bias_kstrided";
constexpr const char* CDNA_HAS_DROPOUT_FIELD = "has_dropout";
constexpr const char* CDNA_V_MASK_FIELD = "v_mask";

/// The model shape the first CDNA objects are built for.
SdpaGraphSpec cdnaSpec()
{
    SdpaGraphSpec spec;
    spec.batch = 1;
    spec.heads = 32;
    spec.kvHeads = 8;
    spec.seqLenQ = 256;
    spec.seqLenKv = 256;
    spec.headDim = 128;
    spec.scaleKind = SdpaScale::ABSENT;
    return spec;
}

/// The standard tier's model shape: cdnaSpec() with a quarter of the heads (the GQA group of 4
/// stays), which cuts the CPU reference 4x.
SdpaGraphSpec cdnaStandardSpec()
{
    auto spec = cdnaSpec();
    spec.heads = 8;
    spec.kvHeads = 2;
    return spec;
}

/// The model shape padded, cuDNN's way: two batches, each with its own query and key
/// lengths (vendored-kernel modification 32).
SdpaGraphSpec cdnaPaddedSpec()
{
    auto spec = cdnaSpec();
    spec.batch = 2;
    setPadding(spec, {256, 100}, {256, 77});
    return spec;
}

/// A kernel carrying exactly the metadata its family's KMD declares: "dualwave", "generic"
/// (prefill) or "decode" (the generic kernel's split-KV objects). Each family's knobs that
/// hold one value across it are not in its KMD, so not here.
KernelDefinition makeCdnaKernel(const std::string& family = "dualwave",
                                int64_t headDim = 128,
                                int64_t causal = 0,
                                const std::string& dtype = "bf16",
                                int64_t blockM = 256,
                                int64_t kvAlign = 0,
                                int64_t anyDiagonal = 1,
                                int64_t hasBias = 0,
                                std::optional<int64_t> headDimV = std::nullopt,
                                int64_t qkMask = 0,
                                int64_t vMask = 0)
{
    KernelDefinition kernel;
    kernel.name
        = (family == "generic" ? std::string("sdpa_cdna_") : "sdpa_cdna_" + family + "_") + dtype;
    kernel.metadata = {{CDNA_DTYPE_FIELD, dtype},
                       {CDNA_HEAD_DIM_FIELD, headDim},
                       {CDNA_CAUSAL_FIELD, causal},
                       {CDNA_BLOCK_M_FIELD, blockM},
                       {CDNA_HAS_BIAS_FIELD, hasBias},
                       {CDNA_HEAD_DIM_V_FIELD, headDimV.value_or(headDim)},
                       {"has_sink", int64_t{0}}};
    if(family == "dualwave")
    {
        kernel.metadata[CDNA_ANY_DIAGONAL_FIELD] = anyDiagonal;
        kernel.metadata[CDNA_QK_MASK_FIELD] = qkMask;
    }
    else
    {
        kernel.metadata[CDNA_QK_MASK_FIELD] = qkMask;
        kernel.metadata["dv_split"] = int64_t{1};
    }
    if(family == "generic")
    {
        kernel.metadata[CDNA_KV_ALIGN_FIELD] = kvAlign;
        kernel.metadata[CDNA_BIAS_KSTRIDED_FIELD] = int64_t{0};
        kernel.metadata[CDNA_HAS_DROPOUT_FIELD] = int64_t{0};
        kernel.metadata[CDNA_V_MASK_FIELD] = vMask;
    }
    if(family == "decode")
    {
        kernel.metadata[CDNA_MERGE_SYMBOL_FIELD] = std::string("flash_attn_generic_merge_kernel_1");
    }
    kernel.priority = 100;
    return kernel;
}

/// The kernel matcher and score of @p kernel's own engine.
bool matchesCdnaKernel(const MatchContext& context,
                       const KernelDefinition& kernel,
                       const BoundTokens& bound)
{
    return matchesKernel(cdnaEngineFor(kernel), context, kernel, bound);
}

double scoreCdnaKernel(const MatchContext& context, const KernelDefinition& kernel)
{
    return scoreKernel(cdnaEngineFor(kernel), context, kernel);
}

std::optional<BoundTokens> cdnaGraphMatch(const SdpaGraphSpec& spec)
{
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    return matchesGraph(FLYDSL_SDPA_CDNA, fixture.context());
}

// ---------------------------------------------------------------------------
// graph_match
// ---------------------------------------------------------------------------

struct CdnaCase
{
    std::string name;
    SdpaGraphSpec spec;
};

class TestFlydslSdpaCdnaGraphAccepts : public ::testing::TestWithParam<CdnaCase>
{
};

TEST_P(TestFlydslSdpaCdnaGraphAccepts, BindsTheGraph)
{
    EXPECT_TRUE(cdnaGraphMatch(GetParam().spec).has_value());
}

std::vector<CdnaCase> acceptedCases()
{
    std::vector<CdnaCase> cases;
    cases.push_back({"NonCausal", cdnaSpec()});
    // An attention sink per query head, rank 1 and rank 4.
    auto sink = cdnaSpec();
    sink.withSink = true;
    cases.push_back({"AttentionSink", sink});
    sink.sinkRank4 = true;
    cases.push_back({"AttentionSinkRank4", sink});
    // The sink is FLOAT, cuDNN's and hipDNN's dtype (SEM-022; vendored-kernel modification
    // 36), strided across heads too.
    sink.sinkRank4 = false;
    sink.sinkHeadStride = 3;
    cases.push_back({"SinkStridedAcrossHeads", sink});
    // The int32 offset bound counts 16-bit halves, two a FLOAT element: 2^24 per head over 64
    // heads stays inside it, 2^25 declines.
    auto limitSink = cdnaSpec();
    limitSink.withSink = true;
    limitSink.headDim = 64;
    limitSink.heads = 64;
    limitSink.kvHeads = 8;
    limitSink.sinkHeadStride = int64_t{1} << 24;
    cases.push_back({"SinkHeadOffsetsAtTheInt32Limit", limitSink});
    // A 16-bit sink in the query's dtype (vendored-kernel modification 41's sink_on 1): one
    // half an element, so the same bound is 2^25 per head over 64 heads.
    auto querySink = cdnaSpec();
    querySink.withSink = true;
    querySink.sinkDataType = querySink.dataType;
    cases.push_back({"SinkInTheQueryDtype", querySink});
    querySink.sinkRank4 = true;
    cases.push_back({"SinkInTheQueryDtypeRank4", querySink});
    querySink.sinkRank4 = false;
    querySink.sinkHeadStride = 3;
    cases.push_back({"SinkInTheQueryDtypeStridedAcrossHeads", querySink});
    auto limitQuerySink = limitSink;
    limitQuerySink.sinkDataType = limitQuerySink.dataType;
    limitQuerySink.sinkHeadStride = int64_t{1} << 25;
    cases.push_back({"SinkInTheQueryDtypeHeadOffsetsAtTheInt32Limit", limitQuerySink});
    // Multi-head latent attention, un-absorbed: V narrower than Q and K.
    auto mla = cdnaSpec();
    mla.headDim = 192;
    mla.valueHeadDim = 128;
    cases.push_back({"ValueHeadDimNarrower", mla});
    // V wider than Q and K: a pair bucket's (vendored-kernel modification 40), or an object
    // whose V width is baked over a runtime Q/K bucket.
    auto wideV = cdnaSpec();
    wideV.valueHeadDim = 256;
    cases.push_back({"ValueHeadDimWider", wideV});
    auto topLeft = cdnaSpec();
    topLeft.mask = SdpaMask::TOP_LEFT_CAUSAL;
    cases.push_back({"TopLeftCausal", topLeft});
    auto bottomRight = cdnaSpec();
    bottomRight.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    cases.push_back({"BottomRightCausal", bottomRight});
    auto scaleValue = cdnaSpec();
    scaleValue.scaleKind = SdpaScale::VALUE;
    scaleValue.scale = 0.125F;
    cases.push_back({"ScaleValue", scaleValue});
    auto constantScale = cdnaSpec();
    constantScale.scaleKind = SdpaScale::CONSTANT_TENSOR;
    cases.push_back({"ConstantScaleTensor", constantScale});
    auto runtimeScale = cdnaSpec();
    runtimeScale.scaleKind = SdpaScale::RUNTIME_TENSOR;
    cases.push_back({"RuntimeScaleTensor", runtimeScale});
    // Every value a field can take that the kernels do handle, beside the declines.
    for(const auto computeType : {DataType::UNSET, DataType::HALF, DataType::BFLOAT16})
    {
        auto compute = cdnaSpec();
        compute.computeDataType = computeType;
        cases.push_back({std::string("ComputeType") + EnumNameDataType(computeType), compute});
    }
    auto wideAlignment = cdnaSpec();
    for(const auto uid : {FLYDSL_SDPA_RDNA_Q_UID,
                          FLYDSL_SDPA_RDNA_K_UID,
                          FLYDSL_SDPA_RDNA_V_UID,
                          FLYDSL_SDPA_RDNA_O_UID})
    {
        wideAlignment.alignment[uid] = 256;
    }
    cases.push_back({"OperandsAlignedTo256", wideAlignment});
    auto statsUnset = cdnaSpec();
    statsUnset.stats = SdpaStats::LSE;
    statsUnset.generateStats = std::nullopt;
    cases.push_back({"StatsTensorWithGenerateStatsUnset", statsUnset});
    auto rank4Scale = cdnaSpec();
    rank4Scale.scaleKind = SdpaScale::RUNTIME_TENSOR;
    rank4Scale.scaleDims = {1, 1, 1, 1};
    cases.push_back({"ScaleTensorOfRankFour", rank4Scale});
    auto batched = cdnaSpec();
    batched.batch = 3;
    batched.seqLenQ = 333;
    batched.seqLenKv = 333;
    cases.push_back({"BatchedWithARaggedTail", batched});
    auto mha = cdnaSpec();
    mha.kvHeads = 32;
    cases.push_back({"Mha", mha});
    auto stats = cdnaSpec();
    stats.stats = SdpaStats::LSE;
    cases.push_back({"SoftmaxStats", stats});
    auto bhsd = cdnaSpec();
    bhsd.layout = SdpaLayout::BHSD;
    cases.push_back({"BhsdLayout", bhsd});
    // V with its own layout, and an LSE laid out [B, Sq, H].
    auto vOwn = cdnaSpec();
    vOwn.valueLayout = SdpaLayout::BHSD;
    cases.push_back({"ValueInItsOwnLayout", vOwn});
    auto statsStrided = cdnaSpec();
    statsStrided.stats = SdpaStats::LSE;
    statsStrided.statsSequenceMajor = true;
    cases.push_back({"SequenceMajorStats", statsStrided});
    auto bias = cdnaSpec();
    bias.withBias = true;
    bias.biasDataType = DataType::BFLOAT16;
    cases.push_back({"BiasInTheQueryDtype", bias});
    auto fullBias = bias;
    fullBias.biasDims = {1, 32, 256, 256};
    cases.push_back({"BiasPerHead", fullBias});
    auto paddingMask = bias;
    paddingMask.batch = 2;
    paddingMask.biasDims = {2, 1, 1, 256};
    cases.push_back({"BiasBroadcastOverHeadsAndQueries", paddingMask});
    // Biases only the strided bias objects read (vendored-kernel modification 31).
    auto f32Bias = cdnaSpec();
    f32Bias.withBias = true;
    f32Bias.biasDataType = DataType::FLOAT;
    cases.push_back({"BiasInF32", f32Bias});
    auto keyBroadcast = bias;
    keyBroadcast.biasDims = {1, 1, 256, 1};
    cases.push_back({"BiasBroadcastAlongTheKeys", keyBroadcast});
    auto expanded = bias;
    expanded.batch = 2;
    expanded.biasDims = {2, 32, 256, 256};
    expanded.biasStrides = {256, 0, 0, 1};
    cases.push_back({"BiasExpandedWithStrideZero", expanded});
    auto unaligned = bias;
    unaligned.seqLenQ = 333;
    unaligned.seqLenKv = 333;
    cases.push_back({"BiasRowsNotSixteenByteAligned", unaligned});
    auto biasTail = bias;
    biasTail.seqLenKv = 333;
    biasTail.biasDims = {1, 1, 256, 333};
    biasTail.biasStrides = {86016, 86016, 336, 1};
    cases.push_back({"BiasOverAKeyLengthNotAMultipleOfFour", biasTail});
    auto overlapping = bias;
    overlapping.biasDims = {1, 1, 256, 256};
    overlapping.biasStrides = {2048, 2048, 8, 1};
    cases.push_back({"BiasRowsOverlapping", overlapping});
    // A bias at a head dim only the bucket objects serve, and a bias with a sink.
    auto bucketBias = bias;
    bucketBias.headDim = 96;
    cases.push_back({"BiasAtABucketHeadDim", bucketBias});
    auto biasSink = bias;
    biasSink.withSink = true;
    cases.push_back({"BiasWithASink", biasSink});
    auto packed = cdnaSpec();
    packed.kvHeads = 32;
    packed.packedQkv = true;
    cases.push_back({"PackedQkv", packed});
    auto cross = cdnaSpec();
    cross.seqLenKv = 512;
    cases.push_back({"UnequalSequenceLengths", cross});
    auto chunked = cdnaSpec();
    chunked.mask = SdpaMask::TOP_LEFT_CAUSAL;
    chunked.seqLenQ = 256;
    chunked.seqLenKv = 1024;
    cases.push_back({"TopLeftCausalWithFewerQueriesThanKeys", chunked});
    auto crossCausal = cdnaSpec();
    crossCausal.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    crossCausal.seqLenQ = 1024;
    crossCausal.seqLenKv = 256;
    cases.push_back({"BottomRightCausalWithMoreQueriesThanKeys", crossCausal});
    auto band = cdnaSpec();
    band.mask = SdpaMask::TOP_LEFT_CAUSAL;
    band.seqLenQ = 256;
    band.seqLenKv = 1024;
    band.rightBound = 100;
    cases.push_back({"TopLeftBandInsideTheKeys", band});
    // Diagonals that pass the keys (vendored-kernel modification 30): the last rows see
    // every key.
    auto topLeftOverflow = cdnaSpec();
    topLeftOverflow.mask = SdpaMask::TOP_LEFT_CAUSAL;
    topLeftOverflow.seqLenQ = 512;
    topLeftOverflow.seqLenKv = 256;
    cases.push_back({"TopLeftCausalWithMoreQueriesThanKeys", topLeftOverflow});
    auto bottomRightBand = cdnaSpec();
    bottomRightBand.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    bottomRightBand.rightBound = 8;
    cases.push_back({"BottomRightBandPastTheKeys", bottomRightBand});
    auto wideBand = cdnaSpec();
    wideBand.mask = SdpaMask::TOP_LEFT_CAUSAL;
    wideBand.rightBound = 16;
    cases.push_back({"TopLeftBandPastTheKeys", wideBand});
    // A right bound at the largest value: stored as Skv - 1, without overflowing.
    auto hugeRight = cdnaSpec();
    hugeRight.mask = SdpaMask::TOP_LEFT_CAUSAL;
    hugeRight.rightBound = std::numeric_limits<int64_t>::max();
    cases.push_back({"LargestRightBound", hugeRight});
    auto window = cdnaSpec();
    window.mask = SdpaMask::SLIDING_WINDOW;
    cases.push_back({"SlidingWindow", window});
    auto bottomRightWindow = cdnaSpec();
    bottomRightWindow.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    bottomRightWindow.seqLenQ = 64;
    bottomRightWindow.seqLenKv = 1024;
    bottomRightWindow.leftBound = 128;
    cases.push_back({"BottomRightSlidingWindow", bottomRightWindow});
    // The deprecated booleans alone, or with the right bound they imply.
    auto deprecated = cdnaSpec();
    deprecated.deprecatedCausalTopLeft = true;
    cases.push_back({"DeprecatedTopLeftCausal", deprecated});
    auto deprecatedBottomRight = cdnaSpec();
    deprecatedBottomRight.deprecatedCausalBottomRight = true;
    deprecatedBottomRight.rightBound = 0;
    deprecatedBottomRight.seqLenQ = 64;
    cases.push_back({"DeprecatedBottomRightCausalWithItsOwnRightBound", deprecatedBottomRight});
    // A deprecated boolean with a left_bound keeps the window (gpt-oss SWA graphs).
    auto deprecatedWindow = cdnaSpec();
    deprecatedWindow.deprecatedCausalBottomRight = true;
    deprecatedWindow.leftBound = 32;
    cases.push_back({"DeprecatedCausalWithAWindow", deprecatedWindow});
    // A window wider than any row reaches hides nothing; the bound is compared, never
    // subtracted, so even the largest one is no overflow.
    auto wideWindow = cdnaSpec();
    wideWindow.mask = SdpaMask::TOP_LEFT_CAUSAL;
    wideWindow.leftBound = std::numeric_limits<int64_t>::max();
    cases.push_back({"LargestLeftBound", wideWindow});
    // A left bound with no right one: a window whose diagonal passes every key, served by
    // the causal objects at either alignment, padded too; one wider than any row reaches binds
    // as no mask.
    for(const bool leftOnlyBottomRight : {false, true})
    {
        auto leftOnly = cdnaSpec();
        leftOnly.leftBound = 64;
        if(leftOnlyBottomRight)
        {
            leftOnly.diagonalAlignment
                = hipdnn_flatbuffers_sdk::data_objects::DiagonalAlignment::BOTTOM_RIGHT;
        }
        cases.push_back(
            {leftOnlyBottomRight ? "BottomRightLeftOnlyWindow" : "TopLeftLeftOnlyWindow",
             leftOnly});
    }
    auto paddedLeftOnly = cdnaPaddedSpec();
    paddedLeftOnly.diagonalAlignment
        = hipdnn_flatbuffers_sdk::data_objects::DiagonalAlignment::BOTTOM_RIGHT;
    paddedLeftOnly.leftBound = 32;
    cases.push_back({"PaddedBottomRightLeftOnlyWindow", paddedLeftOnly});
    // V with a head count of its own: fewer, more, one, Q's, and with one K head.
    for(const auto& [name, kvHeads, valueHeads] :
        {std::tuple<const char*, int64_t, int64_t>{"ValueHeadsFewerThanKeyHeads", 8, 4},
         std::tuple<const char*, int64_t, int64_t>{"ValueHeadsMoreThanKeyHeads", 8, 16},
         std::tuple<const char*, int64_t, int64_t>{"OneValueHead", 8, 1},
         std::tuple<const char*, int64_t, int64_t>{"OneKeyHeadManyValueHeads", 1, 8},
         std::tuple<const char*, int64_t, int64_t>{"ValueHeadsAsManyAsQueryHeads", 8, 32}})
    {
        auto spec = cdnaSpec();
        spec.kvHeads = kvHeads;
        spec.valueHeads = valueHeads;
        cases.push_back({name, spec});
    }
    auto everyKeyLeftOnly = cdnaSpec();
    everyKeyLeftOnly.leftBound = std::numeric_limits<int64_t>::max();
    cases.push_back({"LeftOnlyWindowWiderThanEveryRow", everyKeyLeftOnly});
    // A dropout probability of 0 is the undropped result every object computes, with or
    // without its seed and offset, as on the RDNA engines (FlydslSdpaDropout.hpp).
    auto noDrop = cdnaSpec();
    noDrop.dropoutProbability = 0.0F;
    cases.push_back({"DropoutProbabilityZero", noDrop});
    auto noDropSeeded = cdnaSpec();
    setDropout(noDropSeeded, 0.0F);
    cases.push_back({"DropoutProbabilityZeroWithASeedAndAnOffset", noDropSeeded});
    // Padding: each batch's own query and key lengths (vendored-kernel modification 32),
    // under every mask, with a bias, a sink and the LSE, and without padding_mask as hipDNN's
    // references read them (their SEM-008).
    cases.push_back({"PaddedSequences", cdnaPaddedSpec()});
    auto paddedNoSwitch = cdnaPaddedSpec();
    paddedNoSwitch.paddingMask = false;
    cases.push_back({"PaddedSequencesWithoutThePaddingMask", paddedNoSwitch});
    for(const auto mask : {SdpaMask::TOP_LEFT_CAUSAL, SdpaMask::BOTTOM_RIGHT_CAUSAL})
    {
        auto paddedCausal = cdnaPaddedSpec();
        paddedCausal.mask = mask;
        cases.push_back(
            {mask == SdpaMask::TOP_LEFT_CAUSAL ? "PaddedTopLeftCausal" : "PaddedBottomRightCausal",
             paddedCausal});
    }
    auto paddedWindow = cdnaPaddedSpec();
    paddedWindow.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    paddedWindow.leftBound = 32;
    cases.push_back({"PaddedBottomRightWindow", paddedWindow});
    auto paddedEverything = cdnaPaddedSpec();
    paddedEverything.withBias = true;
    paddedEverything.biasDataType = paddedEverything.dataType;
    paddedEverything.withSink = true;
    paddedEverything.stats = SdpaStats::LSE;
    cases.push_back({"PaddedWithABiasASinkAndTheLse", paddedEverything});
    return cases;
}

INSTANTIATE_TEST_SUITE_P(,
                         TestFlydslSdpaCdnaGraphAccepts,
                         ::testing::ValuesIn(acceptedCases()),
                         [](const auto& info) { return info.param.name; });

// Every field, each value no kernel handles declined by all three engines sharing the matcher.
class TestFlydslSdpaCdnaFieldDeclines : public ::testing::TestWithParam<SdpaFieldDecline>
{
};

TEST_P(TestFlydslSdpaCdnaFieldDeclines, DeclinesTheField)
{
    auto spec = cdnaSpec();
    ASSERT_TRUE(cdnaGraphMatch(spec).has_value())
        << "the spec the case edits must be accepted on its own";
    if(GetParam().control)
    {
        auto control = spec;
        GetParam().control(control);
        ASSERT_TRUE(cdnaGraphMatch(control).has_value())
            << "the case's feature without its defect must be accepted";
    }
    GetParam().apply(spec);
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    for(const auto* engine :
        {&FLYDSL_SDPA_CDNA, &FLYDSL_SDPA_CDNA_DUALWAVE, &FLYDSL_SDPA_CDNA_DECODE})
    {
        EXPECT_FALSE(matchesGraph(*engine, fixture.context()).has_value()) << engine->engineName;
    }
}

/// The shared table without the f32 case: the generic CDNA objects serve f32 graphs
/// (vendored-kernel modification 35; TestFlydslSdpaCdnaF32Graph), which every other family
/// declines.
std::vector<SdpaFieldDecline> cdnaFieldDeclines()
{
    auto cases = sdpaFieldDeclines();
    cases.erase(std::remove_if(cases.begin(),
                               cases.end(),
                               [](const SdpaFieldDecline& c) { return c.name == "Fp32"; }),
                cases.end());
    return cases;
}

INSTANTIATE_TEST_SUITE_P(,
                         TestFlydslSdpaCdnaFieldDeclines,
                         ::testing::ValuesIn(cdnaFieldDeclines()),
                         [](const auto& info) { return info.param.name; });

// Q, K, V, O, the bias, the LSE and the sink, each a host scalar where the kernel reads a
// device pointer.
INSTANTIATE_TEST_SUITE_P(PassByValue,
                         TestFlydslSdpaCdnaFieldDeclines,
                         ::testing::ValuesIn(sdpaPassByValueDeclines()),
                         [](const auto& info) { return info.param.name; });

/// 2^31: one past the largest 32-bit kernel argument.
constexpr int64_t TWO_POW_31 = int64_t{1} << 31;

/// The CDNA matcher's own bounds on strides, extents and the bias and LSE layouts, one case
/// per bound, each beside a control just inside it. These graphs need only dims and
/// strides: nothing is allocated.
std::vector<SdpaFieldDecline> cdnaBoundDeclines()
{
    std::vector<SdpaFieldDecline> cases;
    const auto edit = [&cases](std::string name,
                               std::function<void(SdpaGraphSpec&)> apply,
                               std::function<void(SdpaGraphSpec&)> control) {
        cases.push_back({std::move(name), std::move(apply), std::move(control)});
    };
    // Operand strides: each a 32-bit kernel argument and a multiple of the 8-element vector,
    // and each (batch, head) slice one buffer view within 2^31 bytes. A batch axis is never
    // stepped inside a slice, so only its own bound holds it.
    edit(
        "OutputBatchStridePastInt32",
        [](SdpaGraphSpec& s) {
            s.batch = 2;
            s.outputBatchStride = TWO_POW_31;
        },
        [](SdpaGraphSpec& s) {
            s.batch = 2;
            s.outputBatchStride = TWO_POW_31 - 8;
        });
    edit(
        "ValueSequenceStrideNotAMultipleOfEight",
        [](SdpaGraphSpec& s) { s.valueSequenceStride = s.kvHeads * s.headDim + 4; },
        [](SdpaGraphSpec& s) { s.valueSequenceStride = s.kvHeads * s.headDim + 8; });
    // (Skv - 1) * 2^24 + D elements is past 2^31 bytes; at 2^22 it is just inside.
    edit(
        "ValueSlicePastTwoGiB",
        [](SdpaGraphSpec& s) { s.valueSequenceStride = int64_t{1} << 24; },
        [](SdpaGraphSpec& s) { s.valueSequenceStride = int64_t{1} << 22; });
    // The batch is a 32-bit kernel argument. (A query or key length past int32 cannot reach
    // that bound: its slice is past 2^31 bytes first.)
    edit(
        "BatchPastInt32",
        [](SdpaGraphSpec& s) { s.batch = TWO_POW_31; },
        [](SdpaGraphSpec& s) { s.batch = TWO_POW_31 - 1; });

    // The bias: read in the query's dtype, keys contiguous, rank at most 4, each stride a
    // 32-bit multiple of 8, and one (batch, head) slice within 2^31 bytes.
    const auto withBias = [](SdpaGraphSpec& s) {
        s.withBias = true;
        s.biasDataType = s.dataType;
    };
    const auto perBatchBias = [withBias](SdpaGraphSpec& s, int64_t batchStride) {
        withBias(s);
        s.batch = 2;
        s.biasDims = {2, 1, s.seqLenQ, s.seqLenKv};
        s.biasStrides = {batchStride, s.seqLenQ * s.seqLenKv, s.seqLenKv, 1};
    };
    edit(
        "BiasBatchStridePastInt32",
        [perBatchBias](SdpaGraphSpec& s) { perBatchBias(s, TWO_POW_31); },
        [perBatchBias](SdpaGraphSpec& s) { perBatchBias(s, TWO_POW_31 - 8); });
    const auto biasRowPitch = [withBias](SdpaGraphSpec& s, int64_t rowStride, int64_t keyStride) {
        withBias(s);
        s.biasDims = {1, 1, s.seqLenQ, s.seqLenKv};
        s.biasStrides = {s.seqLenQ * rowStride, s.seqLenQ * rowStride, rowStride, keyStride};
    };
    edit(
        "BiasSlicePastTwoGiB",
        [biasRowPitch](SdpaGraphSpec& s) { biasRowPitch(s, int64_t{1} << 24, 1); },
        [biasRowPitch](SdpaGraphSpec& s) { biasRowPitch(s, int64_t{1} << 22, 1); });
    // An f32 bias's slice in bytes: twice the elements' reach of the same pitch in bf16.
    edit(
        "F32BiasSlicePastTwoGiB",
        [biasRowPitch](SdpaGraphSpec& s) {
            biasRowPitch(s, int64_t{1} << 22, 1);
            s.biasDataType = DataType::FLOAT;
        },
        [biasRowPitch](SdpaGraphSpec& s) {
            biasRowPitch(s, int64_t{1} << 21, 1);
            s.biasDataType = DataType::FLOAT;
        });
    // The strided objects read keys at their own stride, so the keys' reach counts too.
    edit(
        "BiasKeyReachPastTwoGiB",
        [biasRowPitch](SdpaGraphSpec& s) { biasRowPitch(s, s.seqLenKv, int64_t{1} << 23); },
        [biasRowPitch](SdpaGraphSpec& s) { biasRowPitch(s, s.seqLenKv, int64_t{1} << 21); });
    edit(
        "BiasOfRankFive",
        [withBias](SdpaGraphSpec& s) {
            withBias(s);
            s.biasDims = {1, 1, 1, s.seqLenQ, s.seqLenKv};
        },
        [withBias](SdpaGraphSpec& s) {
            withBias(s);
            s.biasDims = {1, 1, s.seqLenQ, s.seqLenKv};
        });

    // The LSE: every element within 32-bit byte offsets (the merge kernel addresses the
    // whole tensor from one base), and each stepped axis at a positive stride.
    const auto batchedStats = [](SdpaGraphSpec& s) {
        s.stats = SdpaStats::LSE;
        s.batch = 2;
    };
    edit(
        "StatsPastThirtyTwoBitByteOffsets",
        [batchedStats](SdpaGraphSpec& s) {
            batchedStats(s);
            s.statsBatchStride = int64_t{1} << 29;
        },
        [batchedStats](SdpaGraphSpec& s) {
            batchedStats(s);
            // The last element's offset one below 2^29, its byte offset just inside 2^31.
            s.statsBatchStride = (int64_t{1} << 29) - s.heads * s.seqLenQ - 1;
        });
    edit(
        "StatsBatchStrideZero",
        [batchedStats](SdpaGraphSpec& s) {
            batchedStats(s);
            s.statsBatchStride = 0;
        },
        batchedStats);
    edit(
        "StatsBatchStrideNegative",
        [batchedStats](SdpaGraphSpec& s) {
            batchedStats(s);
            s.statsBatchStride = -s.heads * s.seqLenQ;
        },
        batchedStats);
    return cases;
}

INSTANTIATE_TEST_SUITE_P(Bounds,
                         TestFlydslSdpaCdnaFieldDeclines,
                         ::testing::ValuesIn(cdnaBoundDeclines()),
                         [](const auto& info) { return info.param.name; });

/// The shared padding decline table (sdpaPaddingDeclines), on a padded graph the CDNA
/// matcher accepts.
std::vector<SdpaFieldDecline> cdnaPaddingDeclines()
{
    return sdpaPaddingDeclines(cdnaPaddedSpec);
}

INSTANTIATE_TEST_SUITE_P(Padding,
                         TestFlydslSdpaCdnaFieldDeclines,
                         ::testing::ValuesIn(cdnaPaddingDeclines()),
                         [](const auto& info) { return info.param.name; });

// ---------------------------------------------------------------------------
// Packed (THD) sequences, compact (vendored-kernel modification 34): Q/O and K/V ragged
// through cumulative token tables, the LSE packed through Q's. The generic prefill objects
// read the tables; the dual-wave and decode objects decline.
// ---------------------------------------------------------------------------

/// The model shape's two sequences packed end to end, the LSE packed alike.
SdpaGraphSpec cdnaPackedSpec()
{
    auto spec = cdnaSpec();
    spec.batch = 2;
    spec.stats = SdpaStats::LSE;
    setPacked(spec, {256, 100}, {200, 256});
    return spec;
}

constexpr const char* CDNA_RAGGED_OFFSET_Q_TOKEN = "flydsl_sdpa_cdna.ragged_offset_q.uid";
constexpr const char* CDNA_RAGGED_OFFSET_KV_TOKEN = "flydsl_sdpa_cdna.ragged_offset_kv.uid";

TEST(TestFlydslSdpaCdnaPackedGraph, BindsTheTablesOfPackedOperands)
{
    using Bound = std::optional<int64_t>;
    const auto bound = cdnaGraphMatch(cdnaPackedSpec());
    ASSERT_TRUE(bound.has_value());
    EXPECT_EQ(tryGetBoundInt(*bound, CDNA_RAGGED_OFFSET_Q_TOKEN),
              Bound(FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID));
    EXPECT_EQ(tryGetBoundInt(*bound, CDNA_RAGGED_OFFSET_KV_TOKEN),
              Bound(FLYDSL_SDPA_RDNA_RAGGED_OFFSET_KV_UID));
    EXPECT_EQ(tryGetBoundInt(*bound, "flydsl_sdpa_cdna.seq_len_q.uid"), Bound(-1));
    EXPECT_EQ(tryGetBoundInt(*bound, CDNA_STATS_TOKEN), Bound(FLYDSL_SDPA_RDNA_STATS_UID));

    const auto dense = cdnaGraphMatch(cdnaSpec());
    ASSERT_TRUE(dense.has_value());
    EXPECT_EQ(tryGetBoundInt(*dense, CDNA_RAGGED_OFFSET_Q_TOKEN), Bound(-1));
    EXPECT_EQ(tryGetBoundInt(*dense, CDNA_RAGGED_OFFSET_KV_TOKEN), Bound(-1));
}

TEST(TestFlydslSdpaCdnaPackedGraph, AcceptsOneTableASinkEveryMaskAndNoLse)
{
    // Self-attention: one table for every operand.
    auto shared = cdnaPackedSpec();
    setPacked(shared, {256, 100}, {256, 100});
    shared.raggedOffsetOf[FLYDSL_SDPA_RDNA_K_UID] = FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID;
    shared.raggedOffsetOf[FLYDSL_SDPA_RDNA_V_UID] = FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID;
    const auto bound = cdnaGraphMatch(shared);
    ASSERT_TRUE(bound.has_value());
    EXPECT_EQ(tryGetBoundInt(*bound, CDNA_RAGGED_OFFSET_KV_TOKEN),
              std::optional<int64_t>(FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID));

    auto noLse = cdnaPackedSpec();
    noLse.stats = SdpaStats::NONE;
    EXPECT_TRUE(cdnaGraphMatch(noLse).has_value());
    auto sink = cdnaPackedSpec();
    sink.withSink = true;
    EXPECT_TRUE(cdnaGraphMatch(sink).has_value());
    for(const auto mask :
        {SdpaMask::TOP_LEFT_CAUSAL, SdpaMask::BOTTOM_RIGHT_CAUSAL, SdpaMask::SLIDING_WINDOW})
    {
        auto masked = cdnaPackedSpec();
        masked.mask = mask;
        EXPECT_TRUE(cdnaGraphMatch(masked).has_value()) << static_cast<int>(mask);
    }
}

/// The shared packed decline table (sdpaPackedDeclines), on a packed graph the CDNA matcher
/// accepts.
std::vector<SdpaFieldDecline> cdnaPackedDeclines()
{
    return sdpaPackedDeclines(cdnaPackedSpec);
}

INSTANTIATE_TEST_SUITE_P(Packed,
                         TestFlydslSdpaCdnaFieldDeclines,
                         ::testing::ValuesIn(cdnaPackedDeclines()),
                         [](const auto& info) { return info.param.name; });

TEST(TestFlydslSdpaCdnaPackedGraph, BindsPackedSequencesWithPerBatchLengths)
{
    // Packed slots and the real lengths within them, with or without padding_mask; a
    // sink, every mask and no LSE too.
    using Bound = std::optional<int64_t>;
    auto spec = cdnaPackedSpec();
    setPadding(spec, {200, 100}, {150, 256});
    for(const bool paddingMask : {true, false})
    {
        SCOPED_TRACE(paddingMask ? "padding_mask" : "lengths alone");
        spec.paddingMask = paddingMask;
        const auto bound = cdnaGraphMatch(spec);
        ASSERT_TRUE(bound.has_value());
        EXPECT_EQ(tryGetBoundInt(*bound, "flydsl_sdpa_cdna.seq_len_q.uid"),
                  Bound(FLYDSL_SDPA_RDNA_SEQ_LEN_Q_UID));
        EXPECT_EQ(tryGetBoundInt(*bound, "flydsl_sdpa_cdna.seq_len_kv.uid"),
                  Bound(FLYDSL_SDPA_RDNA_SEQ_LEN_KV_UID));
        EXPECT_EQ(tryGetBoundInt(*bound, CDNA_RAGGED_OFFSET_Q_TOKEN),
                  Bound(FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID));
        EXPECT_EQ(tryGetBoundInt(*bound, CDNA_RAGGED_OFFSET_KV_TOKEN),
                  Bound(FLYDSL_SDPA_RDNA_RAGGED_OFFSET_KV_UID));
    }
    auto variant = spec;
    variant.withSink = true;
    variant.stats = SdpaStats::NONE;
    variant.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    variant.leftBound = 32;
    EXPECT_TRUE(cdnaGraphMatch(variant).has_value());
}

TEST(TestFlydslSdpaCdnaPackedGraph, DeclinesARaggedLseUnderDenseOperands)
{
    // A ragged LSE beside dense operands: no table to pack it through.
    auto spec = cdnaSpec();
    spec.stats = SdpaStats::LSE;
    spec.statsSequenceMajor = true;
    ASSERT_TRUE(cdnaGraphMatch(spec).has_value());
    spec.raggedTensors.insert(FLYDSL_SDPA_RDNA_STATS_UID);
    EXPECT_FALSE(cdnaGraphMatch(spec).has_value());
}

TEST(TestFlydslSdpaCdnaPackedGraph, ServesHeadMajorPackedOperands)
{
    for(const bool withLengths : {false, true})
    {
        SCOPED_TRACE(withLengths ? "with lengths" : "compact");
        auto spec = cdnaPackedSpec();
        spec.layout = SdpaLayout::BHSD;
        if(withLengths)
        {
            setPadding(spec, {200, 100}, {150, 256});
        }
        EXPECT_TRUE(cdnaGraphMatch(spec).has_value());
    }
    auto overlapping = cdnaPackedSpec();
    overlapping.layout = SdpaLayout::BHSD;
    overlapping.querySequenceStride = 8;
    overlapping.raggedMultiplierOf[FLYDSL_SDPA_RDNA_Q_UID] = 8;
    EXPECT_FALSE(cdnaGraphMatch(overlapping).has_value());
    {
        SCOPED_TRACE("Sq == 1 valid token-major B=2");
        auto tokenMajorSingle = cdnaPackedSpec();
        tokenMajorSingle.seqLenQ = 1;
        tokenMajorSingle.packedSeqLensQ = {1, 1};
        tokenMajorSingle.layout = SdpaLayout::BSHD;
        EXPECT_TRUE(cdnaGraphMatch(tokenMajorSingle).has_value());
    }
    {
        SCOPED_TRACE("Sq == 1 valid head-major B=2");
        auto headMajorSingle = cdnaPackedSpec();
        headMajorSingle.seqLenQ = 1;
        headMajorSingle.packedSeqLensQ = {1, 1};
        headMajorSingle.layout = SdpaLayout::BHSD;
        EXPECT_TRUE(cdnaGraphMatch(headMajorSingle).has_value());
    }
    {
        SCOPED_TRACE("Sq == 1 single-batch head-major B=1");
        auto singleBatch = cdnaPackedSpec();
        singleBatch.batch = 1;
        singleBatch.seqLenQ = 1;
        setPacked(singleBatch, {1}, {200});
        singleBatch.layout = SdpaLayout::BHSD;
        EXPECT_TRUE(cdnaGraphMatch(singleBatch).has_value());
    }
}

class TestFlydslSdpaCdnaGraphDeclines : public ::testing::TestWithParam<CdnaCase>
{
};

TEST_P(TestFlydslSdpaCdnaGraphDeclines, DeclinesTheGraph)
{
    EXPECT_FALSE(cdnaGraphMatch(GetParam().spec).has_value());
}

std::vector<CdnaCase> declinedCases()
{
    std::vector<CdnaCase> cases;
    // A sink that is neither FLOAT nor 16-bit in the query's dtype (SEM-022).
    auto fp8Sink = cdnaSpec();
    fp8Sink.withSink = true;
    fp8Sink.sinkDataType = DataType::FP8_E4M3;
    cases.push_back({"SinkInFp8", fp8Sink});
    auto doubleSink = cdnaSpec();
    doubleSink.withSink = true;
    doubleSink.sinkDataType = DataType::DOUBLE;
    cases.push_back({"SinkInDouble", doubleSink});
    auto otherSink = cdnaSpec();
    otherSink.withSink = true;
    otherSink.sinkDataType
        = otherSink.dataType == DataType::HALF ? DataType::BFLOAT16 : DataType::HALF;
    cases.push_back({"SinkInTheOther16BitDtype", otherSink});
    // A head's sink offset h * stride past int32: the kernels compute it in 16-bit halves in
    // 32 bits, two a FLOAT element, so at 2^26 heads 16 and up and at 2^25 heads 32 and up
    // would read another head's logit.
    auto wideSinkStride = cdnaSpec();
    wideSinkStride.withSink = true;
    wideSinkStride.headDim = 64;
    wideSinkStride.heads = 64;
    wideSinkStride.kvHeads = 8;
    wideSinkStride.sinkHeadStride = int64_t{1} << 26;
    cases.push_back({"SinkHeadOffsetsPastInt32", wideSinkStride});
    wideSinkStride.sinkHeadStride = int64_t{1} << 25;
    cases.push_back({"FloatSinkHeadOffsetsPastInt32", wideSinkStride});
    // A 16-bit sink is one half an element: at 2^26 per head over 64 heads head 32 and up
    // would read another head's logit.
    auto wideQuerySink = wideSinkStride;
    wideQuerySink.sinkDataType = wideQuerySink.dataType;
    wideQuerySink.sinkHeadStride = int64_t{1} << 26;
    cases.push_back({"SinkInTheQueryDtypeHeadOffsetsPastInt32", wideQuerySink});
    // A bias in neither the query's dtype nor f32.
    auto f16Bias = cdnaSpec();
    f16Bias.withBias = true;
    f16Bias.biasDataType = DataType::HALF;
    cases.push_back({"BiasInAThirdDtype", f16Bias});
    // A negative stride on a stepped bias axis.
    auto backwardsBias = cdnaSpec();
    backwardsBias.withBias = true;
    backwardsBias.biasDataType = DataType::BFLOAT16;
    backwardsBias.biasDims = {1, 1, 256, 256};
    backwardsBias.biasStrides = {65536, 65536, -256, 1};
    cases.push_back({"BiasWithANegativeQueryStride", backwardsBias});
    // A key axis neither the key length nor 1: no broadcast reads it.
    auto wrongKeys = cdnaSpec();
    wrongKeys.withBias = true;
    wrongKeys.biasDataType = DataType::BFLOAT16;
    wrongKeys.biasDims = {1, 1, 256, 128};
    cases.push_back({"BiasOfTheWrongKeyLength", wrongKeys});
    auto bf16Stats = cdnaSpec();
    bf16Stats.stats = SdpaStats::LSE_BF16;
    cases.push_back({"Bf16Stats", bf16Stats});
    auto wideStats = cdnaSpec();
    wideStats.stats = SdpaStats::LSE_WRONG_SHAPE;
    cases.push_back({"StatsOfTheWrongShape", wideStats});
    auto statsNowhere = cdnaSpec();
    statsNowhere.stats = SdpaStats::REQUESTED_WITHOUT_TENSOR;
    cases.push_back({"StatsRequestedWithoutATensor", statsNowhere});
    auto deviceScale = cdnaSpec();
    deviceScale.scaleKind = SdpaScale::DEVICE_TENSOR;
    cases.push_back({"DeviceScaleTensor", deviceScale});
    // Past the shared bound every family serves (2^20).
    auto hugeScale = cdnaSpec();
    hugeScale.scaleKind = SdpaScale::VALUE;
    hugeScale.scale = 2097152.0F;
    cases.push_back({"ScaleAboveTheBound", hugeScale});
    auto dropout = cdnaSpec();
    dropout.withDropout = true;
    cases.push_back({"Dropout", dropout});
    auto ragged = cdnaSpec();
    ragged.raggedQuery = true;
    cases.push_back({"RaggedQuery", ragged});
    auto group = cdnaSpec();
    group.heads = 30;
    group.kvHeads = 8;
    cases.push_back({"HeadsNotAMultipleOfKvHeads", group});
    auto bothDeprecated = cdnaSpec();
    bothDeprecated.deprecatedCausalTopLeft = true;
    bothDeprecated.deprecatedCausalBottomRight = true;
    cases.push_back({"BothDeprecatedBooleans", bothDeprecated});
    auto unknownAlignment = cdnaSpec();
    unknownAlignment.mask = SdpaMask::TOP_LEFT_CAUSAL;
    unknownAlignment.diagonalAlignment
        = static_cast<hipdnn_flatbuffers_sdk::data_objects::DiagonalAlignment>(7);
    cases.push_back({"UnknownDiagonalAlignment", unknownAlignment});
    auto unknownAlignmentDeprecated = cdnaSpec();
    unknownAlignmentDeprecated.deprecatedCausalTopLeft = true;
    unknownAlignmentDeprecated.diagonalAlignment
        = static_cast<hipdnn_flatbuffers_sdk::data_objects::DiagonalAlignment>(7);
    cases.push_back(
        {"UnknownDiagonalAlignmentUnderTheDeprecatedBoolean", unknownAlignmentDeprecated});
    // V's heads a whole fraction of Q's, as K's are.
    auto valueHeads = cdnaSpec();
    valueHeads.valueHeads = 5;
    cases.push_back({"HeadsNotAMultipleOfValueHeads", valueHeads});
    // V's own heads, each (batch, head) slice past 32-bit addressing: V is held to the
    // operands' reach at its own extents, as K is at K's.
    auto wideValueHeads = cdnaSpec();
    wideValueHeads.kvHeads = 1;
    wideValueHeads.valueHeads = 8;
    wideValueHeads.valueLayout = SdpaLayout::BHSD;
    wideValueHeads.valueSequenceStride = int64_t{1} << 23;
    cases.push_back({"ValueHeadsOfTheirOwnPastInt32", wideValueHeads});
    return cases;
}

INSTANTIATE_TEST_SUITE_P(,
                         TestFlydslSdpaCdnaGraphDeclines,
                         ::testing::ValuesIn(declinedCases()),
                         [](const auto& info) { return info.param.name; });

TEST(TestFlydslSdpaCdnaBinding, BindsTheCausalFlag)
{
    auto causal = cdnaSpec();
    causal.mask = SdpaMask::TOP_LEFT_CAUSAL;
    const auto causalBound = cdnaGraphMatch(causal);
    const auto plainBound = cdnaGraphMatch(cdnaSpec());
    ASSERT_TRUE(causalBound.has_value());
    ASSERT_TRUE(plainBound.has_value());
    EXPECT_EQ(tryGetBoundInt(*causalBound, CDNA_CAUSAL_TOKEN), 1);
    EXPECT_EQ(tryGetBoundInt(*plainBound, CDNA_CAUSAL_TOKEN), 0);
}

TEST(TestFlydslSdpaCdnaBinding, BindsTheWindowsLowerEdgeOrNone)
{
    const auto windowOf = [](SdpaMask mask, int64_t sq, int64_t skv, std::optional<int64_t> left) {
        auto spec = cdnaSpec();
        spec.mask = mask;
        spec.seqLenQ = sq;
        spec.seqLenKv = skv;
        spec.leftBound = left;
        const auto bound = cdnaGraphMatch(spec);
        return bound.has_value() ? tryGetBoundInt(*bound, CDNA_WINDOW_TOKEN) : std::nullopt;
    };
    EXPECT_EQ(windowOf(SdpaMask::TOP_LEFT_CAUSAL, 256, 256, std::nullopt), CDNA_NO_WINDOW);
    // left_bound = L keeps the L keys ending at the diagonal (cuDNN), so the lower edge is
    // align - (L - 1).
    EXPECT_EQ(windowOf(SdpaMask::TOP_LEFT_CAUSAL, 256, 256, 64), -63);
    EXPECT_EQ(windowOf(SdpaMask::TOP_LEFT_CAUSAL, 256, 256, 1), 0);
    EXPECT_EQ(windowOf(SdpaMask::TOP_LEFT_CAUSAL, 256, 256, 2), -1);
    EXPECT_EQ(windowOf(SdpaMask::BOTTOM_RIGHT_CAUSAL, 256, 1024, 64), 705);
    // A window no row reaches is none, so the dual-wave objects still serve it.
    EXPECT_EQ(windowOf(SdpaMask::TOP_LEFT_CAUSAL, 256, 256, 256), CDNA_NO_WINDOW);
    EXPECT_EQ(windowOf(SdpaMask::TOP_LEFT_CAUSAL, 256, 256, 255), -254);
    EXPECT_EQ(windowOf(SdpaMask::TOP_LEFT_CAUSAL, 256, 256, 254), -253);
}

TEST(TestFlydslSdpaCdnaBinding, BindsTheDiagonalOffset)
{
    const auto offsetOf = [](SdpaMask mask, int64_t sq, int64_t skv, std::optional<int64_t> right) {
        auto spec = cdnaSpec();
        spec.mask = mask;
        spec.seqLenQ = sq;
        spec.seqLenKv = skv;
        spec.rightBound = right;
        const auto bound = cdnaGraphMatch(spec);
        return bound.has_value() ? tryGetBoundInt(*bound, CDNA_DIAG_OFFSET_TOKEN) : std::nullopt;
    };
    EXPECT_EQ(offsetOf(SdpaMask::TOP_LEFT_CAUSAL, 256, 1024, std::nullopt), 0);
    EXPECT_EQ(offsetOf(SdpaMask::BOTTOM_RIGHT_CAUSAL, 256, 1024, std::nullopt), 768);
    EXPECT_EQ(offsetOf(SdpaMask::BOTTOM_RIGHT_CAUSAL, 1024, 256, std::nullopt), -768);
    EXPECT_EQ(offsetOf(SdpaMask::TOP_LEFT_CAUSAL, 256, 1024, 100), 100);
    // Past the keys (modification 30): as the graph states it, below Skv - 1.
    EXPECT_EQ(offsetOf(SdpaMask::TOP_LEFT_CAUSAL, 1024, 256, std::nullopt), 0);
    EXPECT_EQ(offsetOf(SdpaMask::BOTTOM_RIGHT_CAUSAL, 1024, 256, 900), 132);
    EXPECT_EQ(offsetOf(SdpaMask::TOP_LEFT_CAUSAL, 256, 256, 254), 254);
}

TEST(TestFlydslSdpaCdnaBinding, BindsADiagonalThatShowsEveryKeyAsNoMask)
{
    // A diagonal at Skv - 1 or past it, with no window, shows every row every key: it binds as
    // no mask, so the dual-wave and split decode objects serve it too. At one query row a
    // bottom-right diagonal sits at Skv - 1 inside the keys and stays causal; so does a
    // diagonal one short of it, and one with a window.
    const auto bind = [](SdpaMask mask,
                         int64_t sq,
                         int64_t skv,
                         std::optional<int64_t> right,
                         std::optional<int64_t> left = std::nullopt) {
        auto spec = cdnaSpec();
        spec.mask = mask;
        spec.seqLenQ = sq;
        spec.seqLenKv = skv;
        spec.rightBound = right;
        spec.leftBound = left;
        const auto bound = cdnaGraphMatch(spec);
        return bound.has_value() ? std::pair(tryGetBoundInt(*bound, CDNA_CAUSAL_TOKEN),
                                             tryGetBoundInt(*bound, CDNA_DIAG_OFFSET_TOKEN))
                                 : std::pair(std::optional<int64_t>(), std::optional<int64_t>());
    };
    using Bound = std::optional<int64_t>;
    const auto noMask = std::pair(Bound(0), Bound(0));
    EXPECT_EQ(bind(SdpaMask::TOP_LEFT_CAUSAL, 256, 256, 255), noMask);
    EXPECT_EQ(bind(SdpaMask::TOP_LEFT_CAUSAL, 256, 256, 256), noMask);
    EXPECT_EQ(bind(SdpaMask::BOTTOM_RIGHT_CAUSAL, 1024, 256, 2000), noMask);
    EXPECT_EQ(bind(SdpaMask::TOP_LEFT_CAUSAL, 256, 256, std::numeric_limits<int64_t>::max()),
              noMask);
    EXPECT_EQ(bind(SdpaMask::TOP_LEFT_CAUSAL, 2, 256, 255), noMask);
    // Kept causal.
    EXPECT_EQ(bind(SdpaMask::TOP_LEFT_CAUSAL, 256, 256, 254), std::pair(Bound(1), Bound(254)));
    EXPECT_EQ(bind(SdpaMask::BOTTOM_RIGHT_CAUSAL, 1, 256, std::nullopt),
              std::pair(Bound(1), Bound(255)));
    EXPECT_EQ(bind(SdpaMask::TOP_LEFT_CAUSAL, 1, 256, 255), std::pair(Bound(1), Bound(255)));
    EXPECT_EQ(bind(SdpaMask::TOP_LEFT_CAUSAL, 256, 256, 255, 16), std::pair(Bound(1), Bound(255)));
}

TEST(TestFlydslSdpaCdnaBinding, BindsALeftOnlyWindowAsADiagonalPastEveryKey)
{
    // A left bound L with no right one: causal at offset Skv - 1, every key to a row's
    // right kept, and the window's lower edge align - (L - 1); a window no row reaches binds as
    // no mask, as a band that shows every key does.
    // (causal, diagonal offset, window lower edge)
    using Bound
        = std::tuple<std::optional<int64_t>, std::optional<int64_t>, std::optional<int64_t>>;
    const auto bind = [](bool bottomRight, int64_t sq, int64_t skv, int64_t left) {
        auto spec = cdnaSpec();
        spec.seqLenQ = sq;
        spec.seqLenKv = skv;
        spec.leftBound = left;
        if(bottomRight)
        {
            spec.diagonalAlignment
                = hipdnn_flatbuffers_sdk::data_objects::DiagonalAlignment::BOTTOM_RIGHT;
        }
        const auto bound = cdnaGraphMatch(spec);
        if(!bound.has_value())
        {
            return Bound{};
        }
        return Bound{tryGetBoundInt(*bound, CDNA_CAUSAL_TOKEN),
                     tryGetBoundInt(*bound, CDNA_DIAG_OFFSET_TOKEN),
                     tryGetBoundInt(*bound, CDNA_WINDOW_TOKEN)};
    };
    using B = std::optional<int64_t>;
    EXPECT_EQ(bind(false, 256, 256, 64), (Bound{B(1), B(255), B(-63)}));
    EXPECT_EQ(bind(false, 256, 1024, 1), (Bound{B(1), B(1023), B(0)}));
    EXPECT_EQ(bind(true, 256, 1024, 64), (Bound{B(1), B(1023), B(705)}));
    EXPECT_EQ(bind(true, 1024, 256, 64), (Bound{B(1), B(255), B(-831)}));
    // One row: bottom-right, the diagonal at Skv - 1 sits inside the keys and stays causal.
    EXPECT_EQ(bind(true, 1, 512, 128), (Bound{B(1), B(511), B(384)}));
    // A window the last row's reach covers: one key short of it is still a window; at
    // align + Sq it hides nothing and binds as no mask, at either alignment.
    EXPECT_EQ(bind(false, 256, 256, 255), (Bound{B(1), B(255), B(-254)}));
    EXPECT_EQ(bind(false, 256, 256, 256), (Bound{B(0), B(0), B(CDNA_NO_WINDOW)}));
    EXPECT_EQ(bind(true, 256, 1024, 1024), (Bound{B(0), B(0), B(CDNA_NO_WINDOW)}));
    EXPECT_EQ(bind(true, 256, 1024, 1023), (Bound{B(1), B(1023), B(-254)}));
    EXPECT_EQ(bind(false, 256, 256, std::numeric_limits<int64_t>::max()),
              (Bound{B(0), B(0), B(CDNA_NO_WINDOW)}));
}

TEST(TestFlydslSdpaCdnaBinding, BindsTheDeprecatedBooleansAtTheirAlignment)
{
    // causal_mask is right 0 at the alignment the graph stores, so diagonal_alignment
    // refines it; causal_mask_bottom_right is always bottom-right. The reference resolves
    // both this way.
    using hipdnn_flatbuffers_sdk::data_objects::DiagonalAlignment;
    const auto bind = [](bool topLeft, bool bottomRight, DiagonalAlignment alignment) {
        auto spec = cdnaSpec();
        spec.deprecatedCausalTopLeft = topLeft;
        spec.deprecatedCausalBottomRight = bottomRight;
        spec.diagonalAlignment = alignment;
        spec.seqLenQ = 256;
        spec.seqLenKv = 1024;
        return cdnaGraphMatch(spec);
    };
    const auto topLeft = bind(true, false, DiagonalAlignment::TOP_LEFT);
    const auto refined = bind(true, false, DiagonalAlignment::BOTTOM_RIGHT);
    const auto bottomRight = bind(false, true, DiagonalAlignment::TOP_LEFT);
    ASSERT_TRUE(topLeft.has_value());
    ASSERT_TRUE(refined.has_value());
    ASSERT_TRUE(bottomRight.has_value());
    EXPECT_EQ(tryGetBoundInt(*topLeft, CDNA_CAUSAL_TOKEN), 1);
    EXPECT_EQ(tryGetBoundInt(*topLeft, CDNA_DIAG_OFFSET_TOKEN), 0);
    EXPECT_EQ(tryGetBoundInt(*refined, CDNA_CAUSAL_TOKEN), 1);
    EXPECT_EQ(tryGetBoundInt(*refined, CDNA_DIAG_OFFSET_TOKEN), 768);
    EXPECT_EQ(tryGetBoundInt(*bottomRight, CDNA_CAUSAL_TOKEN), 1);
    EXPECT_EQ(tryGetBoundInt(*bottomRight, CDNA_DIAG_OFFSET_TOKEN), 768);

    // A right_bound the graph sets wins over the boolean's 0: a band 16 keys to the right
    // of the top-left diagonal, not plain causal.
    auto band = cdnaSpec();
    band.deprecatedCausalTopLeft = true;
    band.diagonalAlignment = DiagonalAlignment::TOP_LEFT;
    band.seqLenQ = 256;
    band.seqLenKv = 1024;
    band.rightBound = 16;
    const auto banded = cdnaGraphMatch(band);
    ASSERT_TRUE(banded.has_value());
    EXPECT_EQ(tryGetBoundInt(*banded, CDNA_CAUSAL_TOKEN), 1);
    EXPECT_EQ(tryGetBoundInt(*banded, CDNA_DIAG_OFFSET_TOKEN), 16);
}

TEST(TestFlydslSdpaCdnaBinding, BindsTheBiasOrNone)
{
    auto withBias = cdnaSpec();
    withBias.withBias = true;
    withBias.biasDataType = DataType::BFLOAT16;
    const auto biasBound = cdnaGraphMatch(withBias);
    const auto plainBound = cdnaGraphMatch(cdnaSpec());
    ASSERT_TRUE(biasBound.has_value());
    ASSERT_TRUE(plainBound.has_value());
    EXPECT_EQ(tryGetBoundInt(*biasBound, CDNA_BIAS_TOKEN), FLYDSL_SDPA_RDNA_BIAS_UID);
    EXPECT_EQ(tryGetBoundInt(*plainBound, CDNA_BIAS_TOKEN), -1);
}

TEST(TestFlydslSdpaCdnaKernelMatch, RunsABiasGraphOnlyOnAnObjectBuiltToAddIt)
{
    auto withBias = cdnaSpec();
    withBias.withBias = true;
    withBias.biasDataType = DataType::BFLOAT16;
    for(const auto& [spec, graphHasBias] :
        {std::pair<SdpaGraphSpec, bool>{withBias, true}, {cdnaSpec(), false}})
    {
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto bound = matchesGraph(FLYDSL_SDPA_CDNA, fixture.context());
        ASSERT_TRUE(bound.has_value());
        for(const auto& [family, blockM] :
            {std::pair<std::string, int64_t>{"dualwave", 256}, {"generic", 128}})
        {
            const auto plain = makeCdnaKernel(family, 128, 0, "bf16", blockM, 0, 1, 0);
            const auto biased = makeCdnaKernel(family, 128, 0, "bf16", blockM, 0, 1, 1);
            EXPECT_EQ(matchesCdnaKernel(fixture.context(), plain, *bound), !graphHasBias) << family;
            EXPECT_EQ(matchesCdnaKernel(fixture.context(), biased, *bound), graphHasBias) << family;
        }
    }
}

TEST(TestFlydslSdpaCdnaBinding, BindsTheStatsTensorOrNone)
{
    auto withStats = cdnaSpec();
    withStats.stats = SdpaStats::LSE;
    const auto statsBound = cdnaGraphMatch(withStats);
    const auto plainBound = cdnaGraphMatch(cdnaSpec());
    ASSERT_TRUE(statsBound.has_value());
    ASSERT_TRUE(plainBound.has_value());
    EXPECT_EQ(tryGetBoundInt(*statsBound, CDNA_STATS_TOKEN), FLYDSL_SDPA_RDNA_STATS_UID);
    EXPECT_EQ(tryGetBoundInt(*plainBound, CDNA_STATS_TOKEN), -1);
}

TEST(TestFlydslSdpaCdnaBinding, BindsTheScaleAsAValueOrATensor)
{
    // No scale on the graph binds the default, 1.0 (cuDNN's), as a value.
    const auto defaulted = cdnaGraphMatch(cdnaSpec());
    ASSERT_TRUE(defaulted.has_value());
    const float expected = 1.0F;
    int32_t expectedBits = 0;
    std::memcpy(&expectedBits, &expected, sizeof(expected));
    EXPECT_EQ(tryGetBoundInt(*defaulted, CDNA_SCALE_SOURCE_TOKEN), 0);
    EXPECT_EQ(tryGetBoundInt(*defaulted, CDNA_SCALE_TOKEN), expectedBits);

    auto runtime = cdnaSpec();
    runtime.scaleKind = SdpaScale::RUNTIME_TENSOR;
    const auto tensor = cdnaGraphMatch(runtime);
    ASSERT_TRUE(tensor.has_value());
    EXPECT_EQ(tryGetBoundInt(*tensor, CDNA_SCALE_SOURCE_TOKEN), 1);
    EXPECT_EQ(tryGetBoundInt(*tensor, CDNA_SCALE_TOKEN), FLYDSL_SDPA_RDNA_SCALE_UID);
}

// ---------------------------------------------------------------------------
// kernel_match
// ---------------------------------------------------------------------------

TEST(TestFlydslSdpaCdnaKernelMatch, AdmitsTheCandidateBuiltForTheGraphsShape)
{
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(cdnaSpec()));
    const auto bound = matchesGraph(FLYDSL_SDPA_CDNA, fixture.context());
    ASSERT_TRUE(bound.has_value());
    EXPECT_TRUE(matchesCdnaKernel(fixture.context(), makeCdnaKernel(), *bound));
    EXPECT_TRUE(matchesCdnaKernel(
        fixture.context(), makeCdnaKernel("generic", 128, 0, "bf16", 128), *bound));
}

TEST(TestFlydslSdpaCdnaKernelMatch, AnMlaObjectServesItsVHeadDimAndQkHeadDimsUpToItsBucket)
{
    // The qk_mask object: Q/K head dims up to its 256 bucket in steps of 16, V exactly 128.
    const auto mla = makeCdnaKernel("generic", 256, 0, "bf16", 128, 0, 1, 0, int64_t{128}, 1);
    const auto plain256 = makeCdnaKernel("generic", 256, 0, "bf16", 128);
    const auto matches = [](int64_t headDim, int64_t headDimV, const KernelDefinition& kernel) {
        auto spec = cdnaSpec();
        spec.headDim = headDim;
        spec.valueHeadDim = headDimV;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto bound = matchesGraph(FLYDSL_SDPA_CDNA, fixture.context());
        return bound.has_value() && matchesCdnaKernel(fixture.context(), kernel, *bound);
    };
    EXPECT_TRUE(matches(192, 128, mla));
    EXPECT_TRUE(matches(256, 128, mla));
    EXPECT_TRUE(matches(144, 128, mla));
    // Not a multiple of the masks' 8 columns, past the bucket, or another V width.
    EXPECT_FALSE(matches(196, 128, mla));
    EXPECT_TRUE(matches(200, 128, mla));
    EXPECT_FALSE(matches(192, 192, mla));
    EXPECT_FALSE(matches(192, 64, mla));
    // Q/K narrower than V: its Q/K width is runtime too.
    EXPECT_TRUE(matches(64, 128, mla));
    EXPECT_TRUE(matches(96, 128, mla));
    // An object without masks serves its own head dims only.
    EXPECT_FALSE(matches(192, 128, plain256));
    EXPECT_TRUE(matches(256, 256, plain256));
    EXPECT_FALSE(matches(256, 256, mla));
}

TEST(TestFlydslSdpaCdnaKernelMatch, ABucketObjectServesEveryHeadDimItsMasksCover)
{
    // A qk_mask object whose V is as wide as its Q/K bucket: V follows Q/K's runtime width.
    const auto bucket = makeCdnaKernel("generic", 128, 0, "bf16", 64, 0, 1, 0, int64_t{128}, 1);
    const auto matches = [](int64_t headDim, int64_t headDimV, const KernelDefinition& kernel) {
        auto spec = cdnaSpec();
        spec.headDim = headDim;
        spec.valueHeadDim = headDimV;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto bound = matchesGraph(FLYDSL_SDPA_CDNA, fixture.context());
        return bound.has_value() && matchesCdnaKernel(fixture.context(), kernel, *bound);
    };
    EXPECT_TRUE(matches(80, 80, bucket));
    EXPECT_TRUE(matches(112, 112, bucket));
    EXPECT_TRUE(matches(128, 128, bucket));
    EXPECT_FALSE(matches(80, 64, bucket)) << "V follows Q/K";
    EXPECT_TRUE(matches(88, 88, bucket));
    EXPECT_FALSE(matches(84, 84, bucket)) << "not a multiple of the masks' 8 columns";
    EXPECT_FALSE(matches(144, 144, bucket)) << "past the bucket";
}
TEST(TestFlydslSdpaCdnaKernelMatch, DecodeBucketAdmitsNarrowerRuntimeHeadDim)
{
    const auto decodeBucket = makeCdnaKernel("decode", 32, 0, "bf16", 64, 0, 1, 0, int64_t{32}, 1);
    auto spec = cdnaSpec();
    spec.headDim = 16;
    spec.valueHeadDim = 16;
    spec.seqLenQ = 8;
    spec.seqLenKv = 4096;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    const auto bound = matchesGraph(FLYDSL_SDPA_CDNA_DECODE, fixture.context());
    ASSERT_TRUE(bound.has_value());
    EXPECT_TRUE(matchesCdnaKernel(fixture.context(), decodeBucket, *bound));
}

/// Whether @p kernel serves a graph of the model shape at Q/K head dim @p headDim and V head
/// dim @p headDimV.
bool cdnaServesHeadDims(int64_t headDim, int64_t headDimV, const KernelDefinition& kernel)
{
    auto spec = cdnaSpec();
    spec.headDim = headDim;
    spec.valueHeadDim = headDimV;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    const auto bound = matchesGraph(FLYDSL_SDPA_CDNA, fixture.context());
    return bound.has_value() && matchesCdnaKernel(fixture.context(), kernel, *bound);
}

TEST(TestFlydslSdpaCdnaKernelMatch, TheWideBucketServesEveryHeadDimFrom264To512)
{
    // The 512 bucket whose V follows Q/K's runtime width while O's columns split four ways
    // (vendored-kernel modification 39).
    auto wide = makeCdnaKernel("generic", 512, 0, "bf16", 128, 0, 1, 0, int64_t{512}, 1);
    wide.metadata["dv_split"] = int64_t{4};
    for(const int64_t headDim : {264, 320, 384, 392, 448, 504, 512})
    {
        EXPECT_TRUE(cdnaServesHeadDims(headDim, headDim, wide)) << headDim;
    }
    EXPECT_FALSE(cdnaServesHeadDims(520, 520, wide)) << "past the bucket";
    EXPECT_FALSE(cdnaServesHeadDims(388, 388, wide)) << "not a multiple of the masks' 8 columns";
    EXPECT_FALSE(cdnaServesHeadDims(392, 256, wide)) << "V follows Q/K";
    // The exact 512/512 object serves 512 only.
    auto exact = makeCdnaKernel("generic", 512, 0, "bf16", 128);
    exact.metadata["dv_split"] = int64_t{4};
    EXPECT_TRUE(cdnaServesHeadDims(512, 512, exact));
    EXPECT_FALSE(cdnaServesHeadDims(392, 392, exact));
}

TEST(TestFlydslSdpaCdnaKernelMatch, APairBucketServesHeadDimsThatDiffer)
{
    // A pair bucket (vendored-kernel modification 40): Q/K and V each at a runtime width of
    // their own, multiples of 8 up to the bucket, only when the two differ.
    const auto pair = makeCdnaKernel("generic", 256, 0, "bf16", 128, 0, 1, 0, int64_t{256}, 1, 1);
    const auto admits = [](const SdpaGraphSpec& spec, const KernelDefinition& kernel) {
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto bound = matchesGraph(FLYDSL_SDPA_CDNA, fixture.context());
        return bound.has_value() && matchesCdnaKernel(fixture.context(), kernel, *bound);
    };
    EXPECT_TRUE(cdnaServesHeadDims(128, 64, pair));
    EXPECT_TRUE(cdnaServesHeadDims(64, 128, pair)) << "V wider than Q/K";
    EXPECT_TRUE(cdnaServesHeadDims(96, 64, pair)) << "MiniCPM3";
    EXPECT_TRUE(cdnaServesHeadDims(200, 136, pair));
    EXPECT_TRUE(cdnaServesHeadDims(256, 8, pair));
    EXPECT_TRUE(cdnaServesHeadDims(8, 256, pair));
    EXPECT_FALSE(cdnaServesHeadDims(128, 128, pair)) << "equal widths keep their buckets";
    // V not a multiple of 8: one row and one head everywhere, so no stride the graph gates
    // stands in for the kernel's own gate.
    auto oneRow = cdnaSpec();
    oneRow.heads = 1;
    oneRow.kvHeads = 1;
    oneRow.seqLenQ = 1;
    oneRow.seqLenKv = 1;
    oneRow.valueHeadDim = 100;
    EXPECT_FALSE(admits(oneRow, pair)) << "V not a multiple of 8";
    oneRow.valueHeadDim = 104;
    EXPECT_TRUE(admits(oneRow, pair)) << "the control";
    EXPECT_FALSE(cdnaServesHeadDims(132, 64, pair)) << "Q/K not a multiple of 8";
    EXPECT_FALSE(cdnaServesHeadDims(128, 264, pair)) << "V past the bucket";
    EXPECT_FALSE(cdnaServesHeadDims(264, 128, pair)) << "Q/K past the bucket";
    // The 512 pair bucket, O split four ways.
    auto widePair = makeCdnaKernel("generic", 512, 1, "bf16", 128, 0, 1, 0, int64_t{512}, 1, 1);
    widePair.metadata["dv_split"] = int64_t{4};
    auto causal = cdnaSpec();
    causal.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    causal.headDim = 320;
    causal.valueHeadDim = 512;
    EXPECT_TRUE(admits(causal, widePair));
    causal.headDim = 512;
    causal.valueHeadDim = 264;
    EXPECT_TRUE(admits(causal, widePair));
    // A bucket whose V follows Q/K serves no pair; a pair bucket's V must be its bucket's
    // width and its Q/K masked (metadata no generator writes, declined all the same).
    EXPECT_FALSE(cdnaServesHeadDims(
        128, 64, makeCdnaKernel("generic", 256, 0, "bf16", 128, 0, 1, 0, int64_t{256}, 1)));
    EXPECT_FALSE(cdnaServesHeadDims(
        128, 64, makeCdnaKernel("generic", 256, 0, "bf16", 128, 0, 1, 0, int64_t{256}, 0, 1)));
    EXPECT_FALSE(cdnaServesHeadDims(
        192, 128, makeCdnaKernel("generic", 256, 0, "bf16", 128, 0, 1, 0, int64_t{128}, 1, 1)));
    // v_mask is 0 or 1: any other value declines even a graph a V-following bucket serves.
    EXPECT_FALSE(cdnaServesHeadDims(
        128, 128, makeCdnaKernel("generic", 256, 0, "bf16", 128, 0, 1, 0, int64_t{256}, 1, 2)));
    // A pair with a bias runs on no object: the pair buckets are plain.
    auto biased = cdnaSpec();
    biased.headDim = 128;
    biased.valueHeadDim = 64;
    biased.withBias = true;
    biased.biasDataType = biased.dataType;
    EXPECT_FALSE(admits(biased, pair));
}

TEST(TestFlydslSdpaCdnaKernelMatch, LaunchesOnlyTheColumnSlicesThatHoldTheGraphsWidth)
{
    // O's column slices (vendored-kernel modification 16) of a bucket whose V is a runtime
    // width: only those that hold some of its columns (modification 39). An object whose V
    // width is baked launches every slice.
    flydsl_sdpa_cdna::SdpaProblem problem;
    problem.batch = 2;
    problem.numHeads = 4;
    problem.numKvHeads = 2;
    problem.seqLenQ = 300;
    problem.seqLenKv = 300;
    const flydsl_sdpa_cdna::CdnaTile split{false, 128, false, false, 4, 128};
    const auto slices = [&](int64_t headDimV) {
        problem.headDim = headDimV;
        problem.headDimV = headDimV;
        const auto grid = flydsl_sdpa_cdna::candidateGrid(problem, split);
        return grid.has_value() ? (*grid)[2] : int64_t{-1};
    };
    EXPECT_EQ(slices(512), 4);
    EXPECT_EQ(slices(504), 4);
    EXPECT_EQ(slices(392), 4);
    EXPECT_EQ(slices(384), 3);
    EXPECT_EQ(slices(264), 3);
    EXPECT_EQ(slices(256), 2);
    EXPECT_EQ(slices(64), 1);
    const flydsl_sdpa_cdna::CdnaTile unsplit{false, 128, false, false, 1, 0};
    problem.headDimV = 200;
    const auto grid = flydsl_sdpa_cdna::candidateGrid(problem, unsplit);
    ASSERT_TRUE(grid.has_value());
    EXPECT_EQ((*grid)[2], 1);
}

TEST(TestFlydslSdpaCdnaKernelMatch, AdmitsAnyHeadCountBecauseTheyAreKernelArguments)
{
    for(const auto& [heads, kvHeads] : {std::pair<int64_t, int64_t>{8, 8},
                                        std::pair<int64_t, int64_t>{16, 1},
                                        std::pair<int64_t, int64_t>{40, 5},
                                        std::pair<int64_t, int64_t>{64, 8}})
    {
        auto spec = cdnaSpec();
        spec.heads = heads;
        spec.kvHeads = kvHeads;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto bound = matchesGraph(FLYDSL_SDPA_CDNA, fixture.context());
        ASSERT_TRUE(bound.has_value()) << heads << "/" << kvHeads;
        EXPECT_TRUE(matchesCdnaKernel(fixture.context(), makeCdnaKernel(), *bound))
            << heads << "/" << kvHeads;
    }
}

TEST(TestFlydslSdpaCdnaKernelMatch, DeclinesEachBakedFieldThatDisagrees)
{
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(cdnaSpec()));
    const auto bound = matchesGraph(FLYDSL_SDPA_CDNA, fixture.context());
    ASSERT_TRUE(bound.has_value());
    const auto declines = [&](const KernelDefinition& kernel) {
        return !matchesCdnaKernel(fixture.context(), kernel, *bound);
    };
    EXPECT_TRUE(declines(makeCdnaKernel("dualwave", 64)));
    EXPECT_TRUE(declines(makeCdnaKernel("dualwave", 128, 1)));
    EXPECT_TRUE(declines(makeCdnaKernel("dualwave", 128, 0, "f16")));
}

// The dual-wave kernel's wave count follows its row tile, and the tile the head dim: 256 rows
// (8 waves) at 64 and 128, 128 rows (4 waves) at 256 (vendored-kernel modification 43). An
// object whose tile disagrees with its head dim would launch the wrong workgroup: declined.
TEST(TestFlydslSdpaCdnaKernelMatch, RunsTheDualwaveTileItsHeadDimBuildsOnly)
{
    auto spec = cdnaSpec();
    spec.headDim = 256;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    const auto bound = matchesGraph(FLYDSL_SDPA_CDNA, fixture.context());
    ASSERT_TRUE(bound.has_value());
    EXPECT_TRUE(matchesCdnaKernel(
        fixture.context(), makeCdnaKernel("dualwave", 256, 0, "bf16", 128), *bound));
    EXPECT_FALSE(matchesCdnaKernel(
        fixture.context(), makeCdnaKernel("dualwave", 256, 0, "bf16", 256), *bound));

    auto spec192 = cdnaSpec();
    spec192.headDim = 192;
    const GraphFixture f192(buildFlydslSdpaRdnaGraph(spec192));
    const auto b192 = matchesGraph(FLYDSL_SDPA_CDNA, f192.context());
    ASSERT_TRUE(b192.has_value());
    EXPECT_TRUE(
        matchesCdnaKernel(f192.context(), makeCdnaKernel("dualwave", 192, 0, "bf16", 128), *b192));
    EXPECT_FALSE(
        matchesCdnaKernel(f192.context(), makeCdnaKernel("dualwave", 192, 0, "bf16", 256), *b192));

    const GraphFixture narrow(buildFlydslSdpaRdnaGraph(cdnaSpec()));
    const auto narrowBound = matchesGraph(FLYDSL_SDPA_CDNA, narrow.context());
    ASSERT_TRUE(narrowBound.has_value());
    EXPECT_TRUE(matchesCdnaKernel(narrow.context(), makeCdnaKernel("dualwave"), *narrowBound));
    EXPECT_TRUE(matchesCdnaKernel(
        narrow.context(), makeCdnaKernel("dualwave", 128, 0, "bf16", 128), *narrowBound));
    EXPECT_FALSE(matchesCdnaKernel(
        narrow.context(), makeCdnaKernel("dualwave", 128, 0, "bf16", 64), *narrowBound));
}

TEST(TestFlydslSdpaCdnaKernelMatch, RunsTheOffsetZeroObjectOnlyAtOffsetZero)
{
    const auto admits = [](SdpaMask mask, int64_t sq, int64_t skv, const KernelDefinition& kernel) {
        auto spec = cdnaSpec();
        spec.mask = mask;
        spec.seqLenQ = sq;
        spec.seqLenKv = skv;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto bound = matchesGraph(FLYDSL_SDPA_CDNA, fixture.context());
        return bound.has_value() && matchesCdnaKernel(fixture.context(), kernel, *bound);
    };
    const auto offsetZero = makeCdnaKernel("dualwave", 128, 1, "bf16", 256, 0, 0);
    const auto anyOffset = makeCdnaKernel("dualwave", 128, 1, "bf16", 256, 0, 1);
    EXPECT_TRUE(admits(SdpaMask::BOTTOM_RIGHT_CAUSAL, 256, 256, offsetZero));
    EXPECT_TRUE(admits(SdpaMask::TOP_LEFT_CAUSAL, 256, 1024, offsetZero));
    EXPECT_FALSE(admits(SdpaMask::BOTTOM_RIGHT_CAUSAL, 256, 1024, offsetZero));
    EXPECT_TRUE(admits(SdpaMask::BOTTOM_RIGHT_CAUSAL, 256, 1024, anyOffset));
}

TEST(TestFlydslSdpaCdnaKernelMatch, DeclinesATileWhosePaddingRowsPassThirtyTwoBits)
{
    // BSHD with 131072 query heads: the sequence stride is 2^24 elements. Two query rows fit,
    // but a tile's padding rows are addressed past them: at 128 or 256 rows the last one's
    // byte offset passes 2^31 and would wrap onto a real row; at 64 rows it does not.
    auto spec = cdnaSpec();
    spec.heads = 131072;
    spec.kvHeads = 1;
    spec.seqLenQ = 2;
    spec.seqLenKv = 256;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    const auto bound = matchesGraph(FLYDSL_SDPA_CDNA, fixture.context());
    ASSERT_TRUE(bound.has_value());
    EXPECT_TRUE(matchesCdnaKernel(
        fixture.context(), makeCdnaKernel("generic", 128, 1, "bf16", 64), *bound));
    EXPECT_FALSE(matchesCdnaKernel(
        fixture.context(), makeCdnaKernel("generic", 128, 1, "bf16", 128), *bound));
    EXPECT_FALSE(matchesCdnaKernel(fixture.context(), makeCdnaKernel("dualwave", 128, 1), *bound));
}

/// Whether the CDNA graph matcher binds @p spec and @p kernel's own engine admits it, on a
/// device with @p computeUnits compute units (0: the test default, which reports none).
bool cdnaAdmits(const SdpaGraphSpec& spec, const KernelDefinition& kernel, int computeUnits = 0)
{
    auto properties = testDeviceProperties();
    properties.multiProcessorCount = computeUnits;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec), properties);
    const auto bound = matchesGraph(FLYDSL_SDPA_CDNA, fixture.context());
    return bound.has_value() && matchesCdnaKernel(fixture.context(), kernel, *bound);
}

TEST(TestFlydslSdpaCdnaKernelMatch, RunsABiasTheVectorizedObjectsCannotReadOnTheStridedOnes)
{
    // Each bias the vectorized objects (the dual-wave kernel's and the generic kernel's
    // other bias objects) cannot read, one gate each, beside the bf16 bias they read: the
    // strided objects (vendored-kernel modification 31) read every one.
    auto base = cdnaSpec();
    base.withBias = true;
    base.biasDataType = DataType::BFLOAT16;
    base.biasDims = {1, 1, 256, 256};
    base.biasStrides = {65536, 65536, 256, 1};
    const auto edited = [&base](const std::function<void(SdpaGraphSpec&)>& edit) {
        auto spec = base;
        edit(spec);
        return spec;
    };
    const std::vector<std::pair<std::string, SdpaGraphSpec>> unread{
        {"f32", edited([](SdpaGraphSpec& s) { s.biasDataType = DataType::FLOAT; })},
        {"broadcast along the keys", edited([](SdpaGraphSpec& s) {
             s.biasDims = {1, 1, 256, 1};
             s.biasStrides = {256, 256, 1, 1};
         })},
        {"keys not contiguous",
         edited([](SdpaGraphSpec& s) { s.biasStrides = {131072, 131072, 512, 2}; })},
        {"a row pitch not a multiple of 8",
         edited([](SdpaGraphSpec& s) { s.biasStrides = {66560, 66560, 260, 1}; })},
        {"a head pitch not a multiple of 8", edited([](SdpaGraphSpec& s) {
             s.biasDims = {1, 32, 256, 256};
             s.biasStrides = {2097280, 65540, 256, 1};
         })},
        {"rows that overlap",
         edited([](SdpaGraphSpec& s) { s.biasStrides = {65536, 65536, 248, 1}; })},
        {"a key length not a multiple of 4", edited([](SdpaGraphSpec& s) {
             s.seqLenKv = 334;
             s.biasDims = {1, 1, 256, 334};
             s.biasStrides = {86016, 86016, 336, 1};
         })},
    };
    const auto kstrided = [] {
        auto kernel = makeCdnaKernel("generic", 128, 0, "bf16", 128, 0, 1, 1, int64_t{128}, 1);
        kernel.metadata[CDNA_BIAS_KSTRIDED_FIELD] = int64_t{1};
        return kernel;
    }();
    const auto vectorBucket
        = makeCdnaKernel("generic", 128, 0, "bf16", 128, 0, 1, 1, int64_t{128}, 1);
    const auto vectorExact = makeCdnaKernel("generic", 128, 0, "bf16", 128, 0, 1, 1);
    const auto dualwave = makeCdnaKernel("dualwave", 128, 0, "bf16", 256, 0, 1, 1);
    // The control: the vectorized objects read the base bias, and so do the strided ones.
    EXPECT_TRUE(cdnaAdmits(base, vectorExact));
    EXPECT_TRUE(cdnaAdmits(base, vectorBucket));
    EXPECT_TRUE(cdnaAdmits(base, dualwave));
    EXPECT_TRUE(cdnaAdmits(base, kstrided));
    for(const auto& [name, spec] : unread)
    {
        SCOPED_TRACE(name);
        EXPECT_FALSE(cdnaAdmits(spec, vectorExact));
        EXPECT_FALSE(cdnaAdmits(spec, vectorBucket));
        EXPECT_FALSE(cdnaAdmits(spec, dualwave));
        EXPECT_TRUE(cdnaAdmits(spec, kstrided));
    }
    // A strided object is a bias object: it serves no graph without a bias.
    EXPECT_FALSE(cdnaAdmits(cdnaSpec(), kstrided));
}

// ---------------------------------------------------------------------------
// The decline log: a bias graph the matcher declines says why at INFO. The size message
// appears only where the (batch, head) view's bytes are what failed.
// ---------------------------------------------------------------------------

/// An f32 bias [1, 1, seq, seq] laid out with queries contiguous and keys @p keyPitch
/// elements apart (a transposed, padded view), over a one-head bf16 graph.
SdpaGraphSpec permutedF32BiasSpec(int64_t seq, int64_t keyPitch)
{
    auto spec = cdnaSpec();
    spec.heads = 1;
    spec.kvHeads = 1;
    spec.seqLenQ = seq;
    spec.seqLenKv = seq;
    spec.withBias = true;
    spec.biasDataType = DataType::FLOAT;
    spec.biasDims = {1, 1, seq, seq};
    spec.biasStrides = {seq * keyPitch, seq * keyPitch, 1, keyPitch};
    return spec;
}

TEST(TestFlydslSdpaCdnaBiasDeclineLog, NamesTheViewBytesWhereThe32BitSizeCheckFailed)
{
    // 8999 * 65536 + 9000 f32 elements = 2.36e9 bytes, past 2^31 - 1. The same graph with a
    // packed bias is served, so the bias view's size is the only cause.
    auto packed = permutedF32BiasSpec(9000, 9000);
    packed.biasStrides.clear();
    ASSERT_TRUE(cdnaGraphMatch(packed).has_value());

    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    EXPECT_FALSE(cdnaGraphMatch(permutedF32BiasSpec(9000, 65536)).has_value());
    EXPECT_TRUE(
        recorder.hasLogContaining(HIPDNN_SEV_INFO, "flydsl_sdpa declined the graph [bias]"));
    // One query-tile view (up to 256 rows) spans 2359034880 bytes.
    EXPECT_TRUE(
        recorder.hasLogContaining(HIPDNN_SEV_INFO, "one query-tile view spans 2359034880 bytes"));
    EXPECT_TRUE(
        recorder.hasLogContaining(HIPDNN_SEV_INFO, "past the 32-bit limit of 2147483647 bytes"));
}

TEST(TestFlydslSdpaCdnaBiasDeclineLog, GivesAGenericReasonForABiasThatFailsAnotherCheck)
{
    // A key extent that is neither 1 nor Skv: no object reads it, whatever its size.
    auto spec = cdnaSpec();
    spec.withBias = true;
    spec.biasDataType = DataType::BFLOAT16;
    spec.biasDims = {1, 1, 256, 255};
    spec.biasStrides = {65280, 65280, 255, 1};

    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    EXPECT_FALSE(cdnaGraphMatch(spec).has_value());
    EXPECT_TRUE(
        recorder.hasLogContaining(HIPDNN_SEV_INFO, "flydsl_sdpa declined the graph [bias]"));
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "bias (uid "));
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "is not one the kernels read"));
    EXPECT_FALSE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "past the 32-bit limit"));
}

TEST(TestFlydslSdpaCdnaBiasDeclineLog, LogsNoBiasDeclineForAViewWithinThe32BitLimit)
{
    // 8191 * 57344 + 8192 f32 elements = 1.88e9 bytes: served, so nothing is logged.
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    EXPECT_TRUE(cdnaGraphMatch(permutedF32BiasSpec(8192, 57344)).has_value());
    EXPECT_FALSE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "declined the graph [bias]"));
}

TEST(TestFlydslSdpaCdnaBiasDeclineLog, NamesTheUidOfABiasTheGraphDoesNotHold)
{
    auto spec = cdnaSpec();
    spec.extraAttributes = [](hipdnn_flatbuffers_sdk::data_objects::SdpaAttributesBuilder& b) {
        b.add_attn_mask_tensor_uid(42);
    };

    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    EXPECT_FALSE(cdnaGraphMatch(spec).has_value());
    EXPECT_TRUE(
        recorder.hasLogContaining(HIPDNN_SEV_INFO, "flydsl_sdpa declined the graph [bias]"));
    EXPECT_TRUE(
        recorder.hasLogContaining(HIPDNN_SEV_INFO, "bias tensor (uid 42) is not in the graph"));
}

// ---------------------------------------------------------------------------
// The softmax scale: any finite one up to 2^20 in magnitude, zero and negative included. The
// CDNA objects without a bias keep raw scores, so a scale that needs scaled scores runs on the
// bias objects with a zero bias, where a [1, 1, 1, Skv] bias in the query's dtype would.
// ---------------------------------------------------------------------------

constexpr const char* CDNA_ZERO_BIAS_TOKEN = "flydsl_sdpa_cdna.bias.zero";
constexpr const char* CDNA_BIAS_VECTORIZED_TOKEN = "flydsl_sdpa_cdna.bias.vectorized";

class TestFlydslSdpaCdnaScale : public ::testing::TestWithParam<SdpaScaleAccept>
{
};

TEST_P(TestFlydslSdpaCdnaScale, TakesTheScaleAndSaysWhetherItRunsOnTheZeroBias)
{
    auto spec = cdnaSpec();
    spec.scaleKind = GetParam().kind;
    spec.scale = GetParam().scale;
    const auto bound = cdnaGraphMatch(spec);
    ASSERT_TRUE(bound.has_value());
    EXPECT_EQ(tryGetBoundInt(*bound, CDNA_ZERO_BIAS_TOKEN), GetParam().scaledScores ? 1 : 0);
    spec.withBias = true;
    spec.biasDataType = DataType::BFLOAT16;
    const auto biased = cdnaGraphMatch(spec);
    ASSERT_TRUE(biased.has_value());
    EXPECT_EQ(tryGetBoundInt(*biased, CDNA_ZERO_BIAS_TOKEN), 0);
}

INSTANTIATE_TEST_SUITE_P(,
                         TestFlydslSdpaCdnaScale,
                         ::testing::ValuesIn(sdpaScaleAccepts()),
                         [](const auto& info) { return info.param.name; });

TEST(TestFlydslSdpaCdnaScaleBinding, ARuntimeScaleIsNotKnownAtMatchAndRunsOnThePlainObjects)
{
    auto spec = cdnaSpec();
    spec.scaleKind = SdpaScale::RUNTIME_TENSOR;
    spec.scale = -0.5F;
    const auto bound = cdnaGraphMatch(spec);
    ASSERT_TRUE(bound.has_value());
    EXPECT_EQ(tryGetBoundInt(*bound, CDNA_ZERO_BIAS_TOKEN), 0);
    EXPECT_TRUE(cdnaAdmits(spec, makeCdnaKernel("generic", 128, 0, "bf16", 128)));
}

TEST(TestFlydslSdpaCdnaScaleGraphMatch, DeclinesAZeroBiasWhereAGraphsOwnBiasDeclines)
{
    // Packed sequences take no bias: a scale that needs scaled scores declines there, and a
    // positive one is taken (the control). f32 runs it on its strided bias builds
    // (TestFlydslSdpaCdnaF32Graph).
    auto packed = cdnaPackedSpec();
    packed.scaleKind = SdpaScale::VALUE;
    ASSERT_TRUE(cdnaGraphMatch(packed).has_value());
    packed.scale = 0.0F;
    EXPECT_FALSE(cdnaGraphMatch(packed).has_value());
}

TEST(TestFlydslSdpaCdnaScaleGraphMatch, SaysWhetherTheVectorizedObjectsReadTheZeroBias)
{
    // As for a [1, 1, 1, Skv] bias: keys in runs of 4.
    auto spec = cdnaSpec();
    spec.scaleKind = SdpaScale::VALUE;
    spec.scale = -0.125F;
    auto bound = cdnaGraphMatch(spec);
    ASSERT_TRUE(bound.has_value());
    EXPECT_EQ(tryGetBoundInt(*bound, CDNA_BIAS_VECTORIZED_TOKEN), 1);
    spec.seqLenKv = 334;
    bound = cdnaGraphMatch(spec);
    ASSERT_TRUE(bound.has_value());
    EXPECT_EQ(tryGetBoundInt(*bound, CDNA_BIAS_VECTORIZED_TOKEN), 0);
}

TEST(TestFlydslSdpaCdnaScaleKernelMatch, RunsANonPositiveScaleOnTheBiasObjects)
{
    const auto kstrided = [] {
        auto kernel = makeCdnaKernel("generic", 128, 0, "bf16", 128, 0, 1, 1, int64_t{128}, 1);
        kernel.metadata[CDNA_BIAS_KSTRIDED_FIELD] = int64_t{1};
        return kernel;
    }();
    const auto plain = makeCdnaKernel("generic", 128, 0, "bf16", 128);
    const auto vectorExact = makeCdnaKernel("generic", 128, 0, "bf16", 128, 0, 1, 1);
    const auto dualwave = makeCdnaKernel("dualwave", 128, 0, "bf16", 256, 0, 1, 1);
    const auto dualwavePlain = makeCdnaKernel("dualwave", 128, 0, "bf16", 256);
    const auto decode = makeCdnaKernel("decode", 128, 0, "bf16", 64);
    for(const float scale : {0.0F, -0.0F, -0.125F, 1.0e-40F})
    {
        SCOPED_TRACE(scale);
        auto spec = cdnaSpec();
        spec.scaleKind = SdpaScale::VALUE;
        spec.scale = scale;
        EXPECT_FALSE(cdnaAdmits(spec, plain));
        EXPECT_FALSE(cdnaAdmits(spec, dualwavePlain));
        EXPECT_TRUE(cdnaAdmits(spec, vectorExact));
        EXPECT_TRUE(cdnaAdmits(spec, dualwave));
        EXPECT_TRUE(cdnaAdmits(spec, kstrided));
        // The split decode objects have no bias twins.
        auto decoding = spec;
        decoding.seqLenQ = 1;
        decoding.seqLenKv = 4096;
        EXPECT_FALSE(cdnaAdmits(decoding, decode));
        // A key length the vectorized objects do not read: the strided ones only.
        spec.seqLenKv = 334;
        EXPECT_FALSE(cdnaAdmits(spec, vectorExact));
        EXPECT_FALSE(cdnaAdmits(spec, dualwave));
        EXPECT_TRUE(cdnaAdmits(spec, kstrided));
    }
    // The control: a normal positive scale stays on the plain objects.
    auto spec = cdnaSpec();
    spec.scaleKind = SdpaScale::VALUE;
    spec.scale = std::numeric_limits<float>::min();
    EXPECT_TRUE(cdnaAdmits(spec, plain));
    EXPECT_TRUE(cdnaAdmits(spec, dualwavePlain));
    EXPECT_FALSE(cdnaAdmits(spec, vectorExact));
    EXPECT_FALSE(cdnaAdmits(spec, kstrided));
    auto decoding = spec;
    decoding.seqLenQ = 1;
    decoding.seqLenKv = 4096;
    EXPECT_TRUE(cdnaAdmits(decoding, decode));
}

TEST(TestFlydslSdpaCdnaScaleWorkspace, HoldsTheZeroBiasAfterWhatTheLaunchTakesAlready)
{
    namespace sdpa = hip_kernel_provider::kernel_ingestor_engine::flydsl_sdpa;
    auto spec = cdnaSpec();
    spec.scaleKind = SdpaScale::VALUE;
    spec.scale = -0.125F;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    const auto bound = matchesGraph(FLYDSL_SDPA_CDNA, fixture.context());
    ASSERT_TRUE(bound.has_value());
    const auto& handler = dispatchHandler(FLYDSL_SDPA_CDNA);
    const auto vectorExact = makeCdnaKernel("generic", 128, 0, "bf16", 128, 0, 1, 1);
    EXPECT_EQ(handler.workspaceBytes(fixture.context(), *bound, vectorExact),
              sdpa::zeroBiasBytes(spec.seqLenKv));
    // With a dropout seed given by value, after its 16 bytes.
    setDropout(spec, 0.25F);
    spec.passByValueTensors.insert(FLYDSL_SDPA_RDNA_DROPOUT_SEED_UID);
    const GraphFixture dropping(buildFlydslSdpaRdnaGraph(spec));
    const auto droppingBound = matchesGraph(FLYDSL_SDPA_CDNA, dropping.context());
    ASSERT_TRUE(droppingBound.has_value());
    auto dropoutBias = vectorExact;
    dropoutBias.metadata[CDNA_HAS_DROPOUT_FIELD] = int64_t{1};
    EXPECT_EQ(handler.workspaceBytes(dropping.context(), *droppingBound, dropoutBias),
              16U + sdpa::zeroBiasBytes(spec.seqLenKv));
    for(const float scale : {0.0F, -0.3F})
    {
        auto f32Spec = cdnaSpec();
        f32Spec.dataType = DataType::FLOAT;
        f32Spec.headDim = 64;
        f32Spec.seqLenKv = 256;
        f32Spec.scaleKind = SdpaScale::VALUE;
        f32Spec.scale = scale;
        const GraphFixture f32Fixture(buildFlydslSdpaRdnaGraph(f32Spec));
        const auto f32Bound = matchesGraph(FLYDSL_SDPA_CDNA, f32Fixture.context());
        ASSERT_TRUE(f32Bound.has_value());
        const auto f32Vector = makeCdnaKernel("generic", 64, 0, "f32", 64, 0, 1, 1, int64_t{64}, 1);
        EXPECT_EQ(handler.workspaceBytes(f32Fixture.context(), *f32Bound, f32Vector), size_t{1024});
    }
}

TEST(TestFlydslSdpaCdnaKernelMatch, AddsABiasAtABucketHeadDim)
{
    // A bias at head dim 96 on a bucket bias object; the plain bucket object declines it.
    auto bucket = cdnaSpec();
    bucket.headDim = 96;
    bucket.withBias = true;
    bucket.biasDataType = DataType::BFLOAT16;
    EXPECT_TRUE(cdnaAdmits(
        bucket, makeCdnaKernel("generic", 128, 0, "bf16", 128, 0, 1, 1, int64_t{128}, 1)));
    EXPECT_FALSE(cdnaAdmits(
        bucket, makeCdnaKernel("generic", 128, 0, "bf16", 128, 0, 1, 0, int64_t{128}, 1)));
}

TEST(TestFlydslSdpaCdnaKernelMatch, AddsABiasWithASink)
{
    // A bias with a sink on a bias and sink object; the sink object without a bias and the
    // bias object without a sink decline it.
    auto sink = cdnaSpec();
    sink.withBias = true;
    sink.biasDataType = DataType::BFLOAT16;
    sink.withSink = true;
    const auto withSink = [](int64_t hasBias) {
        auto kernel = makeCdnaKernel("generic", 128, 0, "bf16", 128, 0, 1, hasBias);
        kernel.metadata["has_sink"] = int64_t{1};
        return kernel;
    };
    EXPECT_TRUE(cdnaAdmits(sink, withSink(1)));
    EXPECT_FALSE(cdnaAdmits(sink, withSink(0)));
    EXPECT_FALSE(cdnaAdmits(sink, makeCdnaKernel("generic", 128, 0, "bf16", 128, 0, 1, 1)));
    // A bias the vectorized objects do not read -- f32, or broadcast along the keys -- runs
    // with a sink on the strided sink-and-bias objects alone (COVERAGE.md section 7.5 item
    // 16), which read the vectorized ones' bias too.
    auto stridedWithSink = withSink(1);
    stridedWithSink.metadata["bias_kstrided"] = int64_t{1};
    auto f32Sink = sink;
    f32Sink.biasDataType = DataType::FLOAT;
    auto keyBroadcastSink = sink;
    keyBroadcastSink.biasDims = {1, 32, 256, 1};
    for(const auto& spec : {f32Sink, keyBroadcastSink})
    {
        EXPECT_FALSE(cdnaAdmits(spec, withSink(1)));
        EXPECT_TRUE(cdnaAdmits(spec, stridedWithSink));
    }
    EXPECT_TRUE(cdnaAdmits(sink, stridedWithSink));
    // Without a sink, the strided sink object declines; without a bias, it declines too.
    auto f32NoSink = f32Sink;
    f32NoSink.withSink = false;
    EXPECT_FALSE(cdnaAdmits(f32NoSink, stridedWithSink));
}

TEST(TestFlydslSdpaCdnaKernelMatch, DeclinesATileWhoseQueryOrOutputPaddingRowsPassThirtyTwoBits)
{
    // Q's and O's padding rows are bounded each on its own. Q alone: Q/K 192 wide and V/O
    // 128 (an MLA object), 65536 query heads, so Q's sequence stride is half again O's.
    // At 128-row tiles Q's last padding row passes 2^31 bytes and O's does not; at 64 both
    // fit.
    auto queryOnly = cdnaSpec();
    queryOnly.heads = 65536;
    queryOnly.kvHeads = 1;
    queryOnly.headDim = 192;
    queryOnly.valueHeadDim = 128;
    queryOnly.seqLenQ = 2;
    queryOnly.mask = SdpaMask::TOP_LEFT_CAUSAL;
    const auto mlaTile = [](int64_t blockM) {
        return makeCdnaKernel("generic", 256, 1, "bf16", blockM, 0, 1, 0, int64_t{128}, 1);
    };
    EXPECT_TRUE(cdnaAdmits(queryOnly, mlaTile(64)));
    EXPECT_FALSE(cdnaAdmits(queryOnly, mlaTile(128)));

    // O alone: a padded O row pitch of 2^24 elements, Q packed.
    auto outputOnly = cdnaSpec();
    outputOnly.seqLenQ = 2;
    outputOnly.mask = SdpaMask::TOP_LEFT_CAUSAL;
    outputOnly.outputSequenceStride = int64_t{1} << 24;
    EXPECT_TRUE(cdnaAdmits(outputOnly, makeCdnaKernel("generic", 128, 1, "bf16", 64)));
    EXPECT_FALSE(cdnaAdmits(outputOnly, makeCdnaKernel("generic", 128, 1, "bf16", 128)));
}

TEST(TestFlydslSdpaCdnaKernelMatch, DeclinesASplitObjectWhoseOutputPassesThirtyTwoBits)
{
    // The merge kernel stores O at one 32-bit byte offset over the whole tensor: four batches
    // of 65536 queries x 32 heads x 128 reach 2^31 bytes, though each (batch, head) slice
    // is far inside; two batches fit.
    auto spec = cdnaSpec();
    spec.batch = 4;
    spec.seqLenQ = 65536;
    const auto split = makeCdnaKernel("decode", 128, 0, "bf16", 64);
    EXPECT_FALSE(cdnaAdmits(spec, split));
    spec.batch = 2;
    EXPECT_TRUE(cdnaAdmits(spec, split));
}

TEST(TestFlydslSdpaCdnaKernelMatch, DeclinesAPackedObjectWhoseQueryGroupPassesThirtyTwoBits)
{
    // A packed object views one KV head's group of query heads as one buffer. Absorbed MLA,
    // BSHD, 16 query heads over one KV head: at 116509 queries each Q slice is just inside
    // 2^31 bytes, but the group reaches 15 heads (8640 elements) further, past it; O, 512
    // wide, fits whole. At 116000 queries the group fits too.
    auto spec = cdnaSpec();
    spec.headDim = 576;
    spec.valueHeadDim = 512;
    spec.heads = 16;
    spec.kvHeads = 1;
    spec.seqLenQ = 116509;
    const auto packed = makeCdnaKernel("decode", 576, 0, "bf16", 64, 0, 1, 0, int64_t{512});
    EXPECT_FALSE(cdnaAdmits(spec, packed));
    spec.seqLenQ = 116000;
    EXPECT_TRUE(cdnaAdmits(spec, packed));
}

TEST(TestFlydslSdpaCdnaKernelMatch, DeclinesALaunchPastThirtyTwoBitWorkItems)
{
    // HIP refuses a launch whose workgroups times workgroup size passes 2^32 on an axis. The
    // generic kernel flattens (batch, query tile, query head) onto x with 128 threads (a
    // 64-row tile): one tile and one head per batch makes x the batch, so 2^25 batches is
    // 2^32 work-items and 2^25 - 1 fit.
    auto generic = cdnaSpec();
    generic.heads = 1;
    generic.kvHeads = 1;
    generic.seqLenQ = 64;
    generic.batch = int64_t{1} << 25;
    const auto tile = makeCdnaKernel("generic", 128, 0, "bf16", 64);
    EXPECT_FALSE(cdnaAdmits(generic, tile));
    generic.batch = (int64_t{1} << 25) - 1;
    EXPECT_TRUE(cdnaAdmits(generic, tile));

    // The dual-wave kernel's x is the query heads, 512 threads (a 256-row tile): 2^23 heads
    // (BHSD, one batch, so no batch stride steps past them) is 2^32 work-items; 2^23 - 1 fit.
    auto dualwave = cdnaSpec();
    dualwave.layout = SdpaLayout::BHSD;
    dualwave.kvHeads = 1;
    dualwave.heads = int64_t{1} << 23;
    EXPECT_FALSE(cdnaAdmits(dualwave, makeCdnaKernel()));
    dualwave.heads = (int64_t{1} << 23) - 1;
    EXPECT_TRUE(cdnaAdmits(dualwave, makeCdnaKernel()));
}

TEST(TestFlydslSdpaCdnaKernelMatch, DeclinesASplitWorkspacePastThirtyTwoBits)
{
    // A device with a very large compute-unit count splits seqLenQ=1 keys 32 ways: the
    // partials of 65536 batches x 32 heads x 129 floats per split then pass 2^31 bytes.
    // With the test default (no compute units reported) the same graph runs unsplit.
    auto spec = cdnaSpec();
    spec.batch = 1 << 16;
    spec.heads = 32;
    spec.kvHeads = 1;
    spec.seqLenQ = 1;
    spec.seqLenKv = 16384;
    const auto split = makeCdnaKernel("decode", 128, 0, "bf16", 64);
    EXPECT_FALSE(cdnaAdmits(spec, split, 1 << 24));
    EXPECT_TRUE(cdnaAdmits(spec, split));
}

TEST(TestFlydslSdpaCdnaKernelMatch, SizesTheSplitWorkspaceForEachPartialAndItsLse)
{
    // The launch lays the split workspace out as the f32 partial O, Dv per (batch, query
    // head, query position, split), then each partial's LSE: B * H * Sq * splits * (Dv + 1)
    // f32s, and the caller allocates what workspaceBytes reports. The split count is the
    // engine's own choice, so the size must be a whole number of splits of that row, between
    // 2 and 64. One stat short per row is not: Dv and Dv + 1 are coprime and Dv + 1 > 64.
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
    for(const auto& shape : {Shape{1, 32, 8, 1, 8192, 128, 0},
                             Shape{2, 16, 2, 1, 20000, 64, 0},
                             Shape{1, 8, 8, 3, 4096, 128, 304},
                             Shape{3, 4, 1, 2, 70000, 64, 80}})
    {
        SCOPED_TRACE("B " + std::to_string(shape.batch) + ", H " + std::to_string(shape.heads)
                     + ", Sq " + std::to_string(shape.seqLenQ) + ", Skv "
                     + std::to_string(shape.seqLenKv) + ", D " + std::to_string(shape.headDim));
        auto spec = cdnaSpec();
        spec.batch = shape.batch;
        spec.heads = shape.heads;
        spec.kvHeads = shape.kvHeads;
        spec.seqLenQ = shape.seqLenQ;
        spec.seqLenKv = shape.seqLenKv;
        spec.headDim = shape.headDim;
        auto properties = testDeviceProperties();
        properties.multiProcessorCount = shape.computeUnits;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec), properties);
        const auto bound = matchesGraph(FLYDSL_SDPA_CDNA, fixture.context());
        ASSERT_TRUE(bound.has_value());
        const auto kernel = makeCdnaKernel("decode", shape.headDim, 0, "bf16", 64);
        ASSERT_TRUE(matchesCdnaKernel(fixture.context(), kernel, *bound));
        const auto bytes = dispatchHandler(FLYDSL_SDPA_CDNA_DECODE)
                               .workspaceBytes(fixture.context(), *bound, kernel);
        const auto perSplit
            = static_cast<size_t>(shape.batch * shape.heads * shape.seqLenQ * (shape.headDim + 1))
              * sizeof(float);
        EXPECT_EQ(bytes % perSplit, 0U) << bytes << " bytes";
        EXPECT_GE(bytes / perSplit, 2U) << bytes << " bytes";
        EXPECT_LE(bytes / perSplit, 64U) << bytes << " bytes";
    }
}

TEST(TestFlydslSdpaCdnaKernelMatch, RunsAnyDiagonalOnTheGenericAndDecodeObjects)
{
    // Only the dual-wave kernel bakes the diagonal; the generic and decode objects take any
    // offset (here 768 and 8191) as an argument.
    auto prefill = cdnaSpec();
    prefill.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    prefill.seqLenKv = 1024;
    EXPECT_TRUE(cdnaAdmits(prefill, makeCdnaKernel("generic", 128, 1, "bf16", 128)));
    auto decode = cdnaSpec();
    decode.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    decode.seqLenQ = 1;
    decode.seqLenKv = 8192;
    EXPECT_TRUE(cdnaAdmits(decode, makeCdnaKernel("decode", 128, 1, "bf16", 64)));
}

TEST(TestFlydslSdpaCdnaKernelMatch, RunsADiagonalPastTheKeysOnlyOnTheGenericPrefillObjects)
{
    // The generic prefill objects clamp each row's diagonal to the last key (modification
    // 30); the dual-wave and split decode objects mask their last KV tile's padding with the
    // diagonal alone, so they decline a diagonal that passes the keys, the dual-wave
    // offset-0 object included (top-left with more queries than keys is offset 0).
    auto topLeft = cdnaSpec();
    topLeft.mask = SdpaMask::TOP_LEFT_CAUSAL;
    topLeft.seqLenQ = 512;
    topLeft.seqLenKv = 256;
    auto band = cdnaSpec();
    band.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    band.rightBound = 1;
    auto shortQuery = cdnaSpec();
    shortQuery.mask = SdpaMask::TOP_LEFT_CAUSAL;
    shortQuery.seqLenQ = 40;
    shortQuery.seqLenKv = 20;
    for(const auto& [name, spec] : {std::pair{"top-left, Sq > Skv", topLeft},
                                    std::pair{"band one past the keys", band},
                                    std::pair{"40 queries over 20 keys", shortQuery}})
    {
        SCOPED_TRACE(name);
        EXPECT_TRUE(cdnaAdmits(spec, makeCdnaKernel("generic", 128, 1, "bf16", 128)));
        EXPECT_FALSE(cdnaAdmits(spec, makeCdnaKernel("decode", 128, 1, "bf16", 64)));
        EXPECT_FALSE(cdnaAdmits(spec, makeCdnaKernel("dualwave", 128, 1)));
        EXPECT_FALSE(cdnaAdmits(spec, makeCdnaKernel("dualwave", 128, 1, "bf16", 256, 0, 0)));
    }
    // The control: the same diagonals inside the keys stay on the dual-wave and decode
    // objects, and a non-causal graph with more queries than keys is no diagonal at all.
    auto inside = band;
    inside.rightBound = 0;
    EXPECT_TRUE(cdnaAdmits(inside, makeCdnaKernel("dualwave", 128, 1)));
    EXPECT_TRUE(cdnaAdmits(inside, makeCdnaKernel("decode", 128, 1, "bf16", 64)));
    auto nonCausal = topLeft;
    nonCausal.mask = SdpaMask::NONE;
    EXPECT_TRUE(cdnaAdmits(nonCausal, makeCdnaKernel("dualwave", 128, 0)));
    EXPECT_TRUE(cdnaAdmits(nonCausal, makeCdnaKernel("decode", 128, 0, "bf16", 64)));
}

TEST(TestFlydslSdpaCdnaKernelMatch, RunsAnExact512PrefillGraphOnTheExactObject)
{
    // The exact 512/512 prefill objects serve 512/512 only: a narrower Q/K, a narrower V, or a
    // bias (no 512 bias object) declines on them.
    auto spec = cdnaSpec();
    spec.heads = 1;
    spec.kvHeads = 1;
    spec.headDim = 512;
    auto wide = makeCdnaKernel("generic", 512, 0, "bf16", 128);
    wide.metadata["dv_split"] = int64_t{4};
    EXPECT_TRUE(cdnaAdmits(spec, wide));
    auto narrower = spec;
    narrower.headDim = 504;
    EXPECT_FALSE(cdnaAdmits(narrower, wide));
    auto mla = spec;
    mla.valueHeadDim = 256;
    EXPECT_FALSE(cdnaAdmits(mla, wide));
    auto bias = spec;
    bias.withBias = true;
    bias.biasDataType = bias.dataType;
    EXPECT_FALSE(cdnaAdmits(bias, wide));
}

TEST(TestFlydslSdpaCdnaKernelMatch, RunsADiagonalThatShowsEveryKeyOnEveryNonCausalObject)
{
    // A band wide enough that every row sees every key binds as no mask, so the dual-wave and
    // split decode objects' non-causal builds serve it beside the generic one, and no causal
    // object does. One key short of that, it stays on the generic causal objects alone.
    auto everyKey = cdnaSpec();
    everyKey.mask = SdpaMask::TOP_LEFT_CAUSAL;
    everyKey.seqLenQ = 512;
    everyKey.seqLenKv = 256;
    everyKey.rightBound = 255;
    for(const auto& kernel : {makeCdnaKernel("generic", 128, 0, "bf16", 128),
                              makeCdnaKernel("decode", 128, 0, "bf16", 64),
                              makeCdnaKernel("dualwave", 128, 0)})
    {
        SCOPED_TRACE(kernel.name);
        EXPECT_TRUE(cdnaAdmits(everyKey, kernel));
    }
    EXPECT_FALSE(cdnaAdmits(everyKey, makeCdnaKernel("generic", 128, 1, "bf16", 128)));
    auto oneShort = everyKey;
    oneShort.rightBound = 254;
    EXPECT_TRUE(cdnaAdmits(oneShort, makeCdnaKernel("generic", 128, 1, "bf16", 128)));
    EXPECT_FALSE(cdnaAdmits(oneShort, makeCdnaKernel("decode", 128, 1, "bf16", 64)));
    EXPECT_FALSE(cdnaAdmits(oneShort, makeCdnaKernel("dualwave", 128, 0)));
}

TEST(TestFlydslSdpaCdnaKernelMatch, RunsALeftOnlyWindowOnTheGenericCausalObjects)
{
    // A left bound alone runs on the generic causal prefill objects, whose clamp holds the
    // diagonal past the keys (modification 30); the dual-wave objects decline any window and the
    // split decode objects a diagonal past the keys. At one query row the diagonal is Skv - 1,
    // inside the keys, so split decode serves it at either corner, but not under top-left
    // padding, where a batch with fewer keys sees its diagonal pass them.
    auto leftOnly = cdnaSpec();
    leftOnly.leftBound = 64;
    EXPECT_TRUE(cdnaAdmits(leftOnly, makeCdnaKernel("generic", 128, 1, "bf16", 128)));
    EXPECT_FALSE(cdnaAdmits(leftOnly, makeCdnaKernel("generic", 128, 0, "bf16", 128)));
    EXPECT_FALSE(cdnaAdmits(leftOnly, makeCdnaKernel("dualwave", 128, 1)));
    EXPECT_FALSE(cdnaAdmits(leftOnly, makeCdnaKernel("dualwave", 128, 0)));
    EXPECT_FALSE(cdnaAdmits(leftOnly, makeCdnaKernel("decode", 128, 1, "bf16", 64)));
    auto oneRow = leftOnly;
    oneRow.seqLenQ = 1;
    oneRow.seqLenKv = 4096;
    oneRow.diagonalAlignment
        = hipdnn_flatbuffers_sdk::data_objects::DiagonalAlignment::BOTTOM_RIGHT;
    EXPECT_TRUE(cdnaAdmits(oneRow, makeCdnaKernel("decode", 128, 1, "bf16", 64)));
    EXPECT_TRUE(cdnaAdmits(oneRow, makeCdnaKernel("generic", 128, 1, "bf16", 128)));
    auto oneRowTopLeft = oneRow;
    oneRowTopLeft.diagonalAlignment.reset();
    EXPECT_TRUE(cdnaAdmits(oneRowTopLeft, makeCdnaKernel("decode", 128, 1, "bf16", 64)));
    setPadding(oneRowTopLeft, {1, 1}, {4096, 1000});
    EXPECT_FALSE(cdnaAdmits(oneRowTopLeft, makeCdnaKernel("decode", 128, 1, "bf16", 64)));
    EXPECT_TRUE(cdnaAdmits(oneRowTopLeft, makeCdnaKernel("generic", 128, 1, "bf16", 128)));
    auto oneRowPadded = oneRow;
    setPadding(oneRowPadded, {1, 1}, {4096, 1000});
    EXPECT_TRUE(cdnaAdmits(oneRowPadded, makeCdnaKernel("decode", 128, 1, "bf16", 64)));
    // Wider than any row reaches: no mask, so every non-causal object serves it.
    auto everyKey = leftOnly;
    everyKey.leftBound = 1000;
    EXPECT_TRUE(cdnaAdmits(everyKey, makeCdnaKernel("dualwave", 128, 0)));
    EXPECT_TRUE(cdnaAdmits(everyKey, makeCdnaKernel("generic", 128, 0, "bf16", 128)));
    EXPECT_FALSE(cdnaAdmits(everyKey, makeCdnaKernel("generic", 128, 1, "bf16", 128)));
}

TEST(TestFlydslSdpaCdnaKernelMatch, RunsASlidingWindowOnlyOnTheGenericKernel)
{
    auto spec = cdnaSpec();
    spec.mask = SdpaMask::SLIDING_WINDOW;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    const auto bound = matchesGraph(FLYDSL_SDPA_CDNA, fixture.context());
    ASSERT_TRUE(bound.has_value());
    EXPECT_TRUE(matchesCdnaKernel(fixture.context(), makeCdnaKernel("dualwave", 128, 1), *bound));
    EXPECT_FALSE(matchesCdnaKernel(
        fixture.context(), makeCdnaKernel("dualwave", 128, 1, "bf16", 256, 0, 0), *bound));
    EXPECT_TRUE(matchesCdnaKernel(
        fixture.context(), makeCdnaKernel("generic", 128, 1, "bf16", 128), *bound));
}

TEST(TestFlydslSdpaCdnaKernelMatch, AddsASinkOnlyOnTheGenericKernel)
{
    auto spec = cdnaSpec();
    spec.withSink = true;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    const auto bound = matchesGraph(FLYDSL_SDPA_CDNA, fixture.context());
    ASSERT_TRUE(bound.has_value());
    auto withSink = makeCdnaKernel("generic", 128, 0, "bf16", 64);
    withSink.metadata["has_sink"] = int64_t{1};
    EXPECT_TRUE(matchesCdnaKernel(fixture.context(), withSink, *bound));
    // A plain object, or the dual-wave kernel, which builds none.
    EXPECT_FALSE(matchesCdnaKernel(
        fixture.context(), makeCdnaKernel("generic", 128, 0, "bf16", 64), *bound));
    EXPECT_FALSE(matchesCdnaKernel(fixture.context(), makeCdnaKernel(), *bound));
    // A sink object does not serve a graph without one.
    const GraphFixture plain(buildFlydslSdpaRdnaGraph(cdnaSpec()));
    const auto plainBound = matchesGraph(FLYDSL_SDPA_CDNA, plain.context());
    ASSERT_TRUE(plainBound.has_value());
    EXPECT_FALSE(matchesCdnaKernel(plain.context(), withSink, *plainBound));
}

TEST(TestFlydslSdpaCdnaKernelMatch, ServesAFloatSinkOnTheSinkObjects)
{
    // A FLOAT sink (vendored-kernel modification 36) binds its head stride in f32 elements and
    // runs on the sink objects; the native passes sink_on SINK_FLOAT.
    auto spec = cdnaSpec();
    spec.withSink = true;
    spec.sinkHeadStride = 3;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    const auto bound = matchesGraph(FLYDSL_SDPA_CDNA, fixture.context());
    ASSERT_TRUE(bound.has_value());
    EXPECT_EQ(tryGetBoundInt(*bound, CDNA_SINK_STRIDE_TOKEN), std::optional<int64_t>(3));
    auto withSink = makeCdnaKernel("generic", 128, 0, "bf16", 64);
    withSink.metadata["has_sink"] = int64_t{1};
    EXPECT_TRUE(matchesCdnaKernel(fixture.context(), withSink, *bound));
    EXPECT_FALSE(matchesCdnaKernel(
        fixture.context(), makeCdnaKernel("generic", 128, 0, "bf16", 64), *bound));
    EXPECT_EQ(flydsl_sdpa_cdna::SINK_OFF, 0);
    EXPECT_EQ(flydsl_sdpa_cdna::SINK_FLOAT, 2);
}

TEST(TestFlydslSdpaCdnaGraphMatch, ServesASixteenBitSinkOnlyInTheQueryDtype)
{
    // A BFLOAT16 or HALF sink equal to the query's dtype is served wherever a FLOAT sink is (the
    // kernels read it with sink_on SINK_QUERY_DTYPE); the 16-bit dtype the query is not
    // declines on the generic, dual-wave and decode engines.
    for(const auto query : {DataType::HALF, DataType::BFLOAT16})
    {
        for(const auto sinkType : {DataType::HALF, DataType::BFLOAT16})
        {
            auto spec = cdnaSpec();
            spec.dataType = query;
            spec.withSink = true;
            spec.sinkDataType = sinkType;
            auto floatSink = spec;
            floatSink.sinkDataType = DataType::FLOAT;
            const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
            const GraphFixture floatFixture(buildFlydslSdpaRdnaGraph(floatSink));
            for(const auto* engine :
                {&FLYDSL_SDPA_CDNA, &FLYDSL_SDPA_CDNA_DUALWAVE, &FLYDSL_SDPA_CDNA_DECODE})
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
                    if(engine == &FLYDSL_SDPA_CDNA)
                    {
                        EXPECT_TRUE(matched) << "query " << EnumNameDataType(query);
                    }
                }
            }
        }
    }
}

TEST(TestFlydslSdpaCdnaKernelMatch, ServesASixteenBitSinkOnTheSinkObjectsWithSinkOnQueryDtype)
{
    // A sink in the query's dtype binds its head stride in 16-bit elements, is marked not
    // FLOAT, and runs on the sink objects; the native passes sink_on SINK_QUERY_DTYPE (a FLOAT
    // sink SINK_FLOAT, no sink SINK_OFF).
    auto spec = cdnaSpec();
    spec.withSink = true;
    spec.sinkDataType = spec.dataType;
    spec.sinkHeadStride = 3;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    const auto bound = matchesGraph(FLYDSL_SDPA_CDNA, fixture.context());
    ASSERT_TRUE(bound.has_value());
    EXPECT_EQ(tryGetBoundInt(*bound, CDNA_SINK_STRIDE_TOKEN), std::optional<int64_t>(3));
    EXPECT_EQ(tryGetBoundInt(*bound, CDNA_SINK_FLOAT_TOKEN), std::optional<int64_t>(0));
    EXPECT_EQ(flydsl_sdpa_cdna::flydslSdpaCdnaBinding(*bound).sinkOn(),
              flydsl_sdpa_cdna::SINK_QUERY_DTYPE);
    auto withSink = makeCdnaKernel("generic", 128, 0, "bf16", 64);
    withSink.metadata["has_sink"] = int64_t{1};
    EXPECT_TRUE(matchesCdnaKernel(fixture.context(), withSink, *bound));
    EXPECT_FALSE(matchesCdnaKernel(
        fixture.context(), makeCdnaKernel("generic", 128, 0, "bf16", 64), *bound));

    spec.sinkDataType = DataType::FLOAT;
    const GraphFixture floatFixture(buildFlydslSdpaRdnaGraph(spec));
    const auto floatBound = matchesGraph(FLYDSL_SDPA_CDNA, floatFixture.context());
    ASSERT_TRUE(floatBound.has_value());
    EXPECT_EQ(tryGetBoundInt(*floatBound, CDNA_SINK_FLOAT_TOKEN), std::optional<int64_t>(1));
    EXPECT_EQ(flydsl_sdpa_cdna::flydslSdpaCdnaBinding(*floatBound).sinkOn(),
              flydsl_sdpa_cdna::SINK_FLOAT);

    const GraphFixture plain(buildFlydslSdpaRdnaGraph(cdnaSpec()));
    const auto plainBound = matchesGraph(FLYDSL_SDPA_CDNA, plain.context());
    ASSERT_TRUE(plainBound.has_value());
    EXPECT_EQ(flydsl_sdpa_cdna::flydslSdpaCdnaBinding(*plainBound).sinkOn(),
              flydsl_sdpa_cdna::SINK_OFF);
    EXPECT_EQ(flydsl_sdpa_cdna::SINK_QUERY_DTYPE, 1);
}

TEST(TestFlydslSdpaCdnaKernelMatch, ReadsVThroughItsOwnStridesOnlyOnTheMaskedPath)
{
    auto spec = cdnaSpec();
    spec.valueLayout = SdpaLayout::BHSD;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    const auto bound = matchesGraph(FLYDSL_SDPA_CDNA, fixture.context());
    ASSERT_TRUE(bound.has_value());
    // A Q/K-masked generic object and dualwave read V through V's strides; an exact generic
    // object reads it through K's.
    EXPECT_TRUE(matchesCdnaKernel(fixture.context(),
                                  makeCdnaKernel("generic", 128, 0, "bf16", 128, 0, 1, 0, 128, 1),
                                  *bound));
    EXPECT_FALSE(matchesCdnaKernel(
        fixture.context(), makeCdnaKernel("generic", 128, 0, "bf16", 128), *bound));
    EXPECT_TRUE(matchesCdnaKernel(fixture.context(), makeCdnaKernel(), *bound));
    // With V laid out as K, every object serves.
    const GraphFixture same(buildFlydslSdpaRdnaGraph(cdnaSpec()));
    const auto sameBound = matchesGraph(FLYDSL_SDPA_CDNA, same.context());
    ASSERT_TRUE(sameBound.has_value());
    EXPECT_TRUE(matchesCdnaKernel(same.context(), makeCdnaKernel(), *sameBound));
}

TEST(TestFlydslSdpaCdnaBinding, BindsValueHeadsOfTheirOwnThroughVsOwnStrides)
{
    // V's head count is bound, and Hv != Hk forces V's own strides even where K's and V's
    // compare equal: one batch in BHSD gives both (0, D, S * D) whatever their head counts.
    auto spec = cdnaSpec();
    spec.layout = SdpaLayout::BHSD;
    spec.valueHeads = 4;
    const auto bound = cdnaGraphMatch(spec);
    ASSERT_TRUE(bound.has_value());
    EXPECT_EQ(tryGetBoundInt(*bound, "flydsl_sdpa_cdna.v.heads"), 4);
    EXPECT_EQ(tryGetBoundInt(*bound, "flydsl_sdpa_cdna.v.own_strides"), 1);
    // The control: V shaped as K, laid out as K.
    spec.valueHeads.reset();
    const auto same = cdnaGraphMatch(spec);
    ASSERT_TRUE(same.has_value());
    EXPECT_EQ(tryGetBoundInt(*same, "flydsl_sdpa_cdna.v.heads"), 8);
    EXPECT_EQ(tryGetBoundInt(*same, "flydsl_sdpa_cdna.v.own_strides"), 0);
}

TEST(TestFlydslSdpaCdnaKernelMatch, RunsValueHeadsOfTheirOwnOnTheObjectsThatReadVsOwnHead)
{
    // Hv != Hk (vendored-kernel modification 42) runs on the generic prefill objects that read
    // V through its own strides: the Q/K-masked buckets and the MLA objects. The exact objects
    // read V through K's descriptor, the dual-wave kernel too, and a packed-GQA decode tile's
    // rows span V heads, so they decline it; Hv == Hk is the control.
    auto spec = cdnaSpec();
    spec.valueHeads = 4;
    const auto masked = makeCdnaKernel("generic", 128, 0, "bf16", 128, 0, 1, 0, 128, 1);
    EXPECT_TRUE(cdnaAdmits(spec, masked));
    EXPECT_FALSE(cdnaAdmits(spec, makeCdnaKernel("generic", 128, 0, "bf16", 128)));
    EXPECT_FALSE(cdnaAdmits(spec, makeCdnaKernel()));
    EXPECT_FALSE(cdnaAdmits(spec, makeCdnaKernel("decode", 128, 0, "bf16", 64)));
    auto oneRow = spec;
    oneRow.seqLenQ = 1;
    EXPECT_FALSE(cdnaAdmits(oneRow, makeCdnaKernel("decode", 128, 0, "bf16", 64)));
    EXPECT_TRUE(cdnaAdmits(oneRow, masked));
    auto mla = spec;
    mla.headDim = 192;
    mla.valueHeadDim = 128;
    EXPECT_TRUE(cdnaAdmits(mla, makeCdnaKernel("generic", 256, 0, "bf16", 128, 0, 1, 0, 128, 1)));
    EXPECT_TRUE(cdnaAdmits(mla, makeCdnaKernel("generic", 192, 0, "bf16", 128, 0, 1, 0, 128)));
    spec.valueHeads = 8;
    EXPECT_TRUE(cdnaAdmits(spec, masked));
    EXPECT_TRUE(cdnaAdmits(spec, makeCdnaKernel("generic", 128, 0, "bf16", 128)));
}

TEST(TestFlydslSdpaCdnaKernelMatch, DeclinesValueHeadsOfTheirOwnOnTheDualwaveAndDecodeObjects)
{
    // Objects with a V head dim of their own read V through its own strides, so only the
    // family rule keeps Hv != Hk off them: a packed-GQA decode tile's rows span V heads, and
    // the dual-wave kernel takes no V head of its own. Absorbed MLA (576/512, one K head).
    auto spec = cdnaSpec();
    spec.headDim = 576;
    spec.valueHeadDim = 512;
    spec.heads = 16;
    spec.kvHeads = 1;
    spec.seqLenQ = 1;
    spec.seqLenKv = 4096;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    const auto decode = makeCdnaKernel("decode", 576, 1, "bf16", 64, 0, 1, 0, int64_t{512});
    const auto dualwave = makeCdnaKernel("dualwave", 576, 1, "bf16", 256, 0, 1, 0, int64_t{512});
    EXPECT_TRUE(cdnaAdmits(spec, decode));
    EXPECT_TRUE(cdnaAdmits(spec, dualwave));
    spec.valueHeads = 2;
    EXPECT_FALSE(cdnaAdmits(spec, decode));
    EXPECT_FALSE(cdnaAdmits(spec, dualwave));
}

TEST(TestFlydslSdpaCdnaKernelMatch, WritesAStridedLseOnlyOnTheGenericKernel)
{
    auto spec = cdnaSpec();
    spec.stats = SdpaStats::LSE;
    spec.statsSequenceMajor = true;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    const auto bound = matchesGraph(FLYDSL_SDPA_CDNA, fixture.context());
    ASSERT_TRUE(bound.has_value());
    EXPECT_TRUE(matchesCdnaKernel(
        fixture.context(), makeCdnaKernel("generic", 128, 0, "bf16", 128), *bound));
    EXPECT_FALSE(matchesCdnaKernel(fixture.context(), makeCdnaKernel(), *bound));
}

TEST(TestFlydslSdpaCdnaKernelMatch, RunsASplitObjectOnlyWithItsMergeKernel)
{
    auto spec = cdnaSpec();
    spec.seqLenQ = 1;
    spec.seqLenKv = 8192;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    const auto bound = matchesGraph(FLYDSL_SDPA_CDNA_DECODE, fixture.context());
    ASSERT_TRUE(bound.has_value());
    auto split = makeCdnaKernel("decode", 128, 0, "bf16", 64);
    EXPECT_TRUE(matchesCdnaKernel(fixture.context(), split, *bound));
    // Without the merge kernel's name its splits could not be combined.
    split.metadata[CDNA_MERGE_SYMBOL_FIELD] = std::string();
    EXPECT_FALSE(matchesCdnaKernel(fixture.context(), split, *bound));
    // The decode engine serves every query length its grid and workspace hold, not only
    // decode steps: which engine runs a graph several serve is the heuristic's to say.
    spec.seqLenQ = 512;
    spec.seqLenKv = 512;
    const GraphFixture prefill(buildFlydslSdpaRdnaGraph(spec));
    const auto prefillBound = matchesGraph(FLYDSL_SDPA_CDNA_DECODE, prefill.context());
    ASSERT_TRUE(prefillBound.has_value());
    EXPECT_TRUE(matchesCdnaKernel(
        prefill.context(), makeCdnaKernel("decode", 128, 0, "bf16", 64), *prefillBound));
}

TEST(TestFlydslSdpaCdnaKernelMatch, HoldsTheKeyLengthToTheCandidatesAlignment)
{
    const auto admits = [](int64_t seqLen, const KernelDefinition& kernel) {
        auto spec = cdnaSpec();
        spec.seqLenQ = seqLen;
        spec.seqLenKv = seqLen;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto bound = matchesGraph(FLYDSL_SDPA_CDNA, fixture.context());
        return bound.has_value() && matchesCdnaKernel(fixture.context(), kernel, *bound);
    };
    const auto aligned = makeCdnaKernel("generic", 128, 0, "bf16", 128, 64);
    const auto anyLength = makeCdnaKernel("generic", 128, 0, "bf16", 128, 0);
    EXPECT_TRUE(admits(256, aligned));
    EXPECT_FALSE(admits(333, aligned)) << "the object skips the KV tail mask";
    EXPECT_TRUE(admits(256, anyLength));
    EXPECT_TRUE(admits(333, anyLength));

    // An object that does not say which it is may be either, so it is not run.
    auto unstated = anyLength;
    unstated.metadata.erase(std::string(CDNA_KV_ALIGN_FIELD));
    EXPECT_FALSE(admits(256, unstated));
}

TEST(TestFlydslSdpaCdnaKernelMatch, ScoresACompanionAboveTheDefaultWhereItsRulePrefersIt)
{
    const auto scoreAt = [](int64_t batch, int64_t seqLen, const KernelDefinition& kernel) {
        auto spec = cdnaSpec();
        spec.batch = batch;
        spec.seqLenQ = seqLen;
        spec.seqLenKv = seqLen;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        return scoreCdnaKernel(fixture.context(), kernel);
    };
    const auto withRule
        = [](KernelDefinition kernel, const std::string& feature, int64_t low, int64_t high) {
              kernel.priority = 80;
              kernel.metadata[CDNA_PREFER_FEATURE_FIELD] = feature;
              kernel.metadata[CDNA_PREFER_MIN_FIELD] = low;
              kernel.metadata[CDNA_PREFER_MAX_FIELD] = high;
              return kernel;
          };

    // The default carries no rule: it scores its priority at every size. The generic kernel's
    // tiles rank against each other this way, the engine's interim native ranker until a
    // trained UHD ranker replaces it.
    auto defaultTier = withRule(makeCdnaKernel("generic", 128, 0, "bf16", 128), "none", 0, 0);
    defaultTier.priority = 100;
    EXPECT_EQ(scoreAt(1, 128, defaultTier), 100.0);
    EXPECT_EQ(scoreAt(8, 8192, defaultTier), 100.0);

    // A short-query companion: above the default below 256 query rows, below it after.
    const auto shortQuery
        = withRule(makeCdnaKernel("generic", 128, 0, "bf16", 64), "seq_q", 0, 256);
    EXPECT_GT(scoreAt(1, 128, shortQuery), scoreAt(1, 128, defaultTier));
    EXPECT_LT(scoreAt(1, 256, shortQuery), scoreAt(1, 256, defaultTier));

    // A large-problem companion, by batch x heads x query rows (32 heads here), from
    // its lower bound with no upper one.
    const auto large = withRule(makeCdnaKernel("generic", 128, 0, "bf16", 256), "rows", 49152, 0);
    EXPECT_LT(scoreAt(1, 1024, large), scoreAt(1, 1024, defaultTier));
    EXPECT_GT(scoreAt(2, 1024, large), scoreAt(2, 1024, defaultTier));
    EXPECT_GT(scoreAt(64, 8192, large), scoreAt(64, 8192, defaultTier));

    // An object that states no rule ranks by its priority alone.
    EXPECT_EQ(scoreAt(1, 128, makeCdnaKernel()), 100.0);
}

TEST(TestFlydslSdpaCdnaKernelMatch, UsesSixteenRowPerWaveThreadsOnlyForPlainHeadDim512Tile)
{
    using flydsl_sdpa_cdna::candidateThreads;
    using flydsl_sdpa_cdna::candidateTile;
    using flydsl_sdpa_cdna::CdnaFamily;

    const auto makePlain512 = [](int64_t blockM) {
        auto kernel = makeCdnaKernel("generic", 512, 0, "bf16", blockM);
        kernel.metadata["block_n"] = int64_t{32};
        return kernel;
    };
    for(const int64_t blockM : {int64_t{32}, int64_t{64}})
    {
        const auto tile = candidateTile(makePlain512(blockM), CdnaFamily::GENERIC);
        ASSERT_TRUE(tile.has_value());
        EXPECT_EQ(candidateThreads(*tile), (blockM / 16) * 64);
    }
    auto bn64 = makePlain512(32);
    bn64.metadata["block_n"] = int64_t{64};
    EXPECT_EQ(candidateThreads(*candidateTile(bn64, CdnaFamily::GENERIC)), 64);

    auto withBias = makePlain512(32);
    withBias.metadata[CDNA_HAS_BIAS_FIELD] = int64_t{1};
    EXPECT_EQ(candidateThreads(*candidateTile(withBias, CdnaFamily::GENERIC)), 64);

    auto withSink = makePlain512(32);
    withSink.metadata["has_sink"] = int64_t{1};
    EXPECT_EQ(candidateThreads(*candidateTile(withSink, CdnaFamily::GENERIC)), 64);

    auto withQkMask = makePlain512(64);
    withQkMask.metadata[CDNA_QK_MASK_FIELD] = int64_t{1};
    EXPECT_EQ(candidateThreads(*candidateTile(withQkMask, CdnaFamily::GENERIC)), 128);

    auto f32Kernel = makePlain512(32);
    f32Kernel.metadata[CDNA_DTYPE_FIELD] = std::string("f32");
    EXPECT_EQ(candidateThreads(*candidateTile(f32Kernel, CdnaFamily::GENERIC)), 64);
}

TEST(TestFlydslSdpaCdnaKernelMatch, RanksExactAndNarrowerBucketsAboveWiderPreferredBuckets)
{
    const auto makePreferredBucket = [](int64_t headDim, int64_t blockM, uint32_t priority) {
        auto kernel = makeCdnaKernel("generic", headDim, 0, "bf16", blockM, 0, 1, 0, headDim, 1);
        kernel.priority = priority;
        kernel.metadata[CDNA_PREFER_FEATURE_FIELD] = std::string("seq_q");
        kernel.metadata[CDNA_PREFER_MIN_FIELD] = int64_t{0};
        kernel.metadata[CDNA_PREFER_MAX_FIELD] = int64_t{32};
        return kernel;
    };
    const auto makeDefaultBucket = [](int64_t headDim, uint32_t priority) {
        auto kernel = makeCdnaKernel("generic", headDim, 0, "bf16", 128, 0, 1, 0, headDim, 1);
        kernel.priority = priority;
        kernel.metadata[CDNA_PREFER_FEATURE_FIELD] = std::string("none");
        kernel.metadata[CDNA_PREFER_MIN_FIELD] = int64_t{0};
        kernel.metadata[CDNA_PREFER_MAX_FIELD] = int64_t{0};
        return kernel;
    };
    const auto scoreFor = [&](int64_t headDim, int64_t seqLenQ, const KernelDefinition& k) {
        auto spec = cdnaSpec();
        spec.headDim = headDim;
        spec.seqLenQ = seqLenQ;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        return scoreCdnaKernel(fixture.context(), k);
    };

    const auto exactD64 = makeCdnaKernel("generic", 64, 0, "bf16", 128);
    const auto d64Bucket = makeDefaultBucket(64, 45);
    const auto d96PrefBm32 = makePreferredBucket(96, 32, 23);
    const auto d96Default = makeDefaultBucket(96, 65);
    const auto d128PrefBm32 = makePreferredBucket(128, 32, 18);

    EXPECT_GT(scoreFor(64, 16, exactD64), scoreFor(64, 16, d96PrefBm32));
    EXPECT_GT(scoreFor(64, 16, exactD64), scoreFor(64, 16, d128PrefBm32));

    EXPECT_GT(scoreFor(48, 16, d64Bucket), scoreFor(48, 16, d96PrefBm32));
    EXPECT_GT(scoreFor(48, 16, d64Bucket), scoreFor(48, 16, d128PrefBm32));

    EXPECT_GT(scoreFor(80, 16, d96PrefBm32), scoreFor(80, 16, d96Default));
    EXPECT_GT(scoreFor(80, 16, d96PrefBm32), scoreFor(80, 16, d128PrefBm32));
}

TEST(TestFlydslSdpaCdnaBinding, BindsThePerBatchLengthsAndTheDiagonalsAlignment)
{
    const auto lengths = [](const BoundTokens& bound) {
        return std::pair{tryGetBoundInt(bound, "flydsl_sdpa_cdna.seq_len_q.uid"),
                         tryGetBoundInt(bound, "flydsl_sdpa_cdna.seq_len_kv.uid")};
    };
    using Bound = std::optional<int64_t>;
    auto padded = cdnaPaddedSpec();
    padded.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    const auto bound = cdnaGraphMatch(padded);
    ASSERT_TRUE(bound.has_value());
    EXPECT_EQ(
        lengths(*bound),
        std::pair(Bound(FLYDSL_SDPA_RDNA_SEQ_LEN_Q_UID), Bound(FLYDSL_SDPA_RDNA_SEQ_LEN_KV_UID)));
    EXPECT_EQ(tryGetBoundInt(*bound, "flydsl_sdpa_cdna.diag_bottom_right"), 1);
    // Lengths without padding_mask bind the same (hipDNN's references' SEM-008).
    padded.paddingMask = false;
    const auto noSwitch = cdnaGraphMatch(padded);
    ASSERT_TRUE(noSwitch.has_value());
    EXPECT_EQ(lengths(*noSwitch), lengths(*bound));

    auto topLeft = cdnaSpec();
    topLeft.mask = SdpaMask::TOP_LEFT_CAUSAL;
    const auto dense = cdnaGraphMatch(topLeft);
    ASSERT_TRUE(dense.has_value());
    EXPECT_EQ(lengths(*dense), std::pair(Bound(-1), Bound(-1)));
    EXPECT_EQ(tryGetBoundInt(*dense, "flydsl_sdpa_cdna.diag_bottom_right"), 0);
}

TEST(TestFlydslSdpaCdnaKernelMatch, RunsPaddingOnlyOnObjectsThatReadEachBatchsLengths)
{
    // Each object, admitted for the dense graph (the control) and then asked the padded one.
    struct Case
    {
        std::string name;
        KernelDefinition kernel;
        SdpaMask mask;
        bool servesPadding;
    };
    const auto generic = [](int64_t causal, int64_t kvAlign = 0) {
        return makeCdnaKernel("generic", 128, causal, "bf16", 128, kvAlign);
    };
    const auto decode
        = [](int64_t causal) { return makeCdnaKernel("decode", 128, causal, "bf16", 64); };
    const std::vector<Case> cases{
        {"GenericNonCausal", generic(0), SdpaMask::NONE, true},
        {"GenericTopLeft", generic(1), SdpaMask::TOP_LEFT_CAUSAL, true},
        {"GenericBottomRight", generic(1), SdpaMask::BOTTOM_RIGHT_CAUSAL, true},
        // Built without the KV tail mask: a batch's keys past its length would be read.
        {"GenericKvAligned", generic(0, 64), SdpaMask::NONE, false},
        {"DecodeNonCausal", decode(0), SdpaMask::NONE, true},
        {"DecodeBottomRight", decode(1), SdpaMask::BOTTOM_RIGHT_CAUSAL, true},
        // The plain causal compare: a top-left diagonal passes a batch's keys when it has
        // more queries than keys.
        {"DecodeTopLeft", decode(1), SdpaMask::TOP_LEFT_CAUSAL, false},
        // The dual-wave kernel reads no per-batch lengths.
        {"DualwaveNonCausal", makeCdnaKernel("dualwave", 128, 0), SdpaMask::NONE, false},
        {"DualwaveBottomRight",
         makeCdnaKernel("dualwave", 128, 1),
         SdpaMask::BOTTOM_RIGHT_CAUSAL,
         false},
    };
    for(const auto& c : cases)
    {
        SCOPED_TRACE(c.name);
        auto dense = cdnaSpec();
        dense.batch = 2;
        dense.mask = c.mask;
        EXPECT_TRUE(cdnaAdmits(dense, c.kernel));
        auto padded = cdnaPaddedSpec();
        padded.mask = c.mask;
        EXPECT_EQ(cdnaAdmits(padded, c.kernel), c.servesPadding);
    }
}

TEST(TestFlydslSdpaCdnaKernelMatch, RunsPackedSequencesOnlyOnTheGenericPrefillObjects)
{
    // The generic prefill objects read the row-offset tables (vendored-kernel modification
    // 34); the dual-wave and the split, packed-GQA decode objects index every operand by
    // batch; an object built without the KV tail mask would read a sequence's keys past its
    // length. Each admitted for the dense graph (the control), then asked the packed one.
    struct Case
    {
        std::string name;
        KernelDefinition kernel;
        SdpaMask mask;
        bool servesPacked;
    };
    const std::vector<Case> cases{
        {"GenericNonCausal", makeCdnaKernel("generic", 128, 0, "bf16", 128), SdpaMask::NONE, true},
        {"GenericBottomRight",
         makeCdnaKernel("generic", 128, 1, "bf16", 128),
         SdpaMask::BOTTOM_RIGHT_CAUSAL,
         true},
        {"GenericKvAligned",
         makeCdnaKernel("generic", 128, 0, "bf16", 128, 64),
         SdpaMask::NONE,
         false},
        {"DecodeNonCausal", makeCdnaKernel("decode", 128, 0, "bf16", 64), SdpaMask::NONE, false},
        {"DecodeBottomRight",
         makeCdnaKernel("decode", 128, 1, "bf16", 64),
         SdpaMask::BOTTOM_RIGHT_CAUSAL,
         false},
        {"DualwaveNonCausal", makeCdnaKernel("dualwave", 128, 0), SdpaMask::NONE, false},
    };
    for(const auto& c : cases)
    {
        SCOPED_TRACE(c.name);
        auto dense = cdnaSpec();
        dense.batch = 2;
        dense.mask = c.mask;
        EXPECT_TRUE(cdnaAdmits(dense, c.kernel));
        auto packed = cdnaPackedSpec();
        packed.stats = SdpaStats::NONE;
        packed.mask = c.mask;
        EXPECT_EQ(cdnaAdmits(packed, c.kernel), c.servesPacked);
        // With per-batch lengths in the slots, the same objects.
        setPadding(packed, {200, 100}, {150, 256});
        EXPECT_EQ(cdnaAdmits(packed, c.kernel), c.servesPacked);
    }
}

TEST(TestFlydslSdpaCdnaKernelMatch, RanksAPaddedGraphOnTheMaskedDefaultTier)
{
    // A key length the KV tile divides: dense, the object built without the tail mask ranks
    // first; padded, it declines and the masked object of the same tier serves.
    auto aligned = makeCdnaKernel("generic", 128, 0, "bf16", 128, 64);
    aligned.priority = 110;
    auto masked = makeCdnaKernel("generic", 128, 0, "bf16", 128, 0);
    masked.priority = 100;
    const auto best = [&](const SdpaGraphSpec& spec) {
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto bound = matchesGraph(FLYDSL_SDPA_CDNA, fixture.context());
        std::optional<int64_t> top;
        for(const auto* kernel : {&aligned, &masked})
        {
            if(bound.has_value() && matchesCdnaKernel(fixture.context(), *kernel, *bound)
               && (!top.has_value() || kernel->priority > *top))
            {
                top = static_cast<int64_t>(kernel->priority);
            }
        }
        return top;
    };
    auto dense = cdnaSpec();
    dense.batch = 2;
    EXPECT_EQ(best(dense), 110);
    EXPECT_EQ(best(cdnaPaddedSpec()), 100);
}

// ---------------------------------------------------------------------------
// Dropout (vendored-kernel modification 33): the graph matcher binds a probability with its
// seed and offset; only the generic dropout objects apply it
// ---------------------------------------------------------------------------

/// The model shape dropping with probability 0.1, from a device INT64 seed and offset.
SdpaGraphSpec cdnaDroppingSpec()
{
    auto spec = cdnaSpec();
    setDropout(spec, 0.1F);
    return spec;
}

/// A generic prefill object built with dropout.
KernelDefinition makeCdnaDropoutKernel(int64_t headDim = 128, int64_t causal = 0)
{
    auto kernel = makeCdnaKernel("generic", headDim, causal, "bf16", 128);
    kernel.metadata[CDNA_HAS_DROPOUT_FIELD] = int64_t{1};
    return kernel;
}

std::vector<CdnaCase> cdnaDropoutAccepts()
{
    const auto with = [](const std::function<void(SdpaGraphSpec&)>& edit) {
        auto spec = cdnaDroppingSpec();
        edit(spec);
        return spec;
    };
    return {
        {"DeviceInt64SeedAndOffset", cdnaDroppingSpec()},
        {"SeedAndOffsetPassedByValue", with([](SdpaGraphSpec& s) {
             s.passByValueTensors.insert(FLYDSL_SDPA_RDNA_DROPOUT_SEED_UID);
             s.passByValueTensors.insert(FLYDSL_SDPA_RDNA_DROPOUT_OFFSET_UID);
         })},
        {"Int32SeedAndOffsetPassedByValue", with([](SdpaGraphSpec& s) {
             s.passByValueTensors.insert(FLYDSL_SDPA_RDNA_DROPOUT_SEED_UID);
             s.passByValueTensors.insert(FLYDSL_SDPA_RDNA_DROPOUT_OFFSET_UID);
             s.dropoutSeedDataType = DataType::INT32;
             s.dropoutOffsetDataType = DataType::INT32;
         })},
        {"ProbabilityJustBelowOne", with([](SdpaGraphSpec& s) { s.dropoutProbability = 0.99F; })},
        {"BottomRightCausal",
         with([](SdpaGraphSpec& s) { s.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL; })},
        {"SlidingWindow", with([](SdpaGraphSpec& s) { s.mask = SdpaMask::SLIDING_WINDOW; })},
        {"WithTheLse", with([](SdpaGraphSpec& s) { s.stats = SdpaStats::LSE; })},
        // Under padding: each batch's mask at the graph's declared extents.
        {"UnderPadding", with([](SdpaGraphSpec& s) {
             s.batch = 2;
             setPadding(s, {256, 3}, {256, 40});
         })},
        {"UnderPaddingWithoutThePaddingMask", with([](SdpaGraphSpec& s) {
             s.batch = 2;
             setPadding(s, {256, 3}, {256, 40});
             s.paddingMask = false;
         })},
        // With a bias (the dropout objects' bias builds), in the query's dtype or f32 (the
        // latter finds no dropout object at kernel match).
        {"WithABias", with([](SdpaGraphSpec& s) {
             s.withBias = true;
             s.biasDataType = s.dataType;
         })},
        {"WithAnF32Bias", with([](SdpaGraphSpec& s) {
             s.withBias = true;
             s.biasDataType = DataType::FLOAT;
         })},
        // And under padding, where the bias builds read the bias as the vectorized objects
        // do (vendored-kernel modification 37), at any key length per batch.
        {"WithABiasUnderPadding", with([](SdpaGraphSpec& s) {
             s.batch = 2;
             setPadding(s, {256, 3}, {256, 41});
             s.withBias = true;
             s.biasDataType = s.dataType;
         })},
        // Packed (THD; vendored-kernel modification 34): each sequence's mask at the graph's
        // declared extents and at positions within the sequence (AOTriton's varlen counters),
        // compact or with per-batch lengths, through one table, with GQA at either corner,
        // without the LSE, and with its (dense) RNG dump.
        {"Packed", with([](SdpaGraphSpec& s) {
             s.batch = 2;
             s.stats = SdpaStats::LSE;
             setPacked(s, {256, 100}, {200, 256});
         })},
        {"PackedWithLengths", with([](SdpaGraphSpec& s) {
             s.batch = 2;
             s.stats = SdpaStats::LSE;
             setPacked(s, {256, 100}, {200, 256});
             setPadding(s, {256, 3}, {200, 40});
         })},
        {"PackedThroughOneTableWithoutTheLse", with([](SdpaGraphSpec& s) {
             s.batch = 2;
             setPacked(s, {256, 100}, {256, 100});
             s.raggedOffsetOf[FLYDSL_SDPA_RDNA_K_UID] = FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID;
             s.raggedOffsetOf[FLYDSL_SDPA_RDNA_V_UID] = FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID;
         })},
        {"PackedBottomRightCausal", with([](SdpaGraphSpec& s) {
             s.batch = 2;
             s.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
             setPacked(s, {256, 100}, {200, 256});
         })},
        {"PackedWithAnRngDump", with([](SdpaGraphSpec& s) {
             s.batch = 2;
             s.withRngDump = true;
             setPacked(s, {256, 100}, {200, 256});
         })},
    };
}

INSTANTIATE_TEST_SUITE_P(Dropout,
                         TestFlydslSdpaCdnaGraphAccepts,
                         ::testing::ValuesIn(cdnaDropoutAccepts()),
                         [](const auto& info) { return info.param.name; });

/// The shared dropout decline table (sdpaDropoutDeclines), with the CDNA cases, on a dropping
/// graph the CDNA matcher accepts.
std::vector<SdpaFieldDecline> cdnaDropoutDeclines()
{
    return sdpaDropoutDeclines(SdpaFamily::CDNA, cdnaDroppingSpec);
}

INSTANTIATE_TEST_SUITE_P(Dropout,
                         TestFlydslSdpaCdnaFieldDeclines,
                         ::testing::ValuesIn(cdnaDropoutDeclines()),
                         [](const auto& info) { return info.param.name; });

/// Packed sequences (THD) that drop: cdnaPackedSpec() with a probability, seed and offset.
SdpaGraphSpec cdnaPackedDroppingSpec()
{
    auto spec = cdnaPackedSpec();
    setDropout(spec, 0.1F);
    return spec;
}

// Every dropout gate holds over packed sequences, every packing gate when the packed graph
// drops, and every RNG dump gate over packed operands.
INSTANTIATE_TEST_SUITE_P(PackedDropout,
                         TestFlydslSdpaCdnaFieldDeclines,
                         ::testing::ValuesIn(sdpaDropoutDeclines(SdpaFamily::CDNA,
                                                                 cdnaPackedDroppingSpec)),
                         [](const auto& info) { return info.param.name; });
INSTANTIATE_TEST_SUITE_P(PackedAndDropping,
                         TestFlydslSdpaCdnaFieldDeclines,
                         ::testing::ValuesIn(sdpaPackedDeclines(cdnaPackedDroppingSpec)),
                         [](const auto& info) { return info.param.name; });
INSTANTIATE_TEST_SUITE_P(PackedRngDump,
                         TestFlydslSdpaCdnaFieldDeclines,
                         ::testing::ValuesIn(sdpaDeclinesOver(sdpaPackedRngDumpDeclines(),
                                                              cdnaPackedSpec)),
                         [](const auto& info) { return info.param.name; });

TEST(TestFlydslSdpaCdnaKernelMatch, DropsPackedSequencesOnTheGenericPrefillDropoutObjectsOnly)
{
    // A packed graph that drops runs on a generic prefill dropout object (it reads the row
    // offsets, modification 34, and draws, modification 33), compact or with per-batch
    // lengths; the plain generic object, a dropout object without the KV tail mask and the
    // decode objects decline it.
    for(const auto mask : {SdpaMask::NONE, SdpaMask::BOTTOM_RIGHT_CAUSAL})
    {
        SCOPED_TRACE(static_cast<int>(mask));
        const int64_t causal = mask == SdpaMask::NONE ? 0 : 1;
        auto kvAligned = makeCdnaDropoutKernel(128, causal);
        kvAligned.metadata[CDNA_KV_ALIGN_FIELD] = int64_t{64};
        auto packed = cdnaPackedDroppingSpec();
        packed.mask = mask;
        for(const bool withLengths : {false, true})
        {
            SCOPED_TRACE(withLengths ? "with lengths" : "compact");
            if(withLengths)
            {
                setPadding(packed, {200, 100}, {150, 256});
            }
            EXPECT_TRUE(cdnaAdmits(packed, makeCdnaDropoutKernel(128, causal)));
            EXPECT_FALSE(cdnaAdmits(packed, makeCdnaKernel("generic", 128, causal, "bf16", 128)));
            EXPECT_FALSE(cdnaAdmits(packed, kvAligned));
            EXPECT_FALSE(cdnaAdmits(packed, makeCdnaKernel("decode", 128, causal, "bf16", 64)));
        }
    }
}

TEST(TestFlydslSdpaCdnaBinding, BindsTheDropoutProbabilitySeedAndOffset)
{
    const auto bound = cdnaGraphMatch(cdnaDroppingSpec());
    ASSERT_TRUE(bound.has_value());
    const auto bits = tryGetBoundInt(*bound, "flydsl_sdpa_cdna.dropout_p");
    ASSERT_TRUE(bits.has_value());
    float probability = 0.0F;
    const auto bits32 = static_cast<int32_t>(*bits);
    std::memcpy(&probability, &bits32, sizeof(probability));
    EXPECT_EQ(probability, 0.1F);
    EXPECT_EQ(tryGetBoundInt(*bound, "flydsl_sdpa_cdna.dropout_seed.uid"),
              FLYDSL_SDPA_RDNA_DROPOUT_SEED_UID);
    EXPECT_EQ(tryGetBoundInt(*bound, "flydsl_sdpa_cdna.dropout_offset.uid"),
              FLYDSL_SDPA_RDNA_DROPOUT_OFFSET_UID);

    const auto dense = cdnaGraphMatch(cdnaSpec());
    ASSERT_TRUE(dense.has_value());
    EXPECT_EQ(tryGetBoundInt(*dense, "flydsl_sdpa_cdna.dropout_p"), 0);
    EXPECT_EQ(tryGetBoundInt(*dense, "flydsl_sdpa_cdna.dropout_seed.uid"), -1);
    EXPECT_EQ(tryGetBoundInt(*dense, "flydsl_sdpa_cdna.dropout_offset.uid"), -1);
}

// RNG dump (FlydslSdpaRngDump.hpp): the shared decline table, the binding, and the writer
// beside every staged dropout object.
INSTANTIATE_TEST_SUITE_P(RngDump,
                         TestFlydslSdpaCdnaFieldDeclines,
                         ::testing::ValuesIn(sdpaRngDumpDeclines()),
                         [](const auto& info) { return info.param.name; });

TEST(TestFlydslSdpaCdnaBinding, BindsTheRngDumpOrNone)
{
    auto withDump = cdnaDroppingSpec();
    withDump.withRngDump = true;
    const auto bound = cdnaGraphMatch(withDump);
    ASSERT_TRUE(bound.has_value());
    EXPECT_EQ(tryGetBoundInt(*bound, "flydsl_sdpa_cdna.rng_dump.uid"),
              FLYDSL_SDPA_RDNA_RNG_DUMP_UID);
    for(const auto& spec : {cdnaDroppingSpec(), cdnaSpec()})
    {
        const auto none = cdnaGraphMatch(spec);
        ASSERT_TRUE(none.has_value());
        EXPECT_EQ(tryGetBoundInt(*none, "flydsl_sdpa_cdna.rng_dump.uid"), -1);
    }
    // Under padding the CDNA objects drop too, so the dump is served there as well.
    auto padded = withDump;
    setPadding(padded, {128, 3}, {100, 128});
    const auto paddedBound = cdnaGraphMatch(padded);
    ASSERT_TRUE(paddedBound.has_value());
    EXPECT_EQ(tryGetBoundInt(*paddedBound, "flydsl_sdpa_cdna.rng_dump.uid"),
              FLYDSL_SDPA_RDNA_RNG_DUMP_UID);
}

/// Every staged CDNA object built with dropout.
std::vector<KernelDefinition> stagedCdnaDropoutKernels()
{
    std::vector<KernelDefinition> kernels;
    const auto* staged = findLoadedSet(FLYDSL_SDPA_CDNA.engineName);
    for(const auto& pack : staged == nullptr ? decltype(staged->packs){} : staged->packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            const auto* dropout = tryGetMetadataField<int64_t>(kernel.metadata, "has_dropout");
            if(dropout != nullptr && *dropout == 1)
            {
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
    }
    return kernels;
}

// Every staged dropout object's shard ships the writer with the argument list the native
// launches, and an object whose shard does not (its directory moved) declines a dump while
// still serving the dropping graph.
TEST(TestFlydslSdpaCdnaKernelMatch, RunsADumpOnlyBesideTheWriter)
{
    auto withDump = cdnaDroppingSpec();
    withDump.withRngDump = true;
    const GraphFixture dumping(buildFlydslSdpaRdnaGraph(withDump));
    const GraphFixture dropping(buildFlydslSdpaRdnaGraph(cdnaDroppingSpec()));
    const auto dumpBound = matchesGraph(FLYDSL_SDPA_CDNA, dumping.context());
    const auto dropBound = matchesGraph(FLYDSL_SDPA_CDNA, dropping.context());
    ASSERT_TRUE(dumpBound.has_value() && dropBound.has_value());
    size_t writers = 0;
    size_t matched = 0;
    for(const auto& kernel : stagedCdnaDropoutKernels())
    {
        ASSERT_TRUE(flydsl_sdpa::hasDropoutMaskWriter(kernel)) << kernel.name;
        for(const auto& arch : kernel.arch)
        {
            const auto mask = flydsl_sdpa::dropoutMaskKernel(kernel, arch);
            EXPECT_EQ(mask.source.kind, KernelSourceKind::KPACK) << arch;
            EXPECT_EQ(mask.getIntMetadata("block_threads"), 256) << arch;
            const auto& expected = flydsl_sdpa::dropoutMaskSignature();
            ASSERT_EQ(mask.source.signature.size(), expected.size()) << arch;
            for(size_t i = 0; i < expected.size(); ++i)
            {
                EXPECT_EQ(mask.source.signature[i].kind, expected[i].kind) << arch << " " << i;
                EXPECT_EQ(mask.source.signature[i].size, expected[i].size) << arch << " " << i;
                EXPECT_EQ(mask.source.signature[i].offset, expected[i].offset) << arch << " " << i;
            }
            ++writers;
        }
        if(!matchesKernel(FLYDSL_SDPA_CDNA, dropping.context(), kernel, *dropBound))
        {
            continue;
        }
        EXPECT_TRUE(matchesKernel(FLYDSL_SDPA_CDNA, dumping.context(), kernel, *dumpBound))
            << kernel.name;
        auto moved = kernel;
        moved.originDirectory
            = emptyDescriptorTree() / "FlyDSL" / "sdpa_cdna" / kernel.originDirectory.filename();
        EXPECT_FALSE(matchesKernel(FLYDSL_SDPA_CDNA, dumping.context(), moved, *dumpBound))
            << kernel.name;
        EXPECT_TRUE(matchesKernel(FLYDSL_SDPA_CDNA, dropping.context(), moved, *dropBound))
            << kernel.name;
        ++matched;
    }
    if(flydslShipsAnywhere("sdpa_cdna"))
    {
        EXPECT_GT(writers, 0U);
        EXPECT_GT(matched, 0U) << "no staged dropout object serves the dropping graph";
    }
}

TEST(TestFlydslSdpaCdnaKernelMatch, RunsADroppingGraphOnlyOnTheDropoutObjects)
{
    const auto dropping = cdnaDroppingSpec();
    auto noDrop = cdnaDroppingSpec();
    noDrop.dropoutProbability = 0.0F;
    // The dropout object: a dropping graph, never a plain one (probability 0 included).
    EXPECT_TRUE(cdnaAdmits(dropping, makeCdnaDropoutKernel()));
    EXPECT_FALSE(cdnaAdmits(cdnaSpec(), makeCdnaDropoutKernel()));
    EXPECT_FALSE(cdnaAdmits(noDrop, makeCdnaDropoutKernel()));
    // The plain objects: the undropped result at probability 0, never a drop.
    for(const auto& kernel : {makeCdnaKernel("generic", 128, 0, "bf16", 128),
                              makeCdnaKernel("dualwave", 128, 0),
                              makeCdnaKernel("decode", 128, 0, "bf16", 64)})
    {
        SCOPED_TRACE(kernel.name);
        EXPECT_TRUE(cdnaAdmits(noDrop, kernel));
        EXPECT_FALSE(cdnaAdmits(dropping, kernel));
    }
    // An object whose metadata says nothing about dropout serves nothing.
    auto unknown = makeCdnaKernel("generic", 128, 0, "bf16", 128);
    unknown.metadata.erase(CDNA_HAS_DROPOUT_FIELD);
    EXPECT_FALSE(cdnaAdmits(cdnaSpec(), unknown));
}

TEST(TestFlydslSdpaCdnaKernelMatch, RunsAKeyAlignedDroppingGraphOnTheAlignedDropoutObjects)
{
    // The non-causal dropout objects' builds without the KV tail mask (gfx942, gfx950): a
    // dropping graph whose key length the KV tile divides, never another one, never a padded
    // one, and never a graph that does not drop.
    auto aligned = makeCdnaDropoutKernel();
    aligned.metadata[CDNA_KV_ALIGN_FIELD] = int64_t{64};
    const auto masked = makeCdnaDropoutKernel();
    const auto dropping = cdnaDroppingSpec();
    ASSERT_EQ(dropping.seqLenKv % 64, 0);
    EXPECT_TRUE(cdnaAdmits(dropping, aligned));
    EXPECT_TRUE(cdnaAdmits(dropping, masked));
    auto ragged = dropping;
    ragged.seqLenQ = 333;
    ragged.seqLenKv = 333;
    EXPECT_FALSE(cdnaAdmits(ragged, aligned)) << "the object skips the KV tail mask";
    EXPECT_TRUE(cdnaAdmits(ragged, masked));
    auto padded = cdnaPaddedSpec();
    setDropout(padded, 0.1F);
    EXPECT_FALSE(cdnaAdmits(padded, aligned));
    EXPECT_TRUE(cdnaAdmits(padded, masked));
    auto noDrop = dropping;
    noDrop.dropoutProbability = 0.0F;
    EXPECT_FALSE(cdnaAdmits(noDrop, aligned));
}

TEST(TestFlydslSdpaCdnaKernelMatch, RunsADroppingGraphWithABiasOnTheDropoutBiasObjects)
{
    // Dropout with a bias (COVERAGE.md section 7.9): the dropout objects' bias
    // builds, which read the bias the vectorized objects read. Neither the plain dropout
    // object nor a bias object without dropout serves it; an f32 bias, which only the strided
    // objects read, runs on the buckets' strided dropout builds instead
    // (DropsOnTheBucketDropoutObjects).
    auto dropping = cdnaDroppingSpec();
    dropping.withBias = true;
    dropping.biasDataType = dropping.dataType;
    ASSERT_TRUE(cdnaGraphMatch(dropping).has_value());
    auto dropoutBias = makeCdnaDropoutKernel();
    dropoutBias.metadata[CDNA_HAS_BIAS_FIELD] = int64_t{1};
    EXPECT_TRUE(cdnaAdmits(dropping, dropoutBias));
    EXPECT_FALSE(cdnaAdmits(dropping, makeCdnaDropoutKernel()));
    EXPECT_FALSE(cdnaAdmits(dropping, makeCdnaKernel("generic", 128, 0, "bf16", 128, 0, 1, 1)));
    EXPECT_FALSE(cdnaAdmits(cdnaDroppingSpec(), dropoutBias));
    auto f32Bias = dropping;
    f32Bias.biasDataType = DataType::FLOAT;
    EXPECT_FALSE(cdnaAdmits(f32Bias, dropoutBias));
    // Under padding too, at a key length no multiple of the 4-key runs (vendored-kernel
    // modification 37), and not on the plain dropout object.
    auto padded = dropping;
    setPadding(padded, {256, 100}, {256, 77});
    padded.batch = 2;
    ASSERT_TRUE(cdnaGraphMatch(padded).has_value());
    EXPECT_TRUE(cdnaAdmits(padded, dropoutBias));
    EXPECT_FALSE(cdnaAdmits(padded, makeCdnaDropoutKernel()));
}

TEST(TestFlydslSdpaCdnaKernelMatch, DropsOnTheBucketDropoutObjects)
{
    // Dropout on the buckets: a bucket's dropout builds serve a dropping graph
    // at any multiple of 8 up to the bucket (head_dim 96 here, which no exact dropout object
    // serves), with V's own heads, and with a bias only the strided build reads (f32, or
    // broadcast along the keys); the bucket without dropout declines a dropping graph.
    const auto bucket = [](int64_t hasBias, int64_t kstrided, int64_t hasDropout) {
        auto kernel = makeCdnaKernel("generic", 128, 0, "bf16", 128, 0, 1, hasBias, 128, 1);
        kernel.metadata[CDNA_BIAS_KSTRIDED_FIELD] = kstrided;
        kernel.metadata[CDNA_HAS_DROPOUT_FIELD] = hasDropout;
        return kernel;
    };
    auto d96 = cdnaDroppingSpec();
    d96.headDim = 96;
    EXPECT_TRUE(cdnaAdmits(d96, bucket(0, 0, 1)));
    EXPECT_FALSE(cdnaAdmits(d96, bucket(0, 0, 0)));
    EXPECT_FALSE(cdnaAdmits(d96, makeCdnaDropoutKernel()));
    auto valueHeads = cdnaDroppingSpec();
    valueHeads.valueHeads = 4;
    EXPECT_TRUE(cdnaAdmits(valueHeads, bucket(0, 0, 1)));
    EXPECT_FALSE(cdnaAdmits(valueHeads, makeCdnaDropoutKernel()));
    auto f32Bias = cdnaDroppingSpec();
    f32Bias.withBias = true;
    f32Bias.biasDataType = DataType::FLOAT;
    EXPECT_TRUE(cdnaAdmits(f32Bias, bucket(1, 1, 1)));
    EXPECT_FALSE(cdnaAdmits(f32Bias, bucket(1, 0, 1)));
    EXPECT_FALSE(cdnaAdmits(f32Bias, bucket(1, 1, 0)));
    auto keyBroadcast = cdnaDroppingSpec();
    keyBroadcast.withBias = true;
    keyBroadcast.biasDataType = keyBroadcast.dataType;
    keyBroadcast.biasDims = {keyBroadcast.batch, keyBroadcast.heads, keyBroadcast.seqLenQ, 1};
    EXPECT_TRUE(cdnaAdmits(keyBroadcast, bucket(1, 1, 1)));
    EXPECT_FALSE(cdnaAdmits(keyBroadcast, bucket(1, 0, 1)));
    // A vectorized bias runs on the bucket's vectorized dropout build too.
    auto vectorized = keyBroadcast;
    vectorized.biasDims.clear();
    EXPECT_TRUE(cdnaAdmits(vectorized, bucket(1, 0, 1)));
}

TEST(TestFlydslSdpaCdnaKernelMatch, AddsABiasOnTheWideAndPairBuckets)
{
    // A bias on the wide and pair buckets: the 512 bucket's and the pair buckets' bias builds serve
    // head dims 264-504 and Q/K-V pairs (un-absorbed MLA 192/128 included) with a bias;
    // their plain builds decline it.
    auto wide = cdnaSpec();
    wide.heads = 4;
    wide.kvHeads = 1;
    wide.headDim = 384;
    wide.withBias = true;
    wide.biasDataType = wide.dataType;
    auto wideBucket = makeCdnaKernel("generic", 512, 0, "bf16", 128, 0, 1, 1, 512, 1);
    wideBucket.metadata["dv_split"] = int64_t{4};
    EXPECT_TRUE(cdnaAdmits(wide, wideBucket));
    wideBucket.metadata[CDNA_HAS_BIAS_FIELD] = int64_t{0};
    EXPECT_FALSE(cdnaAdmits(wide, wideBucket));
    for(const auto& [d, dv] : {std::pair<int64_t, int64_t>{128, 64}, {192, 128}})
    {
        auto pair = cdnaSpec();
        pair.headDim = d;
        pair.valueHeadDim = dv;
        pair.withBias = true;
        pair.biasDataType = pair.dataType;
        const auto pairBucket = makeCdnaKernel("generic", 256, 0, "bf16", 128, 0, 1, 1, 256, 1, 1);
        EXPECT_TRUE(cdnaAdmits(pair, pairBucket)) << d << "/" << dv;
        EXPECT_FALSE(
            cdnaAdmits(pair, makeCdnaKernel("generic", 256, 0, "bf16", 128, 0, 1, 0, 256, 1, 1)))
            << d << "/" << dv;
    }
}

TEST(TestFlydslSdpaCdnaKernelMatch, RunsAPaddedGraphsBiasOnTheVectorizedObjects)
{
    // Under padding a batch's key length need not be a multiple of the vectorized objects'
    // 4-key runs: their last real row reads the bias up to the launch's key length
    // (vendored-kernel modification 37), so they serve it as they do dense, sink included,
    // and the strided objects still do. A bias the vectorized objects cannot read (f32)
    // stays on the strided ones.
    auto padded = cdnaPaddedSpec();
    padded.withBias = true;
    padded.biasDataType = padded.dataType;
    auto dense = padded;
    dense.seqLensQ.clear();
    dense.seqLensKv.clear();
    dense.paddingMask = false;
    const auto vectorized = makeCdnaKernel("generic", 128, 0, "bf16", 128, 0, 1, 1);
    auto strided = vectorized;
    strided.metadata["bias_kstrided"] = int64_t{1};
    EXPECT_TRUE(cdnaAdmits(dense, vectorized));
    EXPECT_TRUE(cdnaAdmits(padded, vectorized));
    EXPECT_TRUE(cdnaAdmits(padded, strided));
    auto f32 = padded;
    f32.biasDataType = DataType::FLOAT;
    EXPECT_FALSE(cdnaAdmits(f32, vectorized));
    EXPECT_TRUE(cdnaAdmits(f32, strided));
    padded.withSink = true;
    auto vectorizedSink = vectorized;
    vectorizedSink.metadata["has_sink"] = int64_t{1};
    strided.metadata["has_sink"] = int64_t{1};
    EXPECT_TRUE(cdnaAdmits(padded, vectorizedSink));
    EXPECT_TRUE(cdnaAdmits(padded, strided));
}

TEST(TestFlydslSdpaCdnaKernelMatch, RunsAPaddedDroppingGraphOnTheDropoutObjects)
{
    // Dropout under padding: the dropout objects read each batch's lengths too.
    auto padded = cdnaPaddedSpec();
    setDropout(padded, 0.1F);
    for(const auto mask : {SdpaMask::NONE, SdpaMask::BOTTOM_RIGHT_CAUSAL})
    {
        padded.mask = mask;
        EXPECT_TRUE(cdnaAdmits(padded, makeCdnaDropoutKernel(128, mask == SdpaMask::NONE ? 0 : 1)));
        EXPECT_FALSE(cdnaAdmits(
            padded, makeCdnaKernel("decode", 128, mask == SdpaMask::NONE ? 0 : 1, "bf16", 64)));
    }
}

// ---------------------------------------------------------------------------
// GPU: the staged objects against a host reference
// ---------------------------------------------------------------------------

/// The op whose shipped-arch list (HIPKERNELPROVIDER_FLYDSL_ARCHS_<op>) holds @p engine's
/// objects, for reportUnstaged().
std::string_view shippedOpFor(const PackSymbols& engine)
{
    if(&engine == &FLYDSL_SDPA_CDNA_DUALWAVE)
    {
        return "sdpa_cdna_dualwave";
    }
    return &engine == &FLYDSL_SDPA_CDNA_DECODE ? "sdpa_cdna_decode" : "sdpa_cdna";
}

/// Every staged object for the context's arch that the kernel matcher admits for the graph.
/// Each must compute the same answer, so the GPU cases run them all: at an aligned length
/// that is both a masked object and one that skips the KV tail mask.
std::vector<KernelDefinition> stagedCdnaCandidates(const MatchContext& context,
                                                   const BoundTokens& bound)
{
    std::vector<KernelDefinition> candidates;
    const auto& device = context.deviceProperties.gcnArchName;
    for(const auto* engine :
        {&FLYDSL_SDPA_CDNA, &FLYDSL_SDPA_CDNA_DUALWAVE, &FLYDSL_SDPA_CDNA_DECODE})
    {
        // A build for RDNA targets only stages no CDNA set at all, and gfx942 no dual-wave
        // one. A set missing on a device this build ships its op for is a packaging fault,
        // not a family the device lacks.
        const auto* staged = findLoadedSet(engine->engineName);
        if(staged == nullptr)
        {
            if(flydslShipsForThisDevice(shippedOpFor(*engine)))
            {
                ADD_FAILURE() << "this build ships " << shippedOpFor(*engine)
                              << " for this device, but no " << engine->engineName
                              << " set is loaded";
            }
            continue;
        }
        for(const auto& pack : staged->packs)
        {
            for(const auto& kernel : pack.kernels)
            {
                const auto& arches = kernel.arch.empty() ? pack.arch : kernel.arch;
                if(std::find(arches.begin(), arches.end(), device) == arches.end())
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
                if(matchesCdnaKernel(context, definition, bound))
                {
                    candidates.push_back(std::move(definition));
                }
            }
        }
    }
    return candidates;
}

using Bf16 = hipdnn_data_sdk::types::bfloat16;

/// Deterministic k/32 values for |k| <= 32: exact in bf16, so the reference reads exactly
/// what the device does.
template <typename T>
std::vector<T> fillValues(size_t count, uint32_t seed)
{
    std::vector<T> values(count);
    uint32_t state = seed;
    for(auto& value : values)
    {
        state = state * 1664525U + 1013904223U;
        const auto k = static_cast<int32_t>((state >> 16) % 65U) - 32;
        value = T(static_cast<float>(k) / 32.0F);
    }
    return values;
}

/// A constant, N(0, 1) draws or U[0, 1) draws in Q, K and V when @p spec asks for one (separate
/// tensors only).
template <typename T>
void fillCdnaInputValues(const SdpaGraphSpec& spec,
                         std::vector<T>& q,
                         std::vector<T>& k,
                         std::vector<T>& v)
{
    if(!spec.inputValue.has_value() && !spec.normalInputs && !spec.uniformInputs)
    {
        return;
    }
    ASSERT_FALSE(spec.packedQkv);
    for(auto [operand, seed] : {std::pair{&q, 1U}, std::pair{&k, 2U}, std::pair{&v, 3U}})
    {
        const auto next = sdpaInputValueSource(spec, seed);
        for(auto& value : *operand)
        {
            value = T(next());
        }
    }
}

/// The LSE is computed in f32 from exact bf16 inputs; its magnitude is about ln(Skv). Tight
/// enough that an error the size vendored-kernel modification 21 fixed (1.2e-3) sits near
/// the bound.
constexpr double LSE_TOLERANCE = 2e-3;

/// The harness's host copies of Q, K, V and O and their logical (B, H, S, D) strides, K and V
/// starting @p kStart and @p vStart elements in (inside one packed buffer).
template <typename T>
struct CdnaHostOperands
{
    const std::vector<T>& q;
    const std::vector<T>& k;
    const std::vector<T>& v;
    const std::vector<T>& o;
    const std::vector<int64_t>& qStrides;
    const std::vector<int64_t>& kvStrides;
    const std::vector<int64_t>& vStrides;
    const std::vector<int64_t>& oStrides;
    int64_t kStart = 0;
    int64_t vStart = 0;

    static double at(const std::vector<T>& t,
                     const std::vector<int64_t>& strides,
                     int64_t start,
                     int64_t b,
                     int64_t h,
                     int64_t s,
                     int64_t d)
    {
        const int64_t index
            = start + b * strides[0] + h * strides[1] + s * strides[2] + d * strides[3];
        return static_cast<double>(static_cast<float>(t[static_cast<size_t>(index)]));
    }
};

/// A CDNA launch's RNG dump (FlydslSdpaRngDumpTestSupport.hpp): the oracle's mask bit for bit at
/// every element, padded rows and keys past a batch's length included, with hipDNN's keep-rate
/// check; and O as hipDNN's CPU reference computes it with the dump as its explicit mask and
/// the graph's bias, if any.
template <typename T, typename BiasAt>
void expectCdnaRngDump(const RngDumpReferenceProblem& reference,
                       const std::vector<float>& dumped,
                       const SdpaGraphSpec& spec,
                       const CdnaHostOperands<T>& host,
                       BiasAt biasAt,
                       double tolerance)
{
    using Host = CdnaHostOperands<T>;
    expectRngDumpIsTheOracleMask(
        dumped, reference.extents, reference.p, spec.dropoutSeed, spec.dropoutOffset);
    expectOutputIsTheReferenceUnderTheDumpAndBias(
        reference,
        dumped,
        [&host](int64_t b, int64_t h, int64_t s, int64_t e) {
            return Host::at(host.q, host.qStrides, 0, b, h, s, e);
        },
        [&host](int64_t b, int64_t h, int64_t j, int64_t e) {
            return Host::at(host.k, host.kvStrides, host.kStart, b, h, j, e);
        },
        [&host](int64_t b, int64_t h, int64_t j, int64_t e) {
            return Host::at(host.v, host.vStrides, host.vStart, b, h, j, e);
        },
        spec.withBias ? std::optional<BiasAt>(biasAt) : std::nullopt,
        // A packed sequence's rows past its slot are no outputs (the reference holds 0 there).
        [&host, &spec](int64_t b, int64_t h, int64_t s, int64_t e) {
            return spec.packed() && s >= spec.packedSeqLensQ[static_cast<size_t>(b)]
                       ? 0.0
                       : Host::at(host.o, host.oStrides, 0, b, h, s, e);
        },
        tolerance);
}

/// NaN over the harness's bias values at @p biasOffset (b, h, s, j), within @p extents [B, H, Sq,
/// Skv]: on every key of every third row from the second (biasNanRows), a row whose O and LSE are
/// NaN; and under padding at and past each batch's key length (biasNanPastKeys), which the
/// kernels must mask whatever the bias holds there; that needs a bias of its own per batch
/// (@p biasDims as the graph declares it).
template <typename BiasOffset>
void writeCdnaBiasNans(const SdpaGraphSpec& spec,
                       const std::vector<int64_t>& biasDims,
                       const std::array<int64_t, 4>& extents,
                       BiasOffset biasOffset,
                       std::vector<float>& biasValues)
{
    const auto [b, h, s, skv] = extents;
    ASSERT_TRUE(!spec.biasNanPastKeys
                || (!spec.seqLensKv.empty() && biasDims.size() == 4 && biasDims[0] == b));
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for(int64_t bi = 0; bi < b; ++bi)
    {
        const int64_t firstPast
            = spec.biasNanPastKeys
                  ? std::clamp<int64_t>(spec.seqLensKv[static_cast<size_t>(bi)], 0, skv)
                  : skv;
        for(int64_t hi = 0; hi < h; ++hi)
        {
            for(int64_t si = 0; si < s; ++si)
            {
                const bool nanRow = spec.biasNanRows && si % 3 == 1;
                for(int64_t j = nanRow ? 0 : firstPast; j < skv; ++j)
                {
                    biasValues[biasOffset(bi, hi, si, j)] = nan;
                }
            }
        }
    }
}

/// Whether a CDNA case's sink is 16-bit, in the query's dtype (vendored-kernel modification 41's
/// sink_on 1) rather than FLOAT.
inline bool cdnaSinkIsInTheQueryDtype(const SdpaGraphSpec& spec)
{
    return spec.sinkDataType.has_value() && *spec.sinkDataType == spec.dataType;
}

/// The sink logits a CDNA case binds, one per query head (none without a sink): random values
/// in the query's dtype plus, for a FLOAT sink, low bits no 16-bit dtype holds (vendored-kernel
/// modification 36), so a sink read as 16-bit is caught; or every one the spec's value, or -inf.
/// A sink in the query's dtype holds the values already rounded to it, so the reference sees
/// what the device reads.
template <typename T>
std::vector<float> cdnaSinkLogits(const SdpaGraphSpec& spec)
{
    const bool narrow = cdnaSinkIsInTheQueryDtype(spec);
    const auto values
        = spec.withSink ? fillValues<T>(static_cast<size_t>(spec.heads), 5U) : std::vector<T>{};
    std::vector<float> logits(values.size());
    for(size_t hi = 0; hi < values.size(); ++hi)
    {
        logits[hi] = static_cast<float>(values[hi])
                     + (narrow ? 0.0F : static_cast<float>((hi % 7) + 1) * 1.0e-3F);
    }
    if(spec.sinkValue)
    {
        std::fill(logits.begin(), logits.end(), *spec.sinkValue);
    }
    if(spec.sinkNegativeInfinity)
    {
        std::fill(logits.begin(), logits.end(), -std::numeric_limits<float>::infinity());
    }
    if(narrow)
    {
        for(auto& logit : logits)
        {
            logit = static_cast<float>(T(logit));
        }
    }
    return logits;
}

/// Uploads a CDNA case's sink logits (cdnaSinkLogits): FLOAT, or narrowed to the query's 16-bit
/// dtype when the spec's sink is in that dtype (vendored-kernel modification 41). Leaves
/// @p sinkDevice null without a sink.
template <typename T>
void uploadCdnaSink(const SdpaGraphSpec& spec,
                    const std::vector<float>& sinkLogits,
                    std::vector<void*>& allocations,
                    void*& sinkDevice)
{
    sinkDevice = nullptr;
    if(!spec.withSink)
    {
        return;
    }
    std::vector<T> narrowed;
    if(cdnaSinkIsInTheQueryDtype(spec))
    {
        for(const auto logit : sinkLogits)
        {
            narrowed.push_back(T(logit));
        }
    }
    const void* sinkHost = narrowed.empty() ? static_cast<const void*>(sinkLogits.data())
                                            : static_cast<const void*>(narrowed.data());
    const size_t sinkBytes
        = static_cast<size_t>(spec.heads) * (narrowed.empty() ? sizeof(float) : sizeof(T));
    ASSERT_EQ(hipSuccess, hipMalloc(&sinkDevice, sinkBytes));
    allocations.push_back(sinkDevice);
    ASSERT_EQ(hipSuccess, hipMemcpy(sinkDevice, sinkHost, sinkBytes, hipMemcpyHostToDevice));
}

/// A CDNA sink case's O and LSE against hipDNN's CPU reference (FLOAT [1, Hq, 1, 1], SEM-022;
/// FlydslSdpaCpuReferenceTestSupport.hpp), with the bias, band and padding @p problem holds.
template <typename T, typename BiasAt>
void expectCdnaSinkIsTheCpuReference(const SdpaCpuReferenceProblem& problem,
                                     const CdnaHostOperands<T>& host,
                                     BiasAt biasAt,
                                     const std::vector<float>& stats,
                                     bool statsSequenceMajor,
                                     double tolerance,
                                     double lseTolerance)
{
    using Host = CdnaHostOperands<T>;
    expectSdpaIsTheCpuReference(
        problem,
        [&host](int64_t b, int64_t h, int64_t s, int64_t e) {
            return Host::at(host.q, host.qStrides, 0, b, h, s, e);
        },
        [&host](int64_t b, int64_t h, int64_t j, int64_t e) {
            return Host::at(host.k, host.kvStrides, host.kStart, b, h, j, e);
        },
        [&host](int64_t b, int64_t h, int64_t j, int64_t e) {
            return Host::at(host.v, host.vStrides, host.vStart, b, h, j, e);
        },
        biasAt,
        [&host](int64_t b, int64_t h, int64_t s, int64_t e) {
            return Host::at(host.o, host.oStrides, 0, b, h, s, e);
        },
        [&](int64_t b, int64_t h, int64_t s) {
            const auto index = statsSequenceMajor ? (b * problem.seqLenQ + s) * problem.heads + h
                                                  : (b * problem.heads + h) * problem.seqLenQ + s;
            return static_cast<double>(stats[static_cast<size_t>(index)]);
        },
        tolerance,
        lseTolerance);
}

/// A packed (THD) CDNA device case's outputs and tables (vendored-kernel modifications 34 and
/// 47): Q's token table, the tokens O and the LSE span (a guard of Sq rows past the last
/// region), and their device buffers.
struct CdnaPackedOutputs
{
    std::vector<int32_t> offsetsQ{0};
    int64_t tokensQ = 0;
    size_t oCount = 0;
    size_t statsCount = 0;
    /// The tokens the sequences span (at least one), without the guard rows past the last
    /// region: what a head-major LSE's head stride must cover.
    int64_t rawTokensQ = 1;
    /// 0 for the token-major [T, H] LSE over tokensQ tokens; else the element stride between
    /// heads of the head-major (H, T) one, headStride * heads elements long.
    int64_t statsHeadStride = 0;
    void* oDevice = nullptr;
    void* statsDevice = nullptr;
    /// exactPackedBuffers: the operands' end-guarded allocations, freed with the outputs.
    std::vector<std::shared_ptr<EndGuardedAllocation>> guarded;
};

/// Sequence bi's token si, head hi, element e of the dense @p dense (laid out by @p strides),
/// packed token-major at its entry of @p offsets, over @p tokens tokens.
template <typename T>
std::vector<T> packCdnaOperand(const std::vector<T>& dense,
                               const std::vector<int64_t>& strides,
                               const std::vector<int32_t>& offsets,
                               const std::vector<int32_t>& lengths,
                               int64_t tokens,
                               int64_t heads,
                               int64_t width,
                               bool headMajor = false)
{
    std::vector<T> out(static_cast<size_t>(tokens * heads * width), T(0.0F));
    for(size_t bi = 0; bi < lengths.size(); ++bi)
    {
        for(int64_t si = 0; si < lengths[bi]; ++si)
        {
            for(int64_t hi = 0; hi < heads; ++hi)
            {
                for(int64_t e = 0; e < width; ++e)
                {
                    const int64_t dstRow = headMajor ? hi * tokens + offsets[bi] + si
                                                     : (offsets[bi] + si) * heads + hi;
                    out[static_cast<size_t>(dstRow * width + e)] = dense[static_cast<size_t>(
                        static_cast<int64_t>(bi) * strides[0] + hi * strides[1] + si * strides[2]
                        + e * strides[3])];
                }
            }
        }
    }
    return out;
}

/// Stages packed @p spec on the device (each operand's slots token-major at its table entry:
/// end to end, or at its own origin in any order, packedOrigins*), points @p buffers' Q, K, V,
/// O and LSE at the packed buffers and adds both tables. Every allocation joins
/// @p allocations; O and the LSE are left for the caller to poison.
template <typename T>
void stageCdnaPacked(const SdpaGraphSpec& spec,
                     const std::vector<T>& q,
                     const std::vector<T>& k,
                     const std::vector<T>& v,
                     const std::array<std::vector<int64_t>, 3>& strides,
                     std::vector<void*>& allocations,
                     std::vector<hipdnnPluginDeviceBuffer_t>& buffers,
                     CdnaPackedOutputs& packed)
{
    ASSERT_FALSE(spec.packedQkv);
    ASSERT_EQ(sdpaPackedLengthsOutsideRegions(spec), "");
    const int64_t h = spec.heads;
    const int64_t hk = spec.kvHeads;
    const int64_t hv = spec.valueHeads.value_or(hk);
    const int64_t d = spec.headDim;
    const int64_t dv = spec.valueHeadDim.value_or(d);
    packed.offsetsQ = sdpaPackedTable(spec.packedOriginsQ, spec.packedSeqLensQ);
    const auto offsetsKv = sdpaPackedTable(spec.packedOriginsKv, spec.packedSeqLensKv);
    // A guard of S rows past the last region, or none in exact end-guarded buffers
    // (exactPackedBuffers), where a load or store past the tensor faults.
    const bool exact = spec.exactPackedBuffers;
    const bool headMajor = spec.layout == SdpaLayout::BHSD;
    const int64_t rawQ = sdpaPackedTokens(packed.offsetsQ, spec.packedSeqLensQ);
    const int64_t rawKv = sdpaPackedTokens(offsetsKv, spec.packedSeqLensKv);
    packed.tokensQ = headMajor ? std::max(rawQ, spec.seqLenQ) : rawQ + (exact ? 0 : spec.seqLenQ);
    const int64_t tokensKv
        = headMajor ? std::max(rawKv, spec.seqLenKv) : rawKv + (exact ? 0 : spec.seqLenKv);
    packed.oCount = static_cast<size_t>(packed.tokensQ * h * dv);
    packed.rawTokensQ = std::max<int64_t>(rawQ, 1);
    if(!spec.statsSequenceMajor)
    {
        packed.statsHeadStride = spec.statsHeadStride.value_or(packed.rawTokensQ);
        ASSERT_GE(packed.statsHeadStride, packed.rawTokensQ);
    }
    packed.statsCount = static_cast<size_t>(packed.statsHeadStride > 0 ? packed.statsHeadStride * h
                                                                       : packed.tokensQ * h);
    const auto allocate = [&](void*& device, size_t bytes) {
        if(exact)
        {
            packed.guarded.push_back(std::make_shared<EndGuardedAllocation>(bytes));
            device = packed.guarded.back()->get();
            return;
        }
        ASSERT_EQ(hipSuccess, hipMalloc(&device, bytes));
        allocations.push_back(device);
    };
    const auto upload = [&allocate](void*& device, const auto& host) {
        using Element = typename std::decay_t<decltype(host)>::value_type;
        allocate(device, host.size() * sizeof(Element));
        ASSERT_EQ(
            hipSuccess,
            hipMemcpy(device, host.data(), host.size() * sizeof(Element), hipMemcpyHostToDevice));
    };
    std::map<int64_t, void*> devices;
    upload(
        devices[FLYDSL_SDPA_RDNA_Q_UID],
        packCdnaOperand(
            q, strides[0], packed.offsetsQ, spec.packedSeqLensQ, packed.tokensQ, h, d, headMajor));
    upload(devices[FLYDSL_SDPA_RDNA_K_UID],
           packCdnaOperand(
               k, strides[1], offsetsKv, spec.packedSeqLensKv, tokensKv, hk, d, headMajor));
    upload(devices[FLYDSL_SDPA_RDNA_V_UID],
           packCdnaOperand(
               v, strides[2], offsetsKv, spec.packedSeqLensKv, tokensKv, hv, dv, headMajor));
    auto deviceOffsetsQ = packed.offsetsQ;
    if(const auto it = spec.raggedMultiplierOf.find(FLYDSL_SDPA_RDNA_Q_UID);
       it != spec.raggedMultiplierOf.end() && it->second != strides[0][2])
    {
        ASSERT_GT(it->second, 0);
        for(auto& offset : deviceOffsetsQ)
        {
            const int64_t scaled = static_cast<int64_t>(offset) * strides[0][2];
            ASSERT_EQ(scaled % it->second, 0);
            offset = static_cast<int32_t>(scaled / it->second);
        }
    }
    auto deviceOffsetsKv = offsetsKv;
    if(const auto it = spec.raggedMultiplierOf.find(FLYDSL_SDPA_RDNA_K_UID);
       it != spec.raggedMultiplierOf.end() && it->second != strides[1][2])
    {
        ASSERT_GT(it->second, 0);
        for(auto& offset : deviceOffsetsKv)
        {
            const int64_t scaled = static_cast<int64_t>(offset) * strides[1][2];
            ASSERT_EQ(scaled % it->second, 0);
            offset = static_cast<int32_t>(scaled / it->second);
        }
    }
    upload(devices[FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID], deviceOffsetsQ);
    upload(devices[FLYDSL_SDPA_RDNA_RAGGED_OFFSET_KV_UID], deviceOffsetsKv);
    allocate(packed.oDevice, packed.oCount * sizeof(T));
    allocate(packed.statsDevice, packed.statsCount * sizeof(float));
    devices[FLYDSL_SDPA_RDNA_O_UID] = packed.oDevice;
    devices[FLYDSL_SDPA_RDNA_STATS_UID] = packed.statsDevice;
    for(auto& buffer : buffers)
    {
        const auto it = devices.find(buffer.uid);
        if(it != devices.end())
        {
            buffer.ptr = it->second;
        }
    }
    buffers.push_back(
        {FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID, devices[FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID]});
    buffers.push_back(
        {FLYDSL_SDPA_RDNA_RAGGED_OFFSET_KV_UID, devices[FLYDSL_SDPA_RDNA_RAGGED_OFFSET_KV_UID]});
}

/// Fills each packed sequence's own O and LSE rows with @p fill before a repeat launch; every
/// token no sequence owns keeps the first launch's poison (unpackCdnaPackedOutputs checks it).
template <typename T>
void refillCdnaPackedRows(const SdpaGraphSpec& spec, const CdnaPackedOutputs& packed, int fill)
{
    const int64_t h = spec.heads;
    const auto dvBytes = static_cast<size_t>(spec.valueHeadDim.value_or(spec.headDim)) * sizeof(T);
    const bool headMajor = spec.layout == SdpaLayout::BHSD;
    for(int64_t bi = 0; bi < spec.batch; ++bi)
    {
        const auto firstToken = static_cast<size_t>(packed.offsetsQ[static_cast<size_t>(bi)]);
        const auto first = firstToken * static_cast<size_t>(h);
        const auto rowCount = static_cast<size_t>(sdpaPackedQueryRows(spec, bi));
        const auto rows = rowCount * static_cast<size_t>(h);
        if(headMajor)
        {
            for(int64_t hi = 0; hi < h; ++hi)
            {
                const auto rowStart = static_cast<size_t>(hi * packed.tokensQ) + firstToken;
                ASSERT_EQ(hipSuccess,
                          hipMemset(static_cast<char*>(packed.oDevice) + rowStart * dvBytes,
                                    fill,
                                    rowCount * dvBytes));
            }
        }
        else
        {
            ASSERT_EQ(hipSuccess,
                      hipMemset(static_cast<char*>(packed.oDevice) + first * dvBytes,
                                fill,
                                rows * dvBytes));
        }
        if(packed.statsHeadStride == 0)
        {
            ASSERT_EQ(hipSuccess,
                      hipMemset(static_cast<float*>(packed.statsDevice) + first,
                                fill,
                                rows * sizeof(float)));
            continue;
        }
        for(int64_t hi = 0; hi < h; ++hi)
        {
            ASSERT_EQ(hipSuccess,
                      hipMemset(static_cast<float*>(packed.statsDevice)
                                    + static_cast<size_t>(hi * packed.statsHeadStride) + firstToken,
                                fill,
                                rowCount * sizeof(float)));
        }
    }
}

/// The dropout mask exposed (separate tensors only): Q zero, so every visible key has the same
/// probability, and V the identity on its first head_dim keys, so O[i][e] is nonzero exactly
/// when key e of row i is kept.
template <typename T>
void exposeCdnaDropoutMask(const SdpaGraphSpec& spec, std::vector<T>& q, std::vector<T>& v)
{
    ASSERT_FALSE(spec.packedQkv);
    std::fill(q.begin(), q.end(), T(0.0F));
    const int64_t hv = spec.valueHeads.value_or(spec.kvHeads);
    const int64_t dv = spec.valueHeadDim.value_or(spec.headDim);
    const auto strides = sdpaStrides(spec.valueLayout.value_or(spec.layout), hv, spec.seqLenKv, dv);
    for(int64_t bi = 0; bi < spec.batch; ++bi)
    {
        for(int64_t hi = 0; hi < hv; ++hi)
        {
            for(int64_t j = 0; j < spec.seqLenKv; ++j)
            {
                for(int64_t e = 0; e < dv; ++e)
                {
                    v[static_cast<size_t>(bi * strides[0] + hi * strides[1] + j * strides[2]
                                          + e * strides[3])]
                        = T(j == e ? 1.0F : 0.0F);
                }
            }
        }
    }
}

/// A packed (THD) launch's O and LSE, read back from @p packed's device buffers (Q's
/// sequences at their entries of its offsetsQ, tokensQ tokens with a guard of Sq rows past the
/// last region) and unpacked into the dense @p o (laid out by @p oStrides) and
/// @p stats, so the dense oracle checks them unchanged. A sequence owns its query rows
/// (sdpaPackedQueryRows): a slot's rows past them are no outputs, which the dense tensors then
/// hold as the reference's padded rows (O = 0, LSE = -inf). Every element no sequence owns --
/// slot tails, gaps between regions and the guard -- must still hold the fill's NaN.
template <typename T>
void unpackCdnaPackedOutputs(const SdpaGraphSpec& spec,
                             const CdnaPackedOutputs& packed,
                             const std::vector<int64_t>& oStrides,
                             bool withStats,
                             std::vector<T>& o,
                             std::vector<float>& stats)
{
    const auto& offsetsQ = packed.offsetsQ;
    const int64_t tokensQ = packed.tokensQ;
    const void* packedODevice = packed.oDevice;
    const void* packedStatsDevice = packed.statsDevice;
    const int64_t b = spec.batch;
    const int64_t h = spec.heads;
    const int64_t s = spec.seqLenQ;
    const int64_t dv = spec.valueHeadDim.value_or(spec.headDim);
    const auto packedOCount = static_cast<size_t>(tokensQ * h * dv);
    const auto packedStatsCount = packed.statsCount;
    std::vector<T> packedO(packedOCount);
    std::vector<float> packedStats(packedStatsCount);
    ASSERT_EQ(
        hipSuccess,
        hipMemcpy(packedO.data(), packedODevice, packedOCount * sizeof(T), hipMemcpyDeviceToHost));
    ASSERT_EQ(hipSuccess,
              hipMemcpy(packedStats.data(),
                        packedStatsDevice,
                        packedStatsCount * sizeof(float),
                        hipMemcpyDeviceToHost));
    std::vector<bool> owned(static_cast<size_t>(tokensQ), false);
    for(int64_t bi = 0; bi < b; ++bi)
    {
        const int64_t first = offsetsQ[static_cast<size_t>(bi)];
        const int64_t rows = sdpaPackedQueryRows(spec, bi);
        for(int64_t si = 0; si < spec.packedSeqLensQ[static_cast<size_t>(bi)]; ++si)
        {
            const bool ownedRow = si < rows;
            if(ownedRow)
            {
                owned[static_cast<size_t>(first + si)] = true;
            }
            const bool headMajor = spec.layout == SdpaLayout::BHSD;
            for(int64_t hi = 0; hi < h; ++hi)
            {
                const int64_t dstRow
                    = headMajor ? hi * tokensQ + first + si : (first + si) * h + hi;
                for(int64_t e = 0; e < dv; ++e)
                {
                    o[static_cast<size_t>(bi * oStrides[0] + hi * oStrides[1] + si * oStrides[2]
                                          + e * oStrides[3])]
                        = ownedRow ? packedO[static_cast<size_t>(dstRow * dv + e)] : T(0.0F);
                }
                if(withStats)
                {
                    const auto statsIndex
                        = spec.statsSequenceMajor ? (bi * s + si) * h + hi : (bi * h + hi) * s + si;
                    const auto packedStatsIndex = packed.statsHeadStride > 0
                                                      ? hi * packed.statsHeadStride + first + si
                                                      : (first + si) * h + hi;
                    stats[static_cast<size_t>(statsIndex)]
                        = ownedRow ? packedStats[static_cast<size_t>(packedStatsIndex)]
                                   : -std::numeric_limits<float>::infinity();
                }
            }
        }
    }
    // Every element no sequence owns: still the fill's NaN.
    const bool headMajorO = spec.layout == SdpaLayout::BHSD;
    int64_t strayWrites = 0;
    for(int64_t t = 0; t < tokensQ; ++t)
    {
        if(owned[static_cast<size_t>(t)])
        {
            continue;
        }
        for(int64_t hi = 0; hi < h; ++hi)
        {
            const int64_t oRow = headMajorO ? hi * tokensQ + t : t * h + hi;
            for(int64_t e = 0; e < dv; ++e)
            {
                strayWrites
                    += std::isnan(static_cast<float>(packedO[static_cast<size_t>(oRow * dv + e)]))
                           ? 0
                           : 1;
            }
            if(packed.statsHeadStride == 0)
            {
                strayWrites += std::isnan(packedStats[static_cast<size_t>(t * h + hi)]) ? 0 : 1;
            }
        }
    }
    // A head-major LSE: every element of each head's run of headStride the sequences do not own,
    // the gap past the last token included.
    for(int64_t hi = 0; hi < (packed.statsHeadStride > 0 ? h : 0); ++hi)
    {
        for(int64_t t = 0; t < packed.statsHeadStride; ++t)
        {
            if(t < tokensQ && owned[static_cast<size_t>(t)])
            {
                continue;
            }
            strayWrites
                += std::isnan(packedStats[static_cast<size_t>(hi * packed.statsHeadStride + t)])
                       ? 0
                       : 1;
        }
    }
    EXPECT_EQ(strayWrites, 0) << "packed O or LSE written at a token no sequence owns";
}

/// Whether padded row @p row (batch, head, query) holds O = 0 and LSE = -inf exactly, on a sink
/// object too: it is padding, not a row no key reached.
template <typename T>
bool cdnaPaddedRowIsExact(const SdpaGraphSpec& spec,
                          const std::vector<T>& o,
                          const std::vector<int64_t>& oStrides,
                          const std::vector<float>& stats,
                          bool withStats,
                          const std::array<int64_t, 3>& row)
{
    const auto [bi, hi, si] = row;
    const int64_t h = spec.heads;
    const int64_t s = spec.seqLenQ;
    const int64_t dv = spec.valueHeadDim.value_or(spec.headDim);
    bool exact = true;
    for(int64_t e = 0; e < dv; ++e)
    {
        exact = exact && CdnaHostOperands<T>::at(o, oStrides, 0, bi, hi, si, e) == 0.0;
    }
    if(withStats)
    {
        const auto statsIndex
            = spec.statsSequenceMajor ? (bi * s + si) * h + hi : (bi * h + hi) * s + si;
        const auto lse = stats[static_cast<size_t>(statsIndex)];
        exact = exact && std::isinf(lse) && lse < 0.0F;
    }
    return exact;
}

/// Runs each of @p kernels for @p spec through prepare() and launch() and checks every
/// output element against a double-precision reference, in the memory layout @p spec names:
/// BSHD, BHSD, or Q, K and V as views into one packed buffer. The inputs and the reference
/// are computed once and shared by every kernel: the reference is the costly part, and the
/// kernels a shape admits are often a dozen tile variants.
/// Whether @p kernel, run for @p spec, reads the zero bias its launch stages in the workspace: a
/// bias object for a graph without a bias (a scale that needs scaled scores).
bool cdnaReadsZeroBias(const SdpaGraphSpec& spec, const KernelDefinition& kernel)
{
    const auto* hasBias = tryGetMetadataField<int64_t>(kernel.metadata, CDNA_HAS_BIAS_FIELD);
    return !spec.withBias && hasBias != nullptr && *hasBias == 1;
}

/// Whether @p spec is packed with both lengths, every one inside its slot (PyTorch's
/// seqused_k): the form hipDNN's executors run as the dense padded graph
/// (RaggedSdpaDensify.hpp, a length past its slot an error), so hipDNN's CPU reference checks it.
bool cdnaDensifiable(const SdpaGraphSpec& spec)
{
    if(!spec.packed() || spec.seqLensQ.empty() || spec.seqLensKv.empty())
    {
        return false;
    }
    for(size_t bi = 0; bi < static_cast<size_t>(spec.batch); ++bi)
    {
        if(spec.seqLensQ[bi] < 0 || spec.seqLensQ[bi] > spec.packedSeqLensQ[bi]
           || spec.seqLensKv[bi] < 0 || spec.seqLensKv[bi] > spec.packedSeqLensKv[bi])
        {
            return false;
        }
    }
    return true;
}

/// The NaN device values a spec asks for, in the dense @p q, @p k and @p v (K and V laid out
/// by @p kStrides and @p vStrides):
///  - NaN in Q's first column at one query position (every batch and head), or in K's at one
///    key (every batch and KV head): every row that sees it must come out NaN, O and LSE, as
///    PyTorch's does. Separate Q and K buffers only.
///  - Packed with lengths (PyTorch's seqused_k): NaN in every K and V element of a slot past
///    its length, which the packed K and V then hold, so a kernel that reads one turns its rows
///    NaN.
template <typename T>
void writeCdnaNans(const SdpaGraphSpec& spec,
                   const std::vector<int64_t>& kStrides,
                   const std::vector<int64_t>& vStrides,
                   std::vector<T>& q,
                   std::vector<T>& k,
                   std::vector<T>& v)
{
    const T nan(std::numeric_limits<float>::quiet_NaN());
    if(!spec.packedQkv && (spec.queryNanPosition || spec.keyNanPosition))
    {
        const auto qNanStrides = sdpaStrides(spec.layout, spec.heads, spec.seqLenQ, spec.headDim);
        const auto kNanStrides
            = sdpaStrides(spec.layout, spec.kvHeads, spec.seqLenKv, spec.headDim);
        for(int64_t bi = 0; bi < spec.batch; ++bi)
        {
            for(int64_t hi = 0; spec.queryNanPosition && hi < spec.heads; ++hi)
            {
                q[static_cast<size_t>(bi * qNanStrides[0] + hi * qNanStrides[1]
                                      + *spec.queryNanPosition * qNanStrides[2])]
                    = nan;
            }
            for(int64_t hi = 0; spec.keyNanPosition && hi < spec.kvHeads; ++hi)
            {
                k[static_cast<size_t>(bi * kNanStrides[0] + hi * kNanStrides[1]
                                      + *spec.keyNanPosition * kNanStrides[2])]
                    = nan;
            }
        }
    }
    // SEM-027: a value (NaN or infinity) at every V key no row of a batch sees, which no output
    // may see either.
    if(spec.unseenValue.has_value())
    {
        ASSERT_FALSE(spec.packedQkv);
        const T unseen(*spec.unseenValue);
        const int64_t hv = spec.valueHeads.value_or(spec.kvHeads);
        const int64_t dv = spec.valueHeadDim.value_or(spec.headDim);
        for(int64_t bi = 0; bi < spec.batch; ++bi)
        {
            for(int64_t j = 0; j < spec.seqLenKv; ++j)
            {
                if(sdpaSomeRowSeesKey(spec, bi, j))
                {
                    continue;
                }
                for(int64_t hi = 0; hi < hv; ++hi)
                {
                    for(int64_t e = 0; e < dv; ++e)
                    {
                        v[static_cast<size_t>(bi * vStrides[0] + hi * vStrides[1] + j * vStrides[2]
                                              + e * vStrides[3])]
                            = unseen;
                    }
                }
            }
        }
    }
    if(!spec.slotTailNan)
    {
        return;
    }
    ASSERT_TRUE(spec.packed() && !spec.seqLensKv.empty() && !spec.packedQkv);
    const int64_t dv = spec.valueHeadDim.value_or(spec.headDim);
    for(int64_t bi = 0; bi < spec.batch; ++bi)
    {
        const int64_t slot = spec.packedSeqLensKv[static_cast<size_t>(bi)];
        const int64_t length
            = std::clamp<int64_t>(spec.seqLensKv[static_cast<size_t>(bi)], 0, slot);
        for(int64_t j = length; j < slot; ++j)
        {
            for(int64_t hi = 0; hi < spec.kvHeads; ++hi)
            {
                for(int64_t e = 0; e < spec.headDim; ++e)
                {
                    k[static_cast<size_t>(bi * kStrides[0] + hi * kStrides[1] + j * kStrides[2]
                                          + e * kStrides[3])]
                        = nan;
                }
                for(int64_t e = 0; e < dv; ++e)
                {
                    v[static_cast<size_t>(bi * vStrides[0] + hi * vStrides[1] + j * vStrides[2]
                                          + e * vStrides[3])]
                        = nan;
                }
            }
        }
    }
}

/// @p o and @p stats with a packed graph's rows past each Q slot set as hipDNN's reference
/// writes padded rows (O = 0, LSE = -inf): they are no outputs, and the dense rewrite packs back
/// only slot rows.
template <typename T>
std::pair<std::vector<T>, std::vector<float>>
    cdnaAbsentRowsAsPadded(const SdpaGraphSpec& spec,
                           const std::vector<int64_t>& oStrides,
                           std::vector<T> o,
                           std::vector<float> stats)
{
    const int64_t h = spec.heads;
    const int64_t s = spec.seqLenQ;
    const int64_t dv = spec.valueHeadDim.value_or(spec.headDim);
    for(int64_t bi = 0; spec.packed() && bi < spec.batch; ++bi)
    {
        for(int64_t hi = 0; hi < h; ++hi)
        {
            for(int64_t si = spec.packedSeqLensQ[static_cast<size_t>(bi)]; si < s; ++si)
            {
                for(int64_t e = 0; e < dv; ++e)
                {
                    o[static_cast<size_t>(bi * oStrides[0] + hi * oStrides[1] + si * oStrides[2]
                                          + e * oStrides[3])]
                        = T(0.0F);
                }
                const auto statsIndex
                    = spec.statsSequenceMajor ? (bi * s + si) * h + hi : (bi * h + hi) * s + si;
                stats[static_cast<size_t>(statsIndex)] = -std::numeric_limits<float>::infinity();
            }
        }
    }
    return {std::move(o), std::move(stats)};
}

/// @p length(bi) for each of the @p batch sequences, as the INT32 per-batch lengths hipDNN's
/// references take.
template <typename Length>
std::vector<int32_t> sequenceLengths(int64_t batch, const Length& length)
{
    std::vector<int32_t> lengths;
    lengths.reserve(static_cast<size_t>(batch));
    for(int64_t bi = 0; bi < batch; ++bi)
    {
        lengths.push_back(static_cast<int32_t>(length(bi)));
    }
    return lengths;
}

/// Fills the workspace with NaN (0xFF bytes) on the launch's own stream when @p spec asks, so
/// what a rebase or split reads before writing shows in the answer.
void poisonWorkspaceWithNan(const SdpaGraphSpec& spec,
                            bool readsZeroBias,
                            const GuardedWorkspace& workspace,
                            size_t workspaceBytes,
                            const Handle& handle)
{
    if(spec.nanWorkspace && !readsZeroBias && workspace.get() != nullptr)
    {
        ASSERT_EQ(hipSuccess,
                  hipMemsetAsync(workspace.get(), 0xFF, workspaceBytes, handle.getStream()));
        ASSERT_EQ(hipSuccess, hipGetLastError());
    }
}

/// Writes the masked bias values the spec asks for into @p biasValues: every third row at
/// @p biasLowest, as a padding mask writes it (the row's scores stay finite, so its softmax is
/// uniform over its keys rather than keyless), and leading keys or whole rows at -inf.
template <typename BiasOffset>
void writeCdnaBiasMasks(const SdpaGraphSpec& spec,
                        const std::array<int64_t, 4>& extents,
                        float biasLowest,
                        BiasOffset biasOffset,
                        std::vector<float>& biasValues)
{
    if(!spec.withBias
       || (!spec.biasMasksRows && spec.biasNegativeInfinityLeadingKeys <= 0
           && !spec.biasNegativeInfinityRows))
    {
        return;
    }
    const auto [b, h, s, skv] = extents;
    const float negativeInfinity = -std::numeric_limits<float>::infinity();
    for(int64_t bi = 0; bi < b; ++bi)
    {
        for(int64_t hi = 0; hi < h; ++hi)
        {
            for(int64_t si = 0; si < s; ++si)
            {
                if(spec.biasMasksRows && si % 3 == 0)
                {
                    for(int64_t j = 0; j < skv; ++j)
                    {
                        biasValues[biasOffset(bi, hi, si, j)] = biasLowest;
                    }
                }
                const int64_t masked = spec.biasNegativeInfinityRows && si % 3 == 0
                                           ? skv
                                           : std::min(spec.biasNegativeInfinityLeadingKeys, skv);
                for(int64_t j = 0; j < masked; ++j)
                {
                    biasValues[biasOffset(bi, hi, si, j)] = negativeInfinity;
                }
            }
        }
    }
}

template <typename T>
void expectCandidatesMatchReference(const MatchContext& context,
                                    const BoundTokens& bound,
                                    const std::vector<KernelDefinition>& kernels,
                                    const SdpaGraphSpec& spec,
                                    double absoluteTolerance,
                                    int launches = 1,
                                    const std::vector<float>& sinkOverride = {})
{
    // The deprecated booleans resolved as the reference does: either one alone is causal;
    // causal_mask keeps the stored alignment, and causal_mask_bottom_right is bottom-right.
    using hipdnn_flatbuffers_sdk::data_objects::DiagonalAlignment;
    const bool causal = spec.mask != SdpaMask::NONE || spec.deprecatedCausalTopLeft
                        || spec.deprecatedCausalBottomRight;
    const bool alignBottomRight
        = spec.deprecatedCausalBottomRight
          || spec.diagonalAlignment.value_or(spec.mask == SdpaMask::BOTTOM_RIGHT_CAUSAL
                                                 ? DiagonalAlignment::BOTTOM_RIGHT
                                                 : DiagonalAlignment::TOP_LEFT)
                 == DiagonalAlignment::BOTTOM_RIGHT;
    const int64_t b = spec.batch;
    const int64_t s = spec.seqLenQ;
    const int64_t skv = spec.seqLenKv;
    const int64_t h = spec.heads;
    const int64_t hk = spec.kvHeads;
    // V's head count: K's, or one of its own (vendored-kernel modification 42).
    const int64_t hv = spec.valueHeads.value_or(hk);
    const int64_t d = spec.headDim;
    // V's and O's head dim: Q/K's, or narrower (MLA).
    const int64_t dv = spec.valueHeadDim.value_or(d);
    // Logical (B, H, S, D) strides of each operand, as the graph states them. In a packed
    // buffer K and V start one and two heads' worth of a token's row after Q.
    const auto qStrides
        = spec.packedQkv ? sdpaPackedQkvStrides(spec) : sdpaStrides(spec.layout, h, s, d);
    const auto kvStrides
        = spec.packedQkv ? sdpaPackedQkvStrides(spec) : sdpaStrides(spec.layout, hk, skv, d);
    const auto vStrides = spec.packedQkv
                              ? sdpaPackedQkvStrides(spec)
                              : sdpaStrides(spec.valueLayout.value_or(spec.layout), hv, skv, dv);
    const auto oStrides = sdpaStrides(spec.layout, h, s, dv);
    const int64_t kStart = spec.packedQkv ? h * d : 0;
    const int64_t vStart = spec.packedQkv ? 2 * h * d : 0;
    const auto qCount = static_cast<size_t>(spec.packedQkv ? b * s * 3 * h * d : b * s * h * d);
    const auto kvCount = static_cast<size_t>(b * skv * hk * d);
    const auto vCount = static_cast<size_t>(b * skv * hv * dv);
    const auto oCount = static_cast<size_t>(b * s * h * dv);
    auto q = fillValues<T>(qCount, 1U);
    auto k = spec.packedQkv ? q : fillValues<T>(kvCount, 2U);
    auto v = spec.packedQkv ? q : fillValues<T>(vCount, 3U);
    if(spec.valueScale.has_value() && !spec.packedQkv)
    {
        for(auto& value : v)
        {
            value = T(static_cast<float>(value) * *spec.valueScale);
        }
    }
    fillCdnaInputValues(spec, q, k, v);
    if(spec.exposeDropoutMask)
    {
        ASSERT_NO_FATAL_FAILURE(exposeCdnaDropoutMask(spec, q, v));
    }
    // NaN where the spec asks: one query position or key, or every slot's keys past its length.
    ASSERT_NO_FATAL_FAILURE(writeCdnaNans(spec, kvStrides, vStrides, q, k, v));
    std::vector<T> o(oCount, T(0.0F));
    // Freed on every exit, including a failed ASSERT part-way through a kernel.
    std::vector<void*> allocations;
    struct FreeAll
    {
        std::vector<void*>& pointers;
        FreeAll(const FreeAll&) = delete;
        FreeAll& operator=(const FreeAll&) = delete;
        FreeAll(FreeAll&&) = delete;
        FreeAll& operator=(FreeAll&&) = delete;
        ~FreeAll()
        {
            for(auto* pointer : pointers)
            {
                static_cast<void>(hipFree(pointer));
            }
        }
    } const freeAll{allocations};

    void* qDevice = nullptr;
    void* kDevice = nullptr;
    void* vDevice = nullptr;
    void* oDevice = nullptr;
    ASSERT_EQ(hipSuccess, hipMalloc(&qDevice, qCount * sizeof(T)));
    allocations.push_back(qDevice);
    ASSERT_EQ(hipSuccess, hipMalloc(&oDevice, oCount * sizeof(T)));
    allocations.push_back(oDevice);
    ASSERT_EQ(hipSuccess, hipMemcpy(qDevice, q.data(), qCount * sizeof(T), hipMemcpyHostToDevice));
    if(spec.packedQkv)
    {
        kDevice = static_cast<T*>(qDevice) + kStart;
        vDevice = static_cast<T*>(qDevice) + vStart;
    }
    else
    {
        ASSERT_EQ(hipSuccess, hipMalloc(&kDevice, kvCount * sizeof(T)));
        allocations.push_back(kDevice);
        ASSERT_EQ(hipSuccess, hipMalloc(&vDevice, vCount * sizeof(T)));
        allocations.push_back(vDevice);
        ASSERT_EQ(hipSuccess,
                  hipMemcpy(kDevice, k.data(), kvCount * sizeof(T), hipMemcpyHostToDevice));
        ASSERT_EQ(hipSuccess,
                  hipMemcpy(vDevice, v.data(), vCount * sizeof(T), hipMemcpyHostToDevice));
    }
    // The LSE output, [B, H, Sq] f32, when the graph asks for it.
    const bool withStats = spec.stats == SdpaStats::LSE;
    const auto statsCount = static_cast<size_t>(b * h * s);
    std::vector<float> stats(statsCount, 0.0F);
    void* statsDevice = nullptr;
    if(withStats)
    {
        ASSERT_EQ(hipSuccess, hipMalloc(&statsDevice, statsCount * sizeof(float)));
        allocations.push_back(statsDevice);
    }

    std::vector<hipdnnPluginDeviceBuffer_t> buffers{{FLYDSL_SDPA_RDNA_Q_UID, qDevice},
                                                    {FLYDSL_SDPA_RDNA_K_UID, kDevice},
                                                    {FLYDSL_SDPA_RDNA_V_UID, vDevice},
                                                    {FLYDSL_SDPA_RDNA_O_UID, oDevice}};
    if(withStats)
    {
        buffers.push_back({FLYDSL_SDPA_RDNA_STATS_UID, statsDevice});
    }
    // Packed (THD; vendored-kernel modifications 34 and 47): stageCdnaPacked. O and the LSE
    // come back the same way and are unpacked into the dense ones (unpackCdnaPackedOutputs), so
    // the oracle below is unchanged.
    const bool packed = spec.packed();
    CdnaPackedOutputs packedOutputs;
    if(packed)
    {
        ASSERT_NO_FATAL_FAILURE(stageCdnaPacked<T>(
            spec, q, k, v, {qStrides, kvStrides, vStrides}, allocations, buffers, packedOutputs));
    }
    // The bias, in the query's dtype, right-aligned to [B, H, Sq, Skv] as the graph states it.
    const auto biasLayout = sdpaBiasLayout(spec);
    const auto& biasDims = biasLayout.first;
    const auto& biasStrideList = biasLayout.second;
    size_t biasCount = 1;
    for(size_t axis = 0; axis < biasDims.size(); ++axis)
    {
        biasCount += static_cast<size_t>((biasDims[axis] - 1) * biasStrideList[axis]);
    }
    // The bias element offset for (batch, head, query, key): broadcast axes are absent or of
    // extent 1, and right-alignment maps the trailing axes.
    const auto biasOffset = [&](int64_t bi, int64_t hi, int64_t si, int64_t j) {
        const std::array<int64_t, 4> index{bi, hi, si, j};
        int64_t offset = 0;
        const auto rank = static_cast<int64_t>(biasDims.size());
        for(int64_t axis = 0; axis < rank; ++axis)
        {
            const auto full = static_cast<size_t>(4 - rank + axis);
            const auto declared = static_cast<size_t>(axis);
            if(biasDims[declared] > 1)
            {
                offset += index[full] * biasStrideList[declared];
            }
        }
        return static_cast<size_t>(offset);
    };
    // The bias in the query's dtype, or f32 (read by the strided bias objects, vendored-kernel
    // modification 31); held as f32 here either way, each value exact in its dtype.
    const bool biasF32 = spec.biasDataType == DataType::FLOAT;
    std::vector<float> biasValues;
    if(spec.withBias)
    {
        for(const auto value : fillValues<T>(biasCount, 4U))
        {
            biasValues.push_back(static_cast<float>(value));
        }
    }
    const float biasLowest = biasF32 ? std::numeric_limits<float>::lowest()
                                     : static_cast<float>(std::numeric_limits<T>::lowest());
    writeCdnaBiasMasks(spec, {b, h, s, skv}, biasLowest, biasOffset, biasValues);
    if(spec.withBias && (spec.biasNanRows || spec.biasNanPastKeys))
    {
        writeCdnaBiasNans(spec, biasDims, {b, h, s, skv}, biasOffset, biasValues);
    }
    void* biasDevice = nullptr;
    if(spec.withBias)
    {
        if(biasF32)
        {
            ASSERT_EQ(hipSuccess, hipMalloc(&biasDevice, biasCount * sizeof(float)));
            allocations.push_back(biasDevice);
            ASSERT_EQ(hipSuccess,
                      hipMemcpy(biasDevice,
                                biasValues.data(),
                                biasCount * sizeof(float),
                                hipMemcpyHostToDevice));
        }
        else
        {
            std::vector<T> narrowed;
            narrowed.reserve(biasCount);
            for(const auto value : biasValues)
            {
                narrowed.push_back(T(value));
            }
            ASSERT_EQ(hipSuccess, hipMalloc(&biasDevice, biasCount * sizeof(T)));
            allocations.push_back(biasDevice);
            ASSERT_EQ(
                hipSuccess,
                hipMemcpy(
                    biasDevice, narrowed.data(), biasCount * sizeof(T), hipMemcpyHostToDevice));
        }
        buffers.push_back({FLYDSL_SDPA_RDNA_BIAS_UID, biasDevice});
    }
    const auto biasAt = [&](int64_t bi, int64_t hi, int64_t si, int64_t j) {
        return static_cast<double>(biasValues[biasOffset(bi, hi, si, j)]);
    };
    // The attention sink: one FLOAT logit per query head (vendored-kernel modification 36),
    // with low bits no 16-bit dtype holds, so a sink read as 16-bit is caught; or every one the
    // spec's value.
    // A spec whose sinkDataType is the query's binds a 16-bit sink instead (modification 41).
    const auto sinkLogits = sinkOverride.empty() ? cdnaSinkLogits<T>(spec) : sinkOverride;
    void* sinkDevice = nullptr;
    ASSERT_NO_FATAL_FAILURE(uploadCdnaSink<T>(spec, sinkLogits, allocations, sinkDevice));
    if(spec.withSink)
    {
        buffers.push_back({FLYDSL_SDPA_RDNA_SINK_UID, sinkDevice});
    }
    // A runtime scale arrives with the buffers, as a host scalar.
    float runtimeScale = spec.scale;
    if(spec.scaleKind == SdpaScale::RUNTIME_TENSOR)
    {
        buffers.push_back({FLYDSL_SDPA_RDNA_SCALE_UID, &runtimeScale});
    }
    // The per-batch query and key lengths of a padded graph, INT32 [B, 1, 1, 1] on the device,
    // or cumulative [B + 1, 1, 1, 1] when the graph binds cu_seq_len_q / cu_seq_len_kv.
    const auto lengthBinding = flydsl_sdpa_cdna::flydslSdpaCdnaBinding(bound);
    const auto toCumulative = [](const std::vector<int32_t>& lengths) {
        std::vector<int32_t> cu(lengths.size() + 1, 0);
        for(size_t i = 0; i < lengths.size(); ++i)
        {
            cu[i + 1] = cu[i] + lengths[i];
        }
        return cu;
    };
    const std::vector<int32_t> cuSeqLensQ
        = lengthBinding.queryCumulative ? toCumulative(spec.seqLensQ) : std::vector<int32_t>{};
    const std::vector<int32_t> cuSeqLensKv
        = lengthBinding.keyCumulative ? toCumulative(spec.seqLensKv) : std::vector<int32_t>{};
    void* seqLensQDevice = nullptr;
    void* seqLensKvDevice = nullptr;
    for(const auto& [values, device, uid] :
        {std::tuple{lengthBinding.queryCumulative ? &cuSeqLensQ : &spec.seqLensQ,
                    &seqLensQDevice,
                    lengthBinding.queryCumulative ? lengthBinding.seqLenQ
                                                  : FLYDSL_SDPA_RDNA_SEQ_LEN_Q_UID},
         std::tuple{lengthBinding.keyCumulative ? &cuSeqLensKv : &spec.seqLensKv,
                    &seqLensKvDevice,
                    lengthBinding.keyCumulative ? lengthBinding.seqLenKv
                                                : FLYDSL_SDPA_RDNA_SEQ_LEN_KV_UID}})
    {
        if(values->empty() || (spec.omitSeqLenQ && uid == FLYDSL_SDPA_RDNA_SEQ_LEN_Q_UID))
        {
            continue;
        }
        ASSERT_EQ(hipSuccess, hipMalloc(device, values->size() * sizeof(int32_t)));
        allocations.push_back(*device);
        ASSERT_EQ(
            hipSuccess,
            hipMemcpy(
                *device, values->data(), values->size() * sizeof(int32_t), hipMemcpyHostToDevice));
        buffers.push_back({uid, *device});
    }
    // The Philox seed and offset: INT64 device values, or host values given at execute.
    auto hostSeed64 = static_cast<int64_t>(spec.dropoutSeed);
    auto hostOffset64 = static_cast<int64_t>(spec.dropoutOffset);
    auto hostSeed32 = static_cast<int32_t>(spec.dropoutSeed);
    auto hostOffset32 = static_cast<int32_t>(spec.dropoutOffset);
    void* seedDevice = nullptr;
    void* offsetDevice = nullptr;
    for(const auto& [present, uid, device, dataType, host64, host32] :
        {std::tuple{spec.withDropoutSeed,
                    FLYDSL_SDPA_RDNA_DROPOUT_SEED_UID,
                    &seedDevice,
                    spec.dropoutSeedDataType.value_or(DataType::INT64),
                    &hostSeed64,
                    &hostSeed32},
         std::tuple{spec.withDropoutOffset,
                    FLYDSL_SDPA_RDNA_DROPOUT_OFFSET_UID,
                    &offsetDevice,
                    spec.dropoutOffsetDataType.value_or(DataType::INT64),
                    &hostOffset64,
                    &hostOffset32}})
    {
        if(!present)
        {
            continue;
        }
        if(spec.passByValueTensors.count(uid) != 0)
        {
            buffers.push_back({uid,
                               dataType == DataType::INT32 ? static_cast<void*>(host32)
                                                           : static_cast<void*>(host64)});
            continue;
        }
        ASSERT_EQ(hipSuccess, hipMalloc(device, sizeof(int64_t)));
        allocations.push_back(*device);
        ASSERT_EQ(hipSuccess, hipMemcpy(*device, host64, sizeof(int64_t), hipMemcpyHostToDevice));
        buffers.push_back({uid, *device});
    }
    // The RNG dump, FLOAT [B, Hq, Sq, Skv] packed: a fresh NaN-filled buffer per kernel, below.
    const RngDumpExtents dumpExtents{b, h, s, skv};
    if(spec.withRngDump)
    {
        ASSERT_FALSE(spec.withSink || spec.packedQkv);
        buffers.push_back({FLYDSL_SDPA_RDNA_RNG_DUMP_UID, nullptr});
    }

    // Element (batch, head, token, d) of a buffer laid out by logical (B, H, S, D) strides.
    const auto at = [](const std::vector<T>& t,
                       const std::vector<int64_t>& strides,
                       int64_t start,
                       int64_t bi,
                       int64_t hi,
                       int64_t si,
                       int64_t di) {
        const int64_t index
            = start + bi * strides[0] + hi * strides[1] + si * strides[2] + di * strides[3];
        return static_cast<double>(static_cast<float>(t[static_cast<size_t>(index)]));
    };
    const double scale
        = spec.scaleKind == SdpaScale::ABSENT ? 1.0 : static_cast<double>(spec.scale);
    const int64_t group = h / hk;
    // Under padding each batch has its own lengths (TEST-LOCAL ORACLE for padding, as hipDNN's
    // references define it): each clamped to [0, S], as the GPU reference clamps them; rows
    // past a batch's query length are padding, O = 0 and LSE = -inf; keys past its key length
    // are never read; and a bottom-right diagonal sits at its own Skv_b - Sq_b. Lengths given
    // without padding_mask are padding too (the references' SEM-008).
    const bool padded = !spec.seqLensQ.empty() && !spec.seqLensKv.empty();
    const auto clampedLength
        = [](int32_t value, int64_t full) { return std::clamp<int64_t>(value, 0, full); };
    // Packed (TEST-LOCAL ORACLE until hipDNN's ragged reference runs here), sequence bi is the
    // same problem at its own token counts; its rows past them do not exist, so go unchecked.
    // With per-batch lengths too, a sequence's length is clamped to its slot, and the
    // slot's rows past it are padded rows.
    const auto slotQ = [&](int64_t bi) {
        return packed ? static_cast<int64_t>(spec.packedSeqLensQ[static_cast<size_t>(bi)]) : s;
    };
    const auto slotKv = [&](int64_t bi) {
        return packed ? static_cast<int64_t>(spec.packedSeqLensKv[static_cast<size_t>(bi)]) : skv;
    };
    const auto lengthQ = [&](int64_t bi) {
        return padded ? clampedLength(spec.seqLensQ[static_cast<size_t>(bi)], slotQ(bi))
                      : slotQ(bi);
    };
    const auto lengthKv = [&](int64_t bi) {
        return padded ? clampedLength(spec.seqLensKv[static_cast<size_t>(bi)], slotKv(bi))
                      : slotKv(bi);
    };
    // Packed slots with every length inside its slot: hipDNN's CPU reference checks it too
    // (below).
    const bool densifiable = cdnaDensifiable(spec);
    // The reference's rule: query row i sees key j <= i + align + right, align 0 top-left
    // and Skv - Sq bottom-right (per batch under padding).
    const auto alignOf
        = [&](int64_t bi) { return alignBottomRight ? lengthKv(bi) - lengthQ(bi) : 0; };
    // Dropout (TEST-LOCAL ORACLE, FlydslSdpaPhiloxOracle.hpp, until hipDNN's reference serves
    // it): a key's probability is kept with its Philox bit and scaled by 1 / (1 - p) in O; the
    // softmax's normaliser and the LSE stay undropped. The mask's coordinates are the graph's
    // (padded) extents, so a padded batch draws the dense one's mask.
    const float dropoutP = spec.dropoutProbability.value_or(0.0F);
    const bool drops = dropoutP > 0.0F;
    const auto dropThreshold = flydsl_sdpa::dropoutThreshold(dropoutP);
    const double dropScale = drops ? static_cast<double>(flydsl_sdpa::dropoutScale(dropoutP)) : 1.0;
    const auto keeps = [&](int64_t bi, int64_t hi, int64_t si, int64_t j) {
        return !drops
               || philox_oracle::keeps(spec.dropoutSeed,
                                       spec.dropoutOffset,
                                       philox_oracle::MaskCoordinates{bi, hi, si, j, h, s, skv},
                                       dropThreshold);
    };
    // And with a left bound L, no key j <= i + align - L (a sliding window of L keys up to and
    // including the diagonal, cuDNN's convention).
    std::optional<int64_t> left = spec.leftBound;
    if(spec.mask == SdpaMask::SLIDING_WINDOW && !left.has_value())
    {
        left = 64;
    }
    // The reference, once: each row's kind and LSE, and O. A row is NaN (NaN in a score it
    // sees), keyless (no key reaches it), ordinary, padded (past its batch's query length:
    // O = 0 and LSE = -inf exactly) or absent (past a packed sequence's tokens: unchecked).
    enum class Row : uint8_t
    {
        ORDINARY,
        NAN_ROW,
        KEYLESS,
        PADDED,
        ABSENT,
    };
    const auto rowCount = static_cast<size_t>(b * h * s);
    std::vector<Row> rowKind(rowCount, Row::ORDINARY);
    std::vector<double> expectedLse(rowCount, 0.0);
    std::vector<double> expectedO(rowCount * static_cast<size_t>(dv), 0.0);
    std::vector<double> scores(static_cast<size_t>(skv));
    for(int64_t bi = 0; bi < b; ++bi)
    {
        const int64_t align = alignOf(bi);
        const int64_t offset = align + spec.rightBound.value_or(0);
        const int64_t keys = lengthKv(bi);
        for(int64_t hi = 0; hi < h; ++hi)
        {
            for(int64_t si = 0; si < s; ++si)
            {
                if(si >= slotQ(bi))
                {
                    rowKind[static_cast<size_t>((bi * h + hi) * s + si)] = Row::ABSENT;
                    continue;
                }
                if(si >= lengthQ(bi))
                {
                    // A padded row: O = 0 and LSE = -inf, exactly, on a sink object too (it is
                    // padding, not a row no key reached).
                    rowKind[static_cast<size_t>((bi * h + hi) * s + si)] = Row::PADDED;
                    continue;
                }
                // Negative for a row no key reaches: O is 0 and the LSE -inf.
                const int64_t lastKey = causal ? std::min(si + offset, keys - 1) : keys - 1;
                const int64_t firstKey
                    = left.has_value() ? std::max<int64_t>(0, si + align - *left + 1) : 0;
                double maxScore = -std::numeric_limits<double>::infinity();
                // A NaN score (NaN in Q, or in K at a visible key) makes the row's O and LSE
                // NaN, as PyTorch's softmax does.
                bool nanRow = false;
                for(int64_t j = firstKey; j <= lastKey; ++j)
                {
                    double dot = 0.0;
                    for(int64_t e = 0; e < d; ++e)
                    {
                        dot += at(q, qStrides, 0, bi, hi, si, e)
                               * at(k, kvStrides, kStart, bi, hi / group, j, e);
                    }
                    scores[static_cast<size_t>(j)]
                        = dot * scale + (spec.withBias ? biasAt(bi, hi, si, j) : 0.0);
                    nanRow = nanRow || std::isnan(scores[static_cast<size_t>(j)]);
                    maxScore = std::max(maxScore, scores[static_cast<size_t>(j)]);
                }
                // A row whose every key the bias masks with -inf reaches no key either, as
                // CpuFpReferenceSdpa defines it.
                const bool keyless = !nanRow
                                     && (lastKey < firstKey
                                         || !(maxScore > -std::numeric_limits<double>::infinity()));
                // The sink's logit joins the denominator of a row that reaches keys, and its
                // max, so a row at a bias's lowest value beside a finite sink does not
                // overflow; a row that reaches none has O = 0 and LSE = the sink.
                const double sinkLogit
                    = spec.withSink ? static_cast<double>(sinkLogits[static_cast<size_t>(hi)])
                                    : -std::numeric_limits<double>::infinity();
                if(spec.withSink && !keyless && !nanRow)
                {
                    maxScore = std::max(maxScore, sinkLogit);
                }
                double sum = 0.0;
                for(int64_t j = firstKey; j <= lastKey; ++j)
                {
                    scores[static_cast<size_t>(j)]
                        = keyless ? 0.0 : std::exp(scores[static_cast<size_t>(j)] - maxScore);
                    sum += scores[static_cast<size_t>(j)];
                }
                if(spec.withSink && !keyless)
                {
                    sum += std::exp(sinkLogit - maxScore);
                }
                const auto row = static_cast<size_t>((bi * h + hi) * s + si);
                if(nanRow)
                {
                    rowKind[row] = Row::NAN_ROW;
                }
                else if(keyless)
                {
                    rowKind[row] = Row::KEYLESS;
                }
                // Natural log of the row's sum of exp(scaled score). A row no key reaches has
                // LSE -inf, or the sink's logit when it has a finite one.
                expectedLse[row] = maxScore + std::log(sum);
                if(keyless)
                {
                    expectedLse[row] = spec.withSink && std::isfinite(sinkLogit)
                                           ? sinkLogit
                                           : -std::numeric_limits<double>::infinity();
                }
                for(int64_t e = 0; e < dv && !keyless && !nanRow; ++e)
                {
                    double expected = 0.0;
                    for(int64_t j = firstKey; j <= lastKey; ++j)
                    {
                        if(keeps(bi, hi, si, j))
                        {
                            expected += scores[static_cast<size_t>(j)]
                                        * at(v, vStrides, vStart, bi, hi / (h / hv), j, e);
                        }
                    }
                    expectedO[row * static_cast<size_t>(dv) + static_cast<size_t>(e)]
                        = expected * dropScale / sum;
                }
            }
        }
    }

    for(const auto& kernel : kernels)
    {
        SCOPED_TRACE(kernel.name);
        const auto& handler = dispatchHandler(cdnaEngineFor(kernel));
        const auto prepared = handler.prepare(context, bound, kernel);
        ASSERT_NE(prepared, nullptr);
        // All-ones bytes are NaN in bf16 and f16 (and f32): an element the kernel never
        // writes fails rather than reading as a zero, or as the previous kernel's answer.
        ASSERT_EQ(hipSuccess, hipMemset(oDevice, 0xFF, oCount * sizeof(T)));
        if(withStats)
        {
            ASSERT_EQ(hipSuccess, hipMemset(statsDevice, 0xFF, statsCount * sizeof(float)));
        }
        if(packed)
        {
            ASSERT_EQ(hipSuccess,
                      hipMemset(packedOutputs.oDevice, 0xFF, packedOutputs.oCount * sizeof(T)));
            ASSERT_EQ(hipSuccess,
                      hipMemset(packedOutputs.statsDevice,
                                0xFF,
                                packedOutputs.statsCount * sizeof(float)));
        }
        DeviceRngDump rngDump(dumpExtents, spec.withRngDump);
        for(auto& buffer : buffers)
        {
            if(buffer.uid == FLYDSL_SDPA_RDNA_RNG_DUMP_UID)
            {
                buffer.ptr = rngDump.device();
            }
        }
        // A split object launched with more than one split writes its partials here: exactly the
        // size the engine reports, so a launch that writes past it fails the case.
        const auto workspaceBytes = handler.workspaceBytes(context, bound, kernel);
        const GuardedWorkspace workspace(workspaceBytes);
        // A bias object run for a graph without a bias reads the zero bias the launch writes
        // at the workspace's end, past what it writes itself: the canary there must be gone.
        const bool readsZeroBias = cdnaReadsZeroBias(spec, kernel);
        if(launches > 1 && !readsZeroBias)
        {
            workspace.fill(repeatLaunchFill(0));
        }
        workspace.poisonForTheZeroBias(readsZeroBias);
        const Handle handle;
        ASSERT_NO_FATAL_FAILURE(
            poisonWorkspaceWithNan(spec, readsZeroBias, workspace, workspaceBytes, handle));
        handler.launch(handle,
                       *prepared,
                       buffers.data(),
                       static_cast<uint32_t>(buffers.size()),
                       workspace.get());
        ASSERT_EQ(hipSuccess, hipDeviceSynchronize());
        EXPECT_EQ(workspace.overwrittenGuardBytes(), 0U)
            << "the launch wrote past the " << workspaceBytes << "-byte workspace it reported";
        workspace.expectTheZeroBiasAtTheEnd(
            readsZeroBias,
            hip_kernel_provider::kernel_ingestor_engine::flydsl_sdpa::zeroBiasBytes(skv,
                                                                                    sizeof(T)));
        ASSERT_EQ(hipSuccess,
                  hipMemcpy(o.data(), oDevice, oCount * sizeof(T), hipMemcpyDeviceToHost));
        if(withStats)
        {
            ASSERT_EQ(
                hipSuccess,
                hipMemcpy(
                    stats.data(), statsDevice, statsCount * sizeof(float), hipMemcpyDeviceToHost));
        }
        // Packed: O and the LSE unpacked into the dense tensors, and the guard rows checked.
        if(packed)
        {
            ASSERT_NO_FATAL_FAILURE(
                unpackCdnaPackedOutputs<T>(spec, packedOutputs, oStrides, withStats, o, stats));
        }
        // Each further launch, on outputs and a workspace holding other bytes, gives the first
        // launch's O and LSE bit for bit: no object adds in an order the hardware picks (each
        // split's partial has its own slot, and the merge reads them in split order), so a
        // difference is a race or a read of memory the launch did not write.
        for(int launch = 1; launch < launches; ++launch)
        {
            // The buffers the launch writes: packed, each sequence's own rows, while every token
            // no sequence owns keeps the first launch's NaN (unpackCdnaPackedOutputs checks it),
            // and the dense ones keep the first launch's fill, which no launch writes.
            const auto fill = repeatLaunchFill(launch);
            if(packed)
            {
                ASSERT_NO_FATAL_FAILURE(refillCdnaPackedRows<T>(spec, packedOutputs, fill));
            }
            else
            {
                ASSERT_EQ(hipSuccess, hipMemset(oDevice, fill, oCount * sizeof(T)));
                if(withStats)
                {
                    ASSERT_EQ(hipSuccess, hipMemset(statsDevice, fill, statsCount * sizeof(float)));
                }
            }
            if(!readsZeroBias)
            {
                workspace.fill(fill);
            }
            handler.launch(handle,
                           *prepared,
                           buffers.data(),
                           static_cast<uint32_t>(buffers.size()),
                           workspace.get());
            ASSERT_EQ(hipSuccess, hipDeviceSynchronize());
            std::vector<T> oAgain(oCount);
            std::vector<float> statsAgain(statsCount);
            ASSERT_EQ(hipSuccess,
                      hipMemcpy(oAgain.data(), oDevice, oCount * sizeof(T), hipMemcpyDeviceToHost));
            if(withStats)
            {
                ASSERT_EQ(hipSuccess,
                          hipMemcpy(statsAgain.data(),
                                    statsDevice,
                                    statsCount * sizeof(float),
                                    hipMemcpyDeviceToHost));
            }
            if(packed)
            {
                ASSERT_NO_FATAL_FAILURE(unpackCdnaPackedOutputs<T>(
                    spec, packedOutputs, oStrides, withStats, oAgain, statsAgain));
            }
            const auto oDifference = bitwiseDifference(o, oAgain);
            const auto lseDifference
                = withStats ? bitwiseDifference(stats, statsAgain) : BitwiseDifference{};
            // The first differing O element's (b, h, s, d), from O's strides.
            std::array<int64_t, 4> at4{};
            auto remainder = static_cast<int64_t>(oDifference.first);
            std::array<size_t, 4> axes{0, 1, 2, 3};
            std::sort(axes.begin(), axes.end(), [&oStrides](size_t x, size_t y) {
                return oStrides[x] > oStrides[y];
            });
            for(const auto axis : axes)
            {
                at4[axis] = remainder / oStrides[axis];
                remainder %= oStrides[axis];
            }
            const auto expectedAt = expectedO[static_cast<size_t>(
                ((at4[0] * h + at4[1]) * s + at4[2]) * dv + at4[3])];
            EXPECT_EQ(oDifference.count + lseDifference.count, 0U)
                << "launch " << launch << " of the same inputs differs from the first in "
                << oDifference.count << " O element(s), first at b=" << at4[0] << " h=" << at4[1]
                << " s=" << at4[2] << " d=" << at4[3] << " ("
                << static_cast<float>(o[oDifference.first]) << " then "
                << static_cast<float>(oAgain[oDifference.first]) << ", reference " << expectedAt
                << "), and in " << lseDifference.count << " LSE element(s)";
        }
        // The RNG dump: the oracle's mask bit for bit at every element, padded rows and keys
        // past a batch's length included, with hipDNN's keep-rate check; and O as hipDNN's CPU
        // reference computes it with the dump as its explicit mask.
        // Packed, each sequence's own lengths: the graph is the dense padded one (hipDNN's
        // executors run it so) and its dump the dense graph's.
        if(spec.withRngDump)
        {
            const int64_t sequences = padded || packed ? b : 0;
            expectCdnaRngDump(
                RngDumpReferenceProblem{dumpExtents,
                                        hk,
                                        d,
                                        dv,
                                        static_cast<float>(scale),
                                        dropoutP,
                                        left.value_or(-1),
                                        causal ? spec.rightBound.value_or(0) : -1,
                                        !alignBottomRight,
                                        sequenceLengths(sequences, lengthQ),
                                        sequenceLengths(sequences, lengthKv),
                                        hv},
                rngDump.readBack(),
                spec,
                CdnaHostOperands<T>{
                    q, k, v, o, qStrides, kvStrides, vStrides, oStrides, kStart, vStart},
                biasAt,
                absoluteTolerance);
        }
        double worst = 0.0;
        int64_t nonFinite = 0;
        int64_t firstNonFiniteRow = std::numeric_limits<int64_t>::max();
        int64_t lastNonFiniteRow = -1;
        std::string where;
        double worstLse = 0.0;
        std::string whereLse;
        int64_t paddedRowMisses = 0;
        std::string wherePadded;
        SdpaMeanBias meanBias;
        for(int64_t bi = 0; bi < b; ++bi)
        {
            for(int64_t hi = 0; hi < h; ++hi)
            {
                for(int64_t si = 0; si < s; ++si)
                {
                    const auto row = static_cast<size_t>((bi * h + hi) * s + si);
                    if(rowKind[row] == Row::ABSENT)
                    {
                        continue;
                    }
                    if(rowKind[row] == Row::PADDED)
                    {
                        if(!cdnaPaddedRowIsExact<T>(
                               spec, o, oStrides, stats, withStats, {bi, hi, si}))
                        {
                            ++paddedRowMisses;
                            wherePadded = "b=" + std::to_string(bi) + " h=" + std::to_string(hi)
                                          + " s=" + std::to_string(si);
                        }
                        continue;
                    }
                    if(withStats)
                    {
                        // [B, H, Sq] packed, or [B, Sq, H] when the graph lays it out so.
                        const auto statsIndex = spec.statsSequenceMajor ? (bi * s + si) * h + hi
                                                                        : (bi * h + hi) * s + si;
                        const auto lse
                            = static_cast<double>(stats[static_cast<size_t>(statsIndex)]);
                        double lseError = std::abs(lse - expectedLse[row]);
                        if(rowKind[row] == Row::NAN_ROW)
                        {
                            lseError = std::isnan(lse) ? 0.0 : 1e30;
                        }
                        else if(rowKind[row] == Row::KEYLESS && std::isinf(expectedLse[row]))
                        {
                            // No sink, or a sink of -inf: the LSE is exactly -inf.
                            lseError = std::isinf(lse) && lse < 0.0 ? 0.0 : 1e30;
                        }
                        else if(rowKind[row] == Row::KEYLESS && spec.withSink
                                && static_cast<float>(lse) != static_cast<float>(expectedLse[row]))
                        {
                            // The sink itself, exactly (a FLOAT sink's bits, so one read as
                            // 16-bit is a full miss; a 16-bit sink widened).
                            lseError = 1e30;
                        }
                        if(!(lseError <= LSE_TOLERANCE))
                        {
                            worstLse = std::max(worstLse, std::isnan(lseError) ? 1e30 : lseError);
                            whereLse = "b=" + std::to_string(bi) + " h=" + std::to_string(hi)
                                       + " s=" + std::to_string(si);
                        }
                    }
                    for(int64_t e = 0; e < dv; ++e)
                    {
                        const double expected
                            = expectedO[row * static_cast<size_t>(dv) + static_cast<size_t>(e)];
                        // NaN or inf (an unwritten element reads as NaN) is a full miss, but
                        // in a NaN row, where anything but NaN is.
                        const double actual = at(o, oStrides, 0, bi, hi, si, e);
                        double error = std::isfinite(actual) ? std::abs(actual - expected)
                                                             : std::numeric_limits<double>::max();
                        if(rowKind[row] == Row::NAN_ROW)
                        {
                            error = std::isnan(actual) ? 0.0 : std::numeric_limits<double>::max();
                        }
                        else if(spec.exposeDropoutMask && (actual != 0.0) != (expected != 0.0))
                        {
                            // The mask read off O: a key kept or dropped against the oracle's
                            // bit is a full miss, however small the probability.
                            error = std::numeric_limits<double>::max();
                        }
                        else if(!std::isfinite(actual))
                        {
                            ++nonFinite;
                            firstNonFiniteRow = std::min(firstNonFiniteRow, si);
                            lastNonFiniteRow = std::max(lastNonFiniteRow, si);
                        }
                        else if(rowKind[row] == Row::ORDINARY)
                        {
                            meanBias.add(actual, expected);
                        }
                        if(error > worst)
                        {
                            worst = error;
                            where = "b=" + std::to_string(bi) + " h=" + std::to_string(hi)
                                    + " s=" + std::to_string(si) + " d=" + std::to_string(e)
                                    + ": got " + std::to_string(actual) + ", expected "
                                    + std::to_string(expected);
                        }
                    }
                }
            }
        }
        EXPECT_LE(worst, absoluteTolerance)
            << "worst error at " << where << "; " << nonFinite << " non-finite element(s)"
            << (nonFinite > 0 ? " in query rows " + std::to_string(firstNonFiniteRow) + "-"
                                    + std::to_string(lastNonFiniteRow)
                              : std::string())
            << "; split workspace " << workspaceBytes << " bytes";
        EXPECT_EQ(worstLse, 0.0) << "an LSE outside tolerance, worst at " << whereLse;
        EXPECT_EQ(paddedRowMisses, 0)
            << "padded rows not O = 0 and LSE = -inf, last at " << wherePadded;
        EXPECT_EQ(meanBias.failure(spec.meanBiasBound), "");

        // A sink, against hipDNN's CPU reference as well (FLOAT [1, Hq, 1, 1], SEM-022): with
        // the bias, the band and padding the graph has; a bias under padding (vendored-kernel
        // modification 37), sink or not; and a scale that needs scaled scores. And packed slots
        // with every length inside its slot (PyTorch's seqused_k), which hipDNN's executors
        // run as the dense padded graph (RaggedSdpaDensify.hpp: the slots unpacked, the lengths
        // the graph's own, a length past its slot an error): the reference then sees the dense
        // values this harness packed from, slot tails included. Not other packed graphs,
        // dropped or NaN: their forms are checked above.
        if((spec.withSink || (padded && spec.withBias) || sdpaSpecNeedsScaledScores(spec)
            || densifiable || spec.crossCheckWithCpuReference)
           && (!packed || densifiable) && !drops && !spec.queryNanPosition && !spec.keyNanPosition
           && !spec.biasNanRows)
        {
            SdpaCpuReferenceProblem reference{b,
                                              h,
                                              hk,
                                              hv,
                                              s,
                                              skv,
                                              d,
                                              dv,
                                              static_cast<float>(scale),
                                              left.value_or(-1),
                                              causal ? spec.rightBound.value_or(0) : -1,
                                              !alignBottomRight,
                                              {},
                                              {},
                                              sinkLogits,
                                              spec.withBias,
                                              withStats};
            reference.seqLensQ = sequenceLengths(padded ? b : 0, lengthQ);
            reference.seqLensKv = sequenceLengths(padded ? b : 0, lengthKv);
            // A packed graph's rows past a slot are no outputs (the dense rewrite packs back
            // only slot rows): they read as the reference's padded rows.
            const auto [oDense, statsDense] = cdnaAbsentRowsAsPadded(spec, oStrides, o, stats);
            expectCdnaSinkIsTheCpuReference(
                reference,
                CdnaHostOperands<T>{
                    q, k, v, oDense, qStrides, kvStrides, vStrides, oStrides, kStart, vStart},
                biasAt,
                statsDense,
                spec.statsSequenceMajor,
                absoluteTolerance,
                LSE_TOLERANCE);
        }
    }
}

/// One kernel: the per-object suite's entry point.
template <typename T>
void expectCandidateMatchesReference(const MatchContext& context,
                                     const BoundTokens& bound,
                                     const KernelDefinition& kernel,
                                     const SdpaGraphSpec& spec,
                                     double absoluteTolerance)
{
    expectCandidatesMatchReference<T>(context, bound, {kernel}, spec, absoluteTolerance);
}

/// Every staged candidate the matcher admits for @p spec must match the reference.
///
/// No candidate at all fails on a device this build ships @p family's op for (and skips
/// elsewhere): a mis-pointed descriptor root, a dropped object or a matcher that declines
/// every object would otherwise read as a device FlyDSL does not serve. A case aimed at
/// one engine names it as @p family, and on a device that engine ships for, one of its
/// objects must be among those run.
void expectCdnaGraphMatchesReference(flatbuffers::FlatBufferBuilder graph,
                                     const SdpaGraphSpec& spec,
                                     double absoluteTolerance,
                                     const PackSymbols& family = FLYDSL_SDPA_CDNA,
                                     int launches = 1,
                                     const std::vector<float>& sinkOverride = {})
{
    const GraphFixture fixture(std::move(graph), packedArchDeviceProperties());
    const auto bound = matchesGraph(FLYDSL_SDPA_CDNA, fixture.context());
    ASSERT_TRUE(bound.has_value());
    const auto candidates = stagedCdnaCandidates(fixture.context(), *bound);
    if(candidates.empty())
    {
        reportUnstaged(shippedOpFor(family),
                       "no CDNA object staged for this device ("
                           + packedArchDeviceProperties().gcnArchName + ") and shape");
        return;
    }
    if(&family != &FLYDSL_SDPA_CDNA && flydslShipsForThisDevice(shippedOpFor(family))
       && std::none_of(candidates.begin(), candidates.end(), [&family](const auto& kernel) {
              return &cdnaEngineFor(kernel) == &family;
          }))
    {
        ADD_FAILURE() << "this build ships " << shippedOpFor(family)
                      << " for this device, but none of its objects serves the shape";
    }
    if(spec.dataType == DataType::HALF)
    {
        // P is rounded to the input dtype before the second product: f16's 11-bit
        // mantissa allows about an eighth of bf16's budget.
        expectCandidatesMatchReference<hipdnn_data_sdk::types::half>(
            fixture.context(),
            *bound,
            candidates,
            spec,
            std::min(absoluteTolerance, 4e-3),
            launches,
            sinkOverride);
    }
    else if(spec.dataType == DataType::FLOAT)
    {
        // Exact f32 products and an f32 P (vendored-kernel modification 35): the error is
        // the accumulation's and exp2's, about 1e-6 on these values.
        expectCandidatesMatchReference<float>(fixture.context(),
                                              *bound,
                                              candidates,
                                              spec,
                                              std::min(absoluteTolerance, 1e-5),
                                              launches,
                                              sinkOverride);
    }
    else
    {
        expectCandidatesMatchReference<Bf16>(
            fixture.context(), *bound, candidates, spec, absoluteTolerance, launches, sinkOverride);
    }
}

void expectCdnaMatchesReference(const SdpaGraphSpec& spec,
                                double absoluteTolerance,
                                const PackSymbols& family = FLYDSL_SDPA_CDNA,
                                int launches = 1,
                                const std::vector<float>& sinkOverride = {})
{
    expectCdnaGraphMatchesReference(
        buildFlydslSdpaRdnaGraph(spec), spec, absoluteTolerance, family, launches, sinkOverride);
}

/// bf16 output rounding is ~2^-8 relative on values of magnitude <= 1.
constexpr double BF16_TOLERANCE = 2e-2;
/// Exact f32 (vendored-kernel modification 35): f32 products and accumulation, P in f32.
constexpr double F32_TOLERANCE = 1e-5;

/// The comprehensive (nightly) tier's CDNA dispatch cases: the rest of a sweep or of a case
/// whose standard version runs a few points of it at cdnaStandardSpec(), the large dual-wave
/// shapes (on every arch), and the dispatch cases whose features keep a smaller standard case
/// in TestGpuFlydslSdpaCdnaDispatch (the frontend lanes keep theirs; COVERAGE.md lists the
/// families). Instantiated once under the `Comprehensive` prefix (below), which
/// HIP_KERNEL_PROVIDER_test_categories.yaml excludes from the quick and standard tiers; the
/// parameter only carries that prefix.
class TestGpuFlydslSdpaCdnaComprehensiveTier : public ::testing::TestWithParam<int>
{
};

INSTANTIATE_TEST_SUITE_P(Comprehensive,
                         TestGpuFlydslSdpaCdnaComprehensiveTier,
                         ::testing::Values(0),
                         [](const ::testing::TestParamInfo<int>&) { return std::string("Sweep"); });

// The standard shape, where the dual-wave kernel ships (gfx950) one of its objects runs too.
TEST(TestGpuFlydslSdpaCdnaDispatch, NonCausalMatchesTheReference)
{
    expectCdnaMatchesReference(cdnaStandardSpec(), BF16_TOLERANCE, FLYDSL_SDPA_CDNA_DUALWAVE);
}

TEST(TestGpuFlydslSdpaCdnaDispatch, CausalMatchesTheReference)
{
    auto spec = cdnaStandardSpec();
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE, FLYDSL_SDPA_CDNA_DUALWAVE);
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, BatchedRaggedTailMatchesTheReference)
{
    auto spec = cdnaSpec();
    spec.batch = 2;
    spec.seqLenQ = 333;
    spec.seqLenKv = 333;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, NonCausalRaggedTailMatchesTheReference)
{
    // A key length that is not a multiple of the KV tile: only an object that masks the
    // last tile may run it.
    auto spec = cdnaSpec();
    spec.batch = 2;
    spec.seqLenQ = 333;
    spec.seqLenKv = 333;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaCdnaDispatch, AppliesAScaleValue)
{
    auto spec = cdnaStandardSpec();
    spec.scaleKind = SdpaScale::VALUE;
    spec.scale = 0.07F;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaCdnaDispatch, ReadsARuntimeScaleAtExecute)
{
    auto spec = cdnaStandardSpec();
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.scaleKind = SdpaScale::RUNTIME_TENSOR;
    spec.scale = 0.2F;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

// Zero and negative softmax scales on the CDNA objects (the bias objects, reading a zero bias;
// the plain ones keep raw scores), every candidate the matcher admits, against the harness's
// reference and hipDNN's CPU reference: at zero every kept key weighs the same (O the mean of
// V over them, the LSE the log of their count), a negative scale reverses the scores' order.
// One small shape per behavior: causal at zero, padding under a bottom-right mask at a key
// length off the vectorized objects' runs, and a sink, at -0.3. The sweep (both scales on
// every case, the dual-wave objects, a band, a bias, dropout, a decode shape, -2, a subnormal
// scale and a constant tensor) is Full/TestGpuFlydslSdpaCdnaFullTier.
TEST(TestGpuFlydslSdpaCdnaDispatch, ServesZeroAndNegativeScales)
{
    SdpaGraphSpec base;
    base.headDim = 64;
    base.heads = 2;
    base.kvHeads = 1;
    base.seqLenQ = 64;
    base.seqLenKv = 64;
    base.stats = SdpaStats::LSE;
    {
        SCOPED_TRACE("causal at scale 0");
        auto spec = base;
        spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
        spec.scale = 0.0F;
        expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    }
    {
        SCOPED_TRACE("padded, bottom-right, keys off the vector runs, at scale -0.3");
        auto spec = base;
        spec.batch = 2;
        spec.seqLenKv = 67;
        spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
        setPadding(spec, {64, 20}, {67, 33});
        spec.scale = -0.3F;
        expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    }
    {
        SCOPED_TRACE("a sink at scale -0.3");
        auto spec = base;
        spec.withSink = true;
        spec.scale = -0.3F;
        expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    }
}

TEST(TestGpuFlydslSdpaCdnaDispatch, ABiasObjectTakesANegativeRuntimeScale)
{
    // A runtime scale is read after the object is chosen: a bias object (the graph's own bias
    // here) scales first, so it takes a negative one; the plain ones refuse it
    // (RefusesANonPositiveRuntimeScaleAtLaunch).
    auto spec = cdnaSpec();
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    spec.withBias = true;
    spec.scaleKind = SdpaScale::RUNTIME_TENSOR;
    spec.scale = -0.3F;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

// AOTriton's test_large_bf16_nan_values: every Q, K and V element 133,120, so each raw score
// is head_dim * 133,120^2 (2.8e11 at head_dim 16) and every key weighs the same: O is V,
// 133,120 exactly. A plain object that exponentiates fma(s, c, -fl(c * m)) keeps the rounding
// error of c * m, about 2,000 there, in the max key's exponent: exp2 overflows and O is
// inf * 0 = NaN (vendored-kernel modification 44). At 132,096 c * m rounds the other way
// (head_dim 16: -1,713; 64: -6,853): a max rounded to nearest leaves every key's exponent that
// far below 0, exp2 underflows across the row, and O is 0 (or 0 * rcp(0) = NaN) and the LSE
// -inf (modification 46 rounds the max down on gfx950's decode objects too). Both values, every
// candidate of every CDNA engine: AOTriton's shape, head_dim 64 on several keys, the dual-wave
// kernel at both its head dims, causal and past its pipeline's first tiles, decode in one
// split and in several, unmasked and causal, and f32 (no LSE: a natural-log LSE near 3.5e10
// holds no f32 digits below 2,048).
TEST(TestGpuFlydslSdpaCdnaDispatch, KeepsLargeBf16ScoresFinite)
{
    for(const float value : {133120.0F, 132096.0F})
    {
        SCOPED_TRACE("every element " + std::to_string(value));
        SdpaGraphSpec base;
        base.batch = 1;
        base.heads = 1;
        base.kvHeads = 1;
        base.seqLenQ = 1;
        base.seqLenKv = 1;
        base.headDim = 16;
        base.scale = 0.125F;
        base.inputValue = value;
        // O is exactly V's value; anything but a correct softmax misses it by orders of
        // magnitude.
        constexpr double TOLERANCE = 1.0;
        {
            SCOPED_TRACE("AOTriton's case: 1x1x1x16");
            expectCdnaMatchesReference(base, TOLERANCE);
        }
        {
            SCOPED_TRACE("head_dim 64, 77 queries and keys");
            auto spec = base;
            spec.headDim = 64;
            spec.seqLenQ = 77;
            spec.seqLenKv = 77;
            expectCdnaMatchesReference(spec, TOLERANCE);
        }
        for(const int64_t headDim : {int64_t{64}, int64_t{128}})
        {
            {
                SCOPED_TRACE("head_dim " + std::to_string(headDim)
                             + ", causal, the dual-wave kernel's tile");
                auto spec = base;
                spec.headDim = headDim;
                spec.heads = 2;
                spec.kvHeads = 2;
                spec.seqLenQ = 300;
                spec.seqLenKv = 300;
                spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
                expectCdnaMatchesReference(spec, TOLERANCE, FLYDSL_SDPA_CDNA_DUALWAVE);
            }
            {
                // The dual-wave kernel's software pipeline exponentiates a tile against a
                // stale max and rescales later; 512 keys take it past its first three tiles.
                SCOPED_TRACE("head_dim " + std::to_string(headDim)
                             + ", 256 queries over 512 keys, the dual-wave kernel's pipeline");
                auto spec = base;
                spec.headDim = headDim;
                spec.heads = 2;
                spec.kvHeads = 2;
                spec.seqLenQ = 256;
                spec.seqLenKv = 512;
                expectCdnaMatchesReference(spec, TOLERANCE, FLYDSL_SDPA_CDNA_DUALWAVE);
            }
        }
        for(const int64_t headDim : {int64_t{64}, int64_t{128}})
        {
            auto spec = base;
            spec.headDim = headDim;
            spec.heads = 8;
            spec.kvHeads = 2;
            {
                SCOPED_TRACE("decode, head_dim " + std::to_string(headDim)
                             + ": one query over 64 keys, one split");
                spec.seqLenKv = 64;
                expectCdnaMatchesReference(spec, TOLERANCE, FLYDSL_SDPA_CDNA_DECODE);
            }
            {
                SCOPED_TRACE("decode, head_dim " + std::to_string(headDim)
                             + ": one query over 2,100 keys, split");
                spec.seqLenKv = 2100;
                expectCdnaMatchesReference(spec, TOLERANCE, FLYDSL_SDPA_CDNA_DECODE);
            }
            {
                SCOPED_TRACE("decode, head_dim " + std::to_string(headDim)
                             + ": 4 queries over 2,100 keys, bottom-right causal, split");
                spec.seqLenQ = 4;
                spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
                expectCdnaMatchesReference(spec, TOLERANCE, FLYDSL_SDPA_CDNA_DECODE);
            }
        }
        {
            // 32 keys: 1/l is exact at a power of two, so f32's own budget holds O to V
            // exactly.
            SCOPED_TRACE("f32, head_dim 64");
            auto spec = base;
            spec.dataType = DataType::FLOAT;
            spec.headDim = 64;
            spec.seqLenQ = 32;
            spec.seqLenKv = 32;
            expectCdnaMatchesReference(spec, TOLERANCE);
        }
    }
}

// AOTriton's test_sm_scale_magnitude: B 1, H 4, BSHD, N(0, 1) inputs, scale 1.2, head_dim 64,
// 256 and 512, (289 x 289, no mask) and (289 x 400, top-left causal), held to its absolute bound
// on O against an f32-or-better reference: 0.03 in bf16, 0.01 in f16 (the harness's own f16
// budget, 4e-3, is tighter still). At scale 1.2 the softmax is sharp, its max key's probability
// 1: the fused exponent's rounding left that probability a hair below 1, the bf16 P pack
// truncated it to 1 - 2^-8, and O landed a whole bf16 step off (0.03125 at head_dim 512;
// vendored-kernel modification 44). Every candidate of every CDNA engine, the decode engine's
// among them. bf16 at head_dim 64 and 256 here; f16 at those, and head_dim 512 in both dtypes,
// in Comprehensive/TestGpuFlydslSdpaCdnaComprehensiveTier (the frontend lane's
// AotritonScale1Point2HeadDim512 cases run 512 in the standard tier on gfx9 and in the
// comprehensive tier elsewhere).
void expectHoldsAotritonsBoundAtScale1Point2(std::initializer_list<int64_t> headDims,
                                             std::initializer_list<DataType> dataTypes)
{
    SdpaGraphSpec base;
    base.batch = 1;
    base.heads = 4;
    base.kvHeads = 4;
    base.layout = SdpaLayout::BSHD;
    base.scale = 1.2F;
    base.normalInputs = true;
    for(const int64_t headDim : headDims)
    {
        for(const auto dataType : dataTypes)
        {
            for(const auto& [seqLenKv, mask] : {std::pair{int64_t{289}, SdpaMask::NONE},
                                                std::pair{int64_t{400}, SdpaMask::TOP_LEFT_CAUSAL}})
            {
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
                expectCdnaMatchesReference(
                    spec, dataType == DataType::HALF ? 0.01 : 0.03, FLYDSL_SDPA_CDNA_DECODE);
            }
        }
    }
}

TEST(TestGpuFlydslSdpaCdnaDispatch, HoldsAotritonsBoundAtScale1Point2)
{
    expectHoldsAotritonsBoundAtScale1Point2({64, 256}, {DataType::BFLOAT16});
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, HoldsAotritonsBoundAtScale1Point2)
{
    expectHoldsAotritonsBoundAtScale1Point2({64, 256}, {DataType::HALF});
    expectHoldsAotritonsBoundAtScale1Point2({512}, {DataType::BFLOAT16, DataType::HALF});
}

// AOTriton's test_common_mistakes[one_signed_values] (its lesson 16; AOTriton #259 and #266):
// Q, K and V drawn from U[0, 1), 143 queries over 579 keys at head_dim 128. P is never
// negative, so a P truncated to bf16 before the second product rounds every probability down,
// and over a V of nonzero mean O comes out about 2^-8.5 (2.8e-3) of its magnitude low; N(0, 1)
// values average that away. O's mean signed error is held to 2^-11 of its mean magnitude in
// bf16 and 2^-13 in f16; a correct rounding sits far below (vendored-kernel modification 46).
// Every candidate of every CDNA engine: no mask, causal, a bias, dropout, the dual-wave
// kernel's tile, and decode over several splits. bf16 with no mask runs pre-merge (a truncated
// P fails it, O 2.8e-3 low); the rest in the comprehensive tier.
SdpaGraphSpec oneSignedSpec(DataType dataType)
{
    SdpaGraphSpec spec;
    spec.batch = 1;
    spec.heads = 4;
    spec.kvHeads = 4;
    spec.headDim = 128;
    spec.seqLenQ = 143;
    spec.seqLenKv = 579;
    spec.uniformInputs = true;
    spec.dataType = dataType;
    spec.meanBiasBound = dataType == DataType::HALF ? 0x1p-13 : 0x1p-11;
    return spec;
}

TEST(TestGpuFlydslSdpaCdnaDispatch, KeepsOUnbiasedOverOneSignedValues)
{
    SCOPED_TRACE("bf16, 143x579, no mask");
    expectCdnaMatchesReference(oneSignedSpec(DataType::BFLOAT16), BF16_TOLERANCE);
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, KeepsOUnbiasedOverOneSignedValues)
{
    for(const auto dataType : {DataType::BFLOAT16, DataType::HALF})
    {
        const auto base = oneSignedSpec(dataType);
        const std::string dtype = dataType == DataType::HALF ? "f16" : "bf16";
        if(dataType == DataType::HALF) // bf16 with no mask: TestGpuFlydslSdpaCdnaDispatch
        {
            SCOPED_TRACE(dtype + ", 143x579, no mask");
            expectCdnaMatchesReference(base, BF16_TOLERANCE);
        }
        {
            SCOPED_TRACE(dtype + ", 143x579, top-left causal");
            auto spec = base;
            spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
            expectCdnaMatchesReference(spec, BF16_TOLERANCE);
        }
        {
            SCOPED_TRACE(dtype + ", 143x579, a bias");
            auto spec = base;
            spec.withBias = true;
            expectCdnaMatchesReference(spec, BF16_TOLERANCE);
        }
        {
            SCOPED_TRACE(dtype + ", 143x579, dropout 0.2");
            auto spec = base;
            setDropout(spec, 0.2F);
            expectCdnaMatchesReference(spec, BF16_TOLERANCE);
        }
        {
            SCOPED_TRACE(dtype + ", 300x300, top-left causal, the dual-wave kernel's tile");
            auto spec = base;
            spec.heads = 2;
            spec.kvHeads = 2;
            spec.seqLenQ = 300;
            spec.seqLenKv = 300;
            spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
            expectCdnaMatchesReference(spec, BF16_TOLERANCE, FLYDSL_SDPA_CDNA_DUALWAVE);
        }
        {
            SCOPED_TRACE(dtype + ", decode: one query over 2,100 keys, split");
            auto spec = base;
            spec.heads = 8;
            spec.kvHeads = 2;
            spec.seqLenQ = 1;
            spec.seqLenKv = 2100;
            expectCdnaMatchesReference(spec, BF16_TOLERANCE, FLYDSL_SDPA_CDNA_DECODE);
        }
    }
}

TEST(TestGpuFlydslSdpaCdnaDispatch, ServesMultiHeadAttention)
{
    auto spec = cdnaSpec();
    spec.heads = 8;
    spec.kvHeads = 8;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaCdnaDispatch, ServesMultiQueryAttention)
{
    auto spec = cdnaSpec();
    spec.heads = 16;
    spec.kvHeads = 1;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaCdnaDispatch, ServesAnOddGroupSizeAtARaggedLength)
{
    // Five query heads per KV head, and a length that is not a multiple of any tile.
    auto spec = cdnaStandardSpec();
    spec.heads = 10;
    spec.kvHeads = 2;
    spec.seqLenQ = 200;
    spec.seqLenKv = 200;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaCdnaDispatch, WritesTheLogSumExpOfEachRow)
{
    auto spec = cdnaStandardSpec();
    spec.stats = SdpaStats::LSE;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, WritesTheLogSumExpOfACausalRaggedBatch)
{
    auto spec = cdnaSpec();
    spec.batch = 2;
    spec.seqLenQ = 333;
    spec.seqLenKv = 333;
    spec.heads = 16;
    spec.kvHeads = 4;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaCdnaDispatch, ServesCrossAttentionWithBottomRightCausal)
{
    // A diagonal that falls mid-tile, where the gfx950 pipeline needs cross_seqlen.
    auto spec = cdnaStandardSpec();
    spec.batch = 1;
    spec.seqLenQ = 333;
    spec.seqLenKv = 700;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier,
       ServesTheDeprecatedCausalBooleanAtABottomRightAlignment)
{
    // causal_mask with diagonal_alignment BOTTOM_RIGHT is bottom-right causal: with fewer
    // queries than keys each row sees Skv - Sq more keys than top-left would give it.
    auto spec = cdnaSpec();
    spec.seqLenQ = 256;
    spec.seqLenKv = 1024;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.deprecatedCausalTopLeft = true;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaCdnaDispatch, ServesTheDeprecatedCausalBooleansAlone)
{
    // Each boolean as the only mask on the graph: no right_bound, so ignoring the boolean
    // runs the graph non-causal, and reading the wrong corner moves the diagonal by Skv - Sq.
    using hipdnn_flatbuffers_sdk::data_objects::DiagonalAlignment;
    auto spec = cdnaStandardSpec();
    spec.seqLenQ = 200;
    spec.seqLenKv = 333;
    spec.stats = SdpaStats::LSE;
    {
        SCOPED_TRACE("causal_mask, top-left");
        auto topLeft = spec;
        topLeft.deprecatedCausalTopLeft = true;
        expectCdnaMatchesReference(topLeft, BF16_TOLERANCE);
    }
    {
        SCOPED_TRACE("causal_mask, refined to bottom-right by diagonal_alignment");
        auto refined = spec;
        refined.deprecatedCausalTopLeft = true;
        refined.diagonalAlignment = DiagonalAlignment::BOTTOM_RIGHT;
        expectCdnaMatchesReference(refined, BF16_TOLERANCE);
    }
    {
        SCOPED_TRACE("causal_mask_bottom_right over a top-left alignment");
        auto bottomRight = spec;
        bottomRight.deprecatedCausalBottomRight = true;
        expectCdnaMatchesReference(bottomRight, BF16_TOLERANCE);
    }
}

TEST(TestGpuFlydslSdpaCdnaDispatch, ServesMoreQueriesThanKeysWithRowsNoKeyReaches)
{
    auto spec = cdnaStandardSpec();
    spec.seqLenQ = 700;
    spec.seqLenKv = 333;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

// The full tier only: sweeps and large shapes whose reference costs tens of seconds on a CDNA
// runner, beside the standard tier's budget. Instantiated once under
// the `Full` prefix (below), which HIP_KERNEL_PROVIDER_test_categories.yaml excludes from the
// quick, standard and comprehensive tiers; the parameter only carries that prefix.
class TestGpuFlydslSdpaCdnaFullTier : public ::testing::TestWithParam<int>
{
};

TEST_P(TestGpuFlydslSdpaCdnaFullTier, ServesTheCombinationsNoOtherCaseReaches)
{
    // f16 objects built with kv_align (they run only at a key length that is a multiple of
    // 64): non-causal at each exact head dim.
    for(const int64_t headDim : {int64_t{64}, int64_t{128}, int64_t{256}})
    {
        SCOPED_TRACE("f16 aligned, head_dim " + std::to_string(headDim));
        auto spec = cdnaSpec();
        spec.dataType = DataType::HALF;
        spec.headDim = headDim;
        spec.seqLenQ = 200;
        spec.seqLenKv = 1024;
        expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    }
    // A split merge where no split reaches the first rows (bottom-right, Sq > Skv), with the
    // LSE, with and without a sink: the merge must give O = 0 and LSE -inf (or the sink).
    {
        SCOPED_TRACE("merge, rows no split reaches");
        auto spec = cdnaSpec();
        spec.headDim = 64;
        spec.seqLenQ = 600;
        spec.seqLenKv = 520;
        spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
        spec.stats = SdpaStats::LSE;
        expectCdnaMatchesReference(spec, BF16_TOLERANCE);
        spec.withSink = true;
        expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    }
    // A window with more queries than keys, bottom-right: the window's lower edge clamps.
    {
        SCOPED_TRACE("bottom-right window, Sq > Skv");
        auto spec = cdnaSpec();
        spec.seqLenQ = 500;
        spec.seqLenKv = 300;
        spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
        spec.leftBound = 48;
        spec.stats = SdpaStats::LSE;
        expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    }
    // One key, and one query over one key.
    for(const int64_t seqLenQ : {int64_t{200}, int64_t{1}})
    {
        SCOPED_TRACE("Skv 1, Sq " + std::to_string(seqLenQ));
        auto spec = cdnaSpec();
        spec.seqLenQ = seqLenQ;
        spec.seqLenKv = 1;
        spec.stats = SdpaStats::LSE;
        expectCdnaMatchesReference(spec, BF16_TOLERANCE);
        spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
        expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    }
}

TEST(TestGpuFlydslSdpaCdnaDispatch, ServesAVaeMidBlockAtHeadDim512)
{
    // The generic prefill engine's exact 512/512 objects at a ragged tail; the VAE mid-block's
    // own shapes are in Full/TestGpuFlydslSdpaCdnaFullTier.
    auto spec = cdnaSpec();
    spec.heads = 1;
    spec.kvHeads = 1;
    spec.headDim = 512;
    spec.seqLenQ = 300;
    spec.seqLenKv = 261;
    spec.stats = SdpaStats::LSE;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE, FLYDSL_SDPA_CDNA);
}

TEST_P(TestGpuFlydslSdpaCdnaFullTier, ServesAVaeMidBlockAtHeadDim512)
{
    // The Stable Diffusion / Flux VAE mid-block attention: one head x 512 channels, non-causal,
    // on the generic prefill engine's exact 512/512 objects (O split four ways across
    // workgroups; K chunked on gfx942 and gfx90a). A ragged tail, and causal with GQA.
    auto spec = cdnaSpec();
    spec.batch = 2;
    spec.heads = 1;
    spec.kvHeads = 1;
    spec.headDim = 512;
    spec.seqLenQ = 1024;
    spec.seqLenKv = 1024;
    spec.stats = SdpaStats::LSE;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE, FLYDSL_SDPA_CDNA);
    spec.seqLenQ = 1000;
    spec.seqLenKv = 777;
    spec.dataType = DataType::HALF;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE, FLYDSL_SDPA_CDNA);
    spec.dataType = DataType::BFLOAT16;
    spec.heads = 4;
    spec.batch = 1;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE, FLYDSL_SDPA_CDNA);
}

/// DeepSeek-V4's attention: Q/K and V 512 wide, one KV head, causal, with or without a 128-key
/// sliding window. The decode engine's wide objects serve it (any query length), so it must be
/// right here too.
void expectDeepSeekV4Prefill(int64_t seqLen, bool window)
{
    SCOPED_TRACE("Sq = Skv = " + std::to_string(seqLen) + (window ? ", window 128" : ""));
    auto spec = cdnaSpec();
    spec.headDim = 512;
    spec.heads = 8;
    spec.kvHeads = 1;
    spec.seqLenQ = seqLen;
    spec.seqLenKv = seqLen;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    if(window)
    {
        spec.leftBound = 128;
    }
    spec.stats = SdpaStats::LSE;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE, FLYDSL_SDPA_CDNA_DECODE);
}

TEST(TestGpuFlydslSdpaCdnaDispatch, ServesDeepSeekV4PrefillAtHeadDim512)
{
    // Long enough for the window to bind; the prefill-sized lengths are in
    // Full/TestGpuFlydslSdpaCdnaFullTier.
    expectDeepSeekV4Prefill(256, true);
}

TEST_P(TestGpuFlydslSdpaCdnaFullTier, ServesDeepSeekV4PrefillAtHeadDim512)
{
    for(const int64_t seqLen : {int64_t{1024}, int64_t{2048}})
    {
        for(const bool window : {true, false})
        {
            expectDeepSeekV4Prefill(seqLen, window);
        }
    }
}

TEST(TestGpuFlydslSdpaCdnaDispatch, ServesChunkedPrefillWithTopLeftCausal)
{
    auto spec = cdnaSpec();
    spec.seqLenQ = 200;
    spec.seqLenKv = 600;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaCdnaDispatch, ServesATopLeftBand)
{
    auto spec = cdnaSpec();
    spec.seqLenQ = 128;
    spec.seqLenKv = 512;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.rightBound = 64;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, AppliesALeftOnlyWindowAsTheCpuReferenceDoes)
{
    // A left bound alone on the generic causal objects (the dual-wave ones decline any
    // window), the same case list the RDNA suite runs (leftOnlyWindowSpecs), every staged
    // candidate against hipDNN's CPU reference.
    for(const auto& [name, spec] : leftOnlyWindowSpecs())
    {
        SCOPED_TRACE(name);
        expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    }
    // Dropout: the generic dropout objects' causal builds, the dump against the oracle and O
    // against the reference with it.
    auto dropping = leftOnlyWindowSpecs().front().spec;
    setDropoutWithRngDump(dropping, 0.2F, 0x0123456789ABCDEFULL, 9U);
    expectCdnaMatchesReference(dropping, BF16_TOLERANCE);
}

/// KeepsValuesAtKeysNoRowSeesOutOfO at each of @p values in V at the unseen keys, and with
/// @p withF32 the f32 cases. With @p subset only the BothSidesBottomRight, ModelShapeRightOnly
/// and ModelShapeWindowedDecodeStep cases run; the model-shaped ones are built from @p model.
void expectValuesAtKeysNoRowSeesStayOutOfO(std::initializer_list<float> values,
                                           bool withF32,
                                           bool subset,
                                           const SdpaGraphSpec& model)
{
    // SEM-027: NaN, infinity and -infinity in V at every key no row of a batch sees never
    // reach O, as hipDNN's references never read such a key: the case list every family runs
    // (unseenValueSpecs), every staged candidate (generic, split decode, dual-wave) against the
    // reference and hipDNN's CPU reference. The causal objects read V only at the keys some row
    // of the workgroup sees (vendored-kernel modification 45). Then the model shape, which the
    // dual-wave objects (more keys than queries, no window) and the split decode objects (a
    // windowed decode step) must be among those running; and f32, the generic prefill objects.
    auto modelRightOnly = model;
    modelRightOnly.seqLenQ = 128;
    modelRightOnly.mask = SdpaMask::TOP_LEFT_CAUSAL;
    auto modelDecodeStep = model;
    modelDecodeStep.seqLenQ = 1;
    modelDecodeStep.seqLenKv = 3000;
    modelDecodeStep.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    modelDecodeStep.leftBound = 700;
    modelDecodeStep.stats = SdpaStats::LSE;
    std::vector<std::tuple<std::string, SdpaGraphSpec, const PackSymbols*>> cases;
    for(const auto& [name, spec] : unseenValueSpecs())
    {
        cases.emplace_back(name, spec, &FLYDSL_SDPA_CDNA);
    }
    cases.emplace_back("ModelShapeRightOnly", modelRightOnly, &FLYDSL_SDPA_CDNA_DUALWAVE);
    cases.emplace_back("ModelShapeWindowedDecodeStep", modelDecodeStep, &FLYDSL_SDPA_CDNA_DECODE);
    size_t casesRun = 0;
    for(const auto& [name, base, family] : cases)
    {
        if(subset && name != "BothSidesBottomRight" && name != "ModelShapeRightOnly"
           && name != "ModelShapeWindowedDecodeStep")
        {
            continue;
        }
        ++casesRun;
        for(const float value : values)
        {
            SCOPED_TRACE(name + " with " + std::to_string(value) + " at the keys no row sees");
            auto spec = base;
            spec.unseenValue = value;
            expectCdnaMatchesReference(spec, BF16_TOLERANCE, *family);
        }
    }
    // A renamed case would otherwise silently shrink the standard subset.
    ASSERT_EQ(casesRun, subset ? size_t{3} : cases.size());
    if(!withF32)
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
        expectCdnaMatchesReference(spec, F32_TOLERANCE);
    }
    ASSERT_EQ(f32CasesRun, size_t{3});
}

// NaN, on three of the cases and the f32 ones; every case at NaN, infinity and -infinity is in
// Comprehensive/TestGpuFlydslSdpaCdnaComprehensiveTier.
TEST(TestGpuFlydslSdpaCdnaDispatch, KeepsValuesAtKeysNoRowSeesOutOfO)
{
    expectValuesAtKeysNoRowSeesStayOutOfO(
        {std::numeric_limits<float>::quiet_NaN()}, true, true, cdnaStandardSpec());
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, KeepsValuesAtKeysNoRowSeesOutOfO)
{
    expectValuesAtKeysNoRowSeesStayOutOfO({std::numeric_limits<float>::quiet_NaN(),
                                           std::numeric_limits<float>::infinity(),
                                           -std::numeric_limits<float>::infinity()},
                                          false,
                                          false,
                                          cdnaSpec());
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, ServesValueHeadsOfTheirOwnAsTheCpuReferenceDoes)
{
    // V heads of their own (vendored-kernel modification 42): V indexed by its own head on the generic objects
    // that read V through its own strides, every staged candidate against hipDNN's CPU
    // reference; the same case list the RDNA suite runs (valueHeadsSpecs).
    for(const auto& [name, spec] : valueHeadsSpecs())
    {
        SCOPED_TRACE(name);
        expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    }
    // The 512 bucket (modification 39), one K head and two V heads.
    auto wide = valueHeadsSpecs().front().spec;
    wide.heads = 4;
    wide.kvHeads = 1;
    wide.valueHeads = 2;
    wide.headDim = 384;
    expectCdnaMatchesReference(wide, BF16_TOLERANCE);
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, ServesTheParityExtrasAsTheCpuReferenceDoes)
{
    // Graphs one family declined that every family serves now (parityExtrasSpecs): dropout on
    // the buckets (d96, an f32 bias, a bias broadcast along the keys), the 512 bucket and the pair buckets with a bias, and MLA
    // with a bias or a negative scale; every staged candidate against hipDNN's CPU reference.
    for(const auto& [name, spec] : parityExtrasSpecs())
    {
        SCOPED_TRACE(name);
        expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    }
    // Dropout with V's own heads on the bucket dropout objects.
    auto dropping = valueHeadsSpecs().front().spec;
    setDropoutWithRngDump(dropping, 0.2F, 0x0123456789ABCDEFULL, 9U);
    expectCdnaMatchesReference(dropping, BF16_TOLERANCE);
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, ServesDiagonalsThatPassTheKeys)
{
    // Rows whose diagonal passes the last key see every key (modification 30): top-left with
    // more queries than keys, and a band wider than Skv - Sq under a window. Every head dim,
    // f16, a bias, a sink and decode-sized queries are in Full/TestGpuFlydslSdpaCdnaFullTier.
    auto spec = cdnaSpec();
    spec.stats = SdpaStats::LSE;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    {
        SCOPED_TRACE("top-left, Sq 700 > Skv 333");
        auto topLeft = spec;
        topLeft.seqLenQ = 700;
        topLeft.seqLenKv = 333;
        expectCdnaMatchesReference(topLeft, BF16_TOLERANCE);
    }
    {
        SCOPED_TRACE("top-left band 100 with a window of 64, Sq = Skv = 300");
        auto band = spec;
        band.seqLenQ = 300;
        band.seqLenKv = 300;
        band.rightBound = 100;
        band.leftBound = 64;
        expectCdnaMatchesReference(band, BF16_TOLERANCE);
    }
}

TEST_P(TestGpuFlydslSdpaCdnaFullTier, ServesDiagonalsThatPassTheKeys)
{
    // Rows whose diagonal passes the last key see every key, and the last KV tile's padding
    // stays out (modification 30): top-left with more queries than keys, and bands wider
    // than Skv - Sq, at ragged key lengths, each head dim's generic object, f16, a bias, a
    // sink, a window, and decode-sized queries.
    auto spec = cdnaSpec();
    spec.stats = SdpaStats::LSE;
    {
        SCOPED_TRACE("top-left, Sq 700 > Skv 333");
        auto topLeft = spec;
        topLeft.mask = SdpaMask::TOP_LEFT_CAUSAL;
        topLeft.seqLenQ = 700;
        topLeft.seqLenKv = 333;
        expectCdnaMatchesReference(topLeft, BF16_TOLERANCE);
        for(const int64_t headDim : {int64_t{64}, int64_t{256}, int64_t{96}})
        {
            SCOPED_TRACE("head_dim " + std::to_string(headDim));
            auto other = topLeft;
            other.headDim = headDim;
            expectCdnaMatchesReference(other, BF16_TOLERANCE);
        }
        auto half = topLeft;
        half.dataType = DataType::HALF;
        expectCdnaMatchesReference(half, BF16_TOLERANCE);
    }
    {
        SCOPED_TRACE("top-left band 100, Sq = Skv = 300");
        auto band = spec;
        band.mask = SdpaMask::TOP_LEFT_CAUSAL;
        band.seqLenQ = 300;
        band.seqLenKv = 300;
        band.rightBound = 100;
        expectCdnaMatchesReference(band, BF16_TOLERANCE);
        SCOPED_TRACE("with a window of 64");
        band.leftBound = 64;
        expectCdnaMatchesReference(band, BF16_TOLERANCE);
    }
    {
        SCOPED_TRACE("bottom-right band 250, Sq 500 > Skv 300: rows from 250 see every key");
        auto band = spec;
        band.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
        band.seqLenQ = 500;
        band.seqLenKv = 300;
        band.rightBound = 250;
        expectCdnaMatchesReference(band, BF16_TOLERANCE);
        SCOPED_TRACE("with a sink");
        band.headDim = 64;
        band.withSink = true;
        expectCdnaMatchesReference(band, BF16_TOLERANCE);
    }
    {
        SCOPED_TRACE("top-left with a per-head bias, Sq 400 > Skv 264");
        auto bias = spec;
        bias.mask = SdpaMask::TOP_LEFT_CAUSAL;
        bias.seqLenQ = 400;
        bias.seqLenKv = 264;
        bias.withBias = true;
        bias.biasDataType = DataType::BFLOAT16;
        bias.biasDims = {1, 32, 400, 264};
        expectCdnaMatchesReference(bias, BF16_TOLERANCE);
    }
    {
        // Decode-sized queries: the prefill objects serve them, the decode objects declining.
        SCOPED_TRACE("top-left, Sq 40 > Skv 20, and a band past 20000 keys at Sq 3");
        auto shortQuery = spec;
        shortQuery.mask = SdpaMask::TOP_LEFT_CAUSAL;
        shortQuery.seqLenQ = 40;
        shortQuery.seqLenKv = 20;
        expectCdnaMatchesReference(shortQuery, BF16_TOLERANCE);
        shortQuery.seqLenQ = 3;
        shortQuery.seqLenKv = 20000;
        shortQuery.rightBound = 19999;
        expectCdnaMatchesReference(shortQuery, BF16_TOLERANCE);
    }
}

// The diagonal alone (left_bound 1) and one key more, narrower than a KV tile, across a tile
// boundary, and wider than the keys; top-left and bottom-right; ragged lengths.
void expectSlidingWindow(const SdpaGraphSpec& base, int64_t left, bool topLeft)
{
    SCOPED_TRACE("left_bound " + std::to_string(left)
                 + (topLeft ? ", top-left" : ", bottom-right"));
    auto spec = base;
    spec.leftBound = left;
    if(topLeft)
    {
        spec.seqLenQ = 333;
        spec.seqLenKv = 333;
        spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    }
    else
    {
        spec.seqLenQ = 96;
        spec.seqLenKv = 700;
        spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
        spec.dataType = DataType::HALF;
    }
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

// Left bounds 1, 37 and 64, each with one mask: the diagonal alone and a bound narrower than a
// KV tile and across a tile boundary, at both corners. The other combinations are in the
// comprehensive tier.
constexpr std::array<std::pair<int64_t, bool>, 3> STANDARD_SLIDING_WINDOWS{
    {{1, true}, {37, false}, {64, true}}};

TEST(TestGpuFlydslSdpaCdnaDispatch, ServesSlidingWindows)
{
    for(const auto& [left, topLeft] : STANDARD_SLIDING_WINDOWS)
    {
        expectSlidingWindow(cdnaStandardSpec(), left, topLeft);
    }
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, ServesSlidingWindows)
{
    for(const int64_t left :
        {int64_t{1}, int64_t{2}, int64_t{37}, int64_t{64}, int64_t{200}, int64_t{4096}})
    {
        for(const bool topLeft : {true, false})
        {
            const auto point = std::make_pair(left, topLeft);
            if(std::find(STANDARD_SLIDING_WINDOWS.begin(), STANDARD_SLIDING_WINDOWS.end(), point)
               == STANDARD_SLIDING_WINDOWS.end())
            {
                expectSlidingWindow(cdnaSpec(), left, topLeft);
            }
        }
    }
}

TEST(TestGpuFlydslSdpaCdnaDispatch, ServesSlidingWindowsAtHeadDim64And256)
{
    for(const int64_t headDim : {int64_t{64}, int64_t{256}})
    {
        SCOPED_TRACE("head_dim " + std::to_string(headDim));
        auto spec = cdnaStandardSpec();
        spec.headDim = headDim;
        spec.seqLenQ = 300;
        spec.seqLenKv = 300;
        spec.mask = SdpaMask::SLIDING_WINDOW;
        expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    }
}

TEST(TestGpuFlydslSdpaCdnaDispatch, ServesNonCausalCrossAttentionAndDecode)
{
    auto cross = cdnaSpec();
    cross.seqLenQ = 300;
    cross.seqLenKv = 100;
    expectCdnaMatchesReference(cross, BF16_TOLERANCE);
    auto decode = cdnaSpec();
    decode.seqLenQ = 1;
    decode.seqLenKv = 1000;
    decode.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    expectCdnaMatchesReference(decode, BF16_TOLERANCE);
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, ServesHeadDim64InBothDtypes)
{
    auto spec = cdnaSpec();
    spec.headDim = 64;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    spec.dataType = DataType::HALF;
    spec.mask = SdpaMask::NONE;
    spec.seqLenQ = 300;
    spec.seqLenKv = 300;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

// Multi-head latent attention, un-absorbed: Q and K 192 wide, V and O 128.
SdpaGraphSpec narrowValueHeadDimSpec()
{
    auto spec = cdnaSpec();
    spec.headDim = 192;
    spec.valueHeadDim = 128;
    spec.heads = 8;
    spec.kvHeads = 8;
    spec.seqLenQ = 300;
    spec.seqLenKv = 300;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    return spec;
}

TEST(TestGpuFlydslSdpaCdnaDispatch, ServesAValueHeadDimNarrowerThanTheQueryOne)
{
    expectCdnaMatchesReference(narrowValueHeadDimSpec(), BF16_TOLERANCE);
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, ServesAValueHeadDimNarrowerThanTheQueryOne)
{
    // Non-causal cross-attention with GQA and a ragged last tile, in f16.
    auto spec = narrowValueHeadDimSpec();
    spec.dataType = DataType::HALF;
    spec.mask = SdpaMask::NONE;
    spec.kvHeads = 2;
    spec.seqLenQ = 150;
    spec.seqLenKv = 333;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);

    // Bottom-right causal over a longer cache, BHSD, and a Q/K head dim off the bucket's
    // power of two that is not 192.
    spec.dataType = DataType::BFLOAT16;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.layout = SdpaLayout::BHSD;
    spec.headDim = 160;
    spec.seqLenQ = 64;
    spec.seqLenKv = 257;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

// Decode-shaped graphs, which the split, packed objects serve: a single step over a long cache
// (many splits), a multi-token causal step, MQA, MHA, BHSD and a window. The standard case runs
// the single step and the MHA, BHSD, f16 step; the comprehensive one the other three.
TEST(TestGpuFlydslSdpaCdnaDispatch, DecodesWithSplitKeysAndPackedGroups)
{
    auto spec = cdnaStandardSpec();
    spec.seqLenQ = 1;
    spec.seqLenKv = 20000;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE, FLYDSL_SDPA_CDNA_DECODE);

    auto mha = cdnaStandardSpec();
    mha.heads = 8;
    mha.kvHeads = 8;
    mha.seqLenQ = 3;
    mha.seqLenKv = 3000;
    mha.layout = SdpaLayout::BHSD;
    mha.dataType = DataType::HALF;
    mha.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    mha.stats = SdpaStats::LSE;
    expectCdnaMatchesReference(mha, BF16_TOLERANCE, FLYDSL_SDPA_CDNA_DECODE);
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, DecodesWithSplitKeysAndPackedGroups)
{
    auto spec = cdnaSpec();
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    spec.batch = 2;
    spec.seqLenQ = 7;
    spec.seqLenKv = 5000;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE, FLYDSL_SDPA_CDNA_DECODE);

    spec.batch = 1;
    spec.heads = 16;
    spec.kvHeads = 1;
    spec.seqLenQ = 1;
    spec.seqLenKv = 3000;
    spec.mask = SdpaMask::NONE;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE, FLYDSL_SDPA_CDNA_DECODE);

    spec.heads = 32;
    spec.kvHeads = 8;
    spec.seqLenQ = 4;
    spec.mask = SdpaMask::SLIDING_WINDOW;
    spec.leftBound = 700;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE, FLYDSL_SDPA_CDNA_DECODE);
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, DecodesWithSplitKeysAtHeadDim64And256)
{
    for(const int64_t headDim : {int64_t{64}, int64_t{256}})
    {
        SCOPED_TRACE("head_dim " + std::to_string(headDim));
        auto spec = cdnaSpec();
        spec.headDim = headDim;
        spec.seqLenQ = 2;
        spec.seqLenKv = 9000;
        spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
        spec.stats = SdpaStats::LSE;
        expectCdnaMatchesReference(spec, BF16_TOLERANCE, FLYDSL_SDPA_CDNA_DECODE);
    }
}

TEST(TestGpuFlydslSdpaCdnaDispatch, DecodesAbsorbedMlaWithOneKvHead)
{
    // Absorbed multi-head latent attention: every query head reads one KV head whose keys
    // are 576 wide and whose values are its 512-wide latent; and DeepSeek-V4's 512/512.
    // Only the decode engine's objects are that wide.
    auto spec = cdnaSpec();
    spec.headDim = 576;
    spec.valueHeadDim = 512;
    spec.heads = 16;
    spec.kvHeads = 1;
    spec.seqLenQ = 1;
    spec.seqLenKv = 3000;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE, FLYDSL_SDPA_CDNA_DECODE);

    // A two-token step in f16, non-causal.
    spec.dataType = DataType::HALF;
    spec.seqLenQ = 2;
    spec.seqLenKv = 777;
    spec.mask = SdpaMask::NONE;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE, FLYDSL_SDPA_CDNA_DECODE);

    spec.dataType = DataType::BFLOAT16;
    spec.headDim = 512;
    spec.heads = 8;
    spec.seqLenQ = 1;
    spec.seqLenKv = 1500;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE, FLYDSL_SDPA_CDNA_DECODE);
}

/// The 96, 160, 192 and 224 buckets (vendored-kernel modification 26), at @p headDim, every
/// candidate the matcher admits (wider buckets too), on @p base: causal bf16 with the LSE.
void expectBucketWidthCausal(const SdpaGraphSpec& base, int64_t headDim)
{
    SCOPED_TRACE("head_dim " + std::to_string(headDim));
    auto spec = base;
    spec.headDim = headDim;
    spec.seqLenQ = 200;
    spec.seqLenKv = 333;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

/// The same buckets on @p base: non-causal f16 BHSD at a ragged length.
void expectBucketWidthNonCausal(const SdpaGraphSpec& base, int64_t headDim)
{
    SCOPED_TRACE("head_dim " + std::to_string(headDim));
    auto spec = base;
    spec.headDim = headDim;
    spec.dataType = DataType::HALF;
    spec.layout = SdpaLayout::BHSD;
    spec.mask = SdpaMask::NONE;
    spec.stats = SdpaStats::LSE;
    spec.seqLenQ = 129;
    spec.seqLenKv = 777;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

void expectBucketWidth(int64_t headDim)
{
    expectBucketWidthCausal(cdnaSpec(), headDim);
    expectBucketWidthNonCausal(cdnaSpec(), headDim);
}

// Inside the 160 bucket; the non-causal f16 BHSD call, at the standard shape. The causal call
// is in the comprehensive tier, and every width of every bucket is in
// Full/TestGpuFlydslSdpaCdnaFullTier.
TEST(TestGpuFlydslSdpaCdnaDispatch, ServesAWidthInsideABucketThatIsNotAPowerOfTwo)
{
    expectBucketWidthNonCausal(cdnaStandardSpec(), 152);
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, ServesAWidthInsideABucketThatIsNotAPowerOfTwo)
{
    expectBucketWidthCausal(cdnaSpec(), 152);
}

TEST_P(TestGpuFlydslSdpaCdnaFullTier, ServesEveryWidthInsideTheBucketsThatAreNotPowersOfTwo)
{
    for(const int64_t headDim : {int64_t{72},
                                 int64_t{88},
                                 int64_t{96},
                                 int64_t{136},
                                 int64_t{152},
                                 int64_t{160},
                                 int64_t{168},
                                 int64_t{184},
                                 int64_t{192},
                                 int64_t{200},
                                 int64_t{216},
                                 int64_t{224}})
    {
        expectBucketWidth(headDim);
    }
}

// Q, K and V all the graph's head dim, served by the 64, 128 and 256 bucket objects.
void expectHeadDimBetweenTheBuiltOnes(const SdpaGraphSpec& base, int64_t headDim)
{
    SCOPED_TRACE("head_dim " + std::to_string(headDim));
    auto spec = base;
    spec.headDim = headDim;
    spec.seqLenQ = 200;
    spec.seqLenKv = 333;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

// One width in each of the 64, 128 and 256 buckets, then non-causal f16 BHSD.
TEST(TestGpuFlydslSdpaCdnaDispatch, ServesHeadDimsBetweenTheBuiltOnes)
{
    for(const int64_t headDim : {int64_t{40}, int64_t{96}, int64_t{200}})
    {
        expectHeadDimBetweenTheBuiltOnes(cdnaStandardSpec(), headDim);
    }
    auto spec = cdnaStandardSpec();
    spec.headDim = 80;
    spec.dataType = DataType::HALF;
    spec.layout = SdpaLayout::BHSD;
    spec.seqLenQ = 129;
    spec.seqLenKv = 129;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

// The other nine widths, and a sliding window at head dim 112.
TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, ServesHeadDimsBetweenTheBuiltOnes)
{
    for(const int64_t headDim : {int64_t{16},
                                 int64_t{32},
                                 int64_t{72},
                                 int64_t{80},
                                 int64_t{88},
                                 int64_t{160},
                                 int64_t{192},
                                 int64_t{240},
                                 int64_t{248}})
    {
        expectHeadDimBetweenTheBuiltOnes(cdnaSpec(), headDim);
    }
    auto spec = cdnaSpec();
    spec.headDim = 112;
    spec.mask = SdpaMask::SLIDING_WINDOW;
    spec.leftBound = 37;
    spec.seqLenQ = 300;
    spec.seqLenKv = 300;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

// GPT-OSS: head_dim 64, GQA, a sink logit per query head, causal with and without a sliding
// window; the LSE includes the sink.
SdpaGraphSpec attentionSinkSpec()
{
    auto spec = cdnaSpec();
    spec.headDim = 64;
    spec.heads = 16;
    spec.kvHeads = 2;
    spec.withSink = true;
    spec.stats = SdpaStats::LSE;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.seqLenQ = 300;
    spec.seqLenKv = 300;
    return spec;
}

// Bottom-right causal, then non-causal f16 in the rank-4 form.
TEST(TestGpuFlydslSdpaCdnaDispatch, AddsAnAttentionSink)
{
    auto spec = attentionSinkSpec();
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    spec.mask = SdpaMask::NONE;
    spec.dataType = DataType::HALF;
    spec.sinkRank4 = true;
    spec.seqLenQ = 129;
    spec.seqLenKv = 333;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, AddsAnAttentionSink)
{
    auto spec = attentionSinkSpec();
    spec.mask = SdpaMask::SLIDING_WINDOW;
    spec.leftBound = 128;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);

    // Rows no key reaches (bottom-right, more queries than keys): O = 0, LSE = the sink.
    spec = attentionSinkSpec();
    spec.seqLenKv = 64;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);

    // A decode step over a long cache, split across workgroups: the merge adds the sink.
    spec.seqLenQ = 1;
    spec.seqLenKv = 20000;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

// A sink 200 above scores of at most 8: exp(sink - max) alone overflows f32 (past ~88.7), so
// the sink must join the row's max. PyTorch and the RDNA kernels give O ~ 0 and LSE = the sink
// (vendored-kernel modification 29).
SdpaGraphSpec sinkFarAboveTheScoresSpec()
{
    auto spec = cdnaSpec();
    spec.headDim = 64;
    spec.heads = 16;
    spec.kvHeads = 2;
    spec.withSink = true;
    spec.sinkValue = 200.0F;
    spec.stats = SdpaStats::LSE;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.seqLenQ = 300;
    spec.seqLenKv = 300;
    return spec;
}

TEST(TestGpuFlydslSdpaCdnaDispatch, AddsASinkFarAboveTheScores)
{
    expectCdnaMatchesReference(sinkFarAboveTheScoresSpec(), BF16_TOLERANCE);
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, AddsASinkFarAboveTheScores)
{
    auto spec = sinkFarAboveTheScoresSpec();
    // Non-causal, f16.
    spec.mask = SdpaMask::NONE;
    spec.dataType = DataType::HALF;
    spec.seqLenQ = 129;
    spec.seqLenKv = 333;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    // Rows no key reaches next to rows that reach keys: LSE = the sink for both.
    spec.dataType = DataType::BFLOAT16;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.seqLenQ = 300;
    spec.seqLenKv = 64;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    // A decode step split across workgroups: the merge adds the sink against the max.
    spec.seqLenQ = 1;
    spec.seqLenKv = 20000;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

// A sink logit of -inf contributes nothing: rows with keys are plain softmax, and a row no key
// reaches (bottom-right, Sq > Skv) gets O = 0 and LSE = -inf, not NaN -- as the RDNA and aiw
// kernels give for the same graph.
SdpaGraphSpec minusInfinitySinkSpec()
{
    auto spec = cdnaSpec();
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

TEST(TestGpuFlydslSdpaCdnaDispatch, AddsASinkOfMinusInfinityToRowsNoKeyReaches)
{
    expectCdnaMatchesReference(minusInfinitySinkSpec(), BF16_TOLERANCE);
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, AddsASinkOfMinusInfinityToRowsNoKeyReaches)
{
    auto spec = minusInfinitySinkSpec();
    // Non-causal: every row reaches keys.
    spec.mask = SdpaMask::NONE;
    spec.seqLenQ = 129;
    spec.seqLenKv = 333;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    // A decode step split across workgroups: the merge adds the sink against the max.
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.seqLenQ = 1;
    spec.seqLenKv = 20000;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaCdnaDispatch, KeepsANanRowNan)
{
    // NaN in K at one key of one split of a decode over a long cache: every row that sees it
    // has O = NaN and LSE = NaN, as PyTorch's do. A split whose sum is NaN must not be stored
    // as an empty one, which the merge would skip, leaving a finite answer from the other
    // splits (vendored-kernel modification 29).
    auto spec = cdnaSpec();
    spec.headDim = 64;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.stats = SdpaStats::LSE;
    spec.seqLenQ = 1;
    spec.seqLenKv = 20000;
    spec.keyNanPosition = 5;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    // With a sink, which the merge adds.
    spec.withSink = true;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    spec.withSink = false;
    // Bottom-right with four queries and the NaN key near the end: only the last two rows see
    // it, and the first two stay finite.
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.seqLenQ = 4;
    spec.keyNanPosition = spec.seqLenKv - 2;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);

    // NaN in one query row of a prefill: that row's O and LSE are NaN, every other row finite.
    spec.keyNanPosition.reset();
    spec.queryNanPosition = 37;
    spec.seqLenQ = 300;
    spec.seqLenKv = 300;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    spec.mask = SdpaMask::NONE;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

/// One CDNA object launched on dense @p q, @p k and @p v laid out as @p spec states them (and a
/// zero [1, 1, Sq, Skv] bias when it has one); its O and LSE read back into @p o and @p stats.
template <typename T>
void runCdnaObject(const MatchContext& context,
                   const BoundTokens& bound,
                   const KernelDefinition& kernel,
                   const SdpaGraphSpec& spec,
                   const std::vector<T>& q,
                   const std::vector<T>& k,
                   const std::vector<T>& v,
                   std::vector<T>& o,
                   std::vector<float>& stats)
{
    std::vector<void*> allocations;
    struct FreeAll
    {
        std::vector<void*>& pointers;
        FreeAll(const FreeAll&) = delete;
        FreeAll& operator=(const FreeAll&) = delete;
        FreeAll(FreeAll&&) = delete;
        FreeAll& operator=(FreeAll&&) = delete;
        ~FreeAll()
        {
            for(auto* pointer : pointers)
            {
                static_cast<void>(hipFree(pointer));
            }
        }
    } const freeAll{allocations};
    const auto upload = [&allocations](const auto& host, void*& device) {
        using Element = typename std::decay_t<decltype(host)>::value_type;
        ASSERT_EQ(hipSuccess, hipMalloc(&device, host.size() * sizeof(Element)));
        allocations.push_back(device);
        ASSERT_EQ(
            hipSuccess,
            hipMemcpy(device, host.data(), host.size() * sizeof(Element), hipMemcpyHostToDevice));
    };
    void* qDevice = nullptr;
    void* kDevice = nullptr;
    void* vDevice = nullptr;
    void* oDevice = nullptr;
    void* statsDevice = nullptr;
    ASSERT_NO_FATAL_FAILURE(upload(q, qDevice));
    ASSERT_NO_FATAL_FAILURE(upload(k, kDevice));
    ASSERT_NO_FATAL_FAILURE(upload(v, vDevice));
    // Every output byte 0xFF first (NaN), so an element the launch does not write differs.
    std::fill(o.begin(), o.end(), T(std::numeric_limits<float>::quiet_NaN()));
    std::fill(stats.begin(), stats.end(), std::numeric_limits<float>::quiet_NaN());
    ASSERT_NO_FATAL_FAILURE(upload(o, oDevice));
    ASSERT_NO_FATAL_FAILURE(upload(stats, statsDevice));
    std::vector<hipdnnPluginDeviceBuffer_t> buffers{{FLYDSL_SDPA_RDNA_Q_UID, qDevice},
                                                    {FLYDSL_SDPA_RDNA_K_UID, kDevice},
                                                    {FLYDSL_SDPA_RDNA_V_UID, vDevice},
                                                    {FLYDSL_SDPA_RDNA_O_UID, oDevice},
                                                    {FLYDSL_SDPA_RDNA_STATS_UID, statsDevice}};
    if(spec.withBias)
    {
        ASSERT_TRUE(spec.biasDims.empty());
        void* biasDevice = nullptr;
        ASSERT_NO_FATAL_FAILURE(
            upload(std::vector<T>(static_cast<size_t>(spec.seqLenQ * spec.seqLenKv), T(0.0F)),
                   biasDevice));
        buffers.push_back({FLYDSL_SDPA_RDNA_BIAS_UID, biasDevice});
    }
    const auto& handler = dispatchHandler(cdnaEngineFor(kernel));
    const auto prepared = handler.prepare(context, bound, kernel);
    ASSERT_NE(prepared, nullptr);
    const GuardedWorkspace workspace(handler.workspaceBytes(context, bound, kernel));
    const Handle handle;
    handler.launch(
        handle, *prepared, buffers.data(), static_cast<uint32_t>(buffers.size()), workspace.get());
    ASSERT_EQ(hipSuccess, hipDeviceSynchronize());
    ASSERT_EQ(hipSuccess,
              hipMemcpy(o.data(), oDevice, o.size() * sizeof(T), hipMemcpyDeviceToHost));
    ASSERT_EQ(
        hipSuccess,
        hipMemcpy(stats.data(), statsDevice, stats.size() * sizeof(float), hipMemcpyDeviceToHost));
}

/// The query row whose own input changes, and the last row of a wave of 32 (rows 256-287)
/// whose diagonal KV tile the dual-wave kernel's pipelined loop runs, under its lazy rescale.
constexpr int64_t INDEPENDENCE_QUERY_ROW = 300;
constexpr int64_t INDEPENDENCE_KEY = 287;

/// Every dual-wave object the shape admits returns the same bits, O and LSE, for every row whose
/// own inputs are unchanged between two launches (vendored-kernel modification 48):
///  - query row INDEPENDENCE_QUERY_ROW times 32 (exact in the dtype), so its running max jumps
///    past the lazy-rescale threshold; every other row is held;
///  - causal: K and V at key INDEPENDENCE_KEY made large for the one row of its wave that sees
///    it (K its query row times 32, V 32); the rows before it mask it, and are held.
/// The dual-wave kernel had decided the lazy rescale once per wave of 32 query rows (a ballot)
/// and every row of the wave followed the row whose max jumped, so the held rows of its wave
/// moved by about a 16-bit ulp.
template <typename T>
void expectRowsIndependentOfTheirWave(const SdpaGraphSpec& spec)
{
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec), packedArchDeviceProperties());
    const auto bound = matchesGraph(FLYDSL_SDPA_CDNA, fixture.context());
    ASSERT_TRUE(bound.has_value());
    // The generic and decode objects keep each row's max to itself; the dual-wave kernel's
    // objects are the ones that share a decision across a wave.
    auto candidates = stagedCdnaCandidates(fixture.context(), *bound);
    candidates.erase(std::remove_if(candidates.begin(),
                                    candidates.end(),
                                    [](const auto& kernel) {
                                        return &cdnaEngineFor(kernel) != &FLYDSL_SDPA_CDNA_DUALWAVE;
                                    }),
                     candidates.end());
    ASSERT_FALSE(candidates.empty())
        << "this build ships the dual-wave kernel for this device, but none of its objects "
           "serves the shape";
    ASSERT_EQ(spec.heads, spec.kvHeads);
    const int64_t b = spec.batch;
    const int64_t h = spec.heads;
    const int64_t s = spec.seqLenQ;
    const int64_t d = spec.headDim;
    ASSERT_EQ(s, spec.seqLenKv);
    ASSERT_GT(s, INDEPENDENCE_QUERY_ROW);
    const auto strides = sdpaStrides(spec.layout, h, s, d);
    const auto at = [&strides](int64_t bi, int64_t hi, int64_t si, int64_t e) {
        return static_cast<size_t>(bi * strides[0] + hi * strides[1] + si * strides[2]
                                   + e * strides[3]);
    };
    const auto count = static_cast<size_t>(b * s * h * d);
    const auto q = fillValues<T>(count, 1U);
    const auto k = fillValues<T>(count, 2U);
    const auto v = fillValues<T>(count, 3U);
    struct Variant
    {
        std::string name;
        std::vector<T> q;
        std::vector<T> k;
        std::vector<T> v;
        int64_t heldBelow;
        int64_t ownRow;
    };
    std::vector<Variant> variants;
    {
        auto scaled = q;
        for(int64_t bi = 0; bi < b; ++bi)
        {
            for(int64_t hi = 0; hi < h; ++hi)
            {
                for(int64_t e = 0; e < d; ++e)
                {
                    const auto index = at(bi, hi, INDEPENDENCE_QUERY_ROW, e);
                    scaled[index] = T(static_cast<float>(q[index]) * 32.0F);
                }
            }
        }
        variants.push_back({"query row " + std::to_string(INDEPENDENCE_QUERY_ROW) + " times 32",
                            std::move(scaled),
                            k,
                            v,
                            s,
                            INDEPENDENCE_QUERY_ROW});
    }
    if(spec.mask == SdpaMask::TOP_LEFT_CAUSAL)
    {
        auto keys = k;
        auto values = v;
        for(int64_t bi = 0; bi < b; ++bi)
        {
            for(int64_t hi = 0; hi < h; ++hi)
            {
                for(int64_t e = 0; e < d; ++e)
                {
                    keys[at(bi, hi, INDEPENDENCE_KEY, e)]
                        = T(static_cast<float>(q[at(bi, hi, INDEPENDENCE_KEY, e)]) * 32.0F);
                    values[at(bi, hi, INDEPENDENCE_KEY, e)] = T(32.0F);
                }
            }
        }
        variants.push_back({"K and V at key " + std::to_string(INDEPENDENCE_KEY)
                                + ", which the rows before it mask",
                            q,
                            std::move(keys),
                            std::move(values),
                            INDEPENDENCE_KEY,
                            -1});
    }
    const auto statsCount = static_cast<size_t>(b * h * s);
    for(const auto& kernel : candidates)
    {
        SCOPED_TRACE(kernel.name);
        std::vector<T> o(count);
        std::vector<float> stats(statsCount);
        ASSERT_NO_FATAL_FAILURE(
            runCdnaObject<T>(fixture.context(), *bound, kernel, spec, q, k, v, o, stats));
        for(const auto& variant : variants)
        {
            SCOPED_TRACE(variant.name);
            std::vector<T> oVariant(count);
            std::vector<float> statsVariant(statsCount);
            ASSERT_NO_FATAL_FAILURE(runCdnaObject<T>(fixture.context(),
                                                     *bound,
                                                     kernel,
                                                     spec,
                                                     variant.q,
                                                     variant.k,
                                                     variant.v,
                                                     oVariant,
                                                     statsVariant));
            int64_t moved = 0;
            std::string where;
            for(int64_t bi = 0; bi < b; ++bi)
            {
                for(int64_t hi = 0; hi < h; ++hi)
                {
                    for(int64_t si = 0; si < variant.heldBelow; ++si)
                    {
                        if(si == variant.ownRow)
                        {
                            continue;
                        }
                        const auto row = static_cast<size_t>((bi * h + hi) * s + si);
                        // Compare the LSE bits, not the values: float has no unique object
                        // representation, so memcmp on it is suspect (bugprone check).
                        uint32_t statsBits = 0;
                        uint32_t statsVariantBits = 0;
                        std::memcpy(&statsBits, &stats[row], sizeof(statsBits));
                        std::memcpy(
                            &statsVariantBits, &statsVariant[row], sizeof(statsVariantBits));
                        bool same = statsBits == statsVariantBits;
                        for(int64_t e = 0; same && e < d; ++e)
                        {
                            same = std::memcmp(&o[at(bi, hi, si, e)],
                                               &oVariant[at(bi, hi, si, e)],
                                               sizeof(T))
                                   == 0;
                        }
                        if(!same)
                        {
                            ++moved;
                            if(moved <= 8)
                            {
                                where += " h=" + std::to_string(hi) + " s=" + std::to_string(si);
                            }
                        }
                    }
                }
            }
            EXPECT_EQ(moved, 0) << "held rows whose O or LSE bits moved, first:" << where;
        }
    }
}

// A row's output bits may depend only on its own query, K and V, never on another row's scores;
// PyTorch's SDPA, every backend, keeps rows independent bit for bit. Every dual-wave object: both
// dtypes, every head dim, causal or not, and with a (zero) bias, which selects the bias objects
// (head_dim 64 and 128; vendored-kernel modification 48).
TEST(TestGpuFlydslSdpaCdnaDispatch, KeepsRowsIndependentOfTheirWave)
{
    if(!flydslShipsForThisDevice(shippedOpFor(FLYDSL_SDPA_CDNA_DUALWAVE)))
    {
        GTEST_SKIP() << "no dual-wave kernel for this device";
    }
    SdpaGraphSpec spec;
    spec.batch = 1;
    spec.heads = 2;
    spec.kvHeads = 2;
    spec.seqLenQ = 512;
    spec.seqLenKv = 512;
    spec.stats = SdpaStats::LSE;
    for(const auto dataType : {DataType::BFLOAT16, DataType::HALF})
    {
        for(const int64_t headDim : {int64_t{64}, int64_t{128}, int64_t{256}})
        {
            for(const auto mask : {SdpaMask::NONE, SdpaMask::TOP_LEFT_CAUSAL})
            {
                for(const bool withBias : {false, true})
                {
                    if(withBias && headDim == 256)
                    {
                        continue;
                    }
                    SCOPED_TRACE(std::string(dataType == DataType::HALF ? "f16" : "bf16")
                                 + " head_dim " + std::to_string(headDim)
                                 + (mask == SdpaMask::NONE ? " non-causal" : " causal")
                                 + (withBias ? " with a bias" : ""));
                    spec.dataType = dataType;
                    spec.headDim = headDim;
                    spec.mask = mask;
                    spec.withBias = withBias;
                    spec.biasDataType = dataType;
                    if(dataType == DataType::HALF)
                    {
                        expectRowsIndependentOfTheirWave<hipdnn_data_sdk::types::half>(spec);
                    }
                    else
                    {
                        expectRowsIndependentOfTheirWave<Bf16>(spec);
                    }
                }
            }
        }
    }
}

TEST(TestGpuFlydslSdpaCdnaDispatch, ServesHalfAtHeadDim128)
{
    auto spec = cdnaStandardSpec();
    spec.dataType = DataType::HALF;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

// Where the build ships head_dim 256 at all: the generic objects, and gfx950's dual-wave ones.
TEST(TestGpuFlydslSdpaCdnaDispatch, ServesHeadDim256WhereShipped)
{
    auto spec = cdnaStandardSpec();
    spec.headDim = 256;
    spec.seqLenQ = 200;
    spec.seqLenKv = 200;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

// The f16 bottom-right causal case, at the model shape.
TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, ServesHeadDim256WhereShipped)
{
    auto spec = cdnaSpec();
    spec.headDim = 256;
    spec.seqLenQ = 200;
    spec.seqLenKv = 200;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.dataType = DataType::HALF;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

// head_dim 256 on gfx950's dual-wave kernel: 4 waves of 32 rows, two KV DMAs a wave per band
// (vendored-kernel modification 43). Several KV tiles, ragged tails on both lengths, GQA, a
// batch, both dtypes, and a diagonal off zero with the LSE. Comprehensive tier only: the
// shapes take 82 s on gfx950.
void expectHeadDim256OnTheDualwaveKernel()
{
    auto spec = cdnaSpec();
    spec.headDim = 256;
    spec.batch = 2;
    spec.seqLenQ = 1000;
    spec.seqLenKv = 1000;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE, FLYDSL_SDPA_CDNA_DUALWAVE);
    spec.dataType = DataType::HALF;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.seqLenQ = 777;
    spec.seqLenKv = 777;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE, FLYDSL_SDPA_CDNA_DUALWAVE);
    spec.dataType = DataType::BFLOAT16;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    spec.seqLenQ = 300;
    spec.seqLenKv = 900;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE, FLYDSL_SDPA_CDNA_DUALWAVE);
}

// The same kernel at small shapes: one batch of 4 heads over 2 KV heads, a ragged tail on both
// lengths, bf16 non-causal, then f16 under a bottom-right causal mask (a diagonal off zero)
// with the LSE.
TEST(TestGpuFlydslSdpaCdnaDispatch, ServesHeadDim256OnTheDualwaveKernel)
{
    if(!flydslShipsForThisDevice(shippedOpFor(FLYDSL_SDPA_CDNA_DUALWAVE)))
    {
        GTEST_SKIP() << "no dual-wave kernel for this device";
    }
    auto spec = cdnaStandardSpec();
    spec.headDim = 256;
    spec.heads = 4;
    spec.kvHeads = 2;
    spec.seqLenQ = 300;
    spec.seqLenKv = 300;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE, FLYDSL_SDPA_CDNA_DUALWAVE);
    spec.dataType = DataType::HALF;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    spec.seqLenQ = 200;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE, FLYDSL_SDPA_CDNA_DUALWAVE);
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, ServesHeadDim256OnTheDualwaveKernel)
{
    expectHeadDim256OnTheDualwaveKernel();
}

/// Launches of one object on the same inputs in a determinism case: one on outputs and a
/// workspace of each repeat fill (NaN, zero, a large finite value).
constexpr int DETERMINISM_LAUNCHES = 3;

// Every object a graph admits gives the same O and LSE, bit for bit, on every launch of the
// same inputs, whatever its outputs and workspace held before: the generic and dual-wave
// kernels at the model shape and at head_dim 256 in f16 under a causal mask, the split
// decode over a long cache, whose merge reads a partial per split from the workspace, and
// the generic objects over packed sequences. The standard case runs the dual-wave shapes at
// the standard shape where the build ships the dual-wave kernel for the device; the
// comprehensive one runs them at the model shape on every device.
void expectTheSameBitsOnTheDualwaveShapes(const SdpaGraphSpec& base)
{
    auto spec = base;
    expectCdnaMatchesReference(
        spec, BF16_TOLERANCE, FLYDSL_SDPA_CDNA_DUALWAVE, DETERMINISM_LAUNCHES);

    spec.headDim = 256;
    spec.dataType = DataType::HALF;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    spec.seqLenQ = 300;
    spec.seqLenKv = 300;
    expectCdnaMatchesReference(
        spec, BF16_TOLERANCE, FLYDSL_SDPA_CDNA_DUALWAVE, DETERMINISM_LAUNCHES);
}

TEST(TestGpuFlydslSdpaCdnaDispatch, GivesTheSameBitsOnEveryLaunch)
{
    if(flydslShipsForThisDevice(shippedOpFor(FLYDSL_SDPA_CDNA_DUALWAVE)))
    {
        expectTheSameBitsOnTheDualwaveShapes(cdnaStandardSpec());
    }

    auto spec = cdnaStandardSpec();
    spec.seqLenQ = 1;
    spec.seqLenKv = 20000;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE, FLYDSL_SDPA_CDNA_DECODE, DETERMINISM_LAUNCHES);

    expectCdnaMatchesReference(
        cdnaPackedSpec(), BF16_TOLERANCE, FLYDSL_SDPA_CDNA, DETERMINISM_LAUNCHES);
}

// The dual-wave shapes and the split decode over a long cache, at the model shape.
TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, GivesTheSameBitsOnEveryLaunch)
{
    expectTheSameBitsOnTheDualwaveShapes(cdnaSpec());

    auto spec = cdnaSpec();
    spec.seqLenQ = 1;
    spec.seqLenKv = 20000;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE, FLYDSL_SDPA_CDNA_DECODE, DETERMINISM_LAUNCHES);
}

// K in BSHD and V in BHSD: the masked objects read V through its own strides.
TEST(TestGpuFlydslSdpaCdnaDispatch, ReadsVThroughItsOwnLayout)
{
    auto spec = cdnaStandardSpec();
    spec.valueLayout = SdpaLayout::BHSD;
    spec.seqLenQ = 200;
    spec.seqLenKv = 333;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    spec.headDim = 64;
    spec.mask = SdpaMask::NONE;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

// An LSE laid out [B, Sq, H], from the generic kernel and from the split decode's merge.
TEST(TestGpuFlydslSdpaCdnaDispatch, WritesTheLseThroughItsOwnStrides)
{
    auto spec = cdnaStandardSpec();
    spec.batch = 2;
    spec.seqLenQ = 200;
    spec.seqLenKv = 333;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    spec.statsSequenceMajor = true;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    spec.headDim = 64;
    spec.seqLenQ = 1;
    spec.seqLenKv = 4096;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

// A bias in a sliding window at head dims where gfx950's default is the dual-wave kernel,
// which takes no window: the generic kernel's bias objects serve it. A packed bias's rows move
// as 16-byte vectors: a key length that is a multiple of 8.
SdpaGraphSpec biasInsideASlidingWindowSpec(const SdpaGraphSpec& base)
{
    auto spec = base;
    spec.seqLenQ = 320;
    spec.seqLenKv = 320;
    spec.mask = SdpaMask::SLIDING_WINDOW;
    spec.stats = SdpaStats::LSE;
    spec.withBias = true;
    spec.biasDataType = spec.dataType;
    return spec;
}

TEST(TestGpuFlydslSdpaCdnaDispatch, AddsABiasInsideASlidingWindow)
{
    expectCdnaMatchesReference(biasInsideASlidingWindowSpec(cdnaStandardSpec()), BF16_TOLERANCE);
}

// Head dim 64, at the model shape.
TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, AddsABiasInsideASlidingWindow)
{
    auto spec = biasInsideASlidingWindowSpec(cdnaSpec());
    spec.headDim = 64;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

// The runtime scale is read from host memory at launch; one a plain object cannot take (not
// positive and normal, not finite, or past the shared 2^20 bound) is refused there. Every operand is
// bound to real device memory, so the scale is the only thing a launch can refuse, and a
// servable scale with the same buffers launches.
TEST(TestGpuFlydslSdpaCdnaDispatch, RefusesANonPositiveRuntimeScaleAtLaunch)
{
    auto spec = cdnaSpec();
    spec.scaleKind = SdpaScale::RUNTIME_TENSOR;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec), packedArchDeviceProperties());
    const auto bound = matchesGraph(FLYDSL_SDPA_CDNA, fixture.context());
    ASSERT_TRUE(bound.has_value());
    const auto candidates = stagedCdnaCandidates(fixture.context(), *bound);
    if(candidates.empty())
    {
        reportUnstaged("sdpa_cdna", "no CDNA object staged for bf16 non-causal at head_dim 128");
        return;
    }
    const auto& kernel = candidates.front();
    const auto& handler = dispatchHandler(cdnaEngineFor(kernel));
    const auto prepared = handler.prepare(fixture.context(), *bound, kernel);
    ASSERT_NE(prepared, nullptr);

    // Q, K, V and O as the spec lays them out (BSHD), and a split object's workspace.
    const auto bytesOf = [&spec](int64_t heads, int64_t sequence) {
        return static_cast<size_t>(spec.batch * heads * sequence * spec.headDim) * sizeof(uint16_t);
    };
    const std::vector<std::pair<int64_t, size_t>> operands{
        {FLYDSL_SDPA_RDNA_Q_UID, bytesOf(spec.heads, spec.seqLenQ)},
        {FLYDSL_SDPA_RDNA_K_UID, bytesOf(spec.kvHeads, spec.seqLenKv)},
        {FLYDSL_SDPA_RDNA_V_UID, bytesOf(spec.kvHeads, spec.seqLenKv)},
        {FLYDSL_SDPA_RDNA_O_UID, bytesOf(spec.heads, spec.seqLenQ)}};
    std::vector<void*> allocations;
    std::vector<hipdnnPluginDeviceBuffer_t> operandBuffers;
    for(const auto& [uid, bytes] : operands)
    {
        void* device = nullptr;
        ASSERT_EQ(hipSuccess, hipMalloc(&device, bytes));
        allocations.push_back(device);
        // Zeros: finite in bf16, so the control launch reads well-formed values.
        ASSERT_EQ(hipSuccess, hipMemset(device, 0, bytes));
        operandBuffers.push_back({uid, device});
    }
    const auto workspaceBytes = handler.workspaceBytes(fixture.context(), *bound, kernel);
    void* workspace = nullptr;
    if(workspaceBytes > 0)
    {
        ASSERT_EQ(hipSuccess, hipMalloc(&workspace, workspaceBytes));
        allocations.push_back(workspace);
    }
    const auto buffersWith = [&operandBuffers](float& scale) {
        auto buffers = operandBuffers;
        buffers.push_back({FLYDSL_SDPA_RDNA_SCALE_UID, &scale});
        return buffers;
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
        EXPECT_THROW(handler.launch(handle,
                                    *prepared,
                                    buffers.data(),
                                    static_cast<uint32_t>(buffers.size()),
                                    workspace),
                     hipdnn_plugin_sdk::HipdnnPluginException)
            << scale;
    }

    // The control: with the same buffers, a servable scale launches.
    float servable = 0.125F;
    const auto buffers = buffersWith(servable);
    EXPECT_NO_THROW(handler.launch(
        handle, *prepared, buffers.data(), static_cast<uint32_t>(buffers.size()), workspace));
    EXPECT_EQ(hipSuccess, hipDeviceSynchronize());
    for(void* allocation : allocations)
    {
        static_cast<void>(hipFree(allocation));
    }
}

TEST(TestGpuFlydslSdpaCdnaDispatch, ServesBhsdLayout)
{
    auto spec = cdnaStandardSpec();
    spec.layout = SdpaLayout::BHSD;
    spec.seqLenQ = 200;
    spec.seqLenKv = 333;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    spec.headDim = 64;
    spec.dataType = DataType::HALF;
    spec.mask = SdpaMask::NONE;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

// Q, K and V as views of one packed buffer.
SdpaGraphSpec packedQkvSpec(const SdpaGraphSpec& base)
{
    auto spec = base;
    spec.kvHeads = spec.heads;
    spec.packedQkv = true;
    spec.seqLenQ = 300;
    spec.seqLenKv = 300;
    return spec;
}

TEST(TestGpuFlydslSdpaCdnaDispatch, ServesPackedQkvViews)
{
    expectCdnaMatchesReference(packedQkvSpec(cdnaStandardSpec()), BF16_TOLERANCE);
}

// The causal views, at the model shape.
TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, ServesPackedQkvViews)
{
    auto spec = packedQkvSpec(cdnaSpec());
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaCdnaDispatch, AddsABiasPerHead)
{
    auto spec = cdnaStandardSpec();
    spec.withBias = true;
    spec.biasDataType = DataType::BFLOAT16;
    spec.batch = 2;
    spec.biasDims = {2, 8, 256, 256};
    spec.stats = SdpaStats::LSE;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

// One head dim, bf16 non-causal then f16 top-left causal over a key-broadcast bias.
void expectBiasAtHeadDim(const SdpaGraphSpec& base, int64_t headDim)
{
    SCOPED_TRACE("head_dim " + std::to_string(headDim));
    auto spec = base;
    spec.headDim = headDim;
    spec.withBias = true;
    spec.biasDataType = DataType::BFLOAT16;
    spec.seqLenQ = 200;
    spec.seqLenKv = 264;
    spec.biasDims = {1, spec.heads, 200, 264};
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.dataType = DataType::HALF;
    spec.biasDataType = DataType::HALF;
    spec.biasDims = {1, 1, 1, 264};
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaCdnaDispatch, AddsABiasAtEveryHeadDim)
{
    // The generic kernel's bias (gfx942, and gfx950 at 256), and the dual-wave one's. Head dim
    // 64 is in the comprehensive tier.
    for(const int64_t headDim : {int64_t{128}, int64_t{256}})
    {
        expectBiasAtHeadDim(cdnaStandardSpec(), headDim);
    }
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, AddsABiasAtEveryHeadDim)
{
    expectBiasAtHeadDim(cdnaSpec(), 64);
}

/// One combination of AddsABiasThatMasksWholeTilesWithNegativeInfinity on @p base.
void expectBiasThatMasksWholeTiles(const SdpaGraphSpec& base,
                                   int64_t headDim,
                                   int64_t seqLenKv,
                                   bool scaled)
{
    SCOPED_TRACE("head_dim " + std::to_string(headDim) + ", Skv " + std::to_string(seqLenKv)
                 + (scaled ? ", scaled" : ""));
    auto spec = base;
    spec.headDim = headDim;
    spec.withBias = true;
    spec.biasDataType = spec.dataType;
    spec.seqLenQ = 256;
    spec.seqLenKv = seqLenKv;
    spec.stats = SdpaStats::LSE;
    spec.biasNegativeInfinityLeadingKeys = 128;
    spec.biasNegativeInfinityRows = true;
    if(scaled)
    {
        spec.scaleKind = SdpaScale::VALUE;
        spec.scale = 1.0F / std::sqrt(static_cast<float>(headDim));
    }
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

// The standard tier's (head dim, Skv, scaled) combinations of the test below.
constexpr std::array<std::tuple<int64_t, int64_t, bool>, 2> STANDARD_BIAS_MASKS_WHOLE_TILES{
    {{64, 264, false}, {128, 384, true}}};

TEST(TestGpuFlydslSdpaCdnaDispatch, AddsABiasThatMasksWholeTilesWithNegativeInfinity)
{
    // A boolean key-padding mask cast to the bias: the first 128 keys of every row are -inf,
    // a whole KV tile at every block size, and every third row is masked on every key, so
    // it reaches no key (O 0, LSE -inf). Non-causal, where nothing else floors the running
    // max (vendored-kernel modification 28); at the default scale and at 1/sqrt(d). Skv 264
    // ends in a part tile, so the kernel's own key-padding mask meets the bias's -inf: under
    // fast math a -inf mask value was folded out of the bias build's exponent. The standard
    // case runs head dim 64 at Skv 264 unscaled and head dim 128 at Skv 384 scaled; the
    // other six combinations are in the comprehensive tier.
    for(const auto& [headDim, seqLenKv, scaled] : STANDARD_BIAS_MASKS_WHOLE_TILES)
    {
        expectBiasThatMasksWholeTiles(cdnaStandardSpec(), headDim, seqLenKv, scaled);
    }
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, AddsABiasThatMasksWholeTilesWithNegativeInfinity)
{
    for(const int64_t headDim : {int64_t{64}, int64_t{128}})
    {
        for(const int64_t seqLenKv : {int64_t{384}, int64_t{264}})
        {
            for(const bool scaled : {false, true})
            {
                const auto point = std::make_tuple(headDim, seqLenKv, scaled);
                if(std::find(STANDARD_BIAS_MASKS_WHOLE_TILES.begin(),
                             STANDARD_BIAS_MASKS_WHOLE_TILES.end(),
                             point)
                   == STANDARD_BIAS_MASKS_WHOLE_TILES.end())
                {
                    expectBiasThatMasksWholeTiles(cdnaSpec(), headDim, seqLenKv, scaled);
                }
            }
        }
    }
}

/// A padding mask's fully masked rows, as Hugging Face writes them: every third row's bias is
/// the query dtype's lowest finite value on every key, so its scores are finite and equal and
/// its softmax is uniform over the keys the causal mask leaves (O the mean of V, LSE that score
/// plus log(count)), as PyTorch and CpuFpReferenceSdpa give (vendored-kernel modification 28).
/// With the scale, the first 128 keys of every row are also -inf, leaving such a row the rest,
/// and in a causal row before them no key at all. The dual-wave kernel's bias (gfx950 at 64
/// and 128) and the generic one's. Skv 264 ends in a part tile, so the key-padding mask's keys
/// sit next to the lowest rows' keys.
void expectLowestFiniteBiasRows(int64_t headDim, int64_t seqLenKv, bool causal, bool scaled)
{
    SCOPED_TRACE("head_dim " + std::to_string(headDim) + ", Skv " + std::to_string(seqLenKv)
                 + (causal ? ", causal" : "") + (scaled ? ", scaled" : ""));
    auto spec = cdnaSpec();
    spec.headDim = headDim;
    spec.withBias = true;
    spec.biasDataType = spec.dataType;
    spec.biasMasksRows = true;
    spec.seqLenQ = 256;
    spec.seqLenKv = seqLenKv;
    spec.stats = SdpaStats::LSE;
    if(causal)
    {
        spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    }
    if(scaled)
    {
        spec.scaleKind = SdpaScale::VALUE;
        spec.scale = 1.0F / std::sqrt(static_cast<float>(headDim));
        spec.biasNegativeInfinityLeadingKeys = 128;
    }
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, AddsABiasThatMasksWholeRowsAtTheLowestFiniteValue)
{
    // The configuration that reaches every behavior at once: a part tile, the causal rows
    // that see no key, and the -inf keys beside the lowest rows. Every combination is in
    // Full/TestGpuFlydslSdpaCdnaFullTier.
    expectLowestFiniteBiasRows(128, 264, true, true);
}

TEST_P(TestGpuFlydslSdpaCdnaFullTier, AddsABiasThatMasksWholeRowsAtTheLowestFiniteValue)
{
    for(const int64_t headDim : {int64_t{64}, int64_t{128}, int64_t{256}})
    {
        for(const int64_t seqLenKv : {int64_t{384}, int64_t{264}})
        {
            for(const bool causal : {false, true})
            {
                for(const bool scaled : {false, true})
                {
                    expectLowestFiniteBiasRows(headDim, seqLenKv, causal, scaled);
                }
            }
        }
    }
}

// A bias that is a padding mask. The comprehensive case runs the bare bias at the model shape,
// the standard one the same bias with its leading keys at -inf.
SdpaGraphSpec paddingMaskBiasSpec(const SdpaGraphSpec& base)
{
    auto spec = base;
    spec.withBias = true;
    spec.batch = 2;
    spec.seqLenQ = 200;
    spec.seqLenKv = 328;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.headDim = 64;
    spec.dataType = DataType::HALF;
    spec.biasDataType = DataType::HALF;
    spec.biasDims = {2, 1, 1, 328};
    return spec;
}

TEST(TestGpuFlydslSdpaCdnaDispatch, AddsAPaddingMaskWithBottomRightCausalCrossAttention)
{
    // The mask itself: the first 40 keys of every row -inf, part of a KV tile and part of
    // each row the causal mask leaves live.
    auto spec = paddingMaskBiasSpec(cdnaStandardSpec());
    spec.biasNegativeInfinityLeadingKeys = 40;
    spec.stats = SdpaStats::LSE;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, AddsAPaddingMaskWithBottomRightCausalCrossAttention)
{
    expectCdnaMatchesReference(paddingMaskBiasSpec(cdnaSpec()), BF16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaCdnaDispatch, AddsABiasTheVectorizedObjectsCannotRead)
{
    // The strided bias objects (vendored-kernel modification 31) at one head dim, causal: an
    // f32 bias, and 334 keys at a pitch of 336. Every head dim and every bias shape are in
    // Full/TestGpuFlydslSdpaCdnaFullTier.
    auto spec = cdnaSpec();
    spec.headDim = 128;
    spec.withBias = true;
    spec.seqLenQ = 200;
    spec.seqLenKv = 264;
    spec.stats = SdpaStats::LSE;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    {
        SCOPED_TRACE("f32 per head");
        auto f32 = spec;
        f32.biasDataType = DataType::FLOAT;
        f32.biasDims = {1, 32, 200, 264};
        expectCdnaMatchesReference(f32, BF16_TOLERANCE);
    }
    {
        SCOPED_TRACE("334 keys at a pitch of 336");
        auto padded = spec;
        padded.biasDataType = DataType::BFLOAT16;
        padded.seqLenKv = 334;
        padded.biasDims = {1, 1, 200, 334};
        padded.biasStrides = {67200, 67200, 336, 1};
        expectCdnaMatchesReference(padded, BF16_TOLERANCE);
    }
}

TEST_P(TestGpuFlydslSdpaCdnaFullTier, AddsABiasTheVectorizedObjectsCannotRead)
{
    // The strided bias objects (vendored-kernel modification 31): an f32 bias, a bias
    // broadcast along the keys, rows that are not 16-byte aligned, a key length that is not a
    // multiple of 4 under a padded pitch, rows that overlap, and a bias expanded with stride
    // 0. Each at the bucket widths' exact head dims, non-causal and causal, with the LSE.
    for(const int64_t headDim : {int64_t{64}, int64_t{128}, int64_t{256}})
    {
        for(const bool causal : {false, true})
        {
            auto spec = cdnaSpec();
            spec.headDim = headDim;
            spec.withBias = true;
            spec.biasDataType = DataType::BFLOAT16;
            spec.seqLenQ = 200;
            spec.seqLenKv = 264;
            spec.stats = SdpaStats::LSE;
            if(causal)
            {
                spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
            }
            const std::string where
                = "head_dim " + std::to_string(headDim) + (causal ? ", causal" : "");
            {
                SCOPED_TRACE(where + ", f32 per head");
                auto f32 = spec;
                f32.biasDataType = DataType::FLOAT;
                f32.biasDims = {1, 32, 200, 264};
                expectCdnaMatchesReference(f32, BF16_TOLERANCE);
            }
            {
                SCOPED_TRACE(where + ", broadcast along the keys, f32 and bf16");
                auto keys = spec;
                keys.batch = 2;
                keys.biasDims = {2, 1, 200, 1};
                expectCdnaMatchesReference(keys, BF16_TOLERANCE);
                keys.biasDataType = DataType::FLOAT;
                expectCdnaMatchesReference(keys, BF16_TOLERANCE);
            }
            {
                SCOPED_TRACE(where + ", rows of 333 keys, packed");
                auto packed = spec;
                packed.seqLenKv = 333;
                packed.biasDims = {1, 1, 200, 333};
                expectCdnaMatchesReference(packed, BF16_TOLERANCE);
            }
            {
                SCOPED_TRACE(where + ", 334 keys at a pitch of 336, and rows that overlap");
                auto padded = spec;
                padded.seqLenKv = 334;
                padded.biasDims = {1, 1, 200, 334};
                padded.biasStrides = {67200, 67200, 336, 1};
                expectCdnaMatchesReference(padded, BF16_TOLERANCE);
                padded.biasStrides = {67200, 67200, 104, 1};
                expectCdnaMatchesReference(padded, BF16_TOLERANCE);
            }
            {
                SCOPED_TRACE(where + ", expanded over batch, heads and rows with stride 0");
                auto expanded = spec;
                expanded.batch = 2;
                expanded.biasDims = {2, 32, 200, 264};
                expanded.biasStrides = {264, 0, 0, 1};
                expectCdnaMatchesReference(expanded, BF16_TOLERANCE);
            }
        }
    }
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier,
       AddsAnF32BiasThatMasksWholeRowsAtItsLowestFiniteValue)
{
    // Every third row's f32 bias at -FLT_MAX and the first 128 keys -inf, causal, at one head
    // dim; every head dim, with and without the -inf keys, in Full/TestGpuFlydslSdpaCdnaFullTier.
    auto spec = cdnaSpec();
    spec.headDim = 128;
    spec.withBias = true;
    spec.biasDataType = DataType::FLOAT;
    spec.biasMasksRows = true;
    spec.biasNegativeInfinityLeadingKeys = 128;
    spec.seqLenQ = 256;
    spec.seqLenKv = 264;
    spec.stats = SdpaStats::LSE;
    spec.scaleKind = SdpaScale::VALUE;
    spec.scale = 1.0F / std::sqrt(128.0F);
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST_P(TestGpuFlydslSdpaCdnaFullTier, AddsAnF32BiasThatMasksWholeRowsAtItsLowestFiniteValue)
{
    // An f32 padding mask: every third row's bias is f32's lowest finite value (-FLT_MAX) on
    // every key, and the first 128 keys of every row -inf (every third row then reaches no key
    // in the causal case). Its scores sit at -FLT_MAX, the masked-score sentinel's value; the
    // strided objects keep their scores halved so it stays a score (modification 31): O the
    // mean of V over the live keys, LSE -FLT_MAX, as PyTorch and the RDNA kernels give.
    for(const int64_t headDim : {int64_t{64}, int64_t{128}, int64_t{256}})
    {
        for(const bool causal : {false, true})
        {
            SCOPED_TRACE("head_dim " + std::to_string(headDim) + (causal ? ", causal" : ""));
            auto spec = cdnaSpec();
            spec.headDim = headDim;
            spec.withBias = true;
            spec.biasDataType = DataType::FLOAT;
            spec.biasMasksRows = true;
            spec.seqLenQ = 256;
            spec.seqLenKv = 264;
            spec.stats = SdpaStats::LSE;
            spec.scaleKind = SdpaScale::VALUE;
            spec.scale = 1.0F / std::sqrt(static_cast<float>(headDim));
            if(causal)
            {
                spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
            }
            expectCdnaMatchesReference(spec, BF16_TOLERANCE);
            spec.biasNegativeInfinityLeadingKeys = 128;
            expectCdnaMatchesReference(spec, BF16_TOLERANCE);
        }
    }
}

TEST(TestGpuFlydslSdpaCdnaDispatch, AddsABiasAtTheBucketHeadDims)
{
    // One bucket head dim (its own bucket on gfx90a, 128's elsewhere), causal, -inf rows; every
    // bucket head dim and f16 are in Full/TestGpuFlydslSdpaCdnaFullTier.
    auto spec = cdnaSpec();
    spec.headDim = 96;
    spec.withBias = true;
    spec.biasDataType = DataType::BFLOAT16;
    spec.seqLenQ = 200;
    spec.seqLenKv = 264;
    spec.biasDims = {1, 32, 200, 264};
    spec.stats = SdpaStats::LSE;
    spec.biasNegativeInfinityRows = true;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST_P(TestGpuFlydslSdpaCdnaFullTier, AddsABiasAtTheBucketHeadDims)
{
    // Head dims no exact object serves, on the bucket bias objects: on gfx90a 96 and 160 have
    // buckets of their own, elsewhere they take the next power of two's.
    for(const int64_t headDim : {int64_t{72}, int64_t{96}, int64_t{160}, int64_t{200}})
    {
        for(const bool causal : {false, true})
        {
            SCOPED_TRACE("head_dim " + std::to_string(headDim) + (causal ? ", causal" : ""));
            auto spec = cdnaSpec();
            spec.headDim = headDim;
            spec.withBias = true;
            spec.biasDataType = DataType::BFLOAT16;
            spec.seqLenQ = 200;
            spec.seqLenKv = 264;
            spec.biasDims = {1, 32, 200, 264};
            spec.stats = SdpaStats::LSE;
            spec.biasNegativeInfinityRows = true;
            if(causal)
            {
                spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
            }
            expectCdnaMatchesReference(spec, BF16_TOLERANCE);
            spec.dataType = DataType::HALF;
            spec.biasDataType = DataType::HALF;
            spec.biasDims = {1, 1, 1, 264};
            spec.biasNegativeInfinityRows = false;
            expectCdnaMatchesReference(spec, BF16_TOLERANCE);
        }
    }
}

TEST(TestGpuFlydslSdpaCdnaDispatch, AddsABiasAndASink)
{
    // A bias and a sink together (the sink objects' bias builds), causal, at one head dim:
    // rows at the lowest finite value and -inf leading keys that leave rows keyless (O 0, LSE
    // the sink). Every head dim and the other cases are in Full/TestGpuFlydslSdpaCdnaFullTier.
    auto spec = cdnaSpec();
    spec.headDim = 64;
    spec.withBias = true;
    spec.biasDataType = DataType::BFLOAT16;
    spec.withSink = true;
    spec.seqLenQ = 200;
    spec.seqLenKv = 264;
    spec.biasDims = {1, 32, 200, 264};
    spec.stats = SdpaStats::LSE;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.biasMasksRows = true;
    spec.biasNegativeInfinityLeadingKeys = 128;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST_P(TestGpuFlydslSdpaCdnaFullTier, AddsABiasAndASink)
{
    // A bias and a sink together (the sink objects' bias builds): a per-head bias, a padding
    // mask whose rows are at the lowest finite value, -inf leading keys that leave causal
    // rows keyless (O 0, LSE the sink), and a sink far above the scores (LSE the sink).
    for(const int64_t headDim : {int64_t{64}, int64_t{128}})
    {
        for(const bool causal : {false, true})
        {
            SCOPED_TRACE("head_dim " + std::to_string(headDim) + (causal ? ", causal" : ""));
            auto spec = cdnaSpec();
            spec.headDim = headDim;
            spec.withBias = true;
            spec.biasDataType = DataType::BFLOAT16;
            spec.withSink = true;
            spec.seqLenQ = 200;
            spec.seqLenKv = 264;
            spec.biasDims = {1, 32, 200, 264};
            spec.stats = SdpaStats::LSE;
            if(causal)
            {
                spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
            }
            expectCdnaMatchesReference(spec, BF16_TOLERANCE);
            spec.biasMasksRows = true;
            spec.biasNegativeInfinityLeadingKeys = 128;
            expectCdnaMatchesReference(spec, BF16_TOLERANCE);
            spec.biasMasksRows = false;
            spec.biasNegativeInfinityLeadingKeys = 0;
            spec.sinkValue = 200.0F;
            expectCdnaMatchesReference(spec, BF16_TOLERANCE);
        }
    }
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, AddsABiasTheVectorizedObjectsCannotReadWithASink)
{
    // An f32 bias with a sink on the strided sink-and-bias objects, causal, at one head dim:
    // rows at f32's lowest finite value and -inf leading keys that leave rows keyless. Every
    // head dim and the other cases are in Full/TestGpuFlydslSdpaCdnaFullTier.
    auto spec = cdnaSpec();
    spec.headDim = 64;
    spec.withBias = true;
    spec.biasDataType = DataType::FLOAT;
    spec.withSink = true;
    spec.seqLenQ = 200;
    spec.seqLenKv = 261;
    spec.biasDims = {1, 32, 200, 261};
    spec.stats = SdpaStats::LSE;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.biasMasksRows = true;
    spec.biasNegativeInfinityLeadingKeys = 128;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST_P(TestGpuFlydslSdpaCdnaFullTier, AddsABiasTheVectorizedObjectsCannotReadWithASink)
{
    // f32 and key-broadcast biases with a sink, on the strided sink-and-bias objects
    // (COVERAGE.md section 7.5 item 16): rows at f32's lowest finite value average V over
    // their keys with the sink in the denominator; -inf leading keys leave causal rows keyless
    // (O 0, LSE the sink); and a sink far above the scores (LSE the sink).
    for(const int64_t headDim : {int64_t{64}, int64_t{128}})
    {
        for(const bool causal : {false, true})
        {
            SCOPED_TRACE("head_dim " + std::to_string(headDim) + (causal ? ", causal" : ""));
            auto spec = cdnaSpec();
            spec.headDim = headDim;
            spec.withBias = true;
            spec.biasDataType = DataType::FLOAT;
            spec.withSink = true;
            spec.seqLenQ = 200;
            spec.seqLenKv = 261;
            spec.biasDims = {1, 32, 200, 261};
            spec.stats = SdpaStats::LSE;
            if(causal)
            {
                spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
            }
            expectCdnaMatchesReference(spec, BF16_TOLERANCE);
            spec.biasMasksRows = true;
            spec.biasNegativeInfinityLeadingKeys = 128;
            expectCdnaMatchesReference(spec, BF16_TOLERANCE);
            spec.biasMasksRows = false;
            spec.biasNegativeInfinityLeadingKeys = 0;
            spec.sinkValue = 200.0F;
            expectCdnaMatchesReference(spec, BF16_TOLERANCE);
            // Broadcast along the keys, in the query's dtype.
            spec.sinkValue.reset();
            spec.biasDataType = DataType::BFLOAT16;
            spec.biasDims = {1, 32, 200, 1};
            expectCdnaMatchesReference(spec, BF16_TOLERANCE);
        }
    }
}

TEST_P(TestGpuFlydslSdpaCdnaFullTier, LongerSequenceMatchesTheReference)
{
    auto spec = cdnaSpec();
    spec.seqLenQ = 1024;
    spec.seqLenKv = 1024;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

// Padding (vendored-kernel modification 32): each batch's own lengths, rows past a batch's
// query length O = 0 and LSE = -inf, keys past its key length never read. Every staged object
// the matchers admit runs, the generic prefill and split decode objects alike.

/// A padded GQA graph over three batches: whole, cut inside a query tile, and empty.
SdpaGraphSpec paddedGpuSpec()
{
    auto spec = cdnaSpec();
    spec.batch = 3;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 300;
    spec.seqLenKv = 300;
    spec.stats = SdpaStats::LSE;
    setPadding(spec, {300, 129, 0}, {300, 63, 200});
    return spec;
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, PadsEachBatchToItsOwnLengths)
{
    expectCdnaMatchesReference(paddedGpuSpec(), BF16_TOLERANCE);
    // In f16, and BHSD.
    auto spec = paddedGpuSpec();
    spec.dataType = DataType::HALF;
    spec.layout = SdpaLayout::BHSD;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaCdnaDispatch, GivesABatchWithNoKeysRowsNoKeyReaches)
{
    // With no mask and no bias a row's sum is never 0 dense; a padded batch with no keys
    // makes it 0, and its rows must come out O = 0, LSE = -inf, not 0 * inf.
    auto spec = paddedGpuSpec();
    spec.seqLensQ = {300, 17, 300};
    spec.seqLensKv = {0, 300, 1};
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

// A batch with more queries than keys and one with fewer; a bottom-right diagonal sits at each
// batch's own Skv_b - Sq_b, and so does its window.
SdpaGraphSpec paddedDiagonalsSpec()
{
    auto spec = paddedGpuSpec();
    spec.seqLensQ = {200, 64, 300};
    spec.seqLensKv = {100, 256, 300};
    return spec;
}

// A top-left diagonal alone, and a bottom-right one with a window.
TEST(TestGpuFlydslSdpaCdnaDispatch, PadsEveryMaskAtEachBatchsOwnDiagonal)
{
    auto spec = paddedDiagonalsSpec();
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.leftBound = 40;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

// The other two corner and window pairs, and a band right of the diagonal.
TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, PadsEveryMaskAtEachBatchsOwnDiagonal)
{
    auto spec = paddedDiagonalsSpec();
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.leftBound = 40;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.leftBound.reset();
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.rightBound = 50;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, PadsWithABiasAndASink)
{
    // A padded row's LSE is -inf even beside a sink, and a batch with no keys is keyless (LSE
    // the sink); then a bias the vectorized objects read over key lengths no multiple of 4,
    // with a sink. The other biases are in Full/TestGpuFlydslSdpaCdnaFullTier.
    auto spec = paddedGpuSpec();
    spec.seqLensKv = {300, 0, 200};
    spec.seqLensQ = {300, 129, 100};
    spec.withSink = true;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    spec.withBias = true;
    spec.biasDataType = spec.dataType;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.seqLenKv = 296;
    spec.seqLensQ = {300, 129, 7};
    spec.seqLensKv = {63, 61, 296};
    spec.headDim = 64;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST_P(TestGpuFlydslSdpaCdnaFullTier, PadsWithABiasAndASink)
{
    // A padded row's LSE is -inf even beside a sink; a row of a batch with no keys is keyless,
    // so its LSE is the sink.
    auto spec = paddedGpuSpec();
    spec.seqLensKv = {300, 0, 200};
    spec.seqLensQ = {300, 129, 100};
    spec.withSink = true;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    spec.withSink = false;
    spec.withBias = true;
    spec.biasDataType = spec.dataType;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    // An f32 bias, which the objects that read it one key at a time serve (modification 31).
    spec.biasDataType = DataType::FLOAT;
    spec.withSink = false;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    // A bias the vectorized objects read (a row pitch of 296), over batches whose key lengths
    // are no multiple of 4 and that have more queries than keys: the last real row's final keys
    // keep their bias on the vectorized objects (vendored-kernel modification 37) and on the
    // strided ones. With a sink too.
    spec.seqLenKv = 296;
    spec.biasDataType = spec.dataType;
    spec.seqLensQ = {300, 129, 7};
    spec.seqLensKv = {63, 61, 296};
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    spec.headDim = 64;
    spec.withSink = true;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaCdnaDispatch, PadsWithABiasAtEveryKeyLengthModuloTheVectorRuns)
{
    // Under padding the vectorized bias objects read the last real row's bias up to the
    // launch's key length (vendored-kernel modification 37): one batch per key length mod 4,
    // bottom-right, a bias that is NaN past each batch's keys. Every length set, head dim,
    // mask and edge row is in Full/TestGpuFlydslSdpaCdnaFullTier.
    auto spec = cdnaSpec();
    spec.batch = 4;
    spec.heads = 4;
    spec.kvHeads = 2;
    spec.headDim = 128;
    spec.seqLenQ = 160;
    spec.seqLenKv = 296;
    spec.stats = SdpaStats::LSE;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.withBias = true;
    spec.biasDataType = spec.dataType;
    spec.biasDims = {4, 4, 160, 296};
    spec.biasNanPastKeys = true;
    setPadding(spec, {129, 70, 160, 3}, {61, 62, 63, 64});
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST_P(TestGpuFlydslSdpaCdnaFullTier, PadsWithABiasAtEveryKeyLengthModuloTheVectorRuns)
{
    // Under padding the vectorized bias objects read the last real row's bias up to the
    // launch's key length (vendored-kernel modification 37). Before it that row's final 4-key
    // run straddled the batch's bias view and read as zero whenever the batch's key length was
    // no multiple of 4. Here: every key length mod 4 and mod 8, more queries than keys, keys
    // across a KV tile, a bias of its own per batch that is NaN past each batch's keys (masked
    // whatever it holds there), and rows at the lowest finite value, -inf and NaN. Every staged
    // object the matcher admits runs (vectorized and strided), against the harness's reference
    // and, but for NaN rows, hipDNN's CPU reference.
    auto spec = cdnaSpec();
    spec.batch = 4;
    spec.heads = 4;
    spec.kvHeads = 2;
    spec.seqLenQ = 160;
    spec.seqLenKv = 296;
    spec.stats = SdpaStats::LSE;
    spec.withBias = true;
    spec.biasDataType = spec.dataType;
    spec.biasDims = {4, 4, 160, 296};
    spec.biasNanPastKeys = true;
    struct Lengths
    {
        std::vector<int32_t> q;
        std::vector<int32_t> kv;
    };
    const std::array<Lengths, 3> lengthSets{Lengths{{129, 70, 160, 3}, {57, 58, 59, 60}},
                                            Lengths{{129, 70, 160, 3}, {61, 62, 63, 64}},
                                            Lengths{{160, 1, 100, 159}, {293, 294, 295, 133}}};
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
                expectCdnaMatchesReference(spec, BF16_TOLERANCE);
            }
        }
    }
    auto edge = spec;
    edge.headDim = 128;
    setPadding(edge, lengthSets[1].q, lengthSets[1].kv);
    for(const auto mask : {SdpaMask::TOP_LEFT_CAUSAL, SdpaMask::BOTTOM_RIGHT_CAUSAL})
    {
        edge.mask = mask;
        {
            SCOPED_TRACE("rows at the lowest finite value, -inf leading keys");
            auto rows = edge;
            rows.biasMasksRows = true;
            rows.biasNegativeInfinityLeadingKeys = 40;
            expectCdnaMatchesReference(rows, BF16_TOLERANCE);
        }
        {
            SCOPED_TRACE("-inf rows");
            auto rows = edge;
            rows.biasNegativeInfinityRows = true;
            expectCdnaMatchesReference(rows, BF16_TOLERANCE);
        }
        {
            SCOPED_TRACE("NaN rows");
            auto rows = edge;
            rows.biasNanRows = true;
            expectCdnaMatchesReference(rows, BF16_TOLERANCE);
        }
    }
    {
        // The bucket objects, f16, and a sink (the vectorized sink-and-bias objects).
        SCOPED_TRACE("head_dim 80, f16");
        auto bucket = edge;
        bucket.headDim = 80;
        bucket.dataType = DataType::HALF;
        bucket.biasDataType = DataType::HALF;
        expectCdnaMatchesReference(bucket, BF16_TOLERANCE);
        SCOPED_TRACE("a sink");
        auto sink = edge;
        sink.headDim = 64;
        sink.withSink = true;
        sink.biasMasksRows = true;
        expectCdnaMatchesReference(sink, BF16_TOLERANCE);
        SCOPED_TRACE("head_dim 256");
        auto wide = edge;
        wide.headDim = 256;
        expectCdnaMatchesReference(wide, BF16_TOLERANCE);
    }
}

TEST(TestGpuFlydslSdpaCdnaDispatch, AddsAFloatSink)
{
    // A FLOAT sink (vendored-kernel modification 36), rank 1, and rank 4 over rows no key
    // reaches (LSE = the sink's f32 bits), against the harness's reference and hipDNN's CPU
    // reference. The other cases are in Full/TestGpuFlydslSdpaCdnaFullTier.
    auto spec = cdnaSpec();
    spec.headDim = 64;
    spec.heads = 16;
    spec.kvHeads = 2;
    spec.withSink = true;
    spec.stats = SdpaStats::LSE;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.seqLenQ = 300;
    spec.seqLenKv = 300;
    {
        SCOPED_TRACE("rank 1");
        expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    }
    {
        SCOPED_TRACE("rank 4, rows no key reaches");
        auto rank4 = spec;
        rank4.sinkRank4 = true;
        rank4.seqLenKv = 64;
        expectCdnaMatchesReference(rank4, BF16_TOLERANCE);
    }
}

TEST(TestGpuFlydslSdpaCdnaDispatch, AddsASixteenBitSinkInTheQueryDtype)
{
    // A BFLOAT16 or HALF sink equal to the query's dtype (vendored-kernel modification 41's
    // sink_on 1), rank 1 with a bf16 query and rank 4 over rows no key reaches (LSE = the
    // sink, widened exactly) with an f16 query, then with a bias and padding; against the
    // harness's reference and hipDNN's CPU reference. The FLOAT sink's cases are above.
    auto spec = cdnaSpec();
    spec.headDim = 64;
    spec.heads = 16;
    spec.kvHeads = 2;
    spec.withSink = true;
    spec.sinkDataType = spec.dataType;
    spec.stats = SdpaStats::LSE;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.seqLenQ = 300;
    spec.seqLenKv = 300;
    {
        SCOPED_TRACE("bf16 query and sink, rank 1");
        expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    }
    {
        SCOPED_TRACE("f16 query and sink, rank 4, rows no key reaches");
        auto rank4 = spec;
        rank4.dataType = DataType::HALF;
        rank4.sinkDataType = DataType::HALF;
        rank4.sinkRank4 = true;
        rank4.seqLenKv = 64;
        expectCdnaMatchesReference(rank4, BF16_TOLERANCE);
    }
    {
        SCOPED_TRACE("a bias and a sink far above the scores, padding");
        auto biased = spec;
        biased.withBias = true;
        biased.biasMasksRows = true;
        biased.sinkValue = 6.0e4F;
        biased.seqLenQ = 96;
        biased.seqLenKv = 96;
        setPadding(biased, {96, 33, 5}, {64, 96, 17});
        expectCdnaMatchesReference(biased, BF16_TOLERANCE);
    }
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, AddsAFloatSinkWithEitherQueryDtypeABiasAndPadding)
{
    // A FLOAT sink (vendored-kernel modification 36) with a bf16 query, rank 1, and an f16
    // query, rank 4 over rows no key reaches (LSE = the sink's f32 bits), then with a bias and
    // a sink far above the scores, and padding; against the harness's reference and hipDNN's
    // CPU reference.
    auto spec = cdnaSpec();
    spec.headDim = 64;
    spec.heads = 16;
    spec.kvHeads = 2;
    spec.withSink = true;
    spec.stats = SdpaStats::LSE;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.seqLenQ = 300;
    spec.seqLenKv = 300;
    {
        SCOPED_TRACE("bf16 query, rank 1");
        expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    }
    {
        SCOPED_TRACE("f16 query, rank 4, rows no key reaches");
        auto rank4 = spec;
        rank4.dataType = DataType::HALF;
        rank4.sinkRank4 = true;
        rank4.seqLenKv = 64;
        expectCdnaMatchesReference(rank4, BF16_TOLERANCE);
    }
    {
        SCOPED_TRACE("a bias and a sink far above the scores, padding");
        auto biased = spec;
        biased.withBias = true;
        biased.biasMasksRows = true;
        biased.sinkValue = 6.0e4F;
        biased.seqLenQ = 96;
        biased.seqLenKv = 96;
        setPadding(biased, {96, 33, 5}, {64, 96, 17});
        expectCdnaMatchesReference(biased, BF16_TOLERANCE);
    }
}

/// A FLOAT sink, cuDNN's and hipDNN's dtype (SEM-022; vendored-kernel modification 36), on the
/// CDNA sink objects, against the harness's reference and hipDNN's CPU reference: rank 1 and
/// rank 4, rows no key reaches (LSE = the sink's widened bits), a sink
/// far above the scores, a sink of -inf, decode split across workgroups (the merge reads it), a
/// bias the vectorized objects read and an f32 one only the strided objects do, and padding.
void expectCdnaFloatSinksMatchTheReference()
{
    auto spec = cdnaSpec();
    spec.headDim = 64;
    spec.heads = 16;
    spec.kvHeads = 2;
    spec.withSink = true;
    spec.stats = SdpaStats::LSE;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.seqLenQ = 300;
    spec.seqLenKv = 300;
    {
        SCOPED_TRACE("rank 1");
        expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    }
    {
        SCOPED_TRACE("rank 4, f16, head_dim 128, rows no key reaches");
        auto rank4 = spec;
        rank4.sinkRank4 = true;
        rank4.dataType = DataType::HALF;
        rank4.headDim = 128;
        rank4.seqLenKv = 64;
        expectCdnaMatchesReference(rank4, BF16_TOLERANCE);
        SCOPED_TRACE("a sink of -inf");
        rank4.sinkNegativeInfinity = true;
        expectCdnaMatchesReference(rank4, BF16_TOLERANCE);
    }
    {
        // 200 + 2^-7: bf16 and f16 both round it to 200, past the LSE's tolerance.
        SCOPED_TRACE("a sink far above the scores");
        auto highSink = spec;
        highSink.sinkValue = 200.0078125F;
        expectCdnaMatchesReference(highSink, BF16_TOLERANCE);
    }
    {
        SCOPED_TRACE("decode split across workgroups");
        auto step = spec;
        step.seqLenQ = 1;
        step.seqLenKv = 20000;
        expectCdnaMatchesReference(step, BF16_TOLERANCE);
    }
    for(const int64_t headDim : {int64_t{64}, int64_t{128}})
    {
        SCOPED_TRACE("a bias and a sink, head_dim " + std::to_string(headDim));
        auto biased = cdnaSpec();
        biased.headDim = headDim;
        biased.withBias = true;
        biased.biasDataType = DataType::BFLOAT16;
        biased.withSink = true;
        biased.seqLenQ = 200;
        biased.seqLenKv = 264;
        biased.biasDims = {1, 32, 200, 264};
        biased.stats = SdpaStats::LSE;
        biased.mask = SdpaMask::TOP_LEFT_CAUSAL;
        biased.biasMasksRows = true;
        biased.biasNegativeInfinityLeadingKeys = 128;
        expectCdnaMatchesReference(biased, BF16_TOLERANCE);
        // An f32 bias: the strided sink-and-bias objects (modification 31).
        biased.biasDataType = DataType::FLOAT;
        biased.biasMasksRows = false;
        biased.biasNegativeInfinityLeadingKeys = 0;
        // Far above every score.
        biased.sinkValue = 1.0e30F;
        expectCdnaMatchesReference(biased, BF16_TOLERANCE);
    }
    {
        // A padded row's LSE is -inf beside a sink; a batch with no keys is keyless, LSE the sink.
        SCOPED_TRACE("padding");
        auto padded = paddedGpuSpec();
        padded.seqLensKv = {300, 0, 200};
        padded.seqLensQ = {300, 129, 100};
        padded.withSink = true;
        expectCdnaMatchesReference(padded, BF16_TOLERANCE);
    }
}

TEST_P(TestGpuFlydslSdpaCdnaFullTier, AddsAFloatSink)
{
    expectCdnaFloatSinksMatchTheReference();
}

TEST(TestGpuFlydslSdpaCdnaDispatch, PadsAtABucketHeadDim)
{
    auto spec = paddedGpuSpec();
    spec.headDim = 80;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

// Batched decode over caches of different lengths, the main inference use of padding: a long
// one (many splits, so the merge runs), a one-key one, an empty one, and a batch with no query.
SdpaGraphSpec paddedSplitKeysDecodeSpec(SdpaGraphSpec spec)
{
    spec.batch = 4;
    spec.seqLenQ = 1;
    spec.seqLenKv = 4096;
    spec.stats = SdpaStats::LSE;
    setPadding(spec, {1, 1, 0, 1}, {4096, 1, 300, 0});
    return spec;
}

TEST(TestGpuFlydslSdpaCdnaDispatch, DecodesPaddedBatchesWithSplitKeys)
{
    auto spec = paddedSplitKeysDecodeSpec(cdnaStandardSpec());
    spec.mask = SdpaMask::NONE;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE, FLYDSL_SDPA_CDNA_DECODE);
    // A multi-token step, and a sink, under a bottom-right causal mask.
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.seqLenQ = 5;
    spec.seqLensQ = {5, 2, 0, 5};
    spec.withSink = true;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE, FLYDSL_SDPA_CDNA_DECODE);
}

// The single-token step under a bottom-right causal mask, at the model shape.
TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, DecodesPaddedBatchesWithSplitKeys)
{
    auto spec = paddedSplitKeysDecodeSpec(cdnaSpec());
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE, FLYDSL_SDPA_CDNA_DECODE);
}

TEST(TestGpuFlydslSdpaCdnaDispatch, ClampsLengthsOutsideTheSequence)
{
    // As hipDNN's GPU reference clamps them: to [0, S].
    auto spec = paddedGpuSpec();
    spec.seqLensQ = {1000, -5, 150};
    spec.seqLensKv = {-1, 999, 150};
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, KeepsANanRowNanBesidePaddedRows)
{
    // A NaN row in a query tile that also holds padded rows: the NaN row's O and LSE stay
    // NaN and the padded rows are O = 0, LSE = -inf (the padded rows' stores must not fold
    // into the no-keys test, which fast math would make NaN-blind), at both corners and
    // with no mask, and in a decode whose merge fills a padded batch.
    auto spec = paddedGpuSpec();
    spec.seqLensQ = {300, 140, 0};
    spec.queryNanPosition = 130;
    for(const auto mask :
        {SdpaMask::NONE, SdpaMask::TOP_LEFT_CAUSAL, SdpaMask::BOTTOM_RIGHT_CAUSAL})
    {
        spec.mask = mask;
        expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    }
    spec.withSink = true;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);

    auto decode = cdnaSpec();
    decode.batch = 3;
    decode.seqLenQ = 1;
    decode.seqLenKv = 4096;
    decode.stats = SdpaStats::LSE;
    decode.keyNanPosition = 5;
    setPadding(decode, {1, 0, 1}, {4096, 4096, 3});
    expectCdnaMatchesReference(decode, BF16_TOLERANCE, FLYDSL_SDPA_CDNA_DECODE);
}

// Dropout (vendored-kernel modification 33): the mask AOTriton (0.14.1 on) and the aiw objects
// draw, bit for bit, checked against the test-local oracle (FlydslSdpaPhiloxOracle.hpp).

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, DropsTheOraclesMaskBitForBit)
{
    // The aiw objects' own cases (TestGpuFlydslSdpaAiwDispatch.DropsTheOraclesMaskBitForBit),
    // the same graphs, seed and offset: both families must draw this one mask.
    struct Case
    {
        int64_t headDim;
        SdpaMask mask;
        float p;
    };
    for(const auto& c : {Case{64, SdpaMask::NONE, 0.25F},
                         Case{128, SdpaMask::TOP_LEFT_CAUSAL, 0.1F},
                         Case{256, SdpaMask::NONE, 0.5F}})
    {
        SCOPED_TRACE("head_dim " + std::to_string(c.headDim));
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
        expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    }
}

TEST(TestGpuFlydslSdpaCdnaDispatch, DropsWithABias)
{
    // The dropout objects' bias builds: the mask bit for bit through O (Q zero, V the
    // identity), then under padding with a bias that is NaN past each batch's keys, through O
    // and the RNG dump. Every head dim, the full output and the edge rows are in
    // Full/TestGpuFlydslSdpaCdnaFullTier.
    auto mask = cdnaSpec();
    mask.heads = 8;
    mask.kvHeads = 2;
    mask.seqLenQ = 64;
    mask.seqLenKv = 128;
    mask.withBias = true;
    mask.biasDataType = DataType::BFLOAT16;
    mask.biasDims = {1, 1, 64, 128};
    mask.exposeDropoutMask = true;
    setDropout(mask, 0.3F, 99U, 7U);
    {
        SCOPED_TRACE("the mask through O");
        expectCdnaMatchesReference(mask, BF16_TOLERANCE);
    }
    mask.batch = 3;
    mask.biasDims = {3, 8, 64, 128};
    mask.biasNanPastKeys = true;
    mask.withRngDump = true;
    setPadding(mask, {64, 33, 0}, {127, 61, 128});
    {
        SCOPED_TRACE("under padding, the mask through O and the RNG dump");
        expectCdnaMatchesReference(mask, BF16_TOLERANCE);
    }
}

TEST_P(TestGpuFlydslSdpaCdnaFullTier, DropsWithABias)
{
    // The dropout objects' bias builds: the bias added to the scores, the mask drawn after the
    // softmax's sum (the LSE undropped, the bias in it). A per-head bias, a padding mask whose
    // rows are at the lowest finite value, -inf leading keys that leave causal rows keyless;
    // and the mask bit for bit through O (Q zero, V the identity).
    for(const int64_t headDim : {int64_t{64}, int64_t{128}, int64_t{256}})
    {
        for(const bool causal : {false, true})
        {
            SCOPED_TRACE("head_dim " + std::to_string(headDim) + (causal ? ", causal" : ""));
            auto spec = cdnaSpec();
            spec.headDim = headDim;
            spec.heads = 8;
            spec.kvHeads = 2;
            spec.seqLenQ = 200;
            spec.seqLenKv = 264;
            spec.withBias = true;
            spec.biasDataType = DataType::BFLOAT16;
            spec.biasDims = {1, 8, 200, 264};
            spec.stats = SdpaStats::LSE;
            spec.mask = causal ? SdpaMask::TOP_LEFT_CAUSAL : SdpaMask::NONE;
            setDropout(spec, 0.1F, 1234U, 77U);
            expectCdnaMatchesReference(spec, BF16_TOLERANCE);
            spec.biasMasksRows = true;
            spec.biasNegativeInfinityLeadingKeys = 128;
            expectCdnaMatchesReference(spec, BF16_TOLERANCE);
        }
    }
    auto mask = cdnaSpec();
    mask.heads = 8;
    mask.kvHeads = 2;
    mask.seqLenQ = 64;
    mask.seqLenKv = 128;
    mask.withBias = true;
    mask.biasDataType = DataType::BFLOAT16;
    mask.biasDims = {1, 1, 64, 128};
    mask.exposeDropoutMask = true;
    setDropout(mask, 0.3F, 99U, 7U);
    {
        SCOPED_TRACE("the mask through O");
        expectCdnaMatchesReference(mask, BF16_TOLERANCE);
    }
    // Under padding (vendored-kernel modification 37): key lengths no multiple of 4, a batch
    // with more queries than keys, one with no query, a bias of its own per batch that is NaN
    // past each batch's keys; the full output, then the mask bit for bit through O and the RNG
    // dump.
    auto padded = cdnaSpec();
    padded.batch = 3;
    padded.heads = 8;
    padded.kvHeads = 2;
    padded.seqLenQ = 300;
    padded.seqLenKv = 296;
    padded.withBias = true;
    padded.biasDataType = DataType::BFLOAT16;
    padded.biasDims = {3, 8, 300, 296};
    padded.biasNanPastKeys = true;
    padded.stats = SdpaStats::LSE;
    padded.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    setPadding(padded, {300, 129, 0}, {295, 63, 200});
    setDropout(padded, 0.1F, 1234U, 77U);
    {
        SCOPED_TRACE("under padding");
        expectCdnaMatchesReference(padded, BF16_TOLERANCE);
        padded.mask = SdpaMask::NONE;
        padded.headDim = 64;
        padded.biasMasksRows = true;
        expectCdnaMatchesReference(padded, BF16_TOLERANCE);
    }
    auto paddedMask = mask;
    paddedMask.batch = 3;
    paddedMask.biasDims = {3, 8, 64, 128};
    paddedMask.biasNanPastKeys = true;
    paddedMask.withRngDump = true;
    setPadding(paddedMask, {64, 33, 0}, {127, 61, 128});
    {
        SCOPED_TRACE("under padding, the mask through O and the RNG dump");
        expectCdnaMatchesReference(paddedMask, BF16_TOLERANCE);
    }
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, DropsWithTheUndroppedLse)
{
    // GQA, a key length that is no multiple of 4 or of the KV tile, more queries than one
    // tile, both dtypes; the LSE is the undropped one.
    auto spec = cdnaSpec();
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 300;
    spec.seqLenKv = 270;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    setDropout(spec, 0.2F, 42U, 5U);
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    spec.mask = SdpaMask::NONE;
    spec.seqLenKv = 301;
    spec.headDim = 64;
    spec.layout = SdpaLayout::BHSD;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    spec.dataType = DataType::HALF;
    spec.headDim = 256;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaCdnaDispatch, DropsWithASeedAndOffsetGivenByValue)
{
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
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    // INT32 by value: widened on the host to the same counter.
    spec.dropoutSeed = 77U;
    spec.dropoutSeedDataType = DataType::INT32;
    spec.dropoutOffsetDataType = DataType::INT32;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    // One by value and one on the device.
    spec.dropoutSeedDataType = DataType::INT64;
    spec.dropoutOffsetDataType = DataType::INT64;
    spec.passByValueTensors.erase(FLYDSL_SDPA_RDNA_DROPOUT_SEED_UID);
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaCdnaDispatch, WritesTheRngDumpItApplied)
{
    // The aiw and RDNA cases' graphs, seed and offset (TestGpuFlydslSdpa*Dispatch.
    // WritesTheRngDumpItApplied): every family must write this one mask. Keys not a multiple
    // of 4, masked keys, GQA, a seed past 32 bits and an offset into the counter's high word.
    struct Case
    {
        int64_t headDim;
        SdpaMask mask;
        int64_t seqLenKv;
        float p;
    };
    for(const auto& c :
        {Case{64, SdpaMask::NONE, 70, 0.25F}, Case{128, SdpaMask::TOP_LEFT_CAUSAL, 96, 0.1F}})
    {
        SCOPED_TRACE("head_dim " + std::to_string(c.headDim));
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
        expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    }
    // Under padding: the raw bit at padded rows and at keys past a batch's length too, the
    // dense graph's mask; the seed and offset given by value.
    SdpaGraphSpec padded;
    padded.dataType = DataType::HALF;
    padded.batch = 3;
    padded.heads = 3;
    padded.kvHeads = 3;
    padded.headDim = 128;
    padded.seqLenQ = 50;
    padded.seqLenKv = 64;
    padded.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    padded.stats = SdpaStats::LSE;
    setDropoutWithRngDump(padded, 0.3F, 42U, 5U);
    setPadding(padded, {50, 17, 0}, {64, 30, 64});
    padded.passByValueTensors.insert(FLYDSL_SDPA_RDNA_DROPOUT_SEED_UID);
    padded.passByValueTensors.insert(FLYDSL_SDPA_RDNA_DROPOUT_OFFSET_UID);
    expectCdnaMatchesReference(padded, BF16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaCdnaDispatch, DropsTheDenseMaskUnderPadding)
{
    // A padded batch draws its mask at the graph's declared extents, so its real rows'
    // bits are the dense graph's (read off O bit for bit, Q zero and V the identity), and
    // its padded rows are O = 0, LSE = -inf.
    SdpaGraphSpec spec;
    spec.dataType = DataType::HALF;
    spec.batch = 3;
    spec.heads = 3;
    spec.kvHeads = 3;
    spec.headDim = 128;
    spec.seqLenQ = 150;
    spec.seqLenKv = 128;
    spec.stats = SdpaStats::LSE;
    setDropout(spec, 0.25F, 0x0123456789ABCDEFULL, (uint64_t{1} << 32) - 7);
    setPadding(spec, {150, 77, 0}, {128, 50, 128});
    spec.exposeDropoutMask = true;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaCdnaDispatch, WritesTheCrossFamilyPaddedRngDump)
{
    // The graph the RDNA and aiw suites run under this name: the same dump on every family.
    expectCdnaMatchesReference(crossFamilyPaddedDropoutSpec(), BF16_TOLERANCE);
}

// Packed (THD) sequences that drop (packedDropoutSpecs, the case list every family runs): each
// sequence draws at the graph's extents and at positions within it (AOTriton's varlen
// counters), so its mask and its dump are the dense graph's. Compact and with per-batch
// lengths; O and the undropped LSE against the per-sequence oracle, the mask read off O
// bit for bit, the dump against the oracle with hipDNN's keep-rate check. The standard case
// runs the unmasked bit-for-bit mask and the bottom-right GQA case with the undropped LSE.
TEST(TestGpuFlydslSdpaCdnaDispatch, DropsPackedSequencesWithTheDenseMask)
{
    const std::string maskBitForBit
        = "MaskBitForBit" + std::to_string(static_cast<int>(SdpaMask::NONE));
    int ran = 0;
    for(const auto& [name, spec] : packedDropoutSpecs(true))
    {
        if(name != maskBitForBit && name != "GqaBottomRightWithTheUndroppedLse")
        {
            continue;
        }
        SCOPED_TRACE(name);
        expectCdnaMatchesReference(spec, BF16_TOLERANCE);
        ++ran;
    }
    EXPECT_EQ(ran, 2);
}

// Every case of packedDropoutSpecs, the ones the standard case leaves included.
TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, DropsPackedSequencesWithTheDenseMask)
{
    for(const auto& [name, spec] : packedDropoutSpecs(true))
    {
        SCOPED_TRACE(name);
        expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    }
}

// The same cases in f32 (packedF32DropoutSpecs), on the f32 dropout objects (modification 35).
TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, DropsF32PackedSequencesWithTheDenseMask)
{
    for(const auto& [name, spec] : packedF32DropoutSpecs(true))
    {
        SCOPED_TRACE(name);
        expectCdnaMatchesReference(spec, F32_TOLERANCE);
    }
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, DropsUnderPaddingWithTheUndroppedLse)
{
    // The full output and the undropped LSE of a padded, dropping GQA graph, a batch
    // with no keys and one with no queries among them, and lengths without padding_mask.
    auto spec = paddedGpuSpec();
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    setDropout(spec, 0.2F, 42U, 5U);
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    spec.seqLensKv = {0, 300, 199};
    spec.mask = SdpaMask::NONE;
    spec.headDim = 64;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    spec.paddingMask = false;
    spec.dataType = DataType::HALF;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaCdnaDispatch, ComputesTheUndroppedResultAtProbabilityZero)
{
    auto spec = cdnaSpec();
    spec.seqLenQ = 200;
    spec.seqLenKv = 200;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.stats = SdpaStats::LSE;
    setDropout(spec, 0.0F);
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaCdnaDispatch, PadsWithoutThePaddingMask)
{
    // Lengths without padding_mask are padding too (hipDNN's references' SEM-008).
    auto spec = paddedGpuSpec();
    spec.paddingMask = false;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

/// Packed (THD; vendored-kernel modification 34): sequences of lengths full, odd and 0 end
/// to end, GQA, the LSE packed alike; the harness packs the dense values token-major and
/// checks no store reaches past the last sequence.
SdpaGraphSpec packedGpuSpec()
{
    auto spec = cdnaSpec();
    spec.batch = 3;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 300;
    spec.seqLenKv = 300;
    spec.stats = SdpaStats::LSE;
    setPacked(spec, {300, 129, 0}, {300, 63, 200});
    return spec;
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, PacksSequencesEndToEnd)
{
    expectCdnaMatchesReference(packedGpuSpec(), BF16_TOLERANCE);
    // In f16, without the LSE, and with one table for queries and keys.
    auto spec = packedGpuSpec();
    spec.dataType = DataType::HALF;
    spec.stats = SdpaStats::NONE;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    setPacked(spec, {300, 1, 77}, {300, 1, 77});
    spec.stats = SdpaStats::LSE;
    spec.raggedOffsetOf[FLYDSL_SDPA_RDNA_K_UID] = FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID;
    spec.raggedOffsetOf[FLYDSL_SDPA_RDNA_V_UID] = FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaCdnaDispatch, PacksSequencesWithNoKeysAndASink)
{
    // A sequence with no keys gives rows no key reaches (O = 0, LSE = -inf, or the sink's
    // logit beside a sink); one with no queries writes nothing.
    auto spec = packedGpuSpec();
    setPacked(spec, {300, 17, 0}, {0, 300, 1});
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    spec.withSink = true;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, PacksEveryMaskAtEachSequencesOwnDiagonal)
{
    // More queries than keys and fewer, at both corners, a window and a band: a bottom-right
    // diagonal sits at each sequence's own Skv_b - Sq_b, as under padding.
    auto spec = packedGpuSpec();
    setPacked(spec, {200, 64, 300}, {100, 256, 300});
    for(const auto mask : {SdpaMask::TOP_LEFT_CAUSAL, SdpaMask::BOTTOM_RIGHT_CAUSAL})
    {
        SCOPED_TRACE(mask == SdpaMask::TOP_LEFT_CAUSAL ? "top-left" : "bottom-right");
        spec.mask = mask;
        spec.leftBound.reset();
        expectCdnaMatchesReference(spec, BF16_TOLERANCE);
        spec.leftBound = 40;
        expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    }
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.leftBound.reset();
    spec.rightBound = 50;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaCdnaDispatch, PacksAtABucketHeadDimAndASingleTokenExtent)
{
    // A bucket head dim (the qk_mask objects), and decode-shaped sequences whose sequence
    // extent is 1, where the token stride still steps the packed tokens.
    auto spec = packedGpuSpec();
    spec.headDim = 80;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    auto decode = packedGpuSpec();
    decode.batch = 4;
    decode.seqLenQ = 1;
    decode.seqLenKv = 512;
    setPacked(decode, {1, 0, 1, 1}, {512, 3, 0, 77});
    decode.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    expectCdnaMatchesReference(decode, BF16_TOLERANCE);
}

// ---------------------------------------------------------------------------
// Exact f32 (vendored-kernel modification 35): the generic prefill objects only; a bias (the
// strided builds), dropout and a scale that needs scaled scores on the f32 buckets; no sink yet
// ---------------------------------------------------------------------------

SdpaGraphSpec cdnaF32Spec()
{
    auto spec = cdnaSpec();
    spec.dataType = DataType::FLOAT;
    return spec;
}

TEST(TestFlydslSdpaCdnaF32Graph, AcceptsWhatTheF32ObjectsServe)
{
    std::vector<CdnaCase> cases;
    cases.push_back({"NonCausal", cdnaF32Spec()});
    for(const auto mask :
        {SdpaMask::TOP_LEFT_CAUSAL, SdpaMask::BOTTOM_RIGHT_CAUSAL, SdpaMask::SLIDING_WINDOW})
    {
        auto masked = cdnaF32Spec();
        masked.mask = mask;
        cases.push_back({"Mask" + std::to_string(static_cast<int>(mask)), masked});
    }
    auto mqa = cdnaF32Spec();
    mqa.kvHeads = 1;
    cases.push_back({"Mqa", mqa});
    auto lse = cdnaF32Spec();
    lse.stats = SdpaStats::LSE;
    cases.push_back({"Lse", lse});
    auto bhsd = cdnaF32Spec();
    bhsd.layout = SdpaLayout::BHSD;
    cases.push_back({"Bhsd", bhsd});
    auto packedQkv = cdnaF32Spec();
    packedQkv.kvHeads = packedQkv.heads;
    packedQkv.packedQkv = true;
    cases.push_back({"PackedQkv", packedQkv});
    auto floatMma = cdnaF32Spec();
    floatMma.mmaCoreMode = DataType::FLOAT;
    cases.push_back({"MmaCoreModeFloat", floatMma});
    auto padded = cdnaPaddedSpec();
    padded.dataType = DataType::FLOAT;
    cases.push_back({"Padded", padded});
    auto packed = cdnaPackedSpec();
    packed.dataType = DataType::FLOAT;
    cases.push_back({"Packed", packed});
    auto packedSlots = packed;
    setPadding(packedSlots, {200, 100}, {150, 256});
    cases.push_back({"PackedWithPerBatchLengths", packedSlots});
    for(const int64_t headDim : {64, 72, 200, 256})
    {
        auto width = cdnaF32Spec();
        width.headDim = headDim;
        cases.push_back({"HeadDim" + std::to_string(headDim), width});
    }
    // AOTriton's fp32 suite: an f32 bias (any key length and pitch), dropout, both, and a zero
    // or negative scale (on the zero bias).
    auto bias = cdnaF32Spec();
    bias.withBias = true;
    bias.biasDataType = DataType::FLOAT;
    bias.seqLenKv = 203;
    cases.push_back({"F32Bias", bias});
    auto dropout = cdnaF32Spec();
    setDropoutWithRngDump(dropout, 0.5F);
    cases.push_back({"Dropout", dropout});
    auto packedDropping = packed;
    setDropoutWithRngDump(packedDropping, 0.5F);
    cases.push_back({"PackedAndDropping", packedDropping});
    auto both = bias;
    setDropout(both, 0.5F);
    cases.push_back({"F32BiasAndDropout", both});
    for(const float scale : {0.0F, -0.3F})
    {
        auto scaled = cdnaF32Spec();
        scaled.scaleKind = SdpaScale::VALUE;
        scaled.scale = scale;
        cases.push_back({"Scale" + std::to_string(scale), scaled});
    }
    for(const auto& [name, spec] : cases)
    {
        EXPECT_TRUE(cdnaGraphMatch(spec).has_value()) << name;
    }
    // The zero bias of an f32 graph runs on vectorized f32 bias objects as well.
    auto zero = cdnaF32Spec();
    zero.scaleKind = SdpaScale::VALUE;
    zero.scale = 0.0F;
    const auto zeroBound = cdnaGraphMatch(zero);
    ASSERT_TRUE(zeroBound.has_value());
    EXPECT_EQ(tryGetBoundInt(*zeroBound, "flydsl_sdpa_cdna.bias.zero"), std::optional<int64_t>(1));
    EXPECT_EQ(tryGetBoundInt(*zeroBound, "flydsl_sdpa_cdna.bias.vectorized"),
              std::optional<int64_t>(1));
}

TEST(TestFlydslSdpaCdnaF32Graph, DeclinesWhatTheF32ObjectsDoNotServe)
{
    std::vector<CdnaCase> cases;
    auto mixed = cdnaF32Spec();
    mixed.keyDataType = DataType::BFLOAT16;
    cases.push_back({"MixedDtypes", mixed});
    // A bias in neither f32 nor the query's dtype.
    auto bias = cdnaF32Spec();
    bias.withBias = true;
    bias.biasDataType = DataType::BFLOAT16;
    cases.push_back({"Bf16Bias", bias});
    auto sink = cdnaF32Spec();
    sink.withSink = true;
    sink.sinkDataType = DataType::FLOAT;
    cases.push_back({"Sink", sink});
    for(const auto mma : {DataType::HALF, DataType::BFLOAT16})
    {
        auto reduced = cdnaF32Spec();
        reduced.mmaCoreMode = mma;
        cases.push_back({"MmaCoreMode" + std::to_string(static_cast<int>(mma)), reduced});
    }
    // And the other way: an f32 MMA on a 16-bit graph.
    auto floatOnBf16 = cdnaSpec();
    floatOnBf16.mmaCoreMode = DataType::FLOAT;
    cases.push_back({"FloatMmaOnBf16", floatOnBf16});
    for(const auto& [name, spec] : cases)
    {
        EXPECT_FALSE(cdnaGraphMatch(spec).has_value()) << name;
    }
    // Each case's control: the same graph in bf16 (or without the f32 MMA) is served.
    auto control = cdnaF32Spec();
    setDropout(control, 0.0F);
    EXPECT_TRUE(cdnaGraphMatch(control).has_value()) << "probability 0";
}

TEST(TestFlydslSdpaCdnaF32Graph, HoldsAnF32OperandsBytesToThirtyTwoBits)
{
    // Every operand view is addressed by 32-bit byte offsets: an f32 sequence of 5M tokens at
    // head_dim 128 spans 2.56 GB, past them, where the same graph in bf16 (1.28 GB) fits.
    auto spec = cdnaSpec();
    spec.heads = 1;
    spec.kvHeads = 1;
    spec.seqLenQ = 5000000;
    spec.seqLenKv = 5000000;
    EXPECT_TRUE(cdnaGraphMatch(spec).has_value()) << "bf16";
    spec.dataType = DataType::FLOAT;
    EXPECT_FALSE(cdnaGraphMatch(spec).has_value()) << "f32";
}

TEST(TestFlydslSdpaCdnaF32KernelMatch, RunsF32OnlyOnF32GenericPrefillObjects)
{
    const auto f32 = cdnaF32Spec();
    const auto bf16 = cdnaSpec();
    EXPECT_TRUE(cdnaAdmits(f32, makeCdnaKernel("generic", 128, 0, "f32", 128)));
    EXPECT_FALSE(cdnaAdmits(f32, makeCdnaKernel("generic", 128, 0, "bf16", 128)));
    EXPECT_FALSE(cdnaAdmits(bf16, makeCdnaKernel("generic", 128, 0, "f32", 128)));
    // A bucket serves f32 head dims up to it, as in 16 bits.
    auto narrow = cdnaF32Spec();
    narrow.headDim = 72;
    EXPECT_TRUE(cdnaAdmits(
        narrow, makeCdnaKernel("generic", 128, 0, "f32", 128, 0, 1, 0, std::nullopt, int64_t{1})));
    // The dual-wave and split decode kernels take no f32, whatever their records say; the
    // same graphs in bf16 run on the same records.
    EXPECT_FALSE(cdnaAdmits(f32, makeCdnaKernel("dualwave", 128, 0, "f32", 256)));
    EXPECT_TRUE(cdnaAdmits(bf16, makeCdnaKernel("dualwave", 128, 0, "bf16", 256)));
    auto decode = cdnaF32Spec();
    decode.seqLenQ = 1;
    decode.seqLenKv = 4096;
    EXPECT_FALSE(cdnaAdmits(decode, makeCdnaKernel("decode", 128, 0, "f32", 64), 304));
    auto decodeBf16 = decode;
    decodeBf16.dataType = DataType::BFLOAT16;
    EXPECT_TRUE(cdnaAdmits(decodeBf16, makeCdnaKernel("decode", 128, 0, "bf16", 64), 304));
}

TEST(TestFlydslSdpaCdnaF32KernelMatch, RunsAnF32BiasDropoutAndZeroBiasOnTheF32BucketBuilds)
{
    // The f32 bucket builds: (has_dropout, bias_kstrided).
    const auto f32Bucket = [](int64_t headDim, int64_t dropout, int64_t kstrided) {
        auto kernel = makeCdnaKernel(
            "generic", headDim, 0, "f32", 128, 0, 1, kstrided, std::nullopt, int64_t{1});
        kernel.metadata["has_dropout"] = dropout;
        kernel.metadata["bias_kstrided"] = kstrided;
        return kernel;
    };
    auto bias = cdnaF32Spec();
    bias.withBias = true;
    bias.biasDataType = DataType::FLOAT;
    EXPECT_TRUE(cdnaAdmits(bias, f32Bucket(128, 0, 1)));
    EXPECT_FALSE(cdnaAdmits(bias, f32Bucket(128, 0, 0))) << "a plain object";
    // Vectorized vec4 f32 bias objects admit contiguous aligned f32 bias graphs.
    const auto vectorized
        = makeCdnaKernel("generic", 128, 0, "f32", 128, 0, 1, 1, std::nullopt, int64_t{1});
    EXPECT_TRUE(cdnaAdmits(bias, vectorized));
    auto dropout = cdnaF32Spec();
    setDropout(dropout, 0.5F);
    EXPECT_TRUE(cdnaAdmits(dropout, f32Bucket(128, 1, 0)));
    EXPECT_FALSE(cdnaAdmits(dropout, f32Bucket(128, 0, 0)));
    auto both = bias;
    setDropout(both, 0.5F);
    EXPECT_TRUE(cdnaAdmits(both, f32Bucket(128, 1, 1)));
    auto zero = cdnaF32Spec();
    zero.scaleKind = SdpaScale::VALUE;
    zero.scale = 0.0F;
    EXPECT_TRUE(cdnaAdmits(zero, f32Bucket(128, 0, 1)));
    EXPECT_FALSE(cdnaAdmits(zero, f32Bucket(128, 0, 0))) << "raw scores";
    EXPECT_TRUE(cdnaAdmits(zero, vectorized));
    // The 256 bucket that splits O's columns serves the widths between 128 and 256.
    auto wide = cdnaF32Spec();
    wide.headDim = 200;
    auto split = f32Bucket(256, 0, 0);
    split.metadata["dv_split"] = int64_t{2};
    EXPECT_TRUE(cdnaAdmits(wide, split));
}

/// Exact f32: f32 products and accumulation, P in f32.
SdpaGraphSpec cdnaF32GpuSpec()
{
    auto spec = cdnaF32Spec();
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = 300;
    spec.seqLenKv = 333;
    spec.stats = SdpaStats::LSE;
    return spec;
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, ComputesF32AtEveryHeadDimItServes)
{
    // The buckets up to 64 and 128 (their own widths and narrower ones) and 256 (a bucket on
    // every arch, on gfx942 and gfx90a one that splits O's columns beside the exact 256), with
    // and without a bottom-right diagonal, GQA, ragged last tiles and the LSE; widths inside
    // the 256 bucket (AOTriton's 160, 192 and 224 among them).
    const std::vector<int64_t> headDims{64, 40, 128, 72, 256, 160, 200, 224};
    for(const int64_t headDim : headDims)
    {
        for(const auto mask : {SdpaMask::NONE, SdpaMask::BOTTOM_RIGHT_CAUSAL})
        {
            SCOPED_TRACE("head_dim " + std::to_string(headDim)
                         + (mask == SdpaMask::NONE ? "" : ", causal"));
            auto spec = cdnaF32GpuSpec();
            spec.headDim = headDim;
            spec.mask = mask;
            expectCdnaMatchesReference(spec, F32_TOLERANCE);
        }
    }
}

// AOTriton's fp32 suite beyond the plain objects: an f32 bias at a key length off 4 and a row
// pitch of ceil8(Skv) (its test's), dropout through the RNG dump (the mask bit for bit), both
// (its matrix-bias test drops at p 0.5), and a zero and a negative scale on the zero bias, with
// and without dropout; causal and not; at a bucket's own width, inside it, and between 128 and
// 256 (the column-splitting 256 bucket on gfx942 and gfx90a). Comprehensive tier; in the
// standard tier ComputesF32WithEveryMaskAndLayout and ComputesF32EdgeCases run f32 with a mask,
// padding and packing, and DropsF32PackedSequencesWithTheDenseMask and
// AddsAnF32BiasThatMasksWholeRowsAtItsLowestFiniteValue (dropout and a bias) are in this tier.
TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, ComputesF32WithABiasDropoutAndAZeroScale)
{
    for(const int64_t headDim : {64, 128, 96, 192})
    {
        for(const auto mask : {SdpaMask::NONE, SdpaMask::BOTTOM_RIGHT_CAUSAL})
        {
            SCOPED_TRACE("head_dim " + std::to_string(headDim)
                         + (mask == SdpaMask::NONE ? "" : ", causal"));
            auto base = cdnaF32GpuSpec();
            base.headDim = headDim;
            base.seqLenKv = 203;
            base.mask = mask;
            auto bias = base;
            bias.withBias = true;
            bias.biasDataType = DataType::FLOAT;
            bias.biasDims = {bias.batch, bias.heads, bias.seqLenQ, bias.seqLenKv};
            bias.biasStrides = {bias.heads * bias.seqLenQ * 208, bias.seqLenQ * 208, 208, 1};
            expectCdnaMatchesReference(bias, F32_TOLERANCE);
            auto dropout = base;
            setDropoutWithRngDump(dropout, 0.5F, 0x0123456789ABCDEFULL, 11U);
            expectCdnaMatchesReference(dropout, F32_TOLERANCE);
            auto both = bias;
            setDropoutWithRngDump(both, 0.5F, 77U, 5U);
            expectCdnaMatchesReference(both, F32_TOLERANCE);
            for(const float scale : {0.0F, -0.3F})
            {
                auto scaled = base;
                scaled.scaleKind = SdpaScale::VALUE;
                scaled.scale = scale;
                expectCdnaMatchesReference(scaled, F32_TOLERANCE);
                setDropoutWithRngDump(scaled, 0.5F, 3U, 9U);
                expectCdnaMatchesReference(scaled, F32_TOLERANCE);
            }
        }
    }
}

TEST(TestGpuFlydslSdpaCdnaDispatch, ComputesF32WithEveryMaskAndLayout)
{
    auto spec = cdnaF32GpuSpec();
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    expectCdnaMatchesReference(spec, F32_TOLERANCE);
    spec.mask = SdpaMask::SLIDING_WINDOW;
    expectCdnaMatchesReference(spec, F32_TOLERANCE);
    spec.mask = SdpaMask::NONE;
    spec.layout = SdpaLayout::BHSD;
    spec.kvHeads = 1;
    expectCdnaMatchesReference(spec, F32_TOLERANCE);
    auto packedQkv = cdnaF32GpuSpec();
    packedQkv.kvHeads = packedQkv.heads;
    packedQkv.seqLenKv = packedQkv.seqLenQ;
    packedQkv.packedQkv = true;
    packedQkv.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    expectCdnaMatchesReference(packedQkv, F32_TOLERANCE);
}

TEST(TestGpuFlydslSdpaCdnaDispatch, ComputesF32EdgeCases)
{
    // COVERAGE.md section 7's rows reachable without a bias: rows no key reaches (more
    // queries than keys, bottom-right), a NaN row beside finite ones, padded batches (one
    // with no keys) and packed sequences.
    auto keyless = cdnaF32GpuSpec();
    keyless.seqLenQ = 333;
    keyless.seqLenKv = 64;
    keyless.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    expectCdnaMatchesReference(keyless, F32_TOLERANCE);
    auto nanRow = cdnaF32GpuSpec();
    nanRow.queryNanPosition = 130;
    expectCdnaMatchesReference(nanRow, F32_TOLERANCE);
    auto padded = paddedGpuSpec();
    padded.dataType = DataType::FLOAT;
    padded.seqLensKv = {0, 300, 1};
    padded.queryNanPosition = 100;
    expectCdnaMatchesReference(padded, F32_TOLERANCE);
    auto packed = packedGpuSpec();
    packed.dataType = DataType::FLOAT;
    packed.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    expectCdnaMatchesReference(packed, F32_TOLERANCE);
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, KeepsF32DenormalInputs)
{
    // V in f32's denormal range (k/32 times 2^-130): O is a convex mix of V, so it is
    // denormal too, and must match to a few denormal ulps. With denormals flushed (the
    // 16-bit objects' DAZ) every O element would read 0, about 1e-40 off.
    for(const int64_t headDim : {64, 128, 256})
    {
        SCOPED_TRACE("head_dim " + std::to_string(headDim));
        auto spec = cdnaF32GpuSpec();
        spec.headDim = headDim;
        spec.stats = SdpaStats::NONE;
        spec.valueScale = std::ldexp(1.0F, -130);
        expectCdnaMatchesReference(spec, 5e-42);
    }
}

TEST(TestGpuFlydslSdpaCdnaDispatch, ServesADiagonalThatShowsEveryKeyOnTheNonCausalObjects)
{
    // Bound as no mask: every staged object that admits it -- the dual-wave kernel's on
    // gfx950, the split decode objects' at a short query -- matches the reference's banded
    // graph.
    auto prefill = cdnaStandardSpec();
    prefill.seqLenQ = 512;
    prefill.seqLenKv = 256;
    prefill.mask = SdpaMask::TOP_LEFT_CAUSAL;
    prefill.rightBound = 300;
    prefill.stats = SdpaStats::LSE;
    expectCdnaMatchesReference(prefill, BF16_TOLERANCE, FLYDSL_SDPA_CDNA_DUALWAVE);
    auto decode = cdnaStandardSpec();
    decode.seqLenQ = 4;
    decode.seqLenKv = 2048;
    decode.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    decode.rightBound = 3;
    decode.stats = SdpaStats::LSE;
    expectCdnaMatchesReference(decode, BF16_TOLERANCE, FLYDSL_SDPA_CDNA_DECODE);
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, PacksPaddedSequencesInTheirSlots)
{
    // Each packed slot holds a shorter real sequence (cuDNN's ragged operands with
    // seq_len): its length's tokens from its table entry (modification 47). The slot's rows past
    // it are no outputs and stay unwritten; its keys past it are never read; nothing reaches the
    // next slot. Lengths 0, short and full, with and without padding_mask, at both corners.
    auto spec = packedGpuSpec();
    setPacked(spec, {300, 129, 40}, {300, 63, 200});
    setPadding(spec, {250, 129, 0}, {300, 30, 200});
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    spec.paddingMask = false;
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.withSink = true;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, MirrorsSequsedKOnPackedKeySlots)
{
    // PyTorch's varlen seqused_k as a hipDNN graph: Q packed through cu_seqlens_q with
    // seq_len_q its own token counts, K and V packed through cu_seqlens_k slots with
    // seq_len_kv = seqused_k <= the slot. Each slot's keys past seqused_k hold NaN, so a read
    // of one turns rows NaN; a bottom-right diagonal sits at seqused_k - Sq_b; seqused_k = 0
    // leaves every row keyless (O = 0, LSE = -inf); GQA. Checked against the per-sequence
    // oracle and hipDNN's CPU reference (the dense rewrite its executors run).
    auto spec = packedGpuSpec();
    spec.batch = 4;
    spec.seqLenQ = 64;
    spec.seqLenKv = 128;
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
        expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    }
    spec.dataType = DataType::HALF;
    spec.stats = SdpaStats::NONE;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, ComputesF32InPaddedSlotsAndAtAnEveryKeyDiagonal)
{
    // The f32 objects (modification 35) under the host-side rules that arrived beside them:
    // packed slots with per-batch lengths, and a diagonal at or past the last key bound
    // as no mask, which runs on the non-causal f32 objects.
    auto slots = packedGpuSpec();
    slots.dataType = DataType::FLOAT;
    setPacked(slots, {300, 129, 40}, {300, 63, 200});
    setPadding(slots, {250, 129, 0}, {300, 30, 200});
    expectCdnaMatchesReference(slots, F32_TOLERANCE);
    slots.paddingMask = false;
    slots.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    expectCdnaMatchesReference(slots, F32_TOLERANCE);
    auto everyKey = cdnaF32GpuSpec();
    everyKey.seqLenQ = 512;
    everyKey.seqLenKv = 256;
    everyKey.mask = SdpaMask::TOP_LEFT_CAUSAL;
    everyKey.rightBound = 300;
    everyKey.stats = SdpaStats::LSE;
    expectCdnaMatchesReference(everyKey, F32_TOLERANCE);
}

// The zero- and negative-scale sweep (TestGpuFlydslSdpaCdnaDispatch.ServesZeroAndNegativeScales
// is its standard case): every candidate the matcher admits, at 0 and -0.3, for causal (the
// dual-wave objects too, where they ship), a key length off the vectorized objects' runs, a
// band, the graph's own bias, a sink, padding, dropout (its keep mask bit for bit through the
// RNG dump) and a decode-shaped graph, which the generic objects run (the split decode objects
// have no bias twins); then -2, a subnormal scale and a constant scale tensor.
TEST_P(TestGpuFlydslSdpaCdnaFullTier, ServesZeroAndNegativeScales)
{
    struct Case
    {
        std::string name;
        SdpaGraphSpec spec;
        const PackSymbols* family;
    };
    std::vector<Case> cases;
    auto causal = cdnaSpec();
    causal.scaleKind = SdpaScale::VALUE;
    causal.heads = 8;
    causal.kvHeads = 2;
    causal.mask = SdpaMask::TOP_LEFT_CAUSAL;
    causal.stats = SdpaStats::LSE;
    cases.push_back({"Causal", causal, &FLYDSL_SDPA_CDNA_DUALWAVE});
    SdpaGraphSpec base;
    base.headDim = 128;
    base.heads = 4;
    base.kvHeads = 2;
    base.seqLenQ = 200;
    base.seqLenKv = 200;
    base.stats = SdpaStats::LSE;
    auto offRuns = base;
    offRuns.seqLenKv = 203;
    offRuns.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    cases.push_back({"KeysOffTheVectorRuns", offRuns, &FLYDSL_SDPA_CDNA});
    auto band = base;
    band.mask = SdpaMask::SLIDING_WINDOW;
    band.leftBound = 32;
    cases.push_back({"Band", band, &FLYDSL_SDPA_CDNA});
    auto biased = base;
    biased.mask = SdpaMask::TOP_LEFT_CAUSAL;
    biased.withBias = true;
    cases.push_back({"ItsOwnBias", biased, &FLYDSL_SDPA_CDNA});
    auto sink = base;
    sink.headDim = 64;
    sink.heads = 8;
    sink.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    sink.withSink = true;
    cases.push_back({"Sink", sink, &FLYDSL_SDPA_CDNA});
    auto padded = base;
    padded.batch = 3;
    setPadding(padded, {200, 30, 0}, {200, 50, 20});
    cases.push_back({"Padded", padded, &FLYDSL_SDPA_CDNA});
    SdpaGraphSpec dropout;
    dropout.dataType = DataType::HALF;
    dropout.heads = 4;
    dropout.kvHeads = 2;
    dropout.seqLenQ = 40;
    dropout.seqLenKv = 72;
    dropout.stats = SdpaStats::LSE;
    setDropoutWithRngDump(dropout, 0.25F, 0x0123456789ABCDEFULL, 99U);
    cases.push_back({"DropoutWithItsRngDump", dropout, &FLYDSL_SDPA_CDNA});
    auto decode = base;
    decode.batch = 1;
    decode.heads = 8;
    decode.seqLenQ = 1;
    decode.seqLenKv = 1024;
    decode.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    cases.push_back({"DecodeShaped", decode, &FLYDSL_SDPA_CDNA});
    for(auto c : cases)
    {
        for(const float scale : {0.0F, -0.3F})
        {
            SCOPED_TRACE(c.name + " at scale " + std::to_string(scale));
            c.spec.scale = scale;
            expectCdnaMatchesReference(c.spec, BF16_TOLERANCE, *c.family);
        }
    }
    // A scale far enough below zero to reverse the order sharply, a subnormal one (which a
    // raw-score object would flush to zero), and a constant scale tensor.
    auto spec = cases[1].spec;
    for(const float scale : {-2.0F, 1.0e-40F})
    {
        SCOPED_TRACE("keys off the vector runs at scale " + std::to_string(scale));
        spec.scale = scale;
        expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    }
    spec.scaleKind = SdpaScale::CONSTANT_TENSOR;
    spec.scale = -0.5F;
    SCOPED_TRACE("keys off the vector runs at a constant scale tensor of -0.5");
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

/// A small GQA shape for the head dims past 256 and the head-dim pairs: a ragged last query
/// tile, and more keys than queries so bottom-right causal leaves no row keyless.
SdpaGraphSpec cdnaWidthSpec(int64_t headDim, int64_t headDimV)
{
    auto spec = cdnaSpec();
    spec.heads = 4;
    spec.kvHeads = 2;
    spec.seqLenQ = 150;
    spec.seqLenKv = 261;
    spec.headDim = headDim;
    if(headDimV != headDim)
    {
        spec.valueHeadDim = headDimV;
    }
    spec.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(headDim)));
    spec.scaleKind = SdpaScale::VALUE;
    spec.stats = SdpaStats::LSE;
    return spec;
}

TEST(TestGpuFlydslSdpaCdnaDispatch, ServesHeadDimsBetween256And512)
{
    // The 512 bucket whose V follows Q/K while O's columns split four ways (vendored-kernel
    // modification 39): 264 launches three of the four column slices, 392 all four. Every
    // width, mask and dtype is in Full/TestGpuFlydslSdpaCdnaFullTier.
    expectCdnaMatchesReference(cdnaWidthSpec(264, 264), BF16_TOLERANCE);
    auto causal = cdnaWidthSpec(392, 392);
    causal.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    expectCdnaMatchesReference(causal, BF16_TOLERANCE);
}

TEST(TestGpuFlydslSdpaCdnaDispatch, ServesQkAndVHeadDimsThatDiffer)
{
    // The pair buckets (vendored-kernel modification 40), V narrower and wider than Q/K, and
    // at the 512 bucket with O split; the MLA objects serve (64, 128) too (V baked at 128).
    // Every pair edge, mask, dtype, padding and packing are in
    // Full/TestGpuFlydslSdpaCdnaFullTier.
    auto narrower = cdnaWidthSpec(96, 64);
    narrower.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    expectCdnaMatchesReference(narrower, BF16_TOLERANCE);
    auto wider = cdnaWidthSpec(64, 128);
    wider.dataType = DataType::HALF;
    expectCdnaMatchesReference(wider, BF16_TOLERANCE);
    auto wide = cdnaWidthSpec(320, 512);
    wide.mask = SdpaMask::TOP_LEFT_CAUSAL;
    expectCdnaMatchesReference(wide, BF16_TOLERANCE);
}

TEST_P(TestGpuFlydslSdpaCdnaFullTier, ServesHeadDimsBetween256And512)
{
    for(const auto dataType : {DataType::BFLOAT16, DataType::HALF})
    {
        for(int64_t headDim = 264; headDim <= 504; headDim += 40)
        {
            for(const auto mask :
                {SdpaMask::NONE, SdpaMask::TOP_LEFT_CAUSAL, SdpaMask::BOTTOM_RIGHT_CAUSAL})
            {
                SCOPED_TRACE("head_dim " + std::to_string(headDim) + " mask "
                             + std::to_string(static_cast<int>(mask)) + " f16 "
                             + std::to_string(dataType == DataType::HALF));
                auto spec = cdnaWidthSpec(headDim, headDim);
                spec.dataType = dataType;
                spec.mask = mask;
                expectCdnaMatchesReference(spec, BF16_TOLERANCE);
            }
        }
    }
    {
        SCOPED_TRACE("padded, 392");
        auto padded = cdnaWidthSpec(392, 392);
        padded.batch = 2;
        padded.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
        setPadding(padded, {150, 77}, {261, 100});
        expectCdnaMatchesReference(padded, BF16_TOLERANCE);
    }
    {
        SCOPED_TRACE("packed, 264");
        auto packed = packedGpuSpec();
        packed.headDim = 264;
        packed.scaleKind = SdpaScale::ABSENT;
        expectCdnaMatchesReference(packed, BF16_TOLERANCE);
    }
}

TEST_P(TestGpuFlydslSdpaCdnaFullTier, ServesQkAndVHeadDimsThatDiffer)
{
    // Each pair bucket's edges, both ways: the narrowest width, the bucket, and one bucket
    // apart.
    const std::vector<std::pair<int64_t, int64_t>> pairs{{8, 64},
                                                         {64, 8},
                                                         {72, 128},
                                                         {128, 72},
                                                         {96, 64},
                                                         {136, 256},
                                                         {256, 136},
                                                         {200, 128},
                                                         {264, 512},
                                                         {512, 264},
                                                         {512, 384}};
    for(const auto dataType : {DataType::BFLOAT16, DataType::HALF})
    {
        for(const auto& [headDim, headDimV] : pairs)
        {
            for(const auto mask : {SdpaMask::NONE, SdpaMask::BOTTOM_RIGHT_CAUSAL})
            {
                SCOPED_TRACE(std::to_string(headDim) + "/" + std::to_string(headDimV) + " mask "
                             + std::to_string(static_cast<int>(mask)) + " f16 "
                             + std::to_string(dataType == DataType::HALF));
                auto spec = cdnaWidthSpec(headDim, headDimV);
                spec.dataType = dataType;
                spec.mask = mask;
                expectCdnaMatchesReference(spec, BF16_TOLERANCE);
            }
        }
    }
    {
        SCOPED_TRACE("padded 96/64, keyless rows");
        auto padded = cdnaWidthSpec(96, 64);
        padded.batch = 2;
        padded.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
        setPadding(padded, {150, 120}, {261, 0});
        expectCdnaMatchesReference(padded, BF16_TOLERANCE);
    }
    {
        SCOPED_TRACE("packed 64/128");
        auto packed = packedGpuSpec();
        packed.headDim = 64;
        packed.valueHeadDim = 128;
        expectCdnaMatchesReference(packed, BF16_TOLERANCE);
    }
}

INSTANTIATE_TEST_SUITE_P(Full,
                         TestGpuFlydslSdpaCdnaFullTier,
                         ::testing::Values(0),
                         [](const ::testing::TestParamInfo<int>&) { return std::string("Sweep"); });

} // namespace

// The harness above, reached with a named object (FlydslSdpaObjectTestSupport.hpp).
void testing::expectCdnaObjectMatchesReference(const SdpaGraphSpec& spec,
                                               const KernelDefinition& kernel)
{
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec), packedArchDeviceProperties());
    const auto bound = matchesGraph(FLYDSL_SDPA_CDNA, fixture.context());
    ASSERT_TRUE(bound.has_value()) << "the graph " << kernel.name << " is meant for is declined";
    ASSERT_TRUE(matchesCdnaKernel(fixture.context(), kernel, *bound))
        << kernel.name << " does not admit the graph built for it";
    if(spec.dataType == DataType::HALF)
    {
        expectCandidateMatchesReference<hipdnn_data_sdk::types::half>(
            fixture.context(), *bound, kernel, spec, 4e-3);
    }
    else if(spec.dataType == DataType::FLOAT)
    {
        expectCandidateMatchesReference<float>(
            fixture.context(), *bound, kernel, spec, F32_TOLERANCE);
    }
    else
    {
        expectCandidateMatchesReference<Bf16>(
            fixture.context(), *bound, kernel, spec, BF16_TOLERANCE);
    }
}

// seq_len_kv alone over packed sequences (PyTorch's seqused_k without seq_len_q, SEM-028): the
// query lengths are the packed sequences' own. The graph matcher binds Q's table as the query
// lengths, and the generic prefill kernel reads it one entry on and clamps it to the slot.

TEST(TestFlydslSdpaCdnaSequsedK, BindsTheQueryTableAsTheQueryLengthsOnTheGenericObjects)
{
    using Bound = std::optional<int64_t>;
    auto spec = cdnaPackedSpec();
    spec.seqLensKv = {150, 256};
    for(const bool paddingMask : {false, true})
    {
        SCOPED_TRACE(paddingMask ? "padding_mask" : "lengths alone");
        spec.paddingMask = paddingMask;
        const auto bound = cdnaGraphMatch(spec);
        ASSERT_TRUE(bound.has_value());
        EXPECT_EQ(tryGetBoundInt(*bound, "flydsl_sdpa_cdna.seq_len_q.uid"),
                  Bound(FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID));
        EXPECT_EQ(tryGetBoundInt(*bound, "flydsl_sdpa_cdna.seq_len_kv.uid"),
                  Bound(FLYDSL_SDPA_RDNA_SEQ_LEN_KV_UID));
    }
    EXPECT_TRUE(cdnaAdmits(spec, makeCdnaKernel("generic", 128, 0, "bf16", 128)));
    EXPECT_FALSE(cdnaAdmits(spec, makeCdnaKernel("dualwave", 128, 0)));
    // Each changes one field of the accepted graph: key lengths the kernels cannot read, a
    // dense K and V beside the ragged Q, and seq_len_q alone.
    auto int64Lengths = spec;
    int64Lengths.seqLenDataType = DataType::INT64;
    EXPECT_FALSE(cdnaGraphMatch(int64Lengths).has_value());
    auto denseKeys = spec;
    denseKeys.unpackedTensors.insert(FLYDSL_SDPA_RDNA_K_UID);
    denseKeys.unpackedTensors.insert(FLYDSL_SDPA_RDNA_V_UID);
    EXPECT_FALSE(cdnaGraphMatch(denseKeys).has_value());
    auto queryAlone = spec;
    queryAlone.seqLensKv.clear();
    queryAlone.seqLensQ = {200, 100};
    EXPECT_FALSE(cdnaGraphMatch(queryAlone).has_value());
}

// On device: MirrorsSequsedKOnPackedKeySlots without seq_len_q; the oracle's query lengths are
// the packed ones, and keys past seq_len_kv hold NaN. Checked against the per-sequence oracle
// and hipDNN's CPU reference (the dense rewrite derives seq_len_q from Q's offsets).
TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, MirrorsSequsedKWithoutSeqLenQ)
{
    auto spec = packedGpuSpec();
    spec.batch = 4;
    spec.seqLenQ = 64;
    spec.seqLenKv = 128;
    setPacked(spec, {48, 1, 64, 17}, {128, 96, 64, 80});
    setPadding(spec, {48, 1, 64, 17}, {100, 33, 20, 0});
    spec.omitSeqLenQ = true;
    spec.slotTailNan = true;
    for(const auto mask :
        {SdpaMask::NONE, SdpaMask::TOP_LEFT_CAUSAL, SdpaMask::BOTTOM_RIGHT_CAUSAL})
    {
        SCOPED_TRACE(static_cast<int>(mask));
        spec.mask = mask;
        expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    }
    spec.dataType = DataType::HALF;
    spec.stats = SdpaStats::NONE;
    spec.paddingMask = false;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

// Four packed, padded sequences of 150, 64, 8 and 90 query tokens at out-of-order origins.
static SdpaGraphSpec packedOriginsSpec()
{
    auto spec = packedGpuSpec();
    spec.batch = 4;
    spec.seqLenQ = 160;
    spec.seqLenKv = 160;
    setPacked(spec, {150, 64, 8, 90}, {160, 100, 40, 33});
    setPadding(spec, {150, 50, 0, 77}, {100, 3, 40, 33});
    // Q regions [400, 550), [10, 74), [600, 608), [100, 190); K [300, 460), [0, 100),
    // [520, 560), [120, 153).
    spec.packedOriginsQ = {400, 10, 600, 100};
    spec.packedOriginsKv = {300, 0, 520, 120};
    return spec;
}

// On device: cuDNN's per-batch origins and lengths (hipDNN's ragged tensors, RFC 0014; vendored
// kernel modification 47). Q's and K's tables list each sequence's first token out of order,
// with gaps between the regions, and end in 0, which bounds no sequence: each sequence is its
// length's tokens from its entry, wherever the next entry lies. No token outside a sequence is
// written (the harness checks every other token of packed O and LSE keeps its fill).
TEST(TestGpuFlydslSdpaCdnaDispatch, PacksSequencesAtOriginsInAnyOrder)
{
    auto spec = packedOriginsSpec();
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    spec.dataType = DataType::FLOAT;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.paddingMask = false;
    spec.stats = SdpaStats::NONE;
    expectCdnaMatchesReference(spec, F32_TOLERANCE);
}

// The masks and dtypes the standard case leaves: no mask, then f16 under a top-left causal mask
// without the padding mask.
TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, PacksSequencesAtOriginsInAnyOrder)
{
    auto spec = packedOriginsSpec();
    spec.mask = SdpaMask::NONE;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    spec.dataType = DataType::HALF;
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    spec.paddingMask = false;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

// On device: seq_len_kv alone (PyTorch's seqused_k, SEM-028) with K's sequences at origins in
// any order: each sequence's keys are its used length from its entry, its query rows Q's
// table's own (vendored kernel modification 47, VARLEN_QUERY_FROM_TABLE). Keys past a used
// length hold NaN.
TEST(TestGpuFlydslSdpaCdnaDispatch, MirrorsSequsedKAtKeyOriginsInAnyOrder)
{
    auto spec = packedGpuSpec();
    spec.batch = 4;
    spec.seqLenQ = 64;
    spec.seqLenKv = 128;
    setPacked(spec, {48, 1, 64, 17}, {128, 96, 64, 80});
    setPadding(spec, {48, 1, 64, 17}, {100, 33, 20, 0});
    spec.omitSeqLenQ = true;
    spec.slotTailNan = true;
    // K regions [200, 328), [0, 96), [400, 464), [100, 180).
    spec.packedOriginsKv = {200, 0, 400, 100};
    for(const auto mask : {SdpaMask::NONE, SdpaMask::BOTTOM_RIGHT_CAUSAL})
    {
        SCOPED_TRACE(static_cast<int>(mask));
        spec.mask = mask;
        expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    }
}

// The two forms above at head dim 53, over the head-dim padding copies (FlydslSdpaHeadPad.hpp):
// each copy reads and writes a sequence's own length from its table entry, so with the origins
// out of order every sequence is copied in and its O copied back, and no token between them is
// written.
TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, PacksSequencesAtOriginsInAnyOrderAtAHeadDimOffEight)
{
    auto spec = packedGpuSpec();
    spec.batch = 4;
    spec.headDim = 53;
    spec.seqLenQ = 160;
    spec.seqLenKv = 160;
    setPacked(spec, {150, 64, 8, 90}, {160, 100, 40, 33});
    setPadding(spec, {150, 50, 0, 77}, {100, 3, 40, 33});
    spec.packedOriginsQ = {400, 10, 600, 100};
    spec.packedOriginsKv = {300, 0, 520, 120};
    spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier,
       MirrorsSequsedKAtKeyOriginsInAnyOrderAtAHeadDimOffEight)
{
    auto spec = packedGpuSpec();
    spec.batch = 4;
    spec.headDim = 53;
    spec.seqLenQ = 64;
    spec.seqLenKv = 128;
    setPacked(spec, {48, 1, 64, 17}, {128, 96, 64, 80});
    setPadding(spec, {48, 1, 64, 17}, {100, 33, 20, 0});
    spec.omitSeqLenQ = true;
    spec.slotTailNan = true;
    spec.packedOriginsKv = {200, 0, 400, 100};
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

// A trailing empty packed sequence (cu_seqlens [0, 5, 9, 9], vLLM's padded batch), whose table
// entry is the tensor's end, with every operand exactly as long as its regions in a buffer
// whose next page is unmapped (exactPackedBuffers): the kernel's buffer descriptors span no
// record for an empty sequence, so nothing is read or written past the tensors.
TEST(TestGpuFlydslSdpaCdnaDispatch, ReadsNothingPastExactBuffersForATrailingEmptySequence)
{
    if(!endGuardedAllocationsAreGuarded())
    {
        GTEST_SKIP() << "no unmapped page past the buffers (no device virtual memory management)";
    }
    // The last sequence empty on the query side, the key side or both.
    for(const auto& [lensQ, lensKv] :
        {std::pair<std::vector<int32_t>, std::vector<int32_t>>{{5, 4, 0}, {7, 3, 0}},
         {{5, 4, 3}, {7, 3, 0}},
         {{5, 4, 0}, {7, 3, 2}}})
    {
        auto spec = packedGpuSpec();
        spec.heads = 4;
        spec.seqLenQ = 8;
        spec.seqLenKv = 8;
        setPacked(spec, lensQ, lensKv);
        spec.exactPackedBuffers = true;
        expectCdnaMatchesReference(spec, BF16_TOLERANCE);
        spec.dataType = DataType::HALF;
        spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
        expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    }
}

// ---------------------------------------------------------------------------
// Head dims off 8 (FlydslSdpaHeadPad.hpp): AOTriton's prime head dims, allocated at their own
// width so every row pitch is odd and no row is 16-byte aligned, run on the bucket objects over
// padded, aligned copies.
// ---------------------------------------------------------------------------

namespace
{

constexpr std::array<int64_t, 5> CDNA_ODD_HEAD_DIMS{7, 23, 53, 113, 241};

/// A compact graph at @p headDim (every row pitch the head dim), GQA, the LSE.
SdpaGraphSpec cdnaOddHeadDimSpec(int64_t headDim, DataType dataType, SdpaMask mask)
{
    SdpaGraphSpec spec;
    spec.dataType = dataType;
    spec.batch = 2;
    spec.heads = 4;
    spec.kvHeads = 2;
    spec.seqLenQ = 67;
    spec.seqLenKv = 143;
    spec.headDim = headDim;
    spec.mask = mask;
    spec.stats = SdpaStats::LSE;
    spec.scaleKind = SdpaScale::VALUE;
    spec.scale = 0.125F;
    return spec;
}

/// AOTriton's bias: [B, H, Sq, Skv] in the query's dtype at a row pitch of ceil8(Skv).
void setAotritonBias(SdpaGraphSpec& spec)
{
    const int64_t pitch = (spec.seqLenKv + 7) / 8 * 8;
    spec.withBias = true;
    spec.biasDataType = spec.dataType;
    spec.biasDims = {spec.batch, spec.heads, spec.seqLenQ, spec.seqLenKv};
    spec.biasStrides = {spec.heads * spec.seqLenQ * pitch, spec.seqLenQ * pitch, pitch, 1};
}

} // namespace

// 16-bit: without a mask and causal, AOTriton's bias, a zero scale, and dropout through the RNG
// dump with and without the bias.
TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, ServesHeadDimsOffEightOnPaddedCopies)
{
    for(const int64_t headDim : CDNA_ODD_HEAD_DIMS)
    {
        SCOPED_TRACE("head_dim " + std::to_string(headDim));
        expectCdnaMatchesReference(cdnaOddHeadDimSpec(headDim, DataType::BFLOAT16, SdpaMask::NONE),
                                   BF16_TOLERANCE);
        expectCdnaMatchesReference(
            cdnaOddHeadDimSpec(headDim, DataType::HALF, SdpaMask::TOP_LEFT_CAUSAL), BF16_TOLERANCE);
        auto biased = cdnaOddHeadDimSpec(headDim, DataType::BFLOAT16, SdpaMask::NONE);
        setAotritonBias(biased);
        expectCdnaMatchesReference(biased, BF16_TOLERANCE);
        auto zeroScale = cdnaOddHeadDimSpec(headDim, DataType::HALF, SdpaMask::NONE);
        zeroScale.scale = 0.0F;
        expectCdnaMatchesReference(zeroScale, BF16_TOLERANCE);
        auto dropping = cdnaOddHeadDimSpec(headDim, DataType::BFLOAT16, SdpaMask::TOP_LEFT_CAUSAL);
        setDropoutWithRngDump(dropping, 0.5F, 0x0123456789ABCDEFULL, 11U);
        expectCdnaMatchesReference(dropping, BF16_TOLERANCE);
        auto both = biased;
        setDropoutWithRngDump(both, 0.5F, 77U, 5U);
        expectCdnaMatchesReference(both, BF16_TOLERANCE);
    }
}

// Exact f32 at the odd widths: plain causal, with an f32 bias and dropout, and a zero scale.
TEST_P(TestGpuFlydslSdpaCdnaComprehensiveTier, ComputesF32AtHeadDimsOffEight)
{
    for(const int64_t headDim : CDNA_ODD_HEAD_DIMS)
    {
        SCOPED_TRACE("head_dim " + std::to_string(headDim));
        expectCdnaMatchesReference(
            cdnaOddHeadDimSpec(headDim, DataType::FLOAT, SdpaMask::BOTTOM_RIGHT_CAUSAL),
            F32_TOLERANCE);
        auto both = cdnaOddHeadDimSpec(headDim, DataType::FLOAT, SdpaMask::NONE);
        setAotritonBias(both);
        setDropoutWithRngDump(both, 0.5F, 3U, 9U);
        expectCdnaMatchesReference(both, F32_TOLERANCE);
        auto zeroScale = cdnaOddHeadDimSpec(headDim, DataType::FLOAT, SdpaMask::NONE);
        zeroScale.scale = 0.0F;
        expectCdnaMatchesReference(zeroScale, F32_TOLERANCE);
    }
}

// Per-batch lengths (padding) and packed sequences, whose copies go through the token tables.
TEST(TestGpuFlydslSdpaCdnaDispatch, ServesHeadDimsOffEightPaddedAndPacked)
{
    for(const int64_t headDim : {int64_t{23}, int64_t{241}})
    {
        SCOPED_TRACE("head_dim " + std::to_string(headDim));
        auto padded
            = cdnaOddHeadDimSpec(headDim, DataType::BFLOAT16, SdpaMask::BOTTOM_RIGHT_CAUSAL);
        setPadding(padded, {67, 19}, {143, 40});
        expectCdnaMatchesReference(padded, BF16_TOLERANCE);
        auto packed
            = cdnaOddHeadDimSpec(headDim, DataType::BFLOAT16, SdpaMask::BOTTOM_RIGHT_CAUSAL);
        setPacked(packed, {67, 19}, {143, 40});
        expectCdnaMatchesReference(packed, BF16_TOLERANCE);
    }
}

// ---------------------------------------------------------------------------
// Gapped packed origins over the head-dim padding copies (FlydslSdpaHeadPad.hpp): the copies
// hold each sequence at b * S, so a sequence whose origin lies past the B * S tokens of the
// padded operands is rebased onto compact origins on the way in, and O and the LSE are copied
// back through the graph's own origins.
// ---------------------------------------------------------------------------

namespace
{

/// Three packed sequences of 40, 17 and 25 query and 40, 30 and 12 key tokens at head dim
/// @p headDim, with the LSE. Q's origins {200, 0, 100} and K's {300, 40, 150} put two query and
/// two key sequences past the B * S = 120 tokens the padded copies hold, out of order, with
/// gaps between the regions.
SdpaGraphSpec
    cdnaGappedForm2Spec(int64_t headDim, DataType dataType, int64_t heads, int64_t kvHeads)
{
    auto spec = cdnaSpec();
    spec.dataType = dataType;
    spec.batch = 3;
    spec.heads = heads;
    spec.kvHeads = kvHeads;
    spec.headDim = headDim;
    spec.seqLenQ = 40;
    spec.seqLenKv = 40;
    spec.stats = SdpaStats::LSE;
    spec.crossCheckWithCpuReference = true;
    setPacked(spec, {40, 17, 25}, {40, 40, 40});
    setPadding(spec, {40, 17, 25}, {40, 30, 12});
    spec.packedOriginsQ = {200, 0, 100};
    spec.packedOriginsKv = {300, 40, 150};
    return spec;
}

constexpr std::array<SdpaMask, 2> CDNA_GAPPED_MASKS{SdpaMask::NONE, SdpaMask::BOTTOM_RIGHT_CAUSAL};

} // namespace

// The 3317 graph: the padded copies hold each sequence at b * S, not at its origin, so origins
// past B * S neither write outside the workspace nor read the wrong tokens. Controls: compact
// origins at the same head dim, and head dim 8, which runs on the attention object without
// copies, at the same gapped origins.
TEST(TestGpuFlydslSdpaCdnaDispatch, PacksGappedOriginsPastTheTokenCountAtAHeadDimOffEight)
{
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
        for(const auto mask : CDNA_GAPPED_MASKS)
        {
            SCOPED_TRACE(static_cast<int>(mask));
            spec.mask = mask;
            expectCdnaMatchesReference(spec, BF16_TOLERANCE);
        }
    }
}

// A batch of 300 sequences (head dim 7, four heads over two key heads, the LSE) at gapped origins
// past B * S, with lengths on both sides: the compact tables hold 301 entries, more than the 256
// threads that write them.
TEST(TestGpuFlydslSdpaCdnaDispatch, PacksGappedOriginsInABatchOf300AtAHeadDimOffEight)
{
    auto spec = sdpaGappedBatchSpec(300, 4, 2, 7);
    for(const auto mask : CDNA_GAPPED_MASKS)
    {
        SCOPED_TRACE(static_cast<int>(mask));
        spec.mask = mask;
        expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    }
}

// Q, K, V, O and the LSE (head dim 53, four heads over two key heads) at origins past B * S:
// every sequence's copies and its O and LSE land at its own origin.
TEST(TestGpuFlydslSdpaCdnaDispatch, PacksGappedOriginsPastTheTokenCountWithLengthsOnBothSides)
{
    auto spec = cdnaGappedForm2Spec(53, DataType::BFLOAT16, 4, 2);
    for(const auto mask : CDNA_GAPPED_MASKS)
    {
        SCOPED_TRACE(static_cast<int>(mask));
        spec.mask = mask;
        expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    }
}

// seq_len_kv alone (seqused_k): only K and V are rebased; Q, O and the LSE keep their own table.
// K's sequences end at tokens 340, 70 and 162, past B * S = 120, with NaN in the slot tails.
TEST(TestGpuFlydslSdpaCdnaDispatch, PacksGappedKeyOriginsPastTheTokenCountAtAHeadDimOffEight)
{
    auto spec = cdnaGappedForm2Spec(53, DataType::BFLOAT16, 4, 2);
    spec.omitSeqLenQ = true;
    spec.packedOriginsQ.clear();
    spec.slotTailNan = true;
    for(const auto mask : CDNA_GAPPED_MASKS)
    {
        SCOPED_TRACE(static_cast<int>(mask));
        spec.mask = mask;
        expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    }
}

// Exact f32 at head dims 4 mod 8, PyTorch's nested mem-efficient varlen path: packed with
// lengths on both sides at gapped origins.
TEST(TestGpuFlydslSdpaCdnaDispatch, PacksGappedOriginsInF32AtAHeadDimFourModEight)
{
    for(const int64_t headDim : {int64_t{60}, int64_t{68}})
    {
        SCOPED_TRACE("head_dim " + std::to_string(headDim));
        auto spec = cdnaGappedForm2Spec(headDim, DataType::FLOAT, 4, 2);
        for(const auto mask : CDNA_GAPPED_MASKS)
        {
            SCOPED_TRACE(static_cast<int>(mask));
            spec.mask = mask;
            expectCdnaMatchesReference(spec, F32_TOLERANCE);
        }
    }
}

// The rebased Q's LSE is held in a scratch tensor at token-major strides {S*H, 1, H, 1} and
// copied out through Q's own gapped table: at two and four heads (one head cannot tell the
// layouts apart), with and without grouped keys, a real kernel writes and the copy reads those
// strides.
TEST(TestGpuFlydslSdpaCdnaDispatch, PacksGappedOriginsWithTwoAndFourHeadsAndTheLse)
{
    for(const auto& [heads, kvHeads] : {std::pair<int64_t, int64_t>{2, 2}, {4, 4}, {4, 2}})
    {
        SCOPED_TRACE("heads " + std::to_string(heads) + ", key heads " + std::to_string(kvHeads));
        auto spec = cdnaGappedForm2Spec(53, DataType::BFLOAT16, heads, kvHeads);
        for(const auto mask : CDNA_GAPPED_MASKS)
        {
            SCOPED_TRACE(static_cast<int>(mask));
            spec.mask = mask;
            expectCdnaMatchesReference(spec, BF16_TOLERANCE);
        }
    }
}

// ---------------------------------------------------------------------------
// Packed (THD) operands on the CDNA graph matcher: the LSE in either layout, batch strides no
// kernel reads, the packed bias decline's reason, and output uids that alias nothing.
// ---------------------------------------------------------------------------

namespace
{

/// cdnaPackedSpec() at one query row per sequence, where a packed LSE's sequence stride is the
/// only thing that places a token.
SdpaGraphSpec cdnaOneQueryRowPackedSpec()
{
    auto spec = cdnaPackedSpec();
    spec.seqLenQ = 1;
    setPacked(spec, {1, 1}, {200, 256});
    return spec;
}

TEST(TestFlydslSdpaCdnaPackedLse, AcceptsTheHeadMajorLayoutThroughQsTable)
{
    // [H, T]: a head's tokens one run apart, the sequence stride 1; with the sequences'
    // token count as the head stride, or a gap past it, with or without per-batch lengths.
    for(const bool withLengths : {false, true})
    {
        for(const auto headStride : {std::optional<int64_t>{}, std::optional<int64_t>{400}})
        {
            auto spec = cdnaPackedSpec();
            spec.statsSequenceMajor = false;
            spec.statsHeadStride = headStride;
            if(withLengths)
            {
                padThePackedSlots(spec);
            }
            const auto bound = cdnaGraphMatch(spec);
            ASSERT_TRUE(bound.has_value()) << withLengths;
            EXPECT_EQ(tryGetBoundInt(*bound, CDNA_STATS_TOKEN),
                      std::optional<int64_t>(FLYDSL_SDPA_RDNA_STATS_UID));
        }
    }
}

TEST(TestFlydslSdpaCdnaPackedLse, DeclinesANonPositiveSequenceStrideAtOneQueryRow)
{
    // At one query row the sequence extent is 1, but a packed LSE steps tokens by its sequence
    // stride, which must be positive in either layout.
    for(const bool sequenceMajor : {true, false})
    {
        SCOPED_TRACE(sequenceMajor ? "token-major" : "head-major");
        auto spec = cdnaOneQueryRowPackedSpec();
        spec.statsSequenceMajor = sequenceMajor;
        EXPECT_TRUE(cdnaGraphMatch(spec).has_value());
        for(const int64_t stride : {int64_t{0}, int64_t{-1}})
        {
            spec.statsSequenceStride = stride;
            EXPECT_FALSE(cdnaGraphMatch(spec).has_value()) << stride;
        }
    }
}

TEST(TestFlydslSdpaCdnaPackedBatchStride, IsNeverReadOnAPackedOperand)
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
            auto spec = cdnaPackedSpec();
            edit(spec, stride);
            EXPECT_TRUE(cdnaGraphMatch(spec).has_value()) << name << " " << stride;
        }
    }
    // A dense operand's batch stride places its batches: zero or negative declines.
    auto dense = cdnaSpec();
    dense.batch = 2;
    dense.stats = SdpaStats::LSE;
    ASSERT_TRUE(cdnaGraphMatch(dense).has_value());
    for(const auto& [name, edit] : operands)
    {
        for(const int64_t stride : {int64_t{0}, int64_t{-1}})
        {
            auto spec = dense;
            edit(spec, stride);
            EXPECT_FALSE(cdnaGraphMatch(spec).has_value()) << name << " " << stride;
        }
    }
}

TEST(TestFlydslSdpaCdnaPackedBiasDeclineLog, NamesPackedSequencesAsTheCause)
{
    // The same bias is served over dense operands, so the packing is the only cause.
    auto dense = cdnaSpec();
    dense.withBias = true;
    dense.biasDataType = DataType::BFLOAT16;
    auto packed = cdnaPackedSpec();
    packed.withBias = true;
    packed.biasDataType = DataType::BFLOAT16;

    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    EXPECT_TRUE(cdnaGraphMatch(dense).has_value());
    EXPECT_FALSE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "declined the graph [bias]"));

    EXPECT_FALSE(cdnaGraphMatch(packed).has_value());
    EXPECT_TRUE(
        recorder.hasLogContaining(HIPDNN_SEV_INFO, "flydsl_sdpa declined the graph [bias]"));
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO,
                                          "packed sequences do not support an additive bias"));
}

TEST(TestFlydslSdpaCdnaOutputUids, DeclinesAnOutputBoundToAnInputsUid)
{
    // O named by Q's uid is one buffer the kernels read and write at once; the graph is
    // otherwise a servable one (O has Q's shape).
    EXPECT_TRUE(cdnaGraphMatch(cdnaSpec()).has_value());
    auto aliased = cdnaSpec();
    aliased.outputTensorUid = FLYDSL_SDPA_RDNA_Q_UID;
    EXPECT_FALSE(cdnaGraphMatch(aliased).has_value());
}

TEST(TestFlydslSdpaCdnaOutputUids, KeepsAKeyAndAValueSharingAUid)
{
    // Both are only read.
    auto shared = cdnaSpec();
    shared.valueTensorUid = FLYDSL_SDPA_RDNA_K_UID;
    EXPECT_TRUE(cdnaGraphMatch(shared).has_value());
}

/// Two heads (where the LSE's two layouts differ) of @p spec, packed with the LSE head-major.
SdpaGraphSpec cdnaHeadMajorLse(SdpaGraphSpec spec, std::optional<int64_t> headStride = std::nullopt)
{
    spec.heads = 2;
    spec.kvHeads = 2;
    spec.statsSequenceMajor = false;
    spec.statsHeadStride = headStride;
    return spec;
}

} // namespace

// Head dim 7 pads to 8 on copies, and gapped origins rebase the sequences onto compact ones:
// the first sequence has no query rows (LEN_q = 0) and the second two. The workspace holds NaN
// when the launch starts, so a copy that reads a token it never wrote shows in O or the LSE.
TEST(TestGpuFlydslSdpaCdnaDispatch, PacksAnEmptyQuerySequenceOverRebasedOperandsInANanWorkspace)
{
    auto spec = sdpaGappedOriginsSpec(7, {16, 0});
    spec.heads = 2;
    spec.kvHeads = 2;
    spec.seqLensQ = {0, 2};
    spec.crossCheckWithCpuReference = false;
    spec.nanWorkspace = true;
    for(const auto mask : CDNA_GAPPED_MASKS)
    {
        SCOPED_TRACE(static_cast<int>(mask));
        spec.mask = mask;
        expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    }
}

// 1025 batches of 64 heads at head dim 7: 65600 (batch, head) planes of the padded copies, past
// the 65535 one grid axis holds, with the LSE.
TEST(TestGpuFlydslSdpaCdnaDispatch, ComputesMoreThan65535BatchHeadPlanesAtAHeadDimOffEight)
{
    SdpaGraphSpec spec;
    spec.batch = 1025;
    spec.heads = 64;
    spec.kvHeads = 64;
    spec.seqLenQ = 2;
    spec.seqLenKv = 2;
    spec.headDim = 7;
    spec.stats = SdpaStats::LSE;
    expectCdnaMatchesReference(spec, BF16_TOLERANCE);
}

// Head dim 64, compact packed with per-batch lengths: the LSE head-major (H, T) at the token
// count as its head stride, and at a stride with a gap past it, no element outside a sequence's
// rows written.
TEST(TestGpuFlydslSdpaCdnaDispatch, WritesAHeadMajorLseOfCompactPackedSequencesWithLengths)
{
    for(const auto headStride : {std::optional<int64_t>{}, std::optional<int64_t>{9}})
    {
        auto spec = cdnaHeadMajorLse(sdpaGappedOriginsSpec(64, {}), headStride);
        for(const auto mask : CDNA_GAPPED_MASKS)
        {
            SCOPED_TRACE(static_cast<int>(mask));
            spec.mask = mask;
            expectCdnaMatchesReference(spec, BF16_TOLERANCE);
        }
    }
}

// Head dim 7 with Q's origins gapped past the token count: the rebased Q's LSE is held in a
// scratch tensor and copied out head-major through Q's own table.
TEST(TestGpuFlydslSdpaCdnaDispatch, WritesAHeadMajorLseThroughGappedQueryOriginsAtAHeadDimOffEight)
{
    auto spec = cdnaHeadMajorLse(sdpaGappedOriginsSpec(7, {16, 0}));
    for(const auto mask : CDNA_GAPPED_MASKS)
    {
        SCOPED_TRACE(static_cast<int>(mask));
        spec.mask = mask;
        expectCdnaMatchesReference(spec, BF16_TOLERANCE);
    }
}

// Head-major packed Q/K/V/O ([H, T, D] with ragged_offset_multiplier == D), both direct (D=64)
// and through head-pad (D=7), compact and with per-batch lengths.
TEST(TestGpuFlydslSdpaCdnaDispatch, ServesHeadMajorPackedOperandsDirectAndHeadPadded)
{
    for(const int64_t headDim : {int64_t{64}, int64_t{7}})
    {
        for(const bool withLengths : {false, true})
        {
            SCOPED_TRACE("D=" + std::to_string(headDim)
                         + (withLengths ? " with lengths" : " compact"));
            auto spec = cdnaHeadMajorLse(sdpaGappedOriginsSpec(headDim, {}));
            spec.layout = SdpaLayout::BHSD;
            if(!withLengths)
            {
                spec.paddingMask = false;
                spec.seqLensQ.clear();
                spec.seqLensKv.clear();
            }
            for(const auto mask : CDNA_GAPPED_MASKS)
            {
                SCOPED_TRACE(static_cast<int>(mask));
                spec.mask = mask;
                expectCdnaMatchesReference(spec, BF16_TOLERANCE);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Unified forward varlen ABI, fp32 Dv != D pair, and tile-rebased bias matcher coverage
// ---------------------------------------------------------------------------

TEST(TestFlydslSdpaCdnaGraphMatch, BindsFiveIndependentRaggedTablesWithAndWithoutStats)
{
    constexpr int64_t Q_TAB = 910;
    constexpr int64_t K_TAB = 911;
    constexpr int64_t V_TAB = 912;
    constexpr int64_t O_TAB = 913;
    constexpr int64_t S_TAB = 914;
    const auto makeFiveTableGraph = [&](bool withStats) {
        auto spec = cdnaSpec();
        spec.batch = 2;
        spec.heads = 4;
        spec.kvHeads = 2;
        spec.seqLenQ = 8;
        spec.seqLenKv = 8;
        spec.stats = withStats ? SdpaStats::LSE : SdpaStats::NONE;
        setPacked(spec, {4, 4}, {4, 4});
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
        if(withStats)
        {
            addTable(S_TAB, "s_tab");
        }
        for(auto& tensor : graph->tensors)
        {
            if(tensor == nullptr)
            {
                continue;
            }
            if(tensor->uid == FLYDSL_SDPA_RDNA_Q_UID)
            {
                tensor->ragged_offset_tensor_uid = Q_TAB;
            }
            else if(tensor->uid == FLYDSL_SDPA_RDNA_K_UID)
            {
                tensor->ragged_offset_tensor_uid = K_TAB;
            }
            else if(tensor->uid == FLYDSL_SDPA_RDNA_V_UID)
            {
                tensor->ragged_offset_tensor_uid = V_TAB;
            }
            else if(tensor->uid == FLYDSL_SDPA_RDNA_O_UID)
            {
                tensor->ragged_offset_tensor_uid = O_TAB;
            }
            else if(withStats && tensor->uid == FLYDSL_SDPA_RDNA_STATS_UID)
            {
                tensor->ragged_offset_tensor_uid = S_TAB;
            }
        }
        flatbuffers::FlatBufferBuilder builder;
        builder.Finish(Graph::Pack(builder, graph.get()));
        return builder;
    };
    {
        const GraphFixture fixture(makeFiveTableGraph(true));
        const auto bound = matchesGraph(FLYDSL_SDPA_CDNA, fixture.context());
        ASSERT_TRUE(bound.has_value());
        const auto binding = flydsl_sdpa_cdna::flydslSdpaCdnaBinding(*bound);
        EXPECT_EQ(binding.raggedOffsetQ, Q_TAB);
        EXPECT_EQ(binding.raggedOffsetK, K_TAB);
        EXPECT_EQ(binding.raggedOffsetV, V_TAB);
        EXPECT_EQ(binding.raggedOffsetO, O_TAB);
        EXPECT_EQ(binding.raggedOffsetStats, S_TAB);
    }
    {
        const GraphFixture fixture(makeFiveTableGraph(false));
        const auto bound = matchesGraph(FLYDSL_SDPA_CDNA, fixture.context());
        ASSERT_TRUE(bound.has_value());
        const auto binding = flydsl_sdpa_cdna::flydslSdpaCdnaBinding(*bound);
        EXPECT_EQ(binding.raggedOffsetQ, Q_TAB);
        EXPECT_EQ(binding.raggedOffsetK, K_TAB);
        EXPECT_EQ(binding.raggedOffsetV, V_TAB);
        EXPECT_EQ(binding.raggedOffsetO, O_TAB);
        EXPECT_EQ(binding.raggedOffsetStats, flydsl_sdpa::NO_SEQ_LEN);
    }
}

TEST(TestFlydslSdpaCdnaGraphMatch, AcceptsElementAndArbitraryMultipliersAndDeclinesPastInt32)
{
    auto baseSpec = cdnaSpec();
    baseSpec.batch = 2;
    baseSpec.heads = 4;
    baseSpec.kvHeads = 2;
    baseSpec.seqLenQ = 8;
    baseSpec.seqLenKv = 8;
    setPacked(baseSpec, {4, 4}, {4, 4});

    for(const int64_t mul : {int64_t{1}, int64_t{7}, flydsl_sdpa::INT32_LIMIT})
    {
        auto spec = baseSpec;
        spec.raggedMultiplierOf[FLYDSL_SDPA_RDNA_Q_UID] = mul;
        spec.raggedMultiplierOf[FLYDSL_SDPA_RDNA_K_UID] = 1;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto bound = matchesGraph(FLYDSL_SDPA_CDNA, fixture.context());
        ASSERT_TRUE(bound.has_value()) << mul;
        EXPECT_EQ(flydsl_sdpa_cdna::flydslSdpaCdnaBinding(*bound).mulQ, mul);
    }
    {
        auto spec = baseSpec;
        spec.raggedMultiplierOf[FLYDSL_SDPA_RDNA_Q_UID] = flydsl_sdpa::INT32_LIMIT + 1;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_CDNA, fixture.context()).has_value());
    }
}

TEST(TestFlydslSdpaCdnaGraphMatch, DeclinesDenseLseWithPackedOperands)
{
    auto spec = cdnaSpec();
    spec.batch = 2;
    spec.heads = 4;
    spec.kvHeads = 2;
    spec.seqLenQ = 8;
    spec.seqLenKv = 8;
    spec.stats = SdpaStats::LSE;
    setPacked(spec, {4, 4}, {4, 4});
    spec.packedStats = false;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_CDNA, fixture.context()).has_value());
}

TEST(TestFlydslSdpaCdnaGraphMatch, ValidatesCuSeqLenRulesAndDeclinesDecodeAndDualwave)
{
    const auto buildCuGraph = [](bool paddingMask,
                                 std::optional<int64_t> cuQ,
                                 std::optional<int64_t> cuKv,
                                 std::optional<int64_t> seqQ,
                                 std::optional<int64_t> seqKv,
                                 bool packed,
                                 DataType cuType = DataType::INT32,
                                 int64_t cuStride = 1) {
        auto spec = cdnaSpec();
        spec.batch = 2;
        spec.heads = 4;
        spec.kvHeads = 2;
        spec.seqLenQ = 8;
        spec.seqLenKv = 8;
        if(packed)
        {
            setPacked(spec, {4, 4}, {4, 4});
        }
        using hipdnn_flatbuffers_sdk::data_objects::GetGraph;
        using hipdnn_flatbuffers_sdk::data_objects::Graph;
        using hipdnn_flatbuffers_sdk::data_objects::GraphT;
        using hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT;
        const auto built = buildFlydslSdpaRdnaGraph(spec);
        const std::unique_ptr<GraphT> graph(GetGraph(built.GetBufferPointer())->UnPack());
        const auto addAux = [&](int64_t uid,
                                const char* name,
                                DataType dt,
                                std::vector<int64_t> dims,
                                int64_t stride) {
            auto t = std::make_unique<TensorAttributesT>();
            t->uid = uid;
            t->name = name;
            t->data_type = dt;
            t->dims = std::move(dims);
            t->strides = {stride, 1, 1, 1};
            t->alignment = 4;
            graph->tensors.push_back(std::move(t));
        };
        if(cuQ.has_value())
        {
            addAux(*cuQ, "cu_q", cuType, {3, 1, 1, 1}, cuStride);
        }
        if(cuKv.has_value())
        {
            addAux(*cuKv, "cu_kv", cuType, {3, 1, 1, 1}, cuStride);
        }
        if(seqQ.has_value())
        {
            addAux(*seqQ, "seq_q", DataType::INT32, {2, 1, 1, 1}, 1);
        }
        if(seqKv.has_value())
        {
            addAux(*seqKv, "seq_kv", DataType::INT32, {2, 1, 1, 1}, 1);
        }
        for(auto& node : graph->nodes)
        {
            if(auto* sdpa = node->attributes.AsSdpaAttributes())
            {
                sdpa->padding_mask = paddingMask;
                sdpa->cu_seq_len_q_tensor_uid = cuQ;
                sdpa->cu_seq_len_kv_tensor_uid = cuKv;
                sdpa->seq_len_q_tensor_uid = seqQ;
                sdpa->seq_len_kv_tensor_uid = seqKv;
            }
        }
        flatbuffers::FlatBufferBuilder builder;
        builder.Finish(Graph::Pack(builder, graph.get()));
        return builder;
    };

    // Valid dense, packed, and mixed per-side forms accepted by CDNA prefill, declined by decode/dualwave.
    const auto decodeKernel = makeCdnaKernel("decode", 128, 0, "bf16", 256);
    const auto dualwaveKernel = makeCdnaKernel("dualwave", 128, 0, "bf16", 256);
    for(const bool packed : {false, true})
    {
        for(const auto& [cuQ, cuKv, seqQ, seqKv] :
            std::vector<std::tuple<std::optional<int64_t>,
                                   std::optional<int64_t>,
                                   std::optional<int64_t>,
                                   std::optional<int64_t>>>{{920, 921, std::nullopt, std::nullopt},
                                                            {920, std::nullopt, std::nullopt, 923},
                                                            {std::nullopt, 921, 922, std::nullopt}})
        {
            const GraphFixture fixture(buildCuGraph(true, cuQ, cuKv, seqQ, seqKv, packed));
            EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_CDNA, fixture.context()).has_value());
            if(const auto decodeBound = matchesGraph(FLYDSL_SDPA_CDNA_DECODE, fixture.context()))
            {
                EXPECT_FALSE(matchesCdnaKernel(fixture.context(), decodeKernel, *decodeBound));
            }
            if(const auto dualwaveBound
               = matchesGraph(FLYDSL_SDPA_CDNA_DUALWAVE, fixture.context()))
            {
                EXPECT_FALSE(matchesCdnaKernel(fixture.context(), dualwaveKernel, *dualwaveBound));
            }
        }
    }
    // Rule 1: bad dtype/stride on cu_seq_len_q declined.
    EXPECT_FALSE(
        matchesGraph(
            FLYDSL_SDPA_CDNA,
            GraphFixture(
                buildCuGraph(true, 920, 921, std::nullopt, std::nullopt, false, DataType::INT64))
                .context())
            .has_value());
    EXPECT_FALSE(
        matchesGraph(
            FLYDSL_SDPA_CDNA,
            GraphFixture(
                buildCuGraph(true, 920, 921, std::nullopt, std::nullopt, false, DataType::INT32, 2))
                .context())
            .has_value());
    // Rule 2: both seq_len_q and cu_seq_len_q on same side declined.
    EXPECT_FALSE(
        matchesGraph(FLYDSL_SDPA_CDNA,
                     GraphFixture(buildCuGraph(true, 920, 921, 922, std::nullopt, false)).context())
            .has_value());
    // Rule 3: cu_seq_len_* without padding_mask declined.
    EXPECT_FALSE(
        matchesGraph(FLYDSL_SDPA_CDNA,
                     GraphFixture(buildCuGraph(false, 920, 921, std::nullopt, std::nullopt, false))
                         .context())
            .has_value());
    // Rule 4: cu_seq_len_kv without Q length declined (even when packed).
    EXPECT_FALSE(
        matchesGraph(
            FLYDSL_SDPA_CDNA,
            GraphFixture(buildCuGraph(true, std::nullopt, 921, std::nullopt, std::nullopt, true))
                .context())
            .has_value());
}

TEST(TestFlydslSdpaCdnaKernelMatch, SelectsFloatPairKernelForDifferentHeadDims)
{
    struct PairCase
    {
        int64_t d;
        int64_t dv;
        int64_t bucket;
    };
    for(const auto& c : {PairCase{64, 32, 64}, PairCase{64, 96, 128}, PairCase{32, 24, 64}})
    {
        for(const bool packed : {false, true})
        {
            auto spec = cdnaSpec();
            spec.dataType = DataType::FLOAT;
            spec.headDim = c.d;
            spec.valueHeadDim = c.dv;
            if(packed)
            {
                spec.batch = 2;
                setPacked(spec, {4, 4}, {4, 4});
            }
            const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
            const auto bound = matchesGraph(FLYDSL_SDPA_CDNA, fixture.context());
            ASSERT_TRUE(bound.has_value()) << c.d << "/" << c.dv;
            const auto pairKernel = makeCdnaKernel(
                "generic", c.bucket, 0, "f32", c.bucket == 64 ? 256 : 128, 0, 1, 0, c.bucket, 1, 1);
            EXPECT_TRUE(matchesCdnaKernel(fixture.context(), pairKernel, *bound));
            const auto nonPairKernel
                = makeCdnaKernel("generic", c.bucket, 0, "f32", c.bucket == 64 ? 256 : 128);
            EXPECT_FALSE(matchesCdnaKernel(fixture.context(), nonPairKernel, *bound));
        }
    }
}

TEST(TestFlydslSdpaCdnaGraphMatch, BoundsBiasByQueryTileSpanAndDescribesStrideLimitDecline)
{
    // (66000 - 1) * 66000 > INT32_LIMIT, but tile span (255 * 66000) fits in int32.
    {
        auto spec = cdnaSpec();
        spec.seqLenQ = 66000;
        spec.seqLenKv = 66000;
        spec.withBias = true;
        spec.biasStrides = {0, 0, 66000, 1};
        spec.biasDims = {1, 1, 66000, 66000};
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_CDNA, fixture.context()).has_value());
    }
    // Permuted fp32 bias [B=3, Sq=10601, H=7, Sk_pad=11376] viewed as [B, H, Sq, Sk=11369]:
    // per-(B, H) view is 3.38 GB (> 2^31), while per-tile span (255 * 79632 + 11369) * 4 B = 81 MB
    // and batch/head strides fit in int32.
    {
        auto spec = cdnaSpec();
        spec.dataType = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
        spec.batch = 3;
        spec.heads = 7;
        spec.kvHeads = 7;
        spec.seqLenQ = 10601;
        spec.seqLenKv = 11369;
        spec.headDim = 120;
        spec.valueHeadDim = 120;
        spec.withBias = true;
        spec.biasDataType = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
        spec.biasDims = {3, 7, 10601, 11369};
        spec.biasStrides = {int64_t{10601} * 7 * 11376, 11376, int64_t{7} * 11376, 1};
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_CDNA, fixture.context()).has_value());
    }
    // Query-tile span > INT32_LIMIT is declined.
    {
        auto spec = cdnaSpec();
        spec.seqLenQ = 300;
        spec.seqLenKv = 64;
        spec.withBias = true;
        spec.biasDims = {1, 1, 300, 64};
        using hipdnn_flatbuffers_sdk::data_objects::GetGraph;
        using hipdnn_flatbuffers_sdk::data_objects::Graph;
        using hipdnn_flatbuffers_sdk::data_objects::GraphT;
        const auto built = buildFlydslSdpaRdnaGraph(spec);
        const std::unique_ptr<GraphT> graph(GetGraph(built.GetBufferPointer())->UnPack());
        for(auto& tensor : graph->tensors)
        {
            if(tensor != nullptr && tensor->uid == FLYDSL_SDPA_RDNA_BIAS_UID)
            {
                tensor->strides = {0, 0, 10000000, 1};
            }
        }
        flatbuffers::FlatBufferBuilder builder;
        builder.Finish(Graph::Pack(builder, graph.get()));
        const GraphFixture fixture(std::move(builder));
        EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_CDNA, fixture.context()).has_value());
    }
    // describeBiasDecline names batch/head stride > INT32_LIMIT.
    {
        auto spec = cdnaSpec();
        spec.heads = 2;
        spec.kvHeads = 2;
        spec.withBias = true;
        using hipdnn_flatbuffers_sdk::data_objects::GetGraph;
        using hipdnn_flatbuffers_sdk::data_objects::Graph;
        using hipdnn_flatbuffers_sdk::data_objects::GraphT;
        const auto built = buildFlydslSdpaRdnaGraph(spec);
        const std::unique_ptr<GraphT> graph(GetGraph(built.GetBufferPointer())->UnPack());
        for(auto& tensor : graph->tensors)
        {
            if(tensor != nullptr && tensor->uid == FLYDSL_SDPA_RDNA_BIAS_UID)
            {
                tensor->dims = {1, 2, 256, 256};
                tensor->strides = {0, flydsl_sdpa::INT32_LIMIT + 1, 256, 1};
            }
        }
        flatbuffers::FlatBufferBuilder builder;
        builder.Finish(Graph::Pack(builder, graph.get()));
        const GraphFixture fixture(std::move(builder));
        const auto* q = flydsl_sdpa::findTensor(fixture.context(), FLYDSL_SDPA_RDNA_Q_UID);
        const auto* k = flydsl_sdpa::findTensor(fixture.context(), FLYDSL_SDPA_RDNA_K_UID);
        const auto* v = flydsl_sdpa::findTensor(fixture.context(), FLYDSL_SDPA_RDNA_V_UID);
        const auto* bias = flydsl_sdpa::findTensor(fixture.context(), FLYDSL_SDPA_RDNA_BIAS_UID);
        ASSERT_NE(q, nullptr);
        ASSERT_NE(k, nullptr);
        ASSERT_NE(bias, nullptr);
        const auto msg = flydsl_sdpa_cdna::describeBiasDecline(
            bias, FLYDSL_SDPA_RDNA_BIAS_UID, flydsl_sdpa_cdna::problemFor(*q, *k, v));
        EXPECT_NE(msg.find("exceeds the 32-bit limit"), std::string::npos) << msg;
    }
}

TEST(TestFlydslSdpaCdnaKernelMatch, DualwaveQkMaskServesMultipleOfEightUpToBucket)
{
    const auto kernel = makeCdnaKernel("dualwave", 128, 0, "bf16", 128, 0, 1, 0, std::nullopt, 1);
    const auto admits = [&kernel](int64_t hdQ, int64_t hdV) {
        auto spec = cdnaSpec();
        spec.headDim = hdQ;
        spec.valueHeadDim = hdV;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto bound = matchesGraph(FLYDSL_SDPA_CDNA, fixture.context());
        return bound.has_value() && matchesCdnaKernel(fixture.context(), kernel, *bound);
    };
    EXPECT_TRUE(admits(72, 72));
    EXPECT_TRUE(admits(80, 80));
    EXPECT_TRUE(admits(112, 112));
    EXPECT_TRUE(admits(128, 128));
    EXPECT_FALSE(admits(74, 74));
    EXPECT_FALSE(admits(136, 136));
    EXPECT_FALSE(admits(80, 64));
}

TEST(TestFlydslSdpaCdnaCandidateSplits, HandlesSwaMlaSaturationAndChunkedWorkspaceCaps)
{
    using flydsl_sdpa_cdna::candidateSplits;
    using flydsl_sdpa_cdna::CdnaTile;
    using flydsl_sdpa_cdna::NO_WINDOW;
    using flydsl_sdpa_cdna::SdpaProblem;
    using flydsl_sdpa_cdna::splitWorkspaceBytes;

    const CdnaTile decode64{false, 64, true, true, 1, 0};
    const CdnaTile decode128{false, 128, true, true, 1, 0};
    const CdnaTile decodeMla{false, 64, true, true, 4, 128};

    // 1. SWA=128 decode never splits (effectiveKvLen <= 128).
    {
        SdpaProblem p{64,
                      64,
                      8,
                      8,
                      1,
                      4096,
                      64,
                      64,
                      hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16};
        EXPECT_EQ(candidateSplits(p, decode64, 256, 1, 4095, 3968), 1);
    }
    // 2. SWA=1024 decode splits by effective window (1024), not Skv (32768).
    {
        SdpaProblem p{16,
                      8,
                      1,
                      1,
                      1,
                      32768,
                      256,
                      256,
                      hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16};
        EXPECT_EQ(candidateSplits(p, decode128, 304, 1, 32767, 31744), 4);
    }
    // 3. dv_split=4 MLA keeps wgPerCu=4..6 (not 2).
    {
        SdpaProblem p{32,
                      64,
                      1,
                      1,
                      1,
                      32768,
                      576,
                      512,
                      hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16};
        EXPECT_EQ(candidateSplits(p, decodeMla, 256, 1, 32767, NO_WINDOW), 12);
        EXPECT_EQ(candidateSplits(p, decodeMla, 304, 1, 32767, NO_WINDOW), 14);
        EXPECT_EQ(candidateSplits(p, decodeMla, 104, 1, 32767, NO_WINDOW), 3);
    }
    // 4. Saturated grid (totalGrid >= 2 * CU) never splits.
    {
        SdpaProblem p{128,
                      64,
                      8,
                      8,
                      1,
                      2048,
                      128,
                      128,
                      hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16};
        EXPECT_EQ(candidateSplits(p, decode64, 256, 1, 2047, NO_WINDOW), 1);
    }
    // 5. Chunked prefill (Sq > 1) caps splits <= 16 and workspace <= 32 MiB.
    {
        SdpaProblem p{1,
                      8,
                      1,
                      1,
                      512,
                      32768,
                      256,
                      256,
                      hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16};
        const int64_t splits = candidateSplits(p, decode128, 256, 1, 32256, NO_WINDOW);
        EXPECT_LE(splits, 16);
        EXPECT_EQ(splits, 7);
        const auto ws = splitWorkspaceBytes(p, splits);
        ASSERT_TRUE(ws.has_value());
        EXPECT_LE(*ws, size_t{32} * 1024 * 1024);
    }
    // 6. MTP8 (Sq=8) caps splits <= 16.
    {
        SdpaProblem p{32,
                      8,
                      1,
                      1,
                      8,
                      32768,
                      128,
                      128,
                      hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16};
        EXPECT_EQ(candidateSplits(p, decode64, 256, 1, 32760, NO_WINDOW), 16);
    }
    // 7. gfx90a under-occupied decode (grid=64 <= 104, Sq=1) uses wgPerCu=6.
    {
        SdpaProblem p{64,
                      8,
                      1,
                      1,
                      1,
                      32768,
                      128,
                      128,
                      hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16};
        EXPECT_EQ(candidateSplits(p, decode64, 104, 1, 32767, NO_WINDOW), 9);
    }
}

TEST(TestFlydslSdpaCdnaKernelMatch, DecodeD64QkMaskServesSmallHeadDimWithHighSplits)
{
    using flydsl_sdpa_cdna::candidateSplits;
    using flydsl_sdpa_cdna::CdnaTile;
    using flydsl_sdpa_cdna::NO_WINDOW;
    using flydsl_sdpa_cdna::SdpaProblem;
    using flydsl_sdpa_cdna::splitWorkspaceBytes;

    const auto kernel = makeCdnaKernel("decode", 64, 0, "bf16", 32, 0, 1, 0, 64, 1);
    const auto admits = [&kernel](int64_t hdQ, int64_t hdV) {
        auto spec = cdnaSpec();
        spec.batch = 1;
        spec.heads = 8;
        spec.kvHeads = 8;
        spec.seqLenQ = 8;
        spec.seqLenKv = 4096;
        spec.headDim = hdQ;
        spec.valueHeadDim = hdV;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto bound = matchesGraph(FLYDSL_SDPA_CDNA_DECODE, fixture.context());
        return bound.has_value() && matchesCdnaKernel(fixture.context(), kernel, *bound);
    };
    EXPECT_TRUE(admits(16, 16));
    EXPECT_TRUE(admits(24, 24));
    EXPECT_TRUE(admits(32, 32));
    EXPECT_TRUE(admits(56, 56));
    EXPECT_TRUE(admits(64, 64));
    EXPECT_FALSE(admits(18, 18));
    EXPECT_FALSE(admits(72, 72));
    EXPECT_FALSE(admits(16, 32));

    const CdnaTile decode32{false, 32, true, true, 1, 0};
    const SdpaProblem sam2D16{
        1, 8, 8, 8, 8, 4096, 16, 16, hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16};
    for(const int cu : {104, 256, 304})
    {
        const int64_t splits = candidateSplits(sam2D16, decode32, cu, 0, 0, NO_WINDOW);
        EXPECT_EQ(splits, 16) << "cu=" << cu;
        const auto ws = splitWorkspaceBytes(sam2D16, splits);
        ASSERT_TRUE(ws.has_value());
        EXPECT_EQ(*ws, size_t{1} * 8 * 8 * 16 * (16 + 1) * sizeof(float));
    }
}

TEST(TestGpuFlydslSdpaCdnaDispatch, DecodeD64QkMaskSplitsAtHeadDim16)
{
    SdpaGraphSpec base;
    base.batch = 1;
    base.heads = 8;
    base.kvHeads = 8;
    base.seqLenQ = 8;
    base.seqLenKv = 4096;
    base.headDim = 16;
    base.layout = SdpaLayout::BSHD;
    base.scale = 0.25F;
    base.stats = SdpaStats::LSE;
    for(const auto dataType : {DataType::BFLOAT16, DataType::HALF})
    {
        for(const auto mask : {SdpaMask::NONE, SdpaMask::BOTTOM_RIGHT_CAUSAL})
        {
            SCOPED_TRACE(std::string(dataType == DataType::HALF ? "f16" : "bf16")
                         + (mask == SdpaMask::NONE ? " none" : " bottom-right causal"));
            auto spec = base;
            spec.dataType = dataType;
            spec.mask = mask;
            expectCdnaMatchesReference(spec, BF16_TOLERANCE, FLYDSL_SDPA_CDNA_DECODE);
        }
    }
}

TEST(TestGpuFlydslSdpaCdnaDispatch, ServesFloatZeroAndNegativeScalesWithVectorizedZeroBias)
{
    for(const int64_t headDim : {32, 64})
    {
        for(const float scale : {0.0F, -0.3F})
        {
            SCOPED_TRACE("D=" + std::to_string(headDim) + " scale=" + std::to_string(scale));
            auto spec = cdnaF32GpuSpec();
            spec.headDim = headDim;
            spec.seqLenQ = 64;
            spec.seqLenKv = 256;
            spec.scaleKind = SdpaScale::VALUE;
            spec.scale = scale;
            spec.stats = SdpaStats::LSE;
            expectCdnaMatchesReference(spec, F32_TOLERANCE);
        }
    }
}

TEST(TestGpuFlydslSdpaCdnaDispatch, DualwaveHandlesMixedMinusInfinityPerHeadSinks)
{
    const float negInf = -std::numeric_limits<float>::infinity();
    const std::vector<float> mixedSinks{0.5F, negInf, 1.25F, negInf, -0.5F, negInf, 0.25F, negInf};
    {
        SCOPED_TRACE("sliding-window-d128-sink");
        auto spec = cdnaStandardSpec();
        spec.headDim = 128;
        spec.heads = 8;
        spec.kvHeads = 2;
        spec.seqLenQ = 128;
        spec.seqLenKv = 128;
        spec.mask = SdpaMask::SLIDING_WINDOW;
        spec.leftBound = 64;
        spec.valueLayout = SdpaLayout::BHSD;
        spec.withSink = true;
        spec.stats = SdpaStats::LSE;
        expectCdnaMatchesReference(spec, BF16_TOLERANCE, FLYDSL_SDPA_CDNA_DUALWAVE, 1, mixedSinks);
    }
    {
        SCOPED_TRACE("bottom-right-keyless-d128-sink");
        auto spec = cdnaStandardSpec();
        spec.headDim = 128;
        spec.heads = 8;
        spec.kvHeads = 2;
        spec.seqLenQ = 160;
        spec.seqLenKv = 128;
        spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
        spec.leftBound = 64;
        spec.valueLayout = SdpaLayout::BHSD;
        spec.withSink = true;
        spec.stats = SdpaStats::LSE;
        expectCdnaMatchesReference(spec, BF16_TOLERANCE, FLYDSL_SDPA_CDNA_DUALWAVE, 1, mixedSinks);
    }
    {
        SCOPED_TRACE("headDim96-qkm1-no-sink");
        auto spec = cdnaStandardSpec();
        spec.headDim = 96;
        spec.heads = 8;
        spec.kvHeads = 2;
        spec.seqLenQ = 128;
        spec.seqLenKv = 128;
        spec.mask = SdpaMask::SLIDING_WINDOW;
        spec.leftBound = 64;
        spec.valueLayout = SdpaLayout::BHSD;
        spec.withSink = false;
        spec.stats = SdpaStats::LSE;
        expectCdnaMatchesReference(spec, BF16_TOLERANCE, FLYDSL_SDPA_CDNA_DUALWAVE);
    }
}

TEST(TestGpuFlydslSdpaCdnaDispatch, ServesHeadDim512ShortQueryAndPackedSequences)
{
    {
        SCOPED_TRACE("short-query");
        auto shortQ = cdnaSpec();
        shortQ.heads = 4;
        shortQ.kvHeads = 1;
        shortQ.headDim = 512;
        shortQ.seqLenQ = 16;
        shortQ.seqLenKv = 256;
        shortQ.stats = SdpaStats::LSE;
        expectCdnaMatchesReference(shortQ, BF16_TOLERANCE, FLYDSL_SDPA_CDNA);
    }
    {
        SCOPED_TRACE("packed-lse");
        auto packed = packedGpuSpec();
        packed.heads = 4;
        packed.kvHeads = 1;
        packed.headDim = 512;
        setPacked(packed, {16, 32, 0}, {128, 64, 33});
        packed.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
        expectCdnaMatchesReference(packed, BF16_TOLERANCE, FLYDSL_SDPA_CDNA);
    }
    {
        SCOPED_TRACE("packed-no-lse");
        auto noLse = packedGpuSpec();
        noLse.heads = 4;
        noLse.kvHeads = 1;
        noLse.headDim = 512;
        noLse.stats = SdpaStats::NONE;
        setPacked(noLse, {16, 32, 0}, {128, 64, 33});
        noLse.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
        expectCdnaMatchesReference(noLse, BF16_TOLERANCE, FLYDSL_SDPA_CDNA);
    }
    {
        SCOPED_TRACE("packed-empty-kv");
        auto emptyKv = packedGpuSpec();
        emptyKv.heads = 4;
        emptyKv.kvHeads = 1;
        emptyKv.headDim = 512;
        setPacked(emptyKv, {16, 20, 0}, {128, 0, 33});
        emptyKv.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
        expectCdnaMatchesReference(emptyKv, BF16_TOLERANCE, FLYDSL_SDPA_CDNA);
    }
    {
        SCOPED_TRACE("cu-seq-len");
        auto cuSpec = cdnaSpec();
        cuSpec.batch = 3;
        cuSpec.heads = 4;
        cuSpec.kvHeads = 1;
        cuSpec.headDim = 512;
        cuSpec.seqLenQ = 32;
        cuSpec.seqLenKv = 128;
        cuSpec.stats = SdpaStats::LSE;
        cuSpec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
        setPadding(cuSpec, {16, 20, 0}, {128, 64, 33});
        using hipdnn_flatbuffers_sdk::data_objects::GetGraph;
        using hipdnn_flatbuffers_sdk::data_objects::Graph;
        using hipdnn_flatbuffers_sdk::data_objects::GraphT;
        using hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT;
        const auto built = buildFlydslSdpaRdnaGraph(cuSpec);
        const std::unique_ptr<GraphT> graph(GetGraph(built.GetBufferPointer())->UnPack());
        const auto addCu = [&](int64_t uid, const char* name) {
            auto t = std::make_unique<TensorAttributesT>();
            t->uid = uid;
            t->name = name;
            t->data_type = DataType::INT32;
            t->dims = {cuSpec.batch + 1, 1, 1, 1};
            t->strides = {1, 1, 1, 1};
            t->alignment = 4;
            graph->tensors.push_back(std::move(t));
        };
        addCu(920, "cu_q");
        addCu(921, "cu_kv");
        for(auto& node : graph->nodes)
        {
            if(auto* sdpa = node->attributes.AsSdpaAttributes())
            {
                sdpa->padding_mask = true;
                sdpa->cu_seq_len_q_tensor_uid = 920;
                sdpa->cu_seq_len_kv_tensor_uid = 921;
                sdpa->seq_len_q_tensor_uid = std::nullopt;
                sdpa->seq_len_kv_tensor_uid = std::nullopt;
            }
        }
        flatbuffers::FlatBufferBuilder builder;
        builder.Finish(Graph::Pack(builder, graph.get()));
        expectCdnaGraphMatchesReference(
            std::move(builder), cuSpec, BF16_TOLERANCE, FLYDSL_SDPA_CDNA);
    }
    {
        SCOPED_TRACE("packed-mul-one");
        auto mulOne = packedGpuSpec();
        mulOne.heads = 4;
        mulOne.kvHeads = 1;
        mulOne.headDim = 512;
        mulOne.stats = SdpaStats::NONE;
        setPacked(mulOne, {16, 32, 0}, {128, 64, 33});
        mulOne.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
        mulOne.raggedMultiplierOf[FLYDSL_SDPA_RDNA_Q_UID] = 1;
        mulOne.raggedMultiplierOf[FLYDSL_SDPA_RDNA_K_UID] = 1;
        mulOne.raggedMultiplierOf[FLYDSL_SDPA_RDNA_V_UID] = 1;
        mulOne.raggedMultiplierOf[FLYDSL_SDPA_RDNA_O_UID] = 1;
        expectCdnaMatchesReference(mulOne, BF16_TOLERANCE, FLYDSL_SDPA_CDNA);
    }
}

TEST(TestGpuFlydslSdpaCdnaDispatch, DecodeD64QkMaskServesNarrowAndPaddedShapes)
{
    for(const int64_t headDim : {8, 56})
    {
        for(const auto dataType : {DataType::BFLOAT16, DataType::HALF})
        {
            SCOPED_TRACE("D=" + std::to_string(headDim));
            SdpaGraphSpec spec;
            spec.batch = 1;
            spec.heads = 8;
            spec.kvHeads = 8;
            spec.seqLenQ = 8;
            spec.seqLenKv = 4096;
            spec.headDim = headDim;
            spec.dataType = dataType;
            spec.layout = SdpaLayout::BSHD;
            spec.scale = 0.25F;
            spec.stats = SdpaStats::LSE;
            spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
            expectCdnaMatchesReference(spec, BF16_TOLERANCE, FLYDSL_SDPA_CDNA_DECODE);
        }
    }

    SdpaGraphSpec padded;
    padded.batch = 2;
    padded.heads = 8;
    padded.kvHeads = 8;
    padded.seqLenQ = 8;
    padded.seqLenKv = 4096;
    padded.headDim = 56;
    padded.dataType = DataType::BFLOAT16;
    padded.layout = SdpaLayout::BSHD;
    padded.scale = 0.25F;
    padded.stats = SdpaStats::LSE;
    padded.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    setPadding(padded, {8, 3}, {4096, 2048});
    expectCdnaMatchesReference(padded, BF16_TOLERANCE, FLYDSL_SDPA_CDNA_DECODE);
}

TEST(TestGpuFlydslSdpaCdnaDispatch, ServesFloatMinFiniteVectorizedBiasWithoutZeroingOutput)
{
    for(const int64_t headDim : {32, 64})
    {
        for(const bool causal : {false, true})
        {
            SCOPED_TRACE(::testing::Message() << "D=" << headDim << " causal=" << causal);
            auto spec = cdnaF32GpuSpec();
            spec.headDim = headDim;
            spec.seqLenQ = 32;
            spec.seqLenKv = 16;
            spec.withBias = true;
            spec.biasDataType = DataType::FLOAT;
            spec.biasMasksRows = true;
            spec.stats = SdpaStats::LSE;
            spec.scaleKind = SdpaScale::VALUE;
            spec.scale = 1.0F / std::sqrt(static_cast<float>(headDim));
            if(causal)
            {
                spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
            }
            expectCdnaMatchesReference(spec, F32_TOLERANCE);
        }
    }
}

TEST(TestGpuFlydslSdpaCdnaDispatch, DualwavePropagatesNonFiniteSinkToOutputAndLse)
{
    const auto deviceProps = packedArchDeviceProperties();
    if(deviceProps.gcnArchName.rfind("gfx950", 0) != 0)
    {
        GTEST_SKIP() << "dualwave non-finite sink test requires gfx950 (found "
                     << deviceProps.gcnArchName << ")";
    }

    SdpaGraphSpec spec = cdnaStandardSpec();
    spec.headDim = 128;
    spec.heads = 4;
    spec.kvHeads = 1;
    spec.seqLenQ = 128;
    spec.seqLenKv = 128;
    spec.valueLayout = SdpaLayout::BHSD;
    spec.withSink = true;
    spec.stats = SdpaStats::LSE;

    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec), deviceProps);
    const auto bound = matchesGraph(FLYDSL_SDPA_CDNA, fixture.context());
    ASSERT_TRUE(bound.has_value());
    const auto candidates = stagedCdnaCandidates(fixture.context(), *bound);
    std::vector<KernelDefinition> dualwaveCandidates;
    for(const auto& kernel : candidates)
    {
        if(&cdnaEngineFor(kernel) == &FLYDSL_SDPA_CDNA_DUALWAVE)
        {
            dualwaveCandidates.push_back(kernel);
        }
    }
    if(dualwaveCandidates.empty())
    {
        reportUnstaged(shippedOpFor(FLYDSL_SDPA_CDNA_DUALWAVE),
                       "no dualwave sink object staged for gfx950");
        return;
    }

    const int64_t b = spec.batch;
    const int64_t h = spec.heads;
    const int64_t hk = spec.kvHeads;
    const int64_t s = spec.seqLenQ;
    const int64_t skv = spec.seqLenKv;
    const int64_t d = spec.headDim;
    const auto qCount = static_cast<size_t>(b * s * h * d);
    const auto kvCount = static_cast<size_t>(b * skv * hk * d);
    const auto oCount = qCount;
    const auto statsCount = static_cast<size_t>(b * h * s);

    const auto q = fillValues<Bf16>(qCount, 1U);
    const auto k = fillValues<Bf16>(kvCount, 2U);
    const auto v = fillValues<Bf16>(kvCount, 3U);
    const std::vector<float> sinkLogits{
        0.5F,
        std::numeric_limits<float>::quiet_NaN(),
        -0.5F,
        std::numeric_limits<float>::infinity(),
    };

    struct DeviceBufferGuard
    {
        void* ptr = nullptr;
        DeviceBufferGuard() = default;
        DeviceBufferGuard(const DeviceBufferGuard&) = delete;
        DeviceBufferGuard& operator=(const DeviceBufferGuard&) = delete;
        DeviceBufferGuard(DeviceBufferGuard&&) = delete;
        DeviceBufferGuard& operator=(DeviceBufferGuard&&) = delete;
        ~DeviceBufferGuard()
        {
            if(ptr != nullptr)
            {
                static_cast<void>(hipFree(ptr));
            }
        }
    };

    DeviceBufferGuard qDev;
    DeviceBufferGuard kDev;
    DeviceBufferGuard vDev;
    DeviceBufferGuard oDev;
    DeviceBufferGuard statsDev;
    DeviceBufferGuard sinkDev;
    ASSERT_EQ(hipSuccess, hipMalloc(&qDev.ptr, qCount * sizeof(Bf16)));
    ASSERT_EQ(hipSuccess, hipMalloc(&kDev.ptr, kvCount * sizeof(Bf16)));
    ASSERT_EQ(hipSuccess, hipMalloc(&vDev.ptr, kvCount * sizeof(Bf16)));
    ASSERT_EQ(hipSuccess, hipMalloc(&oDev.ptr, oCount * sizeof(Bf16)));
    ASSERT_EQ(hipSuccess, hipMalloc(&statsDev.ptr, statsCount * sizeof(float)));
    ASSERT_EQ(hipSuccess, hipMalloc(&sinkDev.ptr, sinkLogits.size() * sizeof(float)));
    ASSERT_EQ(hipSuccess,
              hipMemcpy(qDev.ptr, q.data(), qCount * sizeof(Bf16), hipMemcpyHostToDevice));
    ASSERT_EQ(hipSuccess,
              hipMemcpy(kDev.ptr, k.data(), kvCount * sizeof(Bf16), hipMemcpyHostToDevice));
    ASSERT_EQ(hipSuccess,
              hipMemcpy(vDev.ptr, v.data(), kvCount * sizeof(Bf16), hipMemcpyHostToDevice));
    ASSERT_EQ(hipSuccess,
              hipMemcpy(sinkDev.ptr,
                        sinkLogits.data(),
                        sinkLogits.size() * sizeof(float),
                        hipMemcpyHostToDevice));

    std::vector<hipdnnPluginDeviceBuffer_t> buffers{
        {FLYDSL_SDPA_RDNA_Q_UID, qDev.ptr},
        {FLYDSL_SDPA_RDNA_K_UID, kDev.ptr},
        {FLYDSL_SDPA_RDNA_V_UID, vDev.ptr},
        {FLYDSL_SDPA_RDNA_O_UID, oDev.ptr},
        {FLYDSL_SDPA_RDNA_STATS_UID, statsDev.ptr},
        {FLYDSL_SDPA_RDNA_SINK_UID, sinkDev.ptr},
    };

    const auto oStrides = sdpaStrides(spec.layout, h, s, d);
    const auto& handler = dispatchHandler(FLYDSL_SDPA_CDNA_DUALWAVE);
    const Handle handle;
    for(const auto& kernel : dualwaveCandidates)
    {
        SCOPED_TRACE(kernel.name);
        const auto prepared = handler.prepare(fixture.context(), *bound, kernel);
        ASSERT_NE(prepared, nullptr);
        const auto workspaceBytes = handler.workspaceBytes(fixture.context(), *bound, kernel);
        const GuardedWorkspace workspace(workspaceBytes);
        ASSERT_EQ(hipSuccess, hipMemset(oDev.ptr, 0, oCount * sizeof(Bf16)));
        ASSERT_EQ(hipSuccess, hipMemset(statsDev.ptr, 0, statsCount * sizeof(float)));
        handler.launch(handle,
                       *prepared,
                       buffers.data(),
                       static_cast<uint32_t>(buffers.size()),
                       workspace.get());
        ASSERT_EQ(hipSuccess, hipDeviceSynchronize());

        std::vector<Bf16> oHost(oCount);
        std::vector<float> statsHost(statsCount);
        ASSERT_EQ(hipSuccess,
                  hipMemcpy(oHost.data(), oDev.ptr, oCount * sizeof(Bf16), hipMemcpyDeviceToHost));
        ASSERT_EQ(
            hipSuccess,
            hipMemcpy(
                statsHost.data(), statsDev.ptr, statsCount * sizeof(float), hipMemcpyDeviceToHost));

        for(int64_t hi = 0; hi < h; ++hi)
        {
            const bool expectNan = !std::isfinite(sinkLogits[static_cast<size_t>(hi)]);
            for(int64_t si = 0; si < s; ++si)
            {
                const float lseVal = statsHost[static_cast<size_t>(hi * s + si)];
                if(expectNan)
                {
                    ASSERT_TRUE(std::isnan(lseVal))
                        << "head=" << hi << " row=" << si << " lse=" << lseVal;
                }
                else
                {
                    ASSERT_TRUE(std::isfinite(lseVal))
                        << "head=" << hi << " row=" << si << " lse=" << lseVal;
                }
                for(int64_t di = 0; di < d; ++di)
                {
                    const auto off = static_cast<size_t>(hi * oStrides[1] + si * oStrides[2]
                                                         + di * oStrides[3]);
                    const auto oVal = static_cast<float>(oHost[off]);
                    if(expectNan)
                    {
                        ASSERT_TRUE(std::isnan(oVal))
                            << "head=" << hi << " row=" << si << " d=" << di << " o=" << oVal;
                    }
                    else
                    {
                        ASSERT_TRUE(std::isfinite(oVal))
                            << "head=" << hi << " row=" << si << " d=" << di << " o=" << oVal;
                    }
                }
            }
        }
    }
}

namespace
{

class ScopedHipStream
{
public:
    ScopedHipStream() = default;
    ScopedHipStream(const ScopedHipStream&) = delete;
    ScopedHipStream& operator=(const ScopedHipStream&) = delete;
    ScopedHipStream(ScopedHipStream&&) = delete;
    ScopedHipStream& operator=(ScopedHipStream&&) = delete;

    ~ScopedHipStream()
    {
        if(_stream != nullptr)
        {
            static_cast<void>(hipStreamDestroy(_stream));
        }
    }

    hipError_t create()
    {
        return hipStreamCreateWithFlags(&_stream, hipStreamNonBlocking);
    }

    hipStream_t get() const
    {
        return _stream;
    }

private:
    hipStream_t _stream = nullptr;
};

class ScopedHipGraph
{
public:
    ScopedHipGraph() = default;
    ScopedHipGraph(const ScopedHipGraph&) = delete;
    ScopedHipGraph& operator=(const ScopedHipGraph&) = delete;
    ScopedHipGraph(ScopedHipGraph&&) = delete;
    ScopedHipGraph& operator=(ScopedHipGraph&&) = delete;

    ~ScopedHipGraph()
    {
        if(_graph != nullptr)
        {
            static_cast<void>(hipGraphDestroy(_graph));
        }
    }

    hipGraph_t* out()
    {
        return &_graph;
    }

    hipGraph_t get() const
    {
        return _graph;
    }

private:
    hipGraph_t _graph = nullptr;
};

class ScopedHipGraphExec
{
public:
    ScopedHipGraphExec() = default;
    ScopedHipGraphExec(const ScopedHipGraphExec&) = delete;
    ScopedHipGraphExec& operator=(const ScopedHipGraphExec&) = delete;
    ScopedHipGraphExec(ScopedHipGraphExec&&) = delete;
    ScopedHipGraphExec& operator=(ScopedHipGraphExec&&) = delete;

    ~ScopedHipGraphExec()
    {
        if(_exec != nullptr)
        {
            static_cast<void>(hipGraphExecDestroy(_exec));
        }
    }

    hipGraphExec_t* out()
    {
        return &_exec;
    }

    hipGraphExec_t get() const
    {
        return _exec;
    }

private:
    hipGraphExec_t _exec = nullptr;
};

class ScopedDeviceMem
{
public:
    ScopedDeviceMem() = default;
    ScopedDeviceMem(const ScopedDeviceMem&) = delete;
    ScopedDeviceMem& operator=(const ScopedDeviceMem&) = delete;
    ScopedDeviceMem(ScopedDeviceMem&&) = delete;
    ScopedDeviceMem& operator=(ScopedDeviceMem&&) = delete;

    ~ScopedDeviceMem()
    {
        if(_ptr != nullptr)
        {
            static_cast<void>(hipFree(_ptr));
        }
    }

    hipError_t allocate(size_t bytes)
    {
        if(bytes == 0)
        {
            return hipSuccess;
        }
        return hipMalloc(&_ptr, bytes);
    }

    void* get() const
    {
        return _ptr;
    }

private:
    void* _ptr = nullptr;
};

class ScopedSerializedContext
{
public:
    explicit ScopedSerializedContext(Handle& handle)
        : _handle(&handle)
    {
    }

    ScopedSerializedContext(const ScopedSerializedContext&) = delete;
    ScopedSerializedContext& operator=(const ScopedSerializedContext&) = delete;
    ScopedSerializedContext(ScopedSerializedContext&&) = delete;
    ScopedSerializedContext& operator=(ScopedSerializedContext&&) = delete;

    ~ScopedSerializedContext()
    {
        if(_data.ptr != nullptr)
        {
            static_cast<void>(hipdnnEnginePluginDestroySerializedExecutionContext(_handle, &_data));
        }
    }

    hipdnnPluginConstData_t& data()
    {
        return _data;
    }

private:
    Handle* _handle;
    hipdnnPluginConstData_t _data{};
};

struct CaptureEngineCase
{
    const char* name;
    const char* engineName;
    SdpaGraphSpec smallSpec;
    SdpaGraphSpec largeSpec;
    bool requiresGfx950 = false;
};

SdpaGraphSpec makeCaptureSpec(int64_t batch, int64_t seqLenQ, int64_t seqLenKv, SdpaLayout layout)
{
    SdpaGraphSpec spec;
    spec.batch = batch;
    spec.heads = 8;
    spec.kvHeads = 2;
    spec.seqLenQ = seqLenQ;
    spec.seqLenKv = seqLenKv;
    spec.headDim = 64;
    spec.dataType = DataType::BFLOAT16;
    spec.layout = layout;
    spec.scaleKind = SdpaScale::VALUE;
    spec.scale = 0.125F;
    spec.stats = SdpaStats::NONE;
    return spec;
}

std::vector<CaptureEngineCase> captureEngineCases()
{
    return {
        {"sdpa_cdna",
         "hipkernel:flydsl_sdpa_cdna",
         makeCaptureSpec(1, 32, 32, SdpaLayout::BSHD),
         makeCaptureSpec(2, 64, 64, SdpaLayout::BSHD),
         false},
        {"sdpa_cdna_decode",
         "hipkernel:flydsl_sdpa_cdna_decode",
         makeCaptureSpec(1, 1, 64, SdpaLayout::BSHD),
         makeCaptureSpec(2, 1, 256, SdpaLayout::BSHD),
         false},
        {"sdpa_cdna_dualwave",
         "hipkernel:flydsl_sdpa_cdna_dualwave",
         makeCaptureSpec(1, 128, 128, SdpaLayout::BHSD),
         makeCaptureSpec(2, 256, 256, SdpaLayout::BHSD),
         true},
    };
}

struct GraphDeviceBuffers
{
    size_t qCount = 0;
    size_t kvCount = 0;
    size_t oCount = 0;
    std::vector<Bf16> qHost;
    std::vector<Bf16> kHost;
    std::vector<Bf16> vHost;
    ScopedDeviceMem qDev;
    ScopedDeviceMem kDev;
    ScopedDeviceMem vDev;
    ScopedDeviceMem oDev;
    ScopedDeviceMem workspace;
    std::vector<hipdnnPluginDeviceBuffer_t> deviceBuffers;
};

void allocateAndUploadGraphBuffers(const SdpaGraphSpec& spec,
                                   size_t workspaceBytes,
                                   uint32_t seedOffset,
                                   GraphDeviceBuffers& out)
{
    out.qCount = static_cast<size_t>(spec.batch * spec.seqLenQ * spec.heads * spec.headDim);
    out.kvCount = static_cast<size_t>(spec.batch * spec.seqLenKv * spec.kvHeads * spec.headDim);
    out.oCount = out.qCount;
    out.qHost = fillValues<Bf16>(out.qCount, 1U + seedOffset);
    out.kHost = fillValues<Bf16>(out.kvCount, 2U + seedOffset);
    out.vHost = fillValues<Bf16>(out.kvCount, 3U + seedOffset);
    ASSERT_EQ(hipSuccess, out.qDev.allocate(out.qCount * sizeof(Bf16)));
    ASSERT_EQ(hipSuccess, out.kDev.allocate(out.kvCount * sizeof(Bf16)));
    ASSERT_EQ(hipSuccess, out.vDev.allocate(out.kvCount * sizeof(Bf16)));
    ASSERT_EQ(hipSuccess, out.oDev.allocate(out.oCount * sizeof(Bf16)));
    ASSERT_EQ(hipSuccess, out.workspace.allocate(workspaceBytes));
    ASSERT_EQ(
        hipSuccess,
        hipMemcpy(
            out.qDev.get(), out.qHost.data(), out.qCount * sizeof(Bf16), hipMemcpyHostToDevice));
    ASSERT_EQ(
        hipSuccess,
        hipMemcpy(
            out.kDev.get(), out.kHost.data(), out.kvCount * sizeof(Bf16), hipMemcpyHostToDevice));
    ASSERT_EQ(
        hipSuccess,
        hipMemcpy(
            out.vDev.get(), out.vHost.data(), out.kvCount * sizeof(Bf16), hipMemcpyHostToDevice));
    ASSERT_EQ(hipSuccess, hipMemset(out.oDev.get(), 0, out.oCount * sizeof(Bf16)));
    ASSERT_EQ(hipSuccess, hipStreamSynchronize(nullptr));
    out.deviceBuffers = {
        {FLYDSL_SDPA_RDNA_Q_UID, out.qDev.get()},
        {FLYDSL_SDPA_RDNA_K_UID, out.kDev.get()},
        {FLYDSL_SDPA_RDNA_V_UID, out.vDev.get()},
        {FLYDSL_SDPA_RDNA_O_UID, out.oDev.get()},
    };
}

bool buildEnginePlan(const std::shared_ptr<core::Container>& container,
                     Handle& handle,
                     const SdpaGraphSpec& spec,
                     const char* engineName,
                     Context& context)
{
    handle.container = container;
    const auto graphBuilder = buildFlydslSdpaRdnaGraph(spec);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
    auto& manager = container->getEngineManager();
    const auto engineId = hipdnn_data_sdk::utilities::engineNameToId(engineName);
    const auto applicable = manager.getApplicableEngineIds(handle, graph);
    if(std::find(applicable.begin(), applicable.end(), engineId) == applicable.end())
    {
        return false;
    }
    const ::testing::NiceMock<hipdnn_test_sdk::utilities::MockEngineConfig> mockConfig;
    EXPECT_CALL(mockConfig, engineId()).WillRepeatedly(::testing::Return(engineId));
    manager.initializeExecutionContext(handle, graph, mockConfig, context);
    return context.hasValidPlan();
}

void expectOutputsMatch(const std::vector<Bf16>& actual,
                        const std::vector<Bf16>& expected,
                        double tolerance)
{
    ASSERT_EQ(actual.size(), expected.size());
    for(size_t i = 0; i < actual.size(); ++i)
    {
        const auto a = static_cast<float>(actual[i]);
        const auto e = static_cast<float>(expected[i]);
        ASSERT_TRUE(std::isfinite(a)) << "index " << i << " non-finite";
        ASSERT_LE(std::abs(a - e), tolerance)
            << "index " << i << ": got " << a << ", expected " << e;
    }
}

} // namespace

TEST(TestGpuFlydslSdpaCdnaGraphCapture, CapturesColdFirstExecute)
{
    SKIP_IF_NO_DEVICES();
    const auto deviceProps = packedArchDeviceProperties();
    const auto container = std::make_shared<core::Container>();

    for(const auto& tc : captureEngineCases())
    {
        if(tc.requiresGfx950 && deviceProps.gcnArchName.rfind("gfx950", 0) != 0)
        {
            continue;
        }
        SCOPED_TRACE(tc.name);

        // Capture the cold first execute() of a freshly built plan with no prior eager run.
        Handle coldHandle;
        Context coldContext;
        if(!buildEnginePlan(container, coldHandle, tc.smallSpec, tc.engineName, coldContext))
        {
            continue;
        }

        // Forward CDNA dispatch handlers do not implement saved-plan serialization.
        ScopedSerializedContext serialized(coldHandle);
        EXPECT_NE(hipdnnEnginePluginSerializeExecutionContext(
                      &coldHandle, &coldContext, &serialized.data()),
                  HIPDNN_PLUGIN_STATUS_SUCCESS);

        ScopedHipStream stream;
        ASSERT_EQ(hipSuccess, stream.create());
        coldHandle.setStream(stream.get());

        const size_t wsBytes = coldContext.plan().getWorkspaceSize(coldHandle);
        GraphDeviceBuffers capBufs;
        ASSERT_NO_FATAL_FAILURE(allocateAndUploadGraphBuffers(tc.smallSpec, wsBytes, 0U, capBufs));

        ScopedHipGraph graph;
        ASSERT_EQ(hipSuccess, hipStreamBeginCapture(stream.get(), hipStreamCaptureModeGlobal));
        coldContext.plan().execute(coldHandle,
                                   capBufs.deviceBuffers.data(),
                                   static_cast<uint32_t>(capBufs.deviceBuffers.size()),
                                   capBufs.workspace.get());
        ASSERT_EQ(hipSuccess, hipStreamEndCapture(stream.get(), graph.out()));

        ScopedHipGraphExec graphExec;
        ASSERT_EQ(hipSuccess,
                  hipGraphInstantiate(graphExec.out(), graph.get(), nullptr, nullptr, 0));
        ASSERT_EQ(hipSuccess, hipGraphLaunch(graphExec.get(), stream.get()));
        ASSERT_EQ(hipSuccess, hipStreamSynchronize(stream.get()));

        std::vector<Bf16> capOut(capBufs.oCount);
        ASSERT_EQ(hipSuccess,
                  hipMemcpy(capOut.data(),
                            capBufs.oDev.get(),
                            capBufs.oCount * sizeof(Bf16),
                            hipMemcpyDeviceToHost));

        // Independent eager reference on a separate plan.
        Handle refHandle;
        Context refContext;
        ASSERT_TRUE(buildEnginePlan(container, refHandle, tc.smallSpec, tc.engineName, refContext));
        GraphDeviceBuffers eagerBufs;
        ASSERT_NO_FATAL_FAILURE(allocateAndUploadGraphBuffers(
            tc.smallSpec, refContext.plan().getWorkspaceSize(refHandle), 0U, eagerBufs));
        refContext.plan().execute(refHandle,
                                  eagerBufs.deviceBuffers.data(),
                                  static_cast<uint32_t>(eagerBufs.deviceBuffers.size()),
                                  eagerBufs.workspace.get());
        ASSERT_EQ(hipSuccess, hipDeviceSynchronize());
        std::vector<Bf16> eagerOut(eagerBufs.oCount);
        ASSERT_EQ(hipSuccess,
                  hipMemcpy(eagerOut.data(),
                            eagerBufs.oDev.get(),
                            eagerBufs.oCount * sizeof(Bf16),
                            hipMemcpyDeviceToHost));
        expectOutputsMatch(capOut, eagerOut, BF16_TOLERANCE);
    }
}

TEST(TestGpuFlydslSdpaCdnaGraphCapture, BuildsAndDestroysPlanDuringGlobalCapture)
{
    SKIP_IF_NO_DEVICES();
    const auto deviceProps = packedArchDeviceProperties();
    const auto container = std::make_shared<core::Container>();

    for(const auto& tc : captureEngineCases())
    {
        if(tc.requiresGfx950 && deviceProps.gcnArchName.rfind("gfx950", 0) != 0)
        {
            continue;
        }
        SCOPED_TRACE(tc.name);

        Handle handle;
        Context context;
        if(!buildEnginePlan(container, handle, tc.smallSpec, tc.engineName, context))
        {
            continue;
        }

        const size_t wsBytes = context.plan().getWorkspaceSize(handle);
        GraphDeviceBuffers eagerBufs;
        ASSERT_NO_FATAL_FAILURE(
            allocateAndUploadGraphBuffers(tc.smallSpec, wsBytes, 0U, eagerBufs));
        context.plan().execute(handle,
                               eagerBufs.deviceBuffers.data(),
                               static_cast<uint32_t>(eagerBufs.deviceBuffers.size()),
                               eagerBufs.workspace.get());
        ASSERT_EQ(hipSuccess, hipDeviceSynchronize());
        std::vector<Bf16> eagerOut(eagerBufs.oCount);
        ASSERT_EQ(hipSuccess,
                  hipMemcpy(eagerOut.data(),
                            eagerBufs.oDev.get(),
                            eagerBufs.oCount * sizeof(Bf16),
                            hipMemcpyDeviceToHost));

        ScopedHipStream stream;
        ASSERT_EQ(hipSuccess, stream.create());
        handle.setStream(stream.get());

        GraphDeviceBuffers capBufs;
        ASSERT_NO_FATAL_FAILURE(allocateAndUploadGraphBuffers(tc.smallSpec, wsBytes, 0U, capBufs));

        ScopedHipGraph graph;
        ASSERT_EQ(hipSuccess, hipStreamBeginCapture(stream.get(), hipStreamCaptureModeGlobal));
        context.plan().execute(handle,
                               capBufs.deviceBuffers.data(),
                               static_cast<uint32_t>(capBufs.deviceBuffers.size()),
                               capBufs.workspace.get());

        bool workerBuilt = false;
        std::thread worker([&]() {
            Handle workerHandle;
            Context workerContext;
            workerBuilt = buildEnginePlan(
                container, workerHandle, tc.largeSpec, tc.engineName, workerContext);
        });
        worker.join();
        EXPECT_TRUE(workerBuilt);

        ASSERT_EQ(hipSuccess, hipStreamEndCapture(stream.get(), graph.out()));
        ScopedHipGraphExec graphExec;
        ASSERT_EQ(hipSuccess,
                  hipGraphInstantiate(graphExec.out(), graph.get(), nullptr, nullptr, 0));
        ASSERT_EQ(hipSuccess, hipGraphLaunch(graphExec.get(), stream.get()));
        ASSERT_EQ(hipSuccess, hipStreamSynchronize(stream.get()));

        std::vector<Bf16> capOut(capBufs.oCount);
        ASSERT_EQ(hipSuccess,
                  hipMemcpy(capOut.data(),
                            capBufs.oDev.get(),
                            capBufs.oCount * sizeof(Bf16),
                            hipMemcpyDeviceToHost));
        expectOutputsMatch(capOut, eagerOut, BF16_TOLERANCE);
    }
}

TEST(TestGpuFlydslSdpaCdnaGraphCapture, ExecutesLargerShapeEagerlyAfterGraphReplay)
{
    SKIP_IF_NO_DEVICES();
    const auto deviceProps = packedArchDeviceProperties();
    const auto container = std::make_shared<core::Container>();

    for(const auto& tc : captureEngineCases())
    {
        if(tc.requiresGfx950 && deviceProps.gcnArchName.rfind("gfx950", 0) != 0)
        {
            continue;
        }
        SCOPED_TRACE(tc.name);

        Handle handle;
        Context smallCtx;
        if(!buildEnginePlan(container, handle, tc.smallSpec, tc.engineName, smallCtx))
        {
            continue;
        }

        ScopedHipStream stream;
        ASSERT_EQ(hipSuccess, stream.create());
        handle.setStream(stream.get());

        GraphDeviceBuffers smallBufs;
        ASSERT_NO_FATAL_FAILURE(allocateAndUploadGraphBuffers(
            tc.smallSpec, smallCtx.plan().getWorkspaceSize(handle), 0U, smallBufs));

        ScopedHipGraph graph;
        ASSERT_EQ(hipSuccess, hipStreamBeginCapture(stream.get(), hipStreamCaptureModeGlobal));
        smallCtx.plan().execute(handle,
                                smallBufs.deviceBuffers.data(),
                                static_cast<uint32_t>(smallBufs.deviceBuffers.size()),
                                smallBufs.workspace.get());
        ASSERT_EQ(hipSuccess, hipStreamEndCapture(stream.get(), graph.out()));

        ScopedHipGraphExec graphExec;
        ASSERT_EQ(hipSuccess,
                  hipGraphInstantiate(graphExec.out(), graph.get(), nullptr, nullptr, 0));
        ASSERT_EQ(hipSuccess, hipGraphLaunch(graphExec.get(), stream.get()));
        ASSERT_EQ(hipSuccess, hipStreamSynchronize(stream.get()));

        handle.setStream(nullptr);
        const PackSymbols* family = &FLYDSL_SDPA_CDNA;
        if(std::string_view(tc.engineName) == "hipkernel:flydsl_sdpa_cdna_decode")
        {
            family = &FLYDSL_SDPA_CDNA_DECODE;
        }
        else if(std::string_view(tc.engineName) == "hipkernel:flydsl_sdpa_cdna_dualwave")
        {
            family = &FLYDSL_SDPA_CDNA_DUALWAVE;
        }
        expectCdnaMatchesReference(tc.largeSpec, BF16_TOLERANCE, *family);
    }
}

TEST(TestGpuFlydslSdpaCdnaGraphCapture, LaunchesTwoCapturedGraphsConcurrently)
{
    SKIP_IF_NO_DEVICES();
    const auto deviceProps = packedArchDeviceProperties();
    const auto container = std::make_shared<core::Container>();

    for(const auto& tc : captureEngineCases())
    {
        if(tc.requiresGfx950 && deviceProps.gcnArchName.rfind("gfx950", 0) != 0)
        {
            continue;
        }
        SCOPED_TRACE(tc.name);

        Handle handleA;
        Handle handleB;
        Context ctxA;
        Context ctxB;
        if(!buildEnginePlan(container, handleA, tc.smallSpec, tc.engineName, ctxA)
           || !buildEnginePlan(container, handleB, tc.smallSpec, tc.engineName, ctxB))
        {
            continue;
        }

        const size_t wsA = ctxA.plan().getWorkspaceSize(handleA);
        const size_t wsB = ctxB.plan().getWorkspaceSize(handleB);
        GraphDeviceBuffers eagerA;
        GraphDeviceBuffers eagerB;
        ASSERT_NO_FATAL_FAILURE(allocateAndUploadGraphBuffers(tc.smallSpec, wsA, 0U, eagerA));
        ASSERT_NO_FATAL_FAILURE(allocateAndUploadGraphBuffers(tc.smallSpec, wsB, 17U, eagerB));
        ctxA.plan().execute(handleA,
                            eagerA.deviceBuffers.data(),
                            static_cast<uint32_t>(eagerA.deviceBuffers.size()),
                            eagerA.workspace.get());
        ctxB.plan().execute(handleB,
                            eagerB.deviceBuffers.data(),
                            static_cast<uint32_t>(eagerB.deviceBuffers.size()),
                            eagerB.workspace.get());
        ASSERT_EQ(hipSuccess, hipDeviceSynchronize());

        std::vector<Bf16> expectedA(eagerA.oCount);
        std::vector<Bf16> expectedB(eagerB.oCount);
        ASSERT_EQ(hipSuccess,
                  hipMemcpy(expectedA.data(),
                            eagerA.oDev.get(),
                            eagerA.oCount * sizeof(Bf16),
                            hipMemcpyDeviceToHost));
        ASSERT_EQ(hipSuccess,
                  hipMemcpy(expectedB.data(),
                            eagerB.oDev.get(),
                            eagerB.oCount * sizeof(Bf16),
                            hipMemcpyDeviceToHost));

        ScopedHipStream streamA;
        ScopedHipStream streamB;
        ASSERT_EQ(hipSuccess, streamA.create());
        ASSERT_EQ(hipSuccess, streamB.create());
        handleA.setStream(streamA.get());
        handleB.setStream(streamB.get());

        GraphDeviceBuffers capA;
        GraphDeviceBuffers capB;
        ASSERT_NO_FATAL_FAILURE(allocateAndUploadGraphBuffers(tc.smallSpec, wsA, 0U, capA));
        ASSERT_NO_FATAL_FAILURE(allocateAndUploadGraphBuffers(tc.smallSpec, wsB, 17U, capB));

        ScopedHipGraph graphA;
        ScopedHipGraph graphB;
        ASSERT_EQ(hipSuccess, hipStreamBeginCapture(streamA.get(), hipStreamCaptureModeGlobal));
        ctxA.plan().execute(handleA,
                            capA.deviceBuffers.data(),
                            static_cast<uint32_t>(capA.deviceBuffers.size()),
                            capA.workspace.get());
        ASSERT_EQ(hipSuccess, hipStreamEndCapture(streamA.get(), graphA.out()));

        ASSERT_EQ(hipSuccess, hipStreamBeginCapture(streamB.get(), hipStreamCaptureModeGlobal));
        ctxB.plan().execute(handleB,
                            capB.deviceBuffers.data(),
                            static_cast<uint32_t>(capB.deviceBuffers.size()),
                            capB.workspace.get());
        ASSERT_EQ(hipSuccess, hipStreamEndCapture(streamB.get(), graphB.out()));

        ScopedHipGraphExec execA;
        ScopedHipGraphExec execB;
        ASSERT_EQ(hipSuccess, hipGraphInstantiate(execA.out(), graphA.get(), nullptr, nullptr, 0));
        ASSERT_EQ(hipSuccess, hipGraphInstantiate(execB.out(), graphB.get(), nullptr, nullptr, 0));

        std::thread tA(
            [&]() { EXPECT_EQ(hipSuccess, hipGraphLaunch(execA.get(), streamA.get())); });
        std::thread tB(
            [&]() { EXPECT_EQ(hipSuccess, hipGraphLaunch(execB.get(), streamB.get())); });
        tA.join();
        tB.join();
        ASSERT_EQ(hipSuccess, hipStreamSynchronize(streamA.get()));
        ASSERT_EQ(hipSuccess, hipStreamSynchronize(streamB.get()));

        std::vector<Bf16> actualA(capA.oCount);
        std::vector<Bf16> actualB(capB.oCount);
        ASSERT_EQ(hipSuccess,
                  hipMemcpy(actualA.data(),
                            capA.oDev.get(),
                            capA.oCount * sizeof(Bf16),
                            hipMemcpyDeviceToHost));
        ASSERT_EQ(hipSuccess,
                  hipMemcpy(actualB.data(),
                            capB.oDev.get(),
                            capB.oCount * sizeof(Bf16),
                            hipMemcpyDeviceToHost));
        expectOutputsMatch(actualA, expectedA, BF16_TOLERANCE);
        expectOutputsMatch(actualB, expectedB, BF16_TOLERANCE);
    }
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_FLYDSL
