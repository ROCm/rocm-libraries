// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_flatbuffers_sdk/utilities/Uuid.hpp>
#include <hipdnn_plugin_sdk/ingestor/Catalog.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelHeuristic.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/NativeHooks.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>

#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/AttentionDenseTestArch.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/AttentionDenseTestGraphs.hpp"

/**
 * @file TestGfx950AttentionDenseMatchers.cpp
 * @brief Applicability negatives for hipkernel:Gfx950AttentionDense.
 *
 * One case per applicability rule the matcher must decline, in severity order:
 * silent-wrong-answer cases first, then faults, then declined features.
 *
 * Rules the gfx942 pack shares belong in TestAttentionDenseMatchers.cpp, which runs them
 * on both arches. What stays here is what gfx950 alone decides: it serves no sliding
 * window and writes no softmax statistics, and its tiles and ranking are its own.
 *
 * These are matcher-only: no device, no compile, no launch.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::testing
{
namespace
{

using namespace attention_dense_graphs;

constexpr std::string_view SCORE_SYMBOL = "hipkernel.gfx950_attention_dense.score";

/// graph_match over @p spec. This suite's base graph is GraphSpec's default: bf16, D128,
/// B=2, Hq=Hkv=4, Sq=Skv=256, top-left causal.
std::optional<BoundTokens> matchGraph(const GraphSpec& spec)
{
    return attention_dense_graphs::matchGraph(GFX950_ATTENTION_DENSE, spec);
}

/// KernelSpec spells the fields the engine's KMD declares, as a completed record carries
/// them, so a spec that leaves the tile alone is a legacy record completed to 256/64.
struct KernelSpec
{
    std::string dtype = "BF16";
    int64_t headSize = HEAD_SIZE;
    int64_t seqLenQ = SEQ;
    int64_t seqLenKv = SEQ;
    int64_t batch = BATCH;
    int64_t causal = 1;
    int64_t slidingWindow = 0;
    int64_t ragged = 0;
    /// The persistent body and its work order. The KMD declares neither field (no shipped kernel is
    /// persistent), so a record carries them only where a case sets them.
    std::optional<int64_t> persistent;
    std::optional<std::string> persistDecode;
    int64_t blockM = 256;
    int64_t blockN = 64;
    /// The descriptor id's final byte. Only the ranking cases vary it.
    unsigned idByte = 0xa1;
};

/// A descriptor id ending in @p lastByte. Distinct bytes give distinct ids, ordered by
/// the byte, so a case can choose which candidate the selector's id tie-break favours.
hipdnn_plugin_sdk::ingestor::DescriptorId idEndingIn(unsigned lastByte)
{
    constexpr const char* HEX = "0123456789abcdef";
    std::string text = "00000000-0000-4000-8000-0000000000";
    text.push_back(HEX[(lastByte >> 4U) & 0xFU]);
    text.push_back(HEX[lastByte & 0xFU]);
    return hipdnn_flatbuffers_sdk::utilities::parseUuid(text);
}

hipdnn_plugin_sdk::ingestor::KernelDefinition makeKernel(const KernelSpec& spec)
{
    hipdnn_plugin_sdk::ingestor::KernelDefinition kernel;
    kernel.kernelId = idEndingIn(spec.idByte);
    kernel.packId
        = hipdnn_flatbuffers_sdk::utilities::parseUuid("00000000-0000-4000-8000-00000000dea2");
    kernel.dispatchId
        = hipdnn_flatbuffers_sdk::utilities::parseUuid("00000000-0000-4000-8000-00000000dea3");
    kernel.metadata = {
        {std::string("dtype"), spec.dtype},
        {std::string("head_size"), spec.headSize},
        {std::string("seqlen_q"), spec.seqLenQ},
        {std::string("seqlen_kv"), spec.seqLenKv},
        {std::string("batch"), spec.batch},
        {std::string("causal"), spec.causal},
        {std::string("sliding_window"), spec.slidingWindow},
        {std::string("ragged"), spec.ragged},
        {std::string("block_m"), spec.blockM},
        {std::string("block_n"), spec.blockN},
    };
    if(spec.persistent.has_value())
    {
        kernel.metadata[std::string("persistent")] = *spec.persistent;
    }
    if(spec.persistDecode.has_value())
    {
        kernel.metadata[std::string("persist_decode")] = *spec.persistDecode;
    }
    // No use_additive_bias: the bias cases live in TestAttentionDenseMatchers.cpp, where
    // they run on both arches, so every candidate here is a plain record.
    return kernel;
}

/// Runs graph_match then kernel_match for @p kernel, exactly as a catalog build does.
bool matchesKernelDefinition(const GraphSpec& graphSpec,
                             const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel)
{
    return attention_dense_graphs::matchesKernel(GFX950_ATTENTION_DENSE, graphSpec, kernel);
}

bool matchesKernel(const GraphSpec& graphSpec, const KernelSpec& kernelSpec)
{
    return matchesKernelDefinition(graphSpec, makeKernel(kernelSpec));
}

/// Runs kernel_match alone on @p graphSpec with @p bound, the binding a well-formed graph
/// produced. kernel_match is reached here without graph_match having accepted this graph,
/// which is the only way to exercise its own guards.
bool kernelMatchesWithBinding(const GraphSpec& graphSpec,
                              const BoundTokens& bound,
                              const KernelSpec& kernelSpec)
{
    const Graph graph(GFX950_ATTENTION_DENSE, graphSpec);
    return hipdnn_plugin_sdk::ingestor::KernelMatcherRegistry::resolve(std::string(
        GFX950_ATTENTION_DENSE.kernelMatchSymbol))(graph.context(), bound, makeKernel(kernelSpec));
}

double scoreOf(const KernelSpec& kernelSpec)
{
    const Graph graph(GFX950_ATTENTION_DENSE, GraphSpec{});
    const auto bound = graph.match();
    EXPECT_TRUE(bound.has_value());
    return hipdnn_plugin_sdk::ingestor::ScoreRegistry::resolve(std::string(SCORE_SYMBOL))(
        graph.context(), bound.value_or(BoundTokens{}), makeKernel(kernelSpec));
}

/// A (block_m, block_n) pair.
using Tile = std::pair<int64_t, int64_t>;
using TileSet = std::set<Tile>;

/// The tiles the catalog authors per aligned cohort at each head size.
const std::vector<Tile>& d64Tiles()
{
    static const std::vector<Tile> s_tiles{
        {128, 32}, {128, 64}, {128, 128}, {256, 32}, {256, 64}, {256, 128}, {256, 256}};
    return s_tiles;
}

const std::vector<Tile>& d128Tiles()
{
    static const std::vector<Tile> s_tiles{
        {128, 32}, {128, 64}, {128, 128}, {256, 32}, {256, 64}, {256, 128}};
    return s_tiles;
}

TileSet tileSetOf(const std::vector<Tile>& tiles)
{
    return {tiles.begin(), tiles.end()};
}

KernelSpec withTile(KernelSpec spec, int64_t blockM, int64_t blockN)
{
    spec.blockM = blockM;
    spec.blockN = blockN;
    return spec;
}

/// An aligned record's canonical build inputs: B1, Sq=Skv=512. Not runtime constraints.
KernelSpec canonicalAligned()
{
    KernelSpec spec;
    spec.batch = 1;
    spec.seqLenQ = 512;
    spec.seqLenKv = 512;
    spec.ragged = 0;
    return spec;
}

/// One candidate per tile, sharing @p semantic's other fields, with distinct ids.
std::vector<KernelSpec> cohortOf(const KernelSpec& semantic, const std::vector<Tile>& tiles)
{
    std::vector<KernelSpec> cohort;
    cohort.reserve(tiles.size());
    unsigned idByte = 0x10;
    for(const auto& [blockM, blockN] : tiles)
    {
        auto candidate = withTile(semantic, blockM, blockN);
        candidate.idByte = idByte++;
        cohort.push_back(candidate);
    }
    return cohort;
}

/// BF16/D128/H9/9 noncausal: a cross-attention cohort, used for the long-KV cases.
KernelSpec canonicalD128H9()
{
    KernelSpec spec = canonicalAligned();
    spec.headSize = 128;
    spec.causal = 0;
    return spec;
}

std::vector<KernelSpec> d128H9Cohort()
{
    return cohortOf(canonicalD128H9(), d128Tiles());
}

GraphSpec d128H9Noncausal(int64_t batch, int64_t seqLenQ, int64_t seqLenKv)
{
    GraphSpec graph;
    graph.batch = batch;
    graph.numQueryHeads = 9;
    graph.numKvHeads = 9;
    graph.seqLenQ = seqLenQ;
    graph.seqLenKv = seqLenKv;
    graph.headSize = 128;
    graph.leftBound = std::nullopt;
    graph.rightBound = std::nullopt;
    return graph;
}

/// BF16/D64/H32/32 noncausal: the cohort that carries the D64-only 256/256 tile.
std::vector<KernelSpec> d64H32Cohort()
{
    KernelSpec spec = canonicalAligned();
    spec.headSize = 64;
    spec.causal = 0;
    return cohortOf(spec, d64Tiles());
}

GraphSpec d64H32Noncausal(int64_t seqLenQ, int64_t seqLenKv)
{
    GraphSpec graph;
    graph.batch = 1;
    graph.numQueryHeads = 32;
    graph.numKvHeads = 32;
    graph.seqLenQ = seqLenQ;
    graph.seqLenKv = seqLenKv;
    graph.headSize = 64;
    graph.leftBound = std::nullopt;
    graph.rightBound = std::nullopt;
    return graph;
}

/// BF16/D64/H64/8 top-left causal: the semantic cohort of the B1/S2016 ragged record,
/// whose length 2016 is a multiple of 32 but of no block_m.
GraphSpec d64H64Kv8Causal(int64_t batch, int64_t seqLenQ, int64_t seqLenKv)
{
    GraphSpec graph;
    graph.batch = batch;
    graph.numQueryHeads = 64;
    graph.numKvHeads = 8;
    graph.seqLenQ = seqLenQ;
    graph.seqLenKv = seqLenKv;
    graph.headSize = 64;
    return graph;
}

/// A ragged record as the exact-shape builds author it: B1, Sq=Skv=2016.
KernelSpec raggedRecord2016()
{
    KernelSpec spec;
    spec.headSize = 64;
    spec.causal = 1;
    spec.ragged = 1;
    spec.batch = 1;
    spec.seqLenQ = 2016;
    spec.seqLenKv = 2016;
    spec.idByte = 0xe0;
    return spec;
}

/// The aligned cohort sharing d64H64Kv8Causal's semantic fields.
std::vector<KernelSpec> d64H64Kv8Cohort()
{
    KernelSpec spec = canonicalAligned();
    spec.headSize = 64;
    spec.causal = 1;
    return cohortOf(spec, d64Tiles());
}

/// FP16/D64/H12/12 noncausal at B16, Sq=Skv=197 -- a ViT-B/16 shape no tile divides.
GraphSpec vitGraph197()
{
    GraphSpec graph;
    graph.batch = 16;
    graph.numQueryHeads = 12;
    graph.numKvHeads = 12;
    graph.seqLenQ = 197;
    graph.seqLenKv = 197;
    graph.headSize = 64;
    graph.dataType = data_objects::DataType::HALF;
    graph.leftBound = std::nullopt;
    graph.rightBound = std::nullopt;
    return graph;
}

/// The semantic fields vitGraph197 asks for, as a canonical aligned record.
KernelSpec vitSemantic()
{
    KernelSpec spec = canonicalAligned();
    spec.dtype = "FP16";
    spec.headSize = 64;
    spec.causal = 0;
    return spec;
}

/// Runs graph_match over @p graphSpec, then kernel_match over @p candidates, and returns
/// the survivors' tiles -- ranked through the engine's score symbol and the SDK's
/// NativeKernelHeuristic when @p rank, in authoring order otherwise.
std::vector<Tile> matchCandidates(const GraphSpec& graphSpec,
                                  const std::vector<KernelSpec>& candidates,
                                  bool rank)
{
    const Graph graph(GFX950_ATTENTION_DENSE, graphSpec);
    const auto kernelMatcher = hipdnn_plugin_sdk::ingestor::KernelMatcherRegistry::resolve(
        std::string(GFX950_ATTENTION_DENSE.kernelMatchSymbol));
    const auto context = graph.context();

    const auto bound = graph.match();
    EXPECT_TRUE(bound.has_value()) << "graph_match declined the graph before kernel_match ran";
    if(!bound.has_value())
    {
        return {};
    }

    // The catalog references its entries, so the admitted kernels are owned here and
    // pointed at only once the vector stops growing.
    std::vector<hipdnn_plugin_sdk::ingestor::KernelDefinition> admitted;
    for(const auto& spec : candidates)
    {
        auto kernel = makeKernel(spec);
        if(kernelMatcher(context, *bound, kernel))
        {
            admitted.push_back(std::move(kernel));
        }
    }

    hipdnn_plugin_sdk::ingestor::Catalog catalog;
    catalog.bound = *bound;
    for(const auto& kernel : admitted)
    {
        catalog.entries.push_back(&kernel);
    }

    if(rank)
    {
        const hipdnn_plugin_sdk::ingestor::NativeKernelHeuristic heuristic{
            std::string(SCORE_SYMBOL)};
        catalog.entries = heuristic.rank(catalog, context);
    }

    std::vector<Tile> tiles;
    tiles.reserve(catalog.entries.size());
    for(const auto* entry : catalog.entries)
    {
        tiles.emplace_back(entry->getIntMetadata("block_m"), entry->getIntMetadata("block_n"));
    }
    return tiles;
}

TileSet admittedTiles(const GraphSpec& graph, const std::vector<KernelSpec>& candidates)
{
    return tileSetOf(matchCandidates(graph, candidates, /*rank=*/false));
}

/// The order a cold plan build tries the admitted candidates in.
std::vector<Tile> coldOrder(const GraphSpec& graph, const std::vector<KernelSpec>& candidates)
{
    return matchCandidates(graph, candidates, /*rank=*/true);
}

// ---------------------------------------------------------------------------
// Positive controls. Every negative below is only meaningful because these pass.
// ---------------------------------------------------------------------------

TEST(TestGfx950AttentionDenseGraphMatch, AcceptsHeadSize64)
{
    GraphSpec spec;
    spec.headSize = 64;
    EXPECT_TRUE(matchGraph(spec).has_value());
}

// ---------------------------------------------------------------------------
// Silent-wrong-answer cases first
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Decline logging. hipDNN tells the caller only "No engine configurations available for
// the graph", so the engine's INFO line is the one place the cause shows. Each line
// carries a cause key in brackets; these tests check the key and the operand named, not
// the wording around them.
// ---------------------------------------------------------------------------

LoggedDecline loggedDecline(const GraphSpec& spec)
{
    return attention_dense_graphs::loggedDecline(GFX950_ATTENTION_DENSE, spec);
}

TEST(TestGfx950AttentionDenseGraphMatch, LogsTheCauseOfEachOtherDecline)
{
    struct Case
    {
        const char* name;
        GraphSpec spec;
        const char* cause;
    };
    std::vector<Case> cases;

    // Two SDPA nodes: an attention graph this engine cannot take whole, so it says why.
    GraphSpec twoNodes;
    twoNodes.twoNodes = true;
    cases.push_back({"two nodes", twoNodes, "node"});

    // Null strides: the operand description must survive them.
    GraphSpec noStrides;
    noStrides.omitStrides = true;
    cases.push_back({"no strides", noStrides, "operand"});

    GraphSpec fp32;
    fp32.dataType = data_objects::DataType::FLOAT;
    cases.push_back({"fp32", fp32, "data_type"});

    GraphSpec d256;
    d256.headSize = 256;
    cases.push_back({"D256", d256, "head_size"});

    GraphSpec window;
    window.leftBound = 128;
    cases.push_back({"sliding window", window, "mask"});

    GraphSpec sinks;
    sinks.sinkTokenUid = EXTRA_UID;
    cases.push_back({"sinks", sinks, "sinks"});

    GraphSpec composite;
    composite.implementation = data_objects::AttentionImplementation::COMPOSITE;
    cases.push_back({"implementation", composite, "implementation"});

    GraphSpec largeScale;
    largeScale.attnScaleValue = 0x1p5F;
    cases.push_back({"scale", largeScale, "scale"});

    for(const auto& testCase : cases)
    {
        SCOPED_TRACE(testCase.name);
        const auto decline = loggedDecline(testCase.spec);
        EXPECT_EQ(decline.cause, testCase.cause) << decline.detail;
        EXPECT_FALSE(decline.detail.empty());
    }
}

TEST(TestGfx950AttentionDenseGraphMatch, ServesTheDeprecatedBottomRightBooleanAtEqualSeqLens)
{
    // The positive neighbour: at Sq == Skv the corners coincide, and the graph is served
    // by the causal candidate and refused by the unmasked one.
    GraphSpec spec;
    spec.leftBound = std::nullopt;
    spec.rightBound = std::nullopt;
    spec.causalMaskBottomRightDeprecated = true;

    KernelSpec causal;
    causal.causal = 1;
    EXPECT_TRUE(matchesKernel(spec, causal));

    KernelSpec unmasked;
    unmasked.causal = 0;
    EXPECT_FALSE(matchesKernel(spec, unmasked));
}

// ---------------------------------------------------------------------------
// Faults and malformed input
// ---------------------------------------------------------------------------

TEST(TestGfx950AttentionDenseKernelMatch, RefusesAGraphWithoutASingleSdpaNode)
{
    // kernel_match re-reads the node instead of trusting graph_match to have vetted it.
    // The binding is the well-formed graph's, so only the node can refuse.
    const auto bound = matchGraph(GraphSpec{});
    ASSERT_TRUE(bound.has_value());
    EXPECT_TRUE(kernelMatchesWithBinding(GraphSpec{}, *bound, KernelSpec{}));

    {
        SCOPED_TRACE("two nodes");
        GraphSpec spec;
        spec.twoNodes = true;
        EXPECT_FALSE(kernelMatchesWithBinding(spec, *bound, KernelSpec{}));
    }
    {
        SCOPED_TRACE("non-SDPA node");
        GraphSpec spec;
        spec.pointwiseOnly = true;
        EXPECT_FALSE(kernelMatchesWithBinding(spec, *bound, KernelSpec{}));
    }
}

TEST(TestGfx950AttentionDenseKernelMatch, RefusesAGraphMissingTheQueryOrKeyTensor)
{
    // kernel_match reads the problem's extents from Q and K itself, so it must find both.
    const auto bound = matchGraph(GraphSpec{});
    ASSERT_TRUE(bound.has_value());
    EXPECT_TRUE(kernelMatchesWithBinding(GraphSpec{}, *bound, KernelSpec{}));

    for(const int64_t uid : {Q_UID, K_UID})
    {
        SCOPED_TRACE(uid);
        GraphSpec spec;
        spec.omitTensorUid = uid;
        EXPECT_FALSE(kernelMatchesWithBinding(spec, *bound, KernelSpec{}));
    }
}

TEST(TestGfx950AttentionDenseGraphMatch, DeclinesUnsupportedHeadSize)
{
    GraphSpec spec;
    spec.headSize = 256;
    EXPECT_FALSE(matchGraph(spec).has_value());
}

// ---------------------------------------------------------------------------
// Cross-operand shape agreement.
//
// The kernel derives ONE problem shape from Q and K and addresses every operand from
// it -- there are no per-tensor extent kernargs. An operand whose dims disagree is
// therefore walked with the wrong bounds: in-bounds wrong elements where the operand
// is larger, an out-of-bounds write where the output is smaller. One axis of one operand
// at a time runs on both arches in TestAttentionDenseMatchers.cpp; the case here has
// extents too large to derive strides from at all.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Extents whose products do not fit in int64_t. Every one is declined, and every one
// would be accepted by an unchecked product that wrapped modulo 2^64: the wrapped value
// is 0 or INT64_MIN, which is under any bound and equals the strides written below. The
// fixture forms none of these products either -- strides are written out wherever
// deriving them would overflow. The 32-bit bounds, and K/V and Q/O counts past int64_t,
// run on both arches in TestAttentionDenseMatchers.cpp.
// ---------------------------------------------------------------------------

TEST(TestGfx950AttentionDenseGraphMatch, DeclinesKeyValueExtentsOf2To97Bytes)
{
    // B = S = H = 2^30 on every operand, D64: K/V is 2^97 bytes and Q is 2^96 elements,
    // and S * H * D = 2^66 would wrap to the batch stride 0 every operand carries. As
    // above, the Q and K/V bounds decline before that product is observable in any verdict.
    constexpr int64_t EXTENT = int64_t{1} << 30;
    const std::vector<int64_t> wrappedStrides{0, 64, EXTENT * 64, 1};
    GraphSpec spec;
    spec.batch = EXTENT;
    spec.numQueryHeads = EXTENT;
    spec.numKvHeads = EXTENT;
    spec.seqLenQ = EXTENT;
    spec.seqLenKv = EXTENT;
    spec.headSize = 64;
    spec.operand(Q_UID).strides = wrappedStrides;
    spec.operand(K_UID).strides = wrappedStrides;
    spec.operand(V_UID).strides = wrappedStrides;
    spec.operand(O_UID).strides = wrappedStrides;
    EXPECT_FALSE(matchGraph(spec).has_value());
}

// ---------------------------------------------------------------------------
// Declined optional features
// ---------------------------------------------------------------------------

TEST(TestGfx950AttentionDenseGraphMatch, DeclinesSoftmaxStatsBothSpellings)
{
    GraphSpec byUid;
    byUid.statsUid = EXTRA_UID;
    EXPECT_FALSE(matchGraph(byUid).has_value());

    GraphSpec byFlag;
    byFlag.generateStats = true;
    EXPECT_FALSE(matchGraph(byFlag).has_value());
}

TEST(TestGfx950AttentionDenseGraphMatch, AcceptsExplicitlyDisabledStats)
{
    // generate_stats is optional<bool>; explicit false is not a request for stats.
    GraphSpec spec;
    spec.generateStats = false;
    EXPECT_TRUE(matchGraph(spec).has_value());
}

// ---------------------------------------------------------------------------
// Sliding-window: declined outright.
// ---------------------------------------------------------------------------

TEST(TestGfx950AttentionDenseGraphMatch, DeclinesSlidingWindowForSelfAttention)
{
    // Every shipped variant is sliding_window = 0. Serving a windowed graph on a
    // full-length causal binary would attend the whole lower triangle instead of the
    // requested band: wrong numerics, no error.
    GraphSpec spec;
    spec.leftBound = 127;
    spec.rightBound = 0;
    EXPECT_FALSE(matchGraph(spec).has_value());
}

TEST(TestGfx950AttentionDenseGraphMatch, DeclinesSlidingWindowForCrossAttention)
{
    // Declined for the same reason as the self-attention case above; the unequal
    // sequence lengths are incidental, not the cause.
    GraphSpec spec;
    spec.seqLenKv = SEQ * 2;
    spec.leftBound = 127;
    spec.rightBound = 0;
    EXPECT_FALSE(matchGraph(spec).has_value());
}

TEST(TestGfx950AttentionDenseGraphMatch, DeclinesWhenDeprecatedBoolIsSetAlongsideBound)
{
    // A real bound wins over the deprecated boolean. causal_mask=true alone is served as
    // plain causal; add left_bound and the graph is asking for a band the catalog cannot
    // supply, so it must decline. If the boolean won instead, the window would be silently
    // widened to the full triangle -- accepted, dispatched, and wrong.
    GraphSpec spec;
    spec.causalMaskDeprecated = true;
    spec.leftBound = 127;
    spec.rightBound = 0;
    EXPECT_FALSE(matchGraph(spec).has_value());
}

TEST(TestGfx950AttentionDenseGraphMatch, DeclinesBidirectionalSlidingWindow)
{
    // A graph with both left_bound and a non-zero right_bound is a bidirectional window.
    // The gfx950 kernel is hard-causal (upper mask only) and has no right-bound field, so
    // serving it would produce silent wrong numerics.
    GraphSpec spec;
    spec.leftBound = 127;
    spec.rightBound = 64;
    EXPECT_FALSE(matchGraph(spec).has_value());
}

TEST(TestGfx950AttentionDenseGraphMatch, ServesDeprecatedCausalWithCausalBounds)
{
    // The bounds describe the same causal band the boolean does, so the merge agrees.
    GraphSpec spec;
    spec.causalMaskDeprecated = true;

    KernelSpec causal;
    causal.causal = 1;
    EXPECT_TRUE(matchesKernel(spec, causal));
}

// ---------------------------------------------------------------------------
// kernel_match
// ---------------------------------------------------------------------------

// The grid body and the persistent body in a work order that decodes through the shape parameters
// read the strides; the gqa_pair orders (their workgroup count is a formula of the baked shape)
// keep packed addressing and ignore them, so a graph whose operands are not packed BSHD is refused
// through the fields that select them, while a packed graph still matches. The KMD declares neither
// field today (no shipped kernel is persistent): a record carries them only where the catalog gains
// such a kernel, and a record without them is the grid body.
TEST(TestGfx950AttentionDenseKernelMatch, ServesAStridedGraphFromEveryBodyThatReadsTheStrides)
{
    GraphSpec headMajor;
    headMajor.setEveryLayout(SdpaLayout::BHSD);

    const KernelSpec grid;
    EXPECT_TRUE(matchesKernel(headMajor, grid)) << "the grid body reads the strides";
    KernelSpec notPersistent;
    notPersistent.persistent = 0;
    EXPECT_TRUE(matchesKernel(headMajor, notPersistent));

    // Persistent, in every work order that decodes through the shape parameters, and the one that
    // names none (`auto` never picks a gqa_pair order).
    KernelSpec unnamed;
    unnamed.persistent = 1;
    EXPECT_TRUE(matchesKernel(headMajor, unnamed));
    for(const char* decode : {"auto", "qb_major", "hkv_major", "bt_hkv_minor", "hq_minor_swz"})
    {
        SCOPED_TRACE(decode);
        KernelSpec persistent;
        persistent.persistent = 1;
        persistent.persistDecode = decode;
        EXPECT_TRUE(matchesKernel(GraphSpec{}, persistent)) << "a packed graph is served";
        EXPECT_TRUE(matchesKernel(headMajor, persistent)) << "a strided graph is served";
    }
}

TEST(TestGfx950AttentionDenseKernelMatch, RefusesAStridedGraphFromAGqaPairPersistentBody)
{
    GraphSpec headMajor;
    headMajor.setEveryLayout(SdpaLayout::BHSD);
    GraphSpec oneOperand;
    oneOperand.operand(O_UID).layout = SdpaLayout::BHSD;

    for(const char* decode : {"gqa_pair", "gqa_pair_2phase"})
    {
        SCOPED_TRACE(decode);
        KernelSpec persistent;
        persistent.persistent = 1;
        persistent.persistDecode = decode;
        EXPECT_TRUE(matchesKernel(GraphSpec{}, persistent)) << "a packed graph is served";
        EXPECT_FALSE(matchesKernel(headMajor, persistent)) << "a strided graph is refused";
        EXPECT_FALSE(matchesKernel(oneOperand, persistent)) << "one operand off packed is enough";
    }

    // A malformed field is not assumed to be a body that reads the strides.
    for(const char* field : {"persistent", "persist_decode"})
    {
        SCOPED_TRACE(field);
        auto mistyped = makeKernel(KernelSpec{});
        mistyped.metadata[std::string("persistent")] = int64_t{1};
        mistyped.metadata[std::string(field)] = std::string("1");
        EXPECT_TRUE(matchesKernelDefinition(GraphSpec{}, mistyped));
        EXPECT_FALSE(matchesKernelDefinition(headMajor, mistyped));
    }
    auto unknownDecode = makeKernel(KernelSpec{});
    unknownDecode.metadata[std::string("persistent")] = int64_t{1};
    unknownDecode.metadata[std::string("persist_decode")] = std::string("diagonal");
    EXPECT_FALSE(matchesKernelDefinition(headMajor, unknownDecode));
}

// A ragged record is never matched (the engine serves shape-generic candidates only), and a
// record without its ragged field is malformed: it serves packed graphs and not strided ones.
TEST(TestGfx950AttentionDenseKernelMatch, DoesNotAssumeAMalformedRecordReadsTheStrides)
{
    GraphSpec headMajor;
    headMajor.setEveryLayout(SdpaLayout::BHSD);
    auto erased = makeKernel(KernelSpec{});
    erased.metadata.erase("ragged");
    EXPECT_FALSE(matchesKernelDefinition(GraphSpec{}, erased)) << "kernel_match needs ragged 0";
    EXPECT_FALSE(matchesKernelDefinition(headMajor, erased));

    KernelSpec ragged;
    ragged.ragged = 1;
    EXPECT_FALSE(matchesKernel(GraphSpec{}, ragged));
    EXPECT_FALSE(matchesKernel(headMajor, ragged));
}

// Strided layouts keep matching on the graph's own dims: the head counts reach the kernel from
// the graph, so the one candidate of a (dtype, head size, mask, tile) serves a grouped
// head-major graph too.
TEST(TestGfx950AttentionDenseKernelMatch, ServesAGroupedHeadMajorGraphFromTheOneCandidate)
{
    GraphSpec grouped;
    grouped.numQueryHeads = 8;
    grouped.numKvHeads = 2;
    grouped.setEveryLayout(SdpaLayout::BHSD);
    EXPECT_TRUE(matchesKernel(grouped, KernelSpec{}));
}

TEST(TestGfx950AttentionDenseKernelMatch, AcceptsTheCandidateBakedForThisGraph)
{
    EXPECT_TRUE(matchesKernel(GraphSpec{}, KernelSpec{}));
}

TEST(TestGfx950AttentionDenseKernelMatch, RefusesACandidateBakedForAnotherDtype)
{
    KernelSpec kernel;
    kernel.dtype = "FP16";
    EXPECT_FALSE(matchesKernel(GraphSpec{}, kernel));
}

TEST(TestGfx950AttentionDenseKernelMatch, AlignedCandidateAcceptsDifferentBatch)
{
    // Aligned (ragged=0) kernels are shape-generic: batch/seqlen equality is not enforced.
    KernelSpec kernel;
    kernel.batch = BATCH + 1;
    EXPECT_TRUE(matchesKernel(GraphSpec{}, kernel));
}

TEST(TestGfx950AttentionDenseKernelMatch, AlignedCandidateAcceptsDifferentSeqLen)
{
    // Same shape-generic rule: seqlen mismatch is not a rejection for aligned kernels.
    KernelSpec kernel;
    kernel.seqLenKv = SEQ * 2;
    EXPECT_TRUE(matchesKernel(GraphSpec{}, kernel));
}

TEST(TestGfx950AttentionDenseKernelMatch, RefusesACandidateBakedForAnotherHeadSize)
{
    // head_size is baked (the builder's single D), and 256/64 is a legal tile at both
    // head sizes, so only the head-size compare separates the candidates. A D64 binary
    // serving a D128 graph reads half of every row, and the reverse reads past it.
    GraphSpec d64Graph;
    d64Graph.headSize = 64;
    KernelSpec d64Candidate;
    d64Candidate.headSize = 64;
    KernelSpec d128Candidate;
    d128Candidate.headSize = 128;

    EXPECT_TRUE(matchesKernel(d64Graph, d64Candidate));
    EXPECT_FALSE(matchesKernel(d64Graph, d128Candidate));

    const GraphSpec d128Graph;
    EXPECT_TRUE(matchesKernel(d128Graph, d128Candidate));
    EXPECT_FALSE(matchesKernel(d128Graph, d64Candidate));
}

TEST(TestGfx950AttentionDenseKernelMatch, OneCandidateServesEveryHeadCount)
{
    // The metadata carries no head counts: the kernel reads them as kernargs from the
    // graph, so one candidate matches MHA, GQA, MQA and non-power-of-two head counts.
    const KernelSpec kernel;
    for(const auto& [queryHeads, kvHeads] : std::vector<std::pair<int64_t, int64_t>>{
            {1, 1}, {6, 3}, {64, 8}, {9, 9}, {HEADS * 2, HEADS}})
    {
        GraphSpec graph;
        graph.numQueryHeads = queryHeads;
        graph.numKvHeads = kvHeads;
        EXPECT_TRUE(matchesKernel(graph, kernel)) << "Hq=" << queryHeads << " Hkv=" << kvHeads;
    }
}

TEST(TestGfx950AttentionDenseKernelMatch, RefusesACandidateBakedForTheOtherMask)
{
    KernelSpec kernel;
    kernel.causal = 0; // default GraphSpec is causal
    EXPECT_FALSE(matchesKernel(GraphSpec{}, kernel));
}

TEST(TestGfx950AttentionDenseKernelMatch, RefusesARaggedCandidateForAnAlignedGraph)
{
    // A ragged build bakes its shape and pads boundary tiles on-chip. The catalog ships
    // only shape-generic builds, so one is declined even where every length is aligned.
    KernelSpec kernel;
    kernel.ragged = 1;
    EXPECT_FALSE(matchesKernel(GraphSpec{}, kernel));
}

TEST(TestGfx950AttentionDenseKernelMatch, RefusesAnAlignedCandidateForANonMultipleGraph)
{
    // 4000 is a multiple of neither block_m: an aligned build has no boundary handling
    // for the partial final query block.
    GraphSpec graph;
    graph.seqLenQ = 4000;
    graph.seqLenKv = 4000;
    KernelSpec aligned;
    aligned.seqLenQ = 4000;
    aligned.seqLenKv = 4000;
    EXPECT_FALSE(matchesKernel(graph, aligned));
}

TEST(TestGfx950AttentionDenseKernelMatch, RefusesAnAlignedCandidateWhoseTileDoesNotDivideSeqLenKv)
{
    // The candidate's own block_n must divide Skv. 288 is not a multiple of the baseline's
    // 64, so the baseline declines; the BN32 neighbour that does serve it is pinned below.
    GraphSpec graph;
    graph.seqLenKv = 288;
    KernelSpec kernel;
    kernel.seqLenKv = 288;
    EXPECT_FALSE(matchesKernel(graph, kernel));
}

TEST(TestGfx950AttentionDenseKernelMatch, AlignedKernelAcceptsDifferentBatch)
{
    // The shape-generic rule in the other direction: the graph's batch moves, not the KD's.
    GraphSpec graph;
    graph.batch = 4;

    KernelSpec kernel;
    kernel.ragged = 0;
    kernel.batch = 1; // canonical build input, not a runtime constraint

    EXPECT_TRUE(matchesKernel(graph, kernel));
}

TEST(TestGfx950AttentionDenseKernelMatch, RefusesWindowedCandidateForPlainGraph)
{
    // The KV-loop bound is baked at compile time; a windowed variant must not serve
    // a plain graph.
    KernelSpec kernel;
    kernel.slidingWindow = 128;
    EXPECT_FALSE(matchesKernel(GraphSpec{}, kernel));
}

// ---------------------------------------------------------------------------
// Candidate-relative tiles. Each cohort is authored as the catalog authors it --
// canonical B1/Sq512/Skv512 build inputs, one candidate per tile -- and every graph
// below differs from those inputs, so an admitted candidate is runtime-shape reuse.
// ---------------------------------------------------------------------------

TEST(TestGfx950AttentionDenseTileMatch, D128CrossAttentionQ384AdmitsExactlyTheBm128Tiles)
{
    // 384 is a multiple of 128 and not of 256; 512 is a multiple of every block_n.
    EXPECT_EQ(admittedTiles(d128H9Noncausal(1, 384, 512), d128H9Cohort()),
              (TileSet{{128, 32}, {128, 64}, {128, 128}}));
}

TEST(TestGfx950AttentionDenseTileMatch, D128CrossAttentionKv192AdmitsBothBlockMsAtBn32And64)
{
    // 192 is a multiple of 32 and 64 but not of 128.
    EXPECT_EQ(admittedTiles(d128H9Noncausal(1, 1024, 192), d128H9Cohort()),
              (TileSet{{128, 32}, {128, 64}, {256, 32}, {256, 64}}));
}

TEST(TestGfx950AttentionDenseTileMatch, D128CrossAttentionKv288And416AdmitOnlyBn32)
{
    // Both are odd multiples of 32: the baseline declines, and only the BN32 tiles serve.
    for(const int64_t seqLenKv : {int64_t{288}, int64_t{416}})
    {
        EXPECT_EQ(admittedTiles(d128H9Noncausal(1, 1024, seqLenKv), d128H9Cohort()),
                  (TileSet{{128, 32}, {256, 32}}))
            << "seqlen_kv " << seqLenKv;
    }
}

TEST(TestGfx950AttentionDenseTileMatch, D128LongKvAdmitsEveryAuthoredTile)
{
    // 62208 = 486 * 128, so every block_n divides it.
    EXPECT_EQ(admittedTiles(d128H9Noncausal(1, 1024, 62208), d128H9Cohort()),
              tileSetOf(d128Tiles()));
}

TEST(TestGfx950AttentionDenseTileMatch, D128GqaCausalRuntimeBatchAdmitsAllSixTiles)
{
    // BF16/D128/H32/8 top-left causal at B3, Sq=Skv=1536: 1536 = 6 * 256 = 12 * 128.
    GraphSpec graph;
    graph.batch = 3;
    graph.numQueryHeads = 32;
    graph.numKvHeads = 8;
    graph.seqLenQ = 1536;
    graph.seqLenKv = 1536;

    KernelSpec semantic = canonicalAligned();
    semantic.causal = 1;

    EXPECT_EQ(admittedTiles(graph, cohortOf(semantic, d128Tiles())), tileSetOf(d128Tiles()));
}

TEST(TestGfx950AttentionDenseTileMatch, D64SelfAttentionAdmitsAllSevenTilesIncludingBn256)
{
    EXPECT_EQ(admittedTiles(d64H32Noncausal(1024, 1024), d64H32Cohort()), tileSetOf(d64Tiles()));
}

TEST(TestGfx950AttentionDenseTileMatch, D64Kv128ExcludesOnlyTheBn256Tile)
{
    EXPECT_EQ(admittedTiles(d64H32Noncausal(1024, 128), d64H32Cohort()),
              (TileSet{{128, 32}, {128, 64}, {128, 128}, {256, 32}, {256, 64}, {256, 128}}));
}

TEST(TestGfx950AttentionDenseTileMatch, RefusesTilesGfx950DoesNotBuildEvenWhereTheyWouldDivide)
{
    // Every length below is a multiple of every block_n, so only the tile rules decide.
    // 128/256 fails block_m % block_n at both head sizes; D128 256/256 passes the Python
    // rules and fails the LDS budget. D64 256/256 is the positive neighbour.
    const GraphSpec d64 = d64H32Noncausal(1024, 1024);
    const GraphSpec d128 = d128H9Noncausal(1, 1024, 1024);

    EXPECT_FALSE(matchesKernel(d64, withTile(d64H32Cohort().front(), 128, 256)));
    EXPECT_FALSE(matchesKernel(d128, withTile(d128H9Cohort().front(), 128, 256)));
    EXPECT_FALSE(matchesKernel(d128, withTile(d128H9Cohort().front(), 256, 256)));
    EXPECT_TRUE(matchesKernel(d64, withTile(d64H32Cohort().front(), 256, 256)));
}

TEST(TestGfx950AttentionDenseTileMatch, BothLengthsAreCheckedAgainstTheCandidateTile)
{
    // One graph per failing length, each beside a tile that the same graph admits.
    // Sq 128 x Skv 512: block_m 256 declines, 128 admits.
    const auto q128 = d128H9Noncausal(1, 128, 512);
    EXPECT_FALSE(matchesKernel(q128, withTile(canonicalD128H9(), 256, 64)));
    EXPECT_TRUE(matchesKernel(q128, withTile(canonicalD128H9(), 128, 64)));
    // Sq 512 x Skv 96: block_n 64 declines, 32 admits.
    const auto kv96 = d128H9Noncausal(1, 512, 96);
    EXPECT_FALSE(matchesKernel(kv96, withTile(canonicalD128H9(), 256, 64)));
    EXPECT_TRUE(matchesKernel(kv96, withTile(canonicalD128H9(), 256, 32)));
}

TEST(TestGfx950AttentionDenseTileMatch, AlternativeTilesKeepTheMaskRules)
{
    // TOP_LEFT_CAUSAL at unequal lengths is served; BOTTOM_RIGHT_CAUSAL at unequal
    // lengths is declined by graph_match for every tile alike, and served at equal ones.
    GraphSpec topLeft;
    topLeft.seqLenQ = 384;
    topLeft.seqLenKv = 512;
    EXPECT_TRUE(matchesKernel(topLeft, withTile(KernelSpec{}, 128, 32)));

    GraphSpec bottomRightUnequal = topLeft;
    bottomRightUnequal.alignment = data_objects::DiagonalAlignment::BOTTOM_RIGHT;
    EXPECT_FALSE(matchGraph(bottomRightUnequal).has_value());

    GraphSpec bottomRightEqual = bottomRightUnequal;
    bottomRightEqual.seqLenKv = 384;
    EXPECT_TRUE(matchesKernel(bottomRightEqual, withTile(KernelSpec{}, 128, 128)));
}

TEST(TestGfx950AttentionDenseTileMatch, AlternativeTilesKeepTheSemanticFieldComparisons)
{
    // A BM128 candidate differing in one semantic field from a graph it would otherwise
    // serve. The unperturbed candidate is the positive neighbour.
    const GraphSpec graph = d128H9Noncausal(1, 384, 512);
    const KernelSpec match = withTile(canonicalD128H9(), 128, 32);
    EXPECT_TRUE(matchesKernel(graph, match));

    KernelSpec otherDtype = match;
    otherDtype.dtype = "FP16";
    EXPECT_FALSE(matchesKernel(graph, otherDtype));

    // Head counts are not metadata: another head configuration still matches.
    GraphSpec otherHeads = graph;
    otherHeads.numQueryHeads = 12;
    otherHeads.numKvHeads = 3;
    EXPECT_TRUE(matchesKernel(otherHeads, match));

    KernelSpec otherMask = match;
    otherMask.causal = 1;
    EXPECT_FALSE(matchesKernel(graph, otherMask));

    // FP16 graph against the FP16 candidate, and D64 against D64: both dtypes and both
    // head sizes are served at the alternative tile.
    GraphSpec fp16Graph = graph;
    fp16Graph.dataType = data_objects::DataType::HALF;
    EXPECT_TRUE(matchesKernel(fp16Graph, otherDtype));

    GraphSpec d64Graph = graph;
    d64Graph.headSize = 64;
    KernelSpec d64Candidate = match;
    d64Candidate.headSize = 64;
    EXPECT_TRUE(matchesKernel(d64Graph, d64Candidate));
}

// ---------------------------------------------------------------------------
// Malformed tile metadata. Each is declined outright -- no default substituted, and no
// division by the value: a zero block_n that reached `Skv % block_n` would fault the
// process rather than fail the expectation.
// ---------------------------------------------------------------------------

TEST(TestGfx950AttentionDenseTileMatch, AcceptsARecordCompletedToTheBaselineTile)
{
    // A legacy record's raw form omits the tile; completion supplies 256/64 and the
    // candidate is served. This is the positive neighbour of every case below.
    EXPECT_TRUE(matchesKernel(GraphSpec{}, KernelSpec{}));
}

TEST(TestGfx950AttentionDenseTileMatch, DeclinesARecordWhoseTileWasNeverCompleted)
{
    for(const char* field : {"block_m", "block_n"})
    {
        auto kernel = makeKernel(KernelSpec{});
        kernel.metadata.erase(field);
        EXPECT_FALSE(matchesKernelDefinition(GraphSpec{}, kernel)) << "missing " << field;
    }
}

TEST(TestGfx950AttentionDenseTileMatch, DeclinesZeroNegativeAndUnbuiltTileValues)
{
    // Sq = Skv = 256 is a multiple of every legal tile, so only validation can decline.
    const std::vector<std::pair<int64_t, int64_t>> malformed{
        {0, 64}, {256, 0}, {0, 0}, {-256, 64}, {256, -64}, {64, 64}, {512, 64}, {256, 48}};
    for(const auto& [blockM, blockN] : malformed)
    {
        EXPECT_FALSE(matchesKernel(GraphSpec{}, withTile(KernelSpec{}, blockM, blockN)))
            << blockM << "/" << blockN;
    }
}

TEST(TestGfx950AttentionDenseTileMatch, DeclinesATileFieldOfTheWrongType)
{
    // Each value names 256 or 64 in some other type; none may be read as the integer.
    using hipdnn_plugin_sdk::ingestor::MetadataValue;
    const std::vector<MetadataValue> blockMSpellings{MetadataValue{std::string("256")},
                                                     MetadataValue{256.0},
                                                     MetadataValue{true},
                                                     MetadataValue{std::vector<int64_t>{256}}};
    for(const auto& value : blockMSpellings)
    {
        auto kernel = makeKernel(KernelSpec{});
        kernel.metadata[std::string("block_m")] = value;
        EXPECT_FALSE(matchesKernelDefinition(GraphSpec{}, kernel))
            << "block_m held alternative " << value.index();
    }

    auto kernel = makeKernel(KernelSpec{});
    kernel.metadata[std::string("block_n")] = MetadataValue{std::string("64")};
    EXPECT_FALSE(matchesKernelDefinition(GraphSpec{}, kernel));
}

// ---------------------------------------------------------------------------
// Aligned-only. A ragged record is declined at every shape, and a graph whose lengths
// no tile divides admits nothing; the aligned cohort beside it still serves whatever
// its own tiles divide.
// ---------------------------------------------------------------------------

TEST(TestGfx950AttentionDenseTileMatch, DeclinesARaggedCandidateEvenAtItsExactAuthoredShape)
{
    // BF16/D64/H64/8 causal B1 S2016 and FP16/D64/H12/12 noncausal B16 S197: ragged
    // records meeting a graph equal to their metadata on every field.
    EXPECT_FALSE(matchesKernel(d64H64Kv8Causal(1, 2016, 2016), raggedRecord2016()));

    KernelSpec vitRagged = vitSemantic();
    vitRagged.ragged = 1;
    vitRagged.batch = 16;
    vitRagged.seqLenQ = 197;
    vitRagged.seqLenKv = 197;
    EXPECT_FALSE(matchesKernel(vitGraph197(), vitRagged));

    // A ragged record at a length its tile divides is declined too; the same record with
    // ragged=0 is the positive neighbour, so the flag alone is what declines it.
    KernelSpec atMultiple = raggedRecord2016();
    atMultiple.seqLenQ = 2048;
    atMultiple.seqLenKv = 2048;
    EXPECT_FALSE(matchesKernel(d64H64Kv8Causal(1, 2048, 2048), atMultiple));
    atMultiple.ragged = 0;
    EXPECT_TRUE(matchesKernel(d64H64Kv8Causal(1, 2048, 2048), atMultiple));
}

TEST(TestGfx950AttentionDenseTileMatch, DeclinesARaggedFieldThatIsMissingOrMistyped)
{
    // `ragged` is read without a throwing accessor: absent or non-integer declines the
    // candidate rather than faulting the match. Integer 0 is the positive neighbour.
    auto missing = makeKernel(KernelSpec{});
    missing.metadata.erase("ragged");
    EXPECT_FALSE(matchesKernelDefinition(GraphSpec{}, missing));

    auto mistyped = makeKernel(KernelSpec{});
    mistyped.metadata[std::string("ragged")]
        = hipdnn_plugin_sdk::ingestor::MetadataValue{std::string("0")};
    EXPECT_FALSE(matchesKernelDefinition(GraphSpec{}, mistyped));

    EXPECT_TRUE(matchesKernelDefinition(GraphSpec{}, makeKernel(KernelSpec{})));
}

TEST(TestGfx950AttentionDenseTileMatch, NonMultipleGraphsAdmitNoAlignedCandidate)
{
    // 2016 is a multiple of 32 but of no block_m; 197 is a multiple of nothing.
    EXPECT_EQ(admittedTiles(d64H64Kv8Causal(1, 2016, 2016), d64H64Kv8Cohort()), TileSet{});
    EXPECT_EQ(admittedTiles(vitGraph197(), cohortOf(vitSemantic(), d64Tiles())), TileSet{});
}

TEST(TestGfx950AttentionDenseTileMatch, EachLengthIsJudgedAgainstEachCandidateTile)
{
    // The 2016 cohort under one length changed at a time, then both. Each admits exactly
    // the tiles that divide its new lengths -- a batch change alone admits nothing.
    struct Case
    {
        const char* what;
        GraphSpec graph;
        TileSet admitted;
    };
    const std::vector<Case> cases{
        {"batch 2", d64H64Kv8Causal(2, 2016, 2016), TileSet{}},
        // TOP_LEFT_CAUSAL with Sq != Skv is served: 2048 is a multiple of both block_m,
        // 2016 of block_n 32 only.
        {"seqlen_q 2048", d64H64Kv8Causal(1, 2048, 2016), TileSet{{128, 32}, {256, 32}}},
        {"seqlen_kv 2048", d64H64Kv8Causal(1, 2016, 2048), TileSet{}},
        {"both 2048", d64H64Kv8Causal(1, 2048, 2048), tileSetOf(d64Tiles())},
    };
    for(const auto& c : cases)
    {
        SCOPED_TRACE(c.what);
        EXPECT_EQ(admittedTiles(c.graph, d64H64Kv8Cohort()), c.admitted);
    }
}

// ---------------------------------------------------------------------------
// Cold ranking, through the engine's own score symbol and the SDK heuristic that
// consumes it: the order a cold (unbenchmarked) plan build tries candidates in.
// ---------------------------------------------------------------------------

TEST(TestGfx950AttentionDenseScore, ScoresEveryTileDeterministicallyAsAPositiveFiniteWeight)
{
    // The properties the selector relies on beyond the order itself: a scorer that drifts
    // between calls makes plan selection unreproducible; a non-positive weight would read
    // as a refusal, but applicability is kernel_match's job and score only ranks what
    // already matched; and a NaN compares false against everything, so one of them turns
    // the ranking into whatever order the sort happened to visit the candidates in.
    for(const auto& candidate : d64H32Cohort())
    {
        SCOPED_TRACE(std::to_string(candidate.blockM) + "/" + std::to_string(candidate.blockN));
        const double score = scoreOf(candidate);
        EXPECT_EQ(score, scoreOf(candidate));
        EXPECT_GT(score, 0.0);
        EXPECT_TRUE(std::isfinite(score));
    }
}

/// One shape and the tile order the scorer must produce for it.
///
/// The orders are the measured rule's: closeness to `preferredTile` for the shape's
/// cohort, block_m weighted above block_n, then ascending (block_m, block_n) as the
/// remainder. Both cohorts here carry `causal = 0`, so both take the non-causal
/// thresholds.
///
/// A table rather than one test each, so adding a case is a data edit.
struct ColdOrderCase
{
    const char* name;
    GraphSpec graph;
    std::vector<KernelSpec> cohort;
    std::vector<Tile> expected;
};

std::vector<ColdOrderCase> coldOrderCases()
{
    return {
        // All seven D64 tiles are legal at S1024, so this pins the full order. D64
        // non-causal takes block_m 256 from 1024, and block_n 128 everywhere outside
        // D128 causal, so 256/128 leads and the rest fall back lexicographically.
        {"d64 s1024 non-causal, every tile legal",
         d64H32Noncausal(1024, 1024),
         d64H32Cohort(),
         {{256, 128}, {256, 32}, {256, 64}, {256, 256}, {128, 128}, {128, 32}, {128, 64}}},
        // Sq 384 rules out every block_m 256 tile, the preferred one included, so only
        // the block_n bonus separates what is left: 128/128 leads on that alone.
        {"d128 sq384 non-causal, preferred block_m cannot serve",
         d128H9Noncausal(1, 384, 512),
         d128H9Cohort(),
         {{128, 128}, {128, 32}, {128, 64}}},
        // The causal cohort, which is the one the rule treats differently: D128 causal is
        // the only cohort preferring block_n 64, and below its 4096 threshold it wants the
        // narrow query tile too. Both halves of the preference show here as 128/64 first.
        {"d128 s256 causal, both preferences differ from the non-causal cohorts",
         GraphSpec{},
         cohortOf(canonicalAligned(), d128Tiles()),
         {{128, 64}, {128, 32}, {128, 128}, {256, 64}, {256, 32}, {256, 128}}},
    };
}

TEST(TestGfx950AttentionDenseScore, RanksEachShapeInItsExpectedOrderWhateverTheIdOrder)
{
    // Ids are assigned twice -- ascending with the expected order, then descending --
    // so an order the selector's descriptor-id tie-break decided would differ between
    // the two runs and fail here rather than looking like a ranking.
    for(const auto& testCase : coldOrderCases())
    {
        SCOPED_TRACE(testCase.name);
        ASSERT_FALSE(testCase.expected.empty());
        // Only the ids move. The cohort keeps its authored tiles, so a case may expect
        // fewer tiles than the cohort holds: kernelMatches drops the ones the shape
        // cannot use before anything is ranked.
        for(const bool descendingIds : {false, true})
        {
            SCOPED_TRACE(descendingIds ? "descending ids" : "ascending ids");
            auto cohort = testCase.cohort;
            for(std::size_t i = 0; i < cohort.size(); ++i)
            {
                cohort.at(i).idByte = static_cast<unsigned>(descendingIds ? std::size_t{0x70} - i
                                                                          : std::size_t{0x10} + i);
            }
            EXPECT_EQ(coldOrder(testCase.graph, cohort), testCase.expected);
        }
    }
}

TEST(TestGfx950AttentionDenseScore, NeverRanksATileThatCannotServeTheShape)
{
    // Holds whatever `tilePreference` becomes. Scoring runs after kernelMatches, so a
    // tile in the ranking is a tile the engine will launch: one that does not divide
    // both lengths would read past the operands or drop the remainder, and no ordering
    // is a defence against that. Shapes chosen so each rules out a different slice of
    // the tile set rather than all or nothing.
    const std::vector<std::pair<const char*, GraphSpec>> shapes{
        {"d128 sq384: no block_m 256", d128H9Noncausal(1, 384, 512)},
        {"d128 skv192: only block_n 32 and 64", d128H9Noncausal(1, 1024, 192)},
        {"d64 skv128: every tile but block_n 256", d64H32Noncausal(1024, 128)},
    };
    for(const auto& [name, graph] : shapes)
    {
        SCOPED_TRACE(name);
        const auto cohort = graph.headSize == 64 ? d64H32Cohort() : d128H9Cohort();
        const auto ranked = coldOrder(graph, cohort);
        EXPECT_FALSE(ranked.empty()) << "a servable shape must rank at least one tile";
        for(const auto& [blockM, blockN] : ranked)
        {
            EXPECT_EQ(graph.seqLenQ % blockM, 0) << blockM << "/" << blockN;
            EXPECT_EQ(graph.seqLenKv % blockN, 0) << blockM << "/" << blockN;
        }
    }
}

} // namespace

} // namespace hip_kernel_provider::kernel_ingestor_engine::testing

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
