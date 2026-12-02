// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "engines/kernel_ingestor_engine/packs/Gfx950AttentionUnified3DGeometry.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/Gfx950AttentionUnified3DTestGraphs.hpp"

/**
 * @file TestGfx950AttentionUnified3DMatchers.cpp
 * @brief hipkernel:Gfx950AttentionUnified3D's graph match, kernel match and score.
 *
 * The rules that are this engine's own, each against the neighbouring graph or record that
 * must be refused: decode only (a longer query leaves rows unwritten), a GQA group dividing
 * 16, D256 at bf16 only, the NO_MASK decode graph served by the bottom-right causal kernel,
 * and a record that is not a decode-grid kernel launching exactly its segment and reduce
 * kernels. graph_match is its own copy of Unified2D's (layout, shape/dtype agreement, the
 * 32-bit K/V addressing cap, and the alibi/padding/mma_core_mode/implementation declines), so
 * this suite repeats those rows against the decode shape rather than relying on Unified2D's
 * suite to cover its copy.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::testing
{
namespace
{

using namespace unified3d;
using hipdnn_plugin_sdk::ingestor::tryGetBoundInt;

int64_t boundMask(const GraphSpec& spec)
{
    const auto bound = matchGraph(spec);
    EXPECT_TRUE(bound.has_value());
    return bound.has_value() ? tryGetBoundInt(*bound, MASK_TOKEN).value_or(-1) : -1;
}

/// A named perturbation of the default graph that graph_match must decline.
struct DeclineCase
{
    std::string name;
    GraphSpec spec;
};

void expectEveryCaseDeclines(const std::vector<DeclineCase>& cases)
{
    ASSERT_FALSE(cases.empty());
    for(const auto& declineCase : cases)
    {
        EXPECT_FALSE(matchGraph(declineCase.spec).has_value())
            << declineCase.name << ": graph_match bound a graph the kernel cannot serve";
    }
}

} // namespace

// =============================================================================
// graph_match
// =============================================================================

TEST(TestGfx950AttentionUnified3DMatchers, AcceptsTheDefaultDecodeGraph)
{
    EXPECT_TRUE(matchGraph(GraphSpec{}).has_value());
}

/// The decode grid launches one CTA per sequence and reads one query row from it; the rows
/// after it would be left unwritten with a success status.
TEST(TestGfx950AttentionUnified3DMatchers, DeclinesAQueryLongerThanOneToken)
{
    for(const int64_t seqLenQ : {2, 16, 128})
    {
        SCOPED_TRACE("seqlen_q " + std::to_string(seqLenQ));
        GraphSpec spec;
        spec.seqLenQ = seqLenQ;
        EXPECT_FALSE(matchGraph(spec).has_value());
    }
}

/// The segment kernel fixes BLOCK_M at 16 rows, so the group must divide it: 8 over 2 (4)
/// and 16 over 1 are served; 12 over 2 (6) is a whole group that does not divide 16.
TEST(TestGfx950AttentionUnified3DMatchers, NeedsAGqaGroupDividingSixteen)
{
    GraphSpec dividing;
    dividing.numQueryHeads = 16;
    dividing.numKvHeads = 1;
    EXPECT_TRUE(matchGraph(dividing).has_value());

    GraphSpec six;
    six.numQueryHeads = 12;
    six.numKvHeads = 2;
    EXPECT_FALSE(matchGraph(six).has_value());

    GraphSpec thirtyTwo;
    thirtyTwo.numQueryHeads = 32;
    thirtyTwo.numKvHeads = 1;
    EXPECT_FALSE(matchGraph(thirtyTwo).has_value());
}

/// rocKE's d256_decode cohort is bf16 only.
TEST(TestGfx950AttentionUnified3DMatchers, ServesD256AtBf16Only)
{
    GraphSpec bf16;
    bf16.headSize = 256;
    EXPECT_TRUE(matchGraph(bf16).has_value());

    GraphSpec fp16 = bf16;
    fp16.dataType = data_objects::DataType::HALF;
    EXPECT_FALSE(matchGraph(fp16).has_value());

    GraphSpec fp16d128;
    fp16d128.dataType = data_objects::DataType::HALF;
    EXPECT_TRUE(matchGraph(fp16d128).has_value());
}

TEST(TestGfx950AttentionUnified3DMatchers, DeclinesAHeadSizeOutsideTheCatalog)
{
    GraphSpec spec;
    spec.headSize = 96;
    EXPECT_FALSE(matchGraph(spec).has_value());
}

/// One query row sees every key under full attention and under bottom-right causal alike,
/// so the catalog carries one kernel for both and the match binds that kernel's key. Top-left
/// causal (one row sees key 0 only) keeps its own.
TEST(TestGfx950AttentionUnified3DMatchers, BindsNoMaskDecodeAsBottomRightCausal)
{
    GraphSpec none;
    setMask(none, NO_MASK);
    EXPECT_EQ(boundMask(none), BOTTOM_RIGHT_CAUSAL);

    GraphSpec bottomRight;
    setMask(bottomRight, BOTTOM_RIGHT_CAUSAL);
    EXPECT_EQ(boundMask(bottomRight), BOTTOM_RIGHT_CAUSAL);

    GraphSpec topLeft;
    setMask(topLeft, TOP_LEFT_CAUSAL);
    EXPECT_EQ(boundMask(topLeft), TOP_LEFT_CAUSAL);
}

TEST(TestGfx950AttentionUnified3DMatchers, DeclinesASlidingWindow)
{
    GraphSpec spec;
    spec.leftBound = 64;
    EXPECT_FALSE(matchGraph(spec).has_value());
}

/// The kernel reads K/V as a gap-free paged cache and takes no stride arguments, so a
/// differently-strided K or V is read as if it were this one: elements in bounds, wrong
/// values, no fault. Each operand on its own, in each wrong layout.
TEST(TestGfx950AttentionUnified3DMatchers, DeclinesAKeyOrValueThatIsNotDenseBshd)
{
    std::vector<DeclineCase> cases;
    for(const auto layout : {SdpaLayout::BHSD, SdpaLayout::PADDED_BSHD})
    {
        const std::string spelling = layout == SdpaLayout::BHSD ? "BHSD" : "padded BSHD";
        GraphSpec k;
        k.kLayout = layout;
        cases.push_back({"K " + spelling, k});
        GraphSpec v;
        v.vLayout = layout;
        cases.push_back({"V " + spelling, v});
    }
    expectEveryCaseDeclines(cases);
}

/// Q and O carry one query token at decode (seqlen_q 1), so BHSD and BSHD are byte-identical
/// for them -- the sequence axis's stride is never read when its extent is 1 -- and declining
/// BHSD would refuse a graph the kernel serves perfectly. Padded BSHD still introduces a real
/// batch-stride gap at any seqlen_q, so it is declined like K/V's.
TEST(TestGfx950AttentionUnified3DMatchers, AcceptsQAndOInBhsdButNotPaddedBshd)
{
    GraphSpec qBhsd;
    qBhsd.qLayout = SdpaLayout::BHSD;
    EXPECT_TRUE(matchGraph(qBhsd).has_value());
    GraphSpec oBhsd;
    oBhsd.oLayout = SdpaLayout::BHSD;
    EXPECT_TRUE(matchGraph(oBhsd).has_value());

    std::vector<DeclineCase> cases;
    GraphSpec qPadded;
    qPadded.qLayout = SdpaLayout::PADDED_BSHD;
    cases.push_back({"Q padded BSHD", qPadded});
    GraphSpec oPadded;
    oPadded.oLayout = SdpaLayout::PADDED_BSHD;
    cases.push_back({"O padded BSHD", oPadded});
    expectEveryCaseDeclines(cases);
}

TEST(TestGfx950AttentionUnified3DMatchers, DeclinesOperandsThatDisagreeInShapeOrType)
{
    std::vector<DeclineCase> cases;
    GraphSpec mixed;
    mixed.kDataType = data_objects::DataType::HALF;
    cases.push_back({"K dtype differs from Q", mixed});
    GraphSpec vShorter;
    vShorter.vSeqLen = 64;
    cases.push_back({"V sequence differs from K", vShorter});
    GraphSpec oHeads;
    oHeads.oHeads = 4;
    cases.push_back({"O heads differ from Q", oHeads});
    GraphSpec f32;
    f32.dataType = data_objects::DataType::FLOAT;
    cases.push_back({"float32", f32});
    expectEveryCaseDeclines(cases);
}

/// The kernels are built with 32-bit K/V byte addressing and bound their buffer loads at
/// 0x7FFF0000 bytes: past that, loads return zeros. The default decode graph's Sq is 1, so only
/// K/V (not Q/O) can reach the bound; batch 1, Hkv 8, D128 matches Unified2D's boundary case.
/// 1048544 keys of 8 heads x 128 x 2 bytes is exactly 0x7FFF0000 bytes, served; one more
/// 16-key block, 1048560 keys (2147450880 bytes), is over the bound.
TEST(TestGfx950AttentionUnified3DMatchers, DeclinesACacheBeyondThirtyTwoBitAddressing)
{
    GraphSpec atCap;
    atCap.batch = 1;
    atCap.numQueryHeads = 8;
    atCap.numKvHeads = 8;
    atCap.seqLenKv = 1048544; // 2147418112 bytes
    EXPECT_TRUE(matchGraph(atCap).has_value());

    GraphSpec over = atCap;
    over.seqLenKv = 1048560; // 2147450880 bytes
    EXPECT_FALSE(matchGraph(over).has_value());
    over.seqLenKv = 1048576; // 2^31 bytes
    EXPECT_FALSE(matchGraph(over).has_value());
}

/// This copy of Unified2D's catch-all feature decline: no ALiBi, no padding mask, an
/// allow-listed mma_core_mode, and AUTO-only execution hints.
TEST(TestGfx950AttentionUnified3DMatchers, DeclinesAlibiPaddingMmaCoreModeAndImplementationHints)
{
    std::vector<DeclineCase> cases;
    GraphSpec alibi;
    alibi.alibiMask = true;
    cases.push_back({"alibi_mask", alibi});
    GraphSpec padding;
    padding.paddingMask = true;
    cases.push_back({"padding_mask", padding});
    GraphSpec mma;
    mma.mmaCoreMode = data_objects::DataType::FLOAT;
    cases.push_back({"mma_core_mode FLOAT", mma});
    GraphSpec composite;
    composite.implementation = data_objects::AttentionImplementation::COMPOSITE;
    cases.push_back({"implementation COMPOSITE", composite});
    expectEveryCaseDeclines(cases);
}

/// Explicit UNSET/HALF/BFLOAT16 mma_core_mode is inert, not a feature: declining it would
/// refuse decode graphs the cuDNN-compat shim writes by default.
TEST(TestGfx950AttentionUnified3DMatchers, AcceptsTheInertMmaCoreModeSpellings)
{
    for(const auto mode : {data_objects::DataType::HALF, data_objects::DataType::BFLOAT16})
    {
        GraphSpec spec;
        spec.mmaCoreMode = mode;
        EXPECT_TRUE(matchGraph(spec).has_value());
    }
}

/// A ragged (RFC-0014) operand packs its tokens behind an offsets tensor, padded per
/// sequence; read as dense BSHD it gives wrong elements in bounds. Each operand on its own.
TEST(TestGfx950AttentionUnified3DMatchers, DeclinesARaggedOperand)
{
    ASSERT_TRUE(matchGraph(GraphSpec{}).has_value());
    for(const int64_t uid : {Q_UID, K_UID, V_UID, O_UID})
    {
        SCOPED_TRACE("ragged operand uid " + std::to_string(uid));
        GraphSpec spec;
        spec.raggedOperand = uid;
        EXPECT_FALSE(matchGraph(spec).has_value());
    }
}

TEST(TestGfx950AttentionUnified3DMatchers, DeclinesAKeyLengthNotAWholeNumberOfBlocks)
{
    GraphSpec spec;
    spec.seqLenKv = 100;
    EXPECT_FALSE(matchGraph(spec).has_value());
}

// =============================================================================
// attn_mask: an FP32 additive bias, served only by the bias kernels
// =============================================================================

TEST(TestGfx950AttentionUnified3DMatchers, AcceptsEveryAttnMaskLayoutTheKernelsRead)
{
    for(const auto& biasCase : servedBiasCases(GraphSpec{}))
    {
        EXPECT_TRUE(matchGraph(biasCase.spec).has_value()) << biasCase.name;
    }
}

/// The bias uid and its batch, head and query-row strides are bound for kernelMatches and
/// the launch, each broadcast axis (the single query row among them) at stride 0; a graph
/// without one binds NO_BIAS.
TEST(TestGfx950AttentionUnified3DMatchers, BindsTheAttnMaskAndItsStrides)
{
    const auto bound = matchGraph(withBias(GraphSpec{}));
    ASSERT_TRUE(bound.has_value());
    EXPECT_EQ(tryGetBoundInt(*bound, BIAS_UID_TOKEN), BIAS_UID);
    EXPECT_EQ(tryGetBoundInt(*bound, BIAS_STRIDE_BATCH_TOKEN), 8 * 256);
    EXPECT_EQ(tryGetBoundInt(*bound, BIAS_STRIDE_HEAD_TOKEN), 256);
    EXPECT_EQ(tryGetBoundInt(*bound, BIAS_STRIDE_QUERY_TOKEN), 0);

    const auto plain = matchGraph(GraphSpec{});
    ASSERT_TRUE(plain.has_value());
    EXPECT_EQ(tryGetBoundInt(*plain, BIAS_UID_TOKEN), -1);
}

TEST(TestGfx950AttentionUnified3DMatchers, DeclinesAnAttnMaskTheKernelCannotRead)
{
    std::vector<DeclineCase> cases;
    for(const auto& biasCase : declinedBiasCases(GraphSpec{}))
    {
        cases.push_back({biasCase.name, biasCase.spec});
    }
    GraphSpec ragged = withBias(GraphSpec{});
    ragged.raggedOperand = BIAS_UID;
    cases.push_back({"ragged attn_mask", ragged});
    expectEveryCaseDeclines(cases);
}

/// A graph with an attn_mask and the stats output matches, as each alone does: the bias
/// segment and the LSE-on reduce are separate launches of one kernel.
TEST(TestGfx950AttentionUnified3DMatchers, MatchesAnAttnMaskWithTheStatsOutput)
{
    GraphSpec both = withBias(GraphSpec{});
    both.stats = true;
    EXPECT_TRUE(matchGraph(both).has_value());

    GraphSpec stats;
    stats.stats = true;
    EXPECT_TRUE(matchGraph(stats).has_value());
    EXPECT_TRUE(matchGraph(withBias(GraphSpec{})).has_value());
}

/// The kernel addresses the bias with 32-bit element offsets: the last element a launch
/// reads may be 2^31 - 1, not 2^31.
TEST(TestGfx950AttentionUnified3DMatchers, DeclinesAnAttnMaskReachingPastThirtyTwoBitOffsets)
{
    EXPECT_TRUE(matchGraph(biasReachingElement(GraphSpec{}, true)).has_value());
    EXPECT_FALSE(matchGraph(biasReachingElement(GraphSpec{}, false)).has_value());
}

// =============================================================================
// kernel_match
// =============================================================================

TEST(TestGfx950AttentionUnified3DMatchers, MatchesTheShippedKernelForTheDefaultGraph)
{
    EXPECT_TRUE(matchesKernel(GraphSpec{}, KernelSpec{}));
}

TEST(TestGfx950AttentionUnified3DMatchers, MatchesTheBottomRightKernelForANoMaskGraph)
{
    GraphSpec graph;
    setMask(graph, NO_MASK);
    KernelSpec bottomRight;
    bottomRight.maskType = BOTTOM_RIGHT_CAUSAL;
    EXPECT_TRUE(matchesKernel(graph, bottomRight));
    EXPECT_FALSE(matchesKernel(graph, KernelSpec{}));
}

/// Each baked field against the graph, one at a time.
TEST(TestGfx950AttentionUnified3DMatchers, DeclinesARecordThatDisagreesWithTheGraph)
{
    KernelSpec dtype;
    dtype.dtype = "FP16";
    EXPECT_FALSE(matchesKernel(GraphSpec{}, dtype));

    KernelSpec head;
    head.headSize = 64;
    EXPECT_FALSE(matchesKernel(GraphSpec{}, head));

    KernelSpec queryHeads;
    queryHeads.numQueryHeads = 16;
    EXPECT_FALSE(matchesKernel(GraphSpec{}, queryHeads));

    KernelSpec kvHeads;
    kvHeads.numKvHeads = 4;
    EXPECT_FALSE(matchesKernel(GraphSpec{}, kvHeads));

    KernelSpec mask;
    mask.maskType = BOTTOM_RIGHT_CAUSAL;
    EXPECT_FALSE(matchesKernel(GraphSpec{}, mask));

    KernelSpec window;
    window.slidingWindow = 128;
    EXPECT_FALSE(matchesKernel(GraphSpec{}, window));
}

/// Without its reduce launch the segment kernel's partial results are never combined and
/// the output is never written; an extra or renamed launch is one this handler never runs.
/// The state manager drops these against launchNames() first; this is the native's own
/// refusal for a caller that hands it a definition directly.
TEST(TestGfx950AttentionUnified3DMatchers, DeclinesARecordWhoseLaunchesAreNotSegmentAndReduce)
{
    EXPECT_TRUE(matchesKernel(GraphSpec{}, KernelSpec{}));

    for(const auto& launches : std::vector<std::vector<std::string>>{
            {},
            {"segment"},
            {"segment", "merge"},
            {"segment", "reduce", "extra"},
        })
    {
        KernelSpec spec;
        spec.launches = launches;
        EXPECT_FALSE(matchesKernel(GraphSpec{}, spec)) << launches.size() << " launch(es)";
    }
}

/// This engine launches the decode grid only; a prefill-grid record would be launched with
/// the wrong grid.
TEST(TestGfx950AttentionUnified3DMatchers, DeclinesARecordThatIsNotADecodeGridKernel)
{
    KernelSpec prefill;
    prefill.useDecodeGrid = 0;
    EXPECT_FALSE(matchesKernel(GraphSpec{}, prefill));
}

/// Decode carries no NO_MASK kernel; a record claiming one is malformed.
TEST(TestGfx950AttentionUnified3DMatchers, DeclinesARecordKeyedNoMask)
{
    GraphSpec graph;
    setMask(graph, NO_MASK);
    KernelSpec none;
    none.maskType = NO_MASK;
    EXPECT_FALSE(matchesKernel(graph, none));
}

TEST(TestGfx950AttentionUnified3DMatchers, DeclinesARecordWithAnUnbuildableGeometry)
{
    KernelSpec segments;
    segments.numSegments = 0;
    EXPECT_FALSE(matchesKernel(GraphSpec{}, segments));

    KernelSpec block;
    block.blockSize = 24;
    EXPECT_FALSE(matchesKernel(GraphSpec{}, block));
}

/// The identity cache is whole blocks of the candidate's own size: Skv 272 is seventeen
/// 16-token blocks, and not a whole number of 32-token ones.
TEST(TestGfx950AttentionUnified3DMatchers, DeclinesABlockSizeThatDoesNotDivideTheKeyLength)
{
    GraphSpec graph;
    graph.seqLenKv = 272;
    EXPECT_TRUE(matchesKernel(graph, KernelSpec{}));
    KernelSpec block32;
    block32.blockSize = 32;
    EXPECT_FALSE(matchesKernel(graph, block32));
}

TEST(TestGfx950AttentionUnified3DMatchers, MatchesTheD256KernelForABf16D256Graph)
{
    GraphSpec graph;
    graph.headSize = 256;
    KernelSpec d256;
    d256.headSize = 256;
    d256.numSegments = 128;
    EXPECT_TRUE(matchesKernel(graph, d256));
}

// =============================================================================
// score
// =============================================================================

TEST(TestGfx950AttentionUnified3DMatchers, RanksFewerSegmentsFirstWithDistinctScores)
{
    const KernelSpec sixteen;
    KernelSpec thirtyTwo;
    thirtyTwo.numSegments = 32;
    KernelSpec oneTwentyEight;
    oneTwentyEight.numSegments = 128;
    const double a = scoreOf(GraphSpec{}, sixteen);
    const double b = scoreOf(GraphSpec{}, thirtyTwo);
    const double c = scoreOf(GraphSpec{}, oneTwentyEight);
    EXPECT_GT(a, b);
    EXPECT_GT(b, c);
    EXPECT_GT(c, 0.0);
}

/// The span the score divides by follows the LDS-derived segment cap, so the widest legal
/// candidate still outranks a declined record and the one below it.
TEST(TestGfx950AttentionUnified3DMatchers, ScoresTheSegmentCapAboveZero)
{
    KernelSpec widest;
    widest.numSegments = GFX950_UNIFIED_3D_MAX_SEGMENTS;
    KernelSpec belowWidest;
    belowWidest.numSegments = GFX950_UNIFIED_3D_MAX_SEGMENTS - 1;
    const double top = scoreOf(GraphSpec{}, widest);
    EXPECT_GT(top, 0.0);
    EXPECT_GT(scoreOf(GraphSpec{}, belowWidest), top);
}

TEST(TestGfx950AttentionUnified3DMatchers, ScoresAnUnlaunchableRecordZero)
{
    KernelSpec noReduce;
    noReduce.launches = {"segment"};
    EXPECT_EQ(scoreOf(GraphSpec{}, noReduce), 0.0);
}

// =============================================================================
// stats (generate_stats): served only by the LSE-on kernels
// =============================================================================

/// The pack's NO_STATS: the bound stats uid of a graph that asks for none.
constexpr int64_t NO_STATS_UID = -1;

/// At decode (Sq 1) head-major [B, Hq, 1, 1] and token-major [B, 1, Hq, 1] are the same
/// memory, and the reduce writes it: both spellings are served, and the uid bound.
TEST(TestGfx950AttentionUnified3DMatchers, BindsADecodeStatsOutputInEitherSpelling)
{
    for(const bool tokenMajor : {false, true})
    {
        GraphSpec spec;
        spec.stats = true;
        spec.statsTokenMajor = tokenMajor;
        const auto bound = matchGraph(spec);
        ASSERT_TRUE(bound.has_value()) << "token-major " << tokenMajor;
        EXPECT_EQ(hipdnn_plugin_sdk::ingestor::tryGetBoundInt(*bound, STATS_TOKEN), STATS_UID);
    }
    const auto plain = matchGraph(GraphSpec{});
    ASSERT_TRUE(plain.has_value());
    EXPECT_EQ(hipdnn_plugin_sdk::ingestor::tryGetBoundInt(*plain, STATS_TOKEN), NO_STATS_UID);
}

TEST(TestGfx950AttentionUnified3DMatchers, DeclinesAStatsOutputTheReduceCannotWrite)
{
    GraphSpec half;
    half.stats = true;
    half.statsDataType = data_objects::DataType::HALF;
    EXPECT_FALSE(matchGraph(half).has_value());

    GraphSpec heads;
    heads.stats = true;
    heads.statsHeads = 4;
    EXPECT_FALSE(matchGraph(heads).has_value());

    GraphSpec maxOutput;
    maxOutput.stats = true;
    maxOutput.extra = [](auto& b) { b.add_max_tensor_uid(EXTRA_UID); };
    EXPECT_FALSE(matchGraph(maxOutput).has_value());
}

/// Only an LSE-on kernel serves a graph that asks for stats, and it serves no other: its
/// reduce's kernarg list ends in lse_ptr.
TEST(TestGfx950AttentionUnified3DMatchers, PairsTheLseOnKernelWithTheStatsGraph)
{
    GraphSpec stats;
    stats.stats = true;
    KernelSpec lse;
    lse.emitLse = 1;

    EXPECT_TRUE(matchesKernel(stats, lse));
    EXPECT_FALSE(matchesKernel(stats, KernelSpec{}));
    EXPECT_FALSE(matchesKernel(GraphSpec{}, lse));
    EXPECT_TRUE(matchesKernel(GraphSpec{}, KernelSpec{}));
}

/// A bias kernel serves only a graph with an attn_mask, and every other kernel only a graph
/// without one: the segment's bias kernarg slots are baked in.
TEST(TestGfx950AttentionUnified3DMatchers, PairsTheBiasKernelWithTheAttnMaskGraph)
{
    const GraphSpec bias = withBias(GraphSpec{});
    KernelSpec biasKernel;
    biasKernel.useAdditiveBias = 1;

    EXPECT_TRUE(matchesKernel(bias, biasKernel));
    EXPECT_FALSE(matchesKernel(bias, KernelSpec{}));
    EXPECT_FALSE(matchesKernel(GraphSpec{}, biasKernel));
}

/// A graph with an attn_mask and the stats output is served by the bias kernel whose reduce
/// also writes the LSE, and by no other.
TEST(TestGfx950AttentionUnified3DMatchers, PairsTheBiasLseKernelWithTheAttnMaskStatsGraph)
{
    GraphSpec both = withBias(GraphSpec{});
    both.stats = true;
    GraphSpec stats;
    stats.stats = true;
    const GraphSpec bias = withBias(GraphSpec{});

    KernelSpec biasLse;
    biasLse.useAdditiveBias = 1;
    biasLse.emitLse = 1;
    KernelSpec biasOnly;
    biasOnly.useAdditiveBias = 1;
    KernelSpec lseOnly;
    lseOnly.emitLse = 1;

    EXPECT_TRUE(matchesKernel(both, biasLse));
    EXPECT_FALSE(matchesKernel(both, biasOnly));
    EXPECT_FALSE(matchesKernel(both, lseOnly));
    EXPECT_FALSE(matchesKernel(both, KernelSpec{}));
    EXPECT_FALSE(matchesKernel(stats, biasLse));
    EXPECT_FALSE(matchesKernel(bias, biasLse));
    EXPECT_FALSE(matchesKernel(GraphSpec{}, biasLse));
}

/// use_additive_bias reads as 0 when a record omits it; a value other than 0 or 1 is
/// malformed.
TEST(TestGfx950AttentionUnified3DMatchers, DeclinesARecordWithAnInvalidUseAdditiveBias)
{
    auto kernel = makeKernel(KernelSpec{});
    kernel.metadata.erase("use_additive_bias");
    EXPECT_TRUE(matchesKernel(Graph(GraphSpec{}), kernel));
    EXPECT_FALSE(matchesKernel(Graph(withBias(GraphSpec{})), kernel));

    KernelSpec two;
    two.useAdditiveBias = 2;
    EXPECT_FALSE(matchesKernel(withBias(GraphSpec{}), two));
}

TEST(TestGfx950AttentionUnified3DMatchers, ComputeDataTypeMustBeServedByFloatAccumulation)
{
    // The kernels accumulate and keep the softmax statistics in FLOAT, which meets an unset,
    // FLOAT, HALF or BFLOAT16 compute type; a wider or non-floating one asks for a computation
    // they do not perform.
    for(const auto computeType : {data_objects::DataType::UNSET,
                                  data_objects::DataType::FLOAT,
                                  data_objects::DataType::HALF,
                                  data_objects::DataType::BFLOAT16})
    {
        auto spec = GraphSpec{};
        spec.computeDataType = computeType;
        EXPECT_TRUE(matchGraph(spec).has_value()) << data_objects::EnumNameDataType(computeType);
    }
    for(const auto computeType : {data_objects::DataType::DOUBLE,
                                  data_objects::DataType::INT32,
                                  data_objects::DataType::FP8_E4M3})
    {
        auto spec = GraphSpec{};
        spec.computeDataType = computeType;
        EXPECT_FALSE(matchGraph(spec).has_value()) << data_objects::EnumNameDataType(computeType);
    }
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::testing

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
