// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/Uuid.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>

#include "tests/engines/kernel_ingestor_engine/packs/AttentionDenseTestArch.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/AttentionDenseTestGraphs.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/AttentionDropoutDumpTestSupport.hpp"

/**
 * @file TestAttentionDenseMatchers.cpp
 * @brief The graph and kernel match rules the gfx942 and gfx950 dense packs share, run
 *        on both arches.
 *
 * Both packs bind the same graphMatches/kernelMatches (AttentionDenseNative.cpp), so a
 * rule that holds on one must hold on the other. The per-arch suites
 * (TestGfx94xAttentionDenseMatchers.cpp) keep what turns on a field of their own
 * AttentionDenseArch: windows, softmax statistics, the launch grid, and the tiles.
 *
 * A decline must be attributable to the rule under test, never to an earlier and
 * unrelated refusal. Most cases get that from the cause the matcher logs. The rest
 * perturb a single field of the served base graph, with the unperturbed graph asserted
 * first as a control, which pins the decline just as tightly where the cause is shared
 * with a neighbouring rule or differs between the arches.
 *
 * The additive-bias cases at the end run on the arches that serve one, which is both
 * (biasServingArches()), so this file is the only home for them. A bias case added to a
 * per-arch suite would check on one arch a rule that governs both.
 *
 * Matcher-only: no device, no compile, no launch.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::testing
{
namespace
{

using namespace attention_dense_graphs;
using attention_dropout::DropoutForm;

/// The kernel's 32-bit offset limit: K/V bytes and Q/O elements must stay below it.
constexpr int64_t OFFSET_LIMIT = int64_t{1} << 31;

/// The graph every case here perturbs: the default at a 0.125 scale.
GraphSpec baseGraph()
{
    GraphSpec spec;
    spec.attnScaleValue = 0.125F;
    return spec;
}

/// A D128 bm256/bn64 BF16 causal record for @p spec, completed as @p arch's KMD defaults
/// complete it. gfx950 compares the baked head counts, so they are the graph's.
KernelDefinition makeKernel(const AttentionDenseTestArch& arch, const GraphSpec& spec)
{
    KernelDefinition kernel;
    kernel.kernelId
        = hipdnn_flatbuffers_sdk::utilities::parseUuid("00000000-0000-4000-8000-00000000d5a1");
    kernel.name = std::string(arch.kernelName);
    kernel.metadata = completedAttentionDenseMetadata(arch, spec.headSize, 256, 64);
    kernel.metadata[std::string("dtype")] = std::string("BF16");
    kernel.metadata[std::string("num_query_heads")] = spec.numQueryHeads;
    kernel.metadata[std::string("num_kv_heads")] = spec.numKvHeads;
    kernel.metadata[std::string("seqlen_q")] = spec.seqLenQ;
    kernel.metadata[std::string("seqlen_kv")] = spec.seqLenKv;
    kernel.metadata[std::string("batch")] = spec.batch;
    kernel.metadata[std::string("causal")] = int64_t{1};
    kernel.metadata[std::string("sliding_window")] = int64_t{0};
    kernel.metadata[std::string("ragged")] = int64_t{0};
    if(arch.completesGridOrder)
    {
        // gfx942's body knobs, at the bf16 D128 policy.
        kernel.metadata[std::string("lds_row_pad")] = int64_t{8};
        kernel.metadata[std::string("pv_priority")] = int64_t{0};
        kernel.metadata[std::string("emit_lse")] = int64_t{0};
        kernel.metadata[std::string("lds_num_buffers")] = int64_t{1};
        kernel.metadata[std::string("v_reg_prefetch")] = int64_t{0};
        kernel.metadata[std::string("causal_diag_split")] = int64_t{0};
        kernel.metadata[std::string("o_store_width")] = int64_t{4};
        kernel.metadata[std::string("pv_loop_order")] = std::string("d_major");
        kernel.metadata[std::string("use_cfvst")] = int64_t{1};
        kernel.metadata[std::string("use_exp2_fast")] = int64_t{0};
        kernel.metadata[std::string("lds_k_group_pad")] = int64_t{8};
    }
    return kernel;
}

class TestAttentionDenseMatch : public ::testing::TestWithParam<const AttentionDenseTestArch*>
{
protected:
    static const AttentionDenseTestArch& arch()
    {
        return *GetParam();
    }
};

} // namespace

/// Every negative below perturbs this graph, so it must be served end to end.
TEST_P(TestAttentionDenseMatch, ServesTheBaseGraphAndRecord)
{
    const auto spec = baseGraph();
    EXPECT_TRUE(matchesKernel(arch(), spec, makeKernel(arch(), spec)));
}

// =============================================================================
// The node's compute data type. The kernel accumulates in FLOAT, which meets FLOAT, HALF
// and BFLOAT16; UNSET leaves the choice to the provider.
// =============================================================================

TEST_P(TestAttentionDenseMatch, ServesTheComputeTypesItsFloatAccumulationMeets)
{
    for(const auto computeType : {data_objects::DataType::UNSET,
                                  data_objects::DataType::FLOAT,
                                  data_objects::DataType::HALF,
                                  data_objects::DataType::BFLOAT16})
    {
        auto spec = baseGraph();
        spec.computeType = computeType;
        EXPECT_TRUE(matchGraph(arch(), spec).has_value())
            << data_objects::EnumNameDataType(computeType);
    }
}

TEST_P(TestAttentionDenseMatch, DeclinesEveryOtherComputeDataType)
{
    for(const auto computeType : data_objects::EnumValuesDataType())
    {
        if(computeType == data_objects::DataType::UNSET
           || computeType == data_objects::DataType::FLOAT
           || computeType == data_objects::DataType::HALF
           || computeType == data_objects::DataType::BFLOAT16)
        {
            continue;
        }
        SCOPED_TRACE(data_objects::EnumNameDataType(computeType));
        auto spec = baseGraph();
        spec.computeType = computeType;
        const auto decline = loggedDecline(arch(), spec);
        EXPECT_EQ(decline.cause, "compute_data_type") << decline.detail;
        EXPECT_NE(decline.detail.find("accumulates in FLOAT"), std::string::npos) << decline.detail;
    }
}

// =============================================================================
// The softmax scale. Both arches serve [2^-64, 2^4], bounds included; the shared
// isSupportedScale (AttentionDenseNative.cpp) says why. Every other scale declines under
// 'scale' with the range in its reason.
// =============================================================================

TEST_P(TestAttentionDenseMatch, ServesOnlyTheSupportedScaleRange)
{
    for(const float scale : {0x1p-64F, 0x1p4F})
    {
        auto spec = baseGraph();
        spec.attnScaleValue = scale;
        EXPECT_TRUE(matchGraph(arch(), spec).has_value()) << "scale " << scale;
    }

    // The float just past each bound first, then zero, negatives, far-off scales, NaN and
    // the infinities.
    for(const float scale : {0x1.fffffep-65F,
                             0x1.000002p4F,
                             0.0F,
                             -0.0F,
                             -0.5F,
                             1e-30F,
                             0x1p-65F,
                             0x1p5F,
                             1e30F,
                             std::numeric_limits<float>::quiet_NaN(),
                             std::numeric_limits<float>::infinity(),
                             -std::numeric_limits<float>::infinity()})
    {
        SCOPED_TRACE(scale);
        auto spec = baseGraph();
        spec.attnScaleValue = scale;
        const auto decline = loggedDecline(arch(), spec);
        EXPECT_EQ(decline.cause, "scale") << decline.detail;
        EXPECT_NE(decline.detail.find("is outside the supported [2^-64, 2^4]"), std::string::npos)
            << decline.detail;
    }
}

// =============================================================================
// kv_segments. A split-KV build launches kv_segments times the grid plus a combine the
// dispatch does not make, so only a single segment is served. gfx942's KMD declares the
// field (default 1); gfx950's does not, so a record without it is a single-segment build.
// =============================================================================

TEST_P(TestAttentionDenseMatch, ServesOnlyASingleKvSegment)
{
    const auto spec = baseGraph();

    EXPECT_TRUE(matchesKernel(arch(), spec, makeKernel(arch(), spec))) << "kv_segments absent";

    auto single = makeKernel(arch(), spec);
    single.metadata[std::string("kv_segments")] = int64_t{1};
    EXPECT_TRUE(matchesKernel(arch(), spec, single)) << "kv_segments 1";

    for(const int64_t segments : {int64_t{2}, int64_t{4}, int64_t{0}, int64_t{-1}})
    {
        auto split = makeKernel(arch(), spec);
        split.metadata[std::string("kv_segments")] = segments;
        EXPECT_FALSE(matchesKernel(arch(), spec, split)) << "kv_segments " << segments;
    }

    auto mistyped = makeKernel(arch(), spec);
    mistyped.metadata[std::string("kv_segments")] = std::string("1");
    EXPECT_FALSE(matchesKernel(arch(), spec, mistyped)) << "kv_segments as a string";
}

// =============================================================================
// 32-bit addressing. K/V is bounded in bytes, Q/O in elements; O must have Q's dims, so
// the Q bound is the O bound. One head, so the sequence length carries the whole count.
//
// Beside the whole-tensor bound the stride predicate holds each slab to the kernel's own
// offsets: Q and O to fewer than 2^31 elements, K and V to a reach below 2^31 bytes that
// counts the two tiles of slack a load may run past the data. The graph match asks with the
// loosest tile (one row), so it declines the graphs no tile could serve; each candidate asks
// again with its own block_n.
// =============================================================================

TEST_P(TestAttentionDenseMatch, QueryElementBoundAdmitsTheLastGraphUnderIt)
{
    for(const int64_t headSize : {int64_t{64}, int64_t{128}})
    {
        SCOPED_TRACE("head_size " + std::to_string(headSize));
        auto spec = baseGraph();
        spec.batch = 1;
        spec.numQueryHeads = 1;
        spec.numKvHeads = 1;
        spec.headSize = headSize;

        spec.seqLenQ = OFFSET_LIMIT / headSize - 1;
        EXPECT_TRUE(matchGraph(arch(), spec).has_value()) << "2^31 - head_size elements";

        spec.seqLenQ = OFFSET_LIMIT / headSize;
        EXPECT_EQ(loggedDecline(arch(), spec).cause, "size_limit") << "exactly 2^31 elements";
    }
}

TEST_P(TestAttentionDenseMatch, KeyValueByteBoundAdmitsTheLastGraphUnderIt)
{
    // Two bytes an element, so the bound falls at half the Q/O sequence length: that pins
    // the bytes factor. A load may run two rows past the data even at the loosest tile, so
    // the last admitted length is two rows short of the whole-tensor bound: its reach is
    // exactly 2^31 bytes, and its last element starts at 2^31 - 2. One row longer, the whole
    // tensor is still under 2^31 bytes and the slab rule alone declines it.
    for(const int64_t headSize : {int64_t{64}, int64_t{128}})
    {
        SCOPED_TRACE("head_size " + std::to_string(headSize));
        auto spec = baseGraph();
        spec.batch = 1;
        spec.numQueryHeads = 1;
        spec.numKvHeads = 1;
        spec.headSize = headSize;

        spec.seqLenKv = OFFSET_LIMIT / (headSize * 2) - 2;
        EXPECT_TRUE(matchGraph(arch(), spec).has_value()) << "a reach of exactly 2^31 bytes";

        spec.seqLenKv = OFFSET_LIMIT / (headSize * 2) - 1;
        EXPECT_EQ(loggedDecline(arch(), spec).cause, "size_limit")
            << "one row past the reach, the whole tensor under 2^31 bytes";

        spec.seqLenKv = OFFSET_LIMIT / (headSize * 2);
        EXPECT_EQ(loggedDecline(arch(), spec).cause, "size_limit") << "exactly 2^31 bytes";
    }
}

TEST_P(TestAttentionDenseMatch, ACandidateServesTheLargestTiledGraphUnderEachBound)
{
    // The bounds, not the bm256/bn64 tile, are what decide at these sizes: the largest
    // tile-aligned Q and K/V under them are served end to end.
    auto query = baseGraph();
    query.batch = 1;
    query.numQueryHeads = 1;
    query.numKvHeads = 1;
    query.seqLenQ = OFFSET_LIMIT / HEAD_SIZE - 256;
    EXPECT_TRUE(matchesKernel(arch(), query, makeKernel(arch(), query)));

    // K/V: the bm256/bn64 candidate reaches two tiles of 64 rows past the data, so the
    // largest tile-aligned length is 128 rows under the whole-tensor bound.
    GraphSpec keyValue = query;
    keyValue.seqLenQ = SEQ;
    keyValue.seqLenKv = OFFSET_LIMIT / (HEAD_SIZE * 2) - 128;
    EXPECT_TRUE(matchesKernel(arch(), keyValue, makeKernel(arch(), keyValue)));
}

namespace
{

/// makeKernel's record with its block_n moved to @p blockN (block_m stays 256).
KernelDefinition
    makeKernelWithTile(const AttentionDenseTestArch& arch, const GraphSpec& spec, int64_t blockN)
{
    auto kernel = makeKernel(arch, spec);
    kernel.metadata[std::string("block_n")] = blockN;
    return kernel;
}

} // namespace

TEST_P(TestAttentionDenseMatch, TheKeyValueSlackFollowsTheCandidatesOwnTile)
{
    // The graph match cannot know the tile, so it asks with one-row tiles; each candidate asks
    // again with its own block_n, whose reach is the padded length plus two of its tiles.
    auto spec = baseGraph();
    spec.batch = 1;
    spec.numQueryHeads = 1;
    spec.numKvHeads = 1;
    spec.seqLenQ = SEQ;

    // 2^23 - 128 rows: a multiple of every tile below. The reach is 2^31 bytes at a tile of
    // 64, which fits; the 128-row tile reaches 128 rows further and does not.
    spec.seqLenKv = OFFSET_LIMIT / (HEAD_SIZE * 2) - 128;
    ASSERT_TRUE(matchGraph(arch(), spec).has_value());
    EXPECT_TRUE(matchesKernel(arch(), spec, makeKernelWithTile(arch(), spec, 32)));
    EXPECT_TRUE(matchesKernel(arch(), spec, makeKernelWithTile(arch(), spec, 64)));
    EXPECT_FALSE(matchesKernel(arch(), spec, makeKernelWithTile(arch(), spec, 128)));

    // 2^23 - 64 rows: the graph is served (a one-row tile reaches two rows), the 32-row tile
    // fits, and the 64-row tile reaches 64 rows past the limit.
    spec.seqLenKv = OFFSET_LIMIT / (HEAD_SIZE * 2) - 64;
    ASSERT_TRUE(matchGraph(arch(), spec).has_value());
    EXPECT_TRUE(matchesKernel(arch(), spec, makeKernelWithTile(arch(), spec, 32)));
    EXPECT_FALSE(matchesKernel(arch(), spec, makeKernelWithTile(arch(), spec, 64)));
}

// Products past int64_t. An unchecked product would wrap to INT64_MIN, under any bound,
// so each graph is declined only because checkedProduct reports the overflow. Each
// operand's own strides fit, so the layout check passes first.

TEST_P(TestAttentionDenseMatch, DeclinesAKeyValueByteCountPastInt64)
{
    // B 2^24, Skv 2^32, D64: K/V is 2^63 bytes; Q is 2^30 elements.
    auto spec = baseGraph();
    spec.batch = int64_t{1} << 24;
    spec.numQueryHeads = 1;
    spec.numKvHeads = 1;
    spec.seqLenQ = 1;
    spec.seqLenKv = int64_t{1} << 32;
    spec.headSize = 64;
    EXPECT_EQ(loggedDecline(arch(), spec).cause, "size_limit");
}

TEST_P(TestAttentionDenseMatch, DeclinesAQueryElementCountPastInt64)
{
    // B 2^23, Sq 2^34, D64: Q is 2^63 elements; K/V is 2^30 bytes.
    auto spec = baseGraph();
    spec.batch = int64_t{1} << 23;
    spec.numQueryHeads = 1;
    spec.numKvHeads = 1;
    spec.seqLenQ = int64_t{1} << 34;
    spec.seqLenKv = 1;
    spec.headSize = 64;
    EXPECT_EQ(loggedDecline(arch(), spec).cause, "size_limit");
}

// =============================================================================
// Per-operand rules. The kernel takes one shape and no strides, so each operand must
// agree with the others and be dense BSHD; one bad operand declines the graph.
// =============================================================================

TEST_P(TestAttentionDenseMatch, DeclinesEachOperandThatDisagreesWithTheShape)
{
    // Each row moves one axis of one operand, whose strides stay dense for its own dims, so
    // only the cross-operand clause can decline it. Q's batch is the problem's, so in the
    // "Q batch" row V, compared first, is the operand that disagrees: agreement is judged
    // against Q, not against a majority of the operands.
    struct Case
    {
        const char* name;
        int64_t uid;
        const char* role;
        std::vector<int64_t> dims;
    };
    const std::vector<Case> cases{
        {"V batch", V_UID, "V", {3, HEADS, SEQ, HEAD_SIZE}},
        {"V heads", V_UID, "V", {BATCH, 2, SEQ, HEAD_SIZE}},
        {"V more heads", V_UID, "V", {BATCH, HEADS * 2, SEQ, HEAD_SIZE}},
        {"V sequence", V_UID, "V", {BATCH, HEADS, 128, HEAD_SIZE}},
        {"V head size", V_UID, "V", {BATCH, HEADS, SEQ, 64}},
        {"K batch", K_UID, "K", {3, HEADS, SEQ, HEAD_SIZE}},
        {"K head size", K_UID, "K", {BATCH, HEADS, SEQ, 64}},
        {"O batch", O_UID, "O", {3, HEADS, SEQ, HEAD_SIZE}},
        {"O heads", O_UID, "O", {BATCH, 2, SEQ, HEAD_SIZE}},
        {"O more heads", O_UID, "O", {BATCH, HEADS * 2, SEQ, HEAD_SIZE}},
        {"O sequence", O_UID, "O", {BATCH, HEADS, 128, HEAD_SIZE}},
        {"O longer sequence", O_UID, "O", {BATCH, HEADS, SEQ * 2, HEAD_SIZE}},
        {"O head size", O_UID, "O", {BATCH, HEADS, SEQ, 64}},
        {"Q batch", Q_UID, "V", {3, HEADS, SEQ, HEAD_SIZE}},
    };
    for(const auto& testCase : cases)
    {
        SCOPED_TRACE(testCase.name);
        auto spec = baseGraph();
        spec.operand(testCase.uid).dims = testCase.dims;
        const auto decline = loggedDecline(arch(), spec);
        EXPECT_EQ(decline.cause, "shape") << decline.detail;
        // The line names the operand that broke the rule first.
        EXPECT_EQ(decline.detail.rfind(std::string(": ") + testCase.role + " (uid ", 0), 0U)
            << decline.detail;
    }
}

TEST_P(TestAttentionDenseMatch, DeclinesKeyHeadsThatDoNotDivideTheQueryHeads)
{
    // Integer division would drop the remainder heads silently.
    for(const auto& [queryHeads, kvHeads] :
        {std::pair<int64_t, int64_t>{HEADS, 3}, std::pair<int64_t, int64_t>{6, 4}})
    {
        SCOPED_TRACE(std::to_string(queryHeads) + "/" + std::to_string(kvHeads));
        auto spec = baseGraph();
        spec.numQueryHeads = queryHeads;
        spec.numKvHeads = kvHeads;
        EXPECT_EQ(loggedDecline(arch(), spec).cause, "gqa");
    }
}

// =============================================================================
// Launch-time layout rules. Each operand's strides, alignment and slab go through the stride
// predicate on both arches, whether or not the arch's kernels read them; a graph it declines
// is declined for the predicate's own reason, before any arch's packed-only rule. One operand
// at a time, beside operands that pass, so only its clause stands between the graph and the
// launch.
// =============================================================================

namespace
{

/// The cause the graph match logs for @p spec.
std::string declineCause(const AttentionDenseTestArch& arch, const GraphSpec& spec)
{
    return loggedDecline(arch, spec).cause;
}

/// A graph whose operands are not packed BSHD but are an admissible layout: served, by the
/// grid body of either arch, which reads the strides.
void expectServed(const AttentionDenseTestArch& arch, const GraphSpec& spec)
{
    EXPECT_TRUE(matchGraph(arch, spec).has_value());
    EXPECT_TRUE(matchesKernel(arch, spec, makeKernel(arch, spec)));
}

} // namespace

TEST_P(TestAttentionDenseMatch, DeclinesAZeroOrNegativeStrideOnAnAxisThatSteps)
{
    // The default graph has extents above 1 everywhere, so every axis steps.
    for(const int64_t uid : {Q_UID, K_UID, V_UID, O_UID})
    {
        for(size_t axis = 0; axis < 3; ++axis)
        {
            for(const int64_t value : {int64_t{0}, int64_t{-8}, int64_t{-1024}})
            {
                SCOPED_TRACE("uid " + std::to_string(uid) + " axis " + std::to_string(axis)
                             + " stride " + std::to_string(value));
                auto spec = baseGraph();
                auto strides = spec.stridesOf(uid);
                strides[axis] = value;
                spec.operand(uid).strides = strides;
                EXPECT_EQ(declineCause(arch(), spec), "stride_alignment");
            }
        }
    }
}

TEST_P(TestAttentionDenseMatch, DeclinesAFourElementPadAndAnyStrideOffTheEightElementGrid)
{
    // The hipDNN alignment default is 16 bytes: a stride off the 8-element grid is declined
    // whatever the kernel could tolerate.
    for(const int64_t uid : {Q_UID, K_UID, V_UID, O_UID})
    {
        for(size_t axis = 0; axis < 3; ++axis)
        {
            for(const int64_t pad : {int64_t{4}, int64_t{1}, int64_t{2}})
            {
                SCOPED_TRACE("uid " + std::to_string(uid) + " axis " + std::to_string(axis)
                             + " pad " + std::to_string(pad));
                auto spec = baseGraph();
                auto strides = spec.stridesOf(uid);
                strides[axis] += pad;
                spec.operand(uid).strides = strides;
                EXPECT_EQ(declineCause(arch(), spec), "stride_alignment");
            }
        }
    }
}

TEST_P(TestAttentionDenseMatch, DeclinesATokenStrideBelowTheHeadSize)
{
    for(const int64_t uid : {Q_UID, K_UID, V_UID, O_UID})
    {
        SCOPED_TRACE("uid " + std::to_string(uid));
        auto spec = baseGraph();
        auto strides = spec.stridesOf(uid);
        strides[2] = HEAD_SIZE - 8;
        spec.operand(uid).strides = strides;
        EXPECT_EQ(declineCause(arch(), spec), "stride_alignment");
    }
}

TEST_P(TestAttentionDenseMatch, DeclinesAHeadDimStrideOtherThanOne)
{
    for(const int64_t uid : {Q_UID, K_UID, V_UID, O_UID})
    {
        SCOPED_TRACE("uid " + std::to_string(uid));
        auto spec = baseGraph();
        auto strides = spec.stridesOf(uid);
        strides[3] = 2;
        spec.operand(uid).strides = strides;
        EXPECT_EQ(declineCause(arch(), spec), "head_dim_stride");
    }
}

TEST_P(TestAttentionDenseMatch, DeclinesAnOperandThatOverlapsItself)
{
    // Strides that are positive and on the grid but fold two index tuples onto one element:
    // a head stride below the head size, and a token stride below the heads it spans.
    for(const int64_t uid : {Q_UID, K_UID, V_UID, O_UID})
    {
        SCOPED_TRACE("uid " + std::to_string(uid));
        auto heads = baseGraph();
        auto strides = heads.stridesOf(uid);
        strides[1] = HEAD_SIZE / 2;
        heads.operand(uid).strides = strides;
        EXPECT_EQ(declineCause(arch(), heads), "overlap");

        auto tokens = baseGraph();
        strides = tokens.stridesOf(uid);
        strides[2] = HEAD_SIZE;
        tokens.operand(uid).strides = strides;
        EXPECT_EQ(declineCause(arch(), tokens), "overlap") << "token rows over the head rows";
    }
}

TEST_P(TestAttentionDenseMatch, DeclinesABaseThatIsNotSixteenByteAligned)
{
    // The match's own alignment clause (the operand totals, before any layout is judged) holds
    // every base to the 16 bytes the kernels declare on their pointer parameters, so it is the
    // cause here; the predicate's `pointer_alignment` is the same rule's second line, reached
    // where no match ran (prepare, a saved plan).
    for(const int64_t uid : {Q_UID, K_UID, V_UID, O_UID})
    {
        for(const int64_t alignment : {int64_t{1}, int64_t{2}, int64_t{4}, int64_t{8}})
        {
            SCOPED_TRACE("uid " + std::to_string(uid) + " alignment " + std::to_string(alignment));
            auto spec = baseGraph();
            spec.operand(uid).alignment = alignment;
            EXPECT_EQ(declineCause(arch(), spec), "alignment");
        }
    }

    // A coarser declared alignment is fine.
    auto coarse = baseGraph();
    for(const int64_t uid : {Q_UID, K_UID, V_UID, O_UID})
    {
        coarse.operand(uid).alignment = 256;
    }
    EXPECT_TRUE(matchGraph(arch(), coarse).has_value());
}

TEST_P(TestAttentionDenseMatch, DeclinesAStridedGraphThatAlsoUnderDeclaresAlignment)
{
    // A head-major Q (a layout the grid bodies read through their strides) is served when its
    // base declares 16 bytes or more and declined with the alignment cause, not served and not
    // declined for its layout, when it declares less. The same holds for a padded-row graph.
    for(const int64_t uid : {Q_UID, K_UID, V_UID, O_UID})
    {
        for(const SdpaLayout layout : {SdpaLayout::BHSD, SdpaLayout::PADDED_BSHD})
        {
            SCOPED_TRACE("uid " + std::to_string(uid) + " layout "
                         + std::to_string(static_cast<int>(layout)));
            auto strided = baseGraph();
            strided.operand(uid).layout = layout;
            strided.operand(uid).alignment = 16;
            expectServed(arch(), strided);

            for(const int64_t alignment : {int64_t{8}, int64_t{24}})
            {
                SCOPED_TRACE("alignment " + std::to_string(alignment));
                strided.operand(uid).alignment = alignment;
                const auto decline = loggedDecline(arch(), strided);
                EXPECT_EQ(decline.cause, "alignment") << decline.detail;
            }
        }
    }
}

TEST_P(TestAttentionDenseMatch, AnAxisOfExtentOneIsExemptWhateverItsStride)
{
    // One batch, one KV head: the batch stride of every operand and K's and V's head stride
    // multiply an index that is always 0, so a stride of 0, a negative one or one off the
    // grid is no defect there. Both arches serve it (the canonical strides are the packed
    // ones).
    auto spec = baseGraph();
    spec.batch = 1;
    spec.numKvHeads = 1;
    const std::map<int64_t, int64_t> batchStride{
        {Q_UID, 0}, {K_UID, -7}, {V_UID, 12345}, {O_UID, 12345}};
    for(const int64_t uid : {Q_UID, K_UID, V_UID, O_UID})
    {
        auto strides = spec.stridesOf(uid);
        strides[0] = batchStride.at(uid);
        if(uid == K_UID || uid == V_UID)
        {
            strides[1] = 3;
        }
        spec.operand(uid).strides = strides;
    }
    EXPECT_TRUE(matchGraph(arch(), spec).has_value());
}

TEST_P(TestAttentionDenseMatch, DeclinesAStrideOf2p31OrMoreOnEveryAxis)
{
    // The kernel takes each stride as an i32 argument: 2^31 would wrap to negative.
    for(const int64_t uid : {Q_UID, K_UID, V_UID, O_UID})
    {
        for(size_t axis = 0; axis < 3; ++axis)
        {
            SCOPED_TRACE("uid " + std::to_string(uid) + " axis " + std::to_string(axis));
            auto spec = baseGraph();
            auto strides = spec.stridesOf(uid);
            strides[axis] = OFFSET_LIMIT;
            spec.operand(uid).strides = strides;
            EXPECT_EQ(declineCause(arch(), spec), "size_limit");
        }
    }
}

TEST_P(TestAttentionDenseMatch, ANonPackedLayoutIsServed)
{
    // One operand at a time, beside operands that pass their own clauses. Each layout is an
    // admissible one (aligned, positive, non-overlapping strides): the grid body of both arches
    // reads the strides and serves it.
    for(const int64_t uid : {Q_UID, K_UID, V_UID, O_UID})
    {
        SCOPED_TRACE("uid " + std::to_string(uid));
        auto bhsd = baseGraph();
        bhsd.operand(uid).layout = SdpaLayout::BHSD;
        expectServed(arch(), bhsd);

        // One padded batch: dense in every other axis.
        auto paddedBatch = baseGraph();
        auto strides = paddedBatch.stridesOf(uid);
        strides[0] += 8;
        paddedBatch.operand(uid).strides = strides;
        expectServed(arch(), paddedBatch);

        // Rows padded by 8 elements, the layout a row-aligned allocator gives.
        auto paddedRows = baseGraph();
        paddedRows.operand(uid).layout = SdpaLayout::PADDED_BSHD;
        expectServed(arch(), paddedRows);
    }
}

TEST_P(TestAttentionDenseMatch, PackedQkvAndGroupedQueryLayoutsAreServed)
{
    // Q, K and V cut out of one [B, S, 3, H, D] buffer: every token stride is 3 * H * D and
    // every batch stride S times that, the head stride D. O is its own packed tensor.
    auto qkv = baseGraph();
    for(const int64_t uid : {Q_UID, K_UID, V_UID})
    {
        qkv.operand(uid).strides = std::vector<int64_t>{
            SEQ * 3 * HEADS * HEAD_SIZE, HEAD_SIZE, 3 * HEADS * HEAD_SIZE, 1};
    }
    expectServed(arch(), qkv);

    // Eight query heads over two KV heads, every operand head-major.
    auto grouped = baseGraph();
    grouped.numQueryHeads = 8;
    grouped.numKvHeads = 2;
    grouped.setEveryLayout(SdpaLayout::BHSD);
    expectServed(arch(), grouped);
}

TEST_P(TestAttentionDenseMatch, DeclinesEachOperandOfAnotherRankOrAZeroExtent)
{
    for(const int64_t uid : {Q_UID, K_UID, V_UID, O_UID})
    {
        SCOPED_TRACE("uid " + std::to_string(uid));
        auto rank3 = baseGraph();
        const auto dims = rank3.dimsOf(uid);
        rank3.operand(uid).dims = std::vector<int64_t>{dims[0], dims[2], dims[1] * dims[3]};
        EXPECT_EQ(loggedDecline(arch(), rank3).cause, "operand");

        for(size_t axis = 0; axis < 4; ++axis)
        {
            auto empty = baseGraph();
            auto zeroed = dims;
            zeroed[axis] = 0;
            empty.operand(uid).dims = zeroed;
            EXPECT_EQ(loggedDecline(arch(), empty).cause, "operand") << "axis " << axis;
        }
    }
}

TEST_P(TestAttentionDenseMatch, DeclinesEachOperandDeclaringTooLittleAlignment)
{
    // Both arches declare q/k/v/o `align 16`, so both hold every operand to 16. A graph that
    // declares no alignment already gets 16 from the schema, so only an explicit
    // under-declaration is turned away. 24 is turned away too: it clears 16 but is not a
    // multiple of it, so only every other such pointer would land right.
    for(const int64_t uid : {Q_UID, K_UID, V_UID, O_UID})
    {
        SCOPED_TRACE("uid " + std::to_string(uid));
        for(const int64_t bytes : {1, 2, 4, 8, 24})
        {
            auto spec = baseGraph();
            spec.alignmentUid = uid;
            spec.alignmentBytes = bytes;
            const auto decline = loggedDecline(arch(), spec);
            EXPECT_EQ(decline.cause, "alignment") << bytes << ": " << decline.detail;
        }

        for(const int64_t bytes : {16, 32, 256})
        {
            auto spec = baseGraph();
            spec.alignmentUid = uid;
            spec.alignmentBytes = bytes;
            EXPECT_TRUE(matchGraph(arch(), spec).has_value()) << bytes;
        }
    }
}

TEST_P(TestAttentionDenseMatch, DeclinesMixedOperandDataTypes)
{
    for(const int64_t uid : {Q_UID, K_UID, V_UID, O_UID})
    {
        SCOPED_TRACE("uid " + std::to_string(uid));
        auto spec = baseGraph();
        spec.operand(uid).dataType = data_objects::DataType::HALF;
        EXPECT_EQ(loggedDecline(arch(), spec).cause, "data_type");
    }

    // The epilogue writes the inputs' element width, so a wider O is the wrong format too.
    auto fp32Output = baseGraph();
    fp32Output.operand(O_UID).dataType = data_objects::DataType::FLOAT;
    EXPECT_EQ(loggedDecline(arch(), fp32Output).cause, "data_type");

    // One type throughout, but not one the kernel is built for.
    auto fp32 = baseGraph();
    fp32.dataType = data_objects::DataType::FLOAT;
    EXPECT_EQ(loggedDecline(arch(), fp32).cause, "data_type");

    auto fp16 = baseGraph();
    fp16.dataType = data_objects::DataType::HALF;
    EXPECT_TRUE(matchGraph(arch(), fp16).has_value());
}

// =============================================================================
// Dropout. The admission rules are TestAttentionDropout.cpp's; here, that each form the
// packs launch is served, and that a candidate pairs only with a graph of its own form,
// since the form decides the kernel's arguments.
// =============================================================================

namespace
{

/// The bound DropoutForm: 0 none, 1 Philox, 2 explicit mask.
std::optional<int64_t> boundDropoutForm(const AttentionDenseTestArch& arch, const GraphSpec& spec)
{
    const auto bound = matchGraph(arch, spec);
    if(!bound.has_value())
    {
        return std::nullopt;
    }
    return hipdnn_plugin_sdk::ingestor::tryGetBoundInt(
        *bound, std::string(arch.tokenPrefix) + ".dropout.form");
}

} // namespace

TEST_P(TestAttentionDenseMatch, ServesEachDropoutFormWithACandidateOfThatForm)
{
    const std::vector<std::pair<const char*, GraphSpec>> graphs{
        {"philox, device seed and offset", withPhiloxDropout(baseGraph())},
        {"philox, seed and offset by value", withPhiloxDropout(baseGraph(), /*byValue=*/true)},
        {"explicit mask", withMaskDropout(baseGraph())}};
    for(const auto& [what, spec] : graphs)
    {
        SCOPED_TRACE(what);
        const auto form = spec.dropoutMaskUid.has_value() ? DropoutForm::MASK : DropoutForm::PHILOX;
        EXPECT_EQ(boundDropoutForm(arch(), spec), static_cast<int64_t>(form));
        EXPECT_TRUE(matchesKernel(arch(), spec, withDropoutForm(makeKernel(arch(), spec), form)));
    }
    EXPECT_EQ(boundDropoutForm(arch(), baseGraph()), int64_t{0});
}

TEST_P(TestAttentionDenseMatch, DeclinesAnOverrideShapeGraph)
{
    auto spec = withPhiloxDropout(baseGraph(), /*byValue=*/true);
    ASSERT_TRUE(matchGraph(arch(), spec).has_value());
    spec.overrideShape = true;
    EXPECT_EQ(loggedDecline(arch(), spec).cause, "override_shape");
}

/// The pairing rules are TestAttentionDropout.cpp's; this checks the matcher applies them.
TEST_P(TestAttentionDenseMatch, PairsACandidateOnlyWithAGraphOfItsDropoutForm)
{
    const auto kernel = makeKernel(arch(), baseGraph());
    EXPECT_FALSE(matchesKernel(
        arch(), withPhiloxDropout(baseGraph()), withDropoutForm(kernel, DropoutForm::MASK)));
}

/// Stats beside dropout is served exactly where stats is (gfx942); gfx950 declines the
/// stats output, not the dropout.
TEST_P(TestAttentionDenseMatch, ServesDropoutWithStatsWhereStatsIsServed)
{
    const auto spec = withStats(withPhiloxDropout(baseGraph()));
    if(arch().bindsStats)
    {
        EXPECT_EQ(boundDropoutForm(arch(), spec), static_cast<int64_t>(DropoutForm::PHILOX));
    }
    else
    {
        EXPECT_EQ(loggedDecline(arch(), spec).cause, "stats");
    }
}

/// The dump op writes the rng_dump after the attention launch (its rules are
/// TestAttentionDropoutDump.cpp's): the match binds it, and a candidate serves it only from a
/// shard that ships the dump op.
TEST_P(TestAttentionDenseMatch, BindsTheDropoutDumpAndNeedsTheDumpOpInTheShard)
{
    const std::string token = std::string(arch().tokenPrefix) + ".dropout.dump.uid";
    const auto philox = withPhiloxDropout(baseGraph());
    const auto dumping = withDropoutDump(philox);
    const auto bound = matchGraph(arch(), dumping);
    ASSERT_TRUE(bound.has_value());
    EXPECT_EQ(hipdnn_plugin_sdk::ingestor::tryGetBoundInt(*bound, token), DROPOUT_DUMP_UID);
    const auto plainBound = matchGraph(arch(), philox);
    ASSERT_TRUE(plainBound.has_value());
    EXPECT_EQ(hipdnn_plugin_sdk::ingestor::tryGetBoundInt(*plainBound, token),
              attention_dropout::NO_DROPOUT_DUMP);

    const auto kernel = withDropoutForm(makeKernel(arch(), dumping), DropoutForm::PHILOX);
    EXPECT_FALSE(matchesKernel(arch(), dumping, kernel));
    EXPECT_TRUE(matchesKernel(arch(), dumping, withDropoutDumpPack(kernel)));
}

namespace
{

/// A dropout request the kernels cannot serve, the cause graph match logs for it, and its
/// control: the same request without the defect, which must be served, so the case cannot
/// pass on an earlier, unrelated decline.
struct DropoutDecline
{
    const char* name;
    GraphSpec graph;
    std::string cause;
    GraphSpec control;
};

std::vector<DropoutDecline> dropoutDeclines()
{
    const auto base = baseGraph();
    auto maskWithProbability = withMaskDropout(base);
    maskWithProbability.dropoutProbability = 0.2F;
    auto probabilityAlone = base;
    probabilityAlone.dropoutProbability = 0.2F;
    const auto zeroProbability = withPhiloxDropout(base, false, 0.0F);
    return {
        {"DumpWithoutDropout", withDropoutDump(base), "dropout_dump", base},
        {"DumpOfAnExplicitMask",
         withDropoutDump(withMaskDropout(base)),
         "dropout",
         withDropoutDump(withPhiloxDropout(base))},
        {"DumpAtProbabilityZero",
         withDropoutDump(zeroProbability),
         "dropout",
         withDropoutDump(withPhiloxDropout(base))},
        {"MaskWithAProbability", maskWithProbability, "dropout", withMaskDropout(base)},
        {"ProbabilityWithoutSeedAndOffset", probabilityAlone, "dropout", withPhiloxDropout(base)},
        {"ProbabilityOne",
         withPhiloxDropout(base, false, 1.0F),
         "dropout",
         withPhiloxDropout(base)},
    };
}

} // namespace

TEST_P(TestAttentionDenseMatch, DeclinesEachDropoutTheKernelsCannotServeByItsCause)
{
    for(const auto& decline : dropoutDeclines())
    {
        SCOPED_TRACE(decline.name);
        ASSERT_TRUE(matchGraph(arch(), decline.control).has_value());
        EXPECT_EQ(loggedDecline(arch(), decline.graph).cause, decline.cause);
    }
}

// =============================================================================
// Features the packs decline. Each is one rule of the shared graph match, so a decline
// that regressed would regress on both arches. Every case reads the cause the matcher
// logged, so a graph declined for an earlier, unrelated reason cannot pass for the
// feature under test.
// =============================================================================

TEST_P(TestAttentionDenseMatch, DeclinesAttentionSinks)
{
    auto spec = baseGraph();
    spec.sinkTokenUid = EXTRA_UID;
    EXPECT_EQ(loggedDecline(arch(), spec).cause, "sinks");
}

TEST_P(TestAttentionDenseMatch, DeclinesBlockSparseMask)
{
    auto spec = baseGraph();
    spec.blockMaskUid = EXTRA_UID;
    EXPECT_EQ(loggedDecline(arch(), spec).cause, "block_mask");
}

TEST_P(TestAttentionDenseMatch, DeclinesFp8Descale)
{
    auto spec = baseGraph();
    spec.descaleQUid = EXTRA_UID;
    EXPECT_EQ(loggedDecline(arch(), spec).cause, "fp8");
}

TEST_P(TestAttentionDenseMatch, DeclinesAlibiMask)
{
    auto spec = baseGraph();
    spec.alibiMask = true;
    EXPECT_EQ(loggedDecline(arch(), spec).cause, "alibi_mask");
}

TEST_P(TestAttentionDenseMatch, DeclinesPaddingMask)
{
    auto spec = baseGraph();
    spec.paddingMask = true;
    EXPECT_EQ(loggedDecline(arch(), spec).cause, "padding_mask");
}

TEST_P(TestAttentionDenseMatch, DeclinesNonAutoImplementationHint)
{
    auto spec = baseGraph();
    spec.implementation = data_objects::AttentionImplementation::COMPOSITE;
    EXPECT_EQ(loggedDecline(arch(), spec).cause, "implementation");
}

TEST_P(TestAttentionDenseMatch, DeclinesPagedKv)
{
    auto spec = baseGraph();
    spec.pageTableKUid = EXTRA_UID;
    EXPECT_EQ(loggedDecline(arch(), spec).cause, "paged_kv");
}

/// The kernel takes the softmax scale as a host value, so a device-resident scale tensor
/// has nowhere to be read from.
TEST_P(TestAttentionDenseMatch, DeclinesDeviceResidentScaleTensor)
{
    auto spec = baseGraph();
    spec.scaleTensorUid = EXTRA_UID;
    EXPECT_EQ(loggedDecline(arch(), spec).cause, "scale_tensor");
}

TEST_P(TestAttentionDenseMatch, DeclinesVarlen)
{
    auto spec = baseGraph();
    spec.seqLenQUid = EXTRA_UID;
    EXPECT_EQ(loggedDecline(arch(), spec).cause, "varlen");
}

/// Cumulative lengths on each side alone. padding_mask stays false in the base graph, so
/// only the varlen rule can reject these.
TEST_P(TestAttentionDenseMatch, DeclinesCuSeqLenOnEachSide)
{
    ASSERT_TRUE(matchGraph(arch(), baseGraph()).has_value()) << "control: the base graph serves";

    auto q = baseGraph();
    q.cuSeqLenQUid = EXTRA_UID;
    EXPECT_EQ(loggedDecline(arch(), q).cause, "varlen");

    auto kv = baseGraph();
    kv.cuSeqLenKvUid = EXTRA_UID;
    EXPECT_EQ(loggedDecline(arch(), kv).cause, "varlen");
}

/// Both arches serve a bias, so an attn_mask uid naming no tensor of the graph is declined
/// by the bias reader for the dangling uid, not as an unserved feature.
TEST_P(TestAttentionDenseMatch, DeclinesAnAttnMaskUidNamingNoTensor)
{
    auto spec = baseGraph();
    spec.attnMaskUid = EXTRA_UID;
    const auto decline = loggedDecline(arch(), spec);
    EXPECT_EQ(decline.cause, "attn_mask") << decline.detail;
    EXPECT_NE(decline.detail.find("uid 99"), std::string::npos) << decline.detail;
}

/// An fp32-operand MMA is a computation this kernel never performs.
TEST_P(TestAttentionDenseMatch, DeclinesMmaCoreModeFloat)
{
    for(const auto dataType : {data_objects::DataType::BFLOAT16, data_objects::DataType::HALF})
    {
        SCOPED_TRACE(std::string("graph ") + data_objects::EnumNameDataType(dataType));
        auto spec = baseGraph();
        spec.dataType = dataType;
        spec.mmaCoreMode = data_objects::DataType::FLOAT;
        EXPECT_EQ(loggedDecline(arch(), spec).cause, "mma_core_mode");
    }
}

TEST_P(TestAttentionDenseMatch, DeclinesEveryFp8MmaCoreMode)
{
    for(const auto mode : {data_objects::DataType::FP8_E4M3,
                           data_objects::DataType::FP8_E5M2,
                           data_objects::DataType::FP8_E8M0,
                           data_objects::DataType::FP8_E4M3_FNUZ,
                           data_objects::DataType::FP8_E5M2_FNUZ})
    {
        SCOPED_TRACE(data_objects::EnumNameDataType(mode));
        auto spec = baseGraph();
        spec.mmaCoreMode = mode;
        EXPECT_EQ(loggedDecline(arch(), spec).cause, "mma_core_mode");
    }
}

/// mma_core_mode is the MMA operand precision, and this kernel's operands are the graph's
/// fp16/bf16 inputs. HALF is also what the cuDNN-compat shim sets whenever the caller
/// leaves the field unset, so declining it would decline every shim graph. Each graph is
/// matched against the kernel built for its own dtype.
TEST_P(TestAttentionDenseMatch, AcceptsTheSixteenBitMmaCoreModes)
{
    for(const auto dataType : {data_objects::DataType::BFLOAT16, data_objects::DataType::HALF})
    {
        for(const auto mode : {data_objects::DataType::UNSET,
                               data_objects::DataType::HALF,
                               data_objects::DataType::BFLOAT16})
        {
            SCOPED_TRACE(std::string("graph ") + data_objects::EnumNameDataType(dataType)
                         + ", mma_core_mode " + data_objects::EnumNameDataType(mode));
            auto spec = baseGraph();
            spec.dataType = dataType;
            spec.mmaCoreMode = mode;
            auto kernel = makeKernel(arch(), spec);
            kernel.metadata[std::string("dtype")] = dataType == data_objects::DataType::HALF
                                                        ? std::string("FP16")
                                                        : std::string("BF16");
            EXPECT_TRUE(matchesKernel(arch(), spec, kernel));
        }
    }
}

/// The cases above decline each feature through one spelling. Every other uid that
/// requests the same feature is set here on its own, so dropping any one of them from its
/// decline is seen.
TEST_P(TestAttentionDenseMatch, DeclinesEveryOtherSpellingOfEachDeclinedFeature)
{
    using UidField = std::optional<int64_t> GraphSpec::*;
    const std::vector<std::pair<const char*, UidField>> spellings{
        {"seq_len_kv", &GraphSpec::seqLenKvUid},
        {"cu_seq_len_q", &GraphSpec::cuSeqLenQUid},
        {"cu_seq_len_kv", &GraphSpec::cuSeqLenKvUid},
        {"seed", &GraphSpec::seedUid},
        {"offset", &GraphSpec::offsetUid},
        {"dropout_mask", &GraphSpec::dropoutMaskUid},
        {"dropout_scale", &GraphSpec::dropoutScaleUid},
        {"page_table_v", &GraphSpec::pageTableVUid},
        {"descale_k", &GraphSpec::descaleKUid},
        {"descale_v", &GraphSpec::descaleVUid},
        {"descale_s", &GraphSpec::descaleSUid},
        {"scale_s", &GraphSpec::scaleSUid},
        {"scale_o", &GraphSpec::scaleOUid},
        {"amax_s", &GraphSpec::amaxSUid},
        {"amax_o", &GraphSpec::amaxOUid},
        {"max", &GraphSpec::maxUid},
        {"sum_exp", &GraphSpec::sumExpUid},
        {"rng_dump", &GraphSpec::rngDumpUid},
    };
    for(const auto& [name, field] : spellings)
    {
        SCOPED_TRACE(name);
        auto spec = baseGraph();
        spec.*field = EXTRA_UID;
        EXPECT_FALSE(loggedDecline(arch(), spec).cause.empty());
    }

    // Paged KV's scalar spelling.
    auto maxSeqLenKv = baseGraph();
    maxSeqLenKv.maxSeqLenKv = static_cast<int32_t>(SEQ);
    EXPECT_EQ(loggedDecline(arch(), maxSeqLenKv).cause, "paged_kv");
}

// =============================================================================
// The graph shape: one SDPA-forward node over four dense rank-4 BSHD operands
// =============================================================================

TEST_P(TestAttentionDenseMatch, DeclinesMultiNodeGraph)
{
    auto spec = baseGraph();
    spec.twoNodes = true;
    EXPECT_EQ(loggedDecline(arch(), spec).cause, "node");
}

/// One node, but not an SDPA one. DeclinesMultiNodeGraph covers the node count, this
/// covers the node's type, without which its attributes would be read as SDPA's. A graph
/// with no SDPA-forward node is not this engine's to refuse, so no decline is logged for
/// it (see LogsNoDeclineForAGraphWithNoSdpaForwardNode) and only the refusal is asserted.
TEST_P(TestAttentionDenseMatch, DeclinesANonSdpaNode)
{
    auto spec = baseGraph();
    spec.pointwiseOnly = true;
    EXPECT_FALSE(matchGraph(arch(), spec).has_value());
}

/// Token-major like BSHD but head fastest-varying: same row and batch pitch, with the head
/// and element strides exchanged. The body reads the batch, head and token strides from
/// its arguments, but not the head_dim one, which it still requires to be unit.
TEST_P(TestAttentionDenseMatch, DeclinesBsdhLayout)
{
    auto spec = baseGraph();
    spec.operand(Q_UID).layout = SdpaLayout::BSDH;
    EXPECT_EQ(loggedDecline(arch(), spec).cause, "head_dim_stride");
}

/// A single-head tensor is byte-identically BSHD and BHSD, so a strict compare would
/// decline a graph the kernel serves perfectly and empty the whole catalog.
TEST_P(TestAttentionDenseMatch, AcceptsSingleHeadUnderEitherStrideSpelling)
{
    auto bshd = baseGraph();
    bshd.numQueryHeads = 1;
    bshd.numKvHeads = 1;
    EXPECT_TRUE(matchGraph(arch(), bshd).has_value());

    auto bhsd = bshd;
    bhsd.setEveryLayout(SdpaLayout::BHSD);
    EXPECT_TRUE(matchGraph(arch(), bhsd).has_value());
}

TEST_P(TestAttentionDenseMatch, DeclinesGraphWithNoStrides)
{
    auto spec = baseGraph();
    spec.omitStrides = true;
    EXPECT_EQ(loggedDecline(arch(), spec).cause, "operand");
}

/// dims is optional in the schema, so a verified graph can carry an operand without one.
/// Every extent the matcher reads comes from it.
TEST_P(TestAttentionDenseMatch, DeclinesAnOperandWithNoDims)
{
    for(const int64_t uid : {Q_UID, K_UID, V_UID, O_UID})
    {
        SCOPED_TRACE("uid " + std::to_string(uid));
        auto spec = baseGraph();
        spec.omitDimsUid = uid;
        EXPECT_EQ(loggedDecline(arch(), spec).cause, "operand");
    }
}

/// The node names a uid the graph holds no tensor for: there is nothing to read a shape
/// from, and nothing for that operand's pointer argument to address.
TEST_P(TestAttentionDenseMatch, DeclinesAGraphMissingAnOperandTensor)
{
    for(const int64_t uid : {Q_UID, K_UID, V_UID, O_UID})
    {
        SCOPED_TRACE("uid " + std::to_string(uid));
        auto spec = baseGraph();
        spec.omitTensorUid = uid;
        EXPECT_EQ(loggedDecline(arch(), spec).cause, "operand");
    }
}

/// A zero batch or a zero-length KV sequence. The fixture's strides stay consistent with
/// the zero and no bound is approached, so the extent check is the only one that fails.
TEST_P(TestAttentionDenseMatch, DeclinesAZeroExtent)
{
    auto noBatch = baseGraph();
    noBatch.batch = 0;
    EXPECT_EQ(loggedDecline(arch(), noBatch).cause, "operand");

    auto noKeys = baseGraph();
    noKeys.seqLenKv = 0;
    EXPECT_EQ(loggedDecline(arch(), noKeys).cause, "operand");
}

/// A virtual tensor has no device buffer for the launch to hand the kernel.
TEST_P(TestAttentionDenseMatch, DeclinesAVirtualOperand)
{
    auto spec = baseGraph();
    spec.virtualUid = K_UID;
    EXPECT_EQ(loggedDecline(arch(), spec).cause, "operand");
}

/// A runtime pass-by-value tensor is a scalar, not a buffer the ABI takes a pointer to.
TEST_P(TestAttentionDenseMatch, DeclinesAPassByValueOperand)
{
    auto spec = baseGraph();
    spec.passByValueUid = V_UID;
    EXPECT_EQ(loggedDecline(arch(), spec).cause, "operand");
}

/// A ragged offset tensor packs the sequences back to back, and the kernel indexes every
/// operand as dense (B, S, H, D).
TEST_P(TestAttentionDenseMatch, DeclinesARaggedOperand)
{
    for(const int64_t uid : {Q_UID, K_UID, V_UID, O_UID})
    {
        SCOPED_TRACE("uid " + std::to_string(uid));
        auto spec = baseGraph();
        spec.raggedUid = uid;
        EXPECT_EQ(loggedDecline(arch(), spec).cause, "operand");
    }
}

// =============================================================================
// One stride axis at a time. The layouts above each move two at once (BHSD: head and
// sequence; padded: sequence and batch). The case below perturbs exactly one axis of one
// operand at B=2, H=4, so no axis is unit-extent and exempt, and the stride predicate
// (attention_dense::denseStridesAdmit) serves the move or declines it by that axis alone.
// Its other two verdicts are pinned elsewhere: stride_alignment for a zero or negative
// stride by DeclinesAZeroOrNegativeStrideOnAnAxisThatSteps, and head_dim_stride for the
// element axis by DeclinesAHeadDimStrideOtherThanOne, both over every operand.
// =============================================================================

namespace
{

/// Indices into a (B, H, S, D) stride vector.
constexpr std::size_t BATCH_STRIDE = 0;
constexpr std::size_t HEAD_STRIDE = 1;

/// The packed BSHD strides of the base shape with the stride at @p axis replaced.
std::vector<int64_t> packedStridesWith(std::size_t axis, int64_t stride)
{
    auto strides = sdpaStrides(SdpaLayout::BSHD, HEADS, SEQ, HEAD_SIZE);
    strides.at(axis) = stride;
    return strides;
}

} // namespace

TEST_P(TestAttentionDenseMatch, DeclinesAHeadStrideAlone)
{
    // Rows packed at H * D, heads at a 2 * D pitch: a head runs into the next row, so two
    // index tuples land on one element.
    const auto spec = baseGraph();
    EXPECT_TRUE(matchGraph(arch(), spec).has_value());

    auto overlapping = spec;
    overlapping.operand(K_UID).strides = packedStridesWith(HEAD_STRIDE, 2 * HEAD_SIZE);
    EXPECT_EQ(loggedDecline(arch(), overlapping).cause, "overlap");
}

TEST_P(TestAttentionDenseMatch, DeclinesAnOperandOfAnotherRank)
{
    // Every axis index the matcher reads assumes rank 4. A rank-5 K carries all four of
    // them and more, so only the rank check stands between it and a match; rank 3 would
    // have its missing axis read out of bounds.
    const auto packed = sdpaStrides(SdpaLayout::BSHD, HEADS, SEQ, HEAD_SIZE);
    const std::vector<int64_t> rank4Dims{BATCH, HEADS, SEQ, HEAD_SIZE};
    const std::vector<int64_t> rank5Dims{BATCH, HEADS, SEQ, HEAD_SIZE, 1};
    const std::vector<int64_t> rank5Strides{packed.at(0), packed.at(1), packed.at(2), 1, 1};

    auto control = baseGraph();
    control.operand(K_UID).dims = rank4Dims;
    control.operand(K_UID).strides = packed;
    EXPECT_TRUE(matchGraph(arch(), control).has_value());

    auto bothRank5 = control;
    bothRank5.operand(K_UID).dims = rank5Dims;
    bothRank5.operand(K_UID).strides = rank5Strides;
    EXPECT_FALSE(matchGraph(arch(), bothRank5).has_value());

    auto dimsRank5 = control;
    dimsRank5.operand(K_UID).dims = rank5Dims;
    EXPECT_FALSE(matchGraph(arch(), dimsRank5).has_value());

    auto stridesRank5 = control;
    stridesRank5.operand(K_UID).strides = rank5Strides;
    EXPECT_FALSE(matchGraph(arch(), stridesRank5).has_value());

    auto rank3 = control;
    rank3.operand(K_UID).dims = std::vector<int64_t>{BATCH, HEADS, SEQ};
    rank3.operand(K_UID).strides = std::vector<int64_t>{packed.at(0), packed.at(1), packed.at(2)};
    EXPECT_FALSE(matchGraph(arch(), rank3).has_value());
}

// =============================================================================
// What the graph match logs: one INFO line naming the cause, for a graph this engine
// could have served, and nothing at all for a graph that was never its own.
// =============================================================================

TEST_P(TestAttentionDenseMatch, LogsNoDeclineForAGraphItServes)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    EXPECT_TRUE(matchGraph(arch(), baseGraph()).has_value());
    EXPECT_FALSE(recorder.hasLogContaining(std::string(arch().engineName) + " declined the graph"));
}

TEST_P(TestAttentionDenseMatch, LogsNoDeclineForAGraphWithNoSdpaForwardNode)
{
    // graph_match sees every graph the catalog misses on. One with no SDPA-forward node
    // was never this engine's, so it declines without a line.
    auto spec = baseGraph();
    spec.pointwiseOnly = true;
    const auto decline = loggedDecline(arch(), spec);
    EXPECT_TRUE(decline.cause.empty()) << "[" << decline.cause << "]" << decline.detail;
}

TEST_P(TestAttentionDenseMatch, AcceptsGroupedQueryAttention)
{
    auto spec = baseGraph();
    spec.numQueryHeads = 8;
    spec.numKvHeads = 2;
    EXPECT_TRUE(matchGraph(arch(), spec).has_value());
}

TEST_P(TestAttentionDenseMatch, DeclinesAQueryBatchStrideOf2To67)
{
    // Q dims {2, 2^30, 2^30, 128}: S * H * D = 2^67, which does not fit in int64_t, and Q
    // and O carry the batch stride 0 it would wrap to beside packed head, row and element
    // strides. The stride predicate forms that product only through overflow-checked steps,
    // which removes the undefined behaviour but is not observable in any verdict: every
    // graph whose S * H * D overflows also overflows B * S * H * D, which the Q bound
    // declines.
    const std::vector<int64_t> wrappedStrides{0, HEAD_SIZE, (int64_t{1} << 30) * HEAD_SIZE, 1};
    auto spec = baseGraph();
    spec.numQueryHeads = int64_t{1} << 30;
    spec.seqLenQ = int64_t{1} << 30;
    spec.numKvHeads = 1;
    spec.operand(Q_UID).strides = wrappedStrides;
    spec.operand(O_UID).strides = wrappedStrides;
    EXPECT_EQ(loggedDecline(arch(), spec).cause, "size_limit");
}

TEST_P(TestAttentionDenseMatch, DeclinesOverflowingOutputExtents)
{
    // O's extents here are positive and rank-4, so the well-formedness predicate passes
    // them through, but S * H * D for those extents is 2^63, one past INT64_MAX, the packed
    // batch stride of such an O. As ordered, the head-count compare rejects the graph before
    // O's layout is read, which is why the cause is shape rather than size_limit. The case
    // exists to keep the overflow-capable domain reachable and declined. O's strides are
    // written out as the ordinary dense BSHD spelling of the PROBLEM shape, so no stride
    // value is what rejects this graph.
    const auto spec = baseGraph();
    EXPECT_TRUE(matchGraph(arch(), spec).has_value());

    auto overflowing = spec;
    overflowing.operand(O_UID).dims
        = std::vector<int64_t>{BATCH, int64_t{1} << 16, int64_t{1} << 31, int64_t{1} << 16};
    overflowing.operand(O_UID).strides = sdpaStrides(SdpaLayout::BSHD, HEADS, SEQ, HEAD_SIZE);
    EXPECT_EQ(loggedDecline(arch(), overflowing).cause, "shape");
}

TEST_P(TestAttentionDenseMatch, DeclinesTheGraphMatchGateCounterexample)
{
    // A graph whose bound products wrap to 0 is declined. Packed BSHD, bf16, H8, D128,
    // unmasked, Q {2^20, 8, 2^34, 128} and K/V {2^20, 8, 2^33, 128}: every stride fits,
    // and both bound products are exactly 2^64, which wraps to 0. Every length is a
    // multiple of every tile, so unchecked the whole catalog would admit it.
    auto spec = baseGraph();
    spec.batch = int64_t{1} << 20;
    spec.numQueryHeads = 8;
    spec.numKvHeads = 8;
    spec.seqLenQ = int64_t{1} << 34;
    spec.seqLenKv = int64_t{1} << 33;
    spec.leftBound = std::nullopt;
    spec.rightBound = std::nullopt;
    EXPECT_EQ(loggedDecline(arch(), spec).cause, "size_limit");
}

// =============================================================================
// The mask the graph spells, including the deprecated causal booleans. These are the
// bound-independent spellings, so they hold on an arch that serves a sliding window and
// on one that declines every window alike.
// =============================================================================

TEST_P(TestAttentionDenseMatch, AcceptsNoMaskGraph)
{
    auto spec = baseGraph();
    spec.leftBound = std::nullopt;
    spec.rightBound = std::nullopt;
    EXPECT_TRUE(matchGraph(arch(), spec).has_value());
}

TEST_P(TestAttentionDenseMatch, DeclinesBottomRightCausalWhenSeqLensDiffer)
{
    // Top-left causal clamp != bottom-right when Sq != Skv: serving it is a wrong answer.
    auto spec = baseGraph();
    spec.seqLenKv = SEQ * 2;
    spec.alignment = data_objects::DiagonalAlignment::BOTTOM_RIGHT;
    EXPECT_EQ(loggedDecline(arch(), spec).cause, "mask");
}

TEST_P(TestAttentionDenseMatch, AcceptsBottomRightCausalWhenSeqLensMatch)
{
    // The complement: every shipped quick/SdpaFwd causal bundle sets BOTTOM_RIGHT at
    // Sq == Skv; declining it outright declines all of them.
    auto spec = baseGraph();
    spec.alignment = data_objects::DiagonalAlignment::BOTTOM_RIGHT;
    EXPECT_TRUE(matchGraph(arch(), spec).has_value());
}

TEST_P(TestAttentionDenseMatch, DeclinesTheDeprecatedBottomRightBooleanAtUnequalSeqLens)
{
    // causal_mask_bottom_right alone, no bounds: bottom-right causal, which the top-left
    // kernel serves only at Sq == Skv. Read as top-left instead, Sq != Skv would be
    // served with the other corner's mask.
    auto spec = baseGraph();
    spec.leftBound = std::nullopt;
    spec.rightBound = std::nullopt;
    spec.causalMaskBottomRightDeprecated = true;
    spec.seqLenKv = SEQ * 2;
    EXPECT_EQ(loggedDecline(arch(), spec).cause, "mask");
}

TEST_P(TestAttentionDenseMatch, DeclinesBothDeprecatedCausalBooleans)
{
    auto spec = baseGraph();
    spec.causalMaskDeprecated = true;
    spec.causalMaskBottomRightDeprecated = true;
    EXPECT_EQ(loggedDecline(arch(), spec).cause, "mask");
}

TEST_P(TestAttentionDenseMatch, DeclinesDeprecatedCausalWithRightBoundBelowMinusOne)
{
    auto spec = baseGraph();
    spec.causalMaskDeprecated = true;
    spec.rightBound = -5;
    EXPECT_EQ(loggedDecline(arch(), spec).cause, "mask");
}

TEST_P(TestAttentionDenseMatch, StillServesPlainDeprecatedCausalWithNoBound)
{
    // The control: bound-wins must not over-fire and decline ordinary deprecated-causal.
    auto spec = baseGraph();
    spec.causalMaskDeprecated = true;
    spec.leftBound = std::nullopt;
    spec.rightBound = std::nullopt;
    EXPECT_TRUE(matchGraph(arch(), spec).has_value());
}

namespace
{

/// Both spellings of one causal mask must bind identically, as causal, so neither reaches a
/// candidate the other would not: served by the causal kernel, refused by the unmasked one.
void expectOneCausalMask(const AttentionDenseTestArch& arch,
                         const GraphSpec& bounds,
                         const GraphSpec& flag)
{
    using hipdnn_plugin_sdk::ingestor::tryGetBoundInt;
    const auto causalToken = std::string(arch.tokenPrefix) + ".causal";
    const auto boundsBinding = matchGraph(arch, bounds);
    const auto flagBinding = matchGraph(arch, flag);
    ASSERT_TRUE(boundsBinding.has_value());
    ASSERT_TRUE(flagBinding.has_value());
    EXPECT_EQ(tryGetBoundInt(*boundsBinding, causalToken), std::optional<int64_t>{1});
    EXPECT_EQ(tryGetBoundInt(*flagBinding, causalToken), std::optional<int64_t>{1});
    EXPECT_TRUE(*boundsBinding == *flagBinding);

    auto causal = makeKernel(arch, bounds);
    causal.metadata[std::string("causal")] = int64_t{1};
    auto unmasked = makeKernel(arch, bounds);
    unmasked.metadata[std::string("causal")] = int64_t{0};
    for(const GraphSpec* spec : std::initializer_list<const GraphSpec*>{&bounds, &flag})
    {
        SCOPED_TRACE(spec == &bounds ? "bounds" : "deprecated flag");
        EXPECT_TRUE(matchesKernel(arch, *spec, causal));
        EXPECT_FALSE(matchesKernel(arch, *spec, unmasked));
    }
}

} // namespace

/// left -1 / right 0 / BOTTOM_RIGHT and causal_mask_bottom_right=true with no bounds are one
/// mask. At the default Sq == Skv the corners coincide, so both are served as causal.
TEST_P(TestAttentionDenseMatch, BoundsAndTheDeprecatedFlagSpellTheSameBottomRightCausalMask)
{
    auto bounds = baseGraph();
    bounds.alignment = data_objects::DiagonalAlignment::BOTTOM_RIGHT;
    auto flag = baseGraph();
    flag.causalMaskBottomRightDeprecated = true;
    flag.leftBound = std::nullopt;
    flag.rightBound = std::nullopt;
    expectOneCausalMask(arch(), bounds, flag);
}

TEST_P(TestAttentionDenseMatch, BoundsAndTheDeprecatedFlagSpellTheSameTopLeftCausalMask)
{
    // left -1 / right 0 / TOP_LEFT and causal_mask=true with no bounds are one mask.
    const auto bounds = baseGraph();
    auto flag = baseGraph();
    flag.causalMaskDeprecated = true;
    flag.leftBound = std::nullopt;
    flag.rightBound = std::nullopt;
    expectOneCausalMask(arch(), bounds, flag);
}

TEST_P(TestAttentionDenseMatch, DeclinesCausalWithNonZeroRightBound)
{
    // A graph with causal_mask=true and right_bound > 0 also describes a shape the kernel
    // cannot serve correctly. The right_bound wins over the deprecated causal boolean.
    auto spec = baseGraph();
    spec.causalMaskDeprecated = true;
    spec.leftBound = std::nullopt;
    spec.rightBound = 64;
    EXPECT_EQ(loggedDecline(arch(), spec).cause, "mask");
}

TEST_P(TestAttentionDenseMatch, ReadsDeprecatedCausalWithBottomRightAlignmentAsBottomRight)
{
    // causal_mask keeps the stored alignment, so this is bottom-right causal: served at
    // Sq == Skv, declined where the corners differ.
    auto spec = baseGraph();
    spec.causalMaskDeprecated = true;
    spec.leftBound = std::nullopt;
    spec.rightBound = std::nullopt;
    spec.alignment = data_objects::DiagonalAlignment::BOTTOM_RIGHT;
    EXPECT_TRUE(matchGraph(arch(), spec).has_value());

    spec.seqLenKv = SEQ * 2;
    EXPECT_FALSE(matchGraph(arch(), spec).has_value());
}

TEST_P(TestAttentionDenseMatch, AbsentAttentionScaleBindsOne)
{
    // cuDNN's default: no attn_scale_value and no scale tensor means no scaling, at every
    // head size.
    for(const int64_t headSize : {int64_t{64}, int64_t{128}})
    {
        SCOPED_TRACE(headSize);
        auto spec = baseGraph();
        spec.headSize = headSize;
        spec.attnScaleValue = std::nullopt;
        const auto bound = matchGraph(arch(), spec);
        ASSERT_TRUE(bound.has_value());
        EXPECT_EQ(hipdnn_plugin_sdk::ingestor::tryGetBoundInt(
                      *bound, std::string(arch().tokenPrefix) + ".scale_bits")
                      .value_or(-1),
                  ieee754Bits(1.0F));
    }

    // An explicit scale still wins over the default.
    auto explicitScale = baseGraph();
    explicitScale.attnScaleValue = 0.5F;
    const auto bound = matchGraph(arch(), explicitScale);
    ASSERT_TRUE(bound.has_value());
    EXPECT_EQ(hipdnn_plugin_sdk::ingestor::tryGetBoundInt(
                  *bound, std::string(arch().tokenPrefix) + ".scale_bits")
                  .value_or(-1),
              ieee754Bits(0.5F));
}

/// The grid body reads the strides, so a head-major tensor is addressed correctly.
TEST_P(TestAttentionDenseMatch, ServesBhsdLayout)
{
    auto spec = baseGraph();
    spec.setEveryLayout(SdpaLayout::BHSD);
    EXPECT_TRUE(matchGraph(arch(), spec).has_value());
    EXPECT_TRUE(matchesKernel(arch(), spec, makeKernel(arch(), spec)));
}

/// Far likelier in a real graph than a full transpose: BSHD axis ORDER, but token rows
/// padded past heads * headSize (here by 8 elements, the 16-byte grid). The kernel reads
/// the row stride from its argument, so the padding is stepped over.
TEST_P(TestAttentionDenseMatch, ServesPaddedSequenceStride)
{
    auto padded = baseGraph();
    padded.batch = 1;
    padded.operand(Q_UID).layout = SdpaLayout::PADDED_BSHD;
    EXPECT_TRUE(matchGraph(arch(), padded).has_value());
    EXPECT_TRUE(matchesKernel(arch(), padded, makeKernel(arch(), padded)));

    // A pad of 4 elements is off the 16-byte grid: declined whatever the kernel tolerates.
    auto fourElementPad = baseGraph();
    fourElementPad.batch = 1;
    auto strides = sdpaStrides(SdpaLayout::BSHD, HEADS, SEQ, HEAD_SIZE);
    strides.at(2) += 4;
    fourElementPad.operand(Q_UID).strides = strides;
    EXPECT_EQ(loggedDecline(arch(), fourElementPad).cause, "stride_alignment");
}

/// The output has its own strides: a padded row stride is stepped over like the inputs'.
/// Batch is 1 so the batch axis is unit-extent and exempt.
TEST_P(TestAttentionDenseMatch, ServesPaddedOutputSequenceStride)
{
    auto padded = baseGraph();
    padded.batch = 1;
    padded.operand(O_UID).layout = SdpaLayout::PADDED_BSHD;
    EXPECT_TRUE(matchGraph(arch(), padded).has_value());
    EXPECT_TRUE(matchesKernel(arch(), padded, makeKernel(arch(), padded)));
}

/// A query sliced out of a larger allocation: rows and heads packed, batches spaced one
/// row further apart. The kernel reads the batch pitch from its argument.
TEST_P(TestAttentionDenseMatch, ServesAPaddedBatchStrideAlone)
{
    auto padded = baseGraph();
    padded.operand(Q_UID).strides
        = packedStridesWith(BATCH_STRIDE, SEQ * HEADS * HEAD_SIZE + HEADS * HEAD_SIZE);
    EXPECT_TRUE(matchGraph(arch(), padded).has_value());
    EXPECT_TRUE(matchesKernel(arch(), padded, makeKernel(arch(), padded)));
}

/// K and V as views of a cache allocated for twice the sequence: each batch's rows are
/// packed, but batches sit a whole cache length apart. Each operand has its own strides.
TEST_P(TestAttentionDenseMatch, ServesAKeyValueCacheViewByItsBatchStride)
{
    const auto cacheView = packedStridesWith(BATCH_STRIDE, 2 * SEQ * HEADS * HEAD_SIZE);
    auto keyView = baseGraph();
    keyView.operand(K_UID).strides = cacheView;
    EXPECT_TRUE(matchGraph(arch(), keyView).has_value());
    EXPECT_TRUE(matchesKernel(arch(), keyView, makeKernel(arch(), keyView)));

    auto valueView = baseGraph();
    valueView.operand(V_UID).strides = cacheView;
    EXPECT_TRUE(matchGraph(arch(), valueView).has_value());
    EXPECT_TRUE(matchesKernel(arch(), valueView, makeKernel(arch(), valueView)));

    auto both = baseGraph();
    both.operand(K_UID).strides = cacheView;
    both.operand(V_UID).strides = cacheView;
    EXPECT_TRUE(matchesKernel(arch(), both, makeKernel(arch(), both)));
}

/// A head-major Q is served; one whose token stride is off the 8-element grid is not, and
/// the line names the operand, the axis and the value.
TEST_P(TestAttentionDenseMatch, LogsTheOperandAndTheStrideWhenQsStrideBreaksARule)
{
    auto spec = baseGraph();
    auto strides = sdpaStrides(SdpaLayout::BSHD, HEADS, SEQ, HEAD_SIZE);
    strides.at(2) = 516;
    spec.operand(Q_UID).strides = strides;
    const auto decline = loggedDecline(arch(), spec);
    EXPECT_EQ(decline.cause, "stride_alignment");
    EXPECT_NE(decline.detail.find("q token stride 516"), std::string::npos) << decline.detail;
}

/// Heads packed closer than head_size: the output's heads overlap, which would write one
/// head's elements over another's.
TEST_P(TestAttentionDenseMatch, LogsTheOutputWhenOnlyOsStridesOverlap)
{
    auto spec = baseGraph();
    auto strides = sdpaStrides(SdpaLayout::BSHD, HEADS, SEQ, HEAD_SIZE);
    strides.at(1) = HEAD_SIZE / 2;
    spec.operand(O_UID).strides = strides;
    const auto decline = loggedDecline(arch(), spec);
    EXPECT_EQ(decline.cause, "overlap");
    // The line names the operand and shows its dims and strides: B2, 4 heads, 256 tokens of 128.
    EXPECT_NE(decline.detail.find("o dims (2, 4, 256, 128) with strides (131072, 64, 512, 1) "
                                  "overlap themselves"),
              std::string::npos)
        << decline.detail;
}

// =============================================================================
// Head size and the 64-bit extent bounds, which read no arch field, and the re-reads
// kernel_match does of the graph it is handed rather than trusting graph_match.
// =============================================================================

namespace
{

/// kernel_match for @p kernel against @p bound, in the context of @p graphSpec. The
/// binding and the graph can be made to disagree, which is what the re-read cases need.
bool kernelMatchesWithBinding(const AttentionDenseTestArch& arch,
                              const GraphSpec& graphSpec,
                              const BoundTokens& bound,
                              const KernelDefinition& kernel)
{
    const Graph graph(arch, graphSpec);
    return hipdnn_plugin_sdk::ingestor::KernelMatcherRegistry::resolve(
        std::string(arch.kernelMatchSymbol))(graph.context(), bound, kernel);
}

} // namespace

TEST_P(TestAttentionDenseMatch, AcceptsHeadSize64)
{
    auto spec = baseGraph();
    spec.headSize = 64;
    EXPECT_TRUE(matchGraph(arch(), spec).has_value());
}

/// 96 is a head size no catalog kernel is built for, 256 is past the largest. Neither
/// reads an arch field: isSupportedHeadSize is the same rule on both packs.
TEST_P(TestAttentionDenseMatch, DeclinesUnsupportedHeadSize)
{
    for(const int64_t headSize : {int64_t{96}, int64_t{256}})
    {
        SCOPED_TRACE("head_size " + std::to_string(headSize));
        auto spec = baseGraph();
        spec.headSize = headSize;
        EXPECT_EQ(loggedDecline(arch(), spec).cause, "head_size");
    }
}

/// B = S = H = 2^30 on every operand, D64: K/V is 2^97 bytes and Q is 2^96 elements, and
/// S * H * D = 2^66 would wrap to the batch stride 0 every operand carries. The Q and K/V
/// bounds decline before that product is observable in any verdict.
TEST_P(TestAttentionDenseMatch, DeclinesKeyValueExtentsOf2To97Bytes)
{
    constexpr int64_t EXTENT = int64_t{1} << 30;
    const std::vector<int64_t> wrappedStrides{0, 64, EXTENT * 64, 1};
    auto spec = baseGraph();
    spec.batch = EXTENT;
    spec.numQueryHeads = EXTENT;
    spec.numKvHeads = EXTENT;
    spec.seqLenQ = EXTENT;
    spec.seqLenKv = EXTENT;
    spec.headSize = 64;
    for(const int64_t uid : {Q_UID, K_UID, V_UID, O_UID})
    {
        spec.operand(uid).strides = wrappedStrides;
    }
    EXPECT_EQ(loggedDecline(arch(), spec).cause, "size_limit");
}

/// kernel_match re-reads the node instead of trusting graph_match to have vetted it. The
/// binding is the well-formed graph's, so only the node can refuse.
TEST_P(TestAttentionDenseMatch, RefusesAGraphWithoutASingleSdpaNode)
{
    const auto bound = matchGraph(arch(), baseGraph());
    ASSERT_TRUE(bound.has_value());
    const auto candidate = makeKernel(arch(), baseGraph());
    EXPECT_TRUE(kernelMatchesWithBinding(arch(), baseGraph(), *bound, candidate));

    {
        SCOPED_TRACE("two nodes");
        auto spec = baseGraph();
        spec.twoNodes = true;
        EXPECT_FALSE(kernelMatchesWithBinding(arch(), spec, *bound, candidate));
    }
    {
        SCOPED_TRACE("non-SDPA node");
        auto spec = baseGraph();
        spec.pointwiseOnly = true;
        EXPECT_FALSE(kernelMatchesWithBinding(arch(), spec, *bound, candidate));
    }
}

/// kernel_match reads the problem's extents from Q and K itself, so it must find both.
TEST_P(TestAttentionDenseMatch, RefusesAGraphMissingTheQueryOrKeyTensor)
{
    const auto bound = matchGraph(arch(), baseGraph());
    ASSERT_TRUE(bound.has_value());
    const auto candidate = makeKernel(arch(), baseGraph());
    EXPECT_TRUE(kernelMatchesWithBinding(arch(), baseGraph(), *bound, candidate));

    for(const int64_t uid : {Q_UID, K_UID})
    {
        SCOPED_TRACE("uid " + std::to_string(uid));
        auto spec = baseGraph();
        spec.omitTensorUid = uid;
        EXPECT_FALSE(kernelMatchesWithBinding(arch(), spec, *bound, candidate));
    }
}

INSTANTIATE_TEST_SUITE_P(,
                         TestAttentionDenseMatch,
                         ::testing::Values(&GFX942_ATTENTION_DENSE, &GFX950_ATTENTION_DENSE),
                         attentionDenseArchName);

// =============================================================================
// The additive bias (attn_mask), on the arches that serve one
// =============================================================================

namespace
{

/// The int32_t element count: a bias element index below it is addressable in 32 bits.
constexpr int64_t INT32_LIMIT = int64_t{1} << 31;

/// The bound value of @p arch's bias token @p suffix (".bias", ".bias.uid", ...), or -1.
int64_t
    boundBias(const AttentionDenseTestArch& arch, const BoundTokens& bound, std::string_view suffix)
{
    return hipdnn_plugin_sdk::ingestor::tryGetBoundInt(
               bound, std::string(arch.tokenPrefix) + std::string(suffix))
        .value_or(-1);
}

/// The arches that serve an additive bias.
class TestAttentionDenseBiasMatch : public ::testing::TestWithParam<const AttentionDenseTestArch*>
{
protected:
    static const AttentionDenseTestArch& arch()
    {
        return *GetParam();
    }
};

} // namespace

TEST_P(TestAttentionDenseBiasMatch, BindsAFullBiasAndItsStrides)
{
    const auto bound = matchGraph(arch(), withBias({BATCH, HEADS, SEQ, SEQ}));
    ASSERT_TRUE(bound.has_value());
    EXPECT_EQ(boundBias(arch(), *bound, ".bias"), 1);
    EXPECT_EQ(boundBias(arch(), *bound, ".bias.uid"), BIAS_UID);
    EXPECT_EQ(boundBias(arch(), *bound, ".bias.stride_batch"), HEADS * SEQ * SEQ);
    EXPECT_EQ(boundBias(arch(), *bound, ".bias.stride_head"), SEQ * SEQ);
    EXPECT_EQ(boundBias(arch(), *bound, ".bias.stride_query"), SEQ);
}

/// An extent-1 axis broadcasts through stride 0, whatever stride the tensor writes on it:
/// the kernel multiplies every axis index by its stride, and only a zero keeps a broadcast
/// axis on its one row.
TEST_P(TestAttentionDenseBiasMatch, BindsStrideZeroOnEveryBroadcastAxis)
{
    constexpr int64_t ANY = 12345;
    const auto keyRow = matchGraph(arch(), withBias({1, 1, 1, SEQ}, {{ANY, ANY, ANY, 1}}));
    ASSERT_TRUE(keyRow.has_value());
    EXPECT_EQ(boundBias(arch(), *keyRow, ".bias.stride_batch"), 0);
    EXPECT_EQ(boundBias(arch(), *keyRow, ".bias.stride_head"), 0);
    EXPECT_EQ(boundBias(arch(), *keyRow, ".bias.stride_query"), 0);

    const auto perBatch
        = matchGraph(arch(), withBias({BATCH, 1, SEQ, SEQ}, {{SEQ * SEQ, ANY, SEQ, 1}}));
    ASSERT_TRUE(perBatch.has_value());
    EXPECT_EQ(boundBias(arch(), *perBatch, ".bias.stride_batch"), SEQ * SEQ);
    EXPECT_EQ(boundBias(arch(), *perBatch, ".bias.stride_head"), 0);
    EXPECT_EQ(boundBias(arch(), *perBatch, ".bias.stride_query"), SEQ);

    const auto perHead = matchGraph(arch(), withBias({1, HEADS, SEQ, SEQ}));
    ASSERT_TRUE(perHead.has_value());
    EXPECT_EQ(boundBias(arch(), *perHead, ".bias.stride_batch"), 0);
    EXPECT_EQ(boundBias(arch(), *perHead, ".bias.stride_head"), SEQ * SEQ);
    EXPECT_EQ(boundBias(arch(), *perHead, ".bias.stride_query"), SEQ);

    // A broadcast axis's written stride is never used, so one the range check would refuse
    // on a full axis (negative, or 2^31 and above) is accepted there.
    const auto unusable
        = matchGraph(arch(), withBias({1, 1, SEQ, SEQ}, {{-1, int64_t{1} << 40, SEQ, 1}}));
    ASSERT_TRUE(unusable.has_value());
    EXPECT_EQ(boundBias(arch(), *unusable, ".bias.stride_batch"), 0);
    EXPECT_EQ(boundBias(arch(), *unusable, ".bias.stride_head"), 0);
}

TEST_P(TestAttentionDenseBiasMatch, BindsNoBiasForAGraphWithoutOne)
{
    const auto bound = matchGraph(arch(), GraphSpec{});
    ASSERT_TRUE(bound.has_value());
    EXPECT_EQ(boundBias(arch(), *bound, ".bias"), 0);
    EXPECT_EQ(boundBias(arch(), *bound, ".bias.uid"), -1);
}

TEST_P(TestAttentionDenseBiasMatch, DeclinesABiasTheKernelCannotRead)
{
    struct Case
    {
        const char* what;
        GraphSpec spec;
        const char* cause;
    };
    std::vector<Case> cases;

    auto halfBias = withBias({BATCH, HEADS, SEQ, SEQ});
    biasTensor(halfBias).dataType = data_objects::DataType::BFLOAT16;
    cases.push_back({"a bf16 bias (the kernel reads fp32)", halfBias, "attn_mask"});

    cases.push_back({"a rank-3 bias", withBias({HEADS, SEQ, SEQ}), "attn_mask"});
    cases.push_back(
        {"a key extent other than Skv", withBias({BATCH, HEADS, SEQ, SEQ / 2}), "attn_mask"});
    cases.push_back(
        {"a key axis that is not unit-stride",
         withBias({BATCH, HEADS, SEQ, SEQ}, {{HEADS * SEQ * SEQ * 2, SEQ * SEQ * 2, SEQ * 2, 2}}),
         "attn_mask"});
    cases.push_back(
        {"a head extent that is neither 1 nor Hq", withBias({BATCH, 2, SEQ, SEQ}), "attn_mask"});
    cases.push_back(
        {"a query extent that is neither 1 nor Sq", withBias({BATCH, HEADS, 2, SEQ}), "attn_mask"});
    cases.push_back({"a negative stride on a full axis",
                     withBias({BATCH, HEADS, SEQ, SEQ}, {{-HEADS * SEQ * SEQ, SEQ * SEQ, SEQ, 1}}),
                     "attn_mask"});
    cases.push_back({"a stride of 2^31",
                     withBias({BATCH, HEADS, SEQ, SEQ}, {{int64_t{1} << 31, SEQ * SEQ, SEQ, 1}}),
                     "attn_mask"});
    // One less passes the stride check, so only the reach check stops it: the batch axis
    // alone then reaches past element 2^31 - 1.
    cases.push_back(
        {"a stride of 2^31 - 1 on a full axis",
         withBias({BATCH, HEADS, SEQ, SEQ}, {{(int64_t{1} << 31) - 1, SEQ * SEQ, SEQ, 1}}),
         "size_limit"});
    // Every stride fits in i32, but (B-1)*2^30 + (Hq-1)*2^29 is past 2^31.
    cases.push_back(
        {"a last element past 2^31",
         withBias({BATCH, HEADS, SEQ, SEQ}, {{int64_t{1} << 30, int64_t{1} << 29, SEQ, 1}}),
         "size_limit"});

    auto virtualBias = withBias({BATCH, HEADS, SEQ, SEQ});
    biasTensor(virtualBias).isVirtual = true;
    cases.push_back({"a virtual bias", virtualBias, "attn_mask"});

    auto raggedBias = withBias({BATCH, HEADS, SEQ, SEQ});
    biasTensor(raggedBias).raggedOffsetUid = EXTRA_UID;
    cases.push_back({"a ragged bias", raggedBias, "attn_mask"});

    auto byValueBias = withBias({BATCH, HEADS, SEQ, SEQ});
    biasTensor(byValueBias).passByValue = true;
    cases.push_back({"a pass-by-value bias", byValueBias, "attn_mask"});

    for(const auto& c : cases)
    {
        SCOPED_TRACE(c.what);
        const auto decline = loggedDecline(arch(), c.spec);
        EXPECT_EQ(decline.cause, c.cause) << decline.detail;
        EXPECT_NE(decline.detail.find("attn_mask"), std::string::npos) << decline.detail;
    }
}

/// The last element the kernel reaches is (Skv-1) + (Sq-1)*sq + (Hq-1)*hs + (B-1)*bs. A
/// batch stride that puts it at 2^31 - 1 is the largest bias the kernel can address; one
/// more element is refused.
TEST_P(TestAttentionDenseBiasMatch, AdditiveBiasReachAdmitsTheLastGraphUnderIt)
{
    ASSERT_EQ(BATCH, 2) << "the batch stride below is (B-1) * stride with B-1 = 1";
    const int64_t headStride = SEQ * SEQ;
    const int64_t rest = (SEQ - 1) + (SEQ - 1) * SEQ + (HEADS - 1) * headStride;
    const int64_t lastFittingBatchStride = INT32_LIMIT - 1 - rest;

    const auto under = matchGraph(
        arch(), withBias({BATCH, HEADS, SEQ, SEQ}, {{lastFittingBatchStride, headStride, SEQ, 1}}));
    ASSERT_TRUE(under.has_value()) << "last element 2^31 - 1";
    EXPECT_EQ(boundBias(arch(), *under, ".bias.stride_batch"), lastFittingBatchStride);

    const auto decline = loggedDecline(
        arch(),
        withBias({BATCH, HEADS, SEQ, SEQ}, {{lastFittingBatchStride + 1, headStride, SEQ, 1}}));
    EXPECT_EQ(decline.cause, "size_limit") << "last element exactly 2^31: " << decline.detail;
}

namespace
{

// Every case above has Hq = Hkv and Sq = Skv, where a bias extent read from the wrong side
// of the graph (key/value heads for query heads, the key length for the query length) would
// match too. The cases below use a GQA cross-attention graph, where the four differ.
constexpr int64_t GQA_Q_HEADS = 8;
constexpr int64_t GQA_KV_HEADS = 2;
constexpr int64_t CROSS_SQ = 256;
constexpr int64_t CROSS_SKV = 512;

/// The base graph at Hq = 8, Hkv = 2, Sq = 256, Skv = 512 with an fp32 bias of @p dims.
GraphSpec crossAttentionWithBias(std::vector<int64_t> dims,
                                 const std::optional<std::vector<int64_t>>& strides = {})
{
    GraphSpec spec = withBias(std::move(dims), strides);
    spec.numQueryHeads = GQA_Q_HEADS;
    spec.numKvHeads = GQA_KV_HEADS;
    spec.seqLenQ = CROSS_SQ;
    spec.seqLenKv = CROSS_SKV;
    return spec;
}

} // namespace

/// The bias a graph carries is [B, Hq, Sq, Skv]: query heads and query rows on the middle
/// axes, the key length last.
TEST_P(TestAttentionDenseBiasMatch, BindsABiasSizedFromTheQueryExtentsOfACrossAttentionGraph)
{
    const auto bound
        = matchGraph(arch(), crossAttentionWithBias({BATCH, GQA_Q_HEADS, CROSS_SQ, CROSS_SKV}));
    ASSERT_TRUE(bound.has_value());
    EXPECT_EQ(boundBias(arch(), *bound, ".bias.stride_batch"), GQA_Q_HEADS * CROSS_SQ * CROSS_SKV);
    EXPECT_EQ(boundBias(arch(), *bound, ".bias.stride_head"), CROSS_SQ * CROSS_SKV);
    EXPECT_EQ(boundBias(arch(), *bound, ".bias.stride_query"), CROSS_SKV);

    // Each axis at 1 broadcasts, whatever its neighbours are.
    EXPECT_TRUE(
        matchGraph(arch(), crossAttentionWithBias({1, 1, CROSS_SQ, CROSS_SKV})).has_value());
    EXPECT_TRUE(matchGraph(arch(), crossAttentionWithBias({1, 1, 1, CROSS_SKV})).has_value());
}

TEST_P(TestAttentionDenseBiasMatch, DeclinesABiasSizedFromAnotherExtentOfACrossAttentionGraph)
{
    struct Case
    {
        const char* what;
        std::vector<int64_t> dims;
    };
    const std::vector<Case> cases{
        {"key/value heads where query heads belong", {BATCH, GQA_KV_HEADS, CROSS_SQ, CROSS_SKV}},
        {"the key length where the query length belongs",
         {BATCH, GQA_Q_HEADS, CROSS_SKV, CROSS_SKV}},
        {"the query length where the key length belongs", {BATCH, GQA_Q_HEADS, CROSS_SQ, CROSS_SQ}},
    };
    for(const auto& c : cases)
    {
        SCOPED_TRACE(c.what);
        const auto decline = loggedDecline(arch(), crossAttentionWithBias(c.dims));
        EXPECT_EQ(decline.cause, "attn_mask") << decline.detail;
    }
}

/// The last element the kernel reaches is sized by the query heads and the query rows, not
/// by the key/value heads or the key length. Each graph below is on one side of the 2^31
/// limit by the correct extents and on the other by the wrong ones.
TEST_P(TestAttentionDenseBiasMatch, AdditiveBiasReachIsSizedByQueryHeadsAndQueryRows)
{
    // Reach (Sq - 1) * 5e6 + (Skv - 1) = 1.275e9 + 511: under the limit. Sized by Skv
    // instead of Sq it is 2.555e9, over it.
    constexpr int64_t QUERY_STRIDE = 5'000'000;
    EXPECT_TRUE(
        matchGraph(arch(),
                   crossAttentionWithBias({1, 1, CROSS_SQ, CROSS_SKV}, {{0, 0, QUERY_STRIDE, 1}}))
            .has_value())
        << "a reach sized from the key length instead of the query length";

    // Reach (Hq - 1) * 335544320 + (Skv - 1) = 2.349e9: over the limit. Sized by Hkv
    // instead of Hq it is 3.4e8, under it.
    constexpr int64_t FAR_HEAD_STRIDE = (int64_t{1} << 28) + (int64_t{1} << 26);
    const auto decline = loggedDecline(
        arch(),
        crossAttentionWithBias({1, GQA_Q_HEADS, 1, CROSS_SKV}, {{0, FAR_HEAD_STRIDE, 1, 1}}));
    EXPECT_EQ(decline.cause, "size_limit") << decline.detail;
}

/// A bias graph is served by bias candidates only, and a plain graph by plain ones: their
/// scores differ, and so do their argument lists. A record without the field is a plain
/// candidate (the KMD default 0).
TEST_P(TestAttentionDenseBiasMatch, PairsBiasGraphsWithBiasCandidatesOnly)
{
    const auto biasGraph = withBias({BATCH, HEADS, SEQ, SEQ});
    const auto withField = [](int64_t value) {
        auto kernel = makeKernel(arch(), baseGraph());
        kernel.metadata[std::string("use_additive_bias")] = value;
        return kernel;
    };
    const auto biasKernel = withField(1);
    const auto plainKernel = withField(0);
    auto legacyKernel = makeKernel(arch(), baseGraph());
    legacyKernel.metadata.erase(std::string("use_additive_bias"));

    EXPECT_TRUE(matchesKernel(arch(), biasGraph, biasKernel));
    EXPECT_FALSE(matchesKernel(arch(), biasGraph, plainKernel));
    EXPECT_FALSE(matchesKernel(arch(), biasGraph, legacyKernel));

    EXPECT_FALSE(matchesKernel(arch(), GraphSpec{}, biasKernel));
    EXPECT_TRUE(matchesKernel(arch(), GraphSpec{}, plainKernel));
    EXPECT_TRUE(matchesKernel(arch(), GraphSpec{}, legacyKernel));

    // A field that is neither 0 nor 1, or not an integer, is a malformed record: it serves
    // no graph.
    auto outOfRange = withField(2);
    auto notAnInteger = withField(0);
    notAnInteger.metadata[std::string("use_additive_bias")] = std::string("1");
    for(const auto* malformed : {&outOfRange, &notAnInteger})
    {
        EXPECT_FALSE(matchesKernel(arch(), biasGraph, *malformed));
        EXPECT_FALSE(matchesKernel(arch(), GraphSpec{}, *malformed));
    }
}

/// The catalog ships no bias kernel with a sliding window: its bias cells are causal or
/// plain with window 0, and its windowed kernels carry no bias. A bias graph with a window
/// must therefore find no candidate (so the engine is not applicable and no plan is built),
/// and in particular not the window-less bias kernel, which would run the full causal
/// attention, nor the window kernel without the bias, which would drop it. gfx950 declines
/// the window at graph_match, so nothing reaches kernel_match; gfx942 binds the window and
/// kernel_match refuses each of those candidates, and would serve a bias kernel built with
/// that window if the catalog gained one (the control that keeps this from passing for an
/// unrelated reason).
TEST_P(TestAttentionDenseBiasMatch, ServesNoBiasGraphWithASlidingWindowFromTheShippedKernels)
{
    static constexpr int64_t WINDOW = 128;
    const auto windowed = [](GraphSpec spec) {
        spec.leftBound = WINDOW;
        spec.rightBound = 0;
        return spec;
    };
    const auto candidate = [&](int64_t bias, int64_t window) {
        auto kernel = makeKernel(arch(), baseGraph());
        kernel.metadata[std::string("use_additive_bias")] = bias;
        kernel.metadata[std::string("sliding_window")] = window;
        return kernel;
    };
    const auto servedBy = [&](const GraphSpec& spec, const KernelDefinition& kernel) {
        const Graph graph(arch(), spec);
        const auto bound = graph.match();
        return bound.has_value()
               && hipdnn_plugin_sdk::ingestor::KernelMatcherRegistry::resolve(
                   std::string(arch().kernelMatchSymbol))(graph.context(), *bound, kernel);
    };

    const auto biasWindowGraph = windowed(withBias({BATCH, HEADS, SEQ, SEQ}));
    EXPECT_EQ(matchGraph(arch(), biasWindowGraph).has_value(), arch().servesSlidingWindow);

    // The three shapes the catalog ships for this tile: plain, bias without a window, and a
    // window without a bias.
    for(const auto& [bias, window] : {std::pair{int64_t{0}, int64_t{0}},
                                      std::pair{int64_t{1}, int64_t{0}},
                                      std::pair{int64_t{0}, WINDOW}})
    {
        SCOPED_TRACE("candidate use_additive_bias " + std::to_string(bias) + ", sliding_window "
                     + std::to_string(window));
        EXPECT_FALSE(servedBy(biasWindowGraph, candidate(bias, window)));
    }

    if(arch().servesSlidingWindow)
    {
        // Each half of the combination is served on its own, by the candidate built for it.
        EXPECT_TRUE(servedBy(windowed(baseGraph()), candidate(0, WINDOW)));
        EXPECT_TRUE(servedBy(withBias({BATCH, HEADS, SEQ, SEQ}), candidate(1, 0)));
        // So the matcher is not what refuses the combination: a bias kernel built with the
        // window would serve it, and its absence from the catalog is what leaves none.
        EXPECT_TRUE(servedBy(biasWindowGraph, candidate(1, WINDOW)));
    }
}

/// No dense kernel takes an additive bias together with dropout, so a graph with both must
/// find no candidate among the shipped kernels (the bias kernels without dropout of the home
/// catalog and the dropout kernels without a bias of its satellite) and the engine declines it.
/// Each half is served alone (the controls that keep this from passing for an unrelated
/// reason). A record carrying both, which no catalog ships, is declined too: the dropout
/// contract would otherwise launch it without the bias arguments.
TEST_P(TestAttentionDenseBiasMatch, ServesNoBiasGraphWithDropoutFromTheShippedKernels)
{
    const auto candidate = [&](int64_t bias, DropoutForm form) {
        auto kernel = withDropoutForm(makeKernel(arch(), baseGraph()), form);
        kernel.metadata[std::string("use_additive_bias")] = bias;
        return kernel;
    };
    const auto servedBy = [&](const GraphSpec& spec, const KernelDefinition& kernel) {
        return matchesKernel(arch(), spec, kernel);
    };

    for(const auto form : {DropoutForm::PHILOX, DropoutForm::MASK})
    {
        SCOPED_TRACE(form == DropoutForm::PHILOX ? "philox" : "explicit mask");
        const auto biasGraph = withBias({BATCH, HEADS, SEQ, SEQ});
        const auto dropoutGraph = withDropout(baseGraph(), form);
        const auto both = withDropout(biasGraph, form);
        ASSERT_TRUE(matchGraph(arch(), both).has_value());

        // The shipped kernels: bias without dropout, dropout without bias, and plain.
        for(const auto& kernel :
            {candidate(1, DropoutForm::NONE), candidate(0, form), candidate(0, DropoutForm::NONE)})
        {
            EXPECT_FALSE(servedBy(both, kernel));
        }
        EXPECT_FALSE(servedBy(both, candidate(1, form)));

        // Controls: each half is served by the candidate built for it.
        EXPECT_TRUE(servedBy(dropoutGraph, candidate(0, form)));
        EXPECT_TRUE(servedBy(biasGraph, candidate(1, DropoutForm::NONE)));
    }
}

/// A bias body addresses packed Q, K, V and O, so a bias graph whose operands are not packed BSHD
/// has no candidate. The graph match declines it by name, under the attn_mask cause, naming the
/// first stride a bias kernel would misread. Each graph without its bias is served (the control
/// that keeps the decline from passing for its layout alone), as is the packed graph with it.
TEST_P(TestAttentionDenseBiasMatch, DeclinesABiasOverOperandsThatAreNotPackedBshd)
{
    struct Case
    {
        const char* what;
        GraphSpec spec;
        /// The decline's detail: the first stride that is not packed, and its packed value.
        const char* stride;
    };
    std::vector<Case> cases;
    auto headMajor = withBias({BATCH, HEADS, SEQ, SEQ});
    headMajor.setEveryLayout(SdpaLayout::BHSD);
    cases.push_back({"every operand head-major",
                     headMajor,
                     "stride_q_head is 32768, where packed BSHD has 128"});
    auto keyHeadMajor = withBias({BATCH, HEADS, SEQ, SEQ});
    keyHeadMajor.operand(K_UID).layout = SdpaLayout::BHSD;
    cases.push_back({"K head-major", keyHeadMajor, "stride_k_head is 32768"});
    auto paddedOutput = withBias({BATCH, HEADS, SEQ, SEQ});
    paddedOutput.operand(O_UID).layout = SdpaLayout::PADDED_BSHD;
    cases.push_back({"O rows padded by 8", paddedOutput, "stride_o_batch"});

    for(const auto& c : cases)
    {
        SCOPED_TRACE(c.what);
        const auto decline = loggedDecline(arch(), c.spec);
        EXPECT_EQ(decline.cause, "attn_mask") << decline.detail;
        EXPECT_NE(decline.detail.find("do not read the stride arguments"), std::string::npos)
            << decline.detail;
        EXPECT_NE(decline.detail.find(c.stride), std::string::npos) << decline.detail;

        auto withoutBias = c.spec;
        withoutBias.attnMaskUid = std::nullopt;
        withoutBias.unnamedTensors.clear();
        expectServed(arch(), withoutBias);
    }
    EXPECT_TRUE(matchGraph(arch(), withBias({BATCH, HEADS, SEQ, SEQ})).has_value());
}

/// The kernel match holds the same line on its own, for a binding it is handed over a graph the
/// graph match would have declined: a bias candidate serves the packed graph and not the same
/// graph with head-major operands, whose strides its body would ignore.
TEST_P(TestAttentionDenseBiasMatch, ABiasCandidateServesPackedOperandsOnly)
{
    const Graph packed(arch(), withBias({BATCH, HEADS, SEQ, SEQ}));
    const auto bound = packed.match();
    ASSERT_TRUE(bound.has_value());
    auto headMajor = withBias({BATCH, HEADS, SEQ, SEQ});
    headMajor.setEveryLayout(SdpaLayout::BHSD);
    const Graph strided(arch(), headMajor);

    auto biasKernel = makeKernel(arch(), baseGraph());
    biasKernel.metadata[std::string("use_additive_bias")] = int64_t{1};
    const auto serves = [&](const Graph& graph) {
        return hipdnn_plugin_sdk::ingestor::KernelMatcherRegistry::resolve(
            std::string(arch().kernelMatchSymbol))(graph.context(), *bound, biasKernel);
    };
    EXPECT_TRUE(serves(packed));
    EXPECT_FALSE(serves(strided));
}

/// kernel_match reads the bias flag from the binding instead of assuming one; a binding
/// that lacks it (a renamed token) is refused rather than read as "no bias".
TEST_P(TestAttentionDenseBiasMatch, RefusesABindingWithoutTheBiasFlag)
{
    const Graph graph(arch(), GraphSpec{});
    auto bound = graph.match();
    ASSERT_TRUE(bound.has_value());
    auto plainKernel = makeKernel(arch(), baseGraph());
    plainKernel.metadata[std::string("use_additive_bias")] = int64_t{0};
    const auto kernelMatches = [&](const BoundTokens& binding, const KernelDefinition& kernel) {
        return hipdnn_plugin_sdk::ingestor::KernelMatcherRegistry::resolve(
            std::string(arch().kernelMatchSymbol))(graph.context(), binding, kernel);
    };
    ASSERT_TRUE(kernelMatches(*bound, plainKernel));

    bound->erase(std::string(arch().tokenPrefix) + ".bias");
    EXPECT_FALSE(kernelMatches(*bound, plainKernel));

    // A legacy record carries no use_additive_bias field at all. Without the token it is
    // refused as well, rather than the pair of absences reading as "no bias on either side".
    auto legacyKernel = makeKernel(arch(), baseGraph());
    legacyKernel.metadata.erase(std::string("use_additive_bias"));
    EXPECT_FALSE(kernelMatches(*bound, legacyKernel));
}

INSTANTIATE_TEST_SUITE_P(,
                         TestAttentionDenseBiasMatch,
                         ::testing::ValuesIn(biasServingArches()),
                         attentionDenseArchName);

} // namespace hip_kernel_provider::kernel_ingestor_engine::testing

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
