// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// Redundant with the CMake gate on purpose; see FlydslSdpaRdnaNative.cpp.
#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_FLYDSL)

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/sdpa_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>

#include "compilation/ICompiledProgram.hpp"
#include "compilation/IRunnableKernel.hpp"
#include "compilation/KpackKernelLoader.hpp"
#include "compilation/KpackModuleCache.hpp"
#include "core/Handle.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaHeadPad.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaRdnaCommon.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaRdnaTestGraphs.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaRngDump.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestFlydslSdpaHeadPad.cpp
 * @brief Head dims off 8 on the multiple-of-8 objects (FlydslSdpaHeadPad.hpp): which graphs are
 *        padded, the padded graph, the workspace plan, and that every other graph reaches the
 *        engine's own functions and handler untouched. The device cases are the engines'
 *        (TestFlydslSdpaRdnaEngine.cpp, TestFlydslSdpaCdnaEngine.cpp).
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_flatbuffers_sdk::data_objects::GetGraph;
using hipdnn_flatbuffers_sdk::data_objects::Graph;
using hipdnn_flatbuffers_sdk::data_objects::GraphT;
using hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT;
using hipdnn_plugin_sdk::ingestor::BoundTokens;
using hipdnn_plugin_sdk::ingestor::IKernelDispatchHandler;
using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::MatchContext;
using hipdnn_plugin_sdk::ingestor::PreparedDispatch;

// Restated rather than shared with the pack, as TestFlydslSdpaCdnaEngine.cpp does.
constexpr PackSymbols FLYDSL_SDPA_CDNA{"hipkernel:flydsl_sdpa_cdna",
                                       "hipkernel.flydsl_sdpa_cdna.graph_match",
                                       "",
                                       "hipkernel.flydsl_sdpa_cdna.kernel_match",
                                       "hipkernel.flydsl_sdpa_cdna.score",
                                       "hipkernel.flydsl_sdpa_cdna.dispatch",
                                       "flydsl_sdpa_cdna.q.uid",
                                       "flydsl_sdpa_cdna.k.uid",
                                       "flydsl_sdpa_cdna.o.uid"};

/// A compact graph at @p headDim (V @p headDimV): every row pitch the head dim itself.
SdpaGraphSpec compactSpec(int64_t headDim, std::optional<int64_t> headDimV = std::nullopt)
{
    SdpaGraphSpec spec;
    spec.dataType = DataType::HALF;
    spec.batch = 2;
    spec.heads = 4;
    spec.kvHeads = 2;
    spec.seqLenQ = 37;
    spec.seqLenKv = 61;
    spec.headDim = headDim;
    spec.valueHeadDim = headDimV;
    spec.stats = SdpaStats::LSE;
    return spec;
}

const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& tensorOf(const MatchContext& context,
                                                                       int64_t uid)
{
    const auto* tensor = flydsl_sdpa::findTensor(context, uid);
    EXPECT_NE(tensor, nullptr) << uid;
    return *tensor;
}

std::vector<int64_t> dimsOf(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& tensor)
{
    return {tensor.dims()->begin(), tensor.dims()->end()};
}

std::vector<int64_t> stridesOf(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& tensor)
{
    return {tensor.strides()->begin(), tensor.strides()->end()};
}

TEST(TestFlydslSdpaHeadPad, PadsExactlyTheGraphsWithAHeadDimOffEight)
{
    for(const int64_t headDim : {8, 16, 64, 128, 256})
    {
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(compactSpec(headDim)));
        EXPECT_FALSE(flydsl_sdpa::needsHeadPad(fixture.context())) << headDim;
    }
    for(const int64_t headDim : {1, 7, 12, 23, 241, 257})
    {
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(compactSpec(headDim)));
        EXPECT_TRUE(flydsl_sdpa::needsHeadPad(fixture.context())) << headDim;
    }
    // V's head dim alone, either way round.
    const GraphFixture valueOdd(buildFlydslSdpaRdnaGraph(compactSpec(64, 37)));
    EXPECT_TRUE(flydsl_sdpa::needsHeadPad(valueOdd.context()));
    const GraphFixture queryOdd(buildFlydslSdpaRdnaGraph(compactSpec(37, 64)));
    EXPECT_TRUE(flydsl_sdpa::needsHeadPad(queryOdd.context()));
}

// The next multiple of 8, but 225-255 to 256, where the exact 256 objects serve (gfx12's aiw
// drops only there past 224).
TEST(TestFlydslSdpaHeadPad, PadsToTheNextMultipleOfEightOrTo256)
{
    EXPECT_EQ(flydsl_sdpa::headPadWidth(1), 8);
    EXPECT_EQ(flydsl_sdpa::headPadWidth(7), 8);
    EXPECT_EQ(flydsl_sdpa::headPadWidth(113), 120);
    EXPECT_EQ(flydsl_sdpa::headPadWidth(217), 224);
    EXPECT_EQ(flydsl_sdpa::headPadWidth(225), 256);
    EXPECT_EQ(flydsl_sdpa::headPadWidth(241), 256);
    EXPECT_EQ(flydsl_sdpa::headPadWidth(255), 256);
    EXPECT_EQ(flydsl_sdpa::headPadWidth(257), 264);
}

TEST(TestFlydslSdpaHeadPad, PadsQKVAndOAndNothingElse)
{
    auto spec = compactSpec(37, 23);
    spec.withBias = true;
    spec.biasDataType = DataType::HALF;
    spec.biasDims = {spec.batch, spec.heads, spec.seqLenQ, spec.seqLenKv};
    spec.scale = 0.3F;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    const auto padded = flydsl_sdpa::buildHeadPadGraph(fixture.context());
    ASSERT_NE(padded, nullptr);
    const auto context = padded->contextFor(fixture.context());

    // Q and K 40 wide, V and O 24; each contiguous BSHD, declaring 16-byte alignment.
    const auto expectPadded = [&](int64_t uid, int64_t heads, int64_t sequence, int64_t width) {
        const auto& tensor = tensorOf(context, uid);
        EXPECT_EQ(dimsOf(tensor), (std::vector<int64_t>{spec.batch, heads, sequence, width}))
            << uid;
        EXPECT_EQ(stridesOf(tensor),
                  (std::vector<int64_t>{sequence * heads * width, width, heads * width, 1}))
            << uid;
        EXPECT_EQ(tensor.alignment(), 16) << uid;
        EXPECT_EQ(tensor.data_type(), DataType::HALF) << uid;
    };
    expectPadded(FLYDSL_SDPA_RDNA_Q_UID, spec.heads, spec.seqLenQ, 40);
    expectPadded(FLYDSL_SDPA_RDNA_K_UID, spec.kvHeads, spec.seqLenKv, 40);
    expectPadded(FLYDSL_SDPA_RDNA_V_UID, spec.kvHeads, spec.seqLenKv, 24);
    expectPadded(FLYDSL_SDPA_RDNA_O_UID, spec.heads, spec.seqLenQ, 24);

    // The bias and the LSE as the graph has them; the scale the graph's own.
    for(const int64_t uid : {FLYDSL_SDPA_RDNA_BIAS_UID, FLYDSL_SDPA_RDNA_STATS_UID})
    {
        const auto& before = tensorOf(fixture.context(), uid);
        const auto& after = tensorOf(context, uid);
        EXPECT_EQ(dimsOf(after), dimsOf(before)) << uid;
        EXPECT_EQ(stridesOf(after), stridesOf(before)) << uid;
        EXPECT_EQ(after.alignment(), before.alignment()) << uid;
    }
    EXPECT_EQ(context.graph.getTensorMap().size(), fixture.context().graph.getTensorMap().size());
    const auto* attributes = flydsl_sdpa::sdpaNode(context);
    const auto* original = flydsl_sdpa::sdpaNode(fixture.context());
    ASSERT_NE(attributes, nullptr);
    ASSERT_NE(original, nullptr);
    EXPECT_EQ(attributes->attn_scale_value().has_value(), original->attn_scale_value().has_value());
    EXPECT_EQ(attributes->attn_scale_value().value_or(-1.0F),
              original->attn_scale_value().value_or(-1.0F));
    EXPECT_EQ(attributes->q_tensor_uid(), original->q_tensor_uid());
    EXPECT_EQ(attributes->o_tensor_uid(), original->o_tensor_uid());
    EXPECT_FALSE(flydsl_sdpa::needsHeadPad(context));
}

TEST(TestFlydslSdpaHeadPad, PacksTheCopiesTokenMajorThroughTheSameTables)
{
    auto spec = compactSpec(53);
    setPacked(spec, {37, 11}, {61, 29});
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    const auto padded = flydsl_sdpa::buildHeadPadGraph(fixture.context());
    ASSERT_NE(padded, nullptr);
    const auto context = padded->contextFor(fixture.context());
    for(const auto& [uid, heads] : {std::pair<int64_t, int64_t>{FLYDSL_SDPA_RDNA_Q_UID, 4},
                                    {FLYDSL_SDPA_RDNA_K_UID, 2},
                                    {FLYDSL_SDPA_RDNA_O_UID, 4}})
    {
        const auto& before = tensorOf(fixture.context(), uid);
        const auto& after = tensorOf(context, uid);
        EXPECT_EQ(after.ragged_offset_tensor_uid(), before.ragged_offset_tensor_uid()) << uid;
        // Offsets still count tokens: the multiplier is the new sequence stride.
        EXPECT_EQ(after.ragged_offset_multiplier(), heads * 56) << uid;
        EXPECT_EQ(after.strides()->Get(2), heads * 56) << uid;
    }
}

// A packed one-token sequence keeps the real token stride instead of the extent-1 zero every
// other axis gets: the copy's source and destination rows would otherwise collapse every
// sequence onto token 0.
TEST(TestFlydslSdpaHeadPad, KeepsThePackedTokenStrideForAOneTokenSequence)
{
    auto spec = compactSpec(7);
    spec.seqLenQ = 1;
    spec.seqLenKv = 1;
    setPacked(spec, {1, 1}, {1, 1});
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    const auto padded = flydsl_sdpa::buildHeadPadGraph(fixture.context());
    ASSERT_NE(padded, nullptr);
    const auto plan = flydsl_sdpa::headPadPlan(fixture.context(), *padded, 0);
    ASSERT_EQ(plan.inputs.size(), 3U);
    EXPECT_EQ(plan.inputs[0].uid, FLYDSL_SDPA_RDNA_Q_UID);
    EXPECT_EQ(plan.inputs[0].strideSequence, spec.heads * spec.headDim);
    EXPECT_EQ(plan.inputs[1].uid, FLYDSL_SDPA_RDNA_K_UID);
    EXPECT_EQ(plan.inputs[1].strideSequence, spec.kvHeads * spec.headDim);
    EXPECT_EQ(plan.inputs[2].uid, FLYDSL_SDPA_RDNA_V_UID);
    EXPECT_EQ(plan.inputs[2].strideSequence, spec.kvHeads * spec.headDim);
    EXPECT_EQ(plan.output.strideSequence, spec.heads * spec.headDim);
}

// A packed one-token sequence whose token stride is zero cannot be addressed: the copy has
// nothing to tell one sequence's row from another's.
TEST(TestFlydslSdpaHeadPad, DeclinesAPackedOneTokenSequenceWithAZeroStride)
{
    auto spec = compactSpec(7);
    spec.seqLenQ = 1;
    spec.seqLenKv = 1;
    setPacked(spec, {1, 1}, {1, 1});
    spec.querySequenceStride = 0;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    EXPECT_EQ(flydsl_sdpa::buildHeadPadGraph(fixture.context()), nullptr);
}

TEST(TestFlydslSdpaHeadPad, DeclinesOperandsTheCopyCannotRead)
{
    {
        SCOPED_TRACE("Q's head-dim stride other than 1");
        auto spec = compactSpec(37);
        spec.queryHeadDimStride = 2;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        EXPECT_EQ(flydsl_sdpa::buildHeadPadGraph(fixture.context()), nullptr);
    }
    {
        SCOPED_TRACE("Q virtual");
        auto spec = compactSpec(37);
        spec.virtualTensors = {FLYDSL_SDPA_RDNA_Q_UID};
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        EXPECT_EQ(flydsl_sdpa::buildHeadPadGraph(fixture.context()), nullptr);
    }
    {
        SCOPED_TRACE("O's rows overlapping");
        auto spec = compactSpec(37);
        spec.outputSequenceStride = 5;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        EXPECT_EQ(flydsl_sdpa::buildHeadPadGraph(fixture.context()), nullptr);
    }
    {
        SCOPED_TRACE("packed offsets with non-positive multiplier");
        auto spec = compactSpec(37);
        setPacked(spec, {37, 11}, {61, 29});
        spec.raggedMultiplierOf[FLYDSL_SDPA_RDNA_Q_UID] = 0;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        EXPECT_EQ(flydsl_sdpa::buildHeadPadGraph(fixture.context()), nullptr);
    }
    {
        SCOPED_TRACE("served: a gap past the head dim");
        auto spec = compactSpec(37);
        spec.querySequenceStride = spec.heads * 37 + 3;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        EXPECT_NE(flydsl_sdpa::buildHeadPadGraph(fixture.context()), nullptr);
    }
}

/// @p spec's graph with K bound to Q's tensor (self-attention over one packed tensor), and V
/// packed through Q's table, as K now is: K and V share one table, as the kernels require.
flatbuffers::FlatBufferBuilder withKeyAsQuery(const SdpaGraphSpec& spec)
{
    const auto built = buildFlydslSdpaRdnaGraph(spec);
    const std::unique_ptr<hipdnn_flatbuffers_sdk::data_objects::GraphT> graph(
        hipdnn_flatbuffers_sdk::data_objects::GetGraph(built.GetBufferPointer())->UnPack());
    auto* sdpa = graph->nodes.front()->attributes.AsSdpaAttributes();
    EXPECT_NE(sdpa, nullptr);
    if(sdpa != nullptr)
    {
        sdpa->k_tensor_uid = sdpa->q_tensor_uid;
        decltype(hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT::ragged_offset_tensor_uid)
            queryTable{};
        for(const auto& tensor : graph->tensors)
        {
            if(tensor != nullptr && tensor->uid == sdpa->q_tensor_uid)
            {
                queryTable = tensor->ragged_offset_tensor_uid;
            }
        }
        for(const auto& tensor : graph->tensors)
        {
            if(tensor != nullptr && tensor->uid == sdpa->v_tensor_uid)
            {
                tensor->ragged_offset_tensor_uid = queryTable;
            }
        }
    }
    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(hipdnn_flatbuffers_sdk::data_objects::Graph::Pack(builder, graph.get()));
    return builder;
}

using hipdnn_flatbuffers_sdk::data_objects::SdpaAttributesT;
using hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT;

/// @p spec's graph with tensor @p uid changed by @p edit.
flatbuffers::FlatBufferBuilder withTensorEdit(const SdpaGraphSpec& spec,
                                              int64_t uid,
                                              const std::function<void(TensorAttributesT&)>& edit)
{
    const auto built = buildFlydslSdpaRdnaGraph(spec);
    const std::unique_ptr<hipdnn_flatbuffers_sdk::data_objects::GraphT> graph(
        hipdnn_flatbuffers_sdk::data_objects::GetGraph(built.GetBufferPointer())->UnPack());
    bool found = false;
    for(const auto& tensor : graph->tensors)
    {
        if(tensor != nullptr && tensor->uid == uid)
        {
            edit(*tensor);
            found = true;
        }
    }
    EXPECT_TRUE(found) << uid;
    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(hipdnn_flatbuffers_sdk::data_objects::Graph::Pack(builder, graph.get()));
    return builder;
}

/// @p spec's graph with its SDPA node's attributes changed by @p edit.
flatbuffers::FlatBufferBuilder withSdpaEdit(const SdpaGraphSpec& spec,
                                            const std::function<void(SdpaAttributesT&)>& edit)
{
    const auto built = buildFlydslSdpaRdnaGraph(spec);
    const std::unique_ptr<hipdnn_flatbuffers_sdk::data_objects::GraphT> graph(
        hipdnn_flatbuffers_sdk::data_objects::GetGraph(built.GetBufferPointer())->UnPack());
    auto* sdpa = graph->nodes.front()->attributes.AsSdpaAttributes();
    EXPECT_NE(sdpa, nullptr);
    if(sdpa != nullptr)
    {
        edit(*sdpa);
    }
    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(hipdnn_flatbuffers_sdk::data_objects::Graph::Pack(builder, graph.get()));
    return builder;
}

// The copies read a packed tensor's sequences for its role's lengths (seq_len_q for Q and O,
// seq_len_kv for K and V): one tensor bound as both Q and K, with lengths that differ, has no
// one set of sequences to copy, so it declines; without lengths it is copied through its table.
TEST(TestFlydslSdpaHeadPad, DeclinesATensorInTwoRolesWithDifferentLengths)
{
    auto spec = compactSpec(37);
    spec.seqLenKv = spec.seqLenQ;
    spec.kvHeads = spec.heads;
    setPacked(spec, {37, 11}, {37, 11});
    {
        SCOPED_TRACE("control: no lengths");
        const GraphFixture fixture(withKeyAsQuery(spec));
        EXPECT_NE(flydsl_sdpa::buildHeadPadGraph(fixture.context()), nullptr);
    }
    setPadding(spec, {30, 11}, {37, 5});
    const GraphFixture fixture(withKeyAsQuery(spec));
    EXPECT_EQ(flydsl_sdpa::buildHeadPadGraph(fixture.context()), nullptr);
}

// The copies read the lengths the attention kernels read: the binding their matchers take,
// servablePackedVarlenWithLengths(), on the graph as given. Q and O its query lengths, unless
// they are Q's own table (seq_len_kv alone), K and V its key lengths. A side with lengths is
// rebased (its copies' workspace side compact), a side without keeps its table; the LSE is
// copied out only when Q is rebased.
TEST(TestFlydslSdpaHeadPad, CopiesReadTheLengthBindingTheKernelsRead)
{
    struct Case
    {
        const char* name;
        bool lengths;
        bool omitSeqLenQ;
        int64_t query;
        int64_t key;
        bool queryRebased;
        bool keyRebased;
    };
    for(const auto& form : {Case{"both lengths",
                                 true,
                                 false,
                                 FLYDSL_SDPA_RDNA_SEQ_LEN_Q_UID,
                                 FLYDSL_SDPA_RDNA_SEQ_LEN_KV_UID,
                                 true,
                                 true},
                            Case{"seq_len_kv alone",
                                 true,
                                 true,
                                 flydsl_sdpa::NO_SEQ_LEN,
                                 FLYDSL_SDPA_RDNA_SEQ_LEN_KV_UID,
                                 false,
                                 true},
                            Case{"no lengths",
                                 false,
                                 false,
                                 flydsl_sdpa::NO_SEQ_LEN,
                                 flydsl_sdpa::NO_SEQ_LEN,
                                 false,
                                 false}})
    {
        SCOPED_TRACE(form.name);
        auto spec = compactSpec(53);
        setPacked(spec, {37, 11}, {61, 29});
        if(form.lengths)
        {
            setPadding(spec, {30, 11}, {50, 5});
            spec.omitSeqLenQ = form.omitSeqLenQ;
        }
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto padded = flydsl_sdpa::buildHeadPadGraph(fixture.context());
        ASSERT_NE(padded, nullptr);
        const auto plan = flydsl_sdpa::headPadPlan(fixture.context(), *padded, 0);
        ASSERT_EQ(plan.inputs.size(), 3U);
        EXPECT_EQ(plan.inputs[0].uid, FLYDSL_SDPA_RDNA_Q_UID);
        EXPECT_EQ(plan.inputs[0].lengths, form.query);
        EXPECT_EQ(plan.inputs[1].lengths, form.key);
        EXPECT_EQ(plan.inputs[2].lengths, form.key);
        EXPECT_EQ(plan.output.lengths, form.query);
        const auto compact = [](bool rebased, int32_t side) { return rebased ? side : 0; };
        EXPECT_EQ(plan.inputs[0].compact,
                  compact(form.queryRebased, flydsl_sdpa::HEAD_PAD_COMPACT_DESTINATION));
        EXPECT_EQ(plan.inputs[1].compact,
                  compact(form.keyRebased, flydsl_sdpa::HEAD_PAD_COMPACT_DESTINATION));
        EXPECT_EQ(plan.inputs[2].compact,
                  compact(form.keyRebased, flydsl_sdpa::HEAD_PAD_COMPACT_DESTINATION));
        EXPECT_EQ(plan.output.compact,
                  compact(form.queryRebased, flydsl_sdpa::HEAD_PAD_COMPACT_SOURCE));
        EXPECT_EQ(plan.tables.size(),
                  static_cast<size_t>(form.queryRebased) + static_cast<size_t>(form.keyRebased));
    }
}

/// @p spec's graph with one tensor's head dim set to @p headDim, its strides contiguous BSHD at
/// that width: a graph the frontend would reject, as a native criterion must still judge.
flatbuffers::FlatBufferBuilder withHeadDim(const SdpaGraphSpec& spec, int64_t uid, int64_t headDim)
{
    const auto built = buildFlydslSdpaRdnaGraph(spec);
    const std::unique_ptr<hipdnn_flatbuffers_sdk::data_objects::GraphT> graph(
        hipdnn_flatbuffers_sdk::data_objects::GetGraph(built.GetBufferPointer())->UnPack());
    for(const auto& tensor : graph->tensors)
    {
        if(tensor != nullptr && tensor->uid == uid)
        {
            const int64_t heads = tensor->dims.at(1);
            const int64_t sequence = tensor->dims.at(2);
            tensor->dims.at(3) = headDim;
            tensor->strides = {sequence * heads * headDim, headDim, heads * headDim, 1};
        }
    }
    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(hipdnn_flatbuffers_sdk::data_objects::Graph::Pack(builder, graph.get()));
    return builder;
}

// K must have Q's head dim and O V's, as the engines' own graph match requires. Padding writes
// one width over each pair, so a mismatch inside one multiple of 8 must be declined before it:
// padded, it would match, and the copies would drop K's columns or read past O's.
TEST(TestFlydslSdpaHeadPad, DeclinesAHeadDimMismatchWithinOneMultipleOfEight)
{
    struct Mismatch
    {
        const char* name;
        int64_t headDim;
        int64_t valueHeadDim;
        int64_t uid;
        int64_t width;
    };
    for(const auto& mismatch : {Mismatch{"K 5 under Q 7", 7, 8, FLYDSL_SDPA_RDNA_K_UID, 5},
                                Mismatch{"O 9 over V 7", 8, 7, FLYDSL_SDPA_RDNA_O_UID, 9},
                                Mismatch{"O 6 under V 7", 8, 7, FLYDSL_SDPA_RDNA_O_UID, 6}})
    {
        SCOPED_TRACE(mismatch.name);
        const auto spec = compactSpec(mismatch.headDim, mismatch.valueHeadDim);
        const GraphFixture fixture(withHeadDim(spec, mismatch.uid, mismatch.width));
        EXPECT_TRUE(flydsl_sdpa::needsHeadPad(fixture.context()));
        EXPECT_EQ(flydsl_sdpa::buildHeadPadGraph(fixture.context()), nullptr);
        EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_RDNA, fixture.context()).has_value());
        EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_AIW, fixture.context()).has_value());
        EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_CDNA, fixture.context()).has_value());

        // Control: the same graph with the pair's dims equal is padded and served.
        const auto same
            = mismatch.uid == FLYDSL_SDPA_RDNA_K_UID ? mismatch.headDim : mismatch.valueHeadDim;
        const GraphFixture control(withHeadDim(spec, mismatch.uid, same));
        EXPECT_NE(flydsl_sdpa::buildHeadPadGraph(control.context()), nullptr);
        EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_RDNA, control.context()).has_value());
    }
}

// Every engine that pads serves the AOTriton form, which its graph match declines unpadded:
// the RDNA prefill and aiw engines the width, the CDNA one the width and the pitch.
TEST(TestFlydslSdpaHeadPad, TheEnginesServeTheCompactOddForm)
{
    for(const int64_t headDim : {7, 23, 241})
    {
        SCOPED_TRACE("head_dim " + std::to_string(headDim));
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(compactSpec(headDim)));
        EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_RDNA, fixture.context()).has_value());
        EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_AIW, fixture.context()).has_value());
        EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_CDNA, fixture.context()).has_value());
    }
}

// ---------------------------------------------------------------------------
// Routing: every graph with both head dims multiples of 8 reaches the engine's own functions
// with its own context, tokens and kernel, and its own handler's workspace, prepared dispatch
// and launch.
// ---------------------------------------------------------------------------

/// What the stand-in engine functions saw last.
struct Seen
{
    const MatchContext* context = nullptr;
    int64_t headDim = 0;
    int calls = 0;
};

Seen& seen()
{
    static Seen s_seen;
    return s_seen;
}

void record(const MatchContext& context)
{
    auto& s = seen();
    s.context = &context;
    const auto* attributes = flydsl_sdpa::sdpaNode(context);
    s.headDim = attributes == nullptr
                    ? -1
                    : flydsl_sdpa::findTensor(context, attributes->q_tensor_uid())->dims()->Get(3);
    ++s.calls;
}

std::optional<BoundTokens> standInGraphMatch(const MatchContext& context)
{
    record(context);
    return BoundTokens{{"token", int64_t{7}}};
}

bool standInKernelMatch(const MatchContext& context,
                        const BoundTokens& /*bound*/,
                        const KernelDefinition& /*kernel*/)
{
    record(context);
    return true;
}

double standInScore(const MatchContext& context,
                    const BoundTokens& /*bound*/,
                    const KernelDefinition& /*kernel*/)
{
    record(context);
    return 42.0;
}

using StandInPadded
    = flydsl_sdpa::HeadPadMatchers<&standInGraphMatch, &standInKernelMatch, &standInScore>;

class StandInPrepared : public PreparedDispatch
{
};

/// The engine's handler, recording what reaches it.
class StandInHandler : public IKernelDispatchHandler<Handle>
{
public:
    size_t workspaceBytes(const MatchContext& context,
                          const BoundTokens& /*bound*/,
                          const KernelDefinition& /*kernel*/) const override
    {
        record(context);
        return INNER_BYTES;
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& context,
                                              const BoundTokens& /*bound*/,
                                              const KernelDefinition& /*kernel*/) const override
    {
        record(context);
        return std::make_unique<StandInPrepared>();
    }

    void launch(const Handle& /*handle*/,
                const PreparedDispatch& prepared,
                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                uint32_t numDeviceBuffers,
                void* workspace) const override
    {
        launchedWith = &prepared;
        buffersSeen = deviceBuffers;
        countSeen = numDeviceBuffers;
        workspaceSeen = workspace;
        buffersCopy.assign(deviceBuffers, deviceBuffers + numDeviceBuffers);
        if(onLaunch)
        {
            onLaunch(deviceBuffers, numDeviceBuffers, workspace);
        }
    }

    static constexpr size_t INNER_BYTES = 123;
    mutable const PreparedDispatch* launchedWith = nullptr;
    mutable const hipdnnPluginDeviceBuffer_t* buffersSeen = nullptr;
    mutable uint32_t countSeen = 0;
    mutable void* workspaceSeen = nullptr;
    /// The buffers of the last launch, by value (the caller's array may be a temporary).
    mutable std::vector<hipdnnPluginDeviceBuffer_t> buffersCopy;
    /// Run inside launch(), when set.
    std::function<void(const hipdnnPluginDeviceBuffer_t*, uint32_t, void*)> onLaunch;
};

TEST(TestFlydslSdpaHeadPad, AGraphOnMultiplesOfEightReachesTheEngineUntouched)
{
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(compactSpec(64)));
    const auto context = fixture.context();
    const KernelDefinition kernel{};
    const BoundTokens bound{{"token", int64_t{1}}};

    seen() = {};
    EXPECT_TRUE(StandInPadded::graphMatches(context).has_value());
    EXPECT_EQ(seen().context, &context);
    EXPECT_TRUE(StandInPadded::kernelMatches(context, bound, kernel));
    EXPECT_EQ(seen().context, &context);
    EXPECT_EQ(StandInPadded::score(context, bound, kernel), 42.0);
    EXPECT_EQ(seen().context, &context);
    EXPECT_EQ(seen().calls, 3);

    compilation::KpackModuleCache cache;
    const compilation::KpackKernelLoader loader(cache);
    const StandInHandler inner;
    const flydsl_sdpa::HeadPadDispatchHandler handler(inner, loader);
    EXPECT_EQ(handler.workspaceBytes(context, bound, kernel), StandInHandler::INNER_BYTES);
    EXPECT_EQ(seen().context, &context);
    const auto prepared = handler.prepare(context, bound, kernel);
    EXPECT_EQ(seen().context, &context);
    ASSERT_NE(dynamic_cast<const StandInPrepared*>(prepared.get()), nullptr)
        << "the engine's own prepared dispatch, not a padded one";

    const std::array<hipdnnPluginDeviceBuffer_t, 2> buffers{
        {{FLYDSL_SDPA_RDNA_Q_UID, nullptr}, {FLYDSL_SDPA_RDNA_O_UID, nullptr}}};
    int workspace = 0;
    const Handle handle;
    handler.launch(handle, *prepared, buffers.data(), 2, &workspace);
    EXPECT_EQ(inner.launchedWith, prepared.get());
    EXPECT_EQ(inner.buffersSeen, buffers.data()) << "the caller's buffers, not a copy";
    EXPECT_EQ(inner.countSeen, 2U);
    EXPECT_EQ(inner.workspaceSeen, &workspace);
}

TEST(TestFlydslSdpaHeadPad, AGraphOffEightReachesTheEnginePadded)
{
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(compactSpec(37)));
    const auto context = fixture.context();
    const BoundTokens bound;

    seen() = {};
    EXPECT_TRUE(StandInPadded::graphMatches(context).has_value());
    EXPECT_NE(seen().context, &context);
    EXPECT_EQ(seen().headDim, 40);
    EXPECT_EQ(StandInPadded::score(context, bound, KernelDefinition{}), 42.0);
    EXPECT_EQ(seen().headDim, 40);
    // A candidate whose shard ships no padding copy declines, whatever the engine says.
    seen() = {};
    EXPECT_FALSE(StandInPadded::kernelMatches(context, bound, KernelDefinition{}));
    EXPECT_EQ(seen().calls, 0);

    // The copies first, each 256-byte aligned, then the engine's own workspace at the end.
    compilation::KpackModuleCache cache;
    const compilation::KpackKernelLoader loader(cache);
    const StandInHandler inner;
    const flydsl_sdpa::HeadPadDispatchHandler handler(inner, loader);
    const auto padded = flydsl_sdpa::buildHeadPadGraph(context);
    ASSERT_NE(padded, nullptr);
    const auto plan = flydsl_sdpa::headPadPlan(context, *padded, StandInHandler::INNER_BYTES);
    ASSERT_EQ(plan.inputs.size(), 3U);
    const size_t q = size_t{2} * 37 * 4 * 40 * 2;
    const size_t kv = size_t{2} * 61 * 2 * 40 * 2;
    EXPECT_EQ(plan.inputs[0].offset, 0U);
    EXPECT_EQ(plan.inputs[0].bytes, q);
    EXPECT_EQ(plan.inputs[1].offset, flydsl_sdpa::headPadAlignUp(q));
    EXPECT_EQ(plan.inputs[1].bytes, kv);
    EXPECT_EQ(plan.inputs[2].bytes, kv);
    EXPECT_EQ(plan.output.bytes, q);
    EXPECT_EQ(plan.output.offset % 256, 0U);
    EXPECT_GE(plan.innerOffset, plan.output.offset + plan.output.bytes);
    EXPECT_EQ(plan.totalBytes, plan.innerOffset + StandInHandler::INNER_BYTES);
    EXPECT_EQ(handler.workspaceBytes(context, bound, KernelDefinition{}), plan.totalBytes);
    // The copy moves the head dim and zeroes the rest, one thread per 8-unit chunk of each
    // destination row; O's copy back moves only the head dim.
    EXPECT_EQ(plan.inputs[0].units, 37);
    EXPECT_EQ(plan.inputs[0].paddedUnits, 40);
    EXPECT_EQ(plan.inputs[0].planeThreads, int64_t{37} * 5);
    EXPECT_EQ(plan.output.planeThreads, int64_t{37} * 5);
    // The grid is (grid_x, heads, batch): Q's 37 * 5 threads at 128 to a workgroup, its 4 heads
    // down y and its 2 batches down z; K's 61 * 5 threads, 2 heads and 2 batches.
    const auto queryGrid = flydsl_sdpa::headPadCopyGrid(plan.inputs[0], 128);
    EXPECT_EQ(queryGrid.x, 2);
    EXPECT_EQ(queryGrid.y, 4);
    EXPECT_EQ(queryGrid.z, 2);
    const auto keyGrid = flydsl_sdpa::headPadCopyGrid(plan.inputs[1], 128);
    EXPECT_EQ(keyGrid.x, 3);
    EXPECT_EQ(keyGrid.y, 2);
    EXPECT_EQ(keyGrid.z, 2);
}

TEST(TestFlydslSdpaHeadPad, CopiesF32AsTwoUnitsPerElement)
{
    auto spec = compactSpec(7);
    spec.dataType = DataType::FLOAT;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    const auto padded = flydsl_sdpa::buildHeadPadGraph(fixture.context());
    ASSERT_NE(padded, nullptr);
    const auto plan = flydsl_sdpa::headPadPlan(fixture.context(), *padded, 0);
    EXPECT_EQ(plan.inputs[0].units, 14);
    EXPECT_EQ(plan.inputs[0].paddedUnits, 16);
    EXPECT_EQ(plan.inputs[0].strideSequence, int64_t{2} * spec.heads * 7);
    EXPECT_EQ(plan.inputs[0].padded.sequence, int64_t{2} * spec.heads * 8);
    EXPECT_EQ(plan.inputs[0].bytes, size_t{2} * 37 * 4 * 8 * 4);
}

// ---------------------------------------------------------------------------
// Rebasing: a packed operand whose sequences the graph gives lengths for goes through a compact
// token table in the workspace, whatever origins the graph's table holds.
// ---------------------------------------------------------------------------

/// A packed graph at head dim 61 with per-batch lengths: both (cuDNN's form 2), or `seq_len_kv`
/// alone (form 3, PyTorch's seqused_k) when @p seqLenQ is false. K's and V's sequence extent is
/// @p seqLenKv.
SdpaGraphSpec rebaseSpec(int64_t heads, bool seqLenQ, int64_t seqLenKv = 61)
{
    auto spec = compactSpec(61);
    spec.heads = heads;
    spec.kvHeads = heads;
    spec.seqLenKv = seqLenKv;
    setPacked(spec, {37, 11}, {static_cast<int32_t>(seqLenKv), 29});
    setPadding(spec, {30, 11}, {static_cast<int32_t>(seqLenKv) - 11, 5});
    spec.omitSeqLenQ = !seqLenQ;
    return spec;
}

int64_t highestUid(const MatchContext& context)
{
    int64_t top = 0;
    for(const auto& entry : context.graph.getTensorMap())
    {
        top = std::max(top, entry.first);
    }
    return top;
}

int64_t raggedOf(const MatchContext& context, int64_t uid)
{
    return tensorOf(context, uid).ragged_offset_tensor_uid().value_or(-1);
}

void expectCompactTable(const MatchContext& context, const flydsl_sdpa::HeadPadTable& table)
{
    const auto& tensor = tensorOf(context, table.uid);
    EXPECT_EQ(dimsOf(tensor), (std::vector<int64_t>{table.batch + 1, 1, 1, 1})) << table.uid;
    EXPECT_EQ(stridesOf(tensor), (std::vector<int64_t>{1, 1, 1, 1})) << table.uid;
    EXPECT_EQ(tensor.data_type(), DataType::INT32) << table.uid;
    EXPECT_EQ(tensor.alignment(), 16) << table.uid;
    EXPECT_FALSE(tensor.virtual_()) << table.uid;
    EXPECT_FALSE(tensor.ragged_offset_tensor_uid().has_value()) << table.uid;
}

// Form 2 rebases Q, K, V and O (each side through a table of its own) and rewrites the LSE as a
// scratch tensor packed through Q's compact table; form 3 rebases K and V only and leaves Q, O
// and the LSE as the graph has them; a graph without lengths rebases nothing.
TEST(TestFlydslSdpaHeadPad, RebasesExactlyTheSidesWhoseLengthsTheGraphGives)
{
    constexpr int64_t HEADS = 4;
    constexpr int64_t Q_TABLE = FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID;
    constexpr int64_t KV_TABLE = FLYDSL_SDPA_RDNA_RAGGED_OFFSET_KV_UID;
    constexpr int64_t STATS = FLYDSL_SDPA_RDNA_STATS_UID;
    {
        SCOPED_TRACE("seq_len_q and seq_len_kv");
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(rebaseSpec(HEADS, true)));
        const auto context = fixture.context();
        const auto padded = flydsl_sdpa::buildHeadPadGraph(context);
        ASSERT_NE(padded, nullptr);
        const int64_t top = highestUid(context);
        ASSERT_EQ(padded->tables.size(), 2U);
        EXPECT_EQ(padded->tables[0].uid, top + 1);
        EXPECT_EQ(padded->tables[0].original, Q_TABLE);
        EXPECT_EQ(padded->tables[0].batch, 2);
        EXPECT_EQ(padded->tables[0].sequence, 37);
        EXPECT_EQ(padded->tables[1].uid, top + 2);
        EXPECT_EQ(padded->tables[1].original, KV_TABLE);
        EXPECT_EQ(padded->tables[1].batch, 2);
        EXPECT_EQ(padded->tables[1].sequence, 61);
        EXPECT_EQ(padded->rebased,
                  (std::set<int64_t>{FLYDSL_SDPA_RDNA_Q_UID,
                                     FLYDSL_SDPA_RDNA_K_UID,
                                     FLYDSL_SDPA_RDNA_V_UID,
                                     FLYDSL_SDPA_RDNA_O_UID}));
        const auto inner = padded->contextFor(context);
        EXPECT_EQ(inner.graph.getTensorMap().size(), context.graph.getTensorMap().size() + 2);
        expectCompactTable(inner, padded->tables[0]);
        expectCompactTable(inner, padded->tables[1]);
        // Q and O through Q's compact table, K and V through K's; multipliers still the padded
        // sequence strides, and the graph's own tables still there.
        for(const int64_t uid : {FLYDSL_SDPA_RDNA_Q_UID, FLYDSL_SDPA_RDNA_O_UID})
        {
            EXPECT_EQ(raggedOf(inner, uid), top + 1) << uid;
            EXPECT_EQ(tensorOf(inner, uid).ragged_offset_multiplier(), HEADS * 64) << uid;
        }
        for(const int64_t uid : {FLYDSL_SDPA_RDNA_K_UID, FLYDSL_SDPA_RDNA_V_UID})
        {
            EXPECT_EQ(raggedOf(inner, uid), top + 2) << uid;
            EXPECT_EQ(tensorOf(inner, uid).ragged_offset_multiplier(), HEADS * 64) << uid;
        }
        EXPECT_EQ(raggedOf(context, FLYDSL_SDPA_RDNA_Q_UID), Q_TABLE);
        EXPECT_NE(flydsl_sdpa::findTensor(inner, Q_TABLE), nullptr);
        EXPECT_NE(flydsl_sdpa::findTensor(inner, KV_TABLE), nullptr);
        // The LSE passes through untouched to the inner engine.
        const auto& beforeStats = tensorOf(context, STATS);
        const auto& stats = tensorOf(inner, STATS);
        EXPECT_EQ(dimsOf(stats), dimsOf(beforeStats));
        EXPECT_EQ(stridesOf(stats), stridesOf(beforeStats));
        EXPECT_EQ(raggedOf(inner, STATS), Q_TABLE);
        EXPECT_EQ(stats.ragged_offset_multiplier(), beforeStats.ragged_offset_multiplier());
        EXPECT_EQ(stats.alignment(), beforeStats.alignment());
        EXPECT_EQ(stats.data_type(), DataType::FLOAT);
    }
    {
        SCOPED_TRACE("seq_len_kv alone");
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(rebaseSpec(HEADS, false)));
        const auto context = fixture.context();
        const auto padded = flydsl_sdpa::buildHeadPadGraph(context);
        ASSERT_NE(padded, nullptr);
        const int64_t top = highestUid(context);
        ASSERT_EQ(padded->tables.size(), 1U);
        EXPECT_EQ(padded->tables[0].uid, top + 1);
        EXPECT_EQ(padded->tables[0].original, KV_TABLE);
        EXPECT_EQ(padded->tables[0].sequence, 61);
        EXPECT_EQ(padded->rebased,
                  (std::set<int64_t>{FLYDSL_SDPA_RDNA_K_UID, FLYDSL_SDPA_RDNA_V_UID}));
        const auto inner = padded->contextFor(context);
        expectCompactTable(inner, padded->tables[0]);
        for(const int64_t uid : {FLYDSL_SDPA_RDNA_K_UID, FLYDSL_SDPA_RDNA_V_UID})
        {
            EXPECT_EQ(raggedOf(inner, uid), top + 1) << uid;
        }
        // Q, O and the LSE keep Q's own table, and the LSE its strides.
        for(const int64_t uid : {FLYDSL_SDPA_RDNA_Q_UID, FLYDSL_SDPA_RDNA_O_UID, STATS})
        {
            EXPECT_EQ(raggedOf(inner, uid), Q_TABLE) << uid;
        }
        EXPECT_EQ(stridesOf(tensorOf(inner, STATS)), stridesOf(tensorOf(context, STATS)));
        EXPECT_EQ(tensorOf(inner, STATS).alignment(), tensorOf(context, STATS).alignment());
    }
    {
        SCOPED_TRACE("no lengths");
        auto spec = rebaseSpec(HEADS, true);
        spec.paddingMask = false;
        spec.seqLensQ.clear();
        spec.seqLensKv.clear();
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto context = fixture.context();
        const auto padded = flydsl_sdpa::buildHeadPadGraph(context);
        ASSERT_NE(padded, nullptr);
        EXPECT_TRUE(padded->tables.empty());
        EXPECT_TRUE(padded->rebased.empty());
        const auto inner = padded->contextFor(context);
        EXPECT_EQ(inner.graph.getTensorMap().size(), context.graph.getTensorMap().size());
        for(const int64_t uid : {FLYDSL_SDPA_RDNA_Q_UID,
                                 FLYDSL_SDPA_RDNA_O_UID,
                                 STATS,
                                 FLYDSL_SDPA_RDNA_K_UID,
                                 FLYDSL_SDPA_RDNA_V_UID})
        {
            EXPECT_EQ(raggedOf(inner, uid), raggedOf(context, uid)) << uid;
        }
    }
}

// Q and K sharing one table: one compact table when their sequence extents agree, two when they
// do not (each table is `[0, S, ..., B * S]` for its own S).
TEST(TestFlydslSdpaHeadPad, GivesQAndKSharingATableTablesOfTheirOwnWhenTheirSequencesDiffer)
{
    const auto sharedSpec = [](int64_t seqLenKv) {
        auto spec = rebaseSpec(2, true, seqLenKv);
        spec.raggedOffsetOf[FLYDSL_SDPA_RDNA_K_UID] = FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID;
        spec.raggedOffsetOf[FLYDSL_SDPA_RDNA_V_UID] = FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID;
        return spec;
    };
    {
        SCOPED_TRACE("equal extents");
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(sharedSpec(37)));
        const auto context = fixture.context();
        const auto padded = flydsl_sdpa::buildHeadPadGraph(context);
        ASSERT_NE(padded, nullptr);
        ASSERT_EQ(padded->tables.size(), 1U);
        const auto inner = padded->contextFor(context);
        for(const int64_t uid : {FLYDSL_SDPA_RDNA_Q_UID,
                                 FLYDSL_SDPA_RDNA_K_UID,
                                 FLYDSL_SDPA_RDNA_V_UID,
                                 FLYDSL_SDPA_RDNA_O_UID})
        {
            EXPECT_EQ(raggedOf(inner, uid), padded->tables[0].uid) << uid;
        }
        const auto plan = flydsl_sdpa::headPadPlan(context, *padded, 0);
        ASSERT_EQ(plan.inputs.size(), 3U);
        // One copy writes the table: the first through it, Q's.
        EXPECT_EQ(plan.inputs[0].tableIndex, 0);
        EXPECT_EQ(plan.inputs[1].tableIndex, -1);
        EXPECT_EQ(plan.inputs[2].tableIndex, -1);
        EXPECT_EQ(plan.output.tableIndex, -1);
    }
    {
        SCOPED_TRACE("different extents");
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(sharedSpec(61)));
        const auto context = fixture.context();
        const auto padded = flydsl_sdpa::buildHeadPadGraph(context);
        ASSERT_NE(padded, nullptr);
        ASSERT_EQ(padded->tables.size(), 2U);
        EXPECT_EQ(padded->tables[0].original, FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID);
        EXPECT_EQ(padded->tables[1].original, FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID);
        EXPECT_EQ(padded->tables[0].sequence, 37);
        EXPECT_EQ(padded->tables[1].sequence, 61);
        EXPECT_NE(padded->tables[0].uid, padded->tables[1].uid);
        const auto inner = padded->contextFor(context);
        EXPECT_EQ(raggedOf(inner, FLYDSL_SDPA_RDNA_Q_UID), padded->tables[0].uid);
        EXPECT_EQ(raggedOf(inner, FLYDSL_SDPA_RDNA_O_UID), padded->tables[0].uid);
        EXPECT_EQ(raggedOf(inner, FLYDSL_SDPA_RDNA_K_UID), padded->tables[1].uid);
        EXPECT_EQ(raggedOf(inner, FLYDSL_SDPA_RDNA_V_UID), padded->tables[1].uid);
        const auto plan = flydsl_sdpa::headPadPlan(context, *padded, 0);
        ASSERT_EQ(plan.inputs.size(), 3U);
        EXPECT_EQ(plan.inputs[0].tableIndex, 0);
        EXPECT_EQ(plan.inputs[1].tableIndex, 1);
        EXPECT_EQ(plan.inputs[2].tableIndex, -1);
    }
}

// The rebased form-2 graph (LSE included) still matches the CDNA and RDNA matchers. At one head
// every LSE layout is the same, so H = 2 and 4 are what pin its token-major strides.
TEST(TestFlydslSdpaHeadPad, TheRebasedFormTwoGraphStillMatchesTheEngines)
{
    for(const int64_t heads : {1, 2, 4})
    {
        SCOPED_TRACE("heads " + std::to_string(heads));
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(rebaseSpec(heads, true)));
        const auto context = fixture.context();
        const auto padded = flydsl_sdpa::buildHeadPadGraph(context);
        ASSERT_NE(padded, nullptr);
        ASSERT_EQ(padded->tables.size(), 2U);
        for(const auto* engine : {&FLYDSL_SDPA_RDNA, &FLYDSL_SDPA_CDNA})
        {
            EXPECT_TRUE(matchesGraph(*engine, context).has_value()) << engine->engineName;
        }
        // The RDNA matcher on the rebased graph itself binds the compact tables and the scratch
        // LSE.
        const auto inner = padded->contextFor(context);
        EXPECT_FALSE(flydsl_sdpa::needsHeadPad(inner));
        const auto bound = matchesGraph(FLYDSL_SDPA_RDNA, inner);
        ASSERT_TRUE(bound.has_value());
        EXPECT_EQ(hipdnn_plugin_sdk::ingestor::tryGetBoundInt(
                      *bound, FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_TOKEN),
                  padded->tables[0].uid);
        EXPECT_EQ(hipdnn_plugin_sdk::ingestor::tryGetBoundInt(
                      *bound, FLYDSL_SDPA_RDNA_RAGGED_OFFSET_KV_TOKEN),
                  padded->tables[1].uid);
        EXPECT_EQ(hipdnn_plugin_sdk::ingestor::tryGetBoundInt(*bound, FLYDSL_SDPA_RDNA_STATS_TOKEN),
                  FLYDSL_SDPA_RDNA_STATS_UID);
    }
}

// Form 3 (`seq_len_kv` alone) at K origins past B * S = 122 tokens: only K and V are rebased,
// and both the original and the rebased graph still match the aiw engine's graph matcher.
// (Form 2 never reaches aiw: its kernel matcher declines query lengths that are not Q's offset
// table.)
TEST(TestFlydslSdpaHeadPad, TheAiwEngineTakesTheKeySideRebase)
{
    auto keySide = rebaseSpec(2, false);
    keySide.packedOriginsKv = {200, 0};
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(keySide));
    const auto context = fixture.context();
    const auto padded = flydsl_sdpa::buildHeadPadGraph(context);
    ASSERT_NE(padded, nullptr);
    ASSERT_EQ(padded->tables.size(), 1U);
    EXPECT_EQ(padded->rebased, (std::set<int64_t>{FLYDSL_SDPA_RDNA_K_UID, FLYDSL_SDPA_RDNA_V_UID}));
    EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_AIW, context).has_value());
    const auto inner = padded->contextFor(context);
    EXPECT_FALSE(flydsl_sdpa::needsHeadPad(inner));
    EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_AIW, inner).has_value());
}

// The workspace: each distinct operand's copy, O's, each compact or converted table (B + 1 int32
// entries), then the engine's own workspace, every part 256-byte aligned (LSE passes through).
TEST(TestFlydslSdpaHeadPad, LaysOutTheWorkspaceWithTheCompactTables)
{
    constexpr int64_t HEADS = 4;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(rebaseSpec(HEADS, true)));
    const auto context = fixture.context();
    const auto padded = flydsl_sdpa::buildHeadPadGraph(context);
    ASSERT_NE(padded, nullptr);
    const auto plan = flydsl_sdpa::headPadPlan(context, *padded, StandInHandler::INNER_BYTES);
    ASSERT_EQ(plan.inputs.size(), 3U);
    const size_t q = size_t{2} * 37 * HEADS * 64 * 2;
    const size_t kv = size_t{2} * 61 * HEADS * 64 * 2;
    EXPECT_EQ(plan.inputs[0].offset, 0U);
    EXPECT_EQ(plan.inputs[0].bytes, q);
    EXPECT_EQ(plan.inputs[1].offset, flydsl_sdpa::headPadAlignUp(q));
    EXPECT_EQ(plan.inputs[1].bytes, kv);
    EXPECT_EQ(plan.inputs[2].offset, flydsl_sdpa::headPadAlignUp(plan.inputs[1].offset + kv));
    EXPECT_EQ(plan.output.offset, flydsl_sdpa::headPadAlignUp(plan.inputs[2].offset + kv));
    EXPECT_EQ(plan.output.bytes, q);
    ASSERT_EQ(plan.tables.size(), 2U);
    EXPECT_EQ(plan.tables[0].uid, padded->tables[0].uid);
    EXPECT_EQ(plan.tables[0].bytes, 12U);
    EXPECT_EQ(plan.tables[0].offset,
              flydsl_sdpa::headPadAlignUp(plan.output.offset + plan.output.bytes));
    EXPECT_EQ(plan.tables[1].uid, padded->tables[1].uid);
    EXPECT_EQ(plan.tables[1].bytes, 12U);
    EXPECT_EQ(plan.tables[1].offset, flydsl_sdpa::headPadAlignUp(plan.tables[0].offset + 12));
    EXPECT_EQ(plan.innerOffset, flydsl_sdpa::headPadAlignUp(plan.tables[1].offset + 12));
    EXPECT_EQ(plan.totalBytes, plan.innerOffset + StandInHandler::INNER_BYTES);
    // The copies: the workspace side compact, Q's and K's the writers of their tables.
    for(size_t index = 0; index < 3; ++index)
    {
        EXPECT_EQ(plan.inputs[index].compact, flydsl_sdpa::HEAD_PAD_COMPACT_DESTINATION) << index;
    }
    EXPECT_EQ(plan.output.compact, flydsl_sdpa::HEAD_PAD_COMPACT_SOURCE);
    EXPECT_EQ(plan.inputs[0].tableIndex, 0);
    EXPECT_EQ(plan.inputs[1].tableIndex, 1);
    EXPECT_EQ(plan.inputs[2].tableIndex, -1);
    EXPECT_EQ(plan.output.tableIndex, -1);
}

// ---------------------------------------------------------------------------
// The whole launch on host memory: the copy kernel's contract (sdpa_head_pad.py), executed from
// the arguments the wrapper gives it, around a stand-in engine that reads and writes the
// rebased graph's tensors through the buffers it is handed.
// ---------------------------------------------------------------------------

/// One launch of a copy, decoded as headPadSignature() lays its arguments out.
struct CopyCall
{
    size_t copy = 0;
    void* source = nullptr;
    void* destination = nullptr;
    void* rowOffset = nullptr;
    void* lengths = nullptr;
    void* tableOut = nullptr;
    int32_t batch = 0;
    int32_t heads = 0;
    int32_t sequence = 0;
    int32_t copyUnits = 0;
    int32_t dstUnits = 0;
    int32_t compact = 0;
    std::array<int64_t, 3> sourceStrides{};
    std::array<int64_t, 3> destinationStrides{};
    int64_t offsetMul = 1;
};

class RecordingCopyKernel : public compilation::IRunnableKernel
{
public:
    RecordingCopyKernel(size_t index, std::function<void(const CopyCall&)> sink)
        : _index(index)
        , _sink(std::move(sink))
    {
    }

    void setBlockSize(unsigned int /*x*/, unsigned int /*y*/, unsigned int /*z*/) override {}
    void setGridSize(unsigned int /*x*/, unsigned int /*y*/, unsigned int /*z*/) override {}
    void setSharedMemBytes(unsigned int /*bytes*/) override {}

protected:
    void launchImpl(hipStream_t /*stream*/, void** params) const override
    {
        const auto pointer = [&](size_t i) { return *static_cast<void**>(params[i]); };
        const auto i32 = [&](size_t i) { return *static_cast<const int32_t*>(params[i]); };
        const auto i64 = [&](size_t i) { return *static_cast<const int64_t*>(params[i]); };
        CopyCall call;
        call.copy = _index;
        call.source = pointer(0);
        call.destination = pointer(1);
        call.rowOffset = pointer(2);
        call.lengths = pointer(3);
        call.tableOut = pointer(4);
        call.batch = i32(5);
        call.heads = i32(6);
        call.sequence = i32(7);
        call.copyUnits = i32(8);
        call.dstUnits = i32(9);
        call.compact = i32(10);
        call.sourceStrides = {i64(11), i64(12), i64(13)};
        call.destinationStrides = {i64(14), i64(15), i64(16)};
        call.offsetMul = i64(17);
        _sink(call);
    }

private:
    size_t _index;
    std::function<void(const CopyCall&)> _sink;
};

class NoProgram : public compilation::ICompiledProgram
{
public:
    std::unique_ptr<compilation::IRunnableKernel>
        getKernel(const std::string& /*name*/) const override
    {
        return nullptr;
    }
};

/// The copy kernel's contract, run on host memory: which rows move, where from and to, and the
/// compact token table. Any access outside the registered allocations fails the test.
class CopyModel
{
public:
    template <typename T>
    void allow(const std::vector<T>& memory)
    {
        allow(memory.data(), memory.size() * sizeof(T));
    }

    void allow(const void* begin, size_t bytes)
    {
        _ranges.emplace_back(reinterpret_cast<uintptr_t>(begin), bytes);
    }

    void run(const CopyCall& call) const
    {
        const auto* source = static_cast<const uint16_t*>(call.source);
        auto* destination = static_cast<uint16_t*>(call.destination);
        const auto* rowOffset = static_cast<const int32_t*>(call.rowOffset);
        const auto* lengths = static_cast<const int32_t*>(call.lengths);
        const auto& ss = call.sourceStrides;
        const auto& ds = call.destinationStrides;
        const bool srcCompact = (call.compact & flydsl_sdpa::HEAD_PAD_COMPACT_SOURCE) != 0;
        const bool dstCompact = (call.compact & flydsl_sdpa::HEAD_PAD_COMPACT_DESTINATION) != 0;
        const bool lenCumulative = (call.compact & flydsl_sdpa::HEAD_PAD_LEN_CUMULATIVE) != 0;
        const bool tableConvert = (call.compact & flydsl_sdpa::HEAD_PAD_TABLE_CONVERT) != 0;
        if(dstCompact && call.tableOut != nullptr)
        {
            auto* table = static_cast<int32_t*>(call.tableOut);
            for(int32_t entry = 0; entry <= call.batch; ++entry)
            {
                const int32_t val
                    = tableConvert
                          ? static_cast<int32_t>((int64_t{load(rowOffset + entry)} * call.offsetMul)
                                                 / ss[2])
                          : entry * call.sequence;
                store(table + entry, val);
            }
        }
        const bool packed = rowOffset != nullptr;
        for(int64_t b = 0; b < call.batch; ++b)
        {
            for(int64_t h = 0; h < call.heads; ++h)
            {
                for(int64_t s = 0; s < call.sequence; ++s)
                {
                    int64_t first = 0;
                    int64_t rows = call.sequence;
                    if(packed)
                    {
                        first = load(rowOffset + b);
                        if(lengths != nullptr)
                        {
                            rows = lenCumulative ? load(lengths + b + 1) - load(lengths + b)
                                                 : load(lengths + b);
                        }
                        else if(srcCompact && tableConvert)
                        {
                            const auto* table = static_cast<const int32_t*>(call.tableOut);
                            rows = load(table + b + 1) - load(table + b);
                        }
                        else
                        {
                            const int64_t diff = load(rowOffset + b + 1) - first;
                            rows = (dstCompact && tableConvert) ? (diff * call.offsetMul) / ss[2]
                                                                : diff;
                        }
                    }
                    if(s >= rows)
                    {
                        continue;
                    }
                    int64_t sourceRow = 0;
                    int64_t destinationRow = 0;
                    if(packed)
                    {
                        if(dstCompact)
                        {
                            const int64_t wsBase = tableConvert ? (first * call.offsetMul) / ss[2]
                                                                : b * call.sequence;
                            sourceRow = first * call.offsetMul + s * ss[2];
                            destinationRow = (wsBase + s) * ds[2];
                        }
                        else if(srcCompact)
                        {
                            const int64_t wsBase
                                = tableConvert
                                      ? load(static_cast<const int32_t*>(call.tableOut) + b)
                                      : b * call.sequence;
                            sourceRow = (wsBase + s) * ss[2];
                            destinationRow = first * call.offsetMul + s * ds[2];
                        }
                        else
                        {
                            sourceRow = (first + s) * ss[2];
                            destinationRow = (first + s) * ds[2];
                        }
                    }
                    else
                    {
                        sourceRow = b * ss[0] + s * ss[2];
                        destinationRow = b * ds[0] + s * ds[2];
                    }
                    for(int64_t c = 0; c < call.dstUnits; ++c)
                    {
                        const uint16_t value = c < call.copyUnits
                                                   ? load(source + sourceRow + h * ss[1] + c)
                                                   : uint16_t{0};
                        store(destination + destinationRow + h * ds[1] + c, value);
                    }
                }
            }
        }
    }

private:
    bool covered(const void* pointer, size_t bytes) const
    {
        const auto address = reinterpret_cast<uintptr_t>(pointer);
        for(const auto& [begin, size] : _ranges)
        {
            if(address >= begin && address + bytes <= begin + size)
            {
                return true;
            }
        }
        return false;
    }

    template <typename T>
    T load(const T* pointer) const
    {
        if(!covered(pointer, sizeof(T)))
        {
            ADD_FAILURE() << "the copy read outside its allocations";
            return T{};
        }
        return *pointer;
    }

    template <typename T>
    void store(T* pointer, T value) const
    {
        if(!covered(pointer, sizeof(T)))
        {
            ADD_FAILURE() << "the copy wrote outside its allocations";
            return;
        }
        *pointer = value;
    }

    std::vector<std::pair<uintptr_t, size_t>> _ranges;
};

/**
 * Launches the wrapper over a packed f16 graph (B 2, H 2, D 7 padded to 8) whose origins are
 * gapped past B * S tokens, with a stand-in engine that reads Q, K and V through the inner
 * graph's tables, sets O to Q and the LSE to a per-(token, head) value, and checks what it was
 * given. Form 2 gives both lengths and K, V and Q, O at origins {30, 0} and {20, 3}; form 3
 * gives seq_len_kv alone, K at {30, 0} and Q end to end.
 */
void expectGappedOriginsLaunchCorrectly(bool bothLengths, bool shadowedTable = false)
{
    constexpr int64_t B = 2;
    constexpr int64_t H = 2;
    constexpr int64_t D = 7;
    constexpr int64_t W = 8;
    constexpr int64_t SQ = 6;
    constexpr int64_t SKV = 8;
    constexpr int64_t QUERY_TOKENS = 24;
    constexpr int64_t KEY_TOKENS = 37;
    constexpr uint16_t UNWRITTEN = 0x7777;

    SdpaGraphSpec spec;
    spec.dataType = DataType::HALF;
    spec.batch = B;
    spec.heads = H;
    spec.kvHeads = H;
    spec.seqLenQ = SQ;
    spec.seqLenKv = SKV;
    spec.headDim = D;
    spec.stats = SdpaStats::LSE;
    const std::vector<int32_t> lensQ{4, 5};
    const std::vector<int32_t> lensKv{7, 3};
    setPacked(spec, lensQ, lensKv);
    setPadding(spec, lensQ, lensKv);
    spec.omitSeqLenQ = !bothLengths;
    // Q's regions end at token 24 and K's at 37, past B * Sq = 12 and B * Skv = 16 (form 3: Q's
    // table lists its sequences end to end).
    std::vector<int32_t> tableQ
        = bothLengths ? std::vector<int32_t>{20, 3, 0} : std::vector<int32_t>{0, 4, 9};
    std::vector<int32_t> tableKv{30, 0, 0};
    std::vector<int32_t> lengthsQ = lensQ;
    std::vector<int32_t> lengthsKv = lensKv;

    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    const auto context = fixture.context();
    const auto padded = flydsl_sdpa::buildHeadPadGraph(context);
    ASSERT_NE(padded, nullptr);
    const auto plan = flydsl_sdpa::headPadPlan(context, *padded, StandInHandler::INNER_BYTES);
    ASSERT_EQ(plan.tables.size(), bothLengths ? 2U : 1U);

    std::vector<uint16_t> q(QUERY_TOKENS * H * D);
    std::vector<uint16_t> k(KEY_TOKENS * H * D);
    std::vector<uint16_t> v(KEY_TOKENS * H * D);
    for(size_t i = 0; i < q.size(); ++i)
    {
        q[i] = static_cast<uint16_t>(1 + i);
    }
    for(size_t i = 0; i < k.size(); ++i)
    {
        k[i] = static_cast<uint16_t>(1000 + i);
        v[i] = static_cast<uint16_t>(5000 + i);
    }
    std::vector<uint16_t> o(q.size(), UNWRITTEN);
    std::vector<float> lse(QUERY_TOKENS * H, -1.0F);
    std::vector<uint8_t> workspace(plan.totalBytes, 0xCD);

    std::vector<hipdnnPluginDeviceBuffer_t> device{
        {FLYDSL_SDPA_RDNA_Q_UID, q.data()},
        {FLYDSL_SDPA_RDNA_K_UID, k.data()},
        {FLYDSL_SDPA_RDNA_V_UID, v.data()},
        {FLYDSL_SDPA_RDNA_O_UID, o.data()},
        {FLYDSL_SDPA_RDNA_STATS_UID, lse.data()},
        {FLYDSL_SDPA_RDNA_SEQ_LEN_KV_UID, lengthsKv.data()},
        {FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID, tableQ.data()},
        {FLYDSL_SDPA_RDNA_RAGGED_OFFSET_KV_UID, tableKv.data()}};
    if(bothLengths)
    {
        device.push_back({FLYDSL_SDPA_RDNA_SEQ_LEN_Q_UID, lengthsQ.data()});
    }
    // A caller buffer at each compact table's uid, as a uid-to-pointer map shared across graphs
    // carries.
    std::vector<std::vector<uint8_t>> shadows(shadowedTable ? plan.tables.size() : 0,
                                              std::vector<uint8_t>(16, 0));
    for(size_t index = 0; index < shadows.size(); ++index)
    {
        device.push_back({plan.tables[index].uid, shadows[index].data()});
    }

    CopyModel model;
    model.allow(q);
    model.allow(k);
    model.allow(v);
    model.allow(o);
    model.allow(lse);
    model.allow(tableQ);
    model.allow(tableKv);
    model.allow(lengthsQ);
    model.allow(lengthsKv);
    model.allow(workspace);

    std::vector<CopyCall> calls;
    std::vector<std::string> events;
    const size_t copyCount = plan.inputs.size() + 1;
    std::vector<IngestorKernelCode> copies;
    copies.reserve(copyCount);
    for(size_t index = 0; index < copyCount; ++index)
    {
        copies.emplace_back(std::make_unique<NoProgram>(),
                            std::make_unique<RecordingCopyKernel>(index, [&](const CopyCall& call) {
                                calls.push_back(call);
                                events.push_back("copy " + std::to_string(call.copy));
                                model.run(call);
                            }));
    }
    const flydsl_sdpa::HeadPadPrepared prepared(
        std::make_unique<StandInPrepared>(), plan, std::move(copies));

    const auto innerContext = padded->contextFor(context);
    StandInHandler inner;
    inner.onLaunch = [&](const hipdnnPluginDeviceBuffer_t* buffers, uint32_t count, void*) {
        events.emplace_back("inner");
        const auto find = [&](int64_t uid) {
            return hipdnn_plugin_sdk::findDeviceBuffer(uid, buffers, count).ptr;
        };
        const auto tableOf = [&](int64_t operand) {
            return static_cast<const int32_t*>(find(raggedOf(innerContext, operand)));
        };
        const auto* queryTable = tableOf(FLYDSL_SDPA_RDNA_Q_UID);
        const auto* keyTable = tableOf(FLYDSL_SDPA_RDNA_K_UID);
        const auto* queryCopy = static_cast<const uint16_t*>(find(FLYDSL_SDPA_RDNA_Q_UID));
        const auto* keyCopy = static_cast<const uint16_t*>(find(FLYDSL_SDPA_RDNA_K_UID));
        const auto* valueCopy = static_cast<const uint16_t*>(find(FLYDSL_SDPA_RDNA_V_UID));
        auto* outputCopy = static_cast<uint16_t*>(find(FLYDSL_SDPA_RDNA_O_UID));
        auto* stats = static_cast<float*>(find(FLYDSL_SDPA_RDNA_STATS_UID));
        for(int64_t b = 0; b < B; ++b)
        {
            // Q's rows: its lengths, or its table's differences (form 3).
            const int64_t queryRows = bothLengths ? lengthsQ[static_cast<size_t>(b)]
                                                  : queryTable[b + 1] - queryTable[b];
            for(int64_t s = 0; s < queryRows; ++s)
            {
                const int64_t token = queryTable[b] + s;
                ASSERT_GE(token, 0);
                ASSERT_LT(token, B * SQ) << "Q's token is outside the workspace copy";
                const int64_t origin = tableQ[static_cast<size_t>(b)] + s;
                for(int64_t h = 0; h < H; ++h)
                {
                    for(int64_t d = 0; d < W; ++d)
                    {
                        const auto at = static_cast<size_t>((token * H + h) * W + d);
                        const uint16_t expected
                            = d < D ? q[static_cast<size_t>((origin * H + h) * D + d)]
                                    : uint16_t{0};
                        EXPECT_EQ(queryCopy[at], expected) << b << " " << s << " " << h << " " << d;
                        outputCopy[at] = queryCopy[at];
                    }
                    stats[origin * H + h] = static_cast<float>(100 * b + 10 * s + h) + 0.5F;
                }
            }
            for(int64_t s = 0; s < lengthsKv[static_cast<size_t>(b)]; ++s)
            {
                const int64_t token = keyTable[b] + s;
                ASSERT_GE(token, 0);
                ASSERT_LT(token, B * SKV) << "K's token is outside the workspace copy";
                const int64_t origin = tableKv[static_cast<size_t>(b)] + s;
                for(int64_t h = 0; h < H; ++h)
                {
                    for(int64_t d = 0; d < W; ++d)
                    {
                        const auto at = static_cast<size_t>((token * H + h) * W + d);
                        const auto from = static_cast<size_t>((origin * H + h) * D + d);
                        EXPECT_EQ(keyCopy[at], d < D ? k[from] : uint16_t{0});
                        EXPECT_EQ(valueCopy[at], d < D ? v[from] : uint16_t{0});
                    }
                }
            }
        }
    };

    compilation::KpackModuleCache cache;
    const compilation::KpackKernelLoader loader(cache);
    const flydsl_sdpa::HeadPadDispatchHandler handler(inner, loader);
    const Handle handle;
    handler.launch(
        handle, prepared, device.data(), static_cast<uint32_t>(device.size()), workspace.data());

    // O and the LSE hold the engine's values at the graph's own origins and nothing anywhere else.
    std::vector<uint16_t> expectedO(o.size(), UNWRITTEN);
    std::vector<float> expectedLse(lse.size(), -1.0F);
    for(int64_t b = 0; b < B; ++b)
    {
        for(int64_t s = 0; s < lensQ[static_cast<size_t>(b)]; ++s)
        {
            const int64_t origin = tableQ[static_cast<size_t>(b)] + s;
            for(int64_t h = 0; h < H; ++h)
            {
                for(int64_t d = 0; d < D; ++d)
                {
                    const auto at = static_cast<size_t>((origin * H + h) * D + d);
                    expectedO[at] = q[at];
                }
                expectedLse[static_cast<size_t>(origin * H + h)]
                    = static_cast<float>(100 * b + 10 * s + h) + 0.5F;
            }
        }
    }
    EXPECT_EQ(o, expectedO);
    EXPECT_EQ(lse, expectedLse);

    // The launch: the copies in, the engine, then O's and the LSE's copies out.
    std::vector<std::string> expectedEvents;
    expectedEvents.reserve(plan.inputs.size());
    for(size_t index = 0; index < plan.inputs.size(); ++index)
    {
        expectedEvents.push_back("copy " + std::to_string(index));
    }
    expectedEvents.emplace_back("inner");
    for(size_t index = plan.inputs.size(); index < copyCount; ++index)
    {
        expectedEvents.push_back("copy " + std::to_string(index));
    }
    EXPECT_EQ(events, expectedEvents);
    ASSERT_EQ(calls.size(), copyCount);

    // Each compact table is written by exactly one copy, the first through it, and every other
    // launch gets null.
    auto* ws = workspace.data();
    size_t writers = 0;
    for(const auto& call : calls)
    {
        writers += call.tableOut != nullptr ? 1 : 0;
    }
    EXPECT_EQ(writers, plan.tables.size());
    if(bothLengths)
    {
        EXPECT_EQ(calls[0].tableOut, static_cast<void*>(ws + plan.tables[0].offset));
        EXPECT_EQ(calls[1].tableOut, static_cast<void*>(ws + plan.tables[1].offset));
        EXPECT_EQ(calls[2].tableOut, nullptr);
        EXPECT_EQ(calls[3].tableOut, nullptr);
        for(size_t index = 0; index < 3; ++index)
        {
            EXPECT_EQ(calls[index].compact, flydsl_sdpa::HEAD_PAD_COMPACT_DESTINATION) << index;
            EXPECT_EQ(calls[index].lengths,
                      static_cast<void*>(index == 0 ? lengthsQ.data() : lengthsKv.data()))
                << index;
        }
        EXPECT_EQ(calls[3].compact, flydsl_sdpa::HEAD_PAD_COMPACT_SOURCE);
        EXPECT_EQ(calls[3].lengths, static_cast<void*>(lengthsQ.data()));
        // The copies read and write the graph's own tables.
        EXPECT_EQ(calls[0].rowOffset, static_cast<void*>(tableQ.data()));
        EXPECT_EQ(calls[3].rowOffset, static_cast<void*>(tableQ.data()));
    }
    else
    {
        // Q has no lengths: its copies are the unrebased ones, and the LSE is the engine's.
        EXPECT_EQ(calls[0].tableOut, nullptr);
        EXPECT_EQ(calls[1].tableOut, static_cast<void*>(ws + plan.tables[0].offset));
        EXPECT_EQ(calls[2].tableOut, nullptr);
        EXPECT_EQ(calls[3].tableOut, nullptr);
        EXPECT_EQ(calls[0].compact, 0);
        EXPECT_EQ(calls[1].compact, flydsl_sdpa::HEAD_PAD_COMPACT_DESTINATION);
        EXPECT_EQ(calls[2].compact, flydsl_sdpa::HEAD_PAD_COMPACT_DESTINATION);
        EXPECT_EQ(calls[3].compact, 0);
        EXPECT_EQ(calls[0].lengths, nullptr);
        EXPECT_EQ(calls[1].lengths, static_cast<void*>(lengthsKv.data()));
        EXPECT_EQ(calls[3].lengths, nullptr);
    }
    EXPECT_EQ(calls[1].rowOffset, static_cast<void*>(tableKv.data()));
    EXPECT_EQ(calls[2].rowOffset, static_cast<void*>(tableKv.data()));
    // The workspace side of each copy carries the compact strides of its padded layout.
    EXPECT_EQ(calls[1].destinationStrides[2], H * W);
    EXPECT_EQ(calls[1].sequence, SKV);

    // The engine's buffers: Q, K, V and O at their workspace copies, the LSE at its scratch
    // (form 2), each new table at its workspace place, and the caller's other buffers as given.
    const auto bufferOf = [&](int64_t uid) -> void* {
        for(const auto& buffer : inner.buffersCopy)
        {
            if(buffer.uid == uid)
            {
                return buffer.ptr;
            }
        }
        return nullptr;
    };
    EXPECT_EQ(inner.buffersCopy.size(), device.size() + plan.tables.size() - shadows.size());
    EXPECT_EQ(bufferOf(FLYDSL_SDPA_RDNA_Q_UID), static_cast<void*>(ws + plan.inputs[0].offset));
    EXPECT_EQ(bufferOf(FLYDSL_SDPA_RDNA_K_UID), static_cast<void*>(ws + plan.inputs[1].offset));
    EXPECT_EQ(bufferOf(FLYDSL_SDPA_RDNA_V_UID), static_cast<void*>(ws + plan.inputs[2].offset));
    EXPECT_EQ(bufferOf(FLYDSL_SDPA_RDNA_O_UID), static_cast<void*>(ws + plan.output.offset));
    EXPECT_EQ(bufferOf(FLYDSL_SDPA_RDNA_STATS_UID), static_cast<void*>(lse.data()));
    EXPECT_EQ(bufferOf(FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID), static_cast<void*>(tableQ.data()));
    EXPECT_EQ(bufferOf(FLYDSL_SDPA_RDNA_RAGGED_OFFSET_KV_UID), static_cast<void*>(tableKv.data()));
    for(const auto& table : plan.tables)
    {
        EXPECT_EQ(bufferOf(table.uid), static_cast<void*>(ws + table.offset)) << table.uid;
    }
}

TEST(TestFlydslSdpaHeadPad, FormTwoWithOriginsPastTheTokenCountLaunchesInsideItsWorkspace)
{
    expectGappedOriginsLaunchCorrectly(true);
}

TEST(TestFlydslSdpaHeadPad, FormThreeWithKeyOriginsPastTheTokenCountLaunchesInsideItsWorkspace)
{
    expectGappedOriginsLaunchCorrectly(false);
}

TEST(TestFlydslSdpaHeadPad, GivesTheInnerLaunchItsCompactTableOverACallerBufferAtItsUid)
{
    expectGappedOriginsLaunchCorrectly(true, true);
}

// A head-major packed graph (`[H, T, D]` with `ragged_offset_multiplier == D`) is served:
// buildHeadPadGraph pads and rebases/rewrites it to token-major for the inner engines, and
// headPadPlan copies from the head-major strides. Overlapping packed strides still decline.
TEST(TestFlydslSdpaHeadPad, ServesAHeadMajorPackedGraph)
{
    for(const bool lengths : {false, true})
    {
        SCOPED_TRACE(lengths ? "seq_len_q and seq_len_kv" : "no lengths");
        auto spec = rebaseSpec(4, true);
        spec.layout = SdpaLayout::BHSD;
        if(!lengths)
        {
            spec.paddingMask = false;
            spec.seqLensQ.clear();
            spec.seqLensKv.clear();
        }
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto padded = flydsl_sdpa::buildHeadPadGraph(fixture.context());
        ASSERT_NE(padded, nullptr);
        const auto inner = padded->contextFor(fixture.context());
        const auto& q = tensorOf(inner, FLYDSL_SDPA_RDNA_Q_UID);
        EXPECT_EQ(stridesOf(q),
                  (std::vector<int64_t>{int64_t{37} * 4 * 64, 64, int64_t{4} * 64, 1}));
        EXPECT_EQ(q.ragged_offset_multiplier(), q.strides()->Get(2));
        const auto plan = flydsl_sdpa::headPadPlan(fixture.context(), *padded, 0);
        ASSERT_FALSE(plan.inputs.empty());
        EXPECT_EQ(plan.inputs[0].strideHead, int64_t{48} * 61);
        EXPECT_EQ(plan.inputs[0].strideSequence, 61);
        EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_RDNA, fixture.context()).has_value());
        EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_AIW, fixture.context()).has_value());
        EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_CDNA, fixture.context()).has_value());
    }
    {
        SCOPED_TRACE("overlapping sequence stride");
        auto spec = rebaseSpec(4, false);
        spec.querySequenceStride = 8;
        spec.raggedMultiplierOf[FLYDSL_SDPA_RDNA_Q_UID] = 8;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        EXPECT_EQ(flydsl_sdpa::buildHeadPadGraph(fixture.context()), nullptr);
        EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_RDNA, fixture.context()).has_value());
        EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_AIW, fixture.context()).has_value());
        EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_CDNA, fixture.context()).has_value());
    }
    {
        SCOPED_TRACE("Sq == 1 valid token-major B=2");
        auto spec = rebaseSpec(4, false);
        spec.seqLenQ = 1;
        spec.packedSeqLensQ = {1, 1};
        spec.seqLensQ = {1, 1};
        spec.layout = SdpaLayout::BSHD;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        EXPECT_NE(flydsl_sdpa::buildHeadPadGraph(fixture.context()), nullptr);
        EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_RDNA, fixture.context()).has_value());
        EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_AIW, fixture.context()).has_value());
        EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_CDNA, fixture.context()).has_value());
    }
    {
        SCOPED_TRACE("Sq == 1 valid head-major B=2");
        auto spec = rebaseSpec(4, false);
        spec.seqLenQ = 1;
        spec.packedSeqLensQ = {1, 1};
        spec.seqLensQ = {1, 1};
        spec.layout = SdpaLayout::BHSD;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        EXPECT_NE(flydsl_sdpa::buildHeadPadGraph(fixture.context()), nullptr);
        EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_RDNA, fixture.context()).has_value());
        EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_AIW, fixture.context()).has_value());
        EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_CDNA, fixture.context()).has_value());
    }
    {
        SCOPED_TRACE("Sq == 1 single-batch head-major B=1");
        auto spec = rebaseSpec(4, false);
        spec.batch = 1;
        spec.seqLenQ = 1;
        spec.packedSeqLensQ = {1};
        spec.packedSeqLensKv = {61};
        spec.seqLensQ = {1};
        spec.seqLensKv = {50};
        spec.layout = SdpaLayout::BHSD;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        EXPECT_NE(flydsl_sdpa::buildHeadPadGraph(fixture.context()), nullptr);
        EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_RDNA, fixture.context()).has_value());
        EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_AIW, fixture.context()).has_value());
        EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_CDNA, fixture.context()).has_value());
    }
    {
        SCOPED_TRACE("Sq == 1 overlapping token-major O B=2");
        auto spec = rebaseSpec(4, false);
        spec.seqLenQ = 1;
        spec.packedSeqLensQ = {1, 1};
        spec.seqLensQ = {1, 1};
        spec.layout = SdpaLayout::BSHD;
        spec.outputHeadStride = 61;
        spec.outputSequenceStride = 122;
        spec.raggedMultiplierOf[FLYDSL_SDPA_RDNA_O_UID] = 122;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        EXPECT_EQ(flydsl_sdpa::buildHeadPadGraph(fixture.context()), nullptr);
        EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_RDNA, fixture.context()).has_value());
        EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_AIW, fixture.context()).has_value());
        EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_CDNA, fixture.context()).has_value());
    }
}

// ---------------------------------------------------------------------------
// LSE pass-through: head-pad leaves stats untouched in the padded graph so the inner engine reads
// and writes the caller's stats buffer directly with its own ragged table and multiplier.
// ---------------------------------------------------------------------------

void expectLsePassedThroughAndDeclinedByEngines(const GraphFixture& fixture)
{
    constexpr int64_t STATS = FLYDSL_SDPA_RDNA_STATS_UID;
    const auto context = fixture.context();
    const auto padded = flydsl_sdpa::buildHeadPadGraph(context);
    ASSERT_NE(padded, nullptr);
    EXPECT_EQ(padded->rebased.count(FLYDSL_SDPA_RDNA_Q_UID), 1U);
    const auto inner = padded->contextFor(context);
    const auto& before = tensorOf(context, STATS);
    const auto& after = tensorOf(inner, STATS);
    EXPECT_EQ(dimsOf(after), dimsOf(before));
    EXPECT_EQ(stridesOf(after), stridesOf(before));
    EXPECT_EQ(after.alignment(), before.alignment());
    EXPECT_EQ(after.ragged_offset_tensor_uid(), before.ragged_offset_tensor_uid());
    EXPECT_EQ(after.ragged_offset_multiplier(), before.ragged_offset_multiplier());
    EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_RDNA, context).has_value());
    EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_CDNA, context).has_value());
}

void expectLsePassedThroughAndDeclinedByEngines(const SdpaGraphSpec& spec)
{
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    expectLsePassedThroughAndDeclinedByEngines(fixture);
}

void expectLsePassedThroughAndServed(const GraphFixture& fixture)
{
    constexpr int64_t STATS = FLYDSL_SDPA_RDNA_STATS_UID;
    const auto context = fixture.context();
    const auto padded = flydsl_sdpa::buildHeadPadGraph(context);
    ASSERT_NE(padded, nullptr);
    EXPECT_EQ(padded->rebased.count(FLYDSL_SDPA_RDNA_Q_UID), 1U);
    const auto inner = padded->contextFor(context);
    const auto& before = tensorOf(context, STATS);
    const auto& after = tensorOf(inner, STATS);
    EXPECT_EQ(dimsOf(after), dimsOf(before));
    EXPECT_EQ(stridesOf(after), stridesOf(before));
    EXPECT_EQ(after.alignment(), before.alignment());
    EXPECT_EQ(after.ragged_offset_tensor_uid(), before.ragged_offset_tensor_uid());
    EXPECT_EQ(after.ragged_offset_multiplier(), before.ragged_offset_multiplier());
    EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_RDNA, context).has_value());
    EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_CDNA, context).has_value());
}

void expectLsePassedThroughAndServed(const SdpaGraphSpec& spec)
{
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    expectLsePassedThroughAndServed(fixture);
}

TEST(TestFlydslSdpaHeadPad, PassesLseStraightThroughToInnerEngines)
{
    {
        const GraphFixture control(buildFlydslSdpaRdnaGraph(rebaseSpec(4, true)));
        expectLsePassedThroughAndServed(control);
    }
    {
        SCOPED_TRACE("packed through K's table, independent from Q's");
        auto spec = rebaseSpec(4, true);
        spec.raggedOffsetOf[FLYDSL_SDPA_RDNA_STATS_UID] = FLYDSL_SDPA_RDNA_RAGGED_OFFSET_KV_UID;
        expectLsePassedThroughAndServed(spec);
    }
    {
        SCOPED_TRACE("multiplier other than the sequence stride");
        auto spec = rebaseSpec(4, true);
        spec.raggedMultiplierOf[FLYDSL_SDPA_RDNA_STATS_UID] = 1;
        expectLsePassedThroughAndServed(spec);
    }
    {
        SCOPED_TRACE("dense, packed through no table (declined by varlen and inner matchers)");
        auto spec = rebaseSpec(4, true);
        spec.packedStats = false;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto context = fixture.context();
        EXPECT_EQ(flydsl_sdpa::buildHeadPadGraph(context), nullptr);
        EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_RDNA, context).has_value());
        EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_CDNA, context).has_value());
    }
    {
        SCOPED_TRACE("elements within a plane overlapping");
        const GraphFixture fixture(withTensorEdit(
            rebaseSpec(4, true), FLYDSL_SDPA_RDNA_STATS_UID, [](TensorAttributesT& tensor) {
                tensor.strides = {int64_t{4} * 37, 1, 1, 1};
                tensor.ragged_offset_multiplier = 1;
            }));
        const auto context = fixture.context();
        EXPECT_EQ(flydsl_sdpa::buildHeadPadGraph(context), nullptr);
        EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_RDNA, context).has_value());
        EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_CDNA, context).has_value());
    }
    {
        SCOPED_TRACE("bf16");
        auto spec = rebaseSpec(4, true);
        spec.stats = SdpaStats::LSE_BF16;
        expectLsePassedThroughAndDeclinedByEngines(spec);
    }
    {
        SCOPED_TRACE("head axis of 2");
        auto spec = rebaseSpec(4, true);
        spec.stats = SdpaStats::LSE_WRONG_SHAPE;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto context = fixture.context();
        EXPECT_EQ(flydsl_sdpa::buildHeadPadGraph(context), nullptr);
        EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_RDNA, context).has_value());
        EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_CDNA, context).has_value());
    }
}

TEST(TestFlydslSdpaHeadPad, BuildsTablesWithoutLseScratchWhenStatsAbsent)
{
    auto spec = rebaseSpec(4, true);
    spec.stats = SdpaStats::NONE;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    const auto context = fixture.context();
    const auto padded = flydsl_sdpa::buildHeadPadGraph(context);
    ASSERT_NE(padded, nullptr);
    EXPECT_EQ(padded->rebased.count(FLYDSL_SDPA_RDNA_Q_UID), 1U);
    const auto plan = flydsl_sdpa::headPadPlan(context, *padded, 0);
    ASSERT_EQ(plan.tables.size(), 2U);
    // The operand copies, then the tables, and no engine workspace.
    EXPECT_EQ(plan.innerOffset,
              flydsl_sdpa::headPadAlignUp(plan.tables[1].offset + plan.tables[1].bytes));
    EXPECT_EQ(plan.tables[0].offset,
              flydsl_sdpa::headPadAlignUp(plan.output.offset + plan.output.bytes));
    EXPECT_EQ(plan.totalBytes, plan.innerOffset);
}

// ---------------------------------------------------------------------------
// Limits that need only dims: a rebased operand's compact table holds int32 token indices, and
// the LSE copy's plane arguments are int32.
// ---------------------------------------------------------------------------

/// One packed sequence of @p seqLenQ query tokens, form 2.
SdpaGraphSpec singleSequenceSpec(int64_t seqLenQ)
{
    auto spec = compactSpec(61);
    spec.batch = 1;
    spec.heads = 1;
    spec.kvHeads = 1;
    spec.seqLenQ = seqLenQ;
    setPacked(spec, {37}, {61});
    setPadding(spec, {30}, {50});
    return spec;
}

/// Two packed sequences of @p seqLenQ query tokens at head dim 7 (1 chunk/row, so
/// planeThreads == seqLenQ), isolating the batch * sequence compact-table token-count bound.
SdpaGraphSpec twoSequenceTokenBoundSpec(int64_t seqLenQ)
{
    auto spec = compactSpec(7);
    spec.batch = 2;
    spec.heads = 1;
    spec.kvHeads = 1;
    spec.seqLenQ = seqLenQ;
    setPacked(spec, {37, 11}, {61, 29});
    setPadding(spec, {30, 10}, {50, 20});
    return spec;
}

TEST(TestFlydslSdpaHeadPad, DeclinesARebasedOperandWhoseTokenCountPassesInt32)
{
    constexpr int64_t LIMIT = flydsl_sdpa::INT32_LIMIT;
    constexpr int64_t MAX_SEQ = LIMIT / 2;
    {
        SCOPED_TRACE("B * S = 2 * (INT32_LIMIT / 2) <= INT32_LIMIT");
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(twoSequenceTokenBoundSpec(MAX_SEQ)));
        const auto padded = flydsl_sdpa::buildHeadPadGraph(fixture.context());
        ASSERT_NE(padded, nullptr);
        ASSERT_FALSE(padded->tables.empty());
        EXPECT_EQ(padded->tables[0].sequence, MAX_SEQ);
    }
    {
        SCOPED_TRACE("B * S = 2 * (INT32_LIMIT / 2 + 1) > INT32_LIMIT");
        const GraphFixture fixture(
            buildFlydslSdpaRdnaGraph(twoSequenceTokenBoundSpec(MAX_SEQ + 1)));
        EXPECT_EQ(flydsl_sdpa::buildHeadPadGraph(fixture.context()), nullptr);
    }
}

void expectDeclinedAndPlanThrows(const MatchContext& context)
{
    EXPECT_EQ(flydsl_sdpa::buildHeadPadGraph(context), nullptr);
    const auto view = context.graph.bytes();
    const flydsl_sdpa::HeadPadGraph unguarded(
        std::vector<uint8_t>(view.data, view.data + view.size));
    EXPECT_THROW(flydsl_sdpa::headPadPlan(context, unguarded, 0),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

// headPadPlan() still throws defensively if called on an unguarded HeadPadGraph whose operand
// exceeds the plane-thread limit.
TEST(TestFlydslSdpaHeadPad, ThrowsWhereAnOperandIsTooLargeForTheCopy)
{
    constexpr int64_t SEQUENCE = int64_t{1} << 30;
    auto spec = compactSpec(57);
    spec.batch = 1;
    spec.heads = 1;
    spec.kvHeads = 1;
    spec.seqLenQ = SEQUENCE;
    spec.seqLenKv = 1;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    expectDeclinedAndPlanThrows(fixture.context());
}

TEST(TestFlydslSdpaHeadPad, DeclinesOnePastPlaneThreadBound)
{
    constexpr int64_t CHUNKS_PER_ROW = 8; // D=57 padded to 64 in bf16 -> 64 / 8 = 8 chunks
    constexpr int64_t SEQUENCE = (flydsl_sdpa::INT32_LIMIT / CHUNKS_PER_ROW) + 1;
    auto spec = compactSpec(57);
    spec.batch = 1;
    spec.heads = 1;
    spec.kvHeads = 1;
    spec.seqLenQ = SEQUENCE;
    spec.seqLenKv = 1;
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    EXPECT_EQ(flydsl_sdpa::buildHeadPadGraph(fixture.context()), nullptr);
    EXPECT_TRUE(
        recorder.hasLogContaining(HIPDNN_SEV_INFO, "flydsl_sdpa declined the graph [head pad]"));
    EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_RDNA, fixture.context()).has_value());
    EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_AIW, fixture.context()).has_value());
    EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_CDNA, fixture.context()).has_value());
}

TEST(TestFlydslSdpaHeadPad, AcceptsAtExactPlaneThreadBound)
{
    struct Case
    {
        const char* label;
        int64_t headDim;
        int64_t seqLenQ;
    };
    for(const auto& c :
        {Case{"D=7 (1 chunk/row), Sq = INT32_LIMIT", 7, flydsl_sdpa::INT32_LIMIT},
         Case{"D=57 (8 chunks/row), Sq = INT32_LIMIT / 8", 57, flydsl_sdpa::INT32_LIMIT / 8}})
    {
        SCOPED_TRACE(c.label);
        auto spec = compactSpec(c.headDim);
        spec.batch = 1;
        spec.heads = 1;
        spec.kvHeads = 1;
        spec.seqLenQ = c.seqLenQ;
        spec.seqLenKv = 1;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto padded = flydsl_sdpa::buildHeadPadGraph(fixture.context());
        ASSERT_NE(padded, nullptr);
        EXPECT_NO_THROW(flydsl_sdpa::headPadPlan(fixture.context(), *padded, 0));
    }
}

TEST(TestFlydslSdpaHeadPad, DeclinesOnElementCountOverflow)
{
    // Single-tensor elements/bytes int64_t overflow on Q (D=57, padded width 64).
    for(const int64_t sequence : {int64_t{20000000}, int64_t{35000000}})
    {
        SCOPED_TRACE(sequence);
        auto spec = compactSpec(57);
        spec.batch = flydsl_sdpa::HEAD_PAD_GRID_YZ_LIMIT;
        spec.heads = flydsl_sdpa::HEAD_PAD_GRID_YZ_LIMIT;
        spec.kvHeads = 1;
        spec.seqLenQ = sequence;
        spec.seqLenKv = 1;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto recorder
            = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
        EXPECT_EQ(flydsl_sdpa::buildHeadPadGraph(fixture.context()), nullptr);
        EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO,
                                              "flydsl_sdpa declined the graph [head pad]"));
        EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_RDNA, fixture.context()).has_value());
        EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_CDNA, fixture.context()).has_value());
    }
    // Cumulative size_t workspace overflow across Q + K + V when each individual tensor fits int64:
    // B = H = 65535, S = 134217727, D = 7 (padded width 8, 2 bytes): ~9.22e18 B per tensor
    // (< INT64_MAX), so Q + K + V exceeds SIZE_MAX (~1.84e19 B).
    {
        SCOPED_TRACE("cumulative workspace size_t overflow");
        auto spec = compactSpec(7);
        spec.batch = flydsl_sdpa::HEAD_PAD_GRID_YZ_LIMIT;
        spec.heads = flydsl_sdpa::HEAD_PAD_GRID_YZ_LIMIT;
        spec.kvHeads = flydsl_sdpa::HEAD_PAD_GRID_YZ_LIMIT;
        spec.seqLenQ = 134217727;
        spec.seqLenKv = 134217727;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto recorder
            = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
        EXPECT_EQ(flydsl_sdpa::buildHeadPadGraph(fixture.context()), nullptr);
        EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO,
                                              "flydsl_sdpa declined the graph [head pad]"));
        EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_RDNA, fixture.context()).has_value());
        EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_CDNA, fixture.context()).has_value());
    }
}

// ---------------------------------------------------------------------------
// The copies launch (grid_x, heads, batch): the head count and the batch each fit a grid axis
// on their own, and a graph with more of either in any copy is declined, whatever their product.
// ---------------------------------------------------------------------------

/// A graph of @p batch x @p heads query planes over @p kvHeads key and value heads, dense.
SdpaGraphSpec planesSpec(int64_t batch, int64_t heads, int64_t kvHeads)
{
    auto spec = compactSpec(7);
    spec.batch = batch;
    spec.heads = heads;
    spec.kvHeads = kvHeads;
    spec.seqLenQ = 1;
    spec.seqLenKv = 1;
    return spec;
}

TEST(TestFlydslSdpaHeadPad, DeclinesAGraphWithABatchOrHeadCountPastAGridAxis)
{
    constexpr int64_t LIMIT = flydsl_sdpa::HEAD_PAD_GRID_YZ_LIMIT;
    ASSERT_EQ(LIMIT, 65535);
    {
        SCOPED_TRACE("a batch of 65535");
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(planesSpec(LIMIT, 1, 1)));
        EXPECT_NE(flydsl_sdpa::buildHeadPadGraph(fixture.context()), nullptr);
        EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_RDNA, fixture.context()).has_value());
    }
    {
        SCOPED_TRACE("a batch of 65536");
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(planesSpec(LIMIT + 1, 1, 1)));
        EXPECT_EQ(flydsl_sdpa::buildHeadPadGraph(fixture.context()), nullptr);
        EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_RDNA, fixture.context()).has_value());
        EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_CDNA, fixture.context()).has_value());
    }
    {
        SCOPED_TRACE("65535 heads");
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(planesSpec(1, LIMIT, LIMIT)));
        EXPECT_NE(flydsl_sdpa::buildHeadPadGraph(fixture.context()), nullptr);
    }
    {
        SCOPED_TRACE("65536 query heads over one key and value head");
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(planesSpec(1, LIMIT + 1, 1)));
        EXPECT_EQ(flydsl_sdpa::buildHeadPadGraph(fixture.context()), nullptr);
        EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_RDNA, fixture.context()).has_value());
        EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_CDNA, fixture.context()).has_value());
    }
    {
        SCOPED_TRACE("65536 key and value heads");
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(planesSpec(1, LIMIT + 1, LIMIT + 1)));
        EXPECT_EQ(flydsl_sdpa::buildHeadPadGraph(fixture.context()), nullptr);
    }
    {
        SCOPED_TRACE("packed form 2 with the LSE copy-out, only Q, O and the LSE past the limit");
        const auto packedPlanes = [](int64_t heads, int64_t kvHeads) {
            auto spec = singleSequenceSpec(37);
            spec.heads = heads;
            spec.kvHeads = kvHeads;
            return spec;
        };
        const GraphFixture accepted(buildFlydslSdpaRdnaGraph(packedPlanes(LIMIT, 5)));
        const auto padded = flydsl_sdpa::buildHeadPadGraph(accepted.context());
        ASSERT_NE(padded, nullptr);
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(packedPlanes(LIMIT + 1, 2)));
        EXPECT_EQ(flydsl_sdpa::buildHeadPadGraph(fixture.context()), nullptr);
        EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_RDNA, fixture.context()).has_value());
    }
}

// More than 65535 (batch, head) planes launch when each axis fits: 1025 x 64 planes are
// (grid_x, 64, 1025) workgroups.
TEST(TestFlydslSdpaHeadPad, LaunchesMoreThan65535PlanesWithBatchAndHeadsOnTheirOwnAxes)
{
    constexpr int64_t BATCH = 1025;
    constexpr int64_t HEADS = 64;
    static_assert(BATCH * HEADS > flydsl_sdpa::HEAD_PAD_GRID_YZ_LIMIT);
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(planesSpec(BATCH, HEADS, HEADS)));
    const auto context = fixture.context();
    const auto padded = flydsl_sdpa::buildHeadPadGraph(context);
    ASSERT_NE(padded, nullptr);
    EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_RDNA, context).has_value());
    const auto plan = flydsl_sdpa::headPadPlan(context, *padded, 0);
    ASSERT_EQ(plan.inputs.size(), 3U);
    for(const auto* operand : {plan.inputs.data(), &plan.inputs[1], &plan.inputs[2], &plan.output})
    {
        const auto grid = flydsl_sdpa::headPadCopyGrid(*operand, 256);
        EXPECT_EQ(grid.x, 1) << operand->uid;
        EXPECT_EQ(grid.y, HEADS) << operand->uid;
        EXPECT_EQ(grid.z, BATCH) << operand->uid;
    }
}

TEST(TestFlydslSdpaHeadPad, CopyGridIsGridXThenHeadsThenBatch)
{
    flydsl_sdpa::HeadPadOperand operand;
    operand.planeThreads = 1000;
    operand.heads = 64;
    operand.batch = 1025;
    const auto grid = flydsl_sdpa::headPadCopyGrid(operand, 256);
    EXPECT_EQ(grid.x, 4);
    EXPECT_EQ(grid.y, 64);
    EXPECT_EQ(grid.z, 1025);
    operand.planeThreads = 1024;
    EXPECT_EQ(flydsl_sdpa::headPadCopyGrid(operand, 256).x, 4);
    operand.planeThreads = 1025;
    EXPECT_EQ(flydsl_sdpa::headPadCopyGrid(operand, 256).x, 5);
}

TEST(TestFlydslSdpaHeadPad, SaysWhyItDeclinedAGraphWithTooLargeABatch)
{
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(planesSpec(65536, 1, 1)));
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    EXPECT_EQ(flydsl_sdpa::buildHeadPadGraph(fixture.context()), nullptr);
    EXPECT_TRUE(
        recorder.hasLogContaining(HIPDNN_SEV_INFO, "flydsl_sdpa declined the graph [head pad]"));
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "has batch 65536 and 1 heads"));
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "per-axis limit of 65535"));
}

// A grid-limit decline is remembered with the graph's bytes, and each call that declines for it
// logs once: on a miss where the decline is found, on a hit from the remembered message, which
// stays available when INFO logging was off at the miss. A decline for another cause leaves no
// message to repeat.
TEST(TestFlydslSdpaHeadPad, RepeatsACachedGridLimitDeclineOncePerCall)
{
    using hipdnn_test_sdk::utilities::SharedLogRecorder;
    constexpr std::string_view DECLINE = "flydsl_sdpa declined the graph [head pad]";
    const auto declineLogs = [&](const SharedLogRecorder& recorder) {
        size_t count = 0;
        for(const auto& log : recorder.getRecordedLogs())
        {
            count += log.severity == HIPDNN_SEV_INFO
                     && log.message.find(DECLINE) != std::string::npos;
        }
        return count;
    };
    const GraphFixture elsewhere(buildFlydslSdpaRdnaGraph(compactSpec(37)));
    const GraphFixture declined(buildFlydslSdpaRdnaGraph(planesSpec(65536, 1, 1)));
    const GraphFixture declinedByHeads(buildFlydslSdpaRdnaGraph(planesSpec(1, 65536, 1)));
    auto unreadable = compactSpec(37);
    unreadable.queryHeadDimStride = 2;
    const GraphFixture declinedElsewhere(buildFlydslSdpaRdnaGraph(unreadable));
    ASSERT_NE(declined.context().graph.bytes().data, nullptr);

    // A different graph first, so the declined one is a miss.
    ASSERT_NE(flydsl_sdpa::headPadGraph(elsewhere.context()), nullptr);
    {
        const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_OFF);
        EXPECT_EQ(flydsl_sdpa::headPadGraph(declined.context()), nullptr);
        EXPECT_EQ(declineLogs(recorder), 0U);
    }

    // INFO logging on from the second call: every call logs the reason once.
    auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    for(int call = 0; call < 3; ++call)
    {
        recorder.clearLogs();
        EXPECT_EQ(flydsl_sdpa::headPadGraph(declined.context()), nullptr) << call;
        EXPECT_EQ(declineLogs(recorder), 1U) << call;
    }

    // A miss logs once, in the build, and its repeats once each.
    for(int call = 0; call < 3; ++call)
    {
        recorder.clearLogs();
        EXPECT_EQ(flydsl_sdpa::headPadGraph(declinedByHeads.context()), nullptr) << call;
        EXPECT_EQ(declineLogs(recorder), 1U) << call;
        EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "and 65536 heads")) << call;
    }

    // A decline with no grid-limit message leaves none of the previous graph's to repeat.
    for(int call = 0; call < 3; ++call)
    {
        recorder.clearLogs();
        EXPECT_EQ(flydsl_sdpa::headPadGraph(declinedElsewhere.context()), nullptr) << call;
        EXPECT_EQ(declineLogs(recorder), 0U) << call;
    }

    // A served graph is remembered too, silently.
    for(int call = 0; call < 2; ++call)
    {
        recorder.clearLogs();
        EXPECT_NE(flydsl_sdpa::headPadGraph(elsewhere.context()), nullptr) << call;
        EXPECT_EQ(declineLogs(recorder), 0U) << call;
    }
}

// ---------------------------------------------------------------------------
// Packed LSE layouts and strides the copy reads through Q's table: head-major `(H, T)` and
// token-major, a batch stride that is never read, a positive sequence stride even for one row.
// ---------------------------------------------------------------------------

TEST(TestFlydslSdpaHeadPad, CopiesAnLseTheEnginesWouldDeclineOnItsOwnTableThroughQsTable)
{
    {
        SCOPED_TRACE("head-major [B, H, S]");
        auto spec = rebaseSpec(4, true);
        spec.statsSequenceMajor = false;
        expectLsePassedThroughAndServed(spec);
    }
    {
        SCOPED_TRACE("batches overlapping");
        auto spec = rebaseSpec(4, true);
        spec.statsBatchStride = 100; // a batch's 148 elements start every 100
        expectLsePassedThroughAndServed(spec);
    }
    {
        SCOPED_TRACE("batch stride zero");
        auto spec = rebaseSpec(4, true);
        spec.statsBatchStride = 0;
        expectLsePassedThroughAndServed(spec);
    }
}

TEST(TestFlydslSdpaHeadPad, PassesHeadMajorTokenLseThroughUntouched)
{
    constexpr int64_t TOKENS = 64;
    constexpr int64_t HEADS = 4;
    const GraphFixture fixture(withTensorEdit(
        rebaseSpec(HEADS, true), FLYDSL_SDPA_RDNA_STATS_UID, [](TensorAttributesT& tensor) {
            tensor.strides = {0, TOKENS, 1, 1};
            tensor.ragged_offset_multiplier = 1;
        }));
    expectLsePassedThroughAndServed(fixture);
}

// ---------------------------------------------------------------------------
// A packed operand's batch stride is never read: its sequences start at their table entries.
// ---------------------------------------------------------------------------

TEST(TestFlydslSdpaHeadPad, IgnoresThePackedBatchStrideOfEveryOperand)
{
    const auto operandOf = [](const flydsl_sdpa::HeadPadPlan& plan, int64_t uid) {
        std::vector<const flydsl_sdpa::HeadPadOperand*> all;
        all.reserve(plan.inputs.size() + 1);
        for(const auto& input : plan.inputs)
        {
            all.push_back(&input);
        }
        all.push_back(&plan.output);
        for(const auto* operand : all)
        {
            if(operand->uid == uid)
            {
                return operand;
            }
        }
        return static_cast<const flydsl_sdpa::HeadPadOperand*>(nullptr);
    };
    for(const int64_t batchStride : {int64_t{0}, int64_t{-5}, std::numeric_limits<int64_t>::max()})
    {
        for(const int64_t uid : {FLYDSL_SDPA_RDNA_Q_UID,
                                 FLYDSL_SDPA_RDNA_K_UID,
                                 FLYDSL_SDPA_RDNA_V_UID,
                                 FLYDSL_SDPA_RDNA_O_UID})
        {
            SCOPED_TRACE("tensor " + std::to_string(uid) + ", batch stride "
                         + std::to_string(batchStride));
            const GraphFixture fixture(
                withTensorEdit(rebaseSpec(4, true), uid, [batchStride](TensorAttributesT& tensor) {
                    tensor.strides.at(0) = batchStride;
                }));
            const auto context = fixture.context();
            const auto padded = flydsl_sdpa::buildHeadPadGraph(context);
            ASSERT_NE(padded, nullptr);
            const auto plan = flydsl_sdpa::headPadPlan(context, *padded, 0);
            const auto* operand = operandOf(plan, uid);
            ASSERT_NE(operand, nullptr);
            EXPECT_EQ(operand->strideBatch, 0);
            EXPECT_GT(operand->strideSequence, 0);
        }
    }
}

// Dense read-only inputs allow zero batch stride (broadcast) while negative strides decline;
// dense outputs decline both zero and negative batch strides.
TEST(TestFlydslSdpaHeadPad, DeclinesADenseOperandWithANonPositiveBatchStride)
{
    for(const int64_t uid : {FLYDSL_SDPA_RDNA_Q_UID, FLYDSL_SDPA_RDNA_O_UID})
    {
        for(const int64_t batchStride : {int64_t{0}, int64_t{-5}})
        {
            SCOPED_TRACE("uid=" + std::to_string(uid) + " stride=" + std::to_string(batchStride));
            const GraphFixture fixture(
                withTensorEdit(compactSpec(37), uid, [batchStride](auto& tensor) {
                    tensor.strides.at(0) = batchStride;
                }));
            const bool expectAccepted = uid != FLYDSL_SDPA_RDNA_O_UID && batchStride == 0;
            EXPECT_EQ(flydsl_sdpa::buildHeadPadGraph(fixture.context()) != nullptr, expectAccepted);
        }
    }
}

// ---------------------------------------------------------------------------
// Output uids that alias an input, a table or each other would have the launch write what it
// reads or what another output holds.
// ---------------------------------------------------------------------------

TEST(TestFlydslSdpaHeadPad, DeclinesAnOutputUidThatAliasesAnInputATableOrAnotherOutput)
{
    const auto spec = rebaseSpec(4, true);
    {
        SCOPED_TRACE("control: distinct uids");
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        EXPECT_NE(flydsl_sdpa::buildHeadPadGraph(fixture.context()), nullptr);
    }
    const std::vector<std::pair<const char*, std::function<void(SdpaAttributesT&)>>> aliased{
        {"LSE aliases O", [](SdpaAttributesT& a) { a.stats_tensor_uid = a.o_tensor_uid; }},
        {"LSE aliases V", [](SdpaAttributesT& a) { a.stats_tensor_uid = a.v_tensor_uid; }},
        {"O aliases Q", [](SdpaAttributesT& a) { a.o_tensor_uid = a.q_tensor_uid; }},
        {"LSE aliases Q's table",
         [](SdpaAttributesT& a) { a.stats_tensor_uid = FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID; }},
        {"O aliases K's table",
         [](SdpaAttributesT& a) { a.o_tensor_uid = FLYDSL_SDPA_RDNA_RAGGED_OFFSET_KV_UID; }},
        {"O aliases seq_len_q",
         [](SdpaAttributesT& a) { a.o_tensor_uid = *a.seq_len_q_tensor_uid; }}};
    for(const auto& [name, edit] : aliased)
    {
        SCOPED_TRACE(name);
        const GraphFixture fixture(withSdpaEdit(spec, edit));
        EXPECT_EQ(flydsl_sdpa::buildHeadPadGraph(fixture.context()), nullptr);
        EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_RDNA, fixture.context()).has_value());
        EXPECT_FALSE(matchesGraph(FLYDSL_SDPA_CDNA, fixture.context()).has_value());
    }
}

// The kernels only read their inputs, so inputs may share a tensor.
TEST(TestFlydslSdpaHeadPad, StillPadsAGraphWhoseKeyAndValueAreOneTensor)
{
    const GraphFixture fixture(
        withSdpaEdit(compactSpec(37), [](SdpaAttributesT& a) { a.k_tensor_uid = a.v_tensor_uid; }));
    EXPECT_NE(flydsl_sdpa::buildHeadPadGraph(fixture.context()), nullptr);
}

// ---------------------------------------------------------------------------
// The grid has one thread per 8-unit chunk of a row, as the kernel indexes it, and a padded row
// of units past int32 less the chunk's rounding is no copy the kernel can address.
// ---------------------------------------------------------------------------

TEST(TestFlydslSdpaHeadPad, SizesTheGridToOneThreadPerEightUnitChunk)
{
    auto spec = compactSpec(61);
    spec.seqLenQ = 4096;
    spec.seqLenKv = 4096;
    {
        SCOPED_TRACE("f16: 61 columns padded to 64");
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto padded = flydsl_sdpa::buildHeadPadGraph(fixture.context());
        ASSERT_NE(padded, nullptr);
        const auto plan = flydsl_sdpa::headPadPlan(fixture.context(), *padded, 0);
        EXPECT_EQ(plan.inputs[0].planeThreads, int64_t{4096} * 8);
        EXPECT_EQ(flydsl_sdpa::headPadCopyGrid(plan.inputs[0], 256).x, 128);
        // O's copy back: 61 units are 8 chunks a row.
        EXPECT_EQ(plan.output.planeThreads, int64_t{4096} * 8);
        EXPECT_EQ(flydsl_sdpa::headPadCopyGrid(plan.output, 256).x, 128);
    }
    {
        SCOPED_TRACE("f32: 122 units padded to 128");
        spec.dataType = DataType::FLOAT;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto padded = flydsl_sdpa::buildHeadPadGraph(fixture.context());
        ASSERT_NE(padded, nullptr);
        const auto plan = flydsl_sdpa::headPadPlan(fixture.context(), *padded, 0);
        EXPECT_EQ(plan.inputs[0].planeThreads, int64_t{4096} * 16);
        EXPECT_EQ(plan.output.planeThreads, int64_t{4096} * 16);
    }
    {
        SCOPED_TRACE("a one-row copy of a few units is one chunk");
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(planesSpec(2, 4, 4)));
        const auto padded = flydsl_sdpa::buildHeadPadGraph(fixture.context());
        ASSERT_NE(padded, nullptr);
        const auto plan = flydsl_sdpa::headPadPlan(fixture.context(), *padded, 0);
        EXPECT_EQ(plan.inputs[0].planeThreads, 1);
        EXPECT_EQ(plan.output.planeThreads, 1);
    }
}

TEST(TestFlydslSdpaHeadPad, ThrowsWherePaddedUnitsPassWhatTheKernelsChunkCountHolds)
{
    constexpr int64_t LIMIT = flydsl_sdpa::INT32_LIMIT - (flydsl_sdpa::HEAD_PAD_CHUNK - 1);
    // The widest padded row, 2^31 - 8 units, is the largest multiple of 8 the kernel's int32
    // chunk arithmetic addresses; its head dims run from LIMIT - 7 up.
    constexpr int64_t LARGEST_HEAD_DIM = LIMIT - 7;
    {
        SCOPED_TRACE("padded units at the limit");
        auto spec = compactSpec(LARGEST_HEAD_DIM);
        spec.seqLenQ = 1;
        spec.seqLenKv = 1;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto padded = flydsl_sdpa::buildHeadPadGraph(fixture.context());
        ASSERT_NE(padded, nullptr);
        const auto plan = flydsl_sdpa::headPadPlan(fixture.context(), *padded, 0);
        EXPECT_EQ(plan.inputs[0].paddedUnits, LIMIT);
    }
    {
        SCOPED_TRACE("padded units past the limit");
        auto spec = compactSpec(LIMIT + 1);
        spec.seqLenQ = 1;
        spec.seqLenKv = 1;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        expectDeclinedAndPlanThrows(fixture.context());
    }
}

// Synthetic compact-table uids are allocated lazily (only when a side is rebased) from the
// non-negative integers absent from the graph, so a tensor at INT64_MAX never overflows or
// forces a decline on either dense or rebased graphs.
TEST(TestFlydslSdpaHeadPad, AllocatesUnusedCompactTableUidsWhenGraphUsesMaxInt64)
{
    constexpr int64_t MAX_UID = std::numeric_limits<int64_t>::max();
    const auto remapUids = [](const SdpaGraphSpec& spec,
                              const std::vector<std::pair<int64_t, int64_t>>& remaps) {
        const auto built = buildFlydslSdpaRdnaGraph(spec);
        const std::unique_ptr<hipdnn_flatbuffers_sdk::data_objects::GraphT> unpacked(
            hipdnn_flatbuffers_sdk::data_objects::GetGraph(built.GetBufferPointer())->UnPack());
        auto* sdpa = unpacked->nodes.front()->attributes.AsSdpaAttributes();
        for(const auto& [from, to] : remaps)
        {
            for(auto& tensor : unpacked->tensors)
            {
                if(tensor != nullptr && tensor->uid == from)
                {
                    tensor->uid = to;
                }
            }
            if(sdpa->q_tensor_uid == from)
            {
                sdpa->q_tensor_uid = to;
            }
            if(sdpa->k_tensor_uid == from)
            {
                sdpa->k_tensor_uid = to;
            }
        }
        flatbuffers::FlatBufferBuilder builder;
        builder.Finish(hipdnn_flatbuffers_sdk::data_objects::Graph::Pack(builder, unpacked.get()));
        return builder;
    };
    {
        SCOPED_TRACE("dense graph with Q at INT64_MAX allocates no compact table");
        const GraphFixture fixture(remapUids(compactSpec(37), {{FLYDSL_SDPA_RDNA_Q_UID, MAX_UID}}));
        const auto padded = flydsl_sdpa::buildHeadPadGraph(fixture.context());
        ASSERT_NE(padded, nullptr);
        EXPECT_TRUE(padded->tables.empty());
        EXPECT_NO_THROW(static_cast<void>(flydsl_sdpa::headPadPlan(fixture.context(), *padded, 0)));
    }
    {
        SCOPED_TRACE("rebased graph with Q at INT64_MAX and K at INT64_MAX - 1 gets two free uids");
        const GraphFixture fixture(
            remapUids(rebaseSpec(4, true),
                      {{FLYDSL_SDPA_RDNA_Q_UID, MAX_UID}, {FLYDSL_SDPA_RDNA_K_UID, MAX_UID - 1}}));
        const auto context = fixture.context();
        const auto padded = flydsl_sdpa::buildHeadPadGraph(context);
        ASSERT_NE(padded, nullptr);
        ASSERT_EQ(padded->tables.size(), 2U);
        EXPECT_NE(padded->tables[0].uid, padded->tables[1].uid);
        for(const auto& table : padded->tables)
        {
            EXPECT_GE(table.uid, 0);
            EXPECT_EQ(context.graph.getTensorMap().count(table.uid), 0U) << table.uid;
        }
        EXPECT_NO_THROW(static_cast<void>(flydsl_sdpa::headPadPlan(context, *padded, 0)));
        EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_CDNA, context).has_value());
        EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_RDNA, context).has_value());
    }
    {
        SCOPED_TRACE("rebased graph with max uid INT64_MAX - 1 uses INT64_MAX then falls back");
        const GraphFixture fixture(
            remapUids(rebaseSpec(4, true), {{FLYDSL_SDPA_RDNA_Q_UID, MAX_UID - 1}}));
        const auto context = fixture.context();
        const auto padded = flydsl_sdpa::buildHeadPadGraph(context);
        ASSERT_NE(padded, nullptr);
        ASSERT_EQ(padded->tables.size(), 2U);
        EXPECT_EQ(padded->tables[0].uid, MAX_UID);
        EXPECT_GE(padded->tables[1].uid, 0);
        EXPECT_LT(padded->tables[1].uid, MAX_UID);
        EXPECT_EQ(context.graph.getTensorMap().count(padded->tables[1].uid), 0U);
        EXPECT_NO_THROW(static_cast<void>(flydsl_sdpa::headPadPlan(context, *padded, 0)));
        EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_CDNA, context).has_value());
        EXPECT_TRUE(matchesGraph(FLYDSL_SDPA_RDNA, context).has_value());
    }
}

// Strides scaled into 16-bit copy units in headPadPlan() must not overflow signed int64 on
// FP32 operands (units == 2).
TEST(TestFlydslSdpaHeadPad, DeclinesStridesThatOverflowUnitScaling)
{
    constexpr int64_t MAX_I64 = std::numeric_limits<int64_t>::max();
    {
        SCOPED_TRACE("FP32 packed single-token Q with sequence stride INT64_MAX");
        auto spec = singleSequenceSpec(1);
        spec.dataType = DataType::FLOAT;
        const GraphFixture fixture(
            withTensorEdit(spec, FLYDSL_SDPA_RDNA_Q_UID, [](TensorAttributesT& tensor) {
                tensor.dims = {1, 1, 1, 7};
                tensor.strides = {0, 0, MAX_I64, 1};
                tensor.ragged_offset_multiplier = MAX_I64;
            }));
        const auto context = fixture.context();
        EXPECT_FALSE(flydsl_sdpa::headPadCopyable(tensorOf(context, FLYDSL_SDPA_RDNA_Q_UID)));
        EXPECT_EQ(flydsl_sdpa::buildHeadPadGraph(context), nullptr);
    }
    {
        SCOPED_TRACE("FP32 dense Q with batch stride INT64_MAX");
        auto spec = compactSpec(7);
        spec.dataType = DataType::FLOAT;
        spec.batch = 2;
        spec.heads = 1;
        spec.seqLenQ = 1;
        spec.seqLenKv = 1;
        const GraphFixture fixture(
            withTensorEdit(spec, FLYDSL_SDPA_RDNA_Q_UID, [](TensorAttributesT& tensor) {
                tensor.strides = {MAX_I64, 1, 1, 1};
            }));
        const auto context = fixture.context();
        EXPECT_FALSE(flydsl_sdpa::headPadCopyable(tensorOf(context, FLYDSL_SDPA_RDNA_Q_UID)));
        EXPECT_EQ(flydsl_sdpa::buildHeadPadGraph(context), nullptr);
    }
}

TEST(TestFlydslSdpaHeadPad, ConvertsElementUnitTablesAndAliasesOutputToQueryTable)
{
    constexpr int64_t B = 2;
    constexpr int64_t H = 2;
    constexpr int64_t S = 4;
    constexpr int64_t D = 5;
    constexpr int64_t DV = 3;
    constexpr int64_t WQK = 8;
    constexpr int64_t WV = 8;
    constexpr int64_t Q_TABLE_UID = 901;
    constexpr int64_t O_TABLE_UID = 902;
    constexpr int64_t KV_TABLE_UID = 903;

    auto spec = compactSpec(D);
    spec.batch = B;
    spec.heads = H;
    spec.kvHeads = H;
    spec.seqLenQ = S;
    spec.seqLenKv = S;
    spec.valueHeadDim = DV;
    setPacked(spec, {2, 2}, {2, 2});

    const auto built = buildFlydslSdpaRdnaGraph(spec);
    const std::unique_ptr<GraphT> graph(GetGraph(built.GetBufferPointer())->UnPack());
    const auto addTable = [&](int64_t uid, const char* name) {
        auto t = std::make_unique<TensorAttributesT>();
        t->uid = uid;
        t->name = name;
        t->data_type = DataType::INT32;
        t->dims = {B + 1, 1, 1, 1};
        t->strides = {1, 1, 1, 1};
        t->alignment = 4;
        graph->tensors.push_back(std::move(t));
    };
    addTable(Q_TABLE_UID, "rag_q");
    addTable(O_TABLE_UID, "rag_o");
    addTable(KV_TABLE_UID, "rag_kv");
    for(const auto& tensor : graph->tensors)
    {
        if(tensor == nullptr)
        {
            continue;
        }
        if(tensor->uid == FLYDSL_SDPA_RDNA_Q_UID)
        {
            tensor->ragged_offset_tensor_uid = Q_TABLE_UID;
            tensor->ragged_offset_multiplier = 1;
        }
        else if(tensor->uid == FLYDSL_SDPA_RDNA_O_UID)
        {
            tensor->ragged_offset_tensor_uid = O_TABLE_UID;
            tensor->ragged_offset_multiplier = DV;
            tensor->strides = {S * H * DV, DV, H * DV, 1};
        }
        else if(tensor->uid == FLYDSL_SDPA_RDNA_K_UID || tensor->uid == FLYDSL_SDPA_RDNA_V_UID)
        {
            tensor->ragged_offset_tensor_uid = KV_TABLE_UID;
            tensor->ragged_offset_multiplier = 1;
        }
    }
    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(Graph::Pack(builder, graph.get()));
    const GraphFixture fixture(std::move(builder));
    const auto context = fixture.context();
    const auto padded = flydsl_sdpa::buildHeadPadGraph(context);
    ASSERT_NE(padded, nullptr);
    // Q/O share one TABLE_CONVERT table (O aliases Q's); K and V have distinct origSequenceStride
    // (H * D = 10 vs H * DV = 6) so K and V each get their own TABLE_CONVERT table (3 tables total).
    ASSERT_EQ(padded->tables.size(), 3U);
    EXPECT_EQ(padded->tables[0].kind, flydsl_sdpa::HeadPadTableKind::TABLE_CONVERT);
    EXPECT_EQ(padded->tables[1].kind, flydsl_sdpa::HeadPadTableKind::TABLE_CONVERT);
    EXPECT_EQ(padded->tables[2].kind, flydsl_sdpa::HeadPadTableKind::TABLE_CONVERT);
    EXPECT_EQ(padded->compactTable.at(FLYDSL_SDPA_RDNA_O_UID),
              padded->compactTable.at(FLYDSL_SDPA_RDNA_Q_UID));

    const auto plan = flydsl_sdpa::headPadPlan(context, *padded, StandInHandler::INNER_BYTES);
    ASSERT_EQ(plan.inputs.size(), 3U);
    EXPECT_EQ(plan.inputs[0].compact,
              flydsl_sdpa::HEAD_PAD_COMPACT_DESTINATION | flydsl_sdpa::HEAD_PAD_TABLE_CONVERT);
    EXPECT_EQ(plan.inputs[0].tableIndex, 0);
    EXPECT_EQ(plan.inputs[0].offsetMul, 1);
    EXPECT_EQ(plan.inputs[1].compact,
              flydsl_sdpa::HEAD_PAD_COMPACT_DESTINATION | flydsl_sdpa::HEAD_PAD_TABLE_CONVERT);
    EXPECT_EQ(plan.inputs[1].tableIndex, 1);
    EXPECT_EQ(plan.inputs[2].compact,
              flydsl_sdpa::HEAD_PAD_COMPACT_DESTINATION | flydsl_sdpa::HEAD_PAD_TABLE_CONVERT);
    EXPECT_EQ(plan.inputs[2].tableIndex, 2);
    EXPECT_EQ(plan.output.compact,
              flydsl_sdpa::HEAD_PAD_COMPACT_SOURCE | flydsl_sdpa::HEAD_PAD_TABLE_CONVERT);
    EXPECT_EQ(plan.output.tableIndex, 0);
    EXPECT_EQ(plan.output.offsetMul, DV);
    EXPECT_EQ(plan.inputs[0].paddedUnits, WQK);
    EXPECT_EQ(plan.output.paddedUnits, WV);

    // Equal-stride D == DV: K and V share one TABLE_CONVERT table (2 tables total).
    {
        auto eqSpec = compactSpec(D);
        eqSpec.batch = B;
        eqSpec.heads = H;
        eqSpec.kvHeads = H;
        eqSpec.seqLenQ = S;
        eqSpec.seqLenKv = S;
        setPacked(eqSpec, {2, 2}, {2, 2});
        const auto eqBuilt = buildFlydslSdpaRdnaGraph(eqSpec);
        const std::unique_ptr<GraphT> eqGraph(GetGraph(eqBuilt.GetBufferPointer())->UnPack());
        for(auto& tensor : eqGraph->tensors)
        {
            if(tensor != nullptr && tensor->ragged_offset_tensor_uid.has_value())
            {
                tensor->ragged_offset_multiplier = 1;
            }
        }
        flatbuffers::FlatBufferBuilder eqBuilder;
        eqBuilder.Finish(Graph::Pack(eqBuilder, eqGraph.get()));
        const GraphFixture eqFixture(std::move(eqBuilder));
        const auto eqPadded = flydsl_sdpa::buildHeadPadGraph(eqFixture.context());
        ASSERT_NE(eqPadded, nullptr);
        EXPECT_EQ(eqPadded->tables.size(), 2U);
    }
}

TEST(TestFlydslSdpaHeadPad, SeparatesTableConvertAndCompactRebaseWhenSeqLenEquals)
{
    auto spec = compactSpec(5);
    spec.batch = 2;
    spec.seqLenQ = 8;
    spec.seqLenKv = 8;
    setPacked(spec, {4, 4}, {4, 4});
    setPadding(spec, {4, 4}, {4, 4});
    spec.omitSeqLenQ = true;
    // Q has mul != stride (TABLE_CONVERT) while K uses seq_len_kv (COMPACT_REBASE), same S=8.
    const GraphFixture fixture(
        withTensorEdit(spec, FLYDSL_SDPA_RDNA_Q_UID, [](TensorAttributesT& tensor) {
            tensor.ragged_offset_multiplier = 1;
        }));
    const auto context = fixture.context();
    const auto padded = flydsl_sdpa::buildHeadPadGraph(context);
    ASSERT_NE(padded, nullptr);
    ASSERT_EQ(padded->tables.size(), 2U);
    EXPECT_EQ(padded->tables[0].kind, flydsl_sdpa::HeadPadTableKind::TABLE_CONVERT);
    EXPECT_EQ(padded->tables[1].kind, flydsl_sdpa::HeadPadTableKind::COMPACT_REBASE);
}

TEST(TestFlydslSdpaHeadPad, KeepsCompactZeroForTokenUnitPackedWithoutLengths)
{
    auto spec = compactSpec(5);
    setPacked(spec, {3, 4}, {5, 2});
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    const auto context = fixture.context();
    const auto padded = flydsl_sdpa::buildHeadPadGraph(context);
    ASSERT_NE(padded, nullptr);
    EXPECT_TRUE(padded->tables.empty());
    EXPECT_TRUE(padded->rebased.empty());
    const auto plan = flydsl_sdpa::headPadPlan(context, *padded, 0);
    for(const auto& input : plan.inputs)
    {
        EXPECT_EQ(input.compact, 0);
    }
    EXPECT_EQ(plan.output.compact, 0);
}

TEST(TestFlydslSdpaHeadPad, SetsCumulativeBitWhenCuSeqLenGiven)
{
    auto spec = compactSpec(5);
    setPacked(spec, {3, 4}, {5, 2});
    const auto built = buildFlydslSdpaRdnaGraph(spec);
    const std::unique_ptr<GraphT> graph(GetGraph(built.GetBufferPointer())->UnPack());
    const auto addCu = [&](int64_t uid, const char* name) {
        auto t = std::make_unique<TensorAttributesT>();
        t->uid = uid;
        t->name = name;
        t->data_type = DataType::INT32;
        t->dims = {3, 1, 1, 1};
        t->strides = {1, 1, 1, 1};
        t->alignment = 4;
        graph->tensors.push_back(std::move(t));
    };
    addCu(950, "cu_q");
    addCu(951, "cu_kv");
    for(auto& node : graph->nodes)
    {
        if(auto* sdpa = node->attributes.AsSdpaAttributes())
        {
            sdpa->padding_mask = true;
            sdpa->cu_seq_len_q_tensor_uid = 950;
            sdpa->cu_seq_len_kv_tensor_uid = 951;
        }
    }
    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(Graph::Pack(builder, graph.get()));
    const GraphFixture fixture(std::move(builder));
    const auto context = fixture.context();
    const auto padded = flydsl_sdpa::buildHeadPadGraph(context);
    ASSERT_NE(padded, nullptr);
    EXPECT_TRUE(padded->lengths.queryCumulative);
    EXPECT_TRUE(padded->lengths.keyCumulative);
    const auto plan = flydsl_sdpa::headPadPlan(context, *padded, 0);
    for(const auto& input : plan.inputs)
    {
        EXPECT_NE(input.compact & flydsl_sdpa::HEAD_PAD_LEN_CUMULATIVE, 0);
    }
    EXPECT_NE(plan.output.compact & flydsl_sdpa::HEAD_PAD_LEN_CUMULATIVE, 0);
}

TEST(TestFlydslSdpaHeadPad, BiasSliceReachAndExpandedStridesRespectBiasAccess)
{
    using flydsl_sdpa_rdna::BiasAccess;
    using flydsl_sdpa_rdna::biasSliceReach;
    using flydsl_sdpa_rdna::BiasStrides;
    using flydsl_sdpa_rdna::KV_TILE_OVERREAD;
    using flydsl_sdpa_rdna::servableBiasStrides;

    const BiasStrides strides{0, 0, 61, 1};
    constexpr int64_t SEQ_Q = 37;
    constexpr int64_t SEQ_KV = 61;

    EXPECT_EQ(biasSliceReach(strides, SEQ_Q, SEQ_KV, BiasAccess::LEGACY_TILE_LOAD),
              (SEQ_Q - 1) * 61 + (SEQ_KV - 1 + KV_TILE_OVERREAD));
    EXPECT_EQ(biasSliceReach(strides, SEQ_Q, SEQ_KV, BiasAccess::PREDICATED_SCALAR),
              (SEQ_Q - 1) * 61 + (SEQ_KV - 1));
    EXPECT_EQ(biasSliceReach(strides, SEQ_Q, SEQ_KV, BiasAccess::QUERY_TILE_SCALAR, 16),
              (int64_t{16} - 1) * 61 + (SEQ_KV - 1));
    EXPECT_EQ(biasSliceReach(strides, SEQ_Q, SEQ_KV, BiasAccess::QUERY_TILE_SCALAR, 128),
              (SEQ_Q - 1) * 61 + (SEQ_KV - 1));

    // Guard against non-positive queryTileRows or biasRows.
    EXPECT_EQ(biasSliceReach(strides, SEQ_Q, SEQ_KV, BiasAccess::QUERY_TILE_SCALAR, 0),
              std::nullopt);
    EXPECT_EQ(biasSliceReach(strides, SEQ_Q, SEQ_KV, BiasAccess::QUERY_TILE_SCALAR, -4),
              std::nullopt);
    EXPECT_EQ(biasSliceReach(strides, 0, SEQ_KV, BiasAccess::PREDICATED_SCALAR), std::nullopt);

    // Expanded bias (stride == 0 on a non-unit dim): rejected by LEGACY_TILE_LOAD,
    // accepted by PREDICATED_SCALAR and QUERY_TILE_SCALAR.
    auto spec = compactSpec(64);
    spec.withBias = true;
    spec.biasDataType = DataType::HALF;
    spec.biasDims = {spec.batch, spec.heads, spec.seqLenQ, spec.seqLenKv};
    spec.biasStrides = {0, 0, spec.seqLenKv, 1};
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    const auto& bias = tensorOf(fixture.context(), FLYDSL_SDPA_RDNA_BIAS_UID);

    EXPECT_EQ(servableBiasStrides(bias,
                                  spec.batch,
                                  spec.heads,
                                  spec.seqLenQ,
                                  spec.seqLenKv,
                                  DataType::HALF,
                                  BiasAccess::LEGACY_TILE_LOAD),
              std::nullopt);
    const auto predicated = servableBiasStrides(bias,
                                                spec.batch,
                                                spec.heads,
                                                spec.seqLenQ,
                                                spec.seqLenKv,
                                                DataType::HALF,
                                                BiasAccess::PREDICATED_SCALAR);
    ASSERT_TRUE(predicated.has_value());
    EXPECT_EQ(*predicated, (BiasStrides{0, 0, spec.seqLenKv, 1}));
    const auto queryTile = servableBiasStrides(bias,
                                               spec.batch,
                                               spec.heads,
                                               spec.seqLenQ,
                                               spec.seqLenKv,
                                               DataType::HALF,
                                               BiasAccess::QUERY_TILE_SCALAR,
                                               16);
    ASSERT_TRUE(queryTile.has_value());
    EXPECT_EQ(*queryTile, (BiasStrides{0, 0, spec.seqLenKv, 1}));
    EXPECT_EQ(servableBiasStrides(bias,
                                  spec.batch,
                                  spec.heads,
                                  spec.seqLenQ,
                                  spec.seqLenKv,
                                  DataType::HALF,
                                  BiasAccess::QUERY_TILE_SCALAR,
                                  0),
              std::nullopt);
}

TEST(TestFlydslSdpaHeadPad, GraphMatchRejectsCuSeqLenWhenAllowCuSeqLenIsFalse)
{
    auto spec = compactSpec(64);
    setPacked(spec, {3, 4}, {5, 2});
    const auto built = buildFlydslSdpaRdnaGraph(spec);
    const std::unique_ptr<GraphT> graph(GetGraph(built.GetBufferPointer())->UnPack());
    const auto addCu = [&](int64_t uid, const char* name) {
        auto t = std::make_unique<TensorAttributesT>();
        t->uid = uid;
        t->name = name;
        t->data_type = DataType::INT32;
        t->dims = {3, 1, 1, 1};
        t->strides = {1, 1, 1, 1};
        t->alignment = 4;
        graph->tensors.push_back(std::move(t));
    };
    addCu(950, "cu_q");
    addCu(951, "cu_kv");
    for(auto& node : graph->nodes)
    {
        if(auto* sdpa = node->attributes.AsSdpaAttributes())
        {
            sdpa->padding_mask = true;
            sdpa->cu_seq_len_q_tensor_uid = 950;
            sdpa->cu_seq_len_kv_tensor_uid = 951;
        }
    }
    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(Graph::Pack(builder, graph.get()));
    const GraphFixture fixture(std::move(builder));
    const auto context = fixture.context();

    EXPECT_TRUE(flydsl_sdpa_rdna::flydslSdpaRdnaGraphMatchesFor(
                    context, false, flydsl_sdpa_rdna::BiasAccess::LEGACY_TILE_LOAD, true)
                    .has_value());
    EXPECT_FALSE(flydsl_sdpa_rdna::flydslSdpaRdnaGraphMatchesFor(
                     context, false, flydsl_sdpa_rdna::BiasAccess::LEGACY_TILE_LOAD, false)
                     .has_value());
}

TEST(TestFlydslSdpaHeadPad, GraphMatchRejectsSingleSidedCuSeqLenWhenAllowCuSeqLenIsFalse)
{
    const auto buildCase = [](bool packed, bool cuQ, bool cuKv) {
        auto spec = compactSpec(64);
        if(packed)
        {
            setPacked(spec, {3, 4}, {5, 2});
        }
        const auto built = buildFlydslSdpaRdnaGraph(spec);
        const std::unique_ptr<GraphT> graph(GetGraph(built.GetBufferPointer())->UnPack());
        const auto addLengthTensor = [&](int64_t uid, const char* name, int64_t extent) {
            auto tensor = std::make_unique<TensorAttributesT>();
            tensor->uid = uid;
            tensor->name = name;
            tensor->data_type = DataType::INT32;
            tensor->dims = {extent, 1, 1, 1};
            tensor->strides = {1, 1, 1, 1};
            tensor->alignment = 4;
            graph->tensors.push_back(std::move(tensor));
        };
        constexpr int64_t Q_LEN_UID = 960;
        constexpr int64_t KV_LEN_UID = 961;
        addLengthTensor(Q_LEN_UID, cuQ ? "cu_q" : "seq_q", cuQ ? spec.batch + 1 : spec.batch);
        addLengthTensor(KV_LEN_UID, cuKv ? "cu_kv" : "seq_kv", cuKv ? spec.batch + 1 : spec.batch);
        for(auto& node : graph->nodes)
        {
            if(auto* sdpa = node->attributes.AsSdpaAttributes())
            {
                sdpa->padding_mask = true;
                if(cuQ)
                {
                    sdpa->cu_seq_len_q_tensor_uid = Q_LEN_UID;
                }
                else
                {
                    sdpa->seq_len_q_tensor_uid = Q_LEN_UID;
                }
                if(cuKv)
                {
                    sdpa->cu_seq_len_kv_tensor_uid = KV_LEN_UID;
                }
                else
                {
                    sdpa->seq_len_kv_tensor_uid = KV_LEN_UID;
                }
            }
        }
        flatbuffers::FlatBufferBuilder builder;
        builder.Finish(Graph::Pack(builder, graph.get()));
        return builder;
    };

    for(const bool packed : {false, true})
    {
        // cu_seq_len_q + seq_len_kv
        {
            const GraphFixture fixture(buildCase(packed, true, false));
            EXPECT_TRUE(
                flydsl_sdpa_rdna::flydslSdpaRdnaGraphMatchesFor(
                    fixture.context(), false, flydsl_sdpa_rdna::BiasAccess::LEGACY_TILE_LOAD, true)
                    .has_value());
            EXPECT_FALSE(
                flydsl_sdpa_rdna::flydslSdpaRdnaGraphMatchesFor(
                    fixture.context(), false, flydsl_sdpa_rdna::BiasAccess::LEGACY_TILE_LOAD, false)
                    .has_value());
        }
        // seq_len_q + cu_seq_len_kv
        {
            const GraphFixture fixture(buildCase(packed, false, true));
            EXPECT_TRUE(
                flydsl_sdpa_rdna::flydslSdpaRdnaGraphMatchesFor(
                    fixture.context(), false, flydsl_sdpa_rdna::BiasAccess::LEGACY_TILE_LOAD, true)
                    .has_value());
            EXPECT_FALSE(
                flydsl_sdpa_rdna::flydslSdpaRdnaGraphMatchesFor(
                    fixture.context(), false, flydsl_sdpa_rdna::BiasAccess::LEGACY_TILE_LOAD, false)
                    .has_value());
        }
        // seq_len_q + seq_len_kv (non-cumulative) remains accepted when allowCuSeqLen is false.
        {
            const GraphFixture fixture(buildCase(packed, false, false));
            EXPECT_TRUE(
                flydsl_sdpa_rdna::flydslSdpaRdnaGraphMatchesFor(
                    fixture.context(), false, flydsl_sdpa_rdna::BiasAccess::LEGACY_TILE_LOAD, false)
                    .has_value());
        }
    }
}

TEST(TestFlydslSdpaHeadPad, BiasAccessElementLimitAndServableBiasStridesBoundary)
{
    using flydsl_sdpa_rdna::BiasAccess;
    using flydsl_sdpa_rdna::biasAccessElementLimit;
    using flydsl_sdpa_rdna::biasSliceElementLimit;
    using flydsl_sdpa_rdna::BiasStrides;
    using flydsl_sdpa_rdna::servableBiasStrides;
    using sdpa_graph::INT32_LIMIT;

    EXPECT_EQ(biasAccessElementLimit(DataType::FLOAT, BiasAccess::LEGACY_TILE_LOAD),
              biasSliceElementLimit(DataType::FLOAT));
    EXPECT_EQ(biasAccessElementLimit(DataType::HALF, BiasAccess::LEGACY_TILE_LOAD),
              biasSliceElementLimit(DataType::HALF));
    EXPECT_EQ(biasAccessElementLimit(DataType::BFLOAT16, BiasAccess::LEGACY_TILE_LOAD),
              biasSliceElementLimit(DataType::BFLOAT16));

    for(const BiasAccess access : {BiasAccess::PREDICATED_SCALAR, BiasAccess::QUERY_TILE_SCALAR})
    {
        EXPECT_EQ(biasAccessElementLimit(DataType::FLOAT, access), INT32_LIMIT / 4 - 1);
        EXPECT_EQ(biasAccessElementLimit(DataType::HALF, access), INT32_LIMIT / 2 - 1);
        EXPECT_EQ(biasAccessElementLimit(DataType::BFLOAT16, access), INT32_LIMIT / 2 - 1);
    }

    for(const DataType dtype : {DataType::FLOAT, DataType::HALF, DataType::BFLOAT16})
    {
        const int64_t limit = biasAccessElementLimit(dtype, BiasAccess::PREDICATED_SCALAR);
        const auto buildBiasGraph = [&](int64_t seqLenQ, int64_t queryStride) {
            auto spec = compactSpec(64);
            spec.dataType = dtype;
            spec.batch = 1;
            spec.heads = 1;
            spec.kvHeads = 1;
            spec.seqLenQ = seqLenQ;
            spec.seqLenKv = 2;
            spec.withBias = true;
            spec.biasDataType = dtype;
            spec.biasDims = {1, 1, seqLenQ, 2};
            spec.biasStrides = {0, 0, queryStride, 1};
            return buildFlydslSdpaRdnaGraph(spec);
        };

        // Exact boundary: reach = (2 - 1) * (limit - 1) + (2 - 1) = limit (accepted).
        const GraphFixture atLimitFixture(buildBiasGraph(2, limit - 1));
        const auto& atLimitBias = tensorOf(atLimitFixture.context(), FLYDSL_SDPA_RDNA_BIAS_UID);
        EXPECT_EQ(
            servableBiasStrides(atLimitBias, 1, 1, 2, 2, dtype, BiasAccess::PREDICATED_SCALAR),
            (BiasStrides{0, 0, limit - 1, 1}));
        EXPECT_EQ(
            servableBiasStrides(atLimitBias, 1, 1, 2, 2, dtype, BiasAccess::QUERY_TILE_SCALAR, 16),
            (BiasStrides{0, 0, limit - 1, 1}));

        // One past boundary: reach = (2 - 1) * limit + (2 - 1) = limit + 1 (rejected).
        const GraphFixture pastLimitFixture(buildBiasGraph(2, limit));
        const auto& pastLimitBias = tensorOf(pastLimitFixture.context(), FLYDSL_SDPA_RDNA_BIAS_UID);
        EXPECT_EQ(
            servableBiasStrides(pastLimitBias, 1, 1, 2, 2, dtype, BiasAccess::PREDICATED_SCALAR),
            std::nullopt);
        EXPECT_EQ(servableBiasStrides(
                      pastLimitBias, 1, 1, 2, 2, dtype, BiasAccess::QUERY_TILE_SCALAR, 16),
                  std::nullopt);

        // QUERY_TILE_SCALAR caps biasRows to queryTileRows: seqLenQ=4 with queryTileRows=2 has
        // reach == limit (accepted), whereas PREDICATED_SCALAR spans 3*(limit-1)+1 (rejected).
        const GraphFixture tiledAtLimitFixture(buildBiasGraph(4, limit - 1));
        const auto& tiledAtLimitBias
            = tensorOf(tiledAtLimitFixture.context(), FLYDSL_SDPA_RDNA_BIAS_UID);
        EXPECT_EQ(
            servableBiasStrides(tiledAtLimitBias, 1, 1, 4, 2, dtype, BiasAccess::PREDICATED_SCALAR),
            std::nullopt);
        EXPECT_EQ(servableBiasStrides(
                      tiledAtLimitBias, 1, 1, 4, 2, dtype, BiasAccess::QUERY_TILE_SCALAR, 2),
                  (BiasStrides{0, 0, limit - 1, 1}));
    }
}

TEST(TestFlydslSdpaHeadPad, ServableBiasStridesRejectsNegativeStrides)
{
    using flydsl_sdpa_rdna::BiasAccess;
    using flydsl_sdpa_rdna::servableBiasStrides;

    const std::array<std::array<int64_t, 4>, 4> negativeStrides{{
        {-1, 4, 2, 1},
        {8, -1, 2, 1},
        {8, 4, -1, 1},
        {8, 4, 2, -1},
    }};
    for(const auto& strides : negativeStrides)
    {
        auto spec = compactSpec(64);
        spec.batch = 2;
        spec.heads = 2;
        spec.kvHeads = 2;
        spec.seqLenQ = 2;
        spec.seqLenKv = 2;
        spec.withBias = true;
        spec.biasDataType = DataType::HALF;
        spec.biasDims = {2, 2, 2, 2};
        spec.biasStrides.assign(strides.begin(), strides.end());
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto& bias = tensorOf(fixture.context(), FLYDSL_SDPA_RDNA_BIAS_UID);
        for(const BiasAccess access : {BiasAccess::LEGACY_TILE_LOAD,
                                       BiasAccess::PREDICATED_SCALAR,
                                       BiasAccess::QUERY_TILE_SCALAR})
        {
            EXPECT_EQ(servableBiasStrides(bias, 2, 2, 2, 2, DataType::HALF, access, 16),
                      std::nullopt);
        }
    }
}

TEST(TestFlydslSdpaHeadPad, DescribeBiasDeclineReportsDistinctReasonsForUnsupportedAndOversizeBias)
{
    using flydsl_sdpa_rdna::BiasAccess;
    using flydsl_sdpa_rdna::biasAccessElementLimit;
    using flydsl_sdpa_rdna::describeBiasDecline;

    const std::string missing = describeBiasDecline(nullptr,
                                                    FLYDSL_SDPA_RDNA_BIAS_UID,
                                                    2,
                                                    2,
                                                    2,
                                                    2,
                                                    DataType::HALF,
                                                    BiasAccess::PREDICATED_SCALAR);
    EXPECT_FALSE(missing.empty());
    EXPECT_NE(missing.find("not in the graph"), std::string::npos);

    // Expanded bias exceeding the scalar limit: LEGACY_TILE_LOAD rejects the zero strides, while
    // PREDICATED_SCALAR reports the scalar 32-bit element limit.
    const int64_t halfScalarLimit
        = biasAccessElementLimit(DataType::HALF, BiasAccess::PREDICATED_SCALAR);
    auto expandedOversize = compactSpec(64);
    expandedOversize.batch = 2;
    expandedOversize.heads = 2;
    expandedOversize.kvHeads = 2;
    expandedOversize.seqLenQ = 2;
    expandedOversize.seqLenKv = 2;
    expandedOversize.withBias = true;
    expandedOversize.biasDataType = DataType::HALF;
    expandedOversize.biasDims = {2, 2, 2, 2};
    expandedOversize.biasStrides = {0, 0, halfScalarLimit, 1};
    const GraphFixture expandedFixture(buildFlydslSdpaRdnaGraph(expandedOversize));
    const auto& expandedBias = tensorOf(expandedFixture.context(), FLYDSL_SDPA_RDNA_BIAS_UID);

    const std::string legacyRejectsZeroStride = describeBiasDecline(&expandedBias,
                                                                    FLYDSL_SDPA_RDNA_BIAS_UID,
                                                                    2,
                                                                    2,
                                                                    2,
                                                                    2,
                                                                    DataType::HALF,
                                                                    BiasAccess::LEGACY_TILE_LOAD);
    const std::string scalarOversize = describeBiasDecline(&expandedBias,
                                                           FLYDSL_SDPA_RDNA_BIAS_UID,
                                                           2,
                                                           2,
                                                           2,
                                                           2,
                                                           DataType::HALF,
                                                           BiasAccess::PREDICATED_SCALAR);
    EXPECT_NE(legacyRejectsZeroStride.find("is not one the kernels read"), std::string::npos);
    EXPECT_NE(scalarOversize.find("32-bit buffer limit of " + std::to_string(halfScalarLimit)),
              std::string::npos);
    EXPECT_NE(legacyRejectsZeroStride, scalarOversize);

    // QUERY_TILE_SCALAR oversize along the key axis reports the scalar element limit.
    const int64_t floatScalarLimit
        = biasAccessElementLimit(DataType::FLOAT, BiasAccess::QUERY_TILE_SCALAR);
    auto keyOversize = compactSpec(64);
    keyOversize.dataType = DataType::FLOAT;
    keyOversize.batch = 1;
    keyOversize.heads = 1;
    keyOversize.kvHeads = 1;
    keyOversize.seqLenQ = 2;
    keyOversize.seqLenKv = 2;
    keyOversize.withBias = true;
    keyOversize.biasDataType = DataType::FLOAT;
    keyOversize.biasDims = {1, 1, 2, 2};
    keyOversize.biasStrides = {1, 1, 1, floatScalarLimit + 1};
    const GraphFixture keyOversizeFixture(buildFlydslSdpaRdnaGraph(keyOversize));
    const auto& keyOversizeBias = tensorOf(keyOversizeFixture.context(), FLYDSL_SDPA_RDNA_BIAS_UID);
    const std::string queryTileOversize = describeBiasDecline(&keyOversizeBias,
                                                              FLYDSL_SDPA_RDNA_BIAS_UID,
                                                              1,
                                                              1,
                                                              2,
                                                              2,
                                                              DataType::FLOAT,
                                                              BiasAccess::QUERY_TILE_SCALAR);
    EXPECT_NE(queryTileOversize.find("32-bit buffer limit of " + std::to_string(floatScalarLimit)),
              std::string::npos);

    // Signed int64 reach overflow produces its own overflow reason.
    auto overflowSpec = keyOversize;
    overflowSpec.seqLenQ = 3;
    overflowSpec.biasDims = {1, 1, 3, 2};
    overflowSpec.biasStrides = {1, 1, std::numeric_limits<int64_t>::max(), 1};
    const GraphFixture overflowFixture(buildFlydslSdpaRdnaGraph(overflowSpec));
    const auto& overflowBias = tensorOf(overflowFixture.context(), FLYDSL_SDPA_RDNA_BIAS_UID);
    const std::string overflowReason = describeBiasDecline(&overflowBias,
                                                           FLYDSL_SDPA_RDNA_BIAS_UID,
                                                           1,
                                                           1,
                                                           3,
                                                           2,
                                                           DataType::FLOAT,
                                                           BiasAccess::PREDICATED_SCALAR);
    EXPECT_NE(overflowReason.find("more than 2^63 elements"), std::string::npos);

    const std::set<std::string> distinctReasons{
        missing, legacyRejectsZeroStride, scalarOversize, queryTileOversize, overflowReason};
    EXPECT_EQ(distinctReasons.size(), 5U);
}

TEST(TestFlydslSdpaHeadPad, FamilyMatchesHonorsPairServesEqualWidths)
{
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(compactSpec(64)));
    const auto context = fixture.context();
    const auto bound = flydsl_sdpa_rdna::flydslSdpaRdnaGraphMatchesFor(context, false);
    ASSERT_TRUE(bound.has_value());

    KernelDefinition kernel;
    kernel.metadata[std::string(flydsl_sdpa_rdna::DTYPE_FIELD)] = std::string("f16");
    kernel.metadata[std::string(flydsl_sdpa_rdna::HEAD_DIM_FIELD)]
        = flydsl_sdpa_rdna::GENERIC_HEAD_DIM;
    kernel.metadata[std::string(flydsl_sdpa_rdna::HEAD_DIM_MAX_FIELD)] = int64_t{128};
    kernel.metadata[std::string(flydsl_sdpa_rdna::HEAD_DIM_V_FIELD)]
        = flydsl_sdpa_rdna::GENERIC_HEAD_DIM;
    kernel.metadata[std::string(flydsl_sdpa_rdna::V_MASK_FIELD)] = int64_t{1};
    kernel.metadata[std::string(flydsl_sdpa_rdna::HAS_BIAS_FIELD)] = int64_t{0};
    kernel.metadata[std::string(flydsl_sdpa_rdna::HAS_SINK_FIELD)] = int64_t{0};
    kernel.metadata[std::string(flydsl_sdpa_rdna::HAS_DROPOUT_FIELD)] = int64_t{0};
    kernel.metadata[std::string(flydsl_sdpa_rdna::CAUSAL_FIELD)] = int64_t{0};

    flydsl_sdpa_rdna::SdpaProblem problem;
    EXPECT_FALSE(flydsl_sdpa_rdna::familyMatches(context, *bound, kernel, problem, false));
    EXPECT_TRUE(flydsl_sdpa_rdna::familyMatches(context, *bound, kernel, problem, true));
}

bool useOriginalWhenTagged(const KernelDefinition& kernel)
{
    return kernel.name == "original_kernel";
}

using StandInPaddedWithUseOriginal = flydsl_sdpa::
    HeadPadMatchers<&standInGraphMatch, &standInKernelMatch, &standInScore, &useOriginalWhenTagged>;

TEST(TestFlydslSdpaHeadPad, UseOriginalBypassesHeadPadInMatchersAndDispatchHandler)
{
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(compactSpec(37)));
    const auto context = fixture.context();
    ASSERT_TRUE(flydsl_sdpa::needsHeadPad(context));
    const BoundTokens bound{{"token", int64_t{1}}};

    KernelDefinition originalKernel;
    originalKernel.name = "original_kernel";
    KernelDefinition paddedKernel;
    paddedKernel.name = "padded_kernel";

    // HeadPadMatchers: USE_ORIGINAL bypasses hasHeadPadKernel() and headPadGraph().
    seen() = {};
    EXPECT_TRUE(StandInPaddedWithUseOriginal::kernelMatches(context, bound, originalKernel));
    EXPECT_EQ(seen().context, &context);
    EXPECT_EQ(seen().headDim, 37);
    EXPECT_EQ(StandInPaddedWithUseOriginal::score(context, bound, originalKernel), 42.0);
    EXPECT_EQ(seen().context, &context);
    EXPECT_EQ(seen().headDim, 37);
    // Both kernelMatches() and score() re-evaluate standInGraphMatch() on the original context.
    EXPECT_EQ(seen().calls, 4);

    // When USE_ORIGINAL returns false, kernelMatches requires hasHeadPadKernel() and score pads.
    seen() = {};
    EXPECT_FALSE(StandInPaddedWithUseOriginal::kernelMatches(context, bound, paddedKernel));
    EXPECT_EQ(seen().calls, 0);
    EXPECT_EQ(StandInPaddedWithUseOriginal::score(context, bound, paddedKernel), 42.0);
    EXPECT_NE(seen().context, &context);
    EXPECT_EQ(seen().headDim, 40);
    EXPECT_EQ(seen().calls, 1);

    // HeadPadDispatchHandler: useOriginal delegates workspaceBytes() and prepare() to inner.
    compilation::KpackModuleCache cache;
    const compilation::KpackKernelLoader loader(cache);
    const StandInHandler inner;
    const flydsl_sdpa::HeadPadDispatchHandler handler(
        inner, loader, &useOriginalWhenTagged, &standInGraphMatch);

    seen() = {};
    EXPECT_EQ(handler.workspaceBytes(context, bound, originalKernel), StandInHandler::INNER_BYTES);
    EXPECT_EQ(seen().context, &context);
    EXPECT_EQ(seen().headDim, 37);
    const auto prepared = handler.prepare(context, bound, originalKernel);
    EXPECT_EQ(seen().context, &context);
    EXPECT_EQ(seen().headDim, 37);
    ASSERT_NE(dynamic_cast<const StandInPrepared*>(prepared.get()), nullptr);

    // When useOriginal returns false, workspaceBytes() pads the context and adds head-pad workspace.
    seen() = {};
    EXPECT_GT(handler.workspaceBytes(context, bound, paddedKernel), StandInHandler::INNER_BYTES);
    EXPECT_NE(seen().context, &context);
    EXPECT_EQ(seen().headDim, 40);

    // Providing only one of useOriginal or graphMatch must throw INTERNAL_ERROR.
    EXPECT_THROW(
        (flydsl_sdpa::HeadPadDispatchHandler(inner, loader, &useOriginalWhenTagged, nullptr)),
        hipdnn_plugin_sdk::HipdnnPluginException);
    EXPECT_THROW((flydsl_sdpa::HeadPadDispatchHandler(inner, loader, nullptr, &standInGraphMatch)),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestFlydslSdpaHeadPad, HelperPackPathHonorsHeadPadOpAndDropoutMaskOpMetadataOverrides)
{
    KernelDefinition kernel;
    kernel.originDirectory = std::filesystem::path("/tmp/pack/sdpa_rdna/gfx1250");

    EXPECT_EQ(
        flydsl_sdpa::helperPackPath(kernel, "sdpa_head_pad", "flydsl_sdpa_head_pad.kdp.json"),
        std::filesystem::path("/tmp/pack/sdpa_head_pad/gfx1250/flydsl_sdpa_head_pad.kdp.json"));
    EXPECT_EQ(flydsl_sdpa::dropoutMaskPackPath(kernel),
              std::filesystem::path(
                  "/tmp/pack/sdpa_dropout_mask/gfx1250/flydsl_sdpa_dropout_mask.kdp.json"));

    kernel.metadata["head_pad_op"] = std::string("sdpa_head_pad_v2");
    kernel.metadata["dropout_mask_op"] = std::string("sdpa_dropout_mask_v2");
    EXPECT_EQ(flydsl_sdpa::helperPackPath(kernel, "sdpa_head_pad", "flydsl_sdpa_head_pad.kdp.json"),
              std::filesystem::path(
                  "/tmp/pack/sdpa_head_pad_v2/gfx1250/flydsl_sdpa_head_pad_v2.kdp.json"));
    EXPECT_EQ(flydsl_sdpa::dropoutMaskPackPath(kernel),
              std::filesystem::path(
                  "/tmp/pack/sdpa_dropout_mask_v2/gfx1250/flydsl_sdpa_dropout_mask_v2.kdp.json"));

    // Invalid overrides (path traversal, empty string, non-string) return an empty path.
    kernel.metadata["head_pad_op"] = std::string("../escape");
    EXPECT_TRUE(
        flydsl_sdpa::helperPackPath(kernel, "sdpa_head_pad", "flydsl_sdpa_head_pad.kdp.json")
            .empty());
    kernel.metadata["head_pad_op"] = std::string("");
    EXPECT_TRUE(
        flydsl_sdpa::helperPackPath(kernel, "sdpa_head_pad", "flydsl_sdpa_head_pad.kdp.json")
            .empty());
    kernel.metadata["dropout_mask_op"] = int64_t{1};
    EXPECT_TRUE(flydsl_sdpa::dropoutMaskPackPath(kernel).empty());
}

struct CapturedUseOriginalMatch
{
    const MatchContext* context = nullptr;
    BoundTokens bound;
    int calls = 0;
};

CapturedUseOriginalMatch& capturedUseOriginalMatch()
{
    static CapturedUseOriginalMatch s_captured;
    return s_captured;
}

bool captureUseOriginalKernelMatch(const MatchContext& context,
                                   const BoundTokens& bound,
                                   const KernelDefinition& /*kernel*/)
{
    auto& captured = capturedUseOriginalMatch();
    captured.context = &context;
    captured.bound = bound;
    ++captured.calls;
    return true;
}

double captureUseOriginalScore(const MatchContext& context,
                               const BoundTokens& bound,
                               const KernelDefinition& /*kernel*/)
{
    auto& captured = capturedUseOriginalMatch();
    captured.context = &context;
    captured.bound = bound;
    ++captured.calls;
    return 42.0;
}

using RdnaHeadPadWithUseOriginal
    = flydsl_sdpa::HeadPadMatchers<&flydsl_sdpa_rdna::flydslSdpaRdnaGraphMatches,
                                   &captureUseOriginalKernelMatch,
                                   &captureUseOriginalScore,
                                   &useOriginalWhenTagged>;

TEST(TestFlydslSdpaHeadPad, UseOriginalReceivesOriginalBoundTokensAndZeroWorkspaceOnUnrebasedPacked)
{
    auto spec = compactSpec(37);
    setPacked(spec, {3, 4}, {5, 2});
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    const auto context = fixture.context();
    ASSERT_TRUE(flydsl_sdpa::needsHeadPad(context));

    const auto origBound = flydsl_sdpa_rdna::flydslSdpaRdnaGraphMatches(context);
    ASSERT_TRUE(origBound.has_value());
    const auto& tokens = flydsl_sdpa_rdna::rdnaVarlenTokens();
    ASSERT_EQ(std::get<int64_t>(origBound->at(tokens.mulQ)), spec.heads * 37);

    const auto bound = RdnaHeadPadWithUseOriginal::graphMatches(context);
    ASSERT_TRUE(bound.has_value());
    // graphMatches() returns padded BoundTokens for padded candidates (headDim=40).
    EXPECT_EQ(std::get<int64_t>(bound->at(tokens.mulQ)), spec.heads * 40);

    KernelDefinition originalKernel;
    originalKernel.name = "original_kernel";

    // kernelMatches() and score() forward original BoundTokens and original context to USE_ORIGINAL.
    capturedUseOriginalMatch() = {};
    EXPECT_TRUE(RdnaHeadPadWithUseOriginal::kernelMatches(context, *bound, originalKernel));
    EXPECT_EQ(capturedUseOriginalMatch().context, &context);
    EXPECT_EQ(std::get<int64_t>(capturedUseOriginalMatch().bound.at(tokens.mulQ)), spec.heads * 37);

    capturedUseOriginalMatch() = {};
    EXPECT_EQ(RdnaHeadPadWithUseOriginal::score(context, *bound, originalKernel), 42.0);
    EXPECT_EQ(capturedUseOriginalMatch().context, &context);
    EXPECT_EQ(std::get<int64_t>(capturedUseOriginalMatch().bound.at(tokens.mulQ)), spec.heads * 37);

    struct BoundCapturePrepared : public PreparedDispatch
    {
        int64_t mulQ = -1;
    };
    class BoundCaptureHandler : public IKernelDispatchHandler<Handle>
    {
    public:
        explicit BoundCaptureHandler(int64_t* out)
            : _out(out)
        {
        }

        size_t workspaceBytes(const MatchContext& /*context*/,
                              const BoundTokens& boundTokens,
                              const KernelDefinition& /*kernel*/) const override
        {
            workspaceMulQ
                = std::get<int64_t>(boundTokens.at(flydsl_sdpa_rdna::rdnaVarlenTokens().mulQ));
            return 0;
        }

        std::unique_ptr<PreparedDispatch> prepare(const MatchContext& /*context*/,
                                                  const BoundTokens& boundTokens,
                                                  const KernelDefinition& /*kernel*/) const override
        {
            auto prepared = std::make_unique<BoundCapturePrepared>();
            prepared->mulQ
                = std::get<int64_t>(boundTokens.at(flydsl_sdpa_rdna::rdnaVarlenTokens().mulQ));
            return prepared;
        }

        void launch(const Handle& /*handle*/,
                    const PreparedDispatch& prepared,
                    const hipdnnPluginDeviceBuffer_t* /*deviceBuffers*/,
                    uint32_t /*numDeviceBuffers*/,
                    void* /*workspace*/) const override
        {
            *_out = dynamic_cast<const BoundCapturePrepared&>(prepared).mulQ;
        }

        mutable int64_t workspaceMulQ = -1;

    private:
        int64_t* _out;
    };

    int64_t launchedMulQ = -1;
    compilation::KpackModuleCache cache;
    const compilation::KpackKernelLoader loader(cache);
    const BoundCaptureHandler inner(&launchedMulQ);
    const flydsl_sdpa::HeadPadDispatchHandler handler(
        inner, loader, &useOriginalWhenTagged, &flydsl_sdpa_rdna::flydslSdpaRdnaGraphMatches);

    EXPECT_EQ(handler.workspaceBytes(context, *bound, originalKernel), 0U);
    EXPECT_EQ(inner.workspaceMulQ, spec.heads * 37);

    const auto prepared = handler.prepare(context, *bound, originalKernel);
    const Handle handle;
    handler.launch(handle, *prepared, nullptr, 0, nullptr);
    EXPECT_EQ(launchedMulQ, spec.heads * 37);
}

TEST(TestFlydslSdpaHeadPad, UseOriginalReceivesOriginalTableUidOnRebasedPackedGraph)
{
    auto spec = compactSpec(37);
    setPacked(spec, {3, 4}, {5, 2});
    const auto built = buildFlydslSdpaRdnaGraph(spec);
    const std::unique_ptr<GraphT> graph(GetGraph(built.GetBufferPointer())->UnPack());
    const auto addCu = [&](int64_t uid, const char* name) {
        auto tensor = std::make_unique<TensorAttributesT>();
        tensor->uid = uid;
        tensor->name = name;
        tensor->data_type = DataType::INT32;
        tensor->dims = {3, 1, 1, 1};
        tensor->strides = {1, 1, 1, 1};
        tensor->alignment = 4;
        graph->tensors.push_back(std::move(tensor));
    };
    addCu(950, "cu_q");
    addCu(951, "cu_kv");
    for(auto& node : graph->nodes)
    {
        if(auto* sdpa = node->attributes.AsSdpaAttributes())
        {
            sdpa->padding_mask = true;
            sdpa->cu_seq_len_q_tensor_uid = 950;
            sdpa->cu_seq_len_kv_tensor_uid = 951;
        }
    }
    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(Graph::Pack(builder, graph.get()));
    const GraphFixture fixture(std::move(builder));
    const auto context = fixture.context();

    const auto bound = RdnaHeadPadWithUseOriginal::graphMatches(context);
    ASSERT_TRUE(bound.has_value());
    const auto& tokens = flydsl_sdpa_rdna::rdnaVarlenTokens();
    EXPECT_NE(std::get<int64_t>(bound->at(tokens.raggedOffsetQ)),
              FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID);

    KernelDefinition originalKernel;
    originalKernel.name = "original_kernel";

    struct UidCapturePrepared : public PreparedDispatch
    {
        int64_t raggedOffsetQUid = -1;
        int64_t mulQ = -1;
    };
    class UidLookupHandler : public IKernelDispatchHandler<Handle>
    {
    public:
        size_t workspaceBytes(const MatchContext& /*context*/,
                              const BoundTokens& /*boundTokens*/,
                              const KernelDefinition& /*kernel*/) const override
        {
            return 0;
        }

        std::unique_ptr<PreparedDispatch> prepare(const MatchContext& /*context*/,
                                                  const BoundTokens& boundTokens,
                                                  const KernelDefinition& /*kernel*/) const override
        {
            auto prepared = std::make_unique<UidCapturePrepared>();
            const auto& varlen = flydsl_sdpa_rdna::rdnaVarlenTokens();
            prepared->raggedOffsetQUid = std::get<int64_t>(boundTokens.at(varlen.raggedOffsetQ));
            prepared->mulQ = std::get<int64_t>(boundTokens.at(varlen.mulQ));
            return prepared;
        }

        void launch(const Handle& /*handle*/,
                    const PreparedDispatch& prepared,
                    const hipdnnPluginDeviceBuffer_t* bufs,
                    uint32_t count,
                    void* /*workspace*/) const override
        {
            const auto& uidPrepared = dynamic_cast<const UidCapturePrepared&>(prepared);
            EXPECT_EQ(uidPrepared.raggedOffsetQUid, FLYDSL_SDPA_RDNA_RAGGED_OFFSET_Q_UID);
            EXPECT_EQ(uidPrepared.mulQ, 4 * 37);
            static_cast<void>(
                hipdnn_plugin_sdk::findDeviceBuffer(uidPrepared.raggedOffsetQUid, bufs, count));
        }
    };

    compilation::KpackModuleCache cache;
    const compilation::KpackKernelLoader loader(cache);
    const UidLookupHandler inner;
    const flydsl_sdpa::HeadPadDispatchHandler handler(
        inner, loader, &useOriginalWhenTagged, &flydsl_sdpa_rdna::flydslSdpaRdnaGraphMatches);

    std::vector<hipdnnPluginDeviceBuffer_t> callerBuffers;
    int dummy = 0;
    for(const auto& [uid, unusedTensor] : context.graph.getTensorMap())
    {
        static_cast<void>(unusedTensor);
        callerBuffers.push_back(hipdnnPluginDeviceBuffer_t{uid, &dummy});
    }

    EXPECT_EQ(handler.workspaceBytes(context, *bound, originalKernel), 0U);
    const auto prepared = handler.prepare(context, *bound, originalKernel);
    const Handle handle;
    EXPECT_NO_THROW(handler.launch(handle,
                                   *prepared,
                                   callerBuffers.data(),
                                   static_cast<uint32_t>(callerBuffers.size()),
                                   nullptr));
}

TEST(TestFlydslSdpaHeadPad, UseOriginalRejectsUnalignedOriginalGraphAndReachesHeadPadDeclinedGraph)
{
    // 1. Original graph rejected by GRAPH_MATCH (Q alignment=2 < VECTOR_BYTES=16), while padded
    // graph sets alignment=16. USE_ORIGINAL kernels must still be rejected.
    {
        const auto spec = compactSpec(37);
        const auto built = buildFlydslSdpaRdnaGraph(spec);
        const std::unique_ptr<GraphT> graph(GetGraph(built.GetBufferPointer())->UnPack());
        for(auto& tensor : graph->tensors)
        {
            if(tensor->uid == FLYDSL_SDPA_RDNA_Q_UID)
            {
                tensor->alignment = 2;
            }
        }
        flatbuffers::FlatBufferBuilder builder;
        builder.Finish(Graph::Pack(builder, graph.get()));
        const GraphFixture fixture(std::move(builder));
        const auto context = fixture.context();

        ASSERT_FALSE(flydsl_sdpa_rdna::flydslSdpaRdnaGraphMatches(context).has_value());
        const auto bound = RdnaHeadPadWithUseOriginal::graphMatches(context);
        ASSERT_TRUE(bound.has_value());
        KernelDefinition originalKernel;
        originalKernel.name = "original_kernel";
        EXPECT_FALSE(RdnaHeadPadWithUseOriginal::kernelMatches(context, *bound, originalKernel));

        compilation::KpackModuleCache cache;
        const compilation::KpackKernelLoader loader(cache);
        const StandInHandler inner;
        const flydsl_sdpa::HeadPadDispatchHandler handler(
            inner, loader, &useOriginalWhenTagged, &flydsl_sdpa_rdna::flydslSdpaRdnaGraphMatches);
        EXPECT_THROW(static_cast<void>(handler.workspaceBytes(context, *bound, originalKernel)),
                     hipdnn_plugin_sdk::HipdnnPluginException);
        EXPECT_THROW(static_cast<void>(handler.prepare(context, *bound, originalKernel)),
                     hipdnn_plugin_sdk::HipdnnPluginException);
    }

    // 2. Head-pad declines batch > HEAD_PAD_GRID_YZ_LIMIT, while original GRAPH_MATCH accepts.
    // USE_ORIGINAL kernels must remain reachable with zero head-pad workspace, while padded
    // kernels decline.
    {
        auto spec = compactSpec(37);
        spec.batch = flydsl_sdpa::HEAD_PAD_GRID_YZ_LIMIT + 1;
        spec.heads = 1;
        spec.kvHeads = 1;
        spec.seqLenQ = 16;
        spec.seqLenKv = 16;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto context = fixture.context();

        ASSERT_TRUE(flydsl_sdpa_rdna::flydslSdpaRdnaGraphMatches(context).has_value());
        ASSERT_EQ(flydsl_sdpa::headPadGraph(context), nullptr);

        const auto bound = RdnaHeadPadWithUseOriginal::graphMatches(context);
        ASSERT_TRUE(bound.has_value());

        KernelDefinition originalKernel;
        originalKernel.name = "original_kernel";
        KernelDefinition paddedKernel;
        paddedKernel.name = "padded_kernel";

        capturedUseOriginalMatch() = {};
        EXPECT_TRUE(RdnaHeadPadWithUseOriginal::kernelMatches(context, *bound, originalKernel));
        EXPECT_EQ(capturedUseOriginalMatch().context, &context);
        EXPECT_FALSE(RdnaHeadPadWithUseOriginal::kernelMatches(context, *bound, paddedKernel));

        compilation::KpackModuleCache cache;
        const compilation::KpackKernelLoader loader(cache);
        const StandInHandler inner;
        const flydsl_sdpa::HeadPadDispatchHandler handler(
            inner, loader, &useOriginalWhenTagged, &flydsl_sdpa_rdna::flydslSdpaRdnaGraphMatches);
        EXPECT_EQ(handler.workspaceBytes(context, *bound, originalKernel),
                  StandInHandler::INNER_BYTES);
    }
}

TEST(TestFlydslSdpaHeadPad,
     PaddedKernelReceivesPaddedBoundTokensAndAllocatesHeadPadWorkspaceWhenUseOriginalIsSet)
{
    auto spec = compactSpec(37);
    setPacked(spec, {3, 4}, {5, 2});
    const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
    const auto context = fixture.context();
    ASSERT_TRUE(flydsl_sdpa::needsHeadPad(context));

    const auto& tokens = flydsl_sdpa_rdna::rdnaVarlenTokens();
    const auto bound = RdnaHeadPadWithUseOriginal::graphMatches(context);
    ASSERT_TRUE(bound.has_value());
    EXPECT_EQ(std::get<int64_t>(bound->at(tokens.mulQ)), spec.heads * 40);

    KernelDefinition paddedKernel;
    paddedKernel.name = "padded_kernel";

    // Without a kpack shard carrying the head-pad helper, kernelMatches() declines; score()
    // and workspaceBytes() still exercise the padded BoundTokens branch.
    EXPECT_FALSE(RdnaHeadPadWithUseOriginal::kernelMatches(context, *bound, paddedKernel));

    capturedUseOriginalMatch() = {};
    EXPECT_EQ(RdnaHeadPadWithUseOriginal::score(context, *bound, paddedKernel), 42.0);
    EXPECT_NE(capturedUseOriginalMatch().context, &context);
    EXPECT_EQ(std::get<int64_t>(capturedUseOriginalMatch().bound.at(tokens.mulQ)), spec.heads * 40);

    constexpr size_t INNER_BYTES = 123;
    class BoundCaptureHandler : public IKernelDispatchHandler<Handle>
    {
    public:
        explicit BoundCaptureHandler(int64_t* out)
            : _out(out)
        {
        }
        size_t workspaceBytes(const MatchContext& /*context*/,
                              const BoundTokens& boundTokens,
                              const KernelDefinition& /*kernel*/) const override
        {
            *_out = std::get<int64_t>(boundTokens.at(flydsl_sdpa_rdna::rdnaVarlenTokens().mulQ));
            return INNER_BYTES;
        }
        std::unique_ptr<PreparedDispatch> prepare(const MatchContext& /*context*/,
                                                  const BoundTokens& boundTokens,
                                                  const KernelDefinition& /*kernel*/) const override
        {
            *_out = std::get<int64_t>(boundTokens.at(flydsl_sdpa_rdna::rdnaVarlenTokens().mulQ));
            return std::make_unique<PreparedDispatch>();
        }
        void launch(const Handle& /*handle*/,
                    const PreparedDispatch& /*prepared*/,
                    const hipdnnPluginDeviceBuffer_t* /*deviceBuffers*/,
                    uint32_t /*numDeviceBuffers*/,
                    void* /*workspace*/) const override
        {
        }

    private:
        int64_t* _out;
    };

    int64_t capturedMulQ = -1;
    const BoundCaptureHandler inner(&capturedMulQ);
    compilation::KpackModuleCache cache;
    const compilation::KpackKernelLoader loader(cache);
    const flydsl_sdpa::HeadPadDispatchHandler handler(
        inner, loader, &useOriginalWhenTagged, &flydsl_sdpa_rdna::flydslSdpaRdnaGraphMatches);

    const size_t totalWorkspace = handler.workspaceBytes(context, *bound, paddedKernel);
    EXPECT_GT(totalWorkspace, INNER_BYTES);
    EXPECT_EQ(capturedMulQ, spec.heads * 40);
}

TEST(TestFlydslSdpaHeadPad, BroadcastInputsCopyableWhileOutputsAndPackedDecline)
{
    auto spec = compactSpec(7);
    spec.batch = 2;
    spec.heads = 2;
    spec.kvHeads = 2;
    spec.seqLenQ = 4;
    spec.seqLenKv = 4;

    {
        SCOPED_TRACE("Dense Q/K/V with batch and head broadcast");
        const GraphFixture fixture(withTensorEdit(
            spec, FLYDSL_SDPA_RDNA_Q_UID, [](TensorAttributesT& q) { q.strides = {0, 0, 7, 1}; }));
        const auto context = fixture.context();
        EXPECT_TRUE(flydsl_sdpa::headPadCopyable(tensorOf(context, FLYDSL_SDPA_RDNA_Q_UID), true));
        EXPECT_NE(flydsl_sdpa::buildHeadPadGraph(context), nullptr);
    }
    {
        SCOPED_TRACE("Dense K/V with batch and head broadcast");
        const auto buffer = buildFlydslSdpaRdnaGraph(spec);
        const auto graph
            = hipdnn_flatbuffers_sdk::data_objects::UnPackGraph(buffer.GetBufferPointer());
        for(auto& tensor : graph->tensors)
        {
            if(tensor->uid == FLYDSL_SDPA_RDNA_K_UID || tensor->uid == FLYDSL_SDPA_RDNA_V_UID)
            {
                tensor->strides = {0, 0, 7, 1};
            }
        }
        flatbuffers::FlatBufferBuilder builder;
        builder.Finish(hipdnn_flatbuffers_sdk::data_objects::Graph::Pack(builder, graph.get()));
        const GraphFixture fixture(std::move(builder));
        EXPECT_NE(flydsl_sdpa::buildHeadPadGraph(fixture.context()), nullptr);
    }
    {
        SCOPED_TRACE("SEQ_AXIS zero stride declines");
        const GraphFixture fixture(withTensorEdit(
            spec, FLYDSL_SDPA_RDNA_Q_UID, [](TensorAttributesT& q) { q.strides = {14, 7, 0, 1}; }));
        const auto context = fixture.context();
        EXPECT_FALSE(flydsl_sdpa::headPadCopyable(tensorOf(context, FLYDSL_SDPA_RDNA_Q_UID), true));
        EXPECT_EQ(flydsl_sdpa::buildHeadPadGraph(context), nullptr);
    }
    {
        SCOPED_TRACE("Output broadcast declines");
        const GraphFixture fixture(withTensorEdit(
            spec, FLYDSL_SDPA_RDNA_O_UID, [](TensorAttributesT& o) { o.strides = {0, 28, 7, 1}; }));
        const auto context = fixture.context();
        EXPECT_FALSE(
            flydsl_sdpa::headPadCopyable(tensorOf(context, FLYDSL_SDPA_RDNA_O_UID), false));
        EXPECT_EQ(flydsl_sdpa::buildHeadPadGraph(context), nullptr);
    }
    {
        SCOPED_TRACE("Packed tensor with HEAD_AXIS zero stride declines");
        auto packed = compactSpec(7);
        packed.batch = 2;
        packed.heads = 2;
        packed.kvHeads = 2;
        testing::setPacked(packed, {3, 2}, {3, 2});
        const GraphFixture fixture(
            withTensorEdit(packed, FLYDSL_SDPA_RDNA_Q_UID, [](TensorAttributesT& q) {
                q.strides = {0, 0, 14, 1};
            }));
        const auto context = fixture.context();
        EXPECT_FALSE(flydsl_sdpa::headPadCopyable(tensorOf(context, FLYDSL_SDPA_RDNA_Q_UID), true));
        EXPECT_EQ(flydsl_sdpa::buildHeadPadGraph(context), nullptr);
    }
}

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_FLYDSL
