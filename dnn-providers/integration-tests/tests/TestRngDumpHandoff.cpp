// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest-spi.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include <gmock/gmock.h>

#include <flatbuffers/flatbuffers.h>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>

#include "HarnessTestSupport.hpp"
#include "harness/bundle/IntegrationBundleVerificationHarness.hpp"
#include "harness/bundle/IntegrationTestBundle.hpp"
#include "harness/bundle/RngDumpHandoff.hpp"

using namespace hipdnn_flatbuffers_sdk::data_objects;
using hipdnn_data_sdk::utilities::Tensor;
using hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper;
using namespace hipdnn_integration_tests::bundle;

namespace
{

flatbuffers::DetachedBuffer buildSdpaGraph(std::optional<float> dropoutProbability,
                                           std::optional<int64_t> rngDumpUid)
{
    flatbuffers::FlatBufferBuilder b;
    const std::vector<int64_t> dims = {1, 1, 2, 2};
    const std::vector<int64_t> strides = {4, 4, 2, 1};
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    for(int64_t uid = 1; uid <= 4; ++uid)
    {
        tensors.push_back(
            CreateTensorAttributesDirect(b, uid, "t", DataType::FLOAT, &strides, &dims));
    }
    if(rngDumpUid.has_value())
    {
        tensors.push_back(CreateTensorAttributesDirect(
            b, *rngDumpUid, "rng_dump", DataType::FLOAT, &strides, &dims));
    }
    SdpaAttributesBuilder attrs(b);
    attrs.add_q_tensor_uid(1);
    attrs.add_k_tensor_uid(2);
    attrs.add_v_tensor_uid(3);
    attrs.add_o_tensor_uid(4);
    if(dropoutProbability.has_value())
    {
        attrs.add_dropout_probability(*dropoutProbability);
    }
    if(rngDumpUid.has_value())
    {
        attrs.add_rng_dump_tensor_uid(*rngDumpUid);
    }
    const auto sdpa = attrs.Finish();
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(
        b, "sdpa_fwd", DataType::FLOAT, NodeAttributes::SdpaAttributes, sdpa.Union()));
    b.Finish(CreateGraphDirect(
        b, "test", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes));
    return b.Release();
}

// A backward SDPA node: q=1 k=2 v=3 o=4 dO=5 stats=6 inputs, dQ=7 dK=8 dV=9 outputs, plus an
// optional rng_dump output.
flatbuffers::DetachedBuffer buildSdpaBwdGraph(std::optional<float> dropoutProbability,
                                              std::optional<int64_t> rngDumpUid)
{
    flatbuffers::FlatBufferBuilder b;
    const std::vector<int64_t> dims = {1, 1, 2, 2};
    const std::vector<int64_t> strides = {4, 4, 2, 1};
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    for(int64_t uid = 1; uid <= 9; ++uid)
    {
        tensors.push_back(
            CreateTensorAttributesDirect(b, uid, "t", DataType::FLOAT, &strides, &dims));
    }
    if(rngDumpUid.has_value())
    {
        tensors.push_back(CreateTensorAttributesDirect(
            b, *rngDumpUid, "rng_dump", DataType::FLOAT, &strides, &dims));
    }
    SdpaBackwardAttributesBuilder attrs(b);
    attrs.add_q_tensor_uid(1);
    attrs.add_k_tensor_uid(2);
    attrs.add_v_tensor_uid(3);
    attrs.add_o_tensor_uid(4);
    attrs.add_do_tensor_uid(5);
    attrs.add_stats_tensor_uid(6);
    attrs.add_dq_tensor_uid(7);
    attrs.add_dk_tensor_uid(8);
    attrs.add_dv_tensor_uid(9);
    if(dropoutProbability.has_value())
    {
        attrs.add_dropout_probability(*dropoutProbability);
    }
    if(rngDumpUid.has_value())
    {
        attrs.add_rng_dump_tensor_uid(*rngDumpUid);
    }
    const auto sdpaBwd = attrs.Finish();
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(
        b, "sdpa_bwd", DataType::FLOAT, NodeAttributes::SdpaBackwardAttributes, sdpaBwd.Union()));
    b.Finish(CreateGraphDirect(
        b, "test", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes));
    return b.Release();
}

// The Philox graph the harness runs: q=1, k=2, v=3 inputs; o=4 and rng_dump=9 outputs, each
// holding four elements.
constexpr int64_t K_O_UID = 4;
constexpr int64_t K_DUMP_UID = 9;
constexpr size_t K_ELEMS = 4;

std::shared_ptr<IntegrationTestBundle> philoxBundle()
{
    auto bundle = std::make_shared<IntegrationTestBundle>();
    bundle->graphBuffer = buildSdpaGraph(0.5F, K_DUMP_UID);
    bundle->outputTensorUids = {K_O_UID, K_DUMP_UID};
    return bundle;
}

// The engine dumps `mask` and writes it to o as well, so a reference that computes o from the
// mask it was handed matches the engine exactly when it was handed the engine's mask.
void engineDumps(testing_support::HarnessMocks& mocks, const std::vector<float>& mask)
{
    ON_CALL(mocks.engineRunner, execute(::testing::_, ::testing::_, ::testing::_))
        .WillByDefault([mask](GraphSession&,
                              const std::optional<LoadedEngine>&,
                              hipdnn_integration_tests::VariantPack& variantPack) {
            std::copy(mask.begin(), mask.end(), static_cast<float*>(variantPack.at(K_DUMP_UID)));
            std::copy(mask.begin(), mask.end(), static_cast<float*>(variantPack.at(K_O_UID)));
            return EngineOpResult::succeeded();
        });
}

// The CPU reference records the rng_dump it was handed, writes `dump` to its own rng_dump and
// `output` to o.
void referenceWritesDump(testing_support::HarnessMocks& mocks,
                         const std::vector<float>& dump,
                         const std::vector<float>& output,
                         std::vector<float>& handed)
{
    ON_CALL(mocks.cpuReference, execute(::testing::_, ::testing::_, ::testing::_))
        .WillByDefault([&handed, dump, output](
                           void*,
                           size_t,
                           const hipdnn_integration_tests::VariantPack& variantPack) {
            const auto* given = static_cast<const float*>(variantPack.at(K_DUMP_UID));
            handed.assign(given, given + K_ELEMS);
            std::copy(dump.begin(), dump.end(), static_cast<float*>(variantPack.at(K_DUMP_UID)));
            std::copy(output.begin(), output.end(), static_cast<float*>(variantPack.at(K_O_UID)));
        });
}

void runCpuVerification(testing_support::HarnessMocks& mocks,
                        ::testing::TestPartResultArray* results,
                        std::shared_ptr<IntegrationTestBundle> bundle = philoxBundle())
{
    testing_support::ensureTestConfigInitialized();
    IntegrationBundleVerificationHarness harness(mocks.dependencies(
        testing_support::hostPolicy(hipdnn_integration_tests::VerificationMode::CPU)));
    harness.setBundle(std::move(bundle), "rng-dump-test-bundle");
    testing_support::driveHarness(harness, results);
}

Tensor<float> maskTensor(const std::vector<float>& values)
{
    const auto n = static_cast<int64_t>(values.size());
    Tensor<float> tensor({1, 1, 1, n}, {n, n, n, 1});
    tensor.fillWithData(values.data(), values.size() * sizeof(float));
    return tensor;
}

// One graph holding an SDPA forward node (q=1 k=2 v=3, o=4) and a backward node (dO=5 stats=6,
// dQ=7 dK=8 dV=9), each with its own Philox rng_dump output.
flatbuffers::DetachedBuffer buildSdpaFwdBwdGraph(float fwdProbability,
                                                 int64_t fwdDumpUid,
                                                 float bwdProbability,
                                                 int64_t bwdDumpUid)
{
    flatbuffers::FlatBufferBuilder b;
    const std::vector<int64_t> dims = {1, 1, 2, 2};
    const std::vector<int64_t> strides = {4, 4, 2, 1};
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    for(int64_t uid = 1; uid <= 9; ++uid)
    {
        tensors.push_back(
            CreateTensorAttributesDirect(b, uid, "t", DataType::FLOAT, &strides, &dims));
    }
    for(const auto uid : {fwdDumpUid, bwdDumpUid})
    {
        tensors.push_back(
            CreateTensorAttributesDirect(b, uid, "rng_dump", DataType::FLOAT, &strides, &dims));
    }
    SdpaAttributesBuilder fwd(b);
    fwd.add_q_tensor_uid(1);
    fwd.add_k_tensor_uid(2);
    fwd.add_v_tensor_uid(3);
    fwd.add_o_tensor_uid(4);
    fwd.add_dropout_probability(fwdProbability);
    fwd.add_rng_dump_tensor_uid(fwdDumpUid);
    const auto sdpa = fwd.Finish();
    SdpaBackwardAttributesBuilder bwd(b);
    bwd.add_q_tensor_uid(1);
    bwd.add_k_tensor_uid(2);
    bwd.add_v_tensor_uid(3);
    bwd.add_o_tensor_uid(4);
    bwd.add_do_tensor_uid(5);
    bwd.add_stats_tensor_uid(6);
    bwd.add_dq_tensor_uid(7);
    bwd.add_dk_tensor_uid(8);
    bwd.add_dv_tensor_uid(9);
    bwd.add_dropout_probability(bwdProbability);
    bwd.add_rng_dump_tensor_uid(bwdDumpUid);
    const auto sdpaBwd = bwd.Finish();
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(
        b, "sdpa_fwd", DataType::FLOAT, NodeAttributes::SdpaAttributes, sdpa.Union()));
    nodes.push_back(CreateNodeDirect(
        b, "sdpa_bwd", DataType::FLOAT, NodeAttributes::SdpaBackwardAttributes, sdpaBwd.Union()));
    b.Finish(CreateGraphDirect(
        b, "test", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes));
    return b.Release();
}

} // namespace

TEST(TestRngDumpHandoff, FindsDumpOnlyWithPhiloxDropout)
{
    const auto withDump = buildSdpaGraph(0.25F, 9);
    const auto found = findSdpaRngDumps(GraphWrapper(withDump.data(), withDump.size()));
    ASSERT_EQ(found.size(), 1U);
    EXPECT_EQ(found[0].uid, 9);
    EXPECT_FLOAT_EQ(found[0].dropoutProbability, 0.25F);

    const auto noDropout = buildSdpaGraph(std::nullopt, 9);
    EXPECT_TRUE(findSdpaRngDumps(GraphWrapper(noDropout.data(), noDropout.size())).empty());
    const auto noDump = buildSdpaGraph(0.25F, std::nullopt);
    EXPECT_TRUE(findSdpaRngDumps(GraphWrapper(noDump.data(), noDump.size())).empty());
}

TEST(TestRngDumpHandoff, FindsBackwardDump)
{
    const auto withDump = buildSdpaBwdGraph(0.25F, 10);
    const auto found = findSdpaRngDumps(GraphWrapper(withDump.data(), withDump.size()));
    ASSERT_EQ(found.size(), 1U);
    EXPECT_EQ(found[0].uid, 10);
    EXPECT_FLOAT_EQ(found[0].dropoutProbability, 0.25F);

    const auto noDropout = buildSdpaBwdGraph(std::nullopt, 10);
    EXPECT_TRUE(findSdpaRngDumps(GraphWrapper(noDropout.data(), noDropout.size())).empty());
    const auto noDump = buildSdpaBwdGraph(0.25F, std::nullopt);
    EXPECT_TRUE(findSdpaRngDumps(GraphWrapper(noDump.data(), noDump.size())).empty());
}

TEST(TestRngDumpHandoff, ComparedOutputsExcludeBackwardDump)
{
    const auto graph = buildSdpaBwdGraph(0.25F, 10);
    const auto dumps = findSdpaRngDumps(GraphWrapper(graph.data(), graph.size()));
    ASSERT_EQ(dumps.size(), 1U);
    EXPECT_EQ(comparedOutputUids({7, 8, 9, 10}, dumps), (std::vector<int64_t>{7, 8, 9}));
}

// A forward node and its backward node each dump their own keep mask: both are found, in node
// order, and neither is compared.
TEST(TestRngDumpHandoff, FindsEveryDumpOfAForwardBackwardPair)
{
    const auto graph = buildSdpaFwdBwdGraph(0.25F, 20, 0.5F, 21);
    const auto dumps = findSdpaRngDumps(GraphWrapper(graph.data(), graph.size()));
    ASSERT_EQ(dumps.size(), 2U);
    EXPECT_EQ(dumps[0].uid, 20);
    EXPECT_FLOAT_EQ(dumps[0].dropoutProbability, 0.25F);
    EXPECT_EQ(dumps[1].uid, 21);
    EXPECT_FLOAT_EQ(dumps[1].dropoutProbability, 0.5F);
    EXPECT_EQ(comparedOutputUids({4, 7, 20, 21}, dumps), (std::vector<int64_t>{4, 7}));
}

TEST(TestRngDumpHandoff, ComparedUidsDropOnlyTheDump)
{
    const std::vector<int64_t> outputs = {4, 9, 10};
    EXPECT_EQ(comparedOutputUids(outputs, {SdpaRngDump{9, 0.5F, {}}}),
              (std::vector<int64_t>{4, 10}));
    EXPECT_EQ(comparedOutputUids(outputs, {}), outputs);
}

TEST(TestRngDumpHandoff, AcceptsBernoulliMaskAtExpectedRate)
{
    std::mt19937 gen(7);
    std::bernoulli_distribution keep(0.7);
    std::vector<float> values(4096);
    for(auto& value : values)
    {
        value = keep(gen) ? 1.0F : 0.0F;
    }
    auto mask = maskTensor(values);
    EXPECT_EQ(checkRngDump(mask, 0.3F), "");
}

TEST(TestRngDumpHandoff, RejectsNonBinaryValues)
{
    auto mask = maskTensor({1.0F, 0.0F, 1.0F / 0.7F, 0.0F});
    EXPECT_NE(checkRngDump(mask, 0.3F).find("not 0 or 1"), std::string::npos);
}

TEST(TestRngDumpHandoff, RejectsAllOnesAndAllZeros)
{
    auto ones = maskTensor(std::vector<float>(4096, 1.0F));
    EXPECT_NE(checkRngDump(ones, 0.3F).find("keep rate"), std::string::npos);
    auto zeros = maskTensor(std::vector<float>(4096, 0.0F));
    EXPECT_NE(checkRngDump(zeros, 0.3F).find("keep rate"), std::string::npos);
}

TEST(TestRngDumpHandoff, RejectsNonFloatDump)
{
    Tensor<double> doubleDump({1, 1, 1, 4}, {4, 4, 4, 1});
    doubleDump.fillTensorWithValue(1.0);
    EXPECT_EQ(checkRngDump(doubleDump, 0.3F), "rng_dump must be FLOAT [B, H, Sq, Skv]");

    Tensor<float> rank1Dump({4}, {1});
    rank1Dump.fillTensorWithValue(1.0F);
    EXPECT_EQ(checkRngDump(rank1Dump, 0.3F), "rng_dump must be FLOAT [B, H, Sq, Skv]");
}

// The reference is not handed the engine's dump: it draws its own and writes it, and the two
// dumps are compared. Equal dumps pass.
TEST(TestRngDumpHandoff, EqualDumpsPassAndTheReferenceIsNotHandedTheEngineDump)
{
    testing_support::HarnessMocks mocks;
    const std::vector<float> mask = {1.0F, 0.0F, 0.0F, 1.0F};
    engineDumps(mocks, mask);
    std::vector<float> handed;
    referenceWritesDump(mocks, mask, mask, handed);

    ::testing::TestPartResultArray results;
    runCpuVerification(mocks, &results);

    EXPECT_NE(handed, mask);
    EXPECT_FALSE(testing_support::anyFailed(results)) << testing_support::allMessages(results);
    EXPECT_FALSE(testing_support::anySkipped(results));
}

TEST(TestRngDumpHandoff, DifferentDumpsFailTheBundleNamingTheFirstElement)
{
    // o matches, so only the dump compare can fail the bundle; the dumps differ at elements 2
    // and 3, and element 2 is batch 0, head 0, row 1, key 0.
    testing_support::HarnessMocks mocks;
    const std::vector<float> engineMask = {1.0F, 0.0F, 0.0F, 1.0F};
    engineDumps(mocks, engineMask);
    std::vector<float> handed;
    referenceWritesDump(mocks, {1.0F, 0.0F, 1.0F, 0.0F}, engineMask, handed);

    ::testing::TestPartResultArray results;
    runCpuVerification(mocks, &results);

    EXPECT_TRUE(testing_support::anyFailed(results));
    EXPECT_THAT(testing_support::allMessages(results),
                ::testing::HasSubstr("rng_dump differs from the reference's at batch 0, head 0, "
                                     "row 1, key 0: engine 0.000000, reference 1.000000"));
}

// A Philox node with seq_len_q (uid 5) and seq_len_kv (uid 6) INT32 tensors, whose values the bundle's
// input recipes set: the live rows of the 2 x 2 dump are those below seq_len_q, the live keys
// those below seq_len_kv.
static std::shared_ptr<IntegrationTestBundle> philoxBundleWithLengths(int64_t seqLenQ,
                                                                      int64_t seqLenKv)
{
    constexpr int64_t SEQ_LEN_Q_UID = 5;
    constexpr int64_t SEQ_LEN_KV_UID = 6;
    flatbuffers::FlatBufferBuilder b;
    const std::vector<int64_t> dims = {1, 1, 2, 2};
    const std::vector<int64_t> strides = {4, 4, 2, 1};
    const std::vector<int64_t> lengthDims = {1, 1, 1, 1};
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    for(const int64_t uid : {int64_t{1}, int64_t{2}, int64_t{3}, K_O_UID, K_DUMP_UID})
    {
        tensors.push_back(
            CreateTensorAttributesDirect(b, uid, "t", DataType::FLOAT, &strides, &dims));
    }
    for(const int64_t uid : {SEQ_LEN_Q_UID, SEQ_LEN_KV_UID})
    {
        tensors.push_back(CreateTensorAttributesDirect(
            b, uid, "seq_len", DataType::INT32, &lengthDims, &lengthDims));
    }
    SdpaAttributesBuilder attrs(b);
    attrs.add_q_tensor_uid(1);
    attrs.add_k_tensor_uid(2);
    attrs.add_v_tensor_uid(3);
    attrs.add_o_tensor_uid(K_O_UID);
    attrs.add_dropout_probability(0.5F);
    attrs.add_rng_dump_tensor_uid(K_DUMP_UID);
    attrs.add_padding_mask(true);
    attrs.add_seq_len_q_tensor_uid(SEQ_LEN_Q_UID);
    attrs.add_seq_len_kv_tensor_uid(SEQ_LEN_KV_UID);
    const auto sdpa = attrs.Finish();
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(
        b, "sdpa_fwd", DataType::FLOAT, NodeAttributes::SdpaAttributes, sdpa.Union()));
    b.Finish(CreateGraphDirect(
        b, "test", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes));

    auto bundle = std::make_shared<IntegrationTestBundle>();
    bundle->graphBuffer = b.Release();
    bundle->outputTensorUids = {K_O_UID, K_DUMP_UID};
    const auto recipe = [](int64_t length) {
        return nlohmann::json{{"kind", "values"}, {"values", {length}}, {"repeat", true}};
    };
    bundle->metadata.inputs
        = {{SEQ_LEN_Q_UID, recipe(seqLenQ)}, {SEQ_LEN_KV_UID, recipe(seqLenKv)}};
    return bundle;
}

// Rows below seq_len_q = 1 and keys below seq_len_kv = 2 are live: element (row 1, key 0), which
// the reference's dump gets wrong here, is dead, so the bundle passes. Reading the two lengths
// the other way round makes that element live and fails it.
TEST(TestRngDumpHandoff, DumpDifferenceOnADeadPositionIsNotCompared)
{
    testing_support::HarnessMocks mocks;
    const std::vector<float> engineMask = {1.0F, 0.0F, 0.0F, 1.0F};
    engineDumps(mocks, engineMask);
    std::vector<float> handed;
    referenceWritesDump(mocks, {1.0F, 0.0F, 1.0F, 1.0F}, engineMask, handed);

    ::testing::TestPartResultArray results;
    runCpuVerification(mocks, &results, philoxBundleWithLengths(1, 2));

    EXPECT_FALSE(testing_support::anyFailed(results)) << testing_support::allMessages(results);
}

// Element (row 0, key 1) is live under rows < 1 and keys < 2, and dead the other way round.
TEST(TestRngDumpHandoff, DumpDifferenceOnALivePositionFailsTheBundle)
{
    testing_support::HarnessMocks mocks;
    const std::vector<float> engineMask = {1.0F, 0.0F, 0.0F, 1.0F};
    engineDumps(mocks, engineMask);
    std::vector<float> handed;
    referenceWritesDump(mocks, {1.0F, 1.0F, 0.0F, 1.0F}, engineMask, handed);

    ::testing::TestPartResultArray results;
    runCpuVerification(mocks, &results, philoxBundleWithLengths(1, 2));

    EXPECT_TRUE(testing_support::anyFailed(results));
    EXPECT_THAT(testing_support::allMessages(results),
                ::testing::HasSubstr("batch 0, head 0, row 0, key 1"));
}

// liveLengthsOf reads a seq_len tensor, else a cumulative seq_len tensor, else the ragged layout
// of the operand, and skips nothing when none applies.
TEST(TestRngDumpHandoff, LiveLengthsComeFromSeqLenCumulativeSeqLenOrTheRaggedLayout)
{
    flatbuffers::FlatBufferBuilder b;
    const std::vector<int64_t> dims = {2, 1, 4, 2};
    const std::vector<int64_t> strides = {8, 8, 2, 1};
    const std::vector<int64_t> offsetDims = {3, 1, 1, 1};
    const std::vector<int64_t> offsetStrides = {1, 1, 1, 1};
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(CreateTensorAttributesDirect(b,
                                                   1,
                                                   "ragged_q",
                                                   DataType::FLOAT,
                                                   &strides,
                                                   &dims,
                                                   /*virtual_=*/false,
                                                   TensorValue::NONE,
                                                   flatbuffers::Offset<void>(),
                                                   /*is_runtime_pass_by_value=*/false,
                                                   /*ragged_offset_tensor_uid=*/10));
    tensors.push_back(
        CreateTensorAttributesDirect(b, 2, "plain_k", DataType::FLOAT, &strides, &dims));
    tensors.push_back(CreateTensorAttributesDirect(
        b, 10, "offsets", DataType::INT32, &offsetStrides, &offsetDims));
    b.Finish(CreateGraphDirect(
        b, "test", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, nullptr));
    const auto graph = b.Release();
    const GraphWrapper wrapper(graph.data(), graph.size());

    const auto lengths = [](const std::vector<int32_t>& values) {
        auto tensor = std::make_shared<Tensor<int32_t>>(
            std::vector<int64_t>{static_cast<int64_t>(values.size()), 1, 1, 1});
        tensor->fillWithData(values.data(), values.size() * sizeof(int32_t));
        return tensor;
    };
    TensorMap inputs;
    inputs.emplace(20, lengths({3, 1}));
    inputs.emplace(21, lengths({0, 2, 4}));
    inputs.emplace(10, lengths({0, 6, 10}));
    const auto raggedQ = std::make_shared<Tensor<float>>(dims, strides);
    inputs.emplace(1, raggedQ);
    const auto& attributes = wrapper.getTensorMap();

    // A seq_len tensor wins over everything else.
    EXPECT_EQ(liveLengthsOf(inputs, attributes, {}, 20, 21, 1), (std::vector<int64_t>{3, 1}));
    // A cumulative seq_len tensor holds the lengths' running sums.
    EXPECT_EQ(liveLengthsOf(inputs, attributes, {}, std::nullopt, 21, 1),
              (std::vector<int64_t>{2, 2}));
    // The ragged layout: offsets 0, 6, 10 over a token stride of 2 hold 3 and 2 tokens.
    EXPECT_EQ(liveLengthsOf(inputs, attributes, {}, std::nullopt, std::nullopt, 1),
              (std::vector<int64_t>{3, 2}));
    // Neither a length tensor nor a ragged layout: every position is live.
    EXPECT_TRUE(liveLengthsOf(inputs, attributes, {}, std::nullopt, std::nullopt, 2).empty());
    // A length tensor that is not an input leaves every position live.
    EXPECT_TRUE(liveLengthsOf(inputs, attributes, {}, 99, std::nullopt, 1).empty());
}

TEST(TestRngDumpHandoff, InvalidEngineDumpFailsTheBundle)
{
    // o matches the reference, and rng_dump is never compared by tolerance: only the dump
    // checks can fail it.
    testing_support::HarnessMocks mocks;
    const std::vector<float> engineMask = {1.0F, 0.0F, 0.5F, 1.0F};
    engineDumps(mocks, engineMask);
    std::vector<float> handed;
    referenceWritesDump(mocks, engineMask, engineMask, handed);

    ::testing::TestPartResultArray results;
    runCpuVerification(mocks, &results);

    EXPECT_TRUE(testing_support::anyFailed(results));
    EXPECT_THAT(testing_support::allMessages(results), ::testing::HasSubstr("not 0 or 1"));
}

static Tensor<float> dumpTensor(const std::vector<int64_t>& dims, float value)
{
    Tensor<float> tensor(dims);
    tensor.fillWithValue(value);
    return tensor;
}

TEST(TestRngDumpHandoff, CompareAcceptsEqualDumpsAndNamesTheFirstDifference)
{
    auto engine = dumpTensor({2, 2, 2, 3}, 1.0F);
    auto reference = dumpTensor({2, 2, 2, 3}, 1.0F);
    EXPECT_EQ(compareRngDumps(engine, reference, {}, {}), "");

    reference.setHostValue(0.0F, 1, 1, 0, 2);
    reference.setHostValue(0.0F, 1, 1, 1, 0);
    EXPECT_THAT(compareRngDumps(engine, reference, {}, {}),
                ::testing::HasSubstr("batch 1, head 1, row 0, key 2"));
}

// Only the rows below seq_len_q and the keys below seq_len_kv of each batch are compared.
TEST(TestRngDumpHandoff, CompareCoversOnlyTheLivePositions)
{
    auto engine = dumpTensor({2, 1, 3, 4}, 1.0F);
    auto reference = dumpTensor({2, 1, 3, 4}, 1.0F);
    // Batch 0 holds 2 rows and 3 keys, batch 1 holds 1 row and 2 keys.
    const std::vector<int64_t> rows = {2, 1};
    const std::vector<int64_t> keys = {3, 2};
    reference.setHostValue(0.0F, 0, 0, 2, 0);
    reference.setHostValue(0.0F, 0, 0, 1, 3);
    reference.setHostValue(0.0F, 1, 0, 1, 0);
    reference.setHostValue(0.0F, 1, 0, 0, 2);
    EXPECT_EQ(compareRngDumps(engine, reference, rows, keys), "");

    reference.setHostValue(0.0F, 1, 0, 0, 1);
    EXPECT_THAT(compareRngDumps(engine, reference, rows, keys),
                ::testing::HasSubstr("batch 1, head 0, row 0, key 1"));
}

TEST(TestRngDumpHandoff, CompareRejectsANanAndMismatchedShapes)
{
    auto engine = dumpTensor({1, 1, 2, 2}, 1.0F);
    auto reference = dumpTensor({1, 1, 2, 2}, std::numeric_limits<float>::quiet_NaN());
    EXPECT_NE(compareRngDumps(engine, reference, {}, {}), "");
    auto wrongDims = dumpTensor({1, 1, 2, 3}, 1.0F);
    EXPECT_NE(compareRngDumps(engine, wrongDims, {}, {}), "");
    EXPECT_NE(compareRngDumps(engine, engine, {1, 1}, {}), "");
}

TEST(TestRngDumpHandoff, FindsTheTensorsTheLiveLengthsComeFrom)
{
    const auto graph = buildSdpaGraph(0.25F, 9);
    const auto found = findSdpaRngDumps(GraphWrapper(graph.data(), graph.size()));
    ASSERT_EQ(found.size(), 1U);
    EXPECT_EQ(found[0].lengths.qUid, 1);
    EXPECT_EQ(found[0].lengths.kUid, 2);
    EXPECT_FALSE(found[0].lengths.seqLenQUid.has_value());
    EXPECT_FALSE(found[0].lengths.cuSeqLenKvUid.has_value());
}

TEST(TestRngDumpHandoff, CheckIgnoresDeadPositionsWithNanAndZeroTails)
{
    // Dead positions past liveRows/liveKeys containing quiet_NaN() pass checkRngDump.
    auto nanDead = dumpTensor({1, 1, 2, 2}, std::numeric_limits<float>::quiet_NaN());
    nanDead.setHostValue(1.0F, 0, 0, 0, 0);
    nanDead.setHostValue(0.0F, 0, 0, 0, 1);
    EXPECT_EQ(checkRngDump(nanDead, 0.5F, {1}, {2}), "");

    // Large zero-filled dead tails do not bias the live keep-rate bound.
    auto zeroTail = dumpTensor({1, 1, 4, 1024}, 0.0F);
    for(int64_t j = 0; j < 1024; ++j)
    {
        zeroTail.setHostValue((j % 2 == 0) ? 1.0F : 0.0F, 0, 0, 0, j);
    }
    EXPECT_EQ(checkRngDump(zeroTail, 0.5F, {1}, {1024}), "");
}

TEST(TestRngDumpHandoff, CheckIgnoresNanInStrideGaps)
{
    // Non-packed strides leave unused gaps between rows; fill the whole buffer with NaN
    // and write valid 0/1 bits only to the 4 live strided elements.
    Tensor<float> strided({1, 1, 2, 2}, {12, 12, 4, 1});
    const std::vector<float> nanBuf(strided.elementSpace(),
                                    std::numeric_limits<float>::quiet_NaN());
    strided.fillWithData(nanBuf.data(), nanBuf.size() * sizeof(float));
    strided.setHostValue(1.0F, 0, 0, 0, 0);
    strided.setHostValue(0.0F, 0, 0, 0, 1);
    strided.setHostValue(0.0F, 0, 0, 1, 0);
    strided.setHostValue(1.0F, 0, 0, 1, 1);
    EXPECT_EQ(checkRngDump(strided, 0.5F), "");
}

TEST(TestRngDumpHandoff, CheckRejectsInvalidDropoutProbability)
{
    auto zeros = dumpTensor({1, 1, 2, 2}, 0.0F);
    for(const float badProb : {-0.1F,
                               1.1F,
                               std::numeric_limits<float>::quiet_NaN(),
                               std::numeric_limits<float>::infinity(),
                               -std::numeric_limits<float>::infinity()})
    {
        EXPECT_NE(checkRngDump(zeros, badProb).find("dropout_probability"), std::string::npos)
            << "prob=" << badProb;
    }
}

TEST(TestRngDumpHandoff, DeadPositionsLeftAtNanSentinelPassEndToEnd)
{
    testing_support::HarnessMocks mocks;
    const std::vector<float> liveValues = {1.0F, 0.0F};
    const std::vector<float> fullOutput = {1.0F, 0.0F, 0.0F, 0.0F};
    ON_CALL(mocks.engineRunner, execute(::testing::_, ::testing::_, ::testing::_))
        .WillByDefault([liveValues,
                        fullOutput](GraphSession&,
                                    const std::optional<LoadedEngine>&,
                                    hipdnn_integration_tests::VariantPack& variantPack) {
            // Write only the 2 live slots (row 0, keys 0..1); dead slots stay at quiet_NaN().
            auto* dump = static_cast<float*>(variantPack.at(K_DUMP_UID));
            dump[0] = liveValues[0];
            dump[1] = liveValues[1];
            std::copy(
                fullOutput.begin(), fullOutput.end(), static_cast<float*>(variantPack.at(K_O_UID)));
            return EngineOpResult::succeeded();
        });
    std::vector<float> handed;
    referenceWritesDump(mocks, {1.0F, 0.0F, 1.0F, 1.0F}, fullOutput, handed);

    ::testing::TestPartResultArray results;
    runCpuVerification(mocks, &results, philoxBundleWithLengths(1, 2));

    EXPECT_FALSE(testing_support::anyFailed(results)) << testing_support::allMessages(results);
}

TEST(TestRngDumpHandoff, LiveLengthsOfRejectsNegativeSeqLenAndMalformedCuSeqLen)
{
    flatbuffers::FlatBufferBuilder b;
    const std::vector<int64_t> dims = {2, 1, 4, 2};
    const std::vector<int64_t> strides = {8, 8, 2, 1};
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(CreateTensorAttributesDirect(b, 1, "q", DataType::FLOAT, &strides, &dims));
    b.Finish(CreateGraphDirect(
        b, "test", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, nullptr));
    const auto graph = b.Release();
    const GraphWrapper wrapper(graph.data(), graph.size());
    const auto& attributes = wrapper.getTensorMap();

    const auto makeInt32 = [](const std::vector<int32_t>& values) {
        auto t = std::make_unique<Tensor<int32_t>>(
            std::vector<int64_t>{static_cast<int64_t>(values.size())}, std::vector<int64_t>{1});
        t->fillWithData(values.data(), values.size() * sizeof(int32_t));
        return t;
    };

    TensorMap inputs;
    inputs.emplace(10, makeInt32({2, -1}));
    inputs.emplace(11, makeInt32({0, 4, 2}));
    inputs.emplace(12, makeInt32({-1, 2}));
    inputs.emplace(13, makeInt32({0}));

    EXPECT_THROW(liveLengthsOf(inputs, attributes, {}, 10, std::nullopt, 1), std::invalid_argument);
    EXPECT_THROW(liveLengthsOf(inputs, attributes, {}, std::nullopt, 11, 1), std::invalid_argument);
    EXPECT_THROW(liveLengthsOf(inputs, attributes, {}, std::nullopt, 12, 1), std::invalid_argument);
    EXPECT_THROW(liveLengthsOf(inputs, attributes, {}, std::nullopt, 13, 1), std::invalid_argument);
}

TEST(TestRngDumpHandoff, CheckAndCompareRejectNegativeLiveLengths)
{
    auto dump = dumpTensor({1, 1, 2, 2}, 1.0F);
    EXPECT_NE(checkRngDump(dump, 0.5F, {-1}, {}).find("negative"), std::string::npos);
    EXPECT_NE(checkRngDump(dump, 0.5F, {}, {-1}).find("negative"), std::string::npos);
    EXPECT_NE(compareRngDumps(dump, dump, {-1}, {}).find("negative"), std::string::npos);
    EXPECT_NE(compareRngDumps(dump, dump, {}, {-1}).find("negative"), std::string::npos);
}

TEST(TestRngDumpHandoff, BenchmarkReferenceRecordsMismatchOnCheckAndCompareRngDumpFailure)
{
    using hipdnn_integration_tests::ReferenceBenchmarkStatus;
    testing_support::ensureTestConfigInitialized();

    const auto runWithBenchmark = [](const std::vector<float>& engineMask,
                                     const std::vector<float>& refMask) {
        testing_support::HarnessMocks mocks;
        engineDumps(mocks, engineMask);
        std::vector<float> handed;
        referenceWritesDump(mocks, refMask, engineMask, handed);

        auto policy = testing_support::hostPolicy(hipdnn_integration_tests::VerificationMode::CPU);
        policy.benchmarkReference = true;
        IntegrationBundleVerificationHarness harness(mocks.dependencies(policy));
        harness.setBundle(philoxBundle(), "rng-dump-benchmark-bundle");

        ::testing::TestPartResultArray results;
        testing_support::driveHarness(harness, &results);
        EXPECT_TRUE(testing_support::anyFailed(results));
        ASSERT_EQ(harness.referenceBenchmarks().size(), 1U);
        EXPECT_EQ(harness.referenceBenchmarks()[0].status, ReferenceBenchmarkStatus::MISMATCH);
        EXPECT_TRUE(harness.referenceBenchmarks()[0].hasSample());
    };

    // checkRngDump failure (non-binary 0.5F value)
    runWithBenchmark({1.0F, 0.0F, 0.5F, 1.0F}, {1.0F, 0.0F, 0.5F, 1.0F});
    // compareRngDumps failure (both valid 0/1 masks, but different)
    runWithBenchmark({1.0F, 0.0F, 0.0F, 1.0F}, {1.0F, 0.0F, 1.0F, 0.0F});
}
