// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <cstddef>
#include <filesystem>
#include <gtest/gtest.h>
#include <optional>

#include "engines/gfx1250_sdpa_engine/AlgorithmPlans.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/KernelIngestorEngine.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaRdnaTestGraphs.hpp"
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/NativeRegistry.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>

namespace hip_kernel_provider::kernel_ingestor_engine::testing
{
namespace
{
constexpr size_t WORKSPACE_SLACK = 31;
constexpr size_t FOUR_SPLIT_BYTES = 2129920 + WORKSPACE_SLACK;
constexpr size_t TWO_SPLIT_BYTES = 1064960 + WORKSPACE_SLACK;

SdpaGraphSpec qualifiedSpec()
{
    SdpaGraphSpec spec;
    spec.dataType = hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16;
    spec.layout = SdpaLayout::BSHD;
    spec.batch = 1;
    spec.heads = 32;
    spec.kvHeads = 8;
    spec.seqLenQ = 32;
    spec.seqLenKv = 8192;
    spec.headDim = 128;
    return spec;
}

std::optional<size_t> workspaceFor(const SdpaGraphSpec& spec, size_t cap)
{
    hipdnn_plugin_sdk::ingestor::DeviceProperties properties{};
    properties.gcnArchName = "gfx1250";
    properties.warpSize = 32;
    const GraphFixture graph(buildFlydslSdpaRdnaGraph(spec), properties);
    return gfx1250_sdpa_engine::forwardWorkspace(graph.context(), cap);
}

TEST(TestGfx1250SplitKv, QualifiedQ32ScheduleHonorsExactWorkspaceBoundaries)
{
    const auto spec = qualifiedSpec();
    EXPECT_EQ(workspaceFor(spec, FOUR_SPLIT_BYTES + 1), FOUR_SPLIT_BYTES);
    EXPECT_EQ(workspaceFor(spec, FOUR_SPLIT_BYTES), FOUR_SPLIT_BYTES);
    EXPECT_EQ(workspaceFor(spec, FOUR_SPLIT_BYTES - 1), TWO_SPLIT_BYTES);
    EXPECT_EQ(workspaceFor(spec, TWO_SPLIT_BYTES), TWO_SPLIT_BYTES);
    EXPECT_EQ(workspaceFor(spec, TWO_SPLIT_BYTES - 1), 0U);
}

TEST(TestGfx1250SplitKv, NearbyGraphsKeepTheirIncumbentSchedules)
{
    auto spec = qualifiedSpec();
    spec.dataType = hipdnn_flatbuffers_sdk::data_objects::DataType::HALF;
    EXPECT_EQ(workspaceFor(spec, FOUR_SPLIT_BYTES), TWO_SPLIT_BYTES);

    spec = qualifiedSpec();
    spec.layout = SdpaLayout::BHSD;
    EXPECT_EQ(workspaceFor(spec, FOUR_SPLIT_BYTES), TWO_SPLIT_BYTES);

    spec = qualifiedSpec();
    spec.seqLenKv = 8193;
    EXPECT_EQ(workspaceFor(spec, FOUR_SPLIT_BYTES), TWO_SPLIT_BYTES);

    spec = qualifiedSpec();
    spec.mask = SdpaMask::TOP_LEFT_CAUSAL;
    EXPECT_EQ(workspaceFor(spec, FOUR_SPLIT_BYTES), 0U);
}

TEST(TestGfx1250SplitKv, RejectsMismatchedMmaCoreMode)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;

    auto spec = qualifiedSpec();
    spec.mmaCoreMode = DataType::BFLOAT16;
    EXPECT_EQ(workspaceFor(spec, FOUR_SPLIT_BYTES), FOUR_SPLIT_BYTES);

    spec.mmaCoreMode = DataType::HALF;
    EXPECT_EQ(workspaceFor(spec, FOUR_SPLIT_BYTES), FOUR_SPLIT_BYTES);

    spec.mmaCoreMode = DataType::FLOAT;
    EXPECT_FALSE(workspaceFor(spec, FOUR_SPLIT_BYTES).has_value());
}

TEST(TestGfx1250SplitKv, NativeHooksScoreAndMatchSplitCandidates)
{
    registerNativeIngestorSymbols();
    const auto kernelMatch = hipdnn_plugin_sdk::ingestor::KernelMatcherRegistry::resolve(
        "hipkernel.gfx1250_sdpa_split_kv.kernel_match");
    const auto score = hipdnn_plugin_sdk::ingestor::ScoreRegistry::resolve(
        "hipkernel.gfx1250_sdpa_split_kv.score");

    hipdnn_plugin_sdk::ingestor::DeviceProperties properties{};
    properties.gcnArchName = "gfx1250";
    properties.warpSize = 32;
    const GraphFixture graph(buildFlydslSdpaRdnaGraph(qualifiedSpec()), properties);
    const auto ctx = graph.context();
    const hipdnn_plugin_sdk::ingestor::BoundTokens emptyBound;

    const auto makeCandidate = [](std::string moduleName, int64_t splits) {
        hipdnn_plugin_sdk::ingestor::KernelDefinition def;
        def.metadata["module"] = std::move(moduleName);
        def.metadata["splits"] = splits;
        return def;
    };

    const auto split4 = makeCandidate("Gfx1250SplitKv", 4);
    const auto split2 = makeCandidate("Gfx1250SplitKv", 2);
    const auto prefix2 = makeCandidate("Gfx1250Fp32Prefix", 2);
    const auto invalid = makeCandidate("Gfx1250SplitKv", 0);

    EXPECT_DOUBLE_EQ(score(ctx, emptyBound, split4), 4.0);
    EXPECT_DOUBLE_EQ(score(ctx, emptyBound, split2), 2.0);
    EXPECT_DOUBLE_EQ(score(ctx, emptyBound, prefix2), 2.0);
    EXPECT_DOUBLE_EQ(score(ctx, emptyBound, invalid), 0.0);

    EXPECT_TRUE(kernelMatch(ctx, emptyBound, split4));
    EXPECT_TRUE(kernelMatch(ctx, emptyBound, split2));
    EXPECT_FALSE(kernelMatch(ctx, emptyBound, prefix2));
    EXPECT_FALSE(kernelMatch(ctx, emptyBound, invalid));
}

TEST(TestGfx1250SplitKv, RejectsInvalidPagedBlockTableAndTokenCount)
{
    namespace fb = hipdnn_flatbuffers_sdk::data_objects;

    const auto buildPaged = [](int64_t batch,
                               int64_t pages,
                               int64_t tokens,
                               const std::vector<int64_t>& tableDims,
                               const std::vector<int64_t>& tableStrides,
                               int64_t maxSeqLenKv) {
        flatbuffers::FlatBufferBuilder fbb;
        constexpr int64_t HEADS = 8;
        constexpr int64_t KV_HEADS = 2;
        constexpr int64_t SQ = 4;
        constexpr int64_t DIM = 128;

        const auto mkTensor = [&](int64_t uid,
                                  fb::DataType dt,
                                  const std::vector<int64_t>& dims,
                                  const std::vector<int64_t>& strides) {
            return fb::CreateTensorAttributesDirect(
                fbb, uid, "", dt, &strides, &dims, false, fb::TensorValue::NONE, 0);
        };

        const std::vector<int64_t> qDims{batch, HEADS, SQ, DIM};
        const std::vector<int64_t> qStrides{HEADS * SQ * DIM, DIM, HEADS * DIM, 1};
        const std::vector<int64_t> kvDims{pages, KV_HEADS, tokens, DIM};
        const std::vector<int64_t> kvStrides{KV_HEADS * std::max<int64_t>(tokens, 1) * DIM,
                                             std::max<int64_t>(tokens, 1) * DIM,
                                             DIM,
                                             1};
        const std::vector<int64_t> lenDims{batch, 1, 1, 1};
        const std::vector<int64_t> lenStrides{1, 1, 1, 1};

        std::vector<flatbuffers::Offset<fb::TensorAttributes>> tensors;
        tensors.push_back(mkTensor(1, fb::DataType::BFLOAT16, qDims, qStrides));
        tensors.push_back(mkTensor(2, fb::DataType::BFLOAT16, kvDims, kvStrides));
        tensors.push_back(mkTensor(3, fb::DataType::BFLOAT16, kvDims, kvStrides));
        tensors.push_back(mkTensor(4, fb::DataType::BFLOAT16, qDims, qStrides));
        tensors.push_back(mkTensor(5, fb::DataType::INT32, tableDims, tableStrides));
        tensors.push_back(mkTensor(6, fb::DataType::INT32, tableDims, tableStrides));
        tensors.push_back(mkTensor(7, fb::DataType::INT32, lenDims, lenStrides));
        tensors.push_back(mkTensor(8, fb::DataType::INT32, lenDims, lenStrides));

        fb::SdpaAttributesBuilder sdpa(fbb);
        sdpa.add_q_tensor_uid(1);
        sdpa.add_k_tensor_uid(2);
        sdpa.add_v_tensor_uid(3);
        sdpa.add_o_tensor_uid(4);
        sdpa.add_page_table_k_tensor_uid(5);
        sdpa.add_page_table_v_tensor_uid(6);
        sdpa.add_seq_len_q_tensor_uid(7);
        sdpa.add_seq_len_kv_tensor_uid(8);
        sdpa.add_max_seq_len_kv(static_cast<int32_t>(maxSeqLenKv));
        sdpa.add_attn_scale_value(0.08838834764831845F);
        sdpa.add_diagonal_alignment(fb::DiagonalAlignment::TOP_LEFT);
        const auto sdpaOff = sdpa.Finish();

        const auto node = fb::CreateNodeDirect(
            fbb, "sdpa", fb::DataType::FLOAT, fb::NodeAttributes::SdpaAttributes, sdpaOff.Union());
        const std::vector<flatbuffers::Offset<fb::Node>> nodes{node};
        const auto graph = fb::CreateGraphDirect(fbb,
                                                 "paged_splitkv_test",
                                                 fb::DataType::FLOAT,
                                                 fb::DataType::BFLOAT16,
                                                 fb::DataType::BFLOAT16,
                                                 &tensors,
                                                 &nodes);
        fbb.Finish(graph);
        return fbb;
    };

    const auto check = [&](int64_t batch,
                           int64_t pages,
                           int64_t tokens,
                           const std::vector<int64_t>& tableDims,
                           const std::vector<int64_t>& tableStrides,
                           int64_t maxSeqLenKv) {
        hipdnn_plugin_sdk::ingestor::DeviceProperties properties{};
        properties.gcnArchName = "gfx1250";
        properties.warpSize = 32;
        const GraphFixture graph(
            buildPaged(batch, pages, tokens, tableDims, tableStrides, maxSeqLenKv), properties);
        return gfx1250_sdpa_engine::forwardWorkspace(graph.context(), FOUR_SPLIT_BYTES).has_value();
    };

    // Valid baseline: B=2, 4 pages of 16 tokens, table [2, 1, 4, 1], max_seq_len_kv=64.
    EXPECT_TRUE(check(2, 4, 16, {2, 1, 4, 1}, {4, 4, 1, 1}, 64));
    // tokens <= 0 must be rejected.
    EXPECT_FALSE(check(2, 4, 0, {2, 1, 4, 1}, {4, 4, 1, 1}, 64));
    // Block table batch mismatch.
    EXPECT_FALSE(check(2, 4, 16, {1, 1, 4, 1}, {4, 4, 1, 1}, 64));
    // Block table width mismatch against max_seq_len_kv / tokens.
    EXPECT_FALSE(check(2, 4, 16, {2, 1, 3, 1}, {3, 3, 1, 1}, 64));
    // Block table non-singleton axis 1.
    EXPECT_FALSE(check(2, 4, 16, {2, 2, 4, 1}, {8, 4, 1, 1}, 64));
    // Block table zero stride on non-singleton axis.
    EXPECT_FALSE(check(2, 4, 16, {2, 1, 4, 1}, {4, 4, 0, 1}, 64));
    // Block table negative stride.
    EXPECT_FALSE(check(2, 4, 16, {2, 1, 4, 1}, {-4, 4, 1, 1}, 64));
}

TEST(TestGfx1250SplitKv, DispatchPrepareRejectsOutOfTreeAndSymlinkedKpack)
{
    const auto scratch
        = hipdnn_test_sdk::utilities::claimScratchDirectory("gfx1250_split_kv_kpack_guard");
    const std::filesystem::path tree = scratch.path() / "tree";
    const std::filesystem::path outside = scratch.path() / "outside";
    ASSERT_TRUE(std::filesystem::create_directories(tree));
    ASSERT_TRUE(std::filesystem::create_directories(outside));

    hipdnn_plugin_sdk::ingestor::DeviceProperties properties{};
    properties.gcnArchName = "gfx1250";
    properties.warpSize = 32;
    const GraphFixture graph(buildFlydslSdpaRdnaGraph(qualifiedSpec()), properties);

    registerNativeIngestorSymbols();
    const auto* handler = hipdnn_plugin_sdk::ingestor::DispatchRegistry<Handle>::resolve(
        "hipkernel.gfx1250_sdpa_split_kv.dispatch");
    ASSERT_NE(handler, nullptr);

    hipdnn_plugin_sdk::ingestor::KernelDefinition kernel;
    kernel.name = "gfx1250_sdpa_split_kv.split_kv.s1";
    kernel.originDirectory = tree;
    kernel.treeRoot = tree;
    kernel.metadata["module"] = std::string("Gfx1250SplitKv");
    kernel.metadata["splits"] = int64_t{1};
    kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::KPACK;
    kernel.source.tocKey = "Gfx1250SplitKv/gfx1250";
    kernel.source.symbol = "hkp_splitkv_merge_bf16_128";
    kernel.source.sha256 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    kernel.source.library = "../outside/evil.kpack";

    try
    {
        static_cast<void>(handler->prepare(graph.context(), {}, kernel));
        FAIL() << "expected out-of-tree kpack to be rejected";
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& error)
    {
        EXPECT_EQ(error.getStatus(), HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
        EXPECT_NE(std::string(error.what()).find("outside the descriptor tree"), std::string::npos)
            << error.what();
    }

    std::error_code ec;
    const std::filesystem::path link = tree / "link";
    std::filesystem::create_directory_symlink(outside, link, ec);
    if(ec)
    {
        GTEST_SKIP() << "cannot create directory symlink: " << ec.message();
    }
    kernel.source.library = "link/evil.kpack";
    try
    {
        static_cast<void>(handler->prepare(graph.context(), {}, kernel));
        FAIL() << "expected symlinked kpack to be rejected";
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& error)
    {
        EXPECT_EQ(error.getStatus(), HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
        EXPECT_NE(std::string(error.what()).find("reaches its target through the link"),
                  std::string::npos)
            << error.what();
    }
}
} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine::testing
