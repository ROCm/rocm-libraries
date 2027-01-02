// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Ragged SDPA graphs that no native ragged plan accepts (backward, or a forward with a bias) run
// through the ragged-as-dense rewrite in both executors; the GPU result must equal the CPU one.
// The registry and executor routing between the dense, native ragged and rewritten paths is
// checked here too.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/FloatOperandTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/RaggedLayoutTestSupport.hpp>
#include <hipdnn_test_sdk/utilities/RaggedSdpaDensifyTestGraphs.hpp>
#include <hipdnn_test_sdk/utilities/RaggedSdpaGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/RaggedSdpaTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/CpuReferenceGraphExecutor.hpp>

#include "SdpaFwdGraphTestUtils.hpp"
#include "harness/gpu-graph-executor/GpuReferenceGraphExecutor.hpp"
#include "harness/gpu-graph-executor/detail/GpuPlanBuilderRegistry.hpp"
#include "harness/gpu-graph-executor/detail/GpuSdpaFwdPlan.hpp"
#include "harness/gpu-graph-executor/detail/GpuSdpaRaggedFwdPlan.hpp"

using namespace hipdnn_test_sdk::utilities::ragged_densify_test;
using hipdnn_test_sdk::utilities::ragged_layout_test::stridedAuxBuffer;

namespace
{

// Runs `graph` on the CPU executor (host buffers) and the GPU executor (device copies of the same
// buffers) and compares every output buffer element by element. The token offsets are always
// bound; intInputs adds INT32 inputs (seq_len tensors, page tables). With auxStride > 1 the token
// offsets and seq_len values sit at that batch stride in both executors' buffers (the graph must
// declare it, see withAuxStrides), the slots between them poisoned.
void expectGpuMatchesCpu(std::vector<uint8_t> graph,
                         const std::unordered_map<int64_t, std::vector<float>>& inputs,
                         const std::unordered_map<int64_t, size_t>& outputSizes,
                         float tolerance,
                         std::unordered_map<int64_t, std::vector<int32_t>> intInputs = {},
                         int64_t auxStride = 1)
{
    intInputs.emplace(Q_OFFSETS, Q_TOKENS);
    intInputs.emplace(KV_OFFSETS, KV_TOKENS);
    for(const int64_t uid : {Q_OFFSETS, KV_OFFSETS, SEQ_Q, SEQ_KV})
    {
        const auto it = intInputs.find(uid);
        if(it == intInputs.end() || auxStride == 1)
        {
            continue;
        }
        it->second = stridedAuxBuffer(it->second, auxStride);
    }

    // CPU: host buffers.
    std::unordered_map<int64_t, std::vector<float>> cpuData = inputs;
    std::unordered_map<int64_t, void*> cpuPack;
    for(auto& [uid, values] : intInputs)
    {
        cpuPack[uid] = values.data();
    }
    for(auto& [uid, values] : cpuData)
    {
        cpuPack[uid] = values.data();
    }
    for(const auto& [uid, size] : outputSizes)
    {
        cpuData[uid].assign(size, std::numeric_limits<float>::quiet_NaN());
        cpuPack[uid] = cpuData[uid].data();
    }
    hipdnn_test_sdk::utilities::CpuReferenceGraphExecutor cpu;
    ASSERT_TRUE(cpu.isApplicable(graph.data(), graph.size()));
    cpu.execute(graph.data(), graph.size(), cpuPack);

    // GPU: the same values in device memory.
    std::unordered_map<int64_t, Tensor<float>> gpuFloat;
    std::unordered_map<int64_t, void*> gpuPack;
    for(const auto& [uid, values] : inputs)
    {
        auto& t = gpuFloat.emplace(uid, Tensor<float>({static_cast<int64_t>(values.size())}))
                      .first->second;
        std::memcpy(t.memory().hostData(), values.data(), values.size() * sizeof(float));
        gpuPack[uid] = t.memory().deviceData();
    }
    for(const auto& [uid, size] : outputSizes)
    {
        auto& t = gpuFloat.emplace(uid, Tensor<float>({static_cast<int64_t>(size)})).first->second;
        t.fillWithValue(std::numeric_limits<float>::quiet_NaN());
        gpuPack[uid] = t.memory().deviceData();
    }
    std::unordered_map<int64_t, Tensor<int32_t>> gpuInt;
    for(const auto& [uid, values] : intInputs)
    {
        auto& t = gpuInt.emplace(uid, Tensor<int32_t>({static_cast<int64_t>(values.size())}))
                      .first->second;
        std::memcpy(t.memory().hostData(), values.data(), values.size() * sizeof(int32_t));
        gpuPack[uid] = t.memory().deviceData();
    }

    hipdnn_integration_tests::gpu_graph_executor::GpuReferenceGraphExecutor gpu;
    ASSERT_TRUE(gpu.isApplicable(graph.data(), graph.size()));
    gpu.execute(graph.data(), graph.size(), gpuPack);

    for(const auto& [uid, size] : outputSizes)
    {
        auto& t = gpuFloat.at(uid);
        t.memory().markDeviceModified();
        const auto* got = t.memory().hostData();
        const auto& want = cpuData.at(uid);
        for(size_t i = 0; i < size; ++i)
        {
            ASSERT_FALSE(std::isnan(want[i])) << "CPU left output " << uid << "[" << i << "]";
            EXPECT_NEAR(got[i], want[i], tolerance) << "output " << uid << "[" << i << "]";
        }
    }
}

// The forward graph with seq_len_q/kv bound to the node (INT32 [B, 1, 1, 1], uids SEQ_Q/SEQ_KV).
std::vector<uint8_t> withSeqLens(const std::vector<uint8_t>& graph)
{
    return editGraph(graph, [](GraphT& g) {
        for(const int64_t uid : {SEQ_Q, SEQ_KV})
        {
            g.tensors.push_back(tensor(uid, DataType::INT32, {B, 1, 1, 1}, {1, 1, 1, 1}));
        }
        auto* attrs = g.nodes.at(0)->attributes.AsSdpaAttributes();
        attrs->seq_len_q_tensor_uid = SEQ_Q;
        attrs->seq_len_kv_tensor_uid = SEQ_KV;
        attrs->padding_mask = true;
    });
}

// The forward graph with cu_seq_len_q/kv bound to the node (INT32 [B + 1, 1, 1, 1]).
std::vector<uint8_t> withCuSeqLens(const std::vector<uint8_t>& graph)
{
    return editGraph(graph, [](GraphT& g) {
        for(const int64_t uid : {SEQ_Q, SEQ_KV})
        {
            g.tensors.push_back(tensor(uid, DataType::INT32, {B + 1, 1, 1, 1}, {1, 1, 1, 1}));
        }
        auto* attrs = g.nodes.at(0)->attributes.AsSdpaAttributes();
        attrs->cu_seq_len_q_tensor_uid = SEQ_Q;
        attrs->cu_seq_len_kv_tensor_uid = SEQ_KV;
        attrs->padding_mask = true;
    });
}

// The graph with the token offsets and seq_len tensors (those it has) at batch stride `stride`.
std::vector<uint8_t> withAuxStrides(const std::vector<uint8_t>& graph, int64_t stride)
{
    return editGraph(graph, [&](GraphT& g) {
        for(const auto& attrs : g.tensors)
        {
            if(attrs->uid == Q_OFFSETS || attrs->uid == KV_OFFSETS || attrs->uid == SEQ_Q
               || attrs->uid == SEQ_KV)
            {
                attrs->strides = {stride, 1, 1, 1};
            }
        }
    });
}

constexpr int64_t ROUTE_Q_UID = 10;
constexpr int64_t ROUTE_K_UID = 11;
constexpr int64_t ROUTE_V_UID = 12;
constexpr int64_t ROUTE_O_UID = 13;
constexpr int64_t ROUTE_OFFSET_Q_UID = 20;
constexpr int64_t ROUTE_OFFSET_KV_UID = 21;
constexpr int64_t ROUTE_DESCALE_Q_UID = 30;
constexpr int64_t ROUTE_DESCALE_K_UID = 31;
constexpr int64_t ROUTE_DESCALE_V_UID = 32;

// One ragged batch. Only dtypes and ragged_offset matter for routing, not the shape.
const std::vector<int64_t> ROUTE_DIMS = hipdnn_test_sdk::utilities::raggedDims(1, 8, 2, 16);

const hipdnn_integration_tests::gpu_graph_executor::detail::GpuOperationSignatureKey DENSE_SDPA_KEY{
    NodeAttributes::SdpaAttributes};
const hipdnn_integration_tests::gpu_graph_executor::detail::GpuOperationSignatureKey
    RAGGED_SDPA_KEY{NodeAttributes::SdpaAttributes,
                    hipdnn_integration_tests::gpu_graph_executor::detail::GpuPlanVariant::RAGGED};

// The registry GpuReferenceGraphExecutor looks nodes up in must hold the native ragged builder
// under the ragged key. Returns whether that builder takes the graph's node. isApplicable alone
// cannot show the routing: a ragged node the ragged plan declines still runs through the
// executor's dense rewrite.
bool raggedKeyedBuilderTakesNode(const std::vector<uint8_t>& graph)
{
    using namespace hipdnn_integration_tests::gpu_graph_executor::detail;
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graphWrap(graph.data(),
                                                                               graph.size());
    const GpuPlanBuilderRegistry registry;
    const auto& builder = registry.getPlanBuilder(RAGGED_SDPA_KEY);
    EXPECT_NE(dynamic_cast<const GpuSdpaRaggedFwdPlanBuilder*>(&builder), nullptr);
    return builder.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap());
}

// Whether the builder under the plain (dense) key takes the graph's node.
bool denseKeyedBuilderTakesNode(const std::vector<uint8_t>& graph)
{
    using namespace hipdnn_integration_tests::gpu_graph_executor::detail;
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graphWrap(graph.data(),
                                                                               graph.size());
    const GpuPlanBuilderRegistry registry;
    const auto& builder = registry.getPlanBuilder(DENSE_SDPA_KEY);
    EXPECT_NE(dynamic_cast<const GpuSdpaFwdPlanBuilder*>(&builder), nullptr);
    return builder.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap());
}

std::vector<uint8_t> toBytes(const flatbuffers::FlatBufferBuilder& builder)
{
    return {builder.GetBufferPointer(), builder.GetBufferPointer() + builder.GetSize()};
}

} // namespace

// seq_len shorter than the offset block: the live K/V rows are seq_len_kv, not the block, so the
// padding rows of each block must not reach the softmax. Bias keeps the graph on the densify
// path.
TEST(TestGpuRaggedSdpaDensifyDevice, SeqLenShorterThanBlockMatchesCpu)
{
    SKIP_IF_NO_DEVICES();
    std::vector<float> bias(static_cast<size_t>(SQ * SKV));
    for(size_t i = 0; i < bias.size(); ++i)
    {
        bias[i] = static_cast<float>(i % 5) * 0.25F - 0.5F;
    }
    expectGpuMatchesCpu(
        withSeqLens(raggedGraph(false, true)),
        {{Q, packedValues(10, H * D, 61)},
         {K, packedValues(13, H * D, 62)},
         {V, packedValues(13, H * D, 63)},
         {BIAS, bias}},
        {{O, static_cast<size_t>(10 * H * D)}, {STATS, static_cast<size_t>(10 * H)}},
        1e-5F,
        {{SEQ_Q, {4, 6}}, {SEQ_KV, {6, 3}}});
}

// Same densify path (bias forces executeRaggedAsDense) with cu_seq_len_q/kv instead of seq_len_q/kv.
TEST(TestGpuRaggedSdpaDensifyDevice, CuSeqLenShorterThanBlockMatchesCpu)
{
    SKIP_IF_NO_DEVICES();
    std::vector<float> bias(static_cast<size_t>(SQ * SKV));
    for(size_t i = 0; i < bias.size(); ++i)
    {
        bias[i] = static_cast<float>(i % 5) * 0.25F - 0.5F;
    }
    expectGpuMatchesCpu(
        withCuSeqLens(raggedGraph(false, true)),
        {{Q, packedValues(10, H * D, 61)},
         {K, packedValues(13, H * D, 62)},
         {V, packedValues(13, H * D, 63)},
         {BIAS, bias}},
        {{O, static_cast<size_t>(10 * H * D)}, {STATS, static_cast<size_t>(10 * H)}},
        1e-5F,
        {{SEQ_Q, {0, 4, 10}}, {SEQ_KV, {0, 6, 9}}});
}

// The same, with the token offsets and seq_len tensors at batch stride 2 and the odd slots
// poisoned: both executors' densify paths must read element b at b * 2.
TEST(TestGpuRaggedSdpaDensifyDevice, StridedSeqLenMatchesCpu)
{
    SKIP_IF_NO_DEVICES();
    std::vector<float> bias(static_cast<size_t>(SQ * SKV));
    for(size_t i = 0; i < bias.size(); ++i)
    {
        bias[i] = static_cast<float>(i % 5) * 0.25F - 0.5F;
    }
    expectGpuMatchesCpu(
        withAuxStrides(withSeqLens(raggedGraph(false, true)), 2),
        {{Q, packedValues(10, H * D, 61)},
         {K, packedValues(13, H * D, 62)},
         {V, packedValues(13, H * D, 63)},
         {BIAS, bias}},
        {{O, static_cast<size_t>(10 * H * D)}, {STATS, static_cast<size_t>(10 * H)}},
        1e-5F,
        {{SEQ_Q, {4, 6}}, {SEQ_KV, {6, 3}}},
        2);
}

TEST(TestGpuRaggedSdpaDensifyDevice, ForwardWithBiasMatchesCpu)
{
    SKIP_IF_NO_DEVICES();
    std::vector<float> bias(static_cast<size_t>(SQ * SKV));
    for(size_t i = 0; i < bias.size(); ++i)
    {
        bias[i] = static_cast<float>(i % 7) * 0.25F - 0.75F;
    }
    expectGpuMatchesCpu(
        raggedGraph(false, true),
        {{Q, packedValues(10, H * D, 31)},
         {K, packedValues(13, H * D, 32)},
         {V, packedValues(13, H * D, 33)},
         {BIAS, bias}},
        {{O, static_cast<size_t>(10 * H * D)}, {STATS, static_cast<size_t>(10 * H)}},
        1e-5F);
}

// Philox dropout over packed operands with a dense RNG dump (SEM-015): both executors draw the
// mask of the padded twin from the seed and offset through the dense rewrite and write it into
// the dump, so the outputs and the dump are equal.
TEST(TestGpuRaggedSdpaDensifyDevice, PhiloxDropoutWithItsDumpMatchesCpu)
{
    SKIP_IF_NO_DEVICES();
    // The INT64 seed and offset, each as two INT32 words (little-endian).
    expectGpuMatchesCpu(withPhiloxDropout(raggedGraph(false, false), 0.25F),
                        {{Q, packedValues(10, H * D, 51)},
                         {K, packedValues(13, H * D, 52)},
                         {V, packedValues(13, H * D, 53)}},
                        {{O, static_cast<size_t>(10 * H * D)},
                         {STATS, static_cast<size_t>(10 * H)},
                         {RNG_DUMP, static_cast<size_t>(B * H * SQ * SKV)}},
                        1e-5F,
                        {{SEED, {1234, 0}}, {OFFSET, {8, 0}}});
}

// Philox dropout over packed operands without a dump: the GPU executor draws the mask of the
// padded twin from the seed and offset, and equals the CPU executor.
TEST(TestGpuRaggedSdpaDensifyDevice, PhiloxDropoutWithoutADumpMatchesCpu)
{
    SKIP_IF_NO_DEVICES();
    const auto graph
        = editGraph(withPhiloxDropout(raggedGraph(false, false), 0.25F), [](GraphT& g) {
              g.nodes.front()->attributes.AsSdpaAttributes()->rng_dump_tensor_uid.reset();
              g.tensors.erase(std::remove_if(g.tensors.begin(),
                                             g.tensors.end(),
                                             [](const auto& t) {
                                                 return t->uid == static_cast<int64_t>(RNG_DUMP);
                                             }),
                              g.tensors.end());
          });
    expectGpuMatchesCpu(
        graph,
        {{Q, packedValues(10, H * D, 61)},
         {K, packedValues(13, H * D, 62)},
         {V, packedValues(13, H * D, 63)}},
        {{O, static_cast<size_t>(10 * H * D)}, {STATS, static_cast<size_t>(10 * H)}},
        1e-5F,
        {{SEED, {1234, 0}}, {OFFSET, {8, 0}}});
}

TEST(TestGpuRaggedSdpaDensifyDevice, BackwardMatchesCpu)
{
    SKIP_IF_NO_DEVICES();
    // O and the LSE need not come from a forward pass for a CPU/GPU comparison; any finite values
    // exercise the same arithmetic in both executors.
    std::vector<float> lse(static_cast<size_t>(10 * H));
    for(size_t i = 0; i < lse.size(); ++i)
    {
        lse[i] = 1.0F + 0.1F * static_cast<float>(i % 5);
    }
    expectGpuMatchesCpu(raggedGraph(true, false),
                        {{Q, packedValues(10, H * D, 41)},
                         {K, packedValues(13, H * D, 42)},
                         {V, packedValues(13, H * D, 43)},
                         {O, packedValues(10, H * D, 44)},
                         {DO, packedValues(10, H * D, 45)},
                         {STATS, lse}},
                        {{DQ, static_cast<size_t>(10 * H * D)},
                         {DK, static_cast<size_t>(13 * H * D)},
                         {DV, static_cast<size_t>(13 * H * D)}},
                        1e-4F);
}

// vLLM's shape: ragged Q over a paged K/V cache, with and without a sink, through the rewrite.
// The unreferenced cache block holds NaN.
TEST(TestGpuRaggedSdpaDensifyDevice, RaggedQOverPagedKvMatchesCpu)
{
    SKIP_IF_NO_DEVICES();
    const auto cacheSize = static_cast<size_t>(NUM_BLOCKS * H * BLOCK * D);
    const auto cache = [&](unsigned seed) {
        auto values = packedValues(NUM_BLOCKS * BLOCK, H * D, seed);
        for(size_t i = 0; i < cacheSize; ++i)
        {
            if(static_cast<int64_t>(i) / (H * BLOCK * D) == 2)
            {
                values[i] = std::numeric_limits<float>::quiet_NaN();
            }
        }
        return values;
    };
    std::vector<int32_t> seqQ;
    std::vector<int32_t> seqKv;
    for(int64_t b = 0; b < B; ++b)
    {
        seqQ.push_back(static_cast<int32_t>(Q_LENS[static_cast<size_t>(b)]));
        seqKv.push_back(static_cast<int32_t>(KV_LENS[static_cast<size_t>(b)]));
    }
    for(const bool sink : {false, true})
    {
        SCOPED_TRACE(sink ? "with sink" : "no sink");
        std::unordered_map<int64_t, std::vector<float>> inputs
            = {{Q, packedValues(10, H * D, 51)}, {K, cache(52)}, {V, cache(53)}};
        if(sink)
        {
            inputs[SINK] = {0.7F, -0.4F};
        }
        expectGpuMatchesCpu(raggedQPagedKvGraph(sink),
                            inputs,
                            {{O, static_cast<size_t>(10 * H * D)}},
                            1e-5F,
                            {{SEQ_Q, seqQ},
                             {SEQ_KV, seqKv},
                             {PAGE_TABLE_K, PAGE_TABLE},
                             {PAGE_TABLE_V, PAGE_TABLE}});
    }
}

// A seq_len or offset table whose values lie off the batch axis would be copied from the device
// past its buffer; the executor declines such a graph instead of reading it.
TEST(TestGpuRaggedSdpaDensifyDevice, AuxOffTheBatchAxisIsNotApplicable)
{
    SKIP_IF_NO_DEVICES();
    const auto reshape = [](const std::vector<uint8_t>& graph, int64_t uid, int64_t count) {
        return editGraph(graph, [&](GraphT& g) {
            tensorOf(g, uid).dims = {1, count, 1, 1};
            tensorOf(g, uid).strides = {count, 1, 1, 1};
        });
    };
    hipdnn_integration_tests::gpu_graph_executor::GpuReferenceGraphExecutor gpu;
    const auto applicable
        = [&](std::vector<uint8_t> graph) { return gpu.isApplicable(graph.data(), graph.size()); };
    const auto withLens = withSeqLens(raggedGraph(false, true));
    EXPECT_TRUE(applicable(withLens));
    EXPECT_FALSE(applicable(reshape(withLens, SEQ_Q, B)));
    EXPECT_FALSE(applicable(reshape(raggedGraph(false, true), Q_OFFSETS, B + 1)));
}

// A ragged node is taken by the native ragged plan under the ragged key and by no dense plan; a
// dense node is the other way round. The executor accepts both.
TEST(TestGpuRaggedSdpaDensify, RegistryRoutesRaggedAndDenseNodesToTheirOwnPlan)
{
    auto ragged = raggedGraph(false, false, true, DataType::BFLOAT16);
    EXPECT_TRUE(raggedKeyedBuilderTakesNode(ragged));
    EXPECT_FALSE(denseKeyedBuilderTakesNode(ragged));

    // Same shape and dtype but no ragged_offset: a dense node.
    auto dense
        = toBytes(hipdnn_integration_tests::test_utils::createSdpaFwdGraph(ROUTE_Q_UID,
                                                                           ROUTE_K_UID,
                                                                           ROUTE_V_UID,
                                                                           ROUTE_O_UID,
                                                                           ROUTE_DIMS,
                                                                           ROUTE_DIMS,
                                                                           ROUTE_DIMS,
                                                                           ROUTE_DIMS,
                                                                           DataType::BFLOAT16));
    EXPECT_TRUE(denseKeyedBuilderTakesNode(dense));
    EXPECT_FALSE(raggedKeyedBuilderTakesNode(dense));

    hipdnn_integration_tests::gpu_graph_executor::GpuReferenceGraphExecutor executor;
    EXPECT_TRUE(executor.isApplicable(ragged.data(), ragged.size()));
    EXPECT_TRUE(executor.isApplicable(dense.data(), dense.size()));
}

// Dense Q with ragged K/V/O fits neither plan, and the dense rewrite has no lengths for it. The
// dense plan must not run it, or it would read packed data as dense.
TEST(TestGpuRaggedSdpaDensify, ExecutorDeclinesPartlyRaggedNode)
{
    const auto raggedBf16 = raggedGraph(false, false, true, DataType::BFLOAT16);
    auto partlyRagged = editGraph(raggedBf16, [](GraphT& g) {
        tensorOf(g, Q).ragged_offset_tensor_uid = flatbuffers::nullopt;
    });
    EXPECT_FALSE(raggedKeyedBuilderTakesNode(partlyRagged));
    EXPECT_FALSE(denseKeyedBuilderTakesNode(partlyRagged));

    hipdnn_integration_tests::gpu_graph_executor::GpuReferenceGraphExecutor executor;
    EXPECT_FALSE(executor.isApplicable(partlyRagged.data(), partlyRagged.size()));
}

// fp8 Q/K/V with bf16 O and scalar descales is taken by the native ragged plan too.
TEST(TestGpuRaggedSdpaDensify, Fp8RaggedNodeRoutesToNativeRaggedPlan)
{
    hipdnn_test_sdk::utilities::RaggedSdpaFwdGraphOptions options;
    options.descaleQ = hipdnn_test_sdk::utilities::FloatOperandSpec{ROUTE_DESCALE_Q_UID};
    options.descaleK = hipdnn_test_sdk::utilities::FloatOperandSpec{ROUTE_DESCALE_K_UID};
    options.descaleV = hipdnn_test_sdk::utilities::FloatOperandSpec{ROUTE_DESCALE_V_UID};
    options.oDataType = DataType::BFLOAT16;
    auto fp8 = toBytes(hipdnn_test_sdk::utilities::createRaggedSdpaFwdGraph(ROUTE_Q_UID,
                                                                            ROUTE_K_UID,
                                                                            ROUTE_V_UID,
                                                                            ROUTE_O_UID,
                                                                            ROUTE_OFFSET_Q_UID,
                                                                            ROUTE_OFFSET_KV_UID,
                                                                            /*batch=*/1,
                                                                            ROUTE_DIMS,
                                                                            ROUTE_DIMS,
                                                                            ROUTE_DIMS,
                                                                            ROUTE_DIMS,
                                                                            DataType::FP8_E4M3,
                                                                            options));
    EXPECT_TRUE(raggedKeyedBuilderTakesNode(fp8));
    EXPECT_FALSE(denseKeyedBuilderTakesNode(fp8));

    hipdnn_integration_tests::gpu_graph_executor::GpuReferenceGraphExecutor executor;
    EXPECT_TRUE(executor.isApplicable(fp8.data(), fp8.size()));
}

// The executor end to end on a bf16 ragged graph the native ragged plan takes, against the same
// graph with an all-zero bias, which the native plan declines, so it runs through the dense
// rewrite. The two paths must agree.
TEST(TestGpuRaggedSdpaDensifyDevice, ExecutorRaggedBf16PlanEqualsZeroBiasRewrite)
{
    SKIP_IF_NO_DEVICES();
    using hipdnn_data_sdk::types::bfloat16;

    const auto bf16Tensor = [](const std::vector<float>& values) {
        Tensor<bfloat16> t({static_cast<int64_t>(values.size())});
        auto* host = t.memory().hostData();
        for(size_t i = 0; i < values.size(); ++i)
        {
            host[i] = static_cast<bfloat16>(values[i]);
        }
        return t;
    };
    const auto intTensor = [](const std::vector<int32_t>& values) {
        Tensor<int32_t> t({static_cast<int64_t>(values.size())});
        auto* host = t.memory().hostData();
        for(size_t i = 0; i < values.size(); ++i)
        {
            host[i] = values[i];
        }
        return t;
    };
    constexpr int64_t TOKENS_Q = 10;
    constexpr int64_t TOKENS_KV = 13;
    auto q = bf16Tensor(packedValues(TOKENS_Q, H * D, 61));
    auto k = bf16Tensor(packedValues(TOKENS_KV, H * D, 62));
    auto v = bf16Tensor(packedValues(TOKENS_KV, H * D, 63));
    auto qOffsets = intTensor(Q_TOKENS);
    auto kvOffsets = intTensor(KV_TOKENS);
    Tensor<float> zeroBias({SQ * SKV});
    zeroBias.fillWithValue(0.0F);

    const float nan = std::numeric_limits<float>::quiet_NaN();
    const auto run = [&](bool bias) {
        auto graph = raggedGraph(false, bias, /*ragged=*/true, DataType::BFLOAT16);
        // The bias-free graph is the native plan's; the bias makes the plan decline it.
        EXPECT_EQ(raggedKeyedBuilderTakesNode(graph), !bias);
        Tensor<bfloat16> o({TOKENS_Q * H * D});
        Tensor<float> lse({TOKENS_Q * H});
        o.fillWithValue(static_cast<bfloat16>(nan));
        lse.fillWithValue(nan);
        std::unordered_map<int64_t, void*> pack = {{Q, q.memory().deviceData()},
                                                   {K, k.memory().deviceData()},
                                                   {V, v.memory().deviceData()},
                                                   {O, o.memory().deviceData()},
                                                   {STATS, lse.memory().deviceData()},
                                                   {Q_OFFSETS, qOffsets.memory().deviceData()},
                                                   {KV_OFFSETS, kvOffsets.memory().deviceData()}};
        if(bias)
        {
            pack[BIAS] = zeroBias.memory().deviceData();
        }
        hipdnn_integration_tests::gpu_graph_executor::GpuReferenceGraphExecutor executor;
        EXPECT_TRUE(executor.isApplicable(graph.data(), graph.size()));
        executor.execute(graph.data(), graph.size(), pack);
        o.memory().markDeviceModified();
        lse.memory().markDeviceModified();
        std::vector<float> oHost(static_cast<size_t>(TOKENS_Q * H * D));
        for(size_t i = 0; i < oHost.size(); ++i)
        {
            oHost[i] = static_cast<float>(o.memory().hostData()[i]);
        }
        const std::vector<float> lseHost(lse.memory().hostData(),
                                         lse.memory().hostData() + TOKENS_Q * H);
        return std::make_pair(oHost, lseHost);
    };
    const auto native = run(false);
    const auto rewritten = run(true);

    // Both arms compute in float and round O to bf16, so they may differ by one bf16 step.
    for(size_t i = 0; i < native.first.size(); ++i)
    {
        ASSERT_FALSE(std::isnan(native.first[i])) << "native plan left O element " << i;
        EXPECT_NEAR(native.first[i], rewritten.first[i], 0.0078125F) << "O element " << i;
    }
    for(size_t i = 0; i < native.second.size(); ++i)
    {
        ASSERT_FALSE(std::isnan(native.second[i])) << "native plan left LSE element " << i;
        // A dead row's LSE is -inf on both sides (SEM-010); infinities compare exactly.
        if(std::isinf(native.second[i]))
        {
            EXPECT_EQ(native.second[i], rewritten.second[i]) << "LSE element " << i;
        }
        else
        {
            EXPECT_NEAR(native.second[i], rewritten.second[i], 1e-5F) << "LSE element " << i;
        }
    }
}
