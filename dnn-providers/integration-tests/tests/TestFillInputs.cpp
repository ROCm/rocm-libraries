// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <ostream>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/types/Half.hpp>
#include <hipdnn_data_sdk/utilities/PackedFp4Tensor.hpp>
#include <hipdnn_data_sdk/utilities/PackedFp6Tensor.hpp>
#include <hipdnn_data_sdk/utilities/ShallowTensor.hpp>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <nlohmann/json.hpp>

#include "BundleFixtureFiles.hpp"
#include "SdpaFwdGraphTestUtils.hpp"
#include "harness/CpuReferenceGraphExecutorAdapter.hpp"
#include "harness/IReferenceExecutors.hpp"
#include "harness/bundle/IntegrationTestBundle.hpp"
#include "harness/gpu-graph-executor/GpuReferenceGraphExecutor.hpp"
#include "harness/input-init/FillInputs.hpp"
#include "harness/input-init/PhiloxBackward.hpp"
#include "harness/input-init/PhiloxDropout.hpp"
#include "mocks/MockReferenceExecutors.hpp"
#include <hipdnn_test_sdk/utilities/CpuFpReferenceSdpa.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/PlanUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>

// NOLINTBEGIN(readability-identifier-naming)

using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_integration_tests;

namespace hipdnn_integration_tests
{

// Lets EXPECT_EQ on recipes print both sides on failure.
static void PrintTo(const FillRecipe& f, std::ostream* os)
{
    if(f.kind == FillRecipe::Kind::FIXED)
    {
        *os << "FIXED(" << f.value << ")";
        return;
    }
    if(f.kind == FillRecipe::Kind::VALUES)
    {
        *os << "VALUES(" << (f.repeat ? "repeat" : "exact") << ")";
        return;
    }
    if(f.kind == FillRecipe::Kind::FREE)
    {
        *os << "FREE[" << f.lo << ", " << f.hi << "]";
        return;
    }
    *os << InputFillRecipes::kindToString(f.kind) << "(lo=" << f.lo << ", hi=" << f.hi
        << ", scale=" << f.scale << ", special=" << static_cast<int>(f.special)
        << ", fraction=" << f.fraction << ")";
}

} // namespace hipdnn_integration_tests

namespace
{

const std::vector<int64_t> kDims = {2, 3};
const std::vector<int64_t> kStrides = {3, 1};

InputTensorMap makeTensors(const std::vector<int64_t>& uids)
{
    InputTensorMap map;
    for(const int64_t uid : uids)
    {
        map[uid] = std::make_unique<hipdnn_data_sdk::utilities::Tensor<float>>(kDims, kStrides);
        map[uid]->fillTensorWithValue(0.f);
    }
    return map;
}

// The reference executors a fill derives inputs with: a real CPU one, and the GPU one a
// test that fills on the device names. Asking for a GPU one the test did not name throws.
class FillReferenceExecutors : public IReferenceExecutors
{
public:
    explicit FillReferenceExecutors(IReferenceGraphExecutor* gpu = nullptr)
        : _gpu(gpu)
    {
    }

    IReferenceGraphExecutor& get(ReferenceExecutorType type) override
    {
        if(type == ReferenceExecutorType::CPU)
        {
            return _cpu;
        }
        if(_gpu == nullptr)
        {
            throw std::runtime_error("this test has no GPU reference executor");
        }
        return *_gpu;
    }

private:
    CpuReferenceGraphExecutorAdapter _cpu;
    IReferenceGraphExecutor* _gpu;
};

// For a fill on the host, or of a graph that derives no input from a forward.
IReferenceExecutors& hostReferences()
{
    static FillReferenceExecutors s_executors;
    return s_executors;
}

// The real GPU executor beside the CPU one. Call after SKIP_IF_NO_DEVICES().
IReferenceExecutors& deviceReferences()
{
    static gpu_graph_executor::GpuReferenceGraphExecutor s_gpu;
    static FillReferenceExecutors s_executors(&s_gpu);
    return s_executors;
}

struct GraphResult
{
    flatbuffers::FlatBufferBuilder builder;
    const Graph* graph = nullptr;

    const Node& node(uint32_t i) const
    {
        return *graph->nodes()->Get(i);
    }

    std::vector<int64_t> leafInputUids(const std::set<int64_t>& outputUids) const
    {
        std::vector<int64_t> uids;
        for(const auto* t : *graph->tensors())
        {
            if(!t->virtual_() && outputUids.count(t->uid()) == 0)
            {
                uids.push_back(t->uid());
            }
        }
        return uids;
    }
};

// ── Conv fwd (single node) ──────────────────────────────────────────────────

GraphResult buildConvFwdGraph()
{
    GraphResult r;
    auto& b = r.builder;

    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(CreateTensorAttributesDirect(b, 1, "x", DataType::FLOAT, &kStrides, &kDims));
    tensors.push_back(CreateTensorAttributesDirect(b, 2, "w", DataType::FLOAT, &kStrides, &kDims));
    tensors.push_back(CreateTensorAttributesDirect(b, 3, "y", DataType::FLOAT, &kStrides, &kDims));

    const auto conv = CreateConvolutionFwdAttributesDirect(b, 1, 2, 3);

    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(
        b, "conv", DataType::FLOAT, NodeAttributes::ConvolutionFwdAttributes, conv.Union()));

    const auto graph = CreateGraphDirect(
        b, "test", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);
    b.Finish(graph);

    r.graph = GetGraph(b.GetBufferPointer());
    return r;
}

// ── Conv + bias (2-node fused) ──────────────────────────────────────────────
// conv.y (uid 10) is virtual; bias (uid 4) is leaf

GraphResult buildConvBiasGraph()
{
    GraphResult r;
    auto& b = r.builder;

    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(CreateTensorAttributesDirect(b, 1, "x", DataType::FLOAT, &kStrides, &kDims));
    tensors.push_back(CreateTensorAttributesDirect(b, 2, "w", DataType::FLOAT, &kStrides, &kDims));
    tensors.push_back(
        CreateTensorAttributesDirect(b, 10, "conv_y", DataType::FLOAT, &kStrides, &kDims, true));
    tensors.push_back(
        CreateTensorAttributesDirect(b, 4, "bias", DataType::FLOAT, &kStrides, &kDims));
    tensors.push_back(
        CreateTensorAttributesDirect(b, 5, "out", DataType::FLOAT, &kStrides, &kDims));

    const auto conv = CreateConvolutionFwdAttributesDirect(b, 1, 2, 10);
    const auto add = CreatePointwiseAttributes(b,
                                               PointwiseMode::ADD,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               10,
                                               4,
                                               flatbuffers::nullopt,
                                               5);

    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(
        b, "conv", DataType::FLOAT, NodeAttributes::ConvolutionFwdAttributes, conv.Union()));
    nodes.push_back(CreateNodeDirect(
        b, "bias_add", DataType::FLOAT, NodeAttributes::PointwiseAttributes, add.Union()));

    const auto graph = CreateGraphDirect(
        b, "test", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);
    b.Finish(graph);

    r.graph = GetGraph(b.GetBufferPointer());
    return r;
}

// ── Conv + bias + relu (3-node fused) ───────────────────────────────────────
// conv.y (uid 10) virtual, bias_add.out (uid 11) virtual, relu.in_0=uid 11, relu.out_0=uid 6

GraphResult buildConvBiasReluGraph()
{
    GraphResult r;
    auto& b = r.builder;

    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(CreateTensorAttributesDirect(b, 1, "x", DataType::FLOAT, &kStrides, &kDims));
    tensors.push_back(CreateTensorAttributesDirect(b, 2, "w", DataType::FLOAT, &kStrides, &kDims));
    tensors.push_back(
        CreateTensorAttributesDirect(b, 10, "conv_y", DataType::FLOAT, &kStrides, &kDims, true));
    tensors.push_back(
        CreateTensorAttributesDirect(b, 4, "bias", DataType::FLOAT, &kStrides, &kDims));
    tensors.push_back(
        CreateTensorAttributesDirect(b, 11, "bias_out", DataType::FLOAT, &kStrides, &kDims, true));
    tensors.push_back(
        CreateTensorAttributesDirect(b, 6, "out", DataType::FLOAT, &kStrides, &kDims));

    const auto conv = CreateConvolutionFwdAttributesDirect(b, 1, 2, 10);
    const auto add = CreatePointwiseAttributes(b,
                                               PointwiseMode::ADD,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               10,
                                               4,
                                               flatbuffers::nullopt,
                                               11);
    const auto relu = CreatePointwiseAttributes(b,
                                                PointwiseMode::RELU_FWD,
                                                flatbuffers::nullopt,
                                                flatbuffers::nullopt,
                                                flatbuffers::nullopt,
                                                flatbuffers::nullopt,
                                                11,
                                                flatbuffers::nullopt,
                                                flatbuffers::nullopt,
                                                6);

    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(
        b, "conv", DataType::FLOAT, NodeAttributes::ConvolutionFwdAttributes, conv.Union()));
    nodes.push_back(CreateNodeDirect(
        b, "bias_add", DataType::FLOAT, NodeAttributes::PointwiseAttributes, add.Union()));
    nodes.push_back(CreateNodeDirect(
        b, "relu", DataType::FLOAT, NodeAttributes::PointwiseAttributes, relu.Union()));

    const auto graph = CreateGraphDirect(
        b, "test", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);
    b.Finish(graph);

    r.graph = GetGraph(b.GetBufferPointer());
    return r;
}

// ── Batchnorm training with runtime PBV scalars ─────────────────────────────
// uids: x=1, y=2, scale=3, bias=4, epsilon=5, prev_mean=8, prev_variance=9, momentum=10
GraphResult buildBatchnormTrainingRuntimePbvGraph()
{
    GraphResult result;
    result.builder = hipdnn_test_sdk::utilities::createValidBatchnormFwdTrainingGraph(
        kStrides,
        kDims,
        /*withMeanVariance=*/false,
        /*overrideShapeEnabled=*/false,
        /*runtimeEpsilon=*/true,
        /*withRunningStatsAndMomentum=*/true,
        /*runtimeMomentum=*/true);
    result.graph = GetGraph(result.builder.GetBufferPointer());
    return result;
}

InputTensorMap makeTensorsFromGraph(const GraphResult& gr, const std::vector<int64_t>& uids)
{
    std::unordered_map<int64_t, const TensorAttributes*> attributes;
    for(const auto* tensor : *gr.graph->tensors())
    {
        attributes.emplace(tensor->uid(), tensor);
    }

    InputTensorMap inputs;
    for(const int64_t uid : uids)
    {
        inputs.emplace(uid,
                       hipdnn_test_sdk::detail::createTensorFromAttribute(*attributes.at(uid)));
    }
    return inputs;
}

float scalarValue(const InputTensorMap& inputs, int64_t uid)
{
    return *static_cast<const float*>(inputs.at(uid)->rawHostData());
}

// ── SDPA forward (minimal inputs) ───────────────────────────────────────────

GraphResult buildSdpaFwdGraph()
{
    GraphResult r;
    auto& b = r.builder;

    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(CreateTensorAttributesDirect(b, 1, "q", DataType::FLOAT, &kStrides, &kDims));
    tensors.push_back(CreateTensorAttributesDirect(b, 2, "k", DataType::FLOAT, &kStrides, &kDims));
    tensors.push_back(CreateTensorAttributesDirect(b, 3, "v", DataType::FLOAT, &kStrides, &kDims));
    tensors.push_back(CreateTensorAttributesDirect(b, 4, "o", DataType::FLOAT, &kStrides, &kDims));

    const auto sdpa = CreateSdpaAttributes(b, 1, 2, 3, 4);

    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(
        b, "sdpa_fwd", DataType::FLOAT, NodeAttributes::SdpaAttributes, sdpa.Union()));

    const auto graph = CreateGraphDirect(
        b, "test", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);
    b.Finish(graph);

    r.graph = GetGraph(b.GetBufferPointer());
    return r;
}

// ── SDPA forward with optional seq_len_q ────────────────────────────────────

GraphResult buildSdpaFwdWithSeqLenQGraph()
{
    GraphResult r;
    auto& b = r.builder;

    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(CreateTensorAttributesDirect(b, 1, "q", DataType::FLOAT, &kStrides, &kDims));
    tensors.push_back(CreateTensorAttributesDirect(b, 2, "k", DataType::FLOAT, &kStrides, &kDims));
    tensors.push_back(CreateTensorAttributesDirect(b, 3, "v", DataType::FLOAT, &kStrides, &kDims));
    tensors.push_back(CreateTensorAttributesDirect(b, 4, "o", DataType::FLOAT, &kStrides, &kDims));
    tensors.push_back(
        CreateTensorAttributesDirect(b, 5, "seq_len_q", DataType::FLOAT, &kStrides, &kDims));

    const auto sdpa = CreateSdpaAttributes(b,
                                           1,
                                           2,
                                           3,
                                           4,
                                           flatbuffers::nullopt, // attn_mask
                                           flatbuffers::nullopt, // scale
                                           5); // seq_len_q

    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(
        b, "sdpa_fwd", DataType::FLOAT, NodeAttributes::SdpaAttributes, sdpa.Union()));

    const auto graph = CreateGraphDirect(
        b, "test", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);
    b.Finish(graph);

    r.graph = GetGraph(b.GetBufferPointer());
    return r;
}

// ── SDPA backward standalone ────────────────────────────────────────────────
// O and stats are leaf inputs (not virtual); every tensor has the generic test shape,
// which no SDPA forward takes.

GraphResult buildSdpaBwdStandaloneGraph()
{
    GraphResult r;
    auto& b = r.builder;

    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(CreateTensorAttributesDirect(b, 1, "q", DataType::FLOAT, &kStrides, &kDims));
    tensors.push_back(CreateTensorAttributesDirect(b, 2, "k", DataType::FLOAT, &kStrides, &kDims));
    tensors.push_back(CreateTensorAttributesDirect(b, 3, "v", DataType::FLOAT, &kStrides, &kDims));
    tensors.push_back(CreateTensorAttributesDirect(b, 4, "o", DataType::FLOAT, &kStrides, &kDims));
    tensors.push_back(CreateTensorAttributesDirect(b, 5, "do", DataType::FLOAT, &kStrides, &kDims));
    tensors.push_back(
        CreateTensorAttributesDirect(b, 6, "stats", DataType::FLOAT, &kStrides, &kDims));
    tensors.push_back(CreateTensorAttributesDirect(b, 7, "dq", DataType::FLOAT, &kStrides, &kDims));
    tensors.push_back(CreateTensorAttributesDirect(b, 8, "dk", DataType::FLOAT, &kStrides, &kDims));
    tensors.push_back(CreateTensorAttributesDirect(b, 9, "dv", DataType::FLOAT, &kStrides, &kDims));

    const auto bwd = CreateSdpaBackwardAttributes(b, 1, 2, 3, 4, 5, 6, 7, 8, 9);

    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(
        b, "sdpa_bwd", DataType::FLOAT, NodeAttributes::SdpaBackwardAttributes, bwd.Union()));

    const auto graph = CreateGraphDirect(
        b, "test", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);
    b.Finish(graph);

    r.graph = GetGraph(b.GetBufferPointer());
    return r;
}

// ── SDPA fwd+bwd fused ─────────────────────────────────────────────────────
// O (uid 10) and stats (uid 11) are virtual inter-node tensors.
// Leaf inputs: Q(1), K(2), V(3) from fwd + dO(5) from bwd.
// Outputs: dQ(7), dK(8), dV(9).

GraphResult buildSdpaFwdBwdFusedGraph()
{
    GraphResult r;
    auto& b = r.builder;

    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(CreateTensorAttributesDirect(b, 1, "q", DataType::FLOAT, &kStrides, &kDims));
    tensors.push_back(CreateTensorAttributesDirect(b, 2, "k", DataType::FLOAT, &kStrides, &kDims));
    tensors.push_back(CreateTensorAttributesDirect(b, 3, "v", DataType::FLOAT, &kStrides, &kDims));
    tensors.push_back(
        CreateTensorAttributesDirect(b, 10, "o", DataType::FLOAT, &kStrides, &kDims, true));
    tensors.push_back(
        CreateTensorAttributesDirect(b, 11, "stats", DataType::FLOAT, &kStrides, &kDims, true));
    tensors.push_back(CreateTensorAttributesDirect(b, 5, "do", DataType::FLOAT, &kStrides, &kDims));
    tensors.push_back(CreateTensorAttributesDirect(b, 7, "dq", DataType::FLOAT, &kStrides, &kDims));
    tensors.push_back(CreateTensorAttributesDirect(b, 8, "dk", DataType::FLOAT, &kStrides, &kDims));
    tensors.push_back(CreateTensorAttributesDirect(b, 9, "dv", DataType::FLOAT, &kStrides, &kDims));

    const auto fwd = CreateSdpaAttributes(b,
                                          1,
                                          2,
                                          3,
                                          10,
                                          flatbuffers::nullopt,
                                          flatbuffers::nullopt,
                                          flatbuffers::nullopt,
                                          flatbuffers::nullopt,
                                          flatbuffers::nullopt,
                                          flatbuffers::nullopt,
                                          flatbuffers::nullopt,
                                          flatbuffers::nullopt,
                                          flatbuffers::nullopt,
                                          flatbuffers::nullopt,
                                          flatbuffers::nullopt,
                                          flatbuffers::nullopt,
                                          flatbuffers::nullopt,
                                          flatbuffers::nullopt,
                                          flatbuffers::nullopt,
                                          flatbuffers::nullopt,
                                          flatbuffers::nullopt,
                                          flatbuffers::nullopt,
                                          11); // stats_tensor_uid

    const auto bwd = CreateSdpaBackwardAttributes(b, 1, 2, 3, 10, 5, 11, 7, 8, 9);

    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(
        b, "sdpa_fwd", DataType::FLOAT, NodeAttributes::SdpaAttributes, fwd.Union()));
    nodes.push_back(CreateNodeDirect(
        b, "sdpa_bwd", DataType::FLOAT, NodeAttributes::SdpaBackwardAttributes, bwd.Union()));

    const auto graph = CreateGraphDirect(
        b, "test", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);
    b.Finish(graph);

    r.graph = GetGraph(b.GetBufferPointer());
    return r;
}

// ── MoE grouped matmul (single node, NONE mode) ─────────────────────────────
// Leaf inputs: token(1), weight(2), first_token_offset(3). Output: output(4).
// first_token_offset is declared INT32 to match the real graph; the fill runs
// through ITensor, so the host buffer type makeTensors() picks is immaterial.

GraphResult buildMoeGroupedMatmulGraph()
{
    GraphResult r;
    auto& b = r.builder;

    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(
        CreateTensorAttributesDirect(b, 1, "token", DataType::FLOAT, &kStrides, &kDims));
    tensors.push_back(
        CreateTensorAttributesDirect(b, 2, "weight", DataType::FLOAT, &kStrides, &kDims));
    tensors.push_back(CreateTensorAttributesDirect(
        b, 3, "first_token_offset", DataType::INT32, &kStrides, &kDims));
    tensors.push_back(
        CreateTensorAttributesDirect(b, 4, "output", DataType::FLOAT, &kStrides, &kDims));

    const auto moe = CreateMoeGroupedMatmulAttributes(
        b, 1, 2, 3, flatbuffers::nullopt, flatbuffers::nullopt, 4);

    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(b,
                                     "moe_grouped_matmul",
                                     DataType::FLOAT,
                                     NodeAttributes::MoeGroupedMatmulAttributes,
                                     moe.Union()));

    const auto graph = CreateGraphDirect(
        b, "test", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);
    b.Finish(graph);

    r.graph = GetGraph(b.GetBufferPointer());
    return r;
}

// ── MoE grouped matmul backward (single node) ───────────────────────────────
// Leaf inputs: doutput(1), token(2), first_token_offset(3). Output: dweight(4).
// first_token_offset is declared INT32 to match the real graph; the fill runs
// through ITensor, so the host buffer type makeTensors() picks is immaterial.

GraphResult buildMoeGroupedMatmulBwdGraph()
{
    GraphResult r;
    auto& b = r.builder;

    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(
        CreateTensorAttributesDirect(b, 1, "doutput", DataType::FLOAT, &kStrides, &kDims));
    tensors.push_back(
        CreateTensorAttributesDirect(b, 2, "token", DataType::FLOAT, &kStrides, &kDims));
    tensors.push_back(CreateTensorAttributesDirect(
        b, 3, "first_token_offset", DataType::INT32, &kStrides, &kDims));
    tensors.push_back(
        CreateTensorAttributesDirect(b, 4, "dweight", DataType::FLOAT, &kStrides, &kDims));

    const auto moeBwd = CreateMoeGroupedMatmulBwdAttributes(b, 1, 2, 3, 4);

    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(b,
                                     "moe_grouped_matmul_bwd",
                                     DataType::FLOAT,
                                     NodeAttributes::MoeGroupedMatmulBwdAttributes,
                                     moeBwd.Union()));

    const auto graph = CreateGraphDirect(
        b, "test", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);
    b.Finish(graph);

    r.graph = GetGraph(b.GetBufferPointer());
    return r;
}

// ── Matmul with a configurable A data type (single node) ────────────────────
// Leaf inputs: a(1), b(2). Output: c(3). Matmul registers no per-op fills, so
// a's recipe comes from its data type alone.

GraphResult buildMatmulGraph(DataType aType,
                             const std::vector<int64_t>& aDims = kDims,
                             const std::vector<int64_t>& aStrides = kStrides)
{
    GraphResult r;
    auto& b = r.builder;

    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(CreateTensorAttributesDirect(b, 1, "a", aType, &aStrides, &aDims));
    tensors.push_back(CreateTensorAttributesDirect(b, 2, "b", DataType::FLOAT, &kStrides, &kDims));
    tensors.push_back(CreateTensorAttributesDirect(b, 3, "c", DataType::FLOAT, &kStrides, &kDims));

    const auto matmul = CreateMatmulAttributes(b, 1, 2, 3);

    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(
        b, "matmul", DataType::FLOAT, NodeAttributes::MatmulAttributes, matmul.Union()));

    const auto graph = CreateGraphDirect(
        b, "test", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);
    b.Finish(graph);

    r.graph = GetGraph(b.GetBufferPointer());
    return r;
}

// ── Block-scale dequantize + matmul (MX matmul, 2-node fused) ───────────────
// Leaf inputs: x(1), scale(2), b(3). dequant.y (uid 10) is virtual. Output: c(4).

GraphResult buildBlockScaleDequantizeMatmulGraph(DataType xType)
{
    GraphResult r;
    auto& b = r.builder;

    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(CreateTensorAttributesDirect(b, 1, "x", xType, &kStrides, &kDims));
    tensors.push_back(
        CreateTensorAttributesDirect(b, 2, "scale", DataType::FP8_E8M0, &kStrides, &kDims));
    tensors.push_back(
        CreateTensorAttributesDirect(b, 10, "dequant_y", DataType::FLOAT, &kStrides, &kDims, true));
    tensors.push_back(CreateTensorAttributesDirect(b, 3, "b", DataType::FLOAT, &kStrides, &kDims));
    tensors.push_back(CreateTensorAttributesDirect(b, 4, "c", DataType::FLOAT, &kStrides, &kDims));

    const auto dequant = CreateBlockScaleDequantizeAttributesDirect(b, 1, 2, 10);
    const auto matmul = CreateMatmulAttributes(b, 10, 3, 4);

    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(b,
                                     "dequant",
                                     DataType::FLOAT,
                                     NodeAttributes::BlockScaleDequantizeAttributes,
                                     dequant.Union()));
    nodes.push_back(CreateNodeDirect(
        b, "matmul", DataType::FLOAT, NodeAttributes::MatmulAttributes, matmul.Union()));

    const auto graph = CreateGraphDirect(
        b, "test", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);
    b.Finish(graph);

    r.graph = GetGraph(b.GetBufferPointer());
    return r;
}

// Fills the MX matmul graph and returns the recipes in effect. Pre-set
// `recipes` entries act as test overrides.
InputFillRecipes fillBlockScaleDequantizeMatmul(DataType xType, InputFillRecipes recipes = {})
{
    const auto gr = buildBlockScaleDequantizeMatmulGraph(xType);
    const auto leafUids = gr.leafInputUids({4});
    auto inputs = makeTensorsFromGraph(gr, leafUids);

    const auto result = fillInputs(*gr.graph, inputs, leafUids, recipes, hostReferences(), nullptr);
    EXPECT_TRUE(result.filled) << result.reason;
    return recipes;
}

// Distinct |value|s a default fill puts into a typed (unpacked) A operand.
template <typename T>
std::set<float> filledMagnitudes(DataType aType)
{
    // 64K draws keep even the narrowest rounding bin (E3M2's zero, ~0.1% of the
    // range) populated many times over.
    const std::vector<int64_t> dims = {256, 256};
    const std::vector<int64_t> strides = {256, 1};
    const auto gr = buildMatmulGraph(aType, dims, strides);
    const std::vector<int64_t> ownedUids = {1};
    auto inputs = makeTensorsFromGraph(gr, ownedUids);
    InputFillRecipes recipes;

    const auto result
        = fillInputs(*gr.graph, inputs, ownedUids, recipes, hostReferences(), nullptr);
    EXPECT_TRUE(result.filled) << result.reason;

    auto& tensor = *inputs.at(1);
    const auto* values = static_cast<const T*>(tensor.rawHostData());
    std::set<float> magnitudes;
    for(size_t i = 0; i < tensor.elementCount(); ++i)
    {
        magnitudes.insert(std::fabs(static_cast<float>(values[i])));
    }
    return magnitudes;
}

FillResult runFill(const GraphResult& gr, const std::set<int64_t>& outputUids)
{
    const auto leafUids = gr.leafInputUids(outputUids);
    auto inputs = makeTensors(leafUids);
    InputFillRecipes recipes;
    return fillInputs(*gr.graph, inputs, leafUids, recipes, hostReferences(), nullptr);
}

// uids: x=1 (float), w=2 (half), bias=4 (float). x and w are sized from the device
// threshold, so they are generated on the device; bias is not.
constexpr int64_t kLargeCols = 128;
constexpr int64_t kLargeRows
    = static_cast<int64_t>(DeviceInputFiller::minElements() / kLargeCols) * 2;

GraphResult buildMixedSizeConvBiasGraph()
{
    GraphResult r;
    auto& b = r.builder;

    const std::vector<int64_t> largeDims = {kLargeRows, kLargeCols};
    const std::vector<int64_t> largeStrides = {kLargeCols, 1};

    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(
        CreateTensorAttributesDirect(b, 1, "x", DataType::FLOAT, &largeStrides, &largeDims));
    tensors.push_back(
        CreateTensorAttributesDirect(b, 2, "w", DataType::HALF, &largeStrides, &largeDims));
    tensors.push_back(CreateTensorAttributesDirect(
        b, 10, "conv_y", DataType::FLOAT, &largeStrides, &largeDims, true));
    tensors.push_back(
        CreateTensorAttributesDirect(b, 4, "bias", DataType::FLOAT, &kStrides, &kDims));
    tensors.push_back(
        CreateTensorAttributesDirect(b, 5, "out", DataType::FLOAT, &largeStrides, &largeDims));

    const auto conv = CreateConvolutionFwdAttributesDirect(b, 1, 2, 10);
    const auto add = CreatePointwiseAttributes(b,
                                               PointwiseMode::ADD,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               flatbuffers::nullopt,
                                               10,
                                               4,
                                               flatbuffers::nullopt,
                                               5);

    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(
        b, "conv", DataType::FLOAT, NodeAttributes::ConvolutionFwdAttributes, conv.Union()));
    nodes.push_back(CreateNodeDirect(
        b, "bias_add", DataType::FLOAT, NodeAttributes::PointwiseAttributes, add.Union()));

    const auto graph = CreateGraphDirect(
        b, "test", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);
    b.Finish(graph);

    r.graph = GetGraph(b.GetBufferPointer());
    return r;
}

template <class T>
hipdnn_data_sdk::utilities::TensorBase<T>& typedTensor(InputTensorMap& inputs, int64_t uid)
{
    return dynamic_cast<hipdnn_data_sdk::utilities::TensorBase<T>&>(*inputs.at(uid));
}

// ── Domain fills: nonzero, zeros, large, subnormal, special ──────────────────

namespace types = hipdnn_data_sdk::types;

template <typename T>
DataType dataTypeOf()
{
    if constexpr(std::is_same_v<T, float>)
    {
        return DataType::FLOAT;
    }
    else if constexpr(std::is_same_v<T, double>)
    {
        return DataType::DOUBLE;
    }
    else if constexpr(std::is_same_v<T, types::half>)
    {
        return DataType::HALF;
    }
    else if constexpr(std::is_same_v<T, types::bfloat16>)
    {
        return DataType::BFLOAT16;
    }
    else if constexpr(std::is_same_v<T, types::fp8_e4m3>)
    {
        return DataType::FP8_E4M3;
    }
    else if constexpr(std::is_same_v<T, types::fp8_e5m2>)
    {
        return DataType::FP8_E5M2;
    }
    else if constexpr(std::is_same_v<T, types::fp8_e4m3_fnuz>)
    {
        return DataType::FP8_E4M3_FNUZ;
    }
    else if constexpr(std::is_same_v<T, types::fp8_e5m2_fnuz>)
    {
        return DataType::FP8_E5M2_FNUZ;
    }
    else if constexpr(std::is_same_v<T, types::fp8_e8m0>)
    {
        return DataType::FP8_E8M0;
    }
    else if constexpr(std::is_same_v<T, types::fp4_e2m1>)
    {
        return DataType::FP4_E2M1;
    }
    else if constexpr(std::is_same_v<T, types::fp6_e2m3>)
    {
        return DataType::FP6_E2M3;
    }
    else if constexpr(std::is_same_v<T, types::fp6_e3m2>)
    {
        return DataType::FP6_E3M2;
    }
    else if constexpr(std::is_same_v<T, std::int8_t>)
    {
        return DataType::INT8;
    }
    else if constexpr(std::is_same_v<T, std::uint8_t>)
    {
        return DataType::UINT8;
    }
    else if constexpr(std::is_same_v<T, std::int32_t>)
    {
        return DataType::INT32;
    }
    else if constexpr(std::is_same_v<T, std::int64_t>)
    {
        return DataType::INT64;
    }
    else
    {
        static_assert(std::is_same_v<T, bool>, "no DataType for this element type");
        return DataType::BOOLEAN;
    }
}

template <typename T>
double asDouble(T v)
{
    if constexpr(std::is_same_v<T, double> || std::is_integral_v<T>)
    {
        return static_cast<double>(v);
    }
    else
    {
        return static_cast<double>(static_cast<float>(v));
    }
}

template <typename T>
struct SingleFill
{
    FillResult result;
    std::vector<T> values;
};

// Fills one rows x cols input of element type T through fillInputs() with `recipe` and
// per-tensor `seed`, on the host. The tensor is built as a Tensor<T> directly, since the tensor
// factory has no entry for every data type (fp8 fnuz). It starts at 1.0 so an element a fill
// never writes shows up as a 1.0 where no kind produces one. `values` holds the elements in
// row-major order when the fill was accepted.
template <typename T>
SingleFill<T> fillSingle(const FillRecipe& recipe,
                         unsigned int seed = 7,
                         int64_t rows = 64,
                         int64_t cols = 64)
{
    const std::vector<int64_t> dims = {rows, cols};
    const std::vector<int64_t> strides = {cols, 1};
    const auto gr = buildMatmulGraph(dataTypeOf<T>(), dims, strides);
    const std::vector<int64_t> ownedUids = {1};
    InputTensorMap inputs;
    inputs[1] = std::make_shared<hipdnn_data_sdk::utilities::Tensor<T>>(dims, strides);
    inputs.at(1)->fillTensorWithValue(1.0f);

    InputFillRecipes recipes;
    recipes.set(1, recipe).setSeed(1, seed);

    SingleFill<T> out;
    out.result = fillInputs(*gr.graph, inputs, ownedUids, recipes, hostReferences(), nullptr);
    if(out.result.filled)
    {
        const auto* data = static_cast<const T*>(inputs.at(1)->rawHostData());
        out.values.assign(data, data + inputs.at(1)->elementCount());
    }
    return out;
}

template <typename T>
bool sameBytes(const std::vector<T>& a, const std::vector<T>& b)
{
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

// Whether `v` is subnormal in its own type, decided from the encoding where the type is a
// plain IEEE one rather than from the limits the fill itself consults.
template <typename T>
bool isSubnormalValue(T v)
{
    if constexpr(std::is_same_v<T, float> || std::is_same_v<T, double>)
    {
        return std::fpclassify(v) == FP_SUBNORMAL;
    }
    else if constexpr(std::is_same_v<T, types::half>)
    {
        return (v.data & 0x7C00U) == 0U && (v.data & 0x03FFU) != 0U;
    }
    else if constexpr(std::is_same_v<T, types::bfloat16>)
    {
        return (v.data & 0x7F80U) == 0U && (v.data & 0x007FU) != 0U;
    }
    else
    {
        const double magnitude = std::fabs(asDouble(v));
        return magnitude > 0.0 && magnitude < asDouble(std::numeric_limits<T>::min());
    }
}

// Asserts the fill of `recipe` for T is refused, naming uid 1 and `inReason`.
template <typename T>
void expectUnsupported(const FillRecipe& recipe, const std::string& inReason)
{
    const auto filled = fillSingle<T>(recipe);
    EXPECT_FALSE(filled.result.filled);
    EXPECT_EQ(filled.result.deviceFilled, 0u);
    EXPECT_NE(filled.result.reason.find("uid 1"), std::string::npos) << filled.result.reason;
    EXPECT_NE(filled.result.reason.find(inReason), std::string::npos) << filled.result.reason;
}

// Fills a T input with the subnormal kind and checks the distinct magnitudes drawn are
// exactly `expected`: the type's whole subnormal set, and nothing outside it.
template <typename T>
void expectSubnormalMagnitudes(const std::set<double>& expected)
{
    SCOPED_TRACE(EnumNameDataType(dataTypeOf<T>()));
    const auto filled = fillSingle<T>(FillRecipe::subnormal());
    ASSERT_TRUE(filled.result.filled) << filled.result.reason;
    std::set<double> magnitudes;
    for(const T v : filled.values)
    {
        magnitudes.insert(std::fabs(asDouble(v)));
    }
    EXPECT_EQ(magnitudes, expected);
}

// Fills a bit-packed tensor and an unpacked one of the same shape and strides with the same
// recipe and seed, and checks every packed code equals the unpacked element at that slot.
// The packed codes are decoded here, LSB first, independently of the fill's packing.
template <typename T, typename PackedT>
void expectPackedMatchesUnpacked(const FillRecipe& recipe, std::size_t bitsPerElement)
{
    SCOPED_TRACE(EnumNameDataType(dataTypeOf<T>()));
    const std::vector<int64_t> dims = {4, 8};
    const std::vector<std::vector<int64_t>> layouts = {{8, 1}, {1, 4}};
    for(const auto& strides : layouts)
    {
        std::string layoutName = "strides ";
        layoutName += std::to_string(strides[0]);
        layoutName += ',';
        layoutName += std::to_string(strides[1]);
        SCOPED_TRACE(layoutName);
        const auto gr = buildMatmulGraph(dataTypeOf<T>(), dims, strides);
        const std::vector<int64_t> ownedUids = {1};

        auto unpacked = makeTensorsFromGraph(gr, ownedUids);
        InputTensorMap packed;
        packed[1] = std::make_shared<PackedT>(dims, strides);

        InputFillRecipes unpackedRecipes;
        unpackedRecipes.set(1, recipe).setSeed(1, 11);
        InputFillRecipes packedRecipes;
        packedRecipes.set(1, recipe).setSeed(1, 11);
        ASSERT_TRUE(
            fillInputs(*gr.graph, unpacked, ownedUids, unpackedRecipes, hostReferences(), nullptr)
                .filled);
        ASSERT_TRUE(
            fillInputs(*gr.graph, packed, ownedUids, packedRecipes, hostReferences(), nullptr)
                .filled);

        const auto* values = static_cast<const T*>(unpacked.at(1)->rawHostData());
        const auto* bytes = static_cast<const std::uint8_t*>(packed.at(1)->rawHostData());
        const unsigned mask = (1U << bitsPerElement) - 1U;
        for(std::size_t slot = 0; slot < 32; ++slot)
        {
            unsigned code = 0;
            for(std::size_t bit = 0; bit < bitsPerElement; ++bit)
            {
                const std::size_t position = slot * bitsPerElement + bit;
                code |= ((static_cast<unsigned>(bytes[position / 8]) >> (position % 8)) & 1U)
                        << bit;
            }
            EXPECT_EQ(code, static_cast<unsigned>(values[slot].data) & mask) << "slot " << slot;
        }
    }
}

// ── SDPA backward at attention shapes ───────────────────────────────────────
// Q, O, dO, dQ [1, 2, 4, 8]; K, V, dK, dV [1, 2, 6, 8]. uids: q=1, k=2, v=3, o=4,
// do=5, stats=6, dq=7, dk=8, dv=9, runtime scale=10, additive mask=11, seq_len_q=12,
// seq_len_kv=13, dropout mask=14, dropout scale=15, ragged offsets of Q and O=16, of K
// and V=17, dropout seed=18, dropout offset=19.

constexpr int64_t kSdpaHeads = 2;
constexpr int64_t kSdpaSeqQ = 4;
constexpr int64_t kSdpaSeqKv = 6;
constexpr int64_t kSdpaHeadDim = 8;

struct SdpaBwdOptions
{
    DataType ioType = DataType::FLOAT;
    bool rank3Stats = false;
    std::optional<float> attnScale;
    bool runtimeScale = false;
    bool causal = false;
    bool attnMask = false;
    std::optional<float> dropoutProbability;
    bool alibi = false;
    bool padding = false; // padding_mask with seq_len_q and seq_len_kv
    bool dropoutMask = false; // explicit dropout mask and scale
    bool seed = false;
    bool offset = false;
    // Q, K, V and O ragged (RFC-0014), each laid out as the dense tensor: one batch,
    // head-major, whose offsets the test fills.
    bool ragged = false;
};

GraphResult buildSdpaBwdGraph(const SdpaBwdOptions& opts)
{
    using hipdnn_data_sdk::utilities::generateStrides;

    GraphResult r;
    auto& b = r.builder;

    const std::vector<int64_t> qDims = {1, kSdpaHeads, kSdpaSeqQ, kSdpaHeadDim};
    const std::vector<int64_t> kvDims = {1, kSdpaHeads, kSdpaSeqKv, kSdpaHeadDim};
    const auto statsDims = opts.rank3Stats ? std::vector<int64_t>{1, kSdpaHeads, kSdpaSeqQ}
                                           : std::vector<int64_t>{1, kSdpaHeads, kSdpaSeqQ, 1};
    const std::vector<int64_t> scalarDims = {1};
    const std::vector<int64_t> maskDims = {1, 1, kSdpaSeqQ, kSdpaSeqKv};
    const auto qStrides = generateStrides(qDims);
    const auto kvStrides = generateStrides(kvDims);
    const auto statsStrides = generateStrides(statsDims);
    const auto maskStrides = generateStrides(maskDims);
    const auto io = opts.ioType;

    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    const auto primary = [&](int64_t uid,
                             const char* name,
                             const std::vector<int64_t>* strides,
                             const std::vector<int64_t>* dims,
                             int64_t offsetsUid) {
        return CreateTensorAttributesDirect(b,
                                            uid,
                                            name,
                                            io,
                                            strides,
                                            dims,
                                            /*virtual_=*/false,
                                            TensorValue::NONE,
                                            /*value=*/0,
                                            /*is_runtime_pass_by_value=*/false,
                                            opts.ragged ? flatbuffers::Optional<int64_t>(offsetsUid)
                                                        : flatbuffers::nullopt);
    };
    tensors.push_back(primary(1, "q", &qStrides, &qDims, 16));
    tensors.push_back(primary(2, "k", &kvStrides, &kvDims, 17));
    tensors.push_back(primary(3, "v", &kvStrides, &kvDims, 17));
    tensors.push_back(primary(4, "o", &qStrides, &qDims, 16));
    tensors.push_back(CreateTensorAttributesDirect(b, 5, "do", io, &qStrides, &qDims));
    tensors.push_back(
        CreateTensorAttributesDirect(b, 6, "stats", DataType::FLOAT, &statsStrides, &statsDims));
    tensors.push_back(CreateTensorAttributesDirect(b, 7, "dq", io, &qStrides, &qDims));
    tensors.push_back(CreateTensorAttributesDirect(b, 8, "dk", io, &kvStrides, &kvDims));
    tensors.push_back(CreateTensorAttributesDirect(b, 9, "dv", io, &kvStrides, &kvDims));
    if(opts.runtimeScale)
    {
        tensors.push_back(CreateTensorAttributesDirect(b,
                                                       10,
                                                       "scale",
                                                       DataType::FLOAT,
                                                       &scalarDims,
                                                       &scalarDims,
                                                       /*virtual_=*/false,
                                                       TensorValue::NONE,
                                                       /*value=*/0,
                                                       /*is_runtime_pass_by_value=*/true));
    }
    if(opts.attnMask)
    {
        tensors.push_back(
            CreateTensorAttributesDirect(b, 11, "mask", DataType::FLOAT, &maskStrides, &maskDims));
    }
    if(opts.seed)
    {
        tensors.push_back(
            CreateTensorAttributesDirect(b, 18, "seed", DataType::INT64, &scalarDims, &scalarDims));
    }
    if(opts.offset)
    {
        tensors.push_back(CreateTensorAttributesDirect(
            b, 19, "offset", DataType::INT64, &scalarDims, &scalarDims));
    }
    const std::vector<int64_t> lenDims = {1, 1, 1, 1};
    if(opts.padding)
    {
        tensors.push_back(
            CreateTensorAttributesDirect(b, 12, "seq_len_q", DataType::INT32, &lenDims, &lenDims));
        tensors.push_back(
            CreateTensorAttributesDirect(b, 13, "seq_len_kv", DataType::INT32, &lenDims, &lenDims));
    }
    const std::vector<int64_t> dropDims = {1, kSdpaHeads, kSdpaSeqQ, kSdpaSeqKv};
    const auto dropStrides = generateStrides(dropDims);
    if(opts.dropoutMask)
    {
        tensors.push_back(CreateTensorAttributesDirect(
            b, 14, "dropout_mask", DataType::FLOAT, &dropStrides, &dropDims));
        tensors.push_back(CreateTensorAttributesDirect(
            b, 15, "dropout_scale", DataType::FLOAT, &scalarDims, &scalarDims));
    }
    const std::vector<int64_t> offsetDims = {2, 1, 1, 1};
    const auto offsetStrides = generateStrides(offsetDims);
    if(opts.ragged)
    {
        tensors.push_back(CreateTensorAttributesDirect(
            b, 16, "ragged_offset_q", DataType::INT32, &offsetStrides, &offsetDims));
        tensors.push_back(CreateTensorAttributesDirect(
            b, 17, "ragged_offset_kv", DataType::INT32, &offsetStrides, &offsetDims));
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
    if(opts.runtimeScale)
    {
        attrs.add_scale_tensor_uid(10);
    }
    if(opts.attnScale.has_value())
    {
        attrs.add_attn_scale_value(*opts.attnScale);
    }
    if(opts.causal)
    {
        attrs.add_right_bound(0);
    }
    if(opts.attnMask)
    {
        attrs.add_attn_mask_tensor_uid(11);
    }
    if(opts.dropoutProbability.has_value())
    {
        attrs.add_dropout_probability(*opts.dropoutProbability);
    }
    if(opts.alibi)
    {
        attrs.add_alibi_mask(true);
    }
    if(opts.padding)
    {
        attrs.add_padding_mask(true);
        attrs.add_seq_len_q_tensor_uid(12);
        attrs.add_seq_len_kv_tensor_uid(13);
    }
    if(opts.seed)
    {
        attrs.add_seed_tensor_uid(18);
    }
    if(opts.offset)
    {
        attrs.add_offset_tensor_uid(19);
    }
    if(opts.dropoutMask)
    {
        attrs.add_dropout_mask_tensor_uid(14);
        attrs.add_dropout_scale_tensor_uid(15);
    }
    const auto bwd = attrs.Finish();

    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(
        CreateNodeDirect(b, "sdpa_bwd", io, NodeAttributes::SdpaBackwardAttributes, bwd.Union()));

    const auto graph
        = CreateGraphDirect(b, "test", io, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);
    b.Finish(graph);

    r.graph = GetGraph(b.GetBufferPointer());
    return r;
}

// Fills the graph with O and stats forced to 0.5, which no forward of these
// shapes produces everywhere, so a derived value is told apart from a filled one.
// `references` derives them; a fill with a `device` filler needs its GPU executor.
FillResult fillSdpaBwd(const GraphResult& gr,
                       InputTensorMap& inputs,
                       const std::vector<int64_t>& ownedUids,
                       InputFillRecipes recipes = {},
                       DeviceInputFiller* device = nullptr,
                       IReferenceExecutors& references = hostReferences())
{
    recipes.set(4, FillRecipe::fixed(0.5f));
    recipes.set(6, FillRecipe::fixed(0.5f));
    return fillInputs(*gr.graph, inputs, ownedUids, recipes, references, device);
}

// With a `device` filler, as the harness fills, the forward runs on the device.
InputTensorMap fillSdpaBwdWithFixedOAndStats(const GraphResult& gr,
                                             InputFillRecipes recipes = {},
                                             DeviceInputFiller* device = nullptr,
                                             IReferenceExecutors& references = hostReferences())
{
    const auto leafUids = gr.leafInputUids({7, 8, 9});
    auto inputs = makeTensorsFromGraph(gr, leafUids);
    const auto result = fillSdpaBwd(gr, inputs, leafUids, std::move(recipes), device, references);
    EXPECT_TRUE(result.filled) << result.reason;
    return inputs;
}

// Recomputes the forward from the filled Q, K and V (and the [1, 1, Sq, Skv] float
// mask, if any): every row of exp(Q K^T * scale + mask - lse) sums to 1 over its
// unmasked keys, and O is that row's weighted sum of V. A causal graph masks keys
// after the query (top-left aligned).
template <class T>
void expectOAndStatsAreForwardOfQkv(
    InputTensorMap& inputs, float scale, bool causal, float oTolerance, const float* mask = nullptr)
{
    const auto& q = typedTensor<T>(inputs, 1);
    const auto& k = typedTensor<T>(inputs, 2);
    const auto& v = typedTensor<T>(inputs, 3);
    const auto& o = typedTensor<T>(inputs, 4);
    // [1, H, Sq, 1], packed.
    const auto* lse = static_cast<const float*>(inputs.at(6)->rawHostData());

    for(int64_t h = 0; h < kSdpaHeads; ++h)
    {
        for(int64_t sq = 0; sq < kSdpaSeqQ; ++sq)
        {
            const float rowLse = lse[(h * kSdpaSeqQ) + sq];
            float rowSum = 0.0f;
            std::vector<float> expectedO(kSdpaHeadDim, 0.0f);
            for(int64_t skv = 0; skv < kSdpaSeqKv; ++skv)
            {
                if(causal && skv > sq)
                {
                    continue;
                }
                float score = 0.0f;
                for(int64_t d = 0; d < kSdpaHeadDim; ++d)
                {
                    score += static_cast<float>(q.getHostValue(0, h, sq, d))
                             * static_cast<float>(k.getHostValue(0, h, skv, d));
                }
                const float maskTerm = mask != nullptr ? mask[(sq * kSdpaSeqKv) + skv] : 0.0f;
                const float p = std::exp((score * scale) + maskTerm - rowLse);
                rowSum += p;
                for(int64_t d = 0; d < kSdpaHeadDim; ++d)
                {
                    expectedO[static_cast<size_t>(d)]
                        += p * static_cast<float>(v.getHostValue(0, h, skv, d));
                }
            }
            EXPECT_NEAR(rowSum, 1.0f, 1e-4f) << "h=" << h << " sq=" << sq;
            for(int64_t d = 0; d < kSdpaHeadDim; ++d)
            {
                EXPECT_NEAR(static_cast<float>(o.getHostValue(0, h, sq, d)),
                            expectedO[static_cast<size_t>(d)],
                            oTolerance)
                    << "h=" << h << " sq=" << sq << " d=" << d;
            }
        }
    }
}

// Runs the CPU forward reference directly on the filled float Q, K and V under the
// node's attributes (scale, band, ALiBi, sequence lengths, explicit dropout) and
// expects the derived O and stats to match it.
void expectMatchesDirectForward(const GraphResult& gr, InputTensorMap& inputs, float tolerance)
{
    using hipdnn_data_sdk::utilities::generateStrides;
    using hipdnn_data_sdk::utilities::ShallowTensor;
    const auto& a = *gr.node(0).attributes_as_SdpaBackwardAttributes();
    const auto view = [&inputs](int64_t uid) {
        auto& t = *inputs.at(uid);
        return ShallowTensor<float>(t.rawHostData(), t.dims(), t.strides());
    };
    const auto q = view(1);
    const auto k = view(2);
    const auto v = view(3);
    const std::vector<int64_t> oDims = {1, kSdpaHeads, kSdpaSeqQ, kSdpaHeadDim};
    const std::vector<int64_t> lseDims = {1, kSdpaHeads, kSdpaSeqQ, 1};
    std::vector<float> oRef(static_cast<size_t>(kSdpaHeads * kSdpaSeqQ * kSdpaHeadDim));
    std::vector<float> lseRef(static_cast<size_t>(kSdpaHeads * kSdpaSeqQ));
    ShallowTensor<float> oView(oRef.data(), oDims, generateStrides(oDims));
    ShallowTensor<float> lseView(lseRef.data(), lseDims, generateStrides(lseDims));

    const auto band = extractDiagonalBandParams(a, "test");
    hipdnn_test_sdk::utilities::SdpaFwdOptions<float> opts;
    opts.setScale(a.attn_scale_value())
        .setBand(band.leftBound, band.rightBound, band.topLeftAlignment)
        .setAlibi(a.alibi_mask())
        .setLse(&lseView);
    std::optional<ShallowTensor<int32_t>> seqQ;
    std::optional<ShallowTensor<int32_t>> seqKv;
    if(a.seq_len_q_tensor_uid().has_value())
    {
        auto& sq = *inputs.at(12);
        auto& skv = *inputs.at(13);
        seqQ.emplace(sq.rawHostData(), sq.dims(), sq.strides());
        seqKv.emplace(skv.rawHostData(), skv.dims(), skv.strides());
        opts.setSeqLens(&*seqQ, &*seqKv);
    }
    std::optional<ShallowTensor<float>> dropMask;
    if(a.dropout_mask_tensor_uid().has_value())
    {
        dropMask.emplace(view(14));
        opts.setDropout(&*dropMask, scalarValue(inputs, 15));
    }
    // Philox dropout: the keep mask the harness draws from the seed and offset (SEM-015) and
    // the scale 1 / (1 - p).
    std::vector<float> philoxMask;
    std::optional<ShallowTensor<float>> philoxView;
    if(a.dropout_probability().value_or(0.0f) > 0.0f && a.seed_tensor_uid().has_value())
    {
        int64_t seed = 0;
        int64_t offset = 0;
        std::memcpy(&seed, inputs.at(18)->rawHostData(), sizeof(seed));
        std::memcpy(&offset, inputs.at(19)->rawHostData(), sizeof(offset));
        const hipdnn_integration_tests::philox::MaskExtent extent{
            1, kSdpaHeads, kSdpaSeqQ, kSdpaSeqKv};
        philoxMask.resize(static_cast<size_t>(extent.elements()));
        hipdnn_integration_tests::philox::fillKeepMask(philoxMask.data(),
                                                       static_cast<uint64_t>(seed),
                                                       static_cast<uint64_t>(offset),
                                                       extent,
                                                       *a.dropout_probability());
        const std::vector<int64_t> maskDims = {1, kSdpaHeads, kSdpaSeqQ, kSdpaSeqKv};
        philoxView.emplace(philoxMask.data(), maskDims, generateStrides(maskDims));
        opts.setDropout(&*philoxView,
                        hipdnn_integration_tests::philox::dropoutScale(*a.dropout_probability()));
    }
    hipdnn_test_sdk::utilities::CpuFpReferenceSdpa::forward<float, float, float, float>(
        q, k, v, oView, opts);

    const auto* o = static_cast<const float*>(inputs.at(4)->rawHostData());
    const auto* lse = static_cast<const float*>(inputs.at(6)->rawHostData());
    for(size_t i = 0; i < oRef.size(); ++i)
    {
        ASSERT_NEAR(o[i], oRef[i], tolerance) << "O element " << i;
    }
    for(size_t i = 0; i < lseRef.size(); ++i)
    {
        // A padded row's LSE is -inf in both.
        if(std::isinf(lseRef[i]))
        {
            ASSERT_EQ(lse[i], lseRef[i]) << "stats element " << i;
            continue;
        }
        ASSERT_NEAR(lse[i], lseRef[i], tolerance) << "stats element " << i;
    }
}

// O and stats are replaced by the forward of Q, K and V even over an explicit
// override, which is what a bundle's metadata "inputs" entry for them becomes.
// Causal and scaled, with [B, H, Sq, 1] stats, as the SdpaBackward sweeps declare them.
template <class T>
void expectCausalScaledOAndStatsAreDerived(DataType ioType, float oTolerance)
{
    SdpaBwdOptions opts;
    opts.ioType = ioType;
    opts.attnScale = 0.35f;
    opts.causal = true;
    const auto gr = buildSdpaBwdGraph(opts);
    auto inputs = fillSdpaBwdWithFixedOAndStats(gr);

    expectOAndStatsAreForwardOfQkv<T>(inputs, 0.35f, /*causal=*/true, oTolerance);
}

// Fills `gr` with a device filler whose forward goes to `gpu`, a fake. Q, K and V are
// too small for the device fill, so they are filled on the host and only the forward is
// offered to the device.
FillResult fillSdpaBwdWithGpuForward(const GraphResult& gr,
                                     InputTensorMap& inputs,
                                     IReferenceGraphExecutor& gpu)
{
    const auto leafUids = gr.leafInputUids({7, 8, 9});
    inputs = makeTensorsFromGraph(gr, leafUids);
    FillReferenceExecutors references(&gpu);
    DeviceInputFiller device;
    return fillSdpaBwd(gr, inputs, leafUids, {}, &device, references);
}

GraphResult buildCausalScaledSdpaBwdGraph()
{
    SdpaBwdOptions opts;
    opts.attnScale = 0.35f;
    opts.causal = true;
    return buildSdpaBwdGraph(opts);
}

// O and stats are the CPU forward's, current on the host only: a GPU executor that gave
// the graph up may have uploaded them, and a device read must upload the derived values.
void expectDerivedOnTheCpu(const GraphResult& gr, InputTensorMap& inputs)
{
    using hipdnn_data_sdk::utilities::MemoryLocation;
    EXPECT_EQ(typedTensor<float>(inputs, 4).memory().location(), MemoryLocation::HOST);
    EXPECT_EQ(typedTensor<float>(inputs, 6).memory().location(), MemoryLocation::HOST);
    expectMatchesDirectForward(gr, inputs, 1e-6f);
}

} // namespace

// ── Test cases ──────────────────────────────────────────────────────────────

TEST(TestFillInputs, SingleConvFwd)
{
    const auto gr = buildConvFwdGraph();
    const auto result = runFill(gr, {3});

    EXPECT_TRUE(result.filled) << result.reason;
}

TEST(TestFillInputs, ConvPlusBiasFused)
{
    const auto gr = buildConvBiasGraph();
    const auto result = runFill(gr, {5});

    EXPECT_TRUE(result.filled) << result.reason;
}

TEST(TestFillInputs, ConvPlusBiasPlusReluFused)
{
    const auto gr = buildConvBiasReluGraph();
    const auto result = runFill(gr, {6});

    EXPECT_TRUE(result.filled) << result.reason;
}

// Unit seam: verify the fill policy itself. Epsilon is the fixed-value
// path; momentum is the seeded random path and must reproduce across runs.
TEST(TestFillInputs, RuntimePbvScalarsUseFixedAndDeterministicRandomFills)
{
    const auto graph = buildBatchnormTrainingRuntimePbvGraph();
    const std::vector<int64_t> leafUids = {1, 3, 4, 5, 8, 9, 10};

    auto firstInputs = makeTensorsFromGraph(graph, leafUids);
    InputFillRecipes firstRecipes;
    const auto firstResult
        = fillInputs(*graph.graph, firstInputs, leafUids, firstRecipes, hostReferences(), nullptr);
    ASSERT_TRUE(firstResult.filled) << firstResult.reason;

    EXPECT_FLOAT_EQ(scalarValue(firstInputs, 5), 1e-5f);
    const float firstMomentum = scalarValue(firstInputs, 10);
    EXPECT_GE(firstMomentum, 0.0f);
    EXPECT_LE(firstMomentum, 1.0f);

    auto secondInputs = makeTensorsFromGraph(graph, leafUids);
    InputFillRecipes secondRecipes;
    const auto secondResult = fillInputs(
        *graph.graph, secondInputs, leafUids, secondRecipes, hostReferences(), nullptr);
    ASSERT_TRUE(secondResult.filled) << secondResult.reason;
    EXPECT_FLOAT_EQ(scalarValue(secondInputs, 10), firstMomentum);
}

TEST(TestFillInputs, SdpaFwdMinimalInputs)
{
    const auto gr = buildSdpaFwdGraph();
    const auto result = runFill(gr, {4});

    EXPECT_TRUE(result.filled) << result.reason;
}

TEST(TestFillInputs, SdpaFwdWithSeqLenQFills)
{
    const auto gr = buildSdpaFwdWithSeqLenQGraph();
    const auto result = runFill(gr, {4});

    EXPECT_TRUE(result.filled) << result.reason;
}

// O and stats whose forward the references reject are refused with the reason, not
// left as filled: a fill no forward produced would make the backward meaningless.
TEST(TestFillInputs, SdpaBwdWhoseForwardIsRejectedIsRefused)
{
    const auto gr = buildSdpaBwdStandaloneGraph();
    const auto result = runFill(gr, {7, 8, 9});

    EXPECT_FALSE(result.filled);
    EXPECT_NE(result.reason.find("cannot derive O and stats"), std::string::npos) << result.reason;
}

TEST(TestFillInputs, SdpaFwdBwdFusedSucceeds)
{
    const auto gr = buildSdpaFwdBwdFusedGraph();
    const auto result = runFill(gr, {7, 8, 9});

    EXPECT_TRUE(result.filled) << result.reason;
}

TEST(TestFillInputs, SdpaBwdOAndStatsAreTheForwardOfQkv)
{
    // O is stored as bf16: 8 significant bits on values below 1.
    expectCausalScaledOAndStatsAreDerived<hipdnn_data_sdk::types::bfloat16>(DataType::BFLOAT16,
                                                                            1e-2f);
}

TEST(TestFillInputs, SdpaBwdHalfOAndStatsAreTheForwardOfQkv)
{
    // O is stored as fp16: 11 significant bits on values below 1.
    expectCausalScaledOAndStatsAreDerived<hipdnn_data_sdk::types::half>(DataType::HALF, 1e-3f);
}

// A runtime scale is read from its filled value, not taken as 1.
TEST(TestFillInputs, SdpaBwdDerivationUsesFilledRuntimeScale)
{
    SdpaBwdOptions opts;
    opts.runtimeScale = true;
    const auto gr = buildSdpaBwdGraph(opts);
    InputFillRecipes recipes;
    recipes.set(10, FillRecipe::fixed(0.25f));
    auto inputs = fillSdpaBwdWithFixedOAndStats(gr, recipes);

    expectOAndStatsAreForwardOfQkv<float>(inputs, 0.25f, /*causal=*/false, /*oTolerance=*/1e-5f);
}

// The filled additive mask enters the forward, broadcast over the batch and heads.
TEST(TestFillInputs, SdpaBwdDerivationAddsTheAttnMask)
{
    SdpaBwdOptions opts;
    opts.attnMask = true;
    const auto gr = buildSdpaBwdGraph(opts);
    auto inputs = fillSdpaBwdWithFixedOAndStats(gr);

    expectOAndStatsAreForwardOfQkv<float>(inputs,
                                          1.0f,
                                          /*causal=*/false,
                                          /*oTolerance=*/1e-5f,
                                          static_cast<const float*>(inputs.at(11)->rawHostData()));
}

TEST(TestFillInputs, SdpaBwdWithDropoutIsRefused)
{
    SdpaBwdOptions opts;
    opts.dropoutProbability = 0.1f;
    const auto gr = buildSdpaBwdGraph(opts);
    const auto leafUids = gr.leafInputUids({7, 8, 9});
    auto inputs = makeTensorsFromGraph(gr, leafUids);

    const auto result = fillSdpaBwd(gr, inputs, leafUids);

    EXPECT_FALSE(result.filled);
    EXPECT_NE(result.reason.find("dropout"), std::string::npos) << result.reason;
}

// A zero dropout probability is no dropout, so O and stats are still derived.
TEST(TestFillInputs, SdpaBwdWithZeroDropoutIsDerived)
{
    SdpaBwdOptions opts;
    opts.dropoutProbability = 0.0f;
    const auto gr = buildSdpaBwdGraph(opts);
    auto inputs = fillSdpaBwdWithFixedOAndStats(gr);

    expectOAndStatsAreForwardOfQkv<float>(inputs, 1.0f, /*causal=*/false, /*oTolerance=*/1e-5f);
}

// A seed and offset the zero-probability node names are not read, so O and stats are still derived.
TEST(TestFillInputs, SdpaBwdWithZeroDropoutAndSeedOffsetIsDerived)
{
    SdpaBwdOptions opts;
    opts.dropoutProbability = 0.0f;
    opts.seed = true;
    opts.offset = true;
    const auto gr = buildSdpaBwdGraph(opts);
    auto inputs = fillSdpaBwdWithFixedOAndStats(gr);

    expectOAndStatsAreForwardOfQkv<float>(inputs, 1.0f, /*causal=*/false, /*oTolerance=*/1e-5f);
}

// Either of a seed and an offset alone is not read at probability zero either.
TEST(TestFillInputs, SdpaBwdWithZeroDropoutAndOneOfSeedOrOffsetIsDerived)
{
    for(const bool seed : {true, false})
    {
        SCOPED_TRACE(seed ? "seed only" : "offset only");
        SdpaBwdOptions opts;
        opts.dropoutProbability = 0.0f;
        opts.seed = seed;
        opts.offset = !seed;
        const auto gr = buildSdpaBwdGraph(opts);
        auto inputs = fillSdpaBwdWithFixedOAndStats(gr);

        expectOAndStatsAreForwardOfQkv<float>(inputs, 1.0f, /*causal=*/false, /*oTolerance=*/1e-5f);
    }
}

// A seed and offset without a probability keep the dropout refusal.
TEST(TestFillInputs, SdpaBwdWithSeedOffsetAndNoProbabilityIsRefused)
{
    SdpaBwdOptions opts;
    opts.seed = true;
    opts.offset = true;
    const auto gr = buildSdpaBwdGraph(opts);
    auto inputs = makeTensorsFromGraph(gr, gr.leafInputUids({7, 8, 9}));

    const auto result = fillSdpaBwd(gr, inputs, gr.leafInputUids({7, 8, 9}));

    EXPECT_FALSE(result.filled);
    EXPECT_NE(result.reason.find("dropout"), std::string::npos) << result.reason;
}

// Each of a seed and an offset alone keeps the dropout refusal when there is no probability.
TEST(TestFillInputs, SdpaBwdWithOneOfSeedOrOffsetAndNoProbabilityIsRefused)
{
    for(const bool seed : {true, false})
    {
        SCOPED_TRACE(seed ? "seed only" : "offset only");
        SdpaBwdOptions opts;
        opts.seed = seed;
        opts.offset = !seed;
        const auto gr = buildSdpaBwdGraph(opts);
        auto inputs = makeTensorsFromGraph(gr, gr.leafInputUids({7, 8, 9}));

        const auto result = fillSdpaBwd(gr, inputs, gr.leafInputUids({7, 8, 9}));

        EXPECT_FALSE(result.filled);
        EXPECT_NE(result.reason.find("dropout"), std::string::npos) << result.reason;
    }
}

// Unlike a fused graph, where neither O nor stats is an input, owning O and stats
// but not Q leaves them underivable: Q's values are not known at fill time.
TEST(TestFillInputs, SdpaBwdWithComputedQIsRefused)
{
    const auto gr = buildSdpaBwdGraph({});
    auto ownedUids = gr.leafInputUids({7, 8, 9});
    ownedUids.erase(std::remove(ownedUids.begin(), ownedUids.end(), 1), ownedUids.end());
    auto inputs = makeTensorsFromGraph(gr, ownedUids);

    const auto result = fillSdpaBwd(gr, inputs, ownedUids);

    EXPECT_FALSE(result.filled);
    EXPECT_NE(result.reason.find("Q is computed by the graph"), std::string::npos) << result.reason;
}

// Rank-3 stats are derived through their [B, H, Sq, 1] view, the shape the forward
// references write, over the same memory.
TEST(TestFillInputs, SdpaBwdWithRank3StatsIsDerived)
{
    SdpaBwdOptions opts;
    opts.rank3Stats = true;
    const auto gr = buildSdpaBwdGraph(opts);
    auto inputs = fillSdpaBwdWithFixedOAndStats(gr);

    expectOAndStatsAreForwardOfQkv<float>(inputs, 1.0f, /*causal=*/false, /*oTolerance=*/1e-5f);
}

// ALiBi (with top-left causal, the band the references take it with) enters the
// forward graph and so the derived O and stats.
TEST(TestFillInputs, SdpaBwdDerivationAddsAlibi)
{
    SdpaBwdOptions opts;
    opts.alibi = true;
    opts.causal = true;
    opts.attnScale = 0.35f;
    const auto gr = buildSdpaBwdGraph(opts);
    auto inputs = fillSdpaBwdWithFixedOAndStats(gr);

    expectMatchesDirectForward(gr, inputs, 1e-6f);
}

// Padding: the rows past seq_len_q and the keys past seq_len_kv leave the forward.
TEST(TestFillInputs, SdpaBwdDerivationAppliesThePadding)
{
    SdpaBwdOptions opts;
    opts.padding = true;
    const auto gr = buildSdpaBwdGraph(opts);
    InputFillRecipes recipes;
    recipes.set(12, FillRecipe::values(std::vector<int64_t>{kSdpaSeqQ - 1}, /*repeat=*/false));
    recipes.set(13, FillRecipe::values(std::vector<int64_t>{kSdpaSeqKv - 1}, /*repeat=*/false));
    auto inputs = fillSdpaBwdWithFixedOAndStats(gr, recipes);

    expectMatchesDirectForward(gr, inputs, 1e-6f);
}

// An explicit dropout mask and scale enter the forward; a dropout probability next to
// the mask is the mask's, not a Philox draw.
TEST(TestFillInputs, SdpaBwdDerivationAppliesTheExplicitDropoutMask)
{
    SdpaBwdOptions opts;
    opts.dropoutMask = true;
    opts.dropoutProbability = 0.5f;
    const auto gr = buildSdpaBwdGraph(opts);
    InputFillRecipes recipes;
    recipes.set(14, FillRecipe::values(std::vector<int64_t>{1, 0, 1, 1, 0}));
    recipes.set(15, FillRecipe::fixed(2.0f));
    auto inputs = fillSdpaBwdWithFixedOAndStats(gr, recipes);

    expectMatchesDirectForward(gr, inputs, 1e-6f);
}

// Philox dropout (a probability, a seed and an offset): the forward runs over the keep mask the
// harness draws from the seed and offset (SEM-015) with the scale 1 / (1 - p), so O and stats are
// the dropout forward, where they were refused before.
TEST(TestFillInputs, SdpaBwdDerivationDrawsThePhiloxMaskFromSeedAndOffset)
{
    SdpaBwdOptions opts;
    opts.dropoutProbability = 0.4f;
    opts.seed = true;
    opts.offset = true;
    const auto gr = buildSdpaBwdGraph(opts);
    InputFillRecipes recipes;
    recipes.set(18,
                FillRecipe::values(std::vector<int64_t>{0x0123456789ABCDEFLL}, /*repeat=*/false));
    recipes.set(19, FillRecipe::values(std::vector<int64_t>{77}, /*repeat=*/false));
    auto inputs = fillSdpaBwdWithFixedOAndStats(gr, recipes);

    expectMatchesDirectForward(gr, inputs, 1e-6f);
}

// A different seed draws a different mask, so the derived O differs.
TEST(TestFillInputs, SdpaBwdPhiloxDerivationFollowsTheSeed)
{
    SdpaBwdOptions opts;
    opts.dropoutProbability = 0.5f;
    opts.seed = true;
    opts.offset = true;
    const auto gr = buildSdpaBwdGraph(opts);
    const auto derivedO = [&gr](int64_t seed) {
        InputFillRecipes recipes;
        recipes.set(18, FillRecipe::values(std::vector<int64_t>{seed}, /*repeat=*/false));
        recipes.set(19, FillRecipe::values(std::vector<int64_t>{0}, /*repeat=*/false));
        auto inputs = fillSdpaBwdWithFixedOAndStats(gr, recipes);
        const auto* o = static_cast<const float*>(inputs.at(4)->rawHostData());
        return std::vector<float>(o, o + inputs.at(4)->elementSpace());
    };
    EXPECT_NE(derivedO(1), derivedO(2));
    EXPECT_EQ(derivedO(1), derivedO(1));
}

// A Philox graph on a ragged operand is not modelled, and says so.
TEST(TestFillInputs, SdpaBwdPhiloxOnARaggedGraphIsRefused)
{
    SdpaBwdOptions opts;
    opts.dropoutProbability = 0.4f;
    opts.seed = true;
    opts.offset = true;
    opts.ragged = true;
    const auto gr = buildSdpaBwdGraph(opts);
    const auto leafUids = gr.leafInputUids({7, 8, 9});
    auto inputs = makeTensorsFromGraph(gr, leafUids);

    const auto result = fillSdpaBwd(gr, inputs, leafUids);

    EXPECT_FALSE(result.filled);
    EXPECT_NE(result.reason.find("ragged"), std::string::npos) << result.reason;
}

// The explicit-mask form of a Philox backward graph, as the references run it: the probability,
// seed and offset are gone, and a dropout mask, a scale 1 / (1 - p) and a scale inverse 1 - p
// (cuDNN's custom dropout, which makes the gradient exact) are in.
TEST(TestFillInputs, SdpaBwdPhiloxGraphRewritesToTheExplicitMaskForm)
{
    SdpaBwdOptions opts;
    opts.dropoutProbability = 0.25f;
    opts.seed = true;
    opts.offset = true;
    const auto gr = buildSdpaBwdGraph(opts);

    std::string unsupported;
    const auto dropout
        = hipdnn_integration_tests::findPhiloxBackwardDropout(*gr.graph, unsupported);
    ASSERT_TRUE(dropout.has_value()) << unsupported;
    EXPECT_EQ(dropout->seedUid, 18);
    EXPECT_EQ(dropout->offsetUid, 19);
    EXPECT_EQ(dropout->extent.batch, 1);
    EXPECT_EQ(dropout->extent.heads, kSdpaHeads);
    EXPECT_EQ(dropout->extent.seqQ, kSdpaSeqQ);
    EXPECT_EQ(dropout->extent.seqKv, kSdpaSeqKv);

    const auto buffer
        = hipdnn_integration_tests::rewritePhiloxBackwardWithExplicitMask(*gr.graph, *dropout);
    const auto& rewritten = *GetGraph(buffer.data());
    const auto& a = *rewritten.nodes()->Get(0)->attributes_as_SdpaBackwardAttributes();
    EXPECT_FALSE(a.dropout_probability().has_value());
    EXPECT_FALSE(a.seed_tensor_uid().has_value());
    EXPECT_FALSE(a.offset_tensor_uid().has_value());
    EXPECT_EQ(a.dropout_mask_tensor_uid().value(), dropout->maskUid);
    EXPECT_EQ(a.dropout_scale_tensor_uid().value(), dropout->scaleUid);
    EXPECT_EQ(a.dropout_scale_inv_tensor_uid().value(), dropout->scaleInvUid);

    std::map<int64_t, const TensorAttributes*> byUid;
    for(const auto* tensor : *rewritten.tensors())
    {
        byUid[tensor->uid()] = tensor;
    }
    EXPECT_EQ(byUid.count(18), 0U);
    EXPECT_EQ(byUid.count(19), 0U);
    ASSERT_EQ(byUid.count(dropout->maskUid), 1U);
    EXPECT_EQ(byUid.at(dropout->maskUid)->data_type(), DataType::FLOAT);
    EXPECT_EQ((std::vector<int64_t>(byUid.at(dropout->maskUid)->dims()->begin(),
                                    byUid.at(dropout->maskUid)->dims()->end())),
              (std::vector<int64_t>{1, kSdpaHeads, kSdpaSeqQ, kSdpaSeqKv}));
    ASSERT_EQ(byUid.count(dropout->scaleUid), 1U);
    EXPECT_FLOAT_EQ(byUid.at(dropout->scaleUid)->value_as_Float32Value()->value(), 1.0f / 0.75f);
    EXPECT_FLOAT_EQ(byUid.at(dropout->scaleInvUid)->value_as_Float32Value()->value(), 0.75f);

    // Explicit masks, probability 0 and plain graphs are not Philox graphs.
    const SdpaBwdOptions plain;
    const auto grPlain = buildSdpaBwdGraph(plain);
    EXPECT_FALSE(hipdnn_integration_tests::findPhiloxBackwardDropout(*grPlain.graph, unsupported)
                     .has_value());
}

// Ragged Q, K, V and O take their offsets into the forward graph. One batch laid out
// head-major, as the dense tensors are, holds the same elements, so the derived O and
// stats are the dense CPU forward of the packed Q, K and V.
TEST(TestFillInputs, SdpaBwdDerivationTakesTheRaggedOffsets)
{
    SdpaBwdOptions opts;
    opts.ragged = true;
    opts.attnScale = 0.35f;
    opts.causal = true;
    const auto gr = buildSdpaBwdGraph(opts);
    // Element offsets of the batch's origin and end: its tokens at a sequence stride of D.
    InputFillRecipes recipes;
    recipes.set(16,
                FillRecipe::values(std::vector<int64_t>{0, kSdpaSeqQ * kSdpaHeadDim},
                                   /*repeat=*/false));
    recipes.set(17,
                FillRecipe::values(std::vector<int64_t>{0, kSdpaSeqKv * kSdpaHeadDim},
                                   /*repeat=*/false));
    auto inputs = fillSdpaBwdWithFixedOAndStats(gr, recipes);

    expectMatchesDirectForward(gr, inputs, 1e-6f);
}

// Offsets the graph computes are not known when the inputs are filled.
TEST(TestFillInputs, SdpaBwdWithComputedRaggedOffsetsIsRefused)
{
    SdpaBwdOptions opts;
    opts.ragged = true;
    const auto gr = buildSdpaBwdGraph(opts);
    auto ownedUids = gr.leafInputUids({7, 8, 9});
    ownedUids.erase(std::remove(ownedUids.begin(), ownedUids.end(), 16), ownedUids.end());
    auto inputs = makeTensorsFromGraph(gr, ownedUids);

    const auto result = fillSdpaBwd(gr, inputs, ownedUids);

    EXPECT_FALSE(result.filled);
    EXPECT_NE(result.reason.find("the ragged offsets (uid 16) are not a graph input"),
              std::string::npos)
        << result.reason;
}

// With a device filler the forward runs on the device: O and stats come back current
// on both sides (the CPU forward leaves them on the host only) and are still the forward
// of Q, K and V.
TEST(TestGpuFillInputsDevice, SdpaBwdOAndStatsAreTheForwardOfQkvOnTheDevice)
{
    SKIP_IF_NO_DEVICES();
    SdpaBwdOptions opts;
    opts.ioType = DataType::BFLOAT16;
    opts.attnScale = 0.35f;
    opts.causal = true;
    const auto gr = buildSdpaBwdGraph(opts);
    DeviceInputFiller device;
    auto inputs = fillSdpaBwdWithFixedOAndStats(gr, {}, &device, deviceReferences());

    using hipdnn_data_sdk::types::bfloat16;
    using hipdnn_data_sdk::utilities::MemoryLocation;
    EXPECT_EQ(typedTensor<bfloat16>(inputs, 4).memory().location(), MemoryLocation::BOTH);
    EXPECT_EQ(typedTensor<float>(inputs, 6).memory().location(), MemoryLocation::BOTH);
    expectOAndStatsAreForwardOfQkv<bfloat16>(inputs, 0.35f, /*causal=*/true, 1e-2f);
}

TEST(TestGpuFillInputsDevice, SdpaBwdDerivationOnTheDeviceAddsTheAttnMaskAndRuntimeScale)
{
    SKIP_IF_NO_DEVICES();
    SdpaBwdOptions opts;
    opts.attnMask = true;
    opts.runtimeScale = true;
    const auto gr = buildSdpaBwdGraph(opts);
    InputFillRecipes recipes;
    recipes.set(10, FillRecipe::fixed(0.25f));
    DeviceInputFiller device;
    auto inputs = fillSdpaBwdWithFixedOAndStats(gr, recipes, &device, deviceReferences());

    using hipdnn_data_sdk::utilities::MemoryLocation;
    EXPECT_EQ(typedTensor<float>(inputs, 4).memory().location(), MemoryLocation::BOTH);
    expectOAndStatsAreForwardOfQkv<float>(inputs,
                                          0.25f,
                                          /*causal=*/false,
                                          /*oTolerance=*/1e-5f,
                                          static_cast<const float*>(inputs.at(11)->rawHostData()));
}

TEST(TestGpuFillInputsDevice, SdpaBwdWithRank3StatsIsDerivedOnTheDevice)
{
    SKIP_IF_NO_DEVICES();
    SdpaBwdOptions opts;
    opts.rank3Stats = true;
    const auto gr = buildSdpaBwdGraph(opts);
    DeviceInputFiller device;
    auto inputs = fillSdpaBwdWithFixedOAndStats(gr, {}, &device, deviceReferences());

    using hipdnn_data_sdk::utilities::MemoryLocation;
    EXPECT_EQ(typedTensor<float>(inputs, 6).memory().location(), MemoryLocation::BOTH);
    expectOAndStatsAreForwardOfQkv<float>(inputs, 1.0f, /*causal=*/false, /*oTolerance=*/1e-5f);
}

TEST(TestGpuFillInputsDevice, SdpaBwdDerivationOnTheDeviceAddsAlibi)
{
    SKIP_IF_NO_DEVICES();
    SdpaBwdOptions opts;
    opts.alibi = true;
    opts.causal = true;
    opts.attnScale = 0.35f;
    const auto gr = buildSdpaBwdGraph(opts);
    DeviceInputFiller device;
    auto inputs = fillSdpaBwdWithFixedOAndStats(gr, {}, &device, deviceReferences());

    using hipdnn_data_sdk::utilities::MemoryLocation;
    EXPECT_EQ(typedTensor<float>(inputs, 4).memory().location(), MemoryLocation::BOTH);
    expectMatchesDirectForward(gr, inputs, 1e-5f);
}

// A forward graph the GPU executor declines goes to the CPU executor.
TEST(TestGpuFillInputsDevice, SdpaBwdForwardDeclinedOnTheDeviceRunsOnTheCpu)
{
    SKIP_IF_NO_DEVICES();
    using ::testing::_;
    using ::testing::Return;
    MockReferenceGraphExecutor gpu;
    EXPECT_CALL(gpu, isApplicable(_, _)).WillOnce(Return(false));
    EXPECT_CALL(gpu, execute(_, _, _)).Times(0);
    const auto gr = buildCausalScaledSdpaBwdGraph();
    InputTensorMap inputs;

    const auto result = fillSdpaBwdWithGpuForward(gr, inputs, gpu);

    ASSERT_TRUE(result.filled) << result.reason;
    expectDerivedOnTheCpu(gr, inputs);
}

// A forward graph the GPU executor rejects before it launches (std::invalid_argument)
// goes to the CPU executor, after the GPU attempt uploaded O and stats.
TEST(TestGpuFillInputsDevice, SdpaBwdForwardRejectedOnTheDeviceRunsOnTheCpu)
{
    SKIP_IF_NO_DEVICES();
    using ::testing::_;
    using ::testing::Return;
    using ::testing::Throw;
    MockReferenceGraphExecutor gpu;
    EXPECT_CALL(gpu, isApplicable(_, _)).WillOnce(Return(true));
    EXPECT_CALL(gpu, execute(_, _, _))
        .WillOnce(Throw(std::invalid_argument("fake GPU forward: rejects the graph")));
    const auto gr = buildCausalScaledSdpaBwdGraph();
    InputTensorMap inputs;

    const auto result = fillSdpaBwdWithGpuForward(gr, inputs, gpu);

    ASSERT_TRUE(result.filled) << result.reason;
    expectDerivedOnTheCpu(gr, inputs);
}

// A device failure after the GPU executor accepted the graph is no fault in the graph:
// it fails the fill rather than falling back.
TEST(TestGpuFillInputsDevice, SdpaBwdForwardFailingOnTheDeviceIsADeviceInputError)
{
    SKIP_IF_NO_DEVICES();
    using ::testing::_;
    using ::testing::Return;
    using ::testing::Throw;
    MockReferenceGraphExecutor gpu;
    EXPECT_CALL(gpu, isApplicable(_, _)).WillOnce(Return(true));
    EXPECT_CALL(gpu, execute(_, _, _))
        .WillOnce(Throw(std::runtime_error("fake GPU forward: the launch failed")));
    const auto gr = buildCausalScaledSdpaBwdGraph();
    InputTensorMap inputs;

    EXPECT_THROW(fillSdpaBwdWithGpuForward(gr, inputs, gpu), DeviceInputError);
}

// An op missing from applyDefaultFills() makes fillInputs() refuse the whole
// graph, which the harness turns into a GTEST_SKIP. runFill() cannot catch
// that: it discards fillInputs()'s own return value and only inspects the
// recipe table afterward, so this checks fillInputs()'s result directly.
TEST(TestFillInputs, MoeGroupedMatmulFillsAllInputs)
{
    const auto gr = buildMoeGroupedMatmulGraph();
    const auto leafUids = gr.leafInputUids({4});
    auto inputs = makeTensors(leafUids);
    InputFillRecipes recipes;

    const auto result = fillInputs(*gr.graph, inputs, leafUids, recipes, hostReferences(), nullptr);

    EXPECT_TRUE(result.filled) << result.reason;
}

// An op missing from applyDefaultFills() makes fillInputs() refuse the whole
// graph, which the harness turns into a GTEST_SKIP. For MoE backward that skip
// is invisible today -- the GPU test stops at engine support first, since no
// provider implements the op -- so it would only surface once a provider lands.
// runFill() cannot catch it: an unregistered op leaves the recipe table
// untouched, and the verdict lives in fillInputs()'s own result.
TEST(TestFillInputs, MoeGroupedMatmulBwdFillsAllInputs)
{
    const auto gr = buildMoeGroupedMatmulBwdGraph();
    const auto leafUids = gr.leafInputUids({4});
    auto inputs = makeTensors(leafUids);
    InputFillRecipes recipes;

    const auto result = fillInputs(*gr.graph, inputs, leafUids, recipes, hostReferences(), nullptr);

    EXPECT_TRUE(result.filled) << result.reason;
}

// A device filler only changes how large tensors are generated. Small ones must take
// the host path -- no HIP call, so this also runs where there is no GPU -- and come out
// exactly as a fill without a filler makes them, or the filler would change every small
// tensor's values.
TEST(TestFillInputs, DeviceFillerLeavesSmallTensorsOnTheHostPath)
{
    const auto graph = buildBatchnormTrainingRuntimePbvGraph();
    const std::vector<int64_t> leafUids = {1, 3, 4, 5, 8, 9, 10};

    auto hostInputs = makeTensorsFromGraph(graph, leafUids);
    InputFillRecipes hostRecipes;
    const auto hostResult
        = fillInputs(*graph.graph, hostInputs, leafUids, hostRecipes, hostReferences(), nullptr);
    ASSERT_TRUE(hostResult.filled);
    EXPECT_EQ(hostResult.deviceFilled, 0u);

    auto deviceInputs = makeTensorsFromGraph(graph, leafUids);
    InputFillRecipes deviceRecipes;
    DeviceInputFiller device;
    const auto deviceResult = fillInputs(
        *graph.graph, deviceInputs, leafUids, deviceRecipes, hostReferences(), &device);
    ASSERT_TRUE(deviceResult.filled);
    EXPECT_EQ(deviceResult.deviceFilled, 0u);

    for(const int64_t uid : leafUids)
    {
        auto& expected = *hostInputs.at(uid);
        auto& actual = *deviceInputs.at(uid);
        ASSERT_EQ(expected.elementSpace(), actual.elementSpace()) << "uid " << uid;
        EXPECT_EQ(std::memcmp(expected.rawHostData(),
                              actual.rawHostData(),
                              expected.elementSpace() * expected.elementSize()),
                  0)
            << "uid " << uid;
    }
}

// Large tensors are generated on the device and are done by the time fillInputs()
// returns. Dropping `fillPending`, the final wait or the type dispatch each leaves a
// tensor unfilled or still being written, which only a run on a device can see.
TEST(TestFillInputsDevice, DeviceFillerFillsLargeTensorsOnTheDeviceWithinRange)
{
    SKIP_IF_NO_DEVICES();
    if(!DeviceInputFiller::isSupported())
    {
        GTEST_SKIP() << "rocRAND not available. Skipping test.";
    }

    const auto graph = buildMixedSizeConvBiasGraph();
    const std::vector<int64_t> leafUids = {1, 2, 4};

    auto inputs = makeTensorsFromGraph(graph, leafUids);
    InputFillRecipes recipes;
    DeviceInputFiller device;
    const auto result
        = fillInputs(*graph.graph, inputs, leafUids, recipes, hostReferences(), &device);
    ASSERT_TRUE(result.filled) << result.reason;
    EXPECT_EQ(result.deviceFilled, 2u);

    auto& x = typedTensor<float>(inputs, 1);
    auto& w = typedTensor<hipdnn_data_sdk::types::half>(inputs, 2);
    auto& bias = typedTensor<float>(inputs, 4);

    using hipdnn_data_sdk::utilities::MemoryLocation;
    EXPECT_EQ(x.memory().location(), MemoryLocation::DEVICE);
    EXPECT_EQ(w.memory().location(), MemoryLocation::DEVICE);
    EXPECT_NE(bias.memory().location(), MemoryLocation::DEVICE);

    // The non-const access migrates the device-written data to the host.
    const float* xData = x.memory().hostData();
    for(size_t i = 0; i < x.elementSpace(); ++i)
    {
        ASSERT_GE(xData[i], -1.0f) << "x[" << i << "]";
        ASSERT_LE(xData[i], 1.0f) << "x[" << i << "]";
    }

    const auto* wData = w.memory().hostData();
    std::set<float> distinct;
    size_t zeros = 0;
    for(size_t i = 0; i < w.elementSpace(); ++i)
    {
        const auto value = static_cast<float>(wData[i]);
        ASSERT_GE(value, -1.0f) << "w[" << i << "]";
        ASSERT_LE(value, 1.0f) << "w[" << i << "]";
        distinct.insert(value);
        zeros += value == 0.0f ? 1 : 0;
    }

    // The host fill draws a float and rounds it to half, which gives thousands of
    // distinct values over this many elements and essentially never an exact zero.
    // A 16-bit uniform scaled to [-1, 1] gives about 2000 distinct values and a zero
    // about every 2700 elements, which is a different distribution of inputs.
    EXPECT_GT(distinct.size(), 4000u);
    EXPECT_EQ(zeros, 0u);
}

// The threshold is inclusive: a tensor of exactly minElements() goes to the device and one
// element fewer stays on the host, so neither side drifts off the measured crossover.
TEST(TestFillInputsDevice, DeviceFillerThresholdIsInclusiveOfMinElements)
{
    SKIP_IF_NO_DEVICES();
    if(!DeviceInputFiller::isSupported())
    {
        GTEST_SKIP() << "rocRAND not available. Skipping test.";
    }

    const auto elements = static_cast<int64_t>(DeviceInputFiller::minElements());
    const std::vector<int64_t> belowDims = {elements - 1};
    const std::vector<int64_t> atDims = {elements};
    const std::vector<int64_t> strides = {1};
    hipdnn_data_sdk::utilities::Tensor<float> below(belowDims, strides);
    hipdnn_data_sdk::utilities::Tensor<float> at(atDims, strides);

    DeviceInputFiller device;
    const auto recipe = FillRecipe::free(-1.0f, 1.0f);
    EXPECT_FALSE(device.tryFill(below, recipe, 1));
    EXPECT_TRUE(device.tryFill(at, recipe, 1));
    device.waitForFills();
}

// ── Data-type defaults ──────────────────────────────────────────────────────

// A data type added to the schema without a fill decision would otherwise fall
// back to [-1, 1] silently, which is how FP4 ended up reaching 3 of its 8
// magnitudes.
TEST(TestFillInputs, DefaultFillCoversEveryDataType)
{
    for(const auto dataType : EnumValuesDataType())
    {
        if(dataType == DataType::UNSET)
        {
            EXPECT_THROW(defaultFillFor(dataType), std::invalid_argument);
            continue;
        }
        EXPECT_NO_THROW(defaultFillFor(dataType)) << EnumNameDataType(dataType);
    }
}

// The default must reach every representable magnitude, including 0 and the
// largest finite value: 8 for E2M1, 32 for each FP6 format.
TEST(TestFillInputs, NarrowFloatDefaultsReachFullRange)
{
    namespace types = hipdnn_data_sdk::types;

    const auto fp4 = filledMagnitudes<types::fp4_e2m1>(DataType::FP4_E2M1);
    EXPECT_EQ(fp4.size(), 8u);
    EXPECT_FLOAT_EQ(*fp4.rbegin(), 6.0f);

    const auto e2m3 = filledMagnitudes<types::fp6_e2m3>(DataType::FP6_E2M3);
    EXPECT_EQ(e2m3.size(), 32u);
    EXPECT_FLOAT_EQ(*e2m3.rbegin(), 7.5f);

    const auto e3m2 = filledMagnitudes<types::fp6_e3m2>(DataType::FP6_E3M2);
    EXPECT_EQ(e3m2.size(), 32u);
    EXPECT_FLOAT_EQ(*e3m2.rbegin(), 28.0f);
}

// The dtype default reaches inputs of ops that register no fills of their own,
// and is recorded so meta.inputs names the range.
TEST(TestFillInputs, NarrowDtypeOnGenericOpGetsDtypeDefault)
{
    const auto gr = buildMatmulGraph(DataType::FP4_E2M1);
    const auto leafUids = gr.leafInputUids({3});
    auto inputs = makeTensorsFromGraph(gr, leafUids);
    InputFillRecipes recipes;

    const auto result = fillInputs(*gr.graph, inputs, leafUids, recipes, hostReferences(), nullptr);

    ASSERT_TRUE(result.filled) << result.reason;
    EXPECT_EQ(recipes.fill(1), FillRecipe::free(-6.0f, 6.0f));
    EXPECT_EQ(recipes.fills().count(2), 0u);
}

// Float graphs keep the generic fill and record nothing, so their recaptured
// meta.inputs stay byte-identical.
TEST(TestFillInputs, FloatGraphRecordsNoDtypeDefaults)
{
    const auto gr = buildConvFwdGraph();
    const auto leafUids = gr.leafInputUids({3});
    auto inputs = makeTensors(leafUids);
    InputFillRecipes recipes;

    const auto result = fillInputs(*gr.graph, inputs, leafUids, recipes, hostReferences(), nullptr);

    ASSERT_TRUE(result.filled) << result.reason;
    EXPECT_TRUE(recipes.fills().empty());
}

// ── Block-scale dequantize (MX matmul) ──────────────────────────────────────

// Scale is 2^-floor(log2(amax)) * [0.5, 2] against the operand's range, so the
// dequantized FP4/FP6 block peaks at 3 to 3.75. FP8 keeps today's [-1, 1] /
// [0.5, 2], and its generic operand range is not recorded.
TEST(TestFillInputs, BlockScaleDequantizeScaleNormalized)
{
    struct Case
    {
        DataType xType;
        FillRecipe x;
        FillRecipe scale;
    };
    const std::vector<Case> cases = {
        {DataType::FP4_E2M1, FillRecipe::free(-6.0f, 6.0f), FillRecipe::free(0.125f, 0.5f)},
        {DataType::FP6_E2M3, FillRecipe::free(-7.5f, 7.5f), FillRecipe::free(0.125f, 0.5f)},
        {DataType::FP6_E3M2, FillRecipe::free(-28.0f, 28.0f), FillRecipe::free(0.03125f, 0.125f)},
        {DataType::FP8_E4M3, FillRecipe{}, FillRecipe::free(0.5f, 2.0f)},
        {DataType::FP8_E5M2, FillRecipe{}, FillRecipe::free(0.5f, 2.0f)},
    };

    for(const auto& c : cases)
    {
        SCOPED_TRACE(EnumNameDataType(c.xType));
        const auto recipes = fillBlockScaleDequantizeMatmul(c.xType);
        EXPECT_EQ(recipes.fill(1), c.x);
        EXPECT_EQ(recipes.fills().count(1), c.x != FillRecipe{} ? 1u : 0u);
        EXPECT_EQ(recipes.fill(2), c.scale);
        EXPECT_EQ(recipes.fills().count(3), 0u);
    }
}

// A test override of the operand range renormalizes the scale default.
TEST(TestFillInputs, OverrideOfOperandRenormalizesScale)
{
    InputFillRecipes overrides;
    overrides.set(1, FillRecipe::free(-2.0f, 2.0f));

    const auto recipes = fillBlockScaleDequantizeMatmul(DataType::FP4_E2M1, overrides);

    EXPECT_EQ(recipes.fill(1), FillRecipe::free(-2.0f, 2.0f));
    EXPECT_EQ(recipes.fill(2), FillRecipe::free(0.25f, 1.0f));
}

// Recaptured bundles carry the operand and scale ranges in metadata.inputs.
TEST(TestFillInputs, BlockScaleDequantizeRangesRecordedInMetadata)
{
    const auto inputs = fillBlockScaleDequantizeMatmul(DataType::FP4_E2M1).toJson();

    ASSERT_TRUE(inputs.contains("1"));
    EXPECT_EQ(inputs.at("1").at("kind").get<std::string>(), "free");
    EXPECT_FLOAT_EQ(inputs.at("1").at("lo").get<float>(), -6.0f);
    EXPECT_FLOAT_EQ(inputs.at("1").at("hi").get<float>(), 6.0f);

    ASSERT_TRUE(inputs.contains("2"));
    EXPECT_FLOAT_EQ(inputs.at("2").at("lo").get<float>(), 0.125f);
    EXPECT_FLOAT_EQ(inputs.at("2").at("hi").get<float>(), 0.5f);
}

// ── Domain fills ────────────────────────────────────────────────────────────

template <typename T>
class TestFillInputsDomain : public ::testing::Test
{
};

using DomainTypes = ::testing::Types<float,
                                     double,
                                     hipdnn_data_sdk::types::half,
                                     hipdnn_data_sdk::types::bfloat16,
                                     hipdnn_data_sdk::types::fp8_e4m3,
                                     hipdnn_data_sdk::types::fp8_e5m2>;
TYPED_TEST_SUITE(TestFillInputsDomain, DomainTypes, );

// A seed that is ignored, or a generator reading state it never set, gives the same bytes
// for every seed or different bytes for the same one.
TYPED_TEST(TestFillInputsDomain, EveryKindIsDeterministicPerSeed)
{
    using T = TypeParam;
    const std::vector<FillRecipe> recipes
        = {FillRecipe::nonzero(-1.0f, 1.0f),
           FillRecipe::large(64.0f),
           FillRecipe::subnormal(),
           FillRecipe::nonFinite(FillRecipe::SpecialValue::QUIET_NAN, 0.25f)};

    for(const auto& recipe : recipes)
    {
        SCOPED_TRACE(InputFillRecipes::kindToString(recipe.kind));
        const auto first = fillSingle<T>(recipe, 7);
        const auto again = fillSingle<T>(recipe, 7);
        const auto other = fillSingle<T>(recipe, 8);
        ASSERT_TRUE(first.result.filled) << first.result.reason;
        ASSERT_TRUE(again.result.filled) << again.result.reason;
        ASSERT_TRUE(other.result.filled) << other.result.reason;

        EXPECT_TRUE(sameBytes(first.values, again.values));
        EXPECT_FALSE(sameBytes(first.values, other.values));
    }
}

// An element that rounds to zero in a narrow type (a half below 2^-25, an fp8 below half its
// smallest subnormal) is a zero, so a nonzero fill that only tested the float draw would
// leave zeros in the tensor. The range is 1.5 smallest subnormals wide, so a third of the
// draws round to zero and the redraw has to catch them.
TYPED_TEST(TestFillInputsDomain, NonzeroNeverYieldsZeroAfterRoundingToTheDataType)
{
    using T = TypeParam;
    const double smallest = asDouble(std::numeric_limits<T>::denorm_min());
    const float reach
        = std::max(static_cast<float>(1.5 * smallest), std::numeric_limits<float>::denorm_min());

    const auto filled = fillSingle<T>(FillRecipe::nonzero(-reach, reach));
    ASSERT_TRUE(filled.result.filled) << filled.result.reason;

    std::size_t atSmallest = 0;
    for(const T v : filled.values)
    {
        const double d = asDouble(v);
        ASSERT_NE(d, 0.0);
        atSmallest += std::fabs(d) == smallest ? 1U : 0U;
    }
    // Where the range is a normal float, rounding really did reach the smallest subnormal, so
    // the redraw path ran.
    if(smallest > 1e-30)
    {
        EXPECT_GT(atSmallest, 0u);
    }
}

// A range whose every value rounds to zero in the type cannot be made nonzero; drawing
// forever, or returning zeros, hides it.
TYPED_TEST(TestFillInputsDomain, NonzeroOverARangeThatRoundsToZeroIsUnsupported)
{
    using T = TypeParam;
    const double smallest = asDouble(std::numeric_limits<T>::denorm_min());
    const auto reach = static_cast<float>(0.25 * smallest);

    expectUnsupported<T>(FillRecipe::nonzero(-reach, reach), "\"nonzero\"");
    expectUnsupported<T>(FillRecipe::nonzero(0.0f, 0.0f), "\"nonzero\"");
}

// A subnormal produced by rounding a tiny float flushes to zero or rounds up to the smallest
// normal in a narrow type; every element must be a real subnormal of its own type.
TYPED_TEST(TestFillInputsDomain, SubnormalFillsEveryElementBelowTheSmallestNormal)
{
    using T = TypeParam;
    const auto filled = fillSingle<T>(FillRecipe::subnormal());
    ASSERT_TRUE(filled.result.filled) << filled.result.reason;

    std::set<double> distinct;
    std::size_t negatives = 0;
    for(const T v : filled.values)
    {
        ASSERT_TRUE(isSubnormalValue(v)) << asDouble(v);
        distinct.insert(asDouble(v));
        negatives += asDouble(v) < 0.0 ? 1U : 0U;
    }
    // Both signs, and many subnormal codes where the type has many.
    EXPECT_GT(negatives, 0u);
    EXPECT_LT(negatives, filled.values.size());
    EXPECT_GT(distinct.size(), std::numeric_limits<T>::digits > 6 ? 100u : 4u);
}

// A large fill beyond what the type can hold must clamp to its largest finite value, not
// overflow to infinity or NaN; and the magnitudes must sit in the upper half [top/2, top].
TYPED_TEST(TestFillInputsDomain, LargeStaysWithinTheScaleAndTheTypesMaximum)
{
    using T = TypeParam;
    const double maxFinite = asDouble(std::numeric_limits<T>::max());
    // 1/128 covers the rounding of a bound that is not itself representable.
    constexpr double slack = 1.0 / 128.0;

    for(const float scale : {64.0f, 1e30f})
    {
        SCOPED_TRACE(scale);
        const double top = std::min(static_cast<double>(scale), maxFinite);
        const auto filled = fillSingle<T>(FillRecipe::large(scale));
        ASSERT_TRUE(filled.result.filled) << filled.result.reason;

        std::size_t negatives = 0;
        for(const T v : filled.values)
        {
            const double d = asDouble(v);
            ASSERT_TRUE(std::isfinite(d)) << d;
            EXPECT_LE(std::fabs(d), maxFinite);
            EXPECT_LE(std::fabs(d), top * (1.0 + slack));
            EXPECT_GE(std::fabs(d), 0.5 * top * (1.0 - slack));
            negatives += d < 0.0 ? 1U : 0U;
        }
        EXPECT_GT(negatives, 0u);
        EXPECT_LT(negatives, filled.values.size());
    }
}

// A fraction of 0.25 of 4096 elements is exactly 1024 non-finite, at positions fixed by the
// seed and spread over the tensor; the rest are the free draw inside [lo, hi]. A per-element
// coin flip, or a planted value leaking into the free share, breaks the count.
TYPED_TEST(TestFillInputsDomain, SpecialPlantsExactlyTheRequestedShareAtSeededPositions)
{
    using T = TypeParam;
    const auto recipe = FillRecipe::nonFinite(FillRecipe::SpecialValue::QUIET_NAN, 0.25f);

    const auto filled = fillSingle<T>(recipe, 7);
    ASSERT_TRUE(filled.result.filled) << filled.result.reason;
    std::set<std::size_t> positions;
    for(std::size_t i = 0; i < filled.values.size(); ++i)
    {
        const double d = asDouble(filled.values[i]);
        if(std::isnan(d))
        {
            positions.insert(i);
        }
        else
        {
            ASSERT_TRUE(std::isfinite(d)) << "index " << i;
            EXPECT_GE(d, -1.0) << "index " << i;
            EXPECT_LE(d, 1.0) << "index " << i;
        }
    }
    EXPECT_EQ(positions.size(), 1024u);

    // Spread: neither half of the tensor holds nearly all of them.
    const auto inFirstHalf = static_cast<std::size_t>(
        std::count_if(positions.begin(), positions.end(), [&](std::size_t p) { return p < 2048; }));
    EXPECT_GT(inFirstHalf, 400u);
    EXPECT_LT(inFirstHalf, 624u);

    // The positions are a function of the seed.
    const auto again = fillSingle<T>(recipe, 7);
    const auto other = fillSingle<T>(recipe, 8);
    ASSERT_TRUE(again.result.filled);
    ASSERT_TRUE(other.result.filled);
    const auto nanPositions = [](const std::vector<T>& values) {
        std::set<std::size_t> result;
        for(std::size_t i = 0; i < values.size(); ++i)
        {
            if(std::isnan(asDouble(values[i])))
            {
                result.insert(i);
            }
        }
        return result;
    };
    EXPECT_EQ(nanPositions(again.values), positions);
    EXPECT_NE(nanPositions(other.values), positions);
}

// An all-zero fill that skipped elements, or wrote something near zero, would leave a
// normalization's variance test unexercised; every element, including strided ones, is zero.
TYPED_TEST(TestFillInputsDomain, ZerosFillsEveryElementWithZero)
{
    using T = TypeParam;
    const auto filled = fillSingle<T>(FillRecipe::zeros());
    ASSERT_TRUE(filled.result.filled) << filled.result.reason;
    for(const T v : filled.values)
    {
        ASSERT_EQ(asDouble(v), 0.0);
    }
}

// The sign of an infinity is the recipe's: +inf must not come out as -inf or NaN.
TYPED_TEST(TestFillInputsDomain, SpecialInfinitiesKeepTheirSign)
{
    using T = TypeParam;
    if constexpr(std::numeric_limits<T>::has_infinity)
    {
        for(const auto special :
            {FillRecipe::SpecialValue::POS_INF, FillRecipe::SpecialValue::NEG_INF})
        {
            const bool positive = special == FillRecipe::SpecialValue::POS_INF;
            const auto filled = fillSingle<T>(FillRecipe::nonFinite(special, 0.5f));
            ASSERT_TRUE(filled.result.filled) << filled.result.reason;
            std::size_t planted = 0;
            for(const T v : filled.values)
            {
                const double d = asDouble(v);
                if(std::isinf(d))
                {
                    EXPECT_EQ(d > 0.0, positive);
                    ++planted;
                }
                else
                {
                    EXPECT_TRUE(std::isfinite(d));
                }
            }
            EXPECT_EQ(planted, filled.values.size() / 2);
        }
    }
    else
    {
        GTEST_SKIP() << "this data type has no infinity";
    }
}

// ── Domain fills: data types the kinds cannot or can only partly use ──────────────────────

// A fraction of 1 is every element, 0 is none, and a positive fraction too small to round to
// one element still plants one: a "special" case must not silently be a plain FREE one.
TEST(TestFillInputs, SpecialFractionBoundsAndTheMinimumOfOne)
{
    const auto nan = FillRecipe::SpecialValue::QUIET_NAN;
    const auto countNan = [](const SingleFill<float>& filled) {
        return std::count_if(
            filled.values.begin(), filled.values.end(), [](float v) { return std::isnan(v); });
    };

    const auto all = fillSingle<float>(FillRecipe::nonFinite(nan, 1.0f), 7, 4, 4);
    const auto none = fillSingle<float>(FillRecipe::nonFinite(nan, 0.0f), 7, 4, 4);
    const auto tiny = fillSingle<float>(FillRecipe::nonFinite(nan, 0.001f), 7, 4, 4);
    ASSERT_TRUE(all.result.filled && none.result.filled && tiny.result.filled);
    EXPECT_EQ(countNan(all), 16);
    EXPECT_EQ(countNan(none), 0);
    EXPECT_EQ(countNan(tiny), 1);
}

// The free share of a special fill honors [lo, hi]; using the default range instead would put
// values outside it.
TEST(TestFillInputs, SpecialFreeShareFollowsTheRecipeRange)
{
    const auto filled = fillSingle<float>(
        FillRecipe::nonFinite(FillRecipe::SpecialValue::POS_INF, 0.25f, 10.0f, 20.0f));
    ASSERT_TRUE(filled.result.filled) << filled.result.reason;
    for(const float v : filled.values)
    {
        if(!std::isinf(v))
        {
            ASSERT_GE(v, 10.0f);
            ASSERT_LE(v, 20.0f);
        }
    }
}

// A value the type cannot hold must be refused, not stored as something else: e4m3 has one
// NaN and no infinity, the sub-byte floats have neither, e8m0 has a NaN only, and an integer
// has no non-finite value at all.
TEST(TestFillInputs, SpecialOnATypeWithoutTheValueIsUnsupported)
{
    const auto nan = FillRecipe::SpecialValue::QUIET_NAN;
    const auto inf = FillRecipe::SpecialValue::POS_INF;
    const auto negInf = FillRecipe::SpecialValue::NEG_INF;

    expectUnsupported<types::fp8_e4m3>(FillRecipe::nonFinite(inf, 0.25f), "on fp8_e4m3");
    expectUnsupported<types::fp8_e4m3>(FillRecipe::nonFinite(negInf, 0.25f), "on fp8_e4m3");
    expectUnsupported<types::fp8_e4m3_fnuz>(FillRecipe::nonFinite(inf, 0.25f), "on fp8_e4m3_fnuz");
    expectUnsupported<types::fp8_e5m2_fnuz>(FillRecipe::nonFinite(inf, 0.25f), "on fp8_e5m2_fnuz");
    expectUnsupported<types::fp8_e8m0>(FillRecipe::nonFinite(inf, 0.25f), "on fp8_e8m0");
    expectUnsupported<types::fp4_e2m1>(FillRecipe::nonFinite(nan, 0.25f), "on fp4_e2m1");
    expectUnsupported<types::fp4_e2m1>(FillRecipe::nonFinite(inf, 0.25f), "on fp4_e2m1");
    expectUnsupported<types::fp6_e2m3>(FillRecipe::nonFinite(nan, 0.25f), "on fp6_e2m3");
    expectUnsupported<types::fp6_e3m2>(FillRecipe::nonFinite(inf, 0.25f), "on fp6_e3m2");
    expectUnsupported<std::int32_t>(FillRecipe::nonFinite(nan, 0.25f), "on int32");
}

// e4m3's single NaN encoding is the value planted, and the types that do have infinity take
// it: the refusals above must not have spread to the supported combinations.
TEST(TestFillInputs, SpecialOnTypesThatHoldTheValueIsAccepted)
{
    const auto nan = FillRecipe::SpecialValue::QUIET_NAN;

    const auto e4m3 = fillSingle<types::fp8_e4m3>(FillRecipe::nonFinite(nan, 0.5f));
    ASSERT_TRUE(e4m3.result.filled) << e4m3.result.reason;
    EXPECT_EQ(std::count_if(e4m3.values.begin(),
                            e4m3.values.end(),
                            [](types::fp8_e4m3 v) { return std::isnan(asDouble(v)); }),
              2048);

    const auto e5m2 = fillSingle<types::fp8_e5m2>(
        FillRecipe::nonFinite(FillRecipe::SpecialValue::NEG_INF, 0.5f));
    ASSERT_TRUE(e5m2.result.filled) << e5m2.result.reason;
    EXPECT_EQ(std::count_if(
                  e5m2.values.begin(),
                  e5m2.values.end(),
                  [](types::fp8_e5m2 v) { return asDouble(v) < 0.0 && std::isinf(asDouble(v)); }),
              2048);

    const auto e8m0 = fillSingle<types::fp8_e8m0>(FillRecipe::nonFinite(nan, 0.5f, 0.5f, 2.0f));
    ASSERT_TRUE(e8m0.result.filled) << e8m0.result.reason;
    EXPECT_EQ(std::count_if(e8m0.values.begin(),
                            e8m0.values.end(),
                            [](types::fp8_e8m0 v) { return std::isnan(asDouble(v)); }),
              2048);
}

// Converting an infinity from float saturates it to the largest finite value in the fp8 types, so
// a planted non-finite value must be written as the type's own encoding. Checked by raw bits
// (OCP and IEEE encodings), with every element planted: half NaN 0x7E00 and +-inf 0x7C00 / 0xFC00,
// bf16 0x7FC0 and 0x7F80 / 0xFF80, e4m3 NaN 0x7F, e5m2 NaN 0x7F and +-inf 0x7C / 0xFC, the fnuz
// formats' NaN 0x80, e8m0 NaN 0xFF.
template <typename T>
static void expectEveryElementHasBits(const FillRecipe& recipe, unsigned int bits)
{
    SCOPED_TRACE(EnumNameDataType(dataTypeOf<T>()));
    const auto filled = fillSingle<T>(recipe, 7, 4, 4);
    ASSERT_TRUE(filled.result.filled) << filled.result.reason;
    ASSERT_EQ(filled.values.size(), 16u);
    for(const T v : filled.values)
    {
        ASSERT_EQ(static_cast<unsigned int>(v.data), bits);
    }
}

TEST(TestFillInputs, SpecialValuesAreWrittenAsTheTypesOwnEncoding)
{
    const auto nan = FillRecipe::nonFinite(FillRecipe::SpecialValue::QUIET_NAN, 1.0f);
    const auto inf = FillRecipe::nonFinite(FillRecipe::SpecialValue::POS_INF, 1.0f);
    const auto negInf = FillRecipe::nonFinite(FillRecipe::SpecialValue::NEG_INF, 1.0f);

    expectEveryElementHasBits<types::half>(nan, 0x7E00U);
    expectEveryElementHasBits<types::half>(inf, 0x7C00U);
    expectEveryElementHasBits<types::half>(negInf, 0xFC00U);
    expectEveryElementHasBits<types::bfloat16>(nan, 0x7FC0U);
    expectEveryElementHasBits<types::bfloat16>(inf, 0x7F80U);
    expectEveryElementHasBits<types::bfloat16>(negInf, 0xFF80U);
    expectEveryElementHasBits<types::fp8_e4m3>(nan, 0x7FU);
    expectEveryElementHasBits<types::fp8_e5m2>(nan, 0x7FU);
    expectEveryElementHasBits<types::fp8_e5m2>(inf, 0x7CU);
    expectEveryElementHasBits<types::fp8_e5m2>(negInf, 0xFCU);
    expectEveryElementHasBits<types::fp8_e4m3_fnuz>(nan, 0x80U);
    expectEveryElementHasBits<types::fp8_e5m2_fnuz>(nan, 0x80U);
    expectEveryElementHasBits<types::fp8_e8m0>(nan, 0xFFU);
}

// Integers and e8m0 have no subnormal values; "every element is subnormal" has no answer there,
// so the fill is refused rather than writing zeros or the smallest value.
TEST(TestFillInputs, SubnormalOnATypeWithoutSubnormalsIsUnsupported)
{
    expectUnsupported<std::int32_t>(FillRecipe::subnormal(), "\"subnormal\" on int32");
    expectUnsupported<std::int8_t>(FillRecipe::subnormal(), "\"subnormal\" on int8");
    expectUnsupported<std::uint8_t>(FillRecipe::subnormal(), "\"subnormal\" on uint8");
    expectUnsupported<std::int64_t>(FillRecipe::subnormal(), "\"subnormal\" on int64");
    expectUnsupported<types::fp8_e8m0>(FillRecipe::subnormal(), "\"subnormal\" on fp8_e8m0");
}

// The narrow floats have only a handful of subnormals; the fill must draw those and no value
// outside them (not zero, not the smallest normal), and reach each one. Expected sets are
// k * 2^-n from the formats' definitions: fp4 e2m1 0.5; fp6 e2m3 k/8, k = 1..7; fp6 e3m2 k/16,
// k = 1..3; fp8 e4m3 k * 2^-9, k = 1..7; fp8 e5m2 k * 2^-16, k = 1..3.
TEST(TestFillInputs, SubnormalOnNarrowFormatsDrawsExactlyTheirSubnormalValues)
{
    expectSubnormalMagnitudes<types::fp4_e2m1>({0.5});
    expectSubnormalMagnitudes<types::fp6_e2m3>({0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875});
    expectSubnormalMagnitudes<types::fp6_e3m2>({0.0625, 0.125, 0.1875});
    expectSubnormalMagnitudes<types::fp8_e4m3>({std::ldexp(1.0, -9),
                                                std::ldexp(2.0, -9),
                                                std::ldexp(3.0, -9),
                                                std::ldexp(4.0, -9),
                                                std::ldexp(5.0, -9),
                                                std::ldexp(6.0, -9),
                                                std::ldexp(7.0, -9)});
    expectSubnormalMagnitudes<types::fp8_e5m2>(
        {std::ldexp(1.0, -16), std::ldexp(2.0, -16), std::ldexp(3.0, -16)});
}

// e8m0 holds only powers of two, so it has no zero to fill with.
TEST(TestFillInputs, ZerosOnATypeWithoutZeroIsUnsupported)
{
    expectUnsupported<types::fp8_e8m0>(FillRecipe::zeros(), "\"zeros\" on fp8_e8m0");
}

// Zeros and the fixed kind work on every element type, including those with no typed generator
// (bool), through ITensor; the other kinds there are refused, not silently FREE.
TEST(TestFillInputs, ElementTypesWithoutAGeneratorTakeOnlyZeros)
{
    const auto zeros = fillSingle<bool>(FillRecipe::zeros());
    ASSERT_TRUE(zeros.result.filled) << zeros.result.reason;
    EXPECT_EQ(std::count(zeros.values.begin(), zeros.values.end(), true), 0);

    expectUnsupported<bool>(FillRecipe::nonzero(-1.0f, 1.0f), "no host generator");
    expectUnsupported<bool>(FillRecipe::large(10.0f), "no host generator");
}

// An integer nonzero fill draws from the integers of [lo, hi] without zero: [-1, 1] is
// {-1, 1}, both reached. Truncating a float draw would give mostly zero.
TEST(TestFillInputs, NonzeroOnIntegersSkipsZero)
{
    const auto filled = fillSingle<std::int8_t>(FillRecipe::nonzero(-1.0f, 1.0f));
    ASSERT_TRUE(filled.result.filled) << filled.result.reason;
    const std::set<std::int8_t> seen(filled.values.begin(), filled.values.end());
    EXPECT_EQ(seen, (std::set<std::int8_t>{-1, 1}));

    const auto positive = fillSingle<std::uint8_t>(FillRecipe::nonzero(-3.0f, 3.0f));
    ASSERT_TRUE(positive.result.filled) << positive.result.reason;
    const std::set<std::uint8_t> positiveSeen(positive.values.begin(), positive.values.end());
    EXPECT_EQ(positiveSeen, (std::set<std::uint8_t>{1, 2, 3}));

    expectUnsupported<std::int32_t>(FillRecipe::nonzero(0.0f, 0.0f), "no nonzero integer");
    expectUnsupported<std::int32_t>(FillRecipe::nonzero(0.2f, 0.8f), "no nonzero integer");
}

// Fills a T input with `recipe` and checks every element is in [lowest, highest], nonzero, and
// that more than one value was drawn.
template <typename T>
static void
    expectNonzeroValuesIn(const FillRecipe& recipe, std::int64_t lowest, std::int64_t highest)
{
    SCOPED_TRACE(EnumNameDataType(dataTypeOf<T>()));
    const auto filled = fillSingle<T>(recipe);
    ASSERT_TRUE(filled.result.filled) << filled.result.reason;
    std::set<std::int64_t> seen;
    for(const T v : filled.values)
    {
        std::int64_t value = 0;
        if constexpr(sizeof(T) == 1)
        {
            value = static_cast<int>(v);
        }
        else
        {
            value = static_cast<std::int64_t>(v);
        }
        ASSERT_GE(value, lowest);
        ASSERT_LE(value, highest);
        ASSERT_NE(value, 0);
        seen.insert(value);
    }
    EXPECT_GT(seen.size(), 1u);
}

// The integers of [lo, hi] are judged against the type before it clamps: [200, 300] on int8
// used to clamp both ends to 127 and fill everything with 127, a value outside the range. A
// range the type cannot reach, an empty one, and one holding only zero are refused, for every
// integer type.
TEST(TestFillInputs, NonzeroOnIntegersRefusesRangesTheTypeCannotReach)
{
    const std::string why = "no nonzero integer";
    expectUnsupported<std::int8_t>(FillRecipe::nonzero(200.0f, 300.0f), why);
    expectUnsupported<std::int8_t>(FillRecipe::nonzero(-300.0f, -200.0f), why);
    expectUnsupported<std::uint8_t>(FillRecipe::nonzero(256.0f, 300.0f), why);
    expectUnsupported<std::uint8_t>(FillRecipe::nonzero(-300.0f, -5.0f), why);
    expectUnsupported<std::int32_t>(FillRecipe::nonzero(1e10f, 2e10f), why);
    expectUnsupported<std::int32_t>(FillRecipe::nonzero(-2e10f, -1e10f), why);
    expectUnsupported<std::int64_t>(FillRecipe::nonzero(1e30f, 2e30f), why);
    expectUnsupported<std::int64_t>(FillRecipe::nonzero(-2e30f, -1e30f), why);

    expectUnsupported<std::int8_t>(FillRecipe::nonzero(0.0f, 0.0f), why);
    expectUnsupported<std::int8_t>(FillRecipe::nonzero(-0.5f, 0.5f), why);
    expectUnsupported<std::uint8_t>(FillRecipe::nonzero(-0.5f, 0.5f), why);
    expectUnsupported<std::int32_t>(FillRecipe::nonzero(-0.5f, 0.5f), why);
    expectUnsupported<std::int64_t>(FillRecipe::nonzero(0.0f, 0.0f), why);
    expectUnsupported<std::int64_t>(FillRecipe::nonzero(-0.5f, 0.5f), why);
}

// A range straddling the type's edge is cut to the part the type holds, never to the edge alone.
TEST(TestFillInputs, NonzeroOnIntegersDrawsFromTheRangeIntersectedWithTheType)
{
    expectNonzeroValuesIn<std::int8_t>(FillRecipe::nonzero(100.0f, 300.0f), 100, 127);
    expectNonzeroValuesIn<std::int8_t>(FillRecipe::nonzero(-300.0f, -100.0f), -128, -100);
    expectNonzeroValuesIn<std::uint8_t>(FillRecipe::nonzero(200.0f, 400.0f), 200, 255);
    expectNonzeroValuesIn<std::int32_t>(FillRecipe::nonzero(2e9f, 3e9f),
                                        static_cast<std::int64_t>(2e9f),
                                        std::numeric_limits<std::int32_t>::max());
    expectNonzeroValuesIn<std::int64_t>(FillRecipe::nonzero(5e18f, 1e19f),
                                        static_cast<std::int64_t>(5e18f),
                                        std::numeric_limits<std::int64_t>::max());
}

// Ordinary ranges are untouched by the intersection and never yield zero, with both signs
// reached when the range has both.
TEST(TestFillInputs, NonzeroOnIntegersOrdinaryRangesNeverYieldZero)
{
    expectNonzeroValuesIn<std::int8_t>(FillRecipe::nonzero(-5.0f, 5.0f), -5, 5);
    expectNonzeroValuesIn<std::int32_t>(FillRecipe::nonzero(-1000.0f, 7.0f), -1000, 7);
    expectNonzeroValuesIn<std::int64_t>(FillRecipe::nonzero(-3.0f, 2.0f), -3, 2);
    expectNonzeroValuesIn<std::uint8_t>(FillRecipe::nonzero(0.0f, 9.0f), 1, 9);
    expectNonzeroValuesIn<std::int32_t>(FillRecipe::nonzero(10.0f, 20.0f), 10, 20);
}

// An integer large fill is in [ceil(top / 2), top] with top at most the type's maximum: an
// int8 scale of 1000 is [64, 127], a uint8 scale of 300 is [128, 255], and a scale below 1 has
// no integer.
TEST(TestFillInputs, LargeOnIntegersClampsToTheTypeMaximum)
{
    const auto wide = fillSingle<std::int8_t>(FillRecipe::large(1000.0f));
    ASSERT_TRUE(wide.result.filled) << wide.result.reason;
    for(const std::int8_t v : wide.values)
    {
        ASSERT_GE(std::abs(static_cast<int>(v)), 64);
        ASSERT_LE(std::abs(static_cast<int>(v)), 127);
    }

    const auto unsignedWide = fillSingle<std::uint8_t>(FillRecipe::large(300.0f));
    ASSERT_TRUE(unsignedWide.result.filled) << unsignedWide.result.reason;
    for(const std::uint8_t v : unsignedWide.values)
    {
        ASSERT_GE(v, 128);
    }

    expectUnsupported<std::int32_t>(FillRecipe::large(0.5f), "scale >= 1");
}

// "At most the type's maximum" with a literal: half's is 65504, e4m3's 448. A scale beyond
// them is clamped, so every element is finite, and the draw reaches the upper end.
TEST(TestFillInputs, LargeBeyondTheTypeMaximumClampsToIt)
{
    const auto narrow = fillSingle<types::half>(FillRecipe::large(1e30f));
    ASSERT_TRUE(narrow.result.filled) << narrow.result.reason;
    double widest = 0.0;
    for(const auto v : narrow.values)
    {
        const double d = std::fabs(asDouble(v));
        ASSERT_TRUE(std::isfinite(d));
        ASSERT_GE(d, 32752.0);
        ASSERT_LE(d, 65504.0);
        widest = std::max(widest, d);
    }
    EXPECT_GT(widest, 60000.0);

    const auto e4m3 = fillSingle<types::fp8_e4m3>(FillRecipe::large(1e30f));
    ASSERT_TRUE(e4m3.result.filled) << e4m3.result.reason;
    for(const auto v : e4m3.values)
    {
        const double d = std::fabs(asDouble(v));
        ASSERT_TRUE(std::isfinite(d));
        ASSERT_GE(d, 224.0);
        ASSERT_LE(d, 448.0);
    }
}

// Unusable parameters set programmatically (parsing rejects them in JSON) are refused by the
// fill itself: a zero or NaN scale, a fraction outside [0, 1], an unordered range.
TEST(TestFillInputs, UnusableRecipeParametersAreUnsupported)
{
    expectUnsupported<float>(FillRecipe::large(0.0f), "\"large\"");
    expectUnsupported<float>(FillRecipe::large(std::numeric_limits<float>::quiet_NaN()),
                             "\"large\"");
    expectUnsupported<float>(FillRecipe::nonFinite(FillRecipe::SpecialValue::QUIET_NAN, 1.5f),
                             "\"special\"");
    expectUnsupported<float>(FillRecipe::nonFinite(FillRecipe::SpecialValue::QUIET_NAN, -0.1f),
                             "\"special\"");
    expectUnsupported<float>(FillRecipe::nonzero(1.0f, -1.0f), "\"nonzero\"");
}

// Sub-byte graphs are filled once unpacked and once bit-packed and the two must hold the same
// values; a packed fill that diverged would compare a different input on each side. Checked
// for a row-major and a column-major dense layout, where the packed slot of a coordinate
// differs from its logical index.
TEST(TestFillInputs, PackedSubByteTensorsHoldTheSameValuesAsUnpackedOnes)
{
    using hipdnn_data_sdk::utilities::PackedFp4Tensor;
    using hipdnn_data_sdk::utilities::PackedFp6Tensor;

    const std::vector<FillRecipe> recipes = {FillRecipe::nonzero(-1.0f, 1.0f),
                                             FillRecipe::zeros(),
                                             FillRecipe::large(100.0f),
                                             FillRecipe::subnormal()};
    for(const auto& recipe : recipes)
    {
        SCOPED_TRACE(InputFillRecipes::kindToString(recipe.kind));
        expectPackedMatchesUnpacked<types::fp4_e2m1, PackedFp4Tensor>(recipe, 4);
        expectPackedMatchesUnpacked<types::fp6_e2m3, PackedFp6Tensor<types::fp6_e2m3>>(recipe, 6);
        expectPackedMatchesUnpacked<types::fp6_e3m2, PackedFp6Tensor<types::fp6_e3m2>>(recipe, 6);
    }
}

// A packed tensor of a type that cannot hold the kind is refused like its unpacked twin.
TEST(TestFillInputs, PackedSubByteTensorOfAnUnsupportedKindIsRefused)
{
    const std::vector<int64_t> dims = {4, 8};
    const std::vector<int64_t> strides = {8, 1};
    const auto gr = buildMatmulGraph(DataType::FP4_E2M1, dims, strides);
    InputTensorMap packed;
    packed[1] = std::make_shared<hipdnn_data_sdk::utilities::PackedFp4Tensor>(dims, strides);
    InputFillRecipes recipes;
    recipes.setNonFinite(1, FillRecipe::SpecialValue::QUIET_NAN, 0.25f);

    const auto result = fillInputs(*gr.graph, packed, {1}, recipes, hostReferences(), nullptr);

    EXPECT_FALSE(result.filled);
    EXPECT_NE(result.reason.find("fp4_e2m1"), std::string::npos) << result.reason;
}

// ── Domain fills: the device and the existing kinds ─────────────────────────────────────────

// The device kernels write float, half, bfloat16 and the fp8 formats (TestDeviceInputFill.cpp).
// A tensor of any other type must still come out of the host generator, even when it is large
// enough to be sent to the device and the filler is given; a decline that failed would put the
// kinds through a path that cannot make them (or, with no device, throw). The bytes must be the
// ones a host-only fill makes. Runs without a device: a decline never reaches HIP.
TEST(TestFillInputs, DeviceFillerLeavesATypeWithoutADeviceKernelToTheHost)
{
    const std::vector<int64_t> dims = {256, 256};
    const std::vector<int64_t> strides = {256, 1};
    ASSERT_GE(256u * 256u, DeviceInputFiller::minElements());

    const std::vector<FillRecipe> recipes
        = {FillRecipe::nonzero(-1.0f, 1.0f),
           FillRecipe::zeros(),
           FillRecipe::large(64.0f),
           FillRecipe::subnormal(),
           FillRecipe::nonFinite(FillRecipe::SpecialValue::QUIET_NAN, 0.25f)};
    for(const auto& recipe : recipes)
    {
        SCOPED_TRACE(InputFillRecipes::kindToString(recipe.kind));
        const auto gr = buildMatmulGraph(DataType::DOUBLE, dims, strides);
        const std::vector<int64_t> ownedUids = {1};
        auto hostInputs = makeTensorsFromGraph(gr, ownedUids);
        auto deviceInputs = makeTensorsFromGraph(gr, ownedUids);
        InputFillRecipes hostRecipes;
        hostRecipes.set(1, recipe).setSeed(1, 5);
        InputFillRecipes deviceRecipes;
        deviceRecipes.set(1, recipe).setSeed(1, 5);

        DeviceInputFiller device;
        EXPECT_FALSE(device.tryFill(*deviceInputs.at(1), recipe, 5));

        const auto hostResult
            = fillInputs(*gr.graph, hostInputs, ownedUids, hostRecipes, hostReferences(), nullptr);
        const auto deviceResult = fillInputs(
            *gr.graph, deviceInputs, ownedUids, deviceRecipes, hostReferences(), &device);
        ASSERT_TRUE(hostResult.filled) << hostResult.reason;
        ASSERT_TRUE(deviceResult.filled) << deviceResult.reason;
        EXPECT_EQ(deviceResult.deviceFilled, 0u);

        auto& expected = *hostInputs.at(1);
        auto& actual = *deviceInputs.at(1);
        ASSERT_EQ(expected.elementSpace(), actual.elementSpace());
        EXPECT_EQ(std::memcmp(expected.rawHostData(),
                              actual.rawHostData(),
                              expected.elementSpace() * expected.elementSize()),
                  0);
    }
}

// FREE goes through the tensor's own draw, not the typed generators: its bytes for a given seed
// are what recorded runs and the device-off reproduction rely on.
TEST(TestFillInputs, FreeFillStillMatchesTheTensorsOwnRandomFill)
{
    const auto filled = fillSingle<float>(FillRecipe::free(-2.0f, 3.0f), 9);
    ASSERT_TRUE(filled.result.filled) << filled.result.reason;

    const std::vector<int64_t> dims = {64, 64};
    const std::vector<int64_t> strides = {64, 1};
    hipdnn_data_sdk::utilities::Tensor<float> direct(dims, strides);
    direct.fillTensorWithRandomValues(-2.0f, 3.0f, 9);
    const auto* data = static_cast<const float*>(direct.rawHostData());
    const std::vector<float> expected(data, data + direct.elementCount());

    EXPECT_TRUE(sameBytes(filled.values, expected));
}

// The block-scale normalization reads the operand's range through recipeMagnitude(); each new
// kind must report the largest finite magnitude it can produce, or the scale it derives is
// off. For an x of e5m2 (every kind is supported there): zeros and subnormal are ~0, so the
// scale stays at [0.5, 2]; large(8) peaks at 8, nonzero(-4, 4) and special's range at 4 and 2.
TEST(TestFillInputs, OperandRecipeKindsFeedTheScaleNormalization)
{
    struct Case
    {
        FillRecipe x;
        FillRecipe scale;
    };
    const std::vector<Case> cases = {
        {FillRecipe::zeros(), FillRecipe::free(0.5f, 2.0f)},
        {FillRecipe::subnormal(), FillRecipe::free(0.5f, 2.0f)},
        {FillRecipe::large(8.0f), FillRecipe::free(0.0625f, 0.25f)},
        {FillRecipe::nonzero(-4.0f, 4.0f), FillRecipe::free(0.125f, 0.5f)},
        {FillRecipe::nonFinite(FillRecipe::SpecialValue::QUIET_NAN, 0.1f, -2.0f, 2.0f),
         FillRecipe::free(0.25f, 1.0f)},
    };

    for(const auto& c : cases)
    {
        SCOPED_TRACE(InputFillRecipes::kindToString(c.x.kind));
        InputFillRecipes overrides;
        overrides.set(1, c.x);
        const auto recipes = fillBlockScaleDequantizeMatmul(DataType::FP8_E5M2, overrides);
        EXPECT_EQ(recipes.fill(2), c.scale);
    }
}

// ── Padded leading stride ───────────────────────────────────────────────────
namespace
{

// A tensor whose rows are padded (the leading stride is wider than the row) has gap elements
// between the end of a row and the start of the next. They belong to no element: an input fill
// must write every element, in the order the packed tensor of the same dims gets them, and set
// every gap byte to the poison byte of the element type: a NaN for the floating types, all ones
// for the integers.

// What the allocation holds before the fill. It is neither poison nor the byte a zero fill
// writes, so a gap that still holds it was left alone.
constexpr unsigned char kJunkByte = 0xA5;

// The poison byte for element type T: 0x80, the single NaN, for the FNUZ fp8 formats; 0xFF for
// every other type this test pads.
template <typename T>
constexpr unsigned char gapPoisonByte()
{
    if constexpr(std::is_same_v<T, types::fp8_e4m3_fnuz> || std::is_same_v<T, types::fp8_e5m2_fnuz>)
    {
        return 0x80;
    }
    else
    {
        return 0xFF;
    }
}

template <typename T>
struct PaddedFill
{
    FillResult result;
    std::vector<T> elements; // row-major, as fillSingle() reports them
    std::vector<unsigned char> bytes; // the whole allocation, gaps included
    std::size_t elementSpace = 0;
};

// Fills one rows x cols input of element type T whose leading stride is `ld`, after setting every
// byte of its allocation to kJunkByte.
template <typename T>
PaddedFill<T>
    fillPadded(const FillRecipe& recipe, unsigned int seed, int64_t rows, int64_t cols, int64_t ld)
{
    const std::vector<int64_t> dims = {rows, cols};
    const std::vector<int64_t> strides = {ld, 1};
    const auto gr = buildMatmulGraph(dataTypeOf<T>(), dims, strides);
    const std::vector<int64_t> ownedUids = {1};
    InputTensorMap inputs;
    inputs[1] = std::make_shared<hipdnn_data_sdk::utilities::Tensor<T>>(dims, strides);

    PaddedFill<T> out;
    out.elementSpace = inputs.at(1)->elementSpace();
    std::memset(inputs.at(1)->rawHostData(), kJunkByte, out.elementSpace * sizeof(T));
    inputs.at(1)->markHostModified();

    InputFillRecipes recipes;
    recipes.set(1, recipe).setSeed(1, seed);
    out.result = fillInputs(*gr.graph, inputs, ownedUids, recipes, hostReferences(), nullptr);
    if(!out.result.filled)
    {
        return out;
    }

    const auto* host = static_cast<const unsigned char*>(inputs.at(1)->rawHostData());
    out.bytes.assign(host, host + out.elementSpace * sizeof(T));
    const auto* data = reinterpret_cast<const T*>(out.bytes.data());
    for(int64_t r = 0; r < rows; ++r)
    {
        for(int64_t c = 0; c < cols; ++c)
        {
            out.elements.push_back(data[r * ld + c]);
        }
    }
    return out;
}

// The bytes of `padded` that no element of a rows x cols tensor with leading stride `ld` covers.
std::vector<std::size_t>
    gapOffsets(std::size_t elementSpace, int64_t rows, int64_t cols, int64_t ld)
{
    std::vector<bool> covered(elementSpace, false);
    for(int64_t r = 0; r < rows; ++r)
    {
        for(int64_t c = 0; c < cols; ++c)
        {
            covered.at(static_cast<std::size_t>(r * ld + c)) = true;
        }
    }
    std::vector<std::size_t> gaps;
    for(std::size_t i = 0; i < elementSpace; ++i)
    {
        if(!covered[i])
        {
            gaps.push_back(i);
        }
    }
    return gaps;
}

template <typename T>
void expectPaddedFillMatchesPackedFill(const FillRecipe& recipe, int64_t pad)
{
    constexpr int64_t rows = 7;
    constexpr int64_t cols = 24;
    const int64_t ld = cols + pad;
    SCOPED_TRACE(InputFillRecipes::kindToString(recipe.kind));
    SCOPED_TRACE("pad " + std::to_string(pad));

    const auto packed = fillSingle<T>(recipe, 7, rows, cols);
    const auto padded = fillPadded<T>(recipe, 7, rows, cols, ld);
    ASSERT_TRUE(packed.result.filled) << packed.result.reason;
    ASSERT_TRUE(padded.result.filled) << padded.result.reason;

    // The allocation reaches the last element of the last row and not a gap element beyond it.
    EXPECT_EQ(padded.elementSpace, static_cast<std::size_t>((rows - 1) * ld + cols));

    // Every element holds what the packed tensor of the same dims gets from the same seed.
    EXPECT_TRUE(sameBytes(padded.elements, packed.values));

    // Every gap byte holds the poison, whatever the tensor held before the fill, and a gap
    // element of a floating type reads back as a NaN.
    const auto gaps = gapOffsets(padded.elementSpace, rows, cols, ld);
    EXPECT_EQ(gaps.size(), static_cast<std::size_t>((rows - 1) * pad));
    for(const std::size_t gap : gaps)
    {
        for(std::size_t b = 0; b < sizeof(T); ++b)
        {
            ASSERT_EQ(padded.bytes[gap * sizeof(T) + b], gapPoisonByte<T>())
                << "gap element " << gap << " byte " << b;
        }
        if constexpr(!std::is_integral_v<T>)
        {
            T element;
            std::memcpy(&element, &padded.bytes[gap * sizeof(T)], sizeof(T));
            ASSERT_TRUE(std::isnan(asDouble(element))) << "gap element " << gap;
        }
    }
}

template <typename T>
void expectEveryKindPoisonsTheGaps()
{
    const std::vector<FillRecipe> recipes = {
        FillRecipe::free(-1.0f, 1.0f),
        FillRecipe::fixed(0.5f),
        FillRecipe::zeros(),
        FillRecipe::nonzero(-1.0f, 1.0f),
        FillRecipe::large(8.0f),
        FillRecipe::subnormal(),
        FillRecipe::nonFinite(FillRecipe::SpecialValue::QUIET_NAN, 0.25f),
        FillRecipe::nonFinite(FillRecipe::SpecialValue::POS_INF, 0.25f),
    };
    // 0 packed, odd and vector-width-breaking pads, and a 16-byte multiple of a 2-byte type
    for(const int64_t pad : {0, 1, 3, 7, 8, 9})
    {
        for(const auto& recipe : recipes)
        {
            expectPaddedFillMatchesPackedFill<T>(recipe, pad);
        }
    }
}

// The kinds every element type has a host generator for.
template <typename T>
void expectBasicKindsPoisonTheGaps(const std::vector<FillRecipe>& recipes
                                   = {FillRecipe::free(-1.0f, 1.0f),
                                      FillRecipe::fixed(0.5f),
                                      FillRecipe::zeros()})
{
    SCOPED_TRACE(EnumNameDataType(dataTypeOf<T>()));
    for(const int64_t pad : {0, 1, 7})
    {
        for(const auto& recipe : recipes)
        {
            expectPaddedFillMatchesPackedFill<T>(recipe, pad);
        }
    }
}

} // namespace

// Bug caught: a fill that walks the allocation linearly instead of the logical elements (the
// packed tensor's order), which on a padded tensor would write the gap bytes and shift every
// element after the first row, or one that stops at elementCount and leaves the last rows unfilled;
// and a host fill that leaves the gap bytes as they were, which are uninitialised memory for a
// real input, so an engine that reads a gap is wrong on some runs and right on others.
TEST(TestFillInputs, HostFillOfAPaddedTensorWritesEveryElementAndPoisonsEveryGapByteForEveryKind)
{
    expectEveryKindPoisonsTheGaps<float>();
    expectEveryKindPoisonsTheGaps<hipdnn_data_sdk::types::half>();
    expectEveryKindPoisonsTheGaps<hipdnn_data_sdk::types::bfloat16>();
}

// Bug caught: a poison byte that is a finite value for a type whose only NaN is another byte
// (0xFF is -240 / -57344 in the FNUZ fp8 formats, whose NaN is 0x80), a family left unpoisoned,
// and a poison that disturbs the integer or fp8 element values. The kinds are the ones every
// element type has a host generator for.
TEST(TestFillInputs, HostFillOfAPaddedTensorPoisonsTheGapsOfEveryElementTypeFamily)
{
    expectBasicKindsPoisonTheGaps<double>();
    expectBasicKindsPoisonTheGaps<hipdnn_data_sdk::types::fp8_e4m3>();
    expectBasicKindsPoisonTheGaps<hipdnn_data_sdk::types::fp8_e5m2>();
    expectBasicKindsPoisonTheGaps<hipdnn_data_sdk::types::fp8_e4m3_fnuz>();
    expectBasicKindsPoisonTheGaps<hipdnn_data_sdk::types::fp8_e5m2_fnuz>();
    // e8m0 holds powers of two only: no zero, nothing below 2^-127.
    expectBasicKindsPoisonTheGaps<hipdnn_data_sdk::types::fp8_e8m0>(
        {FillRecipe::free(0.5f, 2.0f), FillRecipe::fixed(1.0f)});
    expectBasicKindsPoisonTheGaps<std::int8_t>();
    expectBasicKindsPoisonTheGaps<std::uint8_t>();
    expectBasicKindsPoisonTheGaps<std::int32_t>();
    expectBasicKindsPoisonTheGaps<std::int64_t>();
}

// Bug caught: poisoning a bool tensor, whose every byte pattern but 0 and 1 is an invalid bool.
TEST(TestFillInputs, HostFillOfAPaddedBoolTensorLeavesTheGapBytesAlone)
{
    constexpr int64_t rows = 5;
    constexpr int64_t cols = 6;
    constexpr int64_t ld = 9;
    const auto filled = fillPadded<bool>(FillRecipe::zeros(), 7, rows, cols, ld);
    ASSERT_TRUE(filled.result.filled) << filled.result.reason;
    const auto gaps = gapOffsets(filled.elementSpace, rows, cols, ld);
    ASSERT_EQ(gaps.size(), static_cast<std::size_t>((rows - 1) * (ld - cols)));
    for(const std::size_t gap : gaps)
    {
        ASSERT_EQ(filled.bytes[gap], kJunkByte) << "gap element " << gap;
    }
}

// Bug caught: a poison that changes what the fill writes into the logical elements, or that
// consumes a draw, which would make every padded input differ from its packed twin and break
// replays of recorded cases. Two inputs share one rng stream here, so a draw consumed by the
// padded one would shift the values of the one after it.
TEST(TestFillInputs, PoisonedPaddedInputsHoldTheValuesOfThePackedFillAndSharedStreamIsUnshifted)
{
    constexpr int64_t rows = 6;
    constexpr int64_t cols = 10;
    constexpr int64_t ld = 13;
    const std::vector<int64_t> dims = {rows, cols};

    const auto fillTwo = [&](int64_t firstLd) {
        const std::vector<int64_t> firstStrides = {firstLd, 1};
        const auto gr = buildMatmulGraph(DataType::FLOAT, dims, firstStrides);
        InputTensorMap inputs;
        inputs[1] = std::make_shared<hipdnn_data_sdk::utilities::Tensor<float>>(dims, firstStrides);
        inputs[2] = std::make_shared<hipdnn_data_sdk::utilities::Tensor<float>>(dims);
        InputFillRecipes recipes;
        recipes.set(1, FillRecipe::free(-1.0f, 1.0f));
        recipes.set(2, FillRecipe::free(-1.0f, 1.0f));
        recipes.setGlobalSeed(11);
        const std::vector<int64_t> ownedUids = {1, 2};
        const auto result
            = fillInputs(*gr.graph, inputs, ownedUids, recipes, hostReferences(), nullptr);
        EXPECT_TRUE(result.filled) << result.reason;

        const auto* firstData = static_cast<const float*>(inputs.at(1)->rawHostData());
        std::vector<float> first;
        for(int64_t r = 0; r < rows; ++r)
        {
            for(int64_t c = 0; c < cols; ++c)
            {
                first.push_back(firstData[r * firstLd + c]);
            }
        }
        const auto* second = static_cast<const float*>(inputs.at(2)->rawHostData());
        return std::make_pair(first, std::vector<float>(second, second + rows * cols));
    };

    const auto packed = fillTwo(cols);
    const auto padded = fillTwo(ld);
    EXPECT_TRUE(sameBytes(padded.first, packed.first));
    EXPECT_TRUE(sameBytes(padded.second, packed.second));
}

// Bug caught: the planted non-finite share being counted over elementSpace, which would plant
// into (or reserve) gap elements and leave fewer non-finite elements than the recipe asks for.
TEST(TestFillInputs, SpecialOnAPaddedTensorPlantsItsShareInElementsAndNotInGaps)
{
    constexpr int64_t rows = 8;
    constexpr int64_t cols = 16;
    constexpr int64_t ld = 23;
    const auto filled = fillPadded<float>(
        FillRecipe::nonFinite(FillRecipe::SpecialValue::QUIET_NAN, 0.25f), 3, rows, cols, ld);
    ASSERT_TRUE(filled.result.filled) << filled.result.reason;
    EXPECT_EQ(std::count_if(filled.elements.begin(),
                            filled.elements.end(),
                            [](float v) { return std::isnan(v); }),
              rows * cols / 4);
}

// Bug caught: the device filler's size threshold deciding on the logical element count, so a
// padded tensor whose allocation reaches the threshold stays on the host; and the device fill
// leaving an element of a padded tensor unfilled or out of range. The device fill draws over the
// whole allocation, gaps included, so a gap is in range too: an engine that wrongly reads a gap
// gets a plausible finite value, never the sentinel of a missed fill.
TEST(TestFillInputs, DeviceFillerCountsTheAllocationOfAPaddedTensorAndFillsItsElements)
{
    SKIP_IF_NO_DEVICES();
    if(!DeviceInputFiller::isSupported())
    {
        GTEST_SKIP() << "rocRAND not available. Skipping test.";
    }

    // elementCount 64 * 128 = 8192 is below minElements() (16384); the padded allocation,
    // (64 - 1) * 260 + 128 = 16508, is above it
    constexpr int64_t rows = 64;
    constexpr int64_t cols = 128;
    constexpr int64_t ld = 260;
    ASSERT_LT(static_cast<std::size_t>(rows * cols), DeviceInputFiller::minElements());
    const std::vector<int64_t> dims = {rows, cols};
    const std::vector<int64_t> strides = {ld, 1};
    hipdnn_data_sdk::utilities::Tensor<float> tensor(dims, strides);
    ASSERT_GE(tensor.elementSpace(), DeviceInputFiller::minElements());

    DeviceInputFiller device;
    ASSERT_TRUE(device.tryFill(tensor, FillRecipe::free(-1.0f, 1.0f), 5));
    device.waitForFills();

    const float* data = tensor.memory().hostData();
    for(int64_t r = 0; r < rows; ++r)
    {
        for(int64_t c = 0; c < cols; ++c)
        {
            const float v = data[r * ld + c];
            ASSERT_GE(v, -1.0f) << "row " << r << " col " << c;
            ASSERT_LE(v, 1.0f) << "row " << r << " col " << c;
        }
    }
    for(std::size_t i = 0; i < tensor.elementSpace(); ++i)
    {
        ASSERT_FALSE(std::isnan(data[i])) << "allocation element " << i;
    }
}

// ── VALUES fill ─────────────────────────────────────────────────────────────

namespace
{

// uids: x=1 (the tensor under test), y=2 (output). No nodes, so only the recipe
// decides x's contents.
GraphResult buildValuesGraph(DataType xType,
                             const std::vector<int64_t>& dims,
                             const std::vector<int64_t>& strides)
{
    GraphResult r;
    auto& b = r.builder;
    const std::vector<int64_t> outDims = {1};
    const std::vector<int64_t> outStrides = {1};

    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(CreateTensorAttributesDirect(b, 1, "x", xType, &strides, &dims));
    tensors.push_back(
        CreateTensorAttributesDirect(b, 2, "y", DataType::FLOAT, &outStrides, &outDims));

    const std::vector<flatbuffers::Offset<Node>> nodes;
    const auto graph = CreateGraphDirect(
        b, "values", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);
    b.Finish(graph);

    r.graph = GetGraph(b.GetBufferPointer());
    return r;
}

GraphResult buildValuesGraph(DataType xType)
{
    return buildValuesGraph(xType, {4, 1, 1, 1}, {1, 1, 1, 1});
}

struct ValuesFill
{
    FillResult result;
    InputTensorMap inputs;
};

ValuesFill fillX(const GraphResult& gr, const FillRecipe& recipe)
{
    const std::vector<int64_t> leafUids = {1};
    ValuesFill out{FillResult{}, makeTensorsFromGraph(gr, leafUids)};
    InputFillRecipes recipes;
    recipes.set(1, recipe);
    out.result = fillInputs(*gr.graph, out.inputs, leafUids, recipes, hostReferences(), nullptr);
    return out;
}

template <class T>
std::vector<T> logicalElements(InputTensorMap& inputs, int64_t uid)
{
    std::vector<T> elements;
    for(auto* element : *inputs.at(uid))
    {
        elements.push_back(*static_cast<T*>(element));
    }
    return elements;
}

FillRecipe ints(std::vector<int64_t> numbers, bool repeat = true)
{
    return FillRecipe::values(std::move(numbers), repeat);
}

FillRecipe doubles(std::vector<double> numbers, bool repeat = true)
{
    return FillRecipe::values(std::move(numbers), repeat);
}

void expectInvalid(const ValuesFill& fill, const std::string& reasonPart)
{
    EXPECT_FALSE(fill.result.filled);
    EXPECT_EQ(fill.result.status, FillResult::Status::INVALID) << fill.result.reason;
    EXPECT_NE(fill.result.reason.find("uid 1: "), std::string::npos) << fill.result.reason;
    EXPECT_NE(fill.result.reason.find(reasonPart), std::string::npos) << fill.result.reason;
}

// uids: x=1 (float), z=3 (gdn output). The GDN node has no input fills registered.
GraphResult buildUnsupportedOpGraph()
{
    GraphResult r;
    auto& b = r.builder;

    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(CreateTensorAttributesDirect(b, 1, "x", DataType::FLOAT, &kStrides, &kDims));
    tensors.push_back(CreateTensorAttributesDirect(b, 3, "z", DataType::FLOAT, &kStrides, &kDims));

    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(
        b, "gdn", DataType::FLOAT, NodeAttributes::GdnAttributes, flatbuffers::Offset<void>()));

    const auto graph = CreateGraphDirect(
        b, "test", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);
    b.Finish(graph);

    r.graph = GetGraph(b.GetBufferPointer());
    return r;
}

} // namespace

TEST(TestFillInputs, ValuesFillInt32RepeatsTheList)
{
    auto fill = fillX(buildValuesGraph(DataType::INT32), ints({64, 32}));

    ASSERT_TRUE(fill.result.filled) << fill.result.reason;
    EXPECT_EQ(fill.result.status, FillResult::Status::OK);
    EXPECT_EQ(logicalElements<int32_t>(fill.inputs, 1), (std::vector<int32_t>{64, 32, 64, 32}));
}

TEST(TestFillInputs, ValuesFillInt64IsExact)
{
    constexpr int64_t K_TWO_TO_53_PLUS_ONE = (int64_t{1} << 53) + 1;
    auto fill = fillX(buildValuesGraph(DataType::INT64),
                      ints({K_TWO_TO_53_PLUS_ONE,
                            -5,
                            std::numeric_limits<int64_t>::max(),
                            std::numeric_limits<int64_t>::min()},
                           false));

    ASSERT_TRUE(fill.result.filled) << fill.result.reason;
    EXPECT_EQ(logicalElements<int64_t>(fill.inputs, 1),
              (std::vector<int64_t>{K_TWO_TO_53_PLUS_ONE,
                                    -5,
                                    std::numeric_limits<int64_t>::max(),
                                    std::numeric_limits<int64_t>::min()}));
}

TEST(TestFillInputs, ValuesFillUint8Int8AndBoolean)
{
    auto uint8Fill = fillX(buildValuesGraph(DataType::UINT8), ints({0, 255}));
    ASSERT_TRUE(uint8Fill.result.filled) << uint8Fill.result.reason;
    EXPECT_EQ(logicalElements<uint8_t>(uint8Fill.inputs, 1),
              (std::vector<uint8_t>{0, 255, 0, 255}));

    auto int8Fill = fillX(buildValuesGraph(DataType::INT8), ints({-128, 127}));
    ASSERT_TRUE(int8Fill.result.filled) << int8Fill.result.reason;
    EXPECT_EQ(logicalElements<int8_t>(int8Fill.inputs, 1),
              (std::vector<int8_t>{-128, 127, -128, 127}));

    auto boolFill = fillX(buildValuesGraph(DataType::BOOLEAN), ints({1, 0, 0, 1}, false));
    ASSERT_TRUE(boolFill.result.filled) << boolFill.result.reason;
    EXPECT_EQ(logicalElements<bool>(boolFill.inputs, 1),
              (std::vector<bool>{true, false, false, true}));
}

TEST(TestFillInputs, ValuesFillFloatingPointTypes)
{
    namespace types = hipdnn_data_sdk::types;

    auto floatFill = fillX(buildValuesGraph(DataType::FLOAT), doubles({0.5, -2.25}));
    ASSERT_TRUE(floatFill.result.filled) << floatFill.result.reason;
    EXPECT_EQ(logicalElements<float>(floatFill.inputs, 1),
              (std::vector<float>{0.5f, -2.25f, 0.5f, -2.25f}));

    auto halfFill = fillX(buildValuesGraph(DataType::HALF), doubles({0.5, -2.25}));
    ASSERT_TRUE(halfFill.result.filled) << halfFill.result.reason;
    const auto halves = logicalElements<types::half>(halfFill.inputs, 1);
    ASSERT_EQ(halves.size(), 4u);
    EXPECT_EQ(static_cast<float>(halves[0]), 0.5f);
    EXPECT_EQ(static_cast<float>(halves[1]), -2.25f);

    auto bf16Fill = fillX(buildValuesGraph(DataType::BFLOAT16), ints({3, -4}));
    ASSERT_TRUE(bf16Fill.result.filled) << bf16Fill.result.reason;
    const auto bf16s = logicalElements<types::bfloat16>(bf16Fill.inputs, 1);
    ASSERT_EQ(bf16s.size(), 4u);
    EXPECT_EQ(static_cast<float>(bf16s[2]), 3.0f);
    EXPECT_EQ(static_cast<float>(bf16s[3]), -4.0f);
}

TEST(TestFillInputs, ValuesFillDoubleAndFp8)
{
    namespace types = hipdnn_data_sdk::types;
    constexpr int64_t K_TWO_TO_53 = int64_t{1} << 53;

    auto doubleInts = fillX(buildValuesGraph(DataType::DOUBLE), ints({K_TWO_TO_53, -3}));
    ASSERT_TRUE(doubleInts.result.filled) << doubleInts.result.reason;
    EXPECT_EQ(logicalElements<double>(doubleInts.inputs, 1),
              (std::vector<double>{9007199254740992.0, -3.0, 9007199254740992.0, -3.0}));

    auto doubleFractions = fillX(buildValuesGraph(DataType::DOUBLE), doubles({0.1}));
    ASSERT_TRUE(doubleFractions.result.filled) << doubleFractions.result.reason;
    EXPECT_EQ(logicalElements<double>(doubleFractions.inputs, 1), std::vector<double>(4, 0.1));

    auto fp8Fill = fillX(buildValuesGraph(DataType::FP8_E4M3), doubles({0.5, -2.0}));
    ASSERT_TRUE(fp8Fill.result.filled) << fp8Fill.result.reason;
    const auto fp8s = logicalElements<types::fp8_e4m3>(fp8Fill.inputs, 1);
    ASSERT_EQ(fp8s.size(), 4u);
    EXPECT_EQ(static_cast<float>(fp8s[0]), 0.5f);
    EXPECT_EQ(static_cast<float>(fp8s[1]), -2.0f);
    EXPECT_EQ(static_cast<float>(fp8s[2]), 0.5f);
}

// With repeat true, a list longer than the tensor would leave values unused.
TEST(TestFillInputs, ValuesFillRejectsAListLongerThanTheTensor)
{
    expectInvalid(fillX(buildValuesGraph(DataType::INT32), ints({1, 2, 3, 4, 5})),
                  "5 values for 4 elements");

    const auto exact = fillX(buildValuesGraph(DataType::INT32), ints({1, 2, 3, 4}));
    ASSERT_TRUE(exact.result.filled) << exact.result.reason;
}

// The block-scale default for the scale normalizes against the largest magnitude in
// the operand's VALUES list: 12 gives e = 3, so the scale range is [0.5, 2] * 2^-3.
TEST(TestFillInputs, ValuesOperandRenormalizesBlockScale)
{
    InputFillRecipes overrides;
    overrides.set(1, ints({-12, 3}));

    const auto recipes = fillBlockScaleDequantizeMatmul(DataType::FP8_E4M3, overrides);

    EXPECT_EQ(recipes.fill(2), FillRecipe::free(0.0625f, 0.25f));
}

TEST(TestFillInputs, ValuesFillWithoutRepeatNeedsOneValuePerElement)
{
    const auto graph = buildValuesGraph(DataType::FLOAT, kDims, kStrides);

    auto exact = fillX(graph, doubles({0, 1, 2, 3, 4, 5}, false));
    ASSERT_TRUE(exact.result.filled) << exact.result.reason;
    EXPECT_EQ(logicalElements<float>(exact.inputs, 1), (std::vector<float>{0, 1, 2, 3, 4, 5}));

    expectInvalid(fillX(graph, doubles({0, 1, 2, 3, 4}, false)), "5 values for 6 elements");
    expectInvalid(fillX(graph, doubles({0, 1, 2, 3, 4, 5, 6}, false)), "7 values for 6 elements");
}

// Element i of the list goes to logical element i, whatever the strides, so a
// column-major x gets the same logical contents as a row-major one.
TEST(TestFillInputs, ValuesFillFollowsLogicalOrderOnPermutedStrides)
{
    const std::vector<int64_t> columnMajor = {1, 2};
    auto fill = fillX(buildValuesGraph(DataType::INT32, kDims, columnMajor),
                      ints({0, 1, 2, 3, 4, 5}, false));
    ASSERT_TRUE(fill.result.filled) << fill.result.reason;

    const auto& x = typedTensor<int32_t>(fill.inputs, 1);
    for(int64_t row = 0; row < kDims[0]; ++row)
    {
        for(int64_t col = 0; col < kDims[1]; ++col)
        {
            EXPECT_EQ(x.getHostValue(row, col), (row * kDims[1]) + col)
                << "at (" << row << ", " << col << ")";
        }
    }
}

TEST(TestFillInputs, ValuesFillRejectsWhatTheTensorCannotHold)
{
    expectInvalid(fillX(buildValuesGraph(DataType::INT8), ints({128})), "out of range");
    expectInvalid(fillX(buildValuesGraph(DataType::UINT8), ints({-1})), "out of range");
    expectInvalid(fillX(buildValuesGraph(DataType::INT32), ints({int64_t{1} << 31})),
                  "out of range");
    expectInvalid(fillX(buildValuesGraph(DataType::BOOLEAN), ints({2})), "out of range");
    expectInvalid(fillX(buildValuesGraph(DataType::INT32), doubles({2.5})), "non-integer");
}

// A list that holds any non-integer number is stored as doubles, so even its integers
// are refused by an integer tensor.
TEST(TestFillInputs, ValuesFillRejectsAMixedListOnAnIntegerTensor)
{
    const auto spec
        = parseInputFillSpec(nlohmann::json::parse(R"({"kind": "values", "values": [1, 2.5]})"));
    ASSERT_TRUE(spec.recipe.has_value());

    expectInvalid(fillX(buildValuesGraph(DataType::INT32), *spec.recipe), "non-integer");
    expectInvalid(fillX(buildValuesGraph(DataType::INT32), doubles({1.0, 2.0})), "non-integer");
}

TEST(TestFillInputs, ValuesFillRejectsSubByteTypes)
{
    for(const auto dataType :
        {DataType::FP4_E2M1, DataType::FP6_E2M3, DataType::FP6_E3M2, DataType::INT4})
    {
        expectInvalid(fillX(buildValuesGraph(dataType), ints({1})), EnumNameDataType(dataType));
    }
}

TEST(TestFillInputs, InvalidAndUnsupportedFillsStayDistinct)
{
    const auto invalid = fillX(buildValuesGraph(DataType::INT8), ints({1000}));
    EXPECT_EQ(invalid.result.status, FillResult::Status::INVALID);

    const auto gr = buildUnsupportedOpGraph();
    const auto unsupported = runFill(gr, {3});
    EXPECT_FALSE(unsupported.filled);
    EXPECT_EQ(unsupported.status, FillResult::Status::UNSUPPORTED) << unsupported.reason;
    EXPECT_NE(unsupported.reason.find("no input fill registered"), std::string::npos)
        << unsupported.reason;
}

// Every tensor draws its seed in uid order whatever its recipe, so a VALUES tensor
// leaves the random contents of every other tensor unchanged.
TEST(TestFillInputs, ValuesFillLeavesOtherTensorsRandomContentsUnchanged)
{
    const auto gr = buildConvBiasGraph();
    const auto leafUids = gr.leafInputUids({5});
    ASSERT_EQ(leafUids.size(), 3u);

    auto plainInputs = makeTensors(leafUids);
    InputFillRecipes plainRecipes;
    ASSERT_TRUE(
        fillInputs(*gr.graph, plainInputs, leafUids, plainRecipes, hostReferences(), nullptr)
            .filled);

    auto valuesInputs = makeTensors(leafUids);
    InputFillRecipes valuesRecipes;
    valuesRecipes.set(2, doubles({7.0}));
    const auto result
        = fillInputs(*gr.graph, valuesInputs, leafUids, valuesRecipes, hostReferences(), nullptr);
    ASSERT_TRUE(result.filled) << result.reason;

    EXPECT_EQ(logicalElements<float>(valuesInputs, 2),
              std::vector<float>(static_cast<std::size_t>(kDims[0] * kDims[1]), 7.0f));
    for(const int64_t uid : {1, 4})
    {
        auto& expected = *plainInputs.at(uid);
        auto& actual = *valuesInputs.at(uid);
        EXPECT_EQ(std::memcmp(expected.rawHostData(),
                              actual.rawHostData(),
                              expected.elementSpace() * expected.elementSize()),
                  0)
            << "uid " << uid;
    }
}

// ── Aliases ─────────────────────────────────────────────────────────────────

namespace
{

// One SDPA backward node: q=1, k=2, v=3, o=4, do=5, stats=6 in; dq=7, dk=8, dv=9 out.
nlohmann::json sdpaBackwardGraphJson()
{
    const auto tensor = [](int64_t uid, bool stats) {
        return nlohmann::json{
            {"name", ""},
            {"uid", uid},
            {"dims", stats ? std::vector<int64_t>{1, 1, 2, 1} : std::vector<int64_t>{1, 1, 2, 4}},
            {"strides",
             stats ? std::vector<int64_t>{2, 2, 1, 1} : std::vector<int64_t>{8, 8, 4, 1}},
            {"data_type", "float"},
            {"virtual", false}};
    };
    auto tensors = nlohmann::json::array();
    for(int64_t uid = 1; uid <= 9; ++uid)
    {
        tensors.push_back(tensor(uid, uid == 6));
    }
    auto graph = nlohmann::json::parse(R"({
        "name": "sdpa_backward", "compute_data_type": "float", "io_data_type": "float",
        "intermediate_data_type": "float",
        "nodes": [{
            "name": "sdpa_backward", "type": "SdpaBackwardAttributes",
            "compute_data_type": "float",
            "inputs": {
                "q_tensor_uid": 1, "k_tensor_uid": 2, "v_tensor_uid": 3, "o_tensor_uid": 4,
                "do_tensor_uid": 5, "stats_tensor_uid": 6, "scale_tensor_uid": null,
                "attn_mask_tensor_uid": null, "seq_len_q_tensor_uid": null,
                "seq_len_kv_tensor_uid": null, "seed_tensor_uid": null,
                "offset_tensor_uid": null, "dropout_mask_tensor_uid": null,
                "dropout_scale_tensor_uid": null, "dropout_scale_inv_tensor_uid": null},
            "outputs": {
                "dq_tensor_uid": 7, "dk_tensor_uid": 8, "dv_tensor_uid": 9,
                "dbias_tensor_uid": null},
            "parameters": {
                "alibi_mask": false, "padding_mask": false, "causal_mask": false,
                "causal_mask_bottom_right": false, "dropout_probability": null,
                "attn_scale_value": null, "left_bound": null, "right_bound": null,
                "diagonal_alignment": "TOP_LEFT"}}]
    })");
    graph["tensors"] = std::move(tensors);
    return graph;
}

bool sameHostBytes(hipdnn_data_sdk::utilities::ITensor& a, hipdnn_data_sdk::utilities::ITensor& b)
{
    return a.elementSpace() == b.elementSpace() && a.elementSize() == b.elementSize()
           && std::memcmp(a.rawHostData(), b.rawHostData(), a.elementSpace() * a.elementSize())
                  == 0;
}

// w (uid 2) of buildConvBiasGraph() as a view of x (uid 1).
const std::vector<TensorAlias> kWViewOfX = {{2, 1, 0}};

} // namespace

TEST(TestFillInputs, AliasViewIsNotFilledAndNeedsNoTensor)
{
    const auto gr = buildConvBiasGraph();
    const auto leafUids = gr.leafInputUids({5});
    auto inputs = makeTensors({1, 4});
    InputFillRecipes recipes;

    const auto result
        = fillInputs(*gr.graph, inputs, leafUids, recipes, hostReferences(), nullptr, kWViewOfX);
    ASSERT_TRUE(result.filled) << result.reason;
    EXPECT_EQ(inputs.count(2), 0u);
    EXPECT_EQ(inputs.size(), 2u);
}

// The view keeps its place in the seed sequence, so the owner and every other input
// hold what they hold without the alias.
TEST(TestFillInputs, AliasLeavesEveryOtherTensorsContentsUnchanged)
{
    const auto gr = buildConvBiasGraph();
    const auto leafUids = gr.leafInputUids({5});
    ASSERT_EQ(leafUids.size(), 3u);

    auto plainInputs = makeTensors(leafUids);
    InputFillRecipes plainRecipes;
    ASSERT_TRUE(
        fillInputs(*gr.graph, plainInputs, leafUids, plainRecipes, hostReferences(), nullptr)
            .filled);

    auto aliasedInputs = makeTensors({1, 4});
    InputFillRecipes aliasedRecipes;
    const auto result = fillInputs(
        *gr.graph, aliasedInputs, leafUids, aliasedRecipes, hostReferences(), nullptr, kWViewOfX);
    ASSERT_TRUE(result.filled) << result.reason;

    for(const int64_t uid : {1, 4})
    {
        EXPECT_TRUE(sameHostBytes(*plainInputs.at(uid), *aliasedInputs.at(uid))) << "uid " << uid;
    }
}

// Two views of one owner: the owner is filled once, as without the aliases, whatever the
// order of the alias entries.
TEST(TestFillInputs, AliasOwnerWithTwoViewsIsFilledOnce)
{
    const auto gr = buildConvBiasGraph();
    const auto leafUids = gr.leafInputUids({5});

    auto plainInputs = makeTensors(leafUids);
    InputFillRecipes plainRecipes;
    ASSERT_TRUE(
        fillInputs(*gr.graph, plainInputs, leafUids, plainRecipes, hostReferences(), nullptr)
            .filled);

    for(const auto& aliases : {std::vector<TensorAlias>{{2, 1, 0}, {4, 1, 0}},
                               std::vector<TensorAlias>{{4, 1, 0}, {2, 1, 0}}})
    {
        SCOPED_TRACE("first view " + std::to_string(aliases.front().uid));
        auto inputs = makeTensors({1});
        InputFillRecipes recipes;
        const auto result
            = fillInputs(*gr.graph, inputs, leafUids, recipes, hostReferences(), nullptr, aliases);
        ASSERT_TRUE(result.filled) << result.reason;
        EXPECT_EQ(inputs.size(), 1u);
        EXPECT_TRUE(sameHostBytes(*plainInputs.at(1), *inputs.at(1)));
    }
}

// A seed-only metadata entry for a view sets no recipe, so the fill stays valid, and the
// view's seed changes no other tensor.
TEST(TestFillInputs, AliasViewWithASeedOnlyEntryChangesNothing)
{
    const auto gr = buildConvBiasGraph();
    const auto leafUids = gr.leafInputUids({5});

    auto expectedInputs = makeTensors({1, 4});
    InputFillRecipes expectedRecipes;
    ASSERT_TRUE(fillInputs(*gr.graph,
                           expectedInputs,
                           leafUids,
                           expectedRecipes,
                           hostReferences(),
                           nullptr,
                           kWViewOfX)
                    .filled);

    auto inputs = makeTensors({1, 4});
    InputFillRecipes recipes;
    recipes.loadFromJson({{2, nlohmann::json{{"seed", 7u}}}});
    const auto result
        = fillInputs(*gr.graph, inputs, leafUids, recipes, hostReferences(), nullptr, kWViewOfX);
    ASSERT_TRUE(result.filled) << result.reason;
    for(const int64_t uid : {1, 4})
    {
        EXPECT_TRUE(sameHostBytes(*expectedInputs.at(uid), *inputs.at(uid))) << "uid " << uid;
    }
}

// Strides {4, 1} on dims {2, 3} leave element 3 of the allocation outside the tensor.
TEST(TestFillInputs, AliasOwnerGapsHoldZeros)
{
    const auto gr = buildConvBiasGraph();
    const auto leafUids = gr.leafInputUids({5});
    const std::vector<int64_t> gapStrides = {4, 1};

    InputTensorMap inputs = makeTensors({4});
    inputs[1] = std::make_shared<hipdnn_data_sdk::utilities::Tensor<float>>(kDims, gapStrides);
    auto& owner = *inputs.at(1);
    ASSERT_EQ(owner.elementSpace(), 7u);
    std::memset(owner.rawHostData(), 0xFF, owner.elementSpace() * owner.elementSize());

    InputFillRecipes recipes;
    const auto result
        = fillInputs(*gr.graph, inputs, leafUids, recipes, hostReferences(), nullptr, kWViewOfX);
    ASSERT_TRUE(result.filled) << result.reason;

    const auto* data = static_cast<const float*>(owner.rawHostData());
    EXPECT_EQ(data[3], 0.0f);
    for(const std::size_t i : {0u, 1u, 2u, 4u, 5u, 6u})
    {
        EXPECT_GE(data[i], -1.0f) << "element " << i;
        EXPECT_LE(data[i], 1.0f) << "element " << i;
    }
}

// x is large enough for the device fill, and is an owner, so it is filled on the host;
// w is not an owner and still goes to the device.
TEST(TestFillInputsDevice, AliasOwnerIsFilledOnTheHostWithADeviceFiller)
{
    SKIP_IF_NO_DEVICES();
    if(!DeviceInputFiller::isSupported())
    {
        GTEST_SKIP() << "rocRAND not available. Skipping test.";
    }

    const auto graph = buildMixedSizeConvBiasGraph();
    const std::vector<int64_t> leafUids = {1, 2, 4};
    const std::vector<TensorAlias> biasViewOfX = {{4, 1, 0}};

    auto hostInputs = makeTensorsFromGraph(graph, {1, 2});
    InputFillRecipes hostRecipes;
    ASSERT_TRUE(
        fillInputs(
            *graph.graph, hostInputs, leafUids, hostRecipes, hostReferences(), nullptr, biasViewOfX)
            .filled);

    auto deviceInputs = makeTensorsFromGraph(graph, {1, 2});
    InputFillRecipes deviceRecipes;
    DeviceInputFiller device;
    const auto result = fillInputs(*graph.graph,
                                   deviceInputs,
                                   leafUids,
                                   deviceRecipes,
                                   hostReferences(),
                                   &device,
                                   biasViewOfX);
    ASSERT_TRUE(result.filled) << result.reason;
    EXPECT_EQ(result.deviceFilled, 1u);

    const auto& x = typedTensor<float>(deviceInputs, 1);
    EXPECT_NE(x.memory().location(), hipdnn_data_sdk::utilities::MemoryLocation::DEVICE);
    EXPECT_TRUE(sameHostBytes(*hostInputs.at(1), *deviceInputs.at(1)));
}

TEST(TestFillInputs, AliasViewWithASetRecipeIsInvalid)
{
    const auto gr = buildConvBiasGraph();
    const auto leafUids = gr.leafInputUids({5});
    auto inputs = makeTensors({1, 4});
    InputFillRecipes recipes;
    recipes.set(2, FillRecipe::fixed(1.0f));

    const auto result
        = fillInputs(*gr.graph, inputs, leafUids, recipes, hostReferences(), nullptr, kWViewOfX);
    EXPECT_FALSE(result.filled);
    EXPECT_EQ(result.status, FillResult::Status::INVALID);
    EXPECT_NE(result.reason.find("uid 2"), std::string::npos) << result.reason;
}

TEST(TestFillInputs, AliasOwnerWithoutATensorThrows)
{
    const auto gr = buildConvBiasGraph();
    const auto leafUids = gr.leafInputUids({5});
    auto inputs = makeTensors({1, 4});
    InputFillRecipes recipes;
    const std::vector<TensorAlias> ownerIsAnOutput = {{2, 5, 0}};

    EXPECT_THROW(
        fillInputs(
            *gr.graph, inputs, leafUids, recipes, hostReferences(), nullptr, ownerIsAnOutput),
        std::invalid_argument);
}

TEST(TestFillInputs, FillDerivesInputsOnlyForAGraphWhoseFillReplacesInputs)
{
    flatbuffers::DetachedBuffer buffer;
    ASSERT_TRUE(bundle::detail::buildGraphBuffer(sdpaBackwardGraphJson(), buffer));
    const auto& sdpaBackward = *GetGraph(buffer.data());
    EXPECT_TRUE(fillDerivesInputs(sdpaBackward));

    const auto convBias = buildConvBiasGraph();
    EXPECT_FALSE(fillDerivesInputs(*convBias.graph));

    InputTensorMap inputs;
    InputFillRecipes recipes;
    EXPECT_THROW(
        fillInputs(
            sdpaBackward, inputs, {1, 2, 3}, recipes, hostReferences(), nullptr, {{3, 2, 0}}),
        std::invalid_argument);
}

// ── Absent tensors ──────────────────────────────────────────────────────────

namespace
{

namespace fx = hipdnn_integration_tests::bundle::fixtures;
namespace sdpa_utils = hipdnn_integration_tests::test_utils;

// The loaded case `caseId` under `root`; nullopt, with a test failure, when it does not load.
std::optional<bundle::IntegrationTestBundle> loadSweepCase(const std::filesystem::path& root,
                                                           const std::string& caseId,
                                                           bundle::SweepManifestCache& sweeps)
{
    for(const auto& discovered : bundle::discoverBundles(root))
    {
        if(discovered.testName != caseId)
        {
            continue;
        }
        auto result = bundle::loadIntegrationTestBundle(discovered, sweeps);
        if(auto* loaded = std::get_if<bundle::IntegrationTestBundle>(&result))
        {
            return std::move(*loaded);
        }
        ADD_FAILURE() << caseId << " did not load";
        return std::nullopt;
    }
    ADD_FAILURE() << "no case " << caseId << " under " << root;
    return std::nullopt;
}

// Fills the inputs of `loaded` as the harness does on the host: every tensor that is not
// virtual and not an output, with the metadata `seed` and the recipes and seeds of the
// metadata `inputs`.
InputTensorMap fillLoadedInputs(const bundle::IntegrationTestBundle& loaded)
{
    const auto wrapper = loaded.graphWrapper();
    const std::set<int64_t> outputUids(loaded.outputTensorUids.begin(),
                                       loaded.outputTensorUids.end());
    InputTensorMap inputs;
    std::vector<int64_t> leafUids;
    for(const auto& [uid, attributes] : wrapper.getTensorMap())
    {
        if(attributes->virtual_() || outputUids.count(uid) != 0)
        {
            continue;
        }
        leafUids.push_back(uid);
        inputs.emplace(uid, hipdnn_test_sdk::detail::createTensorFromAttribute(*attributes));
    }
    InputFillRecipes recipes;
    if(loaded.metadata.seed.has_value())
    {
        recipes.setGlobalSeed(static_cast<unsigned int>(*loaded.metadata.seed));
    }
    if(loaded.metadata.inputs.has_value())
    {
        recipes.loadFromJson(*loaded.metadata.inputs);
    }
    const auto result
        = fillInputs(wrapper.getGraph(), inputs, leafUids, recipes, hostReferences(), nullptr);
    EXPECT_TRUE(result.filled) << result.reason;
    return inputs;
}

} // namespace

// With a seed for each input, removing the sink (the lowest uid) leaves the contents of
// Q, K and V unchanged. Without the seeds, the stream moves and Q changes.
TEST(TestFillInputs, AbsentTensorLeavesTheOtherSeededInputsUnchanged)
{
    const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("fill_absent_tensors");
    const auto graph = sdpa_utils::optionalSdpaFwdGraphJson(/*withStats=*/true, /*withSink=*/true);
    const std::vector<int64_t> sinkAbsent = {sdpa_utils::K_OPTIONAL_SDPA_SINK_UID};
    const nlohmann::json seeds
        = {{"1", {{"seed", 11}}}, {"2", {{"seed", 12}}}, {"3", {{"seed", 13}}}};

    auto seededAll = fx::optionalTensorSweepCase("seeded_all", graph);
    seededAll["metadata"]["inputs"] = seeds;
    seededAll["metadata"]["inputs"]["0"] = nlohmann::json{{"seed", 10}};
    auto seededSinkAbsent = fx::optionalTensorSweepCase("seeded_sink_absent", graph, sinkAbsent);
    seededSinkAbsent["metadata"]["inputs"] = seeds;
    fx::writeTemplateSweep(
        scratch.path() / "quick" / "SdpaFwd" / "Optional",
        fx::templateOfGraph(graph),
        nlohmann::json::array(
            {seededAll,
             seededSinkAbsent,
             fx::optionalTensorSweepCase("unseeded_all", graph),
             fx::optionalTensorSweepCase("unseeded_sink_absent", graph, sinkAbsent)}));

    bundle::SweepManifestCache sweeps;
    const auto all = loadSweepCase(scratch.path(), "seeded_all", sweeps);
    const auto absent = loadSweepCase(scratch.path(), "seeded_sink_absent", sweeps);
    const auto unseededAll = loadSweepCase(scratch.path(), "unseeded_all", sweeps);
    const auto unseededAbsent = loadSweepCase(scratch.path(), "unseeded_sink_absent", sweeps);
    ASSERT_TRUE(all.has_value() && absent.has_value() && unseededAll.has_value()
                && unseededAbsent.has_value());

    const auto allInputs = fillLoadedInputs(*all);
    const auto absentInputs = fillLoadedInputs(*absent);
    ASSERT_EQ(allInputs.count(sdpa_utils::K_OPTIONAL_SDPA_SINK_UID), 1u);
    EXPECT_EQ(absentInputs.count(sdpa_utils::K_OPTIONAL_SDPA_SINK_UID), 0u);
    for(const int64_t uid : {sdpa_utils::K_OPTIONAL_SDPA_Q_UID,
                             sdpa_utils::K_OPTIONAL_SDPA_K_UID,
                             sdpa_utils::K_OPTIONAL_SDPA_V_UID})
    {
        ASSERT_EQ(absentInputs.count(uid), 1u) << "uid " << uid;
        EXPECT_TRUE(sameHostBytes(*allInputs.at(uid), *absentInputs.at(uid))) << "uid " << uid;
    }

    EXPECT_EQ(fx::hostVariantPackUids(*absent),
              (std::set<int64_t>{sdpa_utils::K_OPTIONAL_SDPA_Q_UID,
                                 sdpa_utils::K_OPTIONAL_SDPA_K_UID,
                                 sdpa_utils::K_OPTIONAL_SDPA_V_UID,
                                 sdpa_utils::K_OPTIONAL_SDPA_O_UID,
                                 sdpa_utils::K_OPTIONAL_SDPA_STATS_UID}));

    const auto unseededAllInputs = fillLoadedInputs(*unseededAll);
    const auto unseededAbsentInputs = fillLoadedInputs(*unseededAbsent);
    EXPECT_FALSE(sameHostBytes(*unseededAllInputs.at(sdpa_utils::K_OPTIONAL_SDPA_Q_UID),
                               *unseededAbsentInputs.at(sdpa_utils::K_OPTIONAL_SDPA_Q_UID)));
}

// ── Resample backward: the max-pooling index is the forward's argmax ─────────
// uids: dy=1, index=2, dx=3. The scratch x the derivation pools is filled
// uniformly in [-1, 1] from the index's seed, so with the seed pinned the test
// rebuilds the same x and checks each index against an argmax computed here.

namespace
{

constexpr unsigned int kResampleIndexSeed = 1234;

struct ResampleBwdOptions
{
    std::vector<int64_t> dxDims = {1, 2, 5, 6};
    std::vector<int64_t> dyDims = {1, 2, 3, 3};
    std::vector<int64_t> prePadding = {1, 1};
    std::vector<int64_t> postPadding = {1, 1};
    std::vector<int64_t> stride = {2, 2};
    std::vector<int64_t> window = {3, 3};
    ResampleMode mode = ResampleMode::MAXPOOL;
    PaddingMode paddingMode = PaddingMode::ZERO_PAD;
    DataType indexType = DataType::INT32;
    // Bundles may lay dy, index and dx out NHWC/NDHWC rather than packed in dims
    // order. Keep in sync between buildResampleBwdGraph() and
    // expectIndexIsForwardArgmax(), which must build its own scratch x with the
    // same strides the derivation builds dx's scratch x with.
    bool nhwcStrides = false;
};

// Packed-in-dims-order strides when nhwcStrides is false, matching every test
// below until this field is set; channel-last strides (NHWC for 4D, NDHWC for 5D)
// when it is true.
std::vector<int64_t> resampleBwdStrides(const std::vector<int64_t>& dims, bool nhwcStrides)
{
    using hipdnn_data_sdk::utilities::generateStrides;
    using hipdnn_data_sdk::utilities::TensorLayout;

    if(!nhwcStrides)
    {
        return generateStrides(dims);
    }
    return generateStrides(
        dims, dims.size() == 5 ? TensorLayout::NDHWC.strideOrder : TensorLayout::NHWC.strideOrder);
}

GraphResult buildResampleBwdGraph(const ResampleBwdOptions& opts)
{
    GraphResult r;
    auto& b = r.builder;

    const auto dyStrides = resampleBwdStrides(opts.dyDims, opts.nhwcStrides);
    const auto dxStrides = resampleBwdStrides(opts.dxDims, opts.nhwcStrides);

    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(
        CreateTensorAttributesDirect(b, 1, "dy", DataType::FLOAT, &dyStrides, &opts.dyDims));
    tensors.push_back(
        CreateTensorAttributesDirect(b, 2, "index", opts.indexType, &dyStrides, &opts.dyDims));
    tensors.push_back(
        CreateTensorAttributesDirect(b, 3, "dx", DataType::FLOAT, &dxStrides, &opts.dxDims));

    const auto bwd = CreateResampleBwdAttributesDirect(b,
                                                       1,
                                                       3,
                                                       2,
                                                       &opts.prePadding,
                                                       &opts.postPadding,
                                                       &opts.stride,
                                                       &opts.window,
                                                       opts.mode,
                                                       opts.paddingMode);

    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(
        b, "resample_bwd", DataType::FLOAT, NodeAttributes::ResampleBwdAttributes, bwd.Union()));

    const auto graph = CreateGraphDirect(
        b, "test", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);
    b.Finish(graph);

    r.graph = GetGraph(b.GetBufferPointer());
    return r;
}

// The index is filled with a fixed 7, which a forward over these shapes never
// writes everywhere, so a derived index is told apart from a filled one.
FillResult fillResampleBwd(const GraphResult& gr,
                           InputTensorMap& inputs,
                           const std::vector<int64_t>& ownedUids)
{
    InputFillRecipes recipes;
    recipes.setGlobalSeed(42);
    recipes.setSeed(2, kResampleIndexSeed);
    recipes.set(2, FillRecipe::fixed(7.0f));
    return fillInputs(*gr.graph, inputs, ownedUids, recipes, hostReferences(), nullptr);
}

InputTensorMap fillResampleBwdInputs(const GraphResult& gr)
{
    const auto leafUids = gr.leafInputUids({3});
    auto inputs = makeTensorsFromGraph(gr, leafUids);
    const auto result = fillResampleBwd(gr, inputs, leafUids);
    EXPECT_TRUE(result.filled) << result.reason;
    return inputs;
}

// Checks every index against the argmax of the x the derivation pooled: the first
// maximum in window order, -1 when it is a zero-padding element, and with
// NEG_INF_PAD only in-bounds elements competing.
void expectIndexIsForwardArgmax(InputTensorMap& inputs, const ResampleBwdOptions& opts)
{
    hipdnn_data_sdk::utilities::Tensor<float> x(opts.dxDims,
                                                resampleBwdStrides(opts.dxDims, opts.nhwcStrides));
    x.fillWithRandomValues(-1.0f, 1.0f, kResampleIndexSeed);
    auto& index = typedTensor<int32_t>(inputs, 2);

    const std::size_t spatialRank = opts.dxDims.size() - 2;
    int64_t spatialSize = 1;
    for(std::size_t i = 2; i < opts.dxDims.size(); ++i)
    {
        spatialSize *= opts.dxDims[i];
    }

    std::size_t checked = 0;
    std::size_t padded = 0;
    hipdnn_data_sdk::utilities::iterateAlongDimensions(
        opts.dyDims, [&](const std::vector<int64_t>& dyIndices) {
            bool selected = false;
            float best = 0.0f;
            int32_t bestIndex = -1;
            hipdnn_data_sdk::utilities::iterateAlongDimensions(
                opts.window, [&](const std::vector<int64_t>& windowIndices) {
                    std::vector<int64_t> xIndices = {dyIndices[0], dyIndices[1]};
                    bool inBounds = true;
                    int64_t flat = 0;
                    for(std::size_t i = 0; i < spatialRank; ++i)
                    {
                        const int64_t at = (dyIndices[i + 2] * opts.stride[i]) + windowIndices[i]
                                           - opts.prePadding[i];
                        inBounds = inBounds && at >= 0 && at < opts.dxDims[i + 2];
                        xIndices.push_back(at);
                        flat = (flat * opts.dxDims[i + 2]) + at;
                    }
                    if(!inBounds && opts.paddingMode == PaddingMode::NEG_INF_PAD)
                    {
                        return;
                    }
                    const float value = inBounds ? x.getHostValue(xIndices) : 0.0f;
                    if(!selected || value > best)
                    {
                        selected = true;
                        best = value;
                        bestIndex = inBounds ? static_cast<int32_t>(flat) : -1;
                    }
                });

            const int32_t actual = index.getHostValue(dyIndices);
            EXPECT_EQ(actual, bestIndex);
            EXPECT_GE(actual, -1);
            EXPECT_LT(actual, spatialSize);
            padded += actual == -1 ? 1 : 0;
            ++checked;
        });

    int64_t dyElements = 1;
    for(const int64_t d : opts.dyDims)
    {
        dyElements *= d;
    }
    EXPECT_EQ(checked, static_cast<std::size_t>(dyElements));
    if(opts.paddingMode == PaddingMode::NEG_INF_PAD)
    {
        EXPECT_EQ(padded, 0u);
    }
}

void expectIndexAllEqual(InputTensorMap& inputs, int32_t value)
{
    auto& index = typedTensor<int32_t>(inputs, 2);
    const std::vector<int64_t> dims = index.dims();
    hipdnn_data_sdk::utilities::iterateAlongDimensions(
        dims, [&](const std::vector<int64_t>& at) { EXPECT_EQ(index.getHostValue(at), value); });
}

} // namespace

TEST(TestFillInputs, ResampleBwdMaxpoolIndexIsForwardArgmax2dZeroPad)
{
    const ResampleBwdOptions opts;
    const auto gr = buildResampleBwdGraph(opts);
    auto inputs = fillResampleBwdInputs(gr);
    expectIndexIsForwardArgmax(inputs, opts);
}

TEST(TestFillInputs, ResampleBwdMaxpoolIndexIsForwardArgmax2dNegInfPad)
{
    ResampleBwdOptions opts;
    opts.paddingMode = PaddingMode::NEG_INF_PAD;
    const auto gr = buildResampleBwdGraph(opts);
    auto inputs = fillResampleBwdInputs(gr);
    expectIndexIsForwardArgmax(inputs, opts);
}

TEST(TestFillInputs, ResampleBwdMaxpoolIndexIsForwardArgmax3d)
{
    ResampleBwdOptions opts;
    opts.dxDims = {1, 2, 3, 4, 4};
    opts.dyDims = {1, 2, 2, 2, 2};
    opts.prePadding = {0, 0, 0};
    opts.postPadding = {0, 0, 0};
    opts.stride = {1, 2, 2};
    opts.window = {2, 2, 2};
    const auto gr = buildResampleBwdGraph(opts);
    auto inputs = fillResampleBwdInputs(gr);
    expectIndexIsForwardArgmax(inputs, opts);
}

// Unlike the default shape above, dy(0, 0)'s window has exactly one in-bounds
// element (x(0, 0, 0, 0)), and with the pinned seed that element's fill is
// negative. Zero-padding's implicit 0 outranks it, so the derived index is -1
// there; a hard-coded NEG_INF_PAD would instead pick the lone in-bounds element
// (index 0) and fail expectIndexIsForwardArgmax's per-element check.
TEST(TestFillInputs, ResampleBwdZeroPadIndexIsMinusOneWhenPaddingOutranksSoleValidElement)
{
    ResampleBwdOptions opts;
    opts.dxDims = {1, 1, 5, 5};
    opts.dyDims = {1, 1, 3, 3};
    opts.prePadding = {1, 1};
    opts.postPadding = {1, 1};
    opts.stride = {2, 2};
    opts.window = {2, 2};
    const auto gr = buildResampleBwdGraph(opts);
    auto inputs = fillResampleBwdInputs(gr);
    expectIndexIsForwardArgmax(inputs, opts);

    const auto& index = typedTensor<int32_t>(inputs, 2);
    EXPECT_EQ(index.getHostValue(std::vector<int64_t>{0, 0, 0, 0}), -1);
}

// Same shape and seed as above, under NEG_INF_PAD: the sole in-bounds element at
// dy(0, 0) is the only candidate, so its index wins regardless of its sign. A
// hard-coded ZERO_PAD would instead yield -1 there and fail the same check.
TEST(TestFillInputs, ResampleBwdNegInfPadPicksSoleValidElementOverPadding)
{
    ResampleBwdOptions opts;
    opts.dxDims = {1, 1, 5, 5};
    opts.dyDims = {1, 1, 3, 3};
    opts.prePadding = {1, 1};
    opts.postPadding = {1, 1};
    opts.stride = {2, 2};
    opts.window = {2, 2};
    opts.paddingMode = PaddingMode::NEG_INF_PAD;
    const auto gr = buildResampleBwdGraph(opts);
    auto inputs = fillResampleBwdInputs(gr);
    expectIndexIsForwardArgmax(inputs, opts);

    const auto& index = typedTensor<int32_t>(inputs, 2);
    EXPECT_EQ(index.getHostValue(std::vector<int64_t>{0, 0, 0, 0}), 0);
}

// 15 of the 39 shipped Default bundle cases lay dy, index and dx out NHWC/NDHWC.
// The derivation's indexView must be built from the index tensor's own strides;
// a mutant that rebuilt it from dims-only (packed) strides instead would pass
// every test above, which stays packed throughout.
TEST(TestFillInputs, ResampleBwdMaxpoolIndexIsForwardArgmax2dNhwc)
{
    ResampleBwdOptions opts;
    opts.nhwcStrides = true;
    const auto gr = buildResampleBwdGraph(opts);
    auto inputs = fillResampleBwdInputs(gr);
    expectIndexIsForwardArgmax(inputs, opts);
}

TEST(TestFillInputs, ResampleBwdMaxpoolIndexIsForwardArgmax3dNdhwc)
{
    ResampleBwdOptions opts;
    opts.dxDims = {1, 2, 3, 4, 4};
    opts.dyDims = {1, 2, 2, 2, 2};
    opts.prePadding = {0, 0, 0};
    opts.postPadding = {0, 0, 0};
    opts.stride = {1, 2, 2};
    opts.window = {2, 2, 2};
    opts.nhwcStrides = true;
    const auto gr = buildResampleBwdGraph(opts);
    auto inputs = fillResampleBwdInputs(gr);
    expectIndexIsForwardArgmax(inputs, opts);
}

// The device and reference bundles are filled separately; both must hold the
// same indices.
TEST(TestFillInputs, ResampleBwdIndexIsDeterministicAcrossFills)
{
    const ResampleBwdOptions opts;
    const auto gr = buildResampleBwdGraph(opts);
    const auto leafUids = gr.leafInputUids({3});

    const auto fillOnce = [&]() {
        auto inputs = makeTensorsFromGraph(gr, leafUids);
        InputFillRecipes recipes;
        recipes.setGlobalSeed(42);
        EXPECT_TRUE(
            fillInputs(*gr.graph, inputs, leafUids, recipes, hostReferences(), nullptr).filled);
        return inputs;
    };
    auto first = fillOnce();
    auto second = fillOnce();

    auto& a = typedTensor<int32_t>(first, 2);
    auto& b = typedTensor<int32_t>(second, 2);
    const std::vector<int64_t> dims = a.dims();
    hipdnn_data_sdk::utilities::iterateAlongDimensions(dims, [&](const std::vector<int64_t>& at) {
        EXPECT_EQ(a.getHostValue(at), b.getHostValue(at));
    });
}

TEST(TestFillInputs, ResampleBwdAvgpoolLeavesIndexFilled)
{
    ResampleBwdOptions opts;
    opts.mode = ResampleMode::AVGPOOL_INCLUDE_PADDING;
    const auto gr = buildResampleBwdGraph(opts);
    auto inputs = fillResampleBwdInputs(gr);
    expectIndexAllEqual(inputs, 7);
}

// In a fused forward-backward graph the forward node computes the index.
TEST(TestFillInputs, ResampleBwdComputedIndexIsNotDerived)
{
    const ResampleBwdOptions opts;
    const auto gr = buildResampleBwdGraph(opts);
    const std::vector<int64_t> owned = {1};
    auto inputs = makeTensorsFromGraph(gr, owned);
    const auto result = fillResampleBwd(gr, inputs, owned);
    EXPECT_TRUE(result.filled) << result.reason;
    EXPECT_EQ(inputs.count(2), 0u);
}

TEST(TestFillInputs, ResampleBwdNonInt32IndexIsUnsupported)
{
    ResampleBwdOptions opts;
    opts.indexType = DataType::INT64;
    const auto gr = buildResampleBwdGraph(opts);
    const auto leafUids = gr.leafInputUids({3});
    auto inputs = makeTensorsFromGraph(gr, leafUids);
    const auto result = fillResampleBwd(gr, inputs, leafUids);
    EXPECT_FALSE(result.filled);
    EXPECT_NE(result.reason.find("resample_bwd"), std::string::npos) << result.reason;
    EXPECT_NE(result.reason.find("INT64"), std::string::npos) << result.reason;
}

// The CPU forward rejects a window whose rank does not match the tensors; the
// index keeps its fill so the CPU backward reference, which rejects it too,
// fails the graph instead of it being skipped.
TEST(TestFillInputs, ResampleBwdRejectedShapeKeepsFill)
{
    ResampleBwdOptions opts;
    opts.window = {3};
    const auto gr = buildResampleBwdGraph(opts);
    auto inputs = fillResampleBwdInputs(gr);
    expectIndexAllEqual(inputs, 7);
}

// NOLINTEND(readability-identifier-naming)
