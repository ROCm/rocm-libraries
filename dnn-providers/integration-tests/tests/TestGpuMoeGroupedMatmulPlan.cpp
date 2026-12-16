// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

#include <flatbuffers/flatbuffers.h>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceMoeGroupedMatmulBwd.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/Seeds.hpp>
#include <hipdnn_test_sdk/utilities/TestTolerances.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/MoeGroupedMatmulBwdPlan.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/MoeGroupedMatmulPlan.hpp>

#include "harness/CpuReferenceGraphExecutorAdapter.hpp"
#include "harness/gpu-graph-executor/GpuReferenceGraphExecutor.hpp"
#include "harness/gpu-graph-executor/detail/GpuMoeGroupedMatmulPlan.hpp"

using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_flatbuffers_sdk::flatbuffer_utilities;
using namespace hipdnn_integration_tests::gpu_graph_executor::detail;
using namespace hipdnn_test_sdk::utilities;
using hipdnn_integration_tests::CpuReferenceGraphExecutorAdapter;
using hipdnn_integration_tests::gpu_graph_executor::GpuReferenceGraphExecutor;

namespace
{

flatbuffers::FlatBufferBuilder buildFwdGraph(const std::vector<int64_t>& tokenDims,
                                             const std::vector<int64_t>& tokenStrides,
                                             const std::vector<int64_t>& weightDims,
                                             const std::vector<int64_t>& weightStrides,
                                             const std::vector<int64_t>& offsetDims,
                                             const std::vector<int64_t>& offsetStrides,
                                             const std::vector<int64_t>& outputDims,
                                             const std::vector<int64_t>& outputStrides,
                                             MoeGroupedMatmulMode mode,
                                             int32_t topK,
                                             bool includeTokenIndex,
                                             const std::vector<int64_t>& indexDims,
                                             const std::vector<int64_t>& indexStrides,
                                             bool includeTokenKs,
                                             const std::vector<int64_t>& ksDims,
                                             const std::vector<int64_t>& ksStrides,
                                             DataType tokenType = DataType::FLOAT,
                                             DataType weightType = DataType::FLOAT,
                                             DataType outputType = DataType::FLOAT,
                                             DataType ftoType = DataType::INT32,
                                             DataType computeType = DataType::FLOAT,
                                             bool tokenPassByValue = false,
                                             bool bakedOutput = false)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;

    tensors.push_back(CreateTensorAttributesDirect(builder,
                                                   1,
                                                   "token",
                                                   tokenType,
                                                   &tokenStrides,
                                                   &tokenDims,
                                                   false,
                                                   TensorValue::NONE,
                                                   0,
                                                   tokenPassByValue));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, 2, "weight", weightType, &weightStrides, &weightDims));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, 3, "first_token_offset", ftoType, &offsetStrides, &offsetDims));
    if(includeTokenIndex)
    {
        tensors.push_back(CreateTensorAttributesDirect(
            builder, 4, "token_index", DataType::INT32, &indexStrides, &indexDims));
    }
    if(includeTokenKs)
    {
        tensors.push_back(CreateTensorAttributesDirect(
            builder, 5, "token_ks", DataType::INT32, &ksStrides, &ksDims));
    }
    const Float32Value bakedZero(0.0f);
    tensors.push_back(
        CreateTensorAttributesDirect(builder,
                                     6,
                                     "output",
                                     outputType,
                                     &outputStrides,
                                     &outputDims,
                                     false,
                                     bakedOutput ? TensorValue::Float32Value : TensorValue::NONE,
                                     bakedOutput ? builder.CreateStruct(bakedZero).Union() : 0));

    const auto moeAttrs = CreateMoeGroupedMatmulAttributes(
        builder,
        1,
        2,
        3,
        includeTokenIndex ? flatbuffers::Optional<int64_t>(4) : flatbuffers::nullopt,
        includeTokenKs ? flatbuffers::Optional<int64_t>(5) : flatbuffers::nullopt,
        6,
        mode,
        topK);

    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "moe_grouped_matmul",
                                     computeType,
                                     NodeAttributes::MoeGroupedMatmulAttributes,
                                     moeAttrs.Union()));
    builder.Finish(CreateGraphDirect(
        builder, "moe_fwd_test", computeType, computeType, tokenType, &tensors, &nodes));
    return builder;
}

flatbuffers::FlatBufferBuilder buildBwdGraph(const std::vector<int64_t>& doutputDims,
                                             const std::vector<int64_t>& doutputStrides,
                                             const std::vector<int64_t>& tokenDims,
                                             const std::vector<int64_t>& tokenStrides,
                                             const std::vector<int64_t>& offsetDims,
                                             const std::vector<int64_t>& offsetStrides,
                                             const std::vector<int64_t>& dweightDims,
                                             const std::vector<int64_t>& dweightStrides,
                                             DataType doutputType = DataType::FLOAT,
                                             DataType tokenType = DataType::FLOAT,
                                             DataType ftoType = DataType::INT32,
                                             DataType dweightType = DataType::FLOAT,
                                             DataType computeType = DataType::FLOAT,
                                             bool tokenPassByValue = false,
                                             bool bakedDweight = false)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;

    tensors.push_back(CreateTensorAttributesDirect(
        builder, 1, "doutput", doutputType, &doutputStrides, &doutputDims));
    tensors.push_back(CreateTensorAttributesDirect(builder,
                                                   2,
                                                   "token",
                                                   tokenType,
                                                   &tokenStrides,
                                                   &tokenDims,
                                                   false,
                                                   TensorValue::NONE,
                                                   0,
                                                   tokenPassByValue));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, 3, "first_token_offset", ftoType, &offsetStrides, &offsetDims));
    const Float32Value bakedZero(0.0f);
    tensors.push_back(
        CreateTensorAttributesDirect(builder,
                                     4,
                                     "dweight",
                                     dweightType,
                                     &dweightStrides,
                                     &dweightDims,
                                     false,
                                     bakedDweight ? TensorValue::Float32Value : TensorValue::NONE,
                                     bakedDweight ? builder.CreateStruct(bakedZero).Union() : 0));

    const auto moeBwdAttrs = CreateMoeGroupedMatmulBwdAttributes(builder, 1, 2, 3, 4);
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "moe_grouped_matmul_bwd",
                                     computeType,
                                     NodeAttributes::MoeGroupedMatmulBwdAttributes,
                                     moeBwdAttrs.Union()));
    builder.Finish(CreateGraphDirect(
        builder, "moe_bwd_test", computeType, computeType, tokenType, &tensors, &nodes));
    return builder;
}

void expectFwdParity(const flatbuffers::FlatBufferBuilder& graph, bool expected)
{
    const GraphWrapper wrap(graph.GetBufferPointer(), graph.GetSize());
    const GpuMoeGroupedMatmulPlanBuilder gpuBuilder;
    const hipdnn_test_sdk::detail::MoeGroupedMatmulPlanBuilder cpuBuilder;
    EXPECT_EQ(gpuBuilder.isApplicable(wrap.getNode(0), wrap.getTensorMap()), expected);
    EXPECT_EQ(cpuBuilder.isApplicable(wrap.getNode(0), wrap.getTensorMap()), expected);
}

void expectBwdParity(const flatbuffers::FlatBufferBuilder& graph, bool expected)
{
    const GraphWrapper wrap(graph.GetBufferPointer(), graph.GetSize());
    const GpuMoeGroupedMatmulBwdPlanBuilder gpuBuilder;
    const hipdnn_test_sdk::detail::MoeGroupedMatmulBwdPlanBuilder cpuBuilder;
    EXPECT_EQ(gpuBuilder.isApplicable(wrap.getNode(0), wrap.getTensorMap()), expected);
    EXPECT_EQ(cpuBuilder.isApplicable(wrap.getNode(0), wrap.getTensorMap()), expected);
}

template <typename T>
void setInt32Values(Tensor<T>& tensor, const std::vector<int32_t>& values)
{
    auto* data = tensor.memory().hostData();
    ASSERT_EQ(static_cast<size_t>(tensor.elementCount()), values.size());
    for(size_t i = 0; i < values.size(); ++i)
    {
        data[i] = values[i];
    }
}

void verifyFwdExecutionVsCpu(const flatbuffers::FlatBufferBuilder& graph,
                             Tensor<float>& token,
                             Tensor<float>& weight,
                             Tensor<int32_t>& offsets,
                             Tensor<float>& outputGpu,
                             Tensor<float>& outputCpu,
                             Tensor<int32_t>* tokenIndex = nullptr,
                             Tensor<int32_t>* tokenKs = nullptr)
{
    std::unordered_map<int64_t, void*> gpuPack = {
        {1, token.rawDeviceData()},
        {2, weight.rawDeviceData()},
        {3, offsets.rawDeviceData()},
        {6, outputGpu.rawDeviceData()},
    };
    std::unordered_map<int64_t, void*> cpuPack = {
        {1, token.rawHostData()},
        {2, weight.rawHostData()},
        {3, offsets.rawHostData()},
        {6, outputCpu.rawHostData()},
    };
    if(tokenIndex != nullptr)
    {
        gpuPack[4] = tokenIndex->rawDeviceData();
        cpuPack[4] = tokenIndex->rawHostData();
    }
    if(tokenKs != nullptr)
    {
        gpuPack[5] = tokenKs->rawDeviceData();
        cpuPack[5] = tokenKs->rawHostData();
    }

    GpuReferenceGraphExecutor gpuExecutor;
    CpuReferenceGraphExecutorAdapter cpuExecutor;
    ASSERT_TRUE(gpuExecutor.isApplicable(graph.GetBufferPointer(), graph.GetSize()));
    ASSERT_TRUE(cpuExecutor.isApplicable(graph.GetBufferPointer(), graph.GetSize()));

    gpuExecutor.execute(graph.GetBufferPointer(), graph.GetSize(), gpuPack);
    outputGpu.markDeviceModified();

    cpuExecutor.execute(graph.GetBufferPointer(), graph.GetSize(), cpuPack);
    outputCpu.markHostModified();

    outputGpu.memory().hostData();
    const float tol = matmul::getTolerance<float>();
    iterateAlongDimensions(outputGpu.dims(), [&](const std::vector<int64_t>& idx) {
        EXPECT_NEAR(outputGpu.getHostValue(idx), outputCpu.getHostValue(idx), tol)
            << "Mismatch at " << vecToString(idx);
    });
}

} // namespace

TEST(TestGpuMoeGroupedMatmulPlan, ForwardPlanConstruction)
{
    const auto graph = createValidMoeGroupedMatmulGraph(MoeGroupedMatmulMode::SCATTER);
    const GraphWrapper wrap(graph.GetBufferPointer(), graph.GetSize());
    const GpuMoeGroupedMatmulPlanBuilder builder;

    const auto plan = builder.buildNodePlan(wrap, wrap.getNode(0));
    EXPECT_NE(dynamic_cast<GpuMoeGroupedMatmulPlan*>(plan.get()), nullptr);

    const auto wrongGraph = createValidMoeGroupedMatmulBwdGraph();
    const GraphWrapper wrongWrap(wrongGraph.GetBufferPointer(), wrongGraph.GetSize());
    EXPECT_THROW(builder.buildNodePlan(wrongWrap, wrongWrap.getNode(0)), std::runtime_error);
}

TEST(TestGpuMoeGroupedMatmulPlan, BackwardPlanConstruction)
{
    const auto graph = createValidMoeGroupedMatmulBwdGraph();
    const GraphWrapper wrap(graph.GetBufferPointer(), graph.GetSize());
    const GpuMoeGroupedMatmulBwdPlanBuilder builder;

    const auto plan = builder.buildNodePlan(wrap, wrap.getNode(0));
    EXPECT_NE(dynamic_cast<GpuMoeGroupedMatmulBwdPlan*>(plan.get()), nullptr);

    const auto wrongGraph = createValidMoeGroupedMatmulGraph(MoeGroupedMatmulMode::NONE);
    const GraphWrapper wrongWrap(wrongGraph.GetBufferPointer(), wrongGraph.GetSize());
    EXPECT_THROW(builder.buildNodePlan(wrongWrap, wrongWrap.getNode(0)), std::runtime_error);
}

TEST(TestGpuMoeGroupedMatmulPlan, ForwardIsApplicableAcceptsAllValidModes)
{
    for(const auto mode :
        {MoeGroupedMatmulMode::NONE, MoeGroupedMatmulMode::GATHER, MoeGroupedMatmulMode::SCATTER})
    {
        const auto graph = createValidMoeGroupedMatmulGraph(mode);
        expectFwdParity(graph, true);
    }
}

TEST(TestGpuMoeGroupedMatmulPlan, BackwardIsApplicableAcceptsValidGraph)
{
    const auto graph = createValidMoeGroupedMatmulBwdGraph();
    expectBwdParity(graph, true);
}

TEST(TestGpuMoeGroupedMatmulPlan, ForwardIsApplicableRejectsInvalidShapesAndRouting)
{
    const GpuMoeGroupedMatmulPlanBuilder gpuBuilder;
    const hipdnn_test_sdk::detail::MoeGroupedMatmulPlanBuilder cpuBuilder;

    // Missing required / optional UIDs before rule lookup.
    {
        const auto graph = createValidMoeGroupedMatmulGraph(MoeGroupedMatmulMode::SCATTER);
        const GraphWrapper wrap(graph.GetBufferPointer(), graph.GetSize());
        for(const int64_t missingUid : {1, 2, 3, 4, 5, 6})
        {
            auto mapCopy = wrap.getTensorMap();
            mapCopy.erase(missingUid);
            EXPECT_FALSE(gpuBuilder.isApplicable(wrap.getNode(0), mapCopy));
            EXPECT_FALSE(cpuBuilder.isApplicable(wrap.getNode(0), mapCopy));
        }
    }

    // Wrong node attribute type.
    {
        const auto bwdGraph = createValidMoeGroupedMatmulBwdGraph();
        const GraphWrapper wrap(bwdGraph.GetBufferPointer(), bwdGraph.GetSize());
        EXPECT_FALSE(gpuBuilder.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }

    // Rank != 3.
    expectFwdParity(buildFwdGraph({4, 3},
                                  {3, 1},
                                  {2, 3, 5},
                                  {15, 5, 1},
                                  {2, 1, 1},
                                  {1, 1, 1},
                                  {1, 4, 5},
                                  {20, 5, 1},
                                  MoeGroupedMatmulMode::NONE,
                                  0,
                                  false,
                                  {},
                                  {},
                                  false,
                                  {},
                                  {}),
                    false);

    // Mismatched stride length.
    expectFwdParity(buildFwdGraph({1, 4, 3},
                                  {3, 1},
                                  {2, 3, 5},
                                  {15, 5, 1},
                                  {2, 1, 1},
                                  {1, 1, 1},
                                  {1, 4, 5},
                                  {20, 5, 1},
                                  MoeGroupedMatmulMode::NONE,
                                  0,
                                  false,
                                  {},
                                  {},
                                  false,
                                  {},
                                  {}),
                    false);

    // Zero dim.
    expectFwdParity(buildFwdGraph({1, 0, 3},
                                  {0, 3, 1},
                                  {2, 3, 5},
                                  {15, 5, 1},
                                  {2, 1, 1},
                                  {1, 1, 1},
                                  {1, 0, 5},
                                  {0, 5, 1},
                                  MoeGroupedMatmulMode::NONE,
                                  0,
                                  false,
                                  {},
                                  {},
                                  false,
                                  {},
                                  {}),
                    false);

    // Non-singleton leading dim on token / output.
    expectFwdParity(buildFwdGraph({2, 4, 3},
                                  {12, 3, 1},
                                  {2, 3, 5},
                                  {15, 5, 1},
                                  {2, 1, 1},
                                  {1, 1, 1},
                                  {1, 4, 5},
                                  {20, 5, 1},
                                  MoeGroupedMatmulMode::NONE,
                                  0,
                                  false,
                                  {},
                                  {},
                                  false,
                                  {},
                                  {}),
                    false);

    // Offset row count not a multiple of expert count.
    expectFwdParity(buildFwdGraph({1, 4, 3},
                                  {12, 3, 1},
                                  {2, 3, 5},
                                  {15, 5, 1},
                                  {3, 1, 1},
                                  {1, 1, 1},
                                  {1, 4, 5},
                                  {20, 5, 1},
                                  MoeGroupedMatmulMode::NONE,
                                  0,
                                  false,
                                  {},
                                  {},
                                  false,
                                  {},
                                  {}),
                    false);

    // K mismatch and N mismatch.
    expectFwdParity(buildFwdGraph({1, 4, 3},
                                  {12, 3, 1},
                                  {2, 4, 5},
                                  {20, 5, 1},
                                  {2, 1, 1},
                                  {1, 1, 1},
                                  {1, 4, 5},
                                  {20, 5, 1},
                                  MoeGroupedMatmulMode::NONE,
                                  0,
                                  false,
                                  {},
                                  {},
                                  false,
                                  {},
                                  {}),
                    false);
    expectFwdParity(buildFwdGraph({1, 4, 3},
                                  {12, 3, 1},
                                  {2, 3, 5},
                                  {15, 5, 1},
                                  {2, 1, 1},
                                  {1, 1, 1},
                                  {1, 4, 6},
                                  {24, 6, 1},
                                  MoeGroupedMatmulMode::NONE,
                                  0,
                                  false,
                                  {},
                                  {},
                                  false,
                                  {},
                                  {}),
                    false);

    // GATHER output row mismatch; GATHER supports routedRows != tokenRows when output matches routedRows.
    expectFwdParity(buildFwdGraph({1, 4, 3},
                                  {12, 3, 1},
                                  {2, 3, 5},
                                  {15, 5, 1},
                                  {2, 1, 1},
                                  {1, 1, 1},
                                  {1, 6, 5},
                                  {30, 5, 1},
                                  MoeGroupedMatmulMode::GATHER,
                                  0,
                                  true,
                                  {1, 6, 1},
                                  {6, 1, 1},
                                  false,
                                  {},
                                  {}),
                    true);
    expectFwdParity(buildFwdGraph({1, 4, 3},
                                  {12, 3, 1},
                                  {2, 3, 5},
                                  {15, 5, 1},
                                  {2, 1, 1},
                                  {1, 1, 1},
                                  {1, 4, 5},
                                  {20, 5, 1},
                                  MoeGroupedMatmulMode::GATHER,
                                  0,
                                  true,
                                  {1, 6, 1},
                                  {6, 1, 1},
                                  false,
                                  {},
                                  {}),
                    false);

    // SCATTER routedRows != tokenRows.
    expectFwdParity(buildFwdGraph({1, 4, 3},
                                  {12, 3, 1},
                                  {2, 3, 5},
                                  {15, 5, 1},
                                  {2, 1, 1},
                                  {1, 1, 1},
                                  {1, 4, 5},
                                  {20, 5, 1},
                                  MoeGroupedMatmulMode::SCATTER,
                                  2,
                                  true,
                                  {1, 2, 1},
                                  {2, 1, 1},
                                  true,
                                  {1, 2, 1},
                                  {2, 1, 1}),
                    false);

    // Runtime PBV and baked PBV operands.
    expectFwdParity(buildFwdGraph({1, 4, 3},
                                  {12, 3, 1},
                                  {2, 3, 5},
                                  {15, 5, 1},
                                  {2, 1, 1},
                                  {1, 1, 1},
                                  {1, 4, 5},
                                  {20, 5, 1},
                                  MoeGroupedMatmulMode::NONE,
                                  0,
                                  false,
                                  {},
                                  {},
                                  false,
                                  {},
                                  {},
                                  DataType::FLOAT,
                                  DataType::FLOAT,
                                  DataType::FLOAT,
                                  DataType::INT32,
                                  DataType::FLOAT,
                                  true,
                                  false),
                    false);
    expectFwdParity(buildFwdGraph({1, 4, 3},
                                  {12, 3, 1},
                                  {2, 3, 5},
                                  {15, 5, 1},
                                  {2, 1, 1},
                                  {1, 1, 1},
                                  {1, 4, 5},
                                  {20, 5, 1},
                                  MoeGroupedMatmulMode::NONE,
                                  0,
                                  false,
                                  {},
                                  {},
                                  false,
                                  {},
                                  {},
                                  DataType::FLOAT,
                                  DataType::FLOAT,
                                  DataType::FLOAT,
                                  DataType::INT32,
                                  DataType::FLOAT,
                                  false,
                                  true),
                    false);

    // Negative strides on routing tensors (with positive baseline).
    expectFwdParity(buildFwdGraph({1, 4, 3},
                                  {12, 3, 1},
                                  {2, 3, 5},
                                  {15, 5, 1},
                                  {2, 1, 1},
                                  {1, 1, 1},
                                  {1, 4, 5},
                                  {20, 5, 1},
                                  MoeGroupedMatmulMode::SCATTER,
                                  2,
                                  true,
                                  {1, 4, 1},
                                  {4, 1, 1},
                                  true,
                                  {1, 4, 1},
                                  {4, 1, 1}),
                    true);
    expectFwdParity(buildFwdGraph({1, 4, 3},
                                  {12, 3, 1},
                                  {2, 3, 5},
                                  {15, 5, 1},
                                  {2, 1, 1},
                                  {-1, 1, 1},
                                  {1, 4, 5},
                                  {20, 5, 1},
                                  MoeGroupedMatmulMode::NONE,
                                  0,
                                  false,
                                  {},
                                  {},
                                  false,
                                  {},
                                  {}),
                    false);
    expectFwdParity(buildFwdGraph({1, 4, 3},
                                  {12, 3, 1},
                                  {2, 3, 5},
                                  {15, 5, 1},
                                  {2, 1, 1},
                                  {1, 1, 1},
                                  {1, 4, 5},
                                  {20, 5, 1},
                                  MoeGroupedMatmulMode::GATHER,
                                  0,
                                  true,
                                  {1, 4, 1},
                                  {1, -1, 1},
                                  false,
                                  {},
                                  {}),
                    false);
    expectFwdParity(buildFwdGraph({1, 4, 3},
                                  {12, 3, 1},
                                  {2, 3, 5},
                                  {15, 5, 1},
                                  {2, 1, 1},
                                  {1, 1, 1},
                                  {1, 4, 5},
                                  {20, 5, 1},
                                  MoeGroupedMatmulMode::SCATTER,
                                  2,
                                  true,
                                  {1, 4, 1},
                                  {1, -1, 1},
                                  true,
                                  {1, 4, 1},
                                  {4, 1, 1}),
                    false);
    expectFwdParity(buildFwdGraph({1, 4, 3},
                                  {12, 3, 1},
                                  {2, 3, 5},
                                  {15, 5, 1},
                                  {2, 1, 1},
                                  {1, 1, 1},
                                  {1, 4, 5},
                                  {20, 5, 1},
                                  MoeGroupedMatmulMode::SCATTER,
                                  2,
                                  true,
                                  {1, 4, 1},
                                  {4, 1, 1},
                                  true,
                                  {1, 4, 1},
                                  {1, -1, 1}),
                    false);

    // Ragged tensor in tensorMap.
    {
        flatbuffers::FlatBufferBuilder builder;
        const std::vector<int64_t> tokenDims = {1, 4, 3};
        const std::vector<int64_t> tokenStrides = {12, 3, 1};
        const std::vector<int64_t> weightDims = {2, 3, 5};
        const std::vector<int64_t> weightStrides = {15, 5, 1};
        const std::vector<int64_t> offsetDims = {2, 1, 1};
        const std::vector<int64_t> offsetStrides = {1, 1, 1};
        const std::vector<int64_t> outputDims = {1, 4, 5};
        const std::vector<int64_t> outputStrides = {20, 5, 1};
        const std::vector<int64_t> raggedDims = {2, 1, 1};
        const std::vector<int64_t> raggedStrides = {1, 1, 1};

        std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
        tensors.push_back(CreateTensorAttributesDirect(
            builder, 99, "ragged_offsets", DataType::INT32, &raggedStrides, &raggedDims));
        tensors.push_back(CreateTensorAttributesDirect(builder,
                                                       1,
                                                       "token",
                                                       DataType::FLOAT,
                                                       &tokenStrides,
                                                       &tokenDims,
                                                       false,
                                                       TensorValue::NONE,
                                                       0,
                                                       false,
                                                       flatbuffers::Optional<int64_t>(99)));
        tensors.push_back(CreateTensorAttributesDirect(
            builder, 2, "weight", DataType::FLOAT, &weightStrides, &weightDims));
        tensors.push_back(CreateTensorAttributesDirect(
            builder, 3, "first_token_offset", DataType::INT32, &offsetStrides, &offsetDims));
        tensors.push_back(CreateTensorAttributesDirect(
            builder, 6, "output", DataType::FLOAT, &outputStrides, &outputDims));
        const auto moeAttrs = CreateMoeGroupedMatmulAttributes(builder,
                                                               1,
                                                               2,
                                                               3,
                                                               flatbuffers::nullopt,
                                                               flatbuffers::nullopt,
                                                               6,
                                                               MoeGroupedMatmulMode::NONE,
                                                               0);
        std::vector<flatbuffers::Offset<Node>> nodes;
        nodes.push_back(CreateNodeDirect(builder,
                                         "moe_grouped_matmul",
                                         DataType::FLOAT,
                                         NodeAttributes::MoeGroupedMatmulAttributes,
                                         moeAttrs.Union()));
        builder.Finish(CreateGraphDirect(builder,
                                         "ragged_moe",
                                         DataType::FLOAT,
                                         DataType::FLOAT,
                                         DataType::FLOAT,
                                         &tensors,
                                         &nodes));
        expectFwdParity(builder, false);
    }
}

TEST(TestGpuMoeGroupedMatmulPlan, BackwardIsApplicableRejectsInvalidShapesAndOperands)
{
    const GpuMoeGroupedMatmulBwdPlanBuilder gpuBuilder;
    const hipdnn_test_sdk::detail::MoeGroupedMatmulBwdPlanBuilder cpuBuilder;

    // Missing UIDs.
    {
        const auto graph = createValidMoeGroupedMatmulBwdGraph();
        const GraphWrapper wrap(graph.GetBufferPointer(), graph.GetSize());
        for(const int64_t missingUid : {1, 2, 3, 4})
        {
            auto mapCopy = wrap.getTensorMap();
            mapCopy.erase(missingUid);
            EXPECT_FALSE(gpuBuilder.isApplicable(wrap.getNode(0), mapCopy));
            EXPECT_FALSE(cpuBuilder.isApplicable(wrap.getNode(0), mapCopy));
        }
    }

    // Wrong node attribute type.
    {
        const auto fwdGraph = createValidMoeGroupedMatmulGraph(MoeGroupedMatmulMode::NONE);
        const GraphWrapper wrap(fwdGraph.GetBufferPointer(), fwdGraph.GetSize());
        EXPECT_FALSE(gpuBuilder.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }

    // Rank != 3, zero dim, non-singleton leading dim, expert mismatch, K/N/row mismatch, PBV.
    expectBwdParity(
        buildBwdGraph(
            {4, 5}, {5, 1}, {1, 4, 3}, {12, 3, 1}, {2, 1, 1}, {1, 1, 1}, {2, 3, 5}, {15, 5, 1}),
        false);
    expectBwdParity(buildBwdGraph({1, 0, 5},
                                  {0, 5, 1},
                                  {1, 0, 3},
                                  {0, 3, 1},
                                  {2, 1, 1},
                                  {1, 1, 1},
                                  {2, 3, 5},
                                  {15, 5, 1}),
                    false);
    expectBwdParity(buildBwdGraph({2, 4, 5},
                                  {20, 5, 1},
                                  {1, 4, 3},
                                  {12, 3, 1},
                                  {2, 1, 1},
                                  {1, 1, 1},
                                  {2, 3, 5},
                                  {15, 5, 1}),
                    false);
    expectBwdParity(buildBwdGraph({1, 4, 5},
                                  {20, 5, 1},
                                  {1, 4, 3},
                                  {12, 3, 1},
                                  {4, 1, 1},
                                  {1, 1, 1},
                                  {2, 3, 5},
                                  {15, 5, 1}),
                    false);
    expectBwdParity(buildBwdGraph({1, 5, 5},
                                  {25, 5, 1},
                                  {1, 4, 3},
                                  {12, 3, 1},
                                  {2, 1, 1},
                                  {1, 1, 1},
                                  {2, 3, 5},
                                  {15, 5, 1}),
                    false);
    expectBwdParity(buildBwdGraph({1, 4, 5},
                                  {20, 5, 1},
                                  {1, 4, 3},
                                  {12, 3, 1},
                                  {2, 1, 1},
                                  {1, 1, 1},
                                  {2, 4, 5},
                                  {20, 5, 1}),
                    false);
    expectBwdParity(buildBwdGraph({1, 4, 5},
                                  {20, 5, 1},
                                  {1, 4, 3},
                                  {12, 3, 1},
                                  {2, 1, 1},
                                  {1, 1, 1},
                                  {2, 3, 6},
                                  {18, 6, 1}),
                    false);
    expectBwdParity(buildBwdGraph({1, 4, 5},
                                  {20, 5, 1},
                                  {1, 4, 3},
                                  {12, 3, 1},
                                  {2, 1, 1},
                                  {1, 1, 1},
                                  {2, 3, 5},
                                  {15, 5, 1},
                                  DataType::FLOAT,
                                  DataType::FLOAT,
                                  DataType::INT32,
                                  DataType::FLOAT,
                                  DataType::FLOAT,
                                  true,
                                  false),
                    false);
    expectBwdParity(buildBwdGraph({1, 4, 5},
                                  {20, 5, 1},
                                  {1, 4, 3},
                                  {12, 3, 1},
                                  {2, 1, 1},
                                  {1, 1, 1},
                                  {2, 3, 5},
                                  {15, 5, 1},
                                  DataType::FLOAT,
                                  DataType::FLOAT,
                                  DataType::INT32,
                                  DataType::FLOAT,
                                  DataType::FLOAT,
                                  false,
                                  true),
                    false);

    // Positive baseline and negative stride on first_token_offset.
    expectBwdParity(buildBwdGraph({1, 4, 5},
                                  {20, 5, 1},
                                  {1, 4, 3},
                                  {12, 3, 1},
                                  {2, 1, 1},
                                  {1, 1, 1},
                                  {2, 3, 5},
                                  {15, 5, 1}),
                    true);
    expectBwdParity(buildBwdGraph({1, 4, 5},
                                  {20, 5, 1},
                                  {1, 4, 3},
                                  {12, 3, 1},
                                  {2, 1, 1},
                                  {-1, 1, 1},
                                  {2, 3, 5},
                                  {15, 5, 1}),
                    false);
}

TEST(TestGpuMoeGroupedMatmulPlan,
     ForwardIsApplicableRejectsDimensionsExceedingSignedThirtyTwoBitRange)
{
    const GpuMoeGroupedMatmulPlanBuilder gpuBuilder;
    constexpr int64_t OVER_LIMIT = static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1;
    constexpr int64_t LARGE_N = (std::numeric_limits<int64_t>::max() / 2) + 1;

    // tokenRows > INT32_MAX
    {
        const auto graph = buildFwdGraph({1, OVER_LIMIT, 1},
                                         {OVER_LIMIT, 1, 1},
                                         {1, 1, 1},
                                         {1, 1, 1},
                                         {1, 1, 1},
                                         {1, 1, 1},
                                         {1, OVER_LIMIT, 1},
                                         {OVER_LIMIT, 1, 1},
                                         MoeGroupedMatmulMode::NONE,
                                         0,
                                         false,
                                         {},
                                         {},
                                         false,
                                         {},
                                         {});
        const GraphWrapper wrap(graph.GetBufferPointer(), graph.GetSize());
        EXPECT_FALSE(gpuBuilder.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }

    // expertCount > INT32_MAX
    {
        const auto graph = buildFwdGraph({1, 1, 1},
                                         {1, 1, 1},
                                         {OVER_LIMIT, 1, 1},
                                         {1, 1, 1},
                                         {OVER_LIMIT, 1, 1},
                                         {1, 1, 1},
                                         {1, 1, 1},
                                         {1, 1, 1},
                                         MoeGroupedMatmulMode::NONE,
                                         0,
                                         false,
                                         {},
                                         {},
                                         false,
                                         {},
                                         {});
        const GraphWrapper wrap(graph.GetBufferPointer(), graph.GetSize());
        EXPECT_FALSE(gpuBuilder.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }

    // outputRows > INT32_MAX (GATHER mode keeps tokenRows == 1)
    {
        const auto graph = buildFwdGraph({1, 1, 1},
                                         {1, 1, 1},
                                         {1, 1, 1},
                                         {1, 1, 1},
                                         {1, 1, 1},
                                         {1, 1, 1},
                                         {1, OVER_LIMIT, 1},
                                         {OVER_LIMIT, 1, 1},
                                         MoeGroupedMatmulMode::GATHER,
                                         0,
                                         true,
                                         {1, OVER_LIMIT, 1},
                                         {OVER_LIMIT, 1, 1},
                                         false,
                                         {},
                                         {});
        const GraphWrapper wrap(graph.GetBufferPointer(), graph.GetSize());
        EXPECT_FALSE(gpuBuilder.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }

    // outputRows * outputN > INT64_MAX
    {
        const auto graph = buildFwdGraph({1, 2, 1},
                                         {2, 1, 1},
                                         {1, 1, LARGE_N},
                                         {LARGE_N, LARGE_N, 1},
                                         {1, 1, 1},
                                         {1, 1, 1},
                                         {1, 2, LARGE_N},
                                         {1, 1, 1},
                                         MoeGroupedMatmulMode::NONE,
                                         0,
                                         false,
                                         {},
                                         {},
                                         false,
                                         {},
                                         {});
        const GraphWrapper wrap(graph.GetBufferPointer(), graph.GetSize());
        EXPECT_FALSE(gpuBuilder.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }
}

TEST(TestGpuMoeGroupedMatmulPlan,
     BackwardIsApplicableRejectsDimensionsExceedingSignedThirtyTwoBitRange)
{
    const GpuMoeGroupedMatmulBwdPlanBuilder gpuBuilder;
    constexpr int64_t OVER_LIMIT = static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1;
    constexpr int64_t LARGE_DIM = (std::numeric_limits<int64_t>::max() / 2) + 1;

    // tokenRows > INT32_MAX
    {
        const auto graph = buildBwdGraph({1, OVER_LIMIT, 1},
                                         {OVER_LIMIT, 1, 1},
                                         {1, OVER_LIMIT, 1},
                                         {OVER_LIMIT, 1, 1},
                                         {1, 1, 1},
                                         {1, 1, 1},
                                         {1, 1, 1},
                                         {1, 1, 1});
        const GraphWrapper wrap(graph.GetBufferPointer(), graph.GetSize());
        EXPECT_FALSE(gpuBuilder.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }

    // expertCount > INT32_MAX
    {
        const auto graph = buildBwdGraph({1, 1, 1},
                                         {1, 1, 1},
                                         {1, 1, 1},
                                         {1, 1, 1},
                                         {OVER_LIMIT, 1, 1},
                                         {1, 1, 1},
                                         {OVER_LIMIT, 1, 1},
                                         {1, 1, 1});
        const GraphWrapper wrap(graph.GetBufferPointer(), graph.GetSize());
        EXPECT_FALSE(gpuBuilder.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }

    // expertCount * hiddenK * outputN > INT64_MAX
    {
        const auto graph = buildBwdGraph({1, 1, LARGE_DIM},
                                         {LARGE_DIM, LARGE_DIM, 1},
                                         {1, 1, 2},
                                         {2, 2, 1},
                                         {1, 1, 1},
                                         {1, 1, 1},
                                         {1, 2, LARGE_DIM},
                                         {1, 1, 1});
        const GraphWrapper wrap(graph.GetBufferPointer(), graph.GetSize());
        EXPECT_FALSE(gpuBuilder.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }
}

// --- Device Execution Tests (standard tier) ---

TEST(TestGpuMoeGroupedMatmulPlanDevice, ForwardNoneModeExecutes)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t E = 2;
    constexpr int64_t K = 3;
    constexpr int64_t N = 5;
    constexpr int64_t ROWS = 4;
    const unsigned int seed = getGlobalTestSeed();

    const auto graph = buildFwdGraph({1, ROWS, K},
                                     {ROWS * K, K, 1},
                                     {E, K, N},
                                     {K * N, N, 1},
                                     {E, 1, 1},
                                     {1, 1, 1},
                                     {1, ROWS, N},
                                     {ROWS * N, N, 1},
                                     MoeGroupedMatmulMode::NONE,
                                     0,
                                     false,
                                     {},
                                     {},
                                     false,
                                     {},
                                     {});

    Tensor<float> token({1, ROWS, K});
    Tensor<float> weight({E, K, N});
    Tensor<int32_t> offsets({E, 1, 1});
    Tensor<float> outputGpu({1, ROWS, N});
    Tensor<float> outputCpu({1, ROWS, N});

    token.fillWithRandomValues(-1.0f, 1.0f, seed);
    weight.fillWithRandomValues(-1.0f, 1.0f, seed + 1);
    setInt32Values(offsets, {0, 2});

    verifyFwdExecutionVsCpu(graph, token, weight, offsets, outputGpu, outputCpu);
}

TEST(TestGpuMoeGroupedMatmulPlanDevice, ForwardGatherModeExecutes)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t E = 2;
    constexpr int64_t K = 4;
    constexpr int64_t N = 5;
    constexpr int64_t TOKEN_ROWS = 5;
    constexpr int64_t ROUTED_ROWS = 6;
    const unsigned int seed = getGlobalTestSeed();

    const auto graph = buildFwdGraph({1, TOKEN_ROWS, K},
                                     {TOKEN_ROWS * K, K, 1},
                                     {E, K, N},
                                     {K * N, N, 1},
                                     {E, 1, 1},
                                     {1, 1, 1},
                                     {1, ROUTED_ROWS, N},
                                     {ROUTED_ROWS * N, N, 1},
                                     MoeGroupedMatmulMode::GATHER,
                                     0,
                                     true,
                                     {1, ROUTED_ROWS, 1},
                                     {ROUTED_ROWS, 1, 1},
                                     false,
                                     {},
                                     {});

    Tensor<float> token({1, TOKEN_ROWS, K});
    Tensor<float> weight({E, K, N});
    Tensor<int32_t> offsets({E, 1, 1});
    Tensor<int32_t> tokenIndex({1, ROUTED_ROWS, 1});
    Tensor<float> outputGpu({1, ROUTED_ROWS, N});
    Tensor<float> outputCpu({1, ROUTED_ROWS, N});

    token.fillWithRandomValues(-1.0f, 1.0f, seed);
    weight.fillWithRandomValues(-1.0f, 1.0f, seed + 1);
    setInt32Values(offsets, {0, 3});
    setInt32Values(tokenIndex, {4, 1, 0, 3, 2, 1});

    verifyFwdExecutionVsCpu(graph, token, weight, offsets, outputGpu, outputCpu, &tokenIndex);
}

TEST(TestGpuMoeGroupedMatmulPlanDevice, ForwardScatterModeExecutes)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t E = 2;
    constexpr int64_t K = 3;
    constexpr int64_t N = 5;
    constexpr int64_t ROWS = 4;
    const unsigned int seed = getGlobalTestSeed();

    const auto graph = buildFwdGraph({1, ROWS, K},
                                     {ROWS * K, K, 1},
                                     {E, K, N},
                                     {K * N, N, 1},
                                     {E, 1, 1},
                                     {1, 1, 1},
                                     {1, ROWS, N},
                                     {ROWS * N, N, 1},
                                     MoeGroupedMatmulMode::SCATTER,
                                     2,
                                     true,
                                     {1, ROWS, 1},
                                     {ROWS, 1, 1},
                                     true,
                                     {1, ROWS, 1},
                                     {ROWS, 1, 1});

    Tensor<float> token({1, ROWS, K});
    Tensor<float> weight({E, K, N});
    Tensor<int32_t> offsets({E, 1, 1});
    Tensor<int32_t> tokenIndex({1, ROWS, 1});
    Tensor<int32_t> tokenKs({1, ROWS, 1});
    Tensor<float> outputGpu({1, ROWS, N});
    Tensor<float> outputCpu({1, ROWS, N});

    token.fillWithRandomValues(-1.0f, 1.0f, seed);
    weight.fillWithRandomValues(-1.0f, 1.0f, seed + 1);
    setInt32Values(offsets, {0, 2});
    setInt32Values(tokenIndex, {1, 0, 0, 1});
    setInt32Values(tokenKs, {1, 0, 1, 0});

    verifyFwdExecutionVsCpu(
        graph, token, weight, offsets, outputGpu, outputCpu, &tokenIndex, &tokenKs);
}

TEST(TestGpuMoeGroupedMatmulPlanDevice, ForwardMultiBatchAndUnroutedRowsZeroFilled)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t E = 2;
    constexpr int64_t B = 2;
    constexpr int64_t K = 3;
    constexpr int64_t N = 4;
    constexpr int64_t ROWS = 6;
    const unsigned int seed = getGlobalTestSeed();

    const auto graph = buildFwdGraph({1, ROWS, K},
                                     {ROWS * K, K, 1},
                                     {E, K, N},
                                     {K * N, N, 1},
                                     {B * E, 1, 1},
                                     {1, 1, 1},
                                     {1, ROWS, N},
                                     {ROWS * N, N, 1},
                                     MoeGroupedMatmulMode::SCATTER,
                                     2,
                                     true,
                                     {1, ROWS, 1},
                                     {ROWS, 1, 1},
                                     true,
                                     {1, ROWS, 1},
                                     {ROWS, 1, 1});

    Tensor<float> token({1, ROWS, K});
    Tensor<float> weight({E, K, N});
    Tensor<int32_t> offsets({B * E, 1, 1});
    Tensor<int32_t> tokenIndex({1, ROWS, 1});
    Tensor<int32_t> tokenKs({1, ROWS, 1});
    Tensor<float> outputGpu({1, ROWS, N});
    Tensor<float> outputCpu({1, ROWS, N});

    token.fillWithRandomValues(-1.0f, 1.0f, seed);
    weight.fillWithRandomValues(-1.0f, 1.0f, seed + 1);
    // Rows 0 and 1 unrouted; remaining rows scattered across [2, 6).
    setInt32Values(offsets, {2, 3, 4, 4});
    setInt32Values(tokenIndex, {0, 0, 2, 1, 2, 1});
    setInt32Values(tokenKs, {0, 1, 1, 0, 0, 1});
    outputGpu.fillWithValue(42.0f);
    outputCpu.fillWithValue(42.0f);

    verifyFwdExecutionVsCpu(
        graph, token, weight, offsets, outputGpu, outputCpu, &tokenIndex, &tokenKs);

    outputGpu.memory().hostData();
    for(int64_t r = 0; r < 2; ++r)
    {
        for(int64_t n = 0; n < N; ++n)
        {
            EXPECT_FLOAT_EQ(outputGpu.getHostValue({0, r, n}), 0.0f);
        }
    }
}

TEST(TestGpuMoeGroupedMatmulPlanDevice, BackwardColumnMajorAndRowMajorExecute)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t E = 2;
    constexpr int64_t K = 4;
    constexpr int64_t N = 5;
    constexpr int64_t ROWS = 6;
    const unsigned int seed = getGlobalTestSeed();

    for(const auto& dweightStrides :
        {moeGroupedMatmulBwdDweightStrides({E, K, N}), std::vector<int64_t>{K * N, N, 1}})
    {
        const auto graph = buildBwdGraph({1, ROWS, N},
                                         {ROWS * N, N, 1},
                                         {1, ROWS, K},
                                         {ROWS * K, K, 1},
                                         {E, 1, 1},
                                         {1, 1, 1},
                                         {E, K, N},
                                         dweightStrides);

        Tensor<float> doutput({1, ROWS, N});
        Tensor<float> token({1, ROWS, K});
        Tensor<int32_t> offsets({E, 1, 1});
        Tensor<float> dweightGpu({E, K, N}, dweightStrides);
        Tensor<float> dweightCpu({E, K, N}, dweightStrides);

        doutput.fillWithRandomValues(-1.0f, 1.0f, seed);
        token.fillWithRandomValues(-1.0f, 1.0f, seed + 1);
        setInt32Values(offsets, {0, 2});

        const std::unordered_map<int64_t, void*> gpuPack = {
            {1, doutput.rawDeviceData()},
            {2, token.rawDeviceData()},
            {3, offsets.rawDeviceData()},
            {4, dweightGpu.rawDeviceData()},
        };
        const std::unordered_map<int64_t, void*> cpuPack = {
            {1, doutput.rawHostData()},
            {2, token.rawHostData()},
            {3, offsets.rawHostData()},
            {4, dweightCpu.rawHostData()},
        };

        GpuReferenceGraphExecutor gpuExecutor;
        CpuReferenceGraphExecutorAdapter cpuExecutor;
        ASSERT_TRUE(gpuExecutor.isApplicable(graph.GetBufferPointer(), graph.GetSize()));
        ASSERT_TRUE(cpuExecutor.isApplicable(graph.GetBufferPointer(), graph.GetSize()));

        gpuExecutor.execute(graph.GetBufferPointer(), graph.GetSize(), gpuPack);
        dweightGpu.markDeviceModified();

        cpuExecutor.execute(graph.GetBufferPointer(), graph.GetSize(), cpuPack);
        dweightCpu.markHostModified();

        dweightGpu.memory().hostData();
        const float tol = matmul::getTolerance<float>();
        iterateAlongDimensions(dweightGpu.dims(), [&](const std::vector<int64_t>& idx) {
            EXPECT_NEAR(dweightGpu.getHostValue(idx), dweightCpu.getHostValue(idx), tol)
                << "Mismatch at " << vecToString(idx);
        });
    }
}
