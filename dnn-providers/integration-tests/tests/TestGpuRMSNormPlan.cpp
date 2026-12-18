// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "RaggedGraphTestUtils.hpp"
#include "ScalarTestUtils.hpp"
#include "harness/CpuReferenceGraphExecutorAdapter.hpp"
#include "harness/gpu-graph-executor/detail/GpuRMSNormPlan.hpp"
#include <hipdnn-gpu-ref/GpuFpReferenceCommon.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/TestTolerances.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_integration_tests::gpu_graph_executor::detail;
using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_integration_tests::test_utils;
using namespace hipdnn_gpu_ref::common::gpu_fp_reference_tensor;

// =============================================================
// Test GpuRMSNormFwdPlan
// =============================================================

TEST(TestGpuRMSNormFwdPlanBuilder, PlanConstruction)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidRMSNormGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuRMSNormFwdPlanBuilder patient;

    const auto builtPlan = patient.buildNodePlan(graph, graph.getNode(0));

    const bool result = dynamic_cast<GpuRMSNormFwdPlan*>(builtPlan.get()) != nullptr;
    EXPECT_TRUE(result);
}

TEST(TestGpuRMSNormFwdPlanBuilder, IsApplicable)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidRMSNormGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuRMSNormFwdPlanBuilder floatPlanBuilder;
    EXPECT_TRUE(floatPlanBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()));

    // Missing input tensor must make the plan inapplicable
    auto tensorMapCopy = graph.getTensorMap();
    const auto* nodeAttributes = graph.getNode(0).attributes_as_RMSNormAttributes();
    EXPECT_NE(nodeAttributes, nullptr);
    tensorMapCopy.erase(nodeAttributes->x_tensor_uid());
    EXPECT_FALSE(floatPlanBuilder.isApplicable(graph.getNode(0), tensorMapCopy));
}

TEST(TestGpuRMSNormFwdPlanBuilder, IsNotApplicableForRaggedTensors)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidRMSNormGraph();

    const GpuRMSNormFwdPlanBuilder patient;

    const auto denseWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());
    ASSERT_TRUE(patient.isApplicable(denseWrap.getNode(0), denseWrap.getTensorMap()));

    auto ragged = markFirstTensorRagged(builder.GetBufferPointer());
    const auto raggedWrap
        = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(ragged.data(), ragged.size());
    EXPECT_FALSE(patient.isApplicable(raggedWrap.getNode(0), raggedWrap.getTensorMap()));
}

TEST(TestGpuRMSNormFwdPlanBuilder, BuildNodePlanThrowsForWrongAttributesType)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidBatchnormInferenceGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuRMSNormFwdPlanBuilder patient;

    EXPECT_THROW(patient.buildNodePlan(graph, graph.getNode(0)), std::runtime_error);
}

TEST(TestGpuRMSNormFwdPlanBuilder, IsApplicableReturnsFalseForWrongAttributesType)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidBatchnormInferenceGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuRMSNormFwdPlanBuilder patient;

    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
}

TEST(TestGpuRMSNormFwdPlanBuilder, IsApplicableFalseWhenScaleTensorMissing)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidRMSNormGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuRMSNormFwdPlanBuilder patient;

    auto tensorMapCopy = graph.getTensorMap();
    const auto* nodeAttributes = graph.getNode(0).attributes_as_RMSNormAttributes();
    ASSERT_NE(nodeAttributes, nullptr);
    tensorMapCopy.erase(nodeAttributes->scale_tensor_uid());

    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), tensorMapCopy));
}

TEST(TestGpuRMSNormFwdPlanBuilder, IsApplicableReadsDataTypesFromGraph)
{
    // The data types come from the graph, not from the builder: a half input graph is
    // applicable to the same builder as a float one
    const auto builder = hipdnn_test_sdk::utilities::createValidRMSNormGraph(
        {150528, 50176, 224, 1},
        {1, 3, 224, 224},
        hipdnn_flatbuffers_sdk::data_objects::DataType::HALF);
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuRMSNormFwdPlanBuilder patient;

    EXPECT_TRUE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
}

TEST(TestGpuRMSNormFwdPlanBuilder, IsApplicableAcceptsEpsilonTypeDifferentFromComputeType)
{
    // Helper uses float for epsilon type, which differs for double type we've passed for compute
    const auto builder
        = hipdnn_test_sdk::utilities::createValidRMSNormGraph({150528, 50176, 224, 1},
                                                              {1, 3, 224, 224},
                                                              DataType::FLOAT, // input
                                                              DataType::DOUBLE // compute
        );

    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuRMSNormFwdPlanBuilder planBuilder;

    EXPECT_TRUE(planBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()));
}

TEST(TestGpuRMSNormFwdPlanBuilder, IsApplicableTrueWhenEpsilonIsRuntimePassByValue)
{
    const auto baseBuilder = hipdnn_test_sdk::utilities::createValidRMSNormGraph();
    const auto graphT = UnPackGraph(baseBuilder.GetBufferPointer());
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper baseGraph(
        baseBuilder.GetBufferPointer(), baseBuilder.GetSize());
    const auto* attrs = baseGraph.getNode(0).attributes_as_RMSNormAttributes();
    ASSERT_NE(attrs, nullptr);

    for(const auto& tensor : graphT->tensors)
    {
        if(tensor->uid == attrs->epsilon_tensor_uid())
        {
            tensor->value = {};
            tensor->is_runtime_pass_by_value = true;
        }
    }

    flatbuffers::FlatBufferBuilder pbvBuilder;
    pbvBuilder.Finish(Graph::Pack(pbvBuilder, graphT.get()));
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper pbvGraph(
        pbvBuilder.GetBufferPointer(), pbvBuilder.GetSize());

    const GpuRMSNormFwdPlanBuilder planBuilder;
    EXPECT_TRUE(planBuilder.isApplicable(pbvGraph.getNode(0), pbvGraph.getTensorMap()));
}

TEST(TestGpuRMSNormFwdPlanBuilder, IsApplicableFalseWhenEpsilonIsUnsupportedPassByValueType)
{
    const auto baseBuilder = hipdnn_test_sdk::utilities::createValidRMSNormGraph();
    const auto graphT = UnPackGraph(baseBuilder.GetBufferPointer());
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper baseGraph(
        baseBuilder.GetBufferPointer(), baseBuilder.GetSize());
    const auto* attrs = baseGraph.getNode(0).attributes_as_RMSNormAttributes();
    ASSERT_NE(attrs, nullptr);

    for(const auto& tensor : graphT->tensors)
    {
        if(tensor->uid == attrs->epsilon_tensor_uid())
        {
            tensor->data_type = DataType::INT8;
            tensor->value = {};
            tensor->is_runtime_pass_by_value = true;
        }
    }

    flatbuffers::FlatBufferBuilder badBuilder;
    badBuilder.Finish(Graph::Pack(badBuilder, graphT.get()));
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper badGraph(
        badBuilder.GetBufferPointer(), badBuilder.GetSize());

    const GpuRMSNormFwdPlanBuilder planBuilder;
    EXPECT_FALSE(planBuilder.isApplicable(badGraph.getNode(0), badGraph.getTensorMap()));
}

TEST(TestGpuRMSNormFwdPlanBuilder, IsApplicableFalseWhenNonScalarOperandIsPassByValue)
{
    const auto baseBuilder = hipdnn_test_sdk::utilities::createValidRMSNormGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper baseGraph(
        baseBuilder.GetBufferPointer(), baseBuilder.GetSize());
    const auto* attrs = baseGraph.getNode(0).attributes_as_RMSNormAttributes();
    ASSERT_NE(attrs, nullptr);

    const GpuRMSNormFwdPlanBuilder planBuilder;
    for(const int64_t uid :
        {attrs->x_tensor_uid(), attrs->scale_tensor_uid(), attrs->y_tensor_uid()})
    {
        const auto runtimeGraphT = UnPackGraph(baseBuilder.GetBufferPointer());
        for(const auto& tensor : runtimeGraphT->tensors)
        {
            if(tensor->uid == uid)
            {
                tensor->is_runtime_pass_by_value = true;
            }
        }
        flatbuffers::FlatBufferBuilder runtimeBuilder;
        runtimeBuilder.Finish(Graph::Pack(runtimeBuilder, runtimeGraphT.get()));
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper runtimeGraph(
            runtimeBuilder.GetBufferPointer(), runtimeBuilder.GetSize());
        EXPECT_FALSE(planBuilder.isApplicable(runtimeGraph.getNode(0), runtimeGraph.getTensorMap()))
            << "uid=" << uid;

        const auto bakedGraphT = UnPackGraph(baseBuilder.GetBufferPointer());
        for(const auto& tensor : bakedGraphT->tensors)
        {
            if(tensor->uid == uid)
            {
                tensor->value.Set(Float32Value(1.0f));
            }
        }
        flatbuffers::FlatBufferBuilder bakedBuilder;
        bakedBuilder.Finish(Graph::Pack(bakedBuilder, bakedGraphT.get()));
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper bakedGraph(
            bakedBuilder.GetBufferPointer(), bakedBuilder.GetSize());
        EXPECT_FALSE(planBuilder.isApplicable(bakedGraph.getNode(0), bakedGraph.getTensorMap()))
            << "baked uid=" << uid;
    }
}

TEST(TestGpuRMSNormFwdPlanBuilder, IsNotApplicableForInvalidRankOrShapes)
{
    const auto baseBuilder = hipdnn_test_sdk::utilities::createValidRMSNormGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper baseGraph(
        baseBuilder.GetBufferPointer(), baseBuilder.GetSize());
    const auto* attrs = baseGraph.getNode(0).attributes_as_RMSNormAttributes();
    ASSERT_NE(attrs, nullptr);

    const GpuRMSNormFwdPlanBuilder planBuilder;

    // Rank 1 input
    {
        const auto graphT = UnPackGraph(baseBuilder.GetBufferPointer());
        for(const auto& tensor : graphT->tensors)
        {
            if(tensor->uid != attrs->epsilon_tensor_uid())
            {
                tensor->dims = {8};
                tensor->strides = {1};
            }
        }
        flatbuffers::FlatBufferBuilder b;
        b.Finish(Graph::Pack(b, graphT.get()));
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper g(b.GetBufferPointer(),
                                                                           b.GetSize());
        EXPECT_FALSE(planBuilder.isApplicable(g.getNode(0), g.getTensorMap()));
    }

    // Leading dim of scale != 1
    {
        const auto graphT = UnPackGraph(baseBuilder.GetBufferPointer());
        for(const auto& tensor : graphT->tensors)
        {
            if(tensor->uid == attrs->scale_tensor_uid())
            {
                tensor->dims[0] = 2;
            }
        }
        flatbuffers::FlatBufferBuilder b;
        b.Finish(Graph::Pack(b, graphT.get()));
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper g(b.GetBufferPointer(),
                                                                           b.GetSize());
        EXPECT_FALSE(planBuilder.isApplicable(g.getNode(0), g.getTensorMap()));
    }
}

// =============================================================
// Test GpuRMSNormBwdPlan
// =============================================================

TEST(TestGpuRMSNormBwdPlanBuilder, PlanConstruction)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidRMSNormBwdGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuRMSNormBwdPlanBuilder patient;

    const auto builtPlan = patient.buildNodePlan(graph, graph.getNode(0));

    const bool result = dynamic_cast<GpuRMSNormBwdPlan*>(builtPlan.get()) != nullptr;
    EXPECT_TRUE(result);
}

TEST(TestGpuRMSNormBwdPlanBuilder, IsApplicable)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidRMSNormBwdGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuRMSNormBwdPlanBuilder floatPlanBuilder;
    EXPECT_TRUE(floatPlanBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()));

    // Missing input tensor must make the plan inapplicable
    auto tensorMapCopy = graph.getTensorMap();
    const auto* nodeAttributes = graph.getNode(0).attributes_as_RMSNormBackwardAttributes();
    EXPECT_NE(nodeAttributes, nullptr);
    tensorMapCopy.erase(nodeAttributes->dy_tensor_uid());
    EXPECT_FALSE(floatPlanBuilder.isApplicable(graph.getNode(0), tensorMapCopy));
}

TEST(TestGpuRMSNormBwdPlanBuilder, IsNotApplicableForRaggedTensors)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidRMSNormBwdGraph();

    const GpuRMSNormBwdPlanBuilder patient;

    const auto denseWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());
    ASSERT_TRUE(patient.isApplicable(denseWrap.getNode(0), denseWrap.getTensorMap()));

    auto ragged = markFirstTensorRagged(builder.GetBufferPointer());
    const auto raggedWrap
        = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(ragged.data(), ragged.size());
    EXPECT_FALSE(patient.isApplicable(raggedWrap.getNode(0), raggedWrap.getTensorMap()));
}

TEST(TestGpuRMSNormBwdPlanBuilder, BuildNodePlanThrowsForWrongAttributesType)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidBatchnormInferenceGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuRMSNormBwdPlanBuilder patient;

    EXPECT_THROW(patient.buildNodePlan(graph, graph.getNode(0)), std::runtime_error);
}

TEST(TestGpuRMSNormBwdPlanBuilder, IsApplicableReturnsFalseForWrongAttributesType)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidBatchnormInferenceGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuRMSNormBwdPlanBuilder patient;

    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
}

TEST(TestGpuRMSNormBwdPlanBuilder, IsApplicableFalseWhenInputTensorMissing)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidRMSNormBwdGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuRMSNormBwdPlanBuilder patient;

    auto tensorMapCopy = graph.getTensorMap();
    const auto* nodeAttributes = graph.getNode(0).attributes_as_RMSNormBackwardAttributes();
    ASSERT_NE(nodeAttributes, nullptr);
    tensorMapCopy.erase(nodeAttributes->x_tensor_uid());

    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), tensorMapCopy));
}

TEST(TestGpuRMSNormBwdPlanBuilder, IsApplicableReadsDataTypesFromGraph)
{
    // The data types come from the graph, not from the builder: a half dy, x and dx graph is
    // applicable to the same builder as a float one
    const auto builder = hipdnn_test_sdk::utilities::createValidRMSNormBwdGraph(
        {150528, 50176, 224, 1},
        {1, 3, 224, 224},
        false,
        hipdnn_flatbuffers_sdk::data_objects::DataType::HALF);
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuRMSNormBwdPlanBuilder patient;

    EXPECT_TRUE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
}

TEST(TestGpuRMSNormBwdPlanBuilder, IsApplicableFalseWhenInvRmsTensorMissing)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidRMSNormBwdGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuRMSNormBwdPlanBuilder patient;

    auto tensorMapCopy = graph.getTensorMap();
    const auto* nodeAttributes = graph.getNode(0).attributes_as_RMSNormBackwardAttributes();
    ASSERT_NE(nodeAttributes, nullptr);
    tensorMapCopy.erase(nodeAttributes->inv_rms_tensor_uid());

    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), tensorMapCopy));
}

TEST(TestGpuRMSNormBwdPlanBuilder, BuildNodePlanSucceedsWithOptionalDbias)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidRMSNormBwdGraph(
        {150528, 50176, 224, 1}, {1, 3, 224, 224}, true);
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuRMSNormBwdPlanBuilder patient;

    const auto builtPlan = patient.buildNodePlan(graph, graph.getNode(0));
    const bool result = dynamic_cast<GpuRMSNormBwdPlan*>(builtPlan.get()) != nullptr;
    EXPECT_TRUE(result);
}

TEST(TestGpuRMSNormBwdPlanBuilder, IsApplicableFalseWhenNonScalarOperandIsPassByValue)
{
    const auto baseBuilder = hipdnn_test_sdk::utilities::createValidRMSNormBwdGraph(
        {150528, 50176, 224, 1}, {1, 3, 224, 224}, true);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper baseGraph(
        baseBuilder.GetBufferPointer(), baseBuilder.GetSize());
    const auto* attrs = baseGraph.getNode(0).attributes_as_RMSNormBackwardAttributes();
    ASSERT_NE(attrs, nullptr);

    const GpuRMSNormBwdPlanBuilder planBuilder;
    for(const int64_t uid : {attrs->dy_tensor_uid(),
                             attrs->x_tensor_uid(),
                             attrs->scale_tensor_uid(),
                             attrs->inv_rms_tensor_uid(),
                             attrs->dx_tensor_uid(),
                             attrs->dscale_tensor_uid(),
                             attrs->dbias_tensor_uid().value()})
    {
        const auto runtimeGraphT = UnPackGraph(baseBuilder.GetBufferPointer());
        for(const auto& tensor : runtimeGraphT->tensors)
        {
            if(tensor->uid == uid)
            {
                tensor->is_runtime_pass_by_value = true;
            }
        }
        flatbuffers::FlatBufferBuilder runtimeBuilder;
        runtimeBuilder.Finish(Graph::Pack(runtimeBuilder, runtimeGraphT.get()));
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper runtimeGraph(
            runtimeBuilder.GetBufferPointer(), runtimeBuilder.GetSize());
        EXPECT_FALSE(planBuilder.isApplicable(runtimeGraph.getNode(0), runtimeGraph.getTensorMap()))
            << "uid=" << uid;
    }
}

namespace
{
template <typename XType, typename ScaleType, typename YType, typename ComputeType>
void runFwdPlanExecuteVsCpuRef(const std::vector<int64_t>& ioDims,
                               const TensorLayout& layout,
                               float tolerance,
                               DataType epsilonDataType = DataType::UNSET)
{
    const auto ioStrides = generateStrides(ioDims, layout.strideOrder);

    constexpr int64_t X_UID = 1;
    constexpr int64_t Y_UID = 2;
    constexpr int64_t SCALE_UID = 3;
    constexpr int64_t EPSILON_UID = 4;
    const auto xDataType = nativeTypeToDataType<XType>();
    const auto yDataType = nativeTypeToDataType<YType>();
    const auto scaleDataType = nativeTypeToDataType<ScaleType>();
    const auto computeDataType = nativeTypeToDataType<ComputeType>();
    if(epsilonDataType == DataType::UNSET)
    {
        epsilonDataType = computeDataType;
    }

    flatbuffers::FlatBufferBuilder builder;
    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensorAttributes;

    std::vector<int64_t> derivedDims(ioDims);
    derivedDims[0] = 1; // Normalize bias/scale on first axis

    const std::vector<int64_t> derivedStrides = hipdnn_data_sdk::utilities::generateStrides(
        derivedDims, hipdnn_data_sdk::utilities::extractStrideOrder(ioStrides));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, X_UID, "x", xDataType, &ioStrides, &ioDims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, Y_UID, "y", yDataType, &ioStrides, &ioDims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, SCALE_UID, "scale", scaleDataType, &derivedStrides, &derivedDims));

    tensorAttributes.push_back(
        createScalarTensorAttributes(builder, EPSILON_UID, 1e-5, epsilonDataType, "epsilon"));

    const auto rmsnormAttributes
        = hipdnn_flatbuffers_sdk::data_objects::CreateRMSNormAttributes(builder,
                                                                        X_UID, // x uid
                                                                        SCALE_UID, // scale uid
                                                                        EPSILON_UID, // epsilon uid
                                                                        Y_UID // y uid
        );

    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;
    const auto node = hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "rmsnorm",
        computeDataType,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::RMSNormAttributes,
        rmsnormAttributes.Union());
    nodes.push_back(node);

    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builder,
        "test",
        computeDataType,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &tensorAttributes,
        &nodes);
    builder.Finish(graphOffset);

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto* nodeAttributes = graph.getNode(0).attributes_as_RMSNormAttributes();
    ASSERT_NE(nodeAttributes, nullptr);
    const auto& tensorMap = graph.getTensorMap();

    GpuRMSNormFwdParams params(*tensorMap.at(nodeAttributes->x_tensor_uid()),
                               *tensorMap.at(nodeAttributes->scale_tensor_uid()),
                               *tensorMap.at(nodeAttributes->y_tensor_uid()),
                               *tensorMap.at(nodeAttributes->epsilon_tensor_uid()),
                               nullptr,
                               nullptr,
                               computeDataType);

    GpuRMSNormFwdPlan gpuPlan(std::move(params));

    Tensor<XType> xTensor(ioDims, ioStrides);
    Tensor<ScaleType> scaleTensor(derivedDims, derivedStrides);
    Tensor<YType> cpuY(ioDims, ioStrides);
    Tensor<YType> gpuY(ioDims, ioStrides);

    constexpr unsigned int SEED = 42;
    fillWithRandomValues(xTensor, static_cast<XType>(-1.0f), static_cast<XType>(1.0f), SEED);
    fillWithRandomValues(
        scaleTensor, static_cast<ScaleType>(-1.0f), static_cast<ScaleType>(1.0f), SEED + 1);

    std::unordered_map<int64_t, void*> gpuVariantPack;
    gpuVariantPack[nodeAttributes->x_tensor_uid()] = xTensor.rawDeviceData();
    gpuVariantPack[nodeAttributes->scale_tensor_uid()] = scaleTensor.rawDeviceData();
    gpuVariantPack[nodeAttributes->y_tensor_uid()] = gpuY.rawDeviceData();
    gpuPlan.execute(gpuVariantPack);
    gpuY.markDeviceModified();

    std::unordered_map<int64_t, void*> cpuVariantPack;
    cpuVariantPack[nodeAttributes->x_tensor_uid()] = xTensor.rawHostData();
    cpuVariantPack[nodeAttributes->scale_tensor_uid()] = scaleTensor.rawHostData();
    cpuVariantPack[nodeAttributes->y_tensor_uid()] = cpuY.rawHostData();

    hipdnn_integration_tests::CpuReferenceGraphExecutorAdapter cpuExecutor;
    cpuExecutor.execute(builder.GetBufferPointer(), builder.GetSize(), cpuVariantPack);
    cpuY.markHostModified();

    const auto* cpuYData = static_cast<const YType*>(cpuY.rawHostData());
    const auto* gpuYData = static_cast<const YType*>(gpuY.rawHostData());
    for(size_t i = 0; i < cpuY.elementCount(); ++i)
    {
        EXPECT_NEAR(static_cast<float>(gpuYData[i]), static_cast<float>(cpuYData[i]), tolerance)
            << "Mismatch in y at index " << i;
    }
}

template <typename GradOutputType,
          typename InputType,
          typename ScaleType,
          typename GradInputType,
          typename ComputeType>
void runBwdPlanExecuteVsCpuRef(const std::vector<int64_t>& ioDims,
                               const TensorLayout& layout,
                               float tolerance)
{
    std::vector<int64_t> derivedDims(ioDims);
    derivedDims[0] = 1; // Normalize bias/scale on first axis
    std::vector<int64_t> invRMSDims(ioDims.size(), 1);
    invRMSDims[0] = ioDims[0];

    const auto ioStrides = generateStrides(ioDims, layout.strideOrder);
    const auto derivedStrides = generateStrides(derivedDims, layout.strideOrder);
    const auto invRMSStrides = generateStrides(invRMSDims, layout.strideOrder);

    constexpr int64_t DY_UID = 1;
    constexpr int64_t X_UID = 2;
    constexpr int64_t SCALE_UID = 3;
    constexpr int64_t INV_RMS_UID = 4;
    constexpr int64_t DX_UID = 5;
    constexpr int64_t DSCALE_UID = 6;
    constexpr int64_t DBIAS_UID = 7;

    const auto dyDataType = nativeTypeToDataType<GradOutputType>();
    const auto xDataType = nativeTypeToDataType<InputType>();
    const auto scaleDataType = nativeTypeToDataType<ScaleType>();
    const auto dxDataType = nativeTypeToDataType<GradInputType>();
    const auto computeDataType = nativeTypeToDataType<ComputeType>();

    flatbuffers::FlatBufferBuilder builder;
    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensorAttributes;

    // dy (gradient of output)
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, DY_UID, "dy", dyDataType, &ioStrides, &ioDims));

    // x (original input)
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, X_UID, "x", xDataType, &ioStrides, &ioDims));

    // scale
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, SCALE_UID, "scale", scaleDataType, &derivedStrides, &derivedDims));

    // dx (gradient of input)
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, DX_UID, "dx", dxDataType, &ioStrides, &ioDims));

    // dscale (gradient of scale)
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, DSCALE_UID, "dscale", scaleDataType, &derivedStrides, &derivedDims));

    // inv_rms (inverse RMS from forward pass)
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, INV_RMS_UID, "inv_rms", computeDataType, &invRMSStrides, &invRMSDims));

    // dbias (gradient of bias)
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, DBIAS_UID, "dbias", scaleDataType, &derivedStrides, &derivedDims));

    const auto rmsnormBwdAttributes
        = hipdnn_flatbuffers_sdk::data_objects::CreateRMSNormBackwardAttributes(
            builder,
            DY_UID, // dy uid
            X_UID, // x uid
            SCALE_UID, // scale uid
            INV_RMS_UID, // inv_rms uid
            DX_UID, // dx uid
            DSCALE_UID, // dscale uid
            DBIAS_UID // dbias_uid
        );

    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;
    const auto node = hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "rmsnorm_bwd",
        computeDataType,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::RMSNormBackwardAttributes,
        rmsnormBwdAttributes.Union());
    nodes.push_back(node);

    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builder,
        "test",
        computeDataType,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &tensorAttributes,
        &nodes);
    builder.Finish(graphOffset);

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto* nodeAttributes = graph.getNode(0).attributes_as_RMSNormBackwardAttributes();
    ASSERT_NE(nodeAttributes, nullptr);
    const auto& tensorMap = graph.getTensorMap();

    GpuRMSNormBwdParams params(*tensorMap.at(nodeAttributes->dy_tensor_uid()),
                               *tensorMap.at(nodeAttributes->x_tensor_uid()),
                               *tensorMap.at(nodeAttributes->scale_tensor_uid()),
                               *tensorMap.at(nodeAttributes->inv_rms_tensor_uid()),
                               *tensorMap.at(nodeAttributes->dx_tensor_uid()),
                               *tensorMap.at(nodeAttributes->dscale_tensor_uid()),
                               tensorMap.at(nodeAttributes->dbias_tensor_uid().value()),
                               computeDataType);

    GpuRMSNormBwdPlan gpuPlan(std::move(params));

    // Input tensors
    Tensor<GradOutputType> dyTensor(ioDims, ioStrides);
    Tensor<InputType> xTensor(ioDims, ioStrides);
    Tensor<ScaleType> scaleTensor(derivedDims, derivedStrides);
    Tensor<ComputeType> invRMSTensor(invRMSDims, invRMSStrides);

    // CPU output tensors
    Tensor<GradInputType> dxCpuTensor(ioDims, ioStrides);
    Tensor<ScaleType> dCpuScaleTensor(derivedDims, derivedStrides);
    Tensor<ScaleType> dCpuBiasTensor(derivedDims, derivedStrides);

    // GPU output tensors
    Tensor<GradInputType> dxGpuTensor(ioDims, ioStrides);
    Tensor<ScaleType> dGpuScaleTensor(derivedDims, derivedStrides);
    Tensor<ScaleType> dGpuBiasTensor(derivedDims, derivedStrides);

    unsigned int seed = 42;
    fillWithRandomValues(
        dyTensor, static_cast<GradOutputType>(-1.0f), static_cast<GradOutputType>(1.0f), seed++);
    fillWithRandomValues(
        xTensor, static_cast<InputType>(-1.0f), static_cast<InputType>(1.0f), seed++);
    fillWithRandomValues(
        scaleTensor, static_cast<ScaleType>(-1.0f), static_cast<ScaleType>(1.0f), seed++);
    fillWithRandomValues(
        invRMSTensor, static_cast<ComputeType>(.5f), static_cast<ComputeType>(2.0f), seed++);

    std::unordered_map<int64_t, void*> gpuVariantPack;
    gpuVariantPack[nodeAttributes->dy_tensor_uid()] = dyTensor.rawDeviceData();
    gpuVariantPack[nodeAttributes->x_tensor_uid()] = xTensor.rawDeviceData();
    gpuVariantPack[nodeAttributes->scale_tensor_uid()] = scaleTensor.rawDeviceData();
    gpuVariantPack[nodeAttributes->inv_rms_tensor_uid()] = invRMSTensor.rawDeviceData();
    gpuVariantPack[nodeAttributes->dx_tensor_uid()] = dxGpuTensor.rawDeviceData();
    gpuVariantPack[nodeAttributes->dscale_tensor_uid()] = dGpuScaleTensor.rawDeviceData();
    gpuVariantPack[nodeAttributes->dbias_tensor_uid().value()] = dGpuBiasTensor.rawDeviceData();

    gpuPlan.execute(gpuVariantPack);
    dxGpuTensor.markDeviceModified();
    dGpuScaleTensor.markDeviceModified();
    dGpuBiasTensor.markDeviceModified();

    std::unordered_map<int64_t, void*> cpuVariantPack;
    cpuVariantPack[nodeAttributes->dy_tensor_uid()] = dyTensor.rawHostData();
    cpuVariantPack[nodeAttributes->x_tensor_uid()] = xTensor.rawHostData();
    cpuVariantPack[nodeAttributes->scale_tensor_uid()] = scaleTensor.rawHostData();
    cpuVariantPack[nodeAttributes->inv_rms_tensor_uid()] = invRMSTensor.rawHostData();
    cpuVariantPack[nodeAttributes->dx_tensor_uid()] = dxCpuTensor.rawHostData();
    cpuVariantPack[nodeAttributes->dscale_tensor_uid()] = dCpuScaleTensor.rawHostData();
    cpuVariantPack[nodeAttributes->dbias_tensor_uid().value()] = dCpuBiasTensor.rawHostData();

    hipdnn_integration_tests::CpuReferenceGraphExecutorAdapter cpuExecutor;
    cpuExecutor.execute(builder.GetBufferPointer(), builder.GetSize(), cpuVariantPack);
    dxCpuTensor.markHostModified();
    dCpuScaleTensor.markHostModified();
    dCpuBiasTensor.markHostModified();

    const auto* cpuDXData = static_cast<const GradInputType*>(dxCpuTensor.rawHostData());
    const auto* gpuDXData = static_cast<const GradInputType*>(dxGpuTensor.rawHostData());
    for(size_t i = 0; i < dxCpuTensor.elementCount(); ++i)
    {
        EXPECT_NEAR(static_cast<float>(gpuDXData[i]), static_cast<float>(cpuDXData[i]), tolerance)
            << "Mismatch in dx at index " << i;
    }

    const auto* cpuDScaleData = static_cast<const ScaleType*>(dCpuScaleTensor.rawHostData());
    const auto* gpuDScaleData = static_cast<const ScaleType*>(dGpuScaleTensor.rawHostData());
    for(size_t i = 0; i < dCpuScaleTensor.elementCount(); ++i)
    {
        EXPECT_NEAR(
            static_cast<float>(gpuDScaleData[i]), static_cast<float>(cpuDScaleData[i]), tolerance)
            << "Mismatch in dscale at index " << i;
    }

    const auto* cpuDBiasData = static_cast<const ScaleType*>(dCpuBiasTensor.rawHostData());
    const auto* gpuDBiasData = static_cast<const ScaleType*>(dGpuBiasTensor.rawHostData());
    for(size_t i = 0; i < dCpuBiasTensor.elementCount(); ++i)
    {
        EXPECT_NEAR(
            static_cast<float>(gpuDBiasData[i]), static_cast<float>(cpuDBiasData[i]), tolerance)
            << "Mismatch in dbias at index " << i;
    }
}

} // namespace

// =========================
// FP32 plan execution tests
// =========================

TEST(TestGpuRMSNormFwdPlanDeviceFp32, ExecutePlanNchw)
{
    SKIP_IF_NO_DEVICES();

    runFwdPlanExecuteVsCpuRef<float, float, float, float>(
        {5, 4, 3, 2}, TensorLayout::NCHW, rmsnorm::getTolerance<float>());
}

TEST(TestGpuRMSNormFwdPlanDeviceFp32, ExecutePlanNhwc)
{
    SKIP_IF_NO_DEVICES();

    runFwdPlanExecuteVsCpuRef<float, float, float, float>(
        {5, 4, 3, 2}, TensorLayout::NHWC, rmsnorm::getTolerance<float>());
}

TEST(TestGpuRMSNormFwdPlanDeviceFp32, ExecutePlanWithDoubleEpsilon)
{
    SKIP_IF_NO_DEVICES();

    runFwdPlanExecuteVsCpuRef<float, float, float, float>(
        {5, 4, 3, 2}, TensorLayout::NCHW, rmsnorm::getTolerance<float>(), DataType::DOUBLE);
}

TEST(TestGpuRMSNormBwdPlanDeviceFp32, ExecutePlanNchw)
{
    SKIP_IF_NO_DEVICES();

    runBwdPlanExecuteVsCpuRef<float, float, float, float, float>(
        {5, 4, 3, 2}, TensorLayout::NCHW, rmsnorm::getTolerance<float>());
}

TEST(TestGpuRMSNormBwdPlanDeviceFp32, ExecutePlanNhwc)
{
    SKIP_IF_NO_DEVICES();

    runBwdPlanExecuteVsCpuRef<float, float, float, float, float>(
        {5, 4, 3, 2}, TensorLayout::NHWC, rmsnorm::getTolerance<float>());
}

TEST(TestGpuRMSNormFwdPlanDeviceFp32, ExecutePlanWithRuntimePassByValueEpsilon)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> ioDims = {2, 3, 4, 5};
    const std::vector<int64_t> scaleDims = {1, 3, 4, 5};
    const auto ioStrides = generateStrides(ioDims, TensorLayout::NCHW.strideOrder);
    const auto scaleStrides = generateStrides(scaleDims, TensorLayout::NCHW.strideOrder);
    const std::vector<int64_t> scalarDims = {1};

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(
        CreateTensorAttributesDirect(builder, 1, "x", DataType::FLOAT, &ioStrides, &ioDims));
    tensors.push_back(
        CreateTensorAttributesDirect(builder, 2, "y", DataType::FLOAT, &ioStrides, &ioDims));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, 3, "scale", DataType::FLOAT, &scaleStrides, &scaleDims));
    tensors.push_back(CreateTensorAttributesDirect(builder,
                                                   4,
                                                   "epsilon",
                                                   DataType::FLOAT,
                                                   &scalarDims,
                                                   &scalarDims,
                                                   false,
                                                   TensorValue::NONE,
                                                   0,
                                                   true));

    const auto attrs = CreateRMSNormAttributes(builder, 1, 3, 4, 2);
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(
        builder, "rmsnorm_fwd", DataType::FLOAT, NodeAttributes::RMSNormAttributes, attrs.Union()));
    builder.Finish(CreateGraphDirect(builder,
                                     "rmsnorm_fwd_pbv",
                                     DataType::FLOAT,
                                     DataType::FLOAT,
                                     DataType::FLOAT,
                                     &tensors,
                                     &nodes));

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());
    const GpuRMSNormFwdPlanBuilder planBuilder;
    ASSERT_TRUE(planBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()));
    const auto gpuPlan = planBuilder.buildNodePlan(graph, graph.getNode(0));

    Tensor<float> xTensor(ioDims, ioStrides);
    Tensor<float> scaleTensor(scaleDims, scaleStrides);
    Tensor<float> cpuY(ioDims, ioStrides);
    Tensor<float> gpuY(ioDims, ioStrides);
    float epsilonHost = 0.05f;

    fillWithRandomValues(xTensor, -1.0f, 1.0f, 101);
    fillWithRandomValues(scaleTensor, -1.0f, 1.0f, 102);

    std::unordered_map<int64_t, void*> gpuVariantPack;
    gpuVariantPack[1] = xTensor.rawDeviceData();
    gpuVariantPack[2] = gpuY.rawDeviceData();
    gpuVariantPack[3] = scaleTensor.rawDeviceData();
    gpuVariantPack[4] = &epsilonHost;
    gpuPlan->execute(gpuVariantPack);
    gpuY.markDeviceModified();

    std::unordered_map<int64_t, void*> cpuVariantPack;
    cpuVariantPack[1] = xTensor.rawHostData();
    cpuVariantPack[2] = cpuY.rawHostData();
    cpuVariantPack[3] = scaleTensor.rawHostData();
    cpuVariantPack[4] = &epsilonHost;
    hipdnn_integration_tests::CpuReferenceGraphExecutorAdapter cpuExecutor;
    cpuExecutor.execute(builder.GetBufferPointer(), builder.GetSize(), cpuVariantPack);
    cpuY.markHostModified();

    const auto* cpuYData = static_cast<const float*>(cpuY.rawHostData());
    const auto* gpuYData = static_cast<const float*>(gpuY.rawHostData());
    const float tol = rmsnorm::getTolerance<float>();
    for(size_t i = 0; i < cpuY.elementCount(); ++i)
    {
        EXPECT_NEAR(gpuYData[i], cpuYData[i], tol) << "index=" << i;
    }
}

TEST(TestGpuRMSNormFwdPlanDeviceFp32, ExecutePlan2DAnd6D)
{
    SKIP_IF_NO_DEVICES();

    runFwdPlanExecuteVsCpuRef<float, float, float, float>(
        {4, 16}, TensorLayout{"NC", {1, 0}}, rmsnorm::getTolerance<float>());
    runFwdPlanExecuteVsCpuRef<float, float, float, float>(
        {2, 2, 2, 2, 3, 4}, TensorLayout{"6D", {5, 4, 3, 2, 1, 0}}, rmsnorm::getTolerance<float>());
}

TEST(TestGpuRMSNormBwdPlanDeviceFp32, ExecutePlan2DAnd6D)
{
    SKIP_IF_NO_DEVICES();

    runBwdPlanExecuteVsCpuRef<float, float, float, float, float>(
        {4, 16}, TensorLayout{"NC", {1, 0}}, rmsnorm::getTolerance<float>());
    runBwdPlanExecuteVsCpuRef<float, float, float, float, float>(
        {2, 2, 2, 2, 3, 4}, TensorLayout{"6D", {5, 4, 3, 2, 1, 0}}, rmsnorm::getTolerance<float>());
}
