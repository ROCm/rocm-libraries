// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <stdexcept>
#include <unordered_map>

#include "BatchnormFwdTrainGraphTestUtils.hpp"
#include "harness/CpuReferenceGraphExecutorAdapter.hpp"
#include "harness/gpu-graph-executor/detail/GpuBatchnormFwdTrainPlan.hpp"
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/Seeds.hpp>
#include <hipdnn_test_sdk/utilities/TestTolerances.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_integration_tests::gpu_graph_executor::detail;
using namespace hipdnn_integration_tests::test_utils;
using namespace hipdnn_test_sdk::utilities;

TEST(TestGpuBatchnormFwdTrainPlanBuilder, PlanConstruction)
{
    const auto builder = createBatchnormFwdTrainGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuBatchnormFwdTrainPlanBuilder patient;
    const auto builtPlan = patient.buildNodePlan(graph, graph.getNode(0));

    const bool result = dynamic_cast<GpuBatchnormFwdTrainPlan*>(builtPlan.get()) != nullptr;
    EXPECT_TRUE(result);
}

TEST(TestGpuBatchnormFwdTrainPlanBuilder, PlanConstructionWithSaveStatsTensors)
{
    const auto builder = createBatchnormFwdTrainGraph({1, 3, 14, 14}, {588, 196, 14, 1}, true);
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuBatchnormFwdTrainPlanBuilder patient;
    const auto builtPlan = patient.buildNodePlan(graph, graph.getNode(0));

    const bool result = dynamic_cast<GpuBatchnormFwdTrainPlan*>(builtPlan.get()) != nullptr;
    EXPECT_TRUE(result);
}

TEST(TestGpuBatchnormFwdTrainPlanBuilder, PlanConstructionWithRunningStatsTensors)
{
    const auto builder
        = createBatchnormFwdTrainGraph({1, 3, 14, 14}, {588, 196, 14, 1}, false, true);
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuBatchnormFwdTrainPlanBuilder patient;
    const auto builtPlan = patient.buildNodePlan(graph, graph.getNode(0));

    const bool result = dynamic_cast<GpuBatchnormFwdTrainPlan*>(builtPlan.get()) != nullptr;
    EXPECT_TRUE(result);
}

TEST(TestGpuBatchnormFwdTrainPlanBuilder, IsApplicable)
{
    const auto builder = createBatchnormFwdTrainGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuBatchnormFwdTrainPlanBuilder patient;
    EXPECT_TRUE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));

    // Any reference float storage type is applicable, not only the one the graph was built with.
    const auto halfBuilder = createBatchnormFwdTrainGraph({1, 3, 14, 14},
                                                          {588, 196, 14, 1},
                                                          false,
                                                          false,
                                                          DataType::HALF,
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          DataType::HALF,
                                                          DataType::FLOAT);
    const auto halfGraph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        halfBuilder.GetBufferPointer(), halfBuilder.GetSize());
    EXPECT_TRUE(patient.isApplicable(halfGraph.getNode(0), halfGraph.getTensorMap()));

    // Missing input tensor must make the plan inapplicable
    auto tensorMapCopy = graph.getTensorMap();
    const auto* nodeAttributes = graph.getNode(0).attributes_as_BatchnormAttributes();
    ASSERT_NE(nodeAttributes, nullptr);
    tensorMapCopy.erase(nodeAttributes->x_tensor_uid());
    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), tensorMapCopy));
}

TEST(TestGpuBatchnormFwdTrainPlanBuilder, IsApplicableTrueWhenAllStatsPresent)
{
    const auto builder
        = createBatchnormFwdTrainGraph({1, 3, 14, 14}, {588, 196, 14, 1}, true, true);
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuBatchnormFwdTrainPlanBuilder patient;
    EXPECT_TRUE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
}

TEST(TestGpuBatchnormFwdTrainPlanBuilder, IsApplicableFalseWhenInputTypeOutsideRule)
{
    const auto builder = createBatchnormFwdTrainGraph(
        {1, 3, 14, 14}, {588, 196, 14, 1}, false, false, DataType::INT8);
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuBatchnormFwdTrainPlanBuilder patient;

    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
}

TEST(TestGpuBatchnormFwdTrainPlanBuilder, IsApplicableFalseWhenScaleTypeOutsideRule)
{
    const auto builder = createBatchnormFwdTrainGraph(
        {1, 3, 14, 14}, {588, 196, 14, 1}, false, false, DataType::FLOAT, DataType::INT8);
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuBatchnormFwdTrainPlanBuilder patient;

    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
}

TEST(TestGpuBatchnormFwdTrainPlanBuilder, IsApplicableFalseWhenStatisticsTypeOutsideRule)
{
    const auto builder = createBatchnormFwdTrainGraph({1, 3, 14, 14},
                                                      {588, 196, 14, 1},
                                                      false,
                                                      true,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::INT8);
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuBatchnormFwdTrainPlanBuilder patient;

    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
}

TEST(TestGpuBatchnormFwdTrainPlanBuilder, IsApplicableTrueForDoubleCompute)
{
    const auto builder = createBatchnormFwdTrainGraph({1, 3, 14, 14},
                                                      {588, 196, 14, 1},
                                                      false,
                                                      false,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::DOUBLE);
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuBatchnormFwdTrainPlanBuilder patient;

    EXPECT_TRUE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
}

TEST(TestGpuBatchnormFwdTrainPlanBuilder, BuildNodePlanThrowsForMissingMomentumTensor)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidBatchnormFwdTrainingGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuBatchnormFwdTrainPlanBuilder patient;

    EXPECT_THROW(patient.buildNodePlan(graph, graph.getNode(0)), std::runtime_error);
}

TEST(TestGpuBatchnormFwdTrainPlanBuilder, BuildNodePlanThrowsForWrongAttributesType)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidRMSNormGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuBatchnormFwdTrainPlanBuilder patient;

    EXPECT_THROW(patient.buildNodePlan(graph, graph.getNode(0)), std::runtime_error);
}

TEST(TestGpuBatchnormFwdTrainPlanBuilder, IsApplicableReturnsFalseForWrongAttributesType)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidRMSNormGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuBatchnormFwdTrainPlanBuilder patient;

    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
}

TEST(TestGpuBatchnormFwdTrainPlanBuilder, IsApplicableFalseWhenBiasTensorMissing)
{
    const auto builder = createBatchnormFwdTrainGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuBatchnormFwdTrainPlanBuilder patient;

    auto tensorMapCopy = graph.getTensorMap();
    const auto* nodeAttributes = graph.getNode(0).attributes_as_BatchnormAttributes();
    ASSERT_NE(nodeAttributes, nullptr);
    tensorMapCopy.erase(nodeAttributes->bias_tensor_uid());

    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), tensorMapCopy));
}

TEST(TestGpuBatchnormFwdTrainPlanBuilder, IsApplicableFalseWhenOutputTensorMissing)
{
    const auto builder = createBatchnormFwdTrainGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuBatchnormFwdTrainPlanBuilder patient;

    auto tensorMapCopy = graph.getTensorMap();
    const auto* nodeAttributes = graph.getNode(0).attributes_as_BatchnormAttributes();
    ASSERT_NE(nodeAttributes, nullptr);
    tensorMapCopy.erase(nodeAttributes->y_tensor_uid());

    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), tensorMapCopy));
}

TEST(TestGpuBatchnormFwdTrainPlanBuilder, IsApplicableFalseWhenEpsilonTensorMissing)
{
    const auto builder = createBatchnormFwdTrainGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuBatchnormFwdTrainPlanBuilder patient;

    auto tensorMapCopy = graph.getTensorMap();
    const auto* nodeAttributes = graph.getNode(0).attributes_as_BatchnormAttributes();
    ASSERT_NE(nodeAttributes, nullptr);
    tensorMapCopy.erase(nodeAttributes->epsilon_tensor_uid());

    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), tensorMapCopy));
}

TEST(TestGpuBatchnormFwdTrainPlanBuilder, IsApplicableFalseWhenMomentumTensorIsMissing)
{
    const auto builder = createBatchnormFwdTrainGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuBatchnormFwdTrainPlanBuilder patient;

    auto tensorMapCopy = graph.getTensorMap();
    const auto* nodeAttributes = graph.getNode(0).attributes_as_BatchnormAttributes();
    ASSERT_NE(nodeAttributes, nullptr);
    ASSERT_TRUE(nodeAttributes->momentum_tensor_uid().has_value());
    tensorMapCopy.erase(nodeAttributes->momentum_tensor_uid().value());

    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), tensorMapCopy));
}

TEST(TestGpuBatchnormFwdTrainPlanBuilder, IsApplicableFalseWhenNotAllSaveStatsTensorsArePresent)
{
    const auto builder
        = createBatchnormFwdTrainGraph({1, 3, 14, 14}, {588, 196, 14, 1}, true, true);
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuBatchnormFwdTrainPlanBuilder patient;

    const auto* nodeAttributes = graph.getNode(0).attributes_as_BatchnormAttributes();
    ASSERT_NE(nodeAttributes, nullptr);

    auto tensorMapCopy1 = graph.getTensorMap();
    ASSERT_TRUE(nodeAttributes->mean_tensor_uid().has_value());
    tensorMapCopy1.erase(nodeAttributes->mean_tensor_uid().value());
    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), tensorMapCopy1));

    auto tensorMapCopy2 = graph.getTensorMap();
    ASSERT_TRUE(nodeAttributes->inv_variance_tensor_uid().has_value());
    tensorMapCopy2.erase(nodeAttributes->inv_variance_tensor_uid().value());
    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), tensorMapCopy2));
}

TEST(TestGpuBatchnormFwdTrainPlanBuilder, IsApplicableFalseWhenNotAllRunStatsTensorsArePresent)
{
    const auto builder
        = createBatchnormFwdTrainGraph({1, 3, 14, 14}, {588, 196, 14, 1}, false, true);
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuBatchnormFwdTrainPlanBuilder patient;

    const auto* nodeAttributes = graph.getNode(0).attributes_as_BatchnormAttributes();
    ASSERT_NE(nodeAttributes, nullptr);

    auto tensorMapCopy1 = graph.getTensorMap();
    ASSERT_TRUE(nodeAttributes->prev_running_variance_tensor_uid().has_value());
    tensorMapCopy1.erase(nodeAttributes->prev_running_variance_tensor_uid().value());
    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), tensorMapCopy1));

    auto tensorMapCopy2 = graph.getTensorMap();
    ASSERT_TRUE(nodeAttributes->next_running_mean_tensor_uid().has_value());
    tensorMapCopy2.erase(nodeAttributes->next_running_mean_tensor_uid().value());
    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), tensorMapCopy2));

    auto tensorMapCopy3 = graph.getTensorMap();
    ASSERT_TRUE(nodeAttributes->next_running_variance_tensor_uid().has_value());
    tensorMapCopy3.erase(nodeAttributes->next_running_variance_tensor_uid().value());
    ASSERT_TRUE(nodeAttributes->prev_running_mean_tensor_uid().has_value());
    tensorMapCopy3.erase(nodeAttributes->prev_running_mean_tensor_uid().value());
    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), tensorMapCopy3));
}

TEST(TestGpuBatchnormFwdTrainPlanBuilder,
     IsApplicableTrueWhenEpsilonAndMomentumAreRuntimePassByValue)
{
    const auto baseBuilder = createBatchnormFwdTrainGraph();
    const auto graphT = UnPackGraph(baseBuilder.GetBufferPointer());
    for(const auto& tensor : graphT->tensors)
    {
        if(tensor->uid == 5 || tensor->uid == 6)
        {
            tensor->value = {};
            tensor->is_runtime_pass_by_value = true;
        }
    }

    flatbuffers::FlatBufferBuilder pbvBuilder;
    pbvBuilder.Finish(Graph::Pack(pbvBuilder, graphT.get()));
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper pbvGraph(
        pbvBuilder.GetBufferPointer(), pbvBuilder.GetSize());

    const GpuBatchnormFwdTrainPlanBuilder patient;
    EXPECT_TRUE(patient.isApplicable(pbvGraph.getNode(0), pbvGraph.getTensorMap()));
}

TEST(TestGpuBatchnormFwdTrainPlanBuilder, IsApplicableFalseWhenNonScalarOperandIsPassByValue)
{
    const auto baseBuilder
        = createBatchnormFwdTrainGraph({1, 3, 14, 14}, {588, 196, 14, 1}, true, true);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper baseGraph(
        baseBuilder.GetBufferPointer(), baseBuilder.GetSize());
    const GpuBatchnormFwdTrainPlanBuilder patient;
    ASSERT_TRUE(patient.isApplicable(baseGraph.getNode(0), baseGraph.getTensorMap()));

    // Non-scalar operands (all UIDs except epsilon=5 and momentum=6) must be declined if PBV.
    for(const int64_t uid : {1, 2, 3, 4, 7, 8, 9, 10, 11, 12})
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
        EXPECT_FALSE(patient.isApplicable(runtimeGraph.getNode(0), runtimeGraph.getTensorMap()))
            << "uid " << uid;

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
        EXPECT_FALSE(patient.isApplicable(bakedGraph.getNode(0), bakedGraph.getTensorMap()))
            << "baked uid " << uid;
    }
}

TEST(TestGpuBatchnormFwdTrainPlanBuilder, IsApplicableFalseWhenTensorIsRagged)
{
    const auto baseBuilder = createBatchnormFwdTrainGraph();
    const auto graphT = UnPackGraph(baseBuilder.GetBufferPointer());
    ASSERT_FALSE(graphT->tensors.empty());
    graphT->tensors[0]->ragged_offset_tensor_uid = graphT->tensors[0]->uid;

    flatbuffers::FlatBufferBuilder raggedBuilder;
    raggedBuilder.Finish(Graph::Pack(raggedBuilder, graphT.get()));
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper raggedGraph(
        raggedBuilder.GetBufferPointer(), raggedBuilder.GetSize());

    const GpuBatchnormFwdTrainPlanBuilder patient;
    EXPECT_FALSE(patient.isApplicable(raggedGraph.getNode(0), raggedGraph.getTensorMap()));
}

namespace
{

template <typename DType>
void runPlanExecuteVsCpuRef(const std::vector<int64_t>& dims, const TensorLayout& layout)
{
    const auto strides = generateStrides(dims, layout.strideOrder);

    const auto dataType = nativeTypeToDataType<DType>();

    const auto builder = createBatchnormFwdTrainGraph(dims,
                                                      strides,
                                                      true,
                                                      true,
                                                      dataType,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      dataType,
                                                      DataType::FLOAT);

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto* nodeAttributes = graph.getNode(0).attributes_as_BatchnormAttributes();
    ASSERT_NE(nodeAttributes, nullptr);
    const auto& tensorMap = graph.getTensorMap();

    GpuBatchnormFwdTrainParams params(
        *tensorMap.at(nodeAttributes->x_tensor_uid()),
        *tensorMap.at(nodeAttributes->scale_tensor_uid()),
        *tensorMap.at(nodeAttributes->bias_tensor_uid()),
        *tensorMap.at(nodeAttributes->y_tensor_uid()),
        *tensorMap.at(nodeAttributes->epsilon_tensor_uid()),
        *tensorMap.at(nodeAttributes->momentum_tensor_uid().value()),
        tensorMap.at(nodeAttributes->mean_tensor_uid().value()),
        tensorMap.at(nodeAttributes->inv_variance_tensor_uid().value()),
        tensorMap.at(nodeAttributes->prev_running_mean_tensor_uid().value()),
        tensorMap.at(nodeAttributes->prev_running_variance_tensor_uid().value()),
        tensorMap.at(nodeAttributes->next_running_mean_tensor_uid().value()),
        tensorMap.at(nodeAttributes->next_running_variance_tensor_uid().value()),
        DataType::FLOAT);

    GpuBatchnormFwdTrainPlan gpuPlan(std::move(params));

    const auto derivedDims = hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
        tensorMap.at(nodeAttributes->scale_tensor_uid())->dims());
    const auto derivedStrides
        = hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
            tensorMap.at(nodeAttributes->scale_tensor_uid())->strides());
    Tensor<DType> inputTensor(dims, strides);
    Tensor<float> scaleTensor(derivedDims, derivedStrides);
    Tensor<float> biasTensor(derivedDims, derivedStrides);
    Tensor<float> prevRunningMeanTensor(derivedDims, derivedStrides);
    Tensor<float> prevRunningVarianceTensor(derivedDims, derivedStrides);

    Tensor<DType> cpuOutput(dims, strides);
    Tensor<DType> gpuOutput(dims, strides);
    Tensor<float> cpuMean(derivedDims, derivedStrides);
    Tensor<float> gpuMean(derivedDims, derivedStrides);
    Tensor<float> cpuInvVariance(derivedDims, derivedStrides);
    Tensor<float> gpuInvVariance(derivedDims, derivedStrides);
    Tensor<float> cpuNextRunningMean(derivedDims, derivedStrides);
    Tensor<float> gpuNextRunningMean(derivedDims, derivedStrides);
    Tensor<float> cpuNextRunningVariance(derivedDims, derivedStrides);
    Tensor<float> gpuNextRunningVariance(derivedDims, derivedStrides);

    const auto seed = hipdnn_test_sdk::utilities::getGlobalTestSeed();
    inputTensor.fillWithRandomValues(static_cast<DType>(-1.0f), static_cast<DType>(1.0f), seed);
    scaleTensor.fillWithRandomValues(-1.0f, 1.0f, seed + 1);
    biasTensor.fillWithRandomValues(-1.0f, 1.0f, seed + 2);
    prevRunningMeanTensor.fillWithRandomValues(-1.0f, 1.0f, seed + 3);
    prevRunningVarianceTensor.fillWithRandomValues(0.1f, 1.0f, seed + 4);

    std::unordered_map<int64_t, void*> gpuVariantPack;
    gpuVariantPack[nodeAttributes->x_tensor_uid()] = inputTensor.rawDeviceData();
    gpuVariantPack[nodeAttributes->scale_tensor_uid()] = scaleTensor.rawDeviceData();
    gpuVariantPack[nodeAttributes->bias_tensor_uid()] = biasTensor.rawDeviceData();
    gpuVariantPack[nodeAttributes->y_tensor_uid()] = gpuOutput.rawDeviceData();
    gpuVariantPack[nodeAttributes->mean_tensor_uid().value()] = gpuMean.rawDeviceData();
    gpuVariantPack[nodeAttributes->inv_variance_tensor_uid().value()]
        = gpuInvVariance.rawDeviceData();
    gpuVariantPack[nodeAttributes->prev_running_mean_tensor_uid().value()]
        = prevRunningMeanTensor.rawDeviceData();
    gpuVariantPack[nodeAttributes->prev_running_variance_tensor_uid().value()]
        = prevRunningVarianceTensor.rawDeviceData();
    gpuVariantPack[nodeAttributes->next_running_mean_tensor_uid().value()]
        = gpuNextRunningMean.rawDeviceData();
    gpuVariantPack[nodeAttributes->next_running_variance_tensor_uid().value()]
        = gpuNextRunningVariance.rawDeviceData();

    gpuPlan.execute(gpuVariantPack);
    gpuOutput.markDeviceModified();
    gpuMean.markDeviceModified();
    gpuInvVariance.markDeviceModified();
    gpuNextRunningMean.markDeviceModified();
    gpuNextRunningVariance.markDeviceModified();

    std::unordered_map<int64_t, void*> cpuVariantPack;
    cpuVariantPack[nodeAttributes->x_tensor_uid()] = inputTensor.rawHostData();
    cpuVariantPack[nodeAttributes->scale_tensor_uid()] = scaleTensor.rawHostData();
    cpuVariantPack[nodeAttributes->bias_tensor_uid()] = biasTensor.rawHostData();
    cpuVariantPack[nodeAttributes->y_tensor_uid()] = cpuOutput.rawHostData();
    cpuVariantPack[nodeAttributes->mean_tensor_uid().value()] = cpuMean.rawHostData();
    cpuVariantPack[nodeAttributes->inv_variance_tensor_uid().value()]
        = cpuInvVariance.rawHostData();
    cpuVariantPack[nodeAttributes->prev_running_mean_tensor_uid().value()]
        = prevRunningMeanTensor.rawHostData();
    cpuVariantPack[nodeAttributes->prev_running_variance_tensor_uid().value()]
        = prevRunningVarianceTensor.rawHostData();
    cpuVariantPack[nodeAttributes->next_running_mean_tensor_uid().value()]
        = cpuNextRunningMean.rawHostData();
    cpuVariantPack[nodeAttributes->next_running_variance_tensor_uid().value()]
        = cpuNextRunningVariance.rawHostData();

    hipdnn_integration_tests::CpuReferenceGraphExecutorAdapter cpuExecutor;
    cpuExecutor.execute(builder.GetBufferPointer(), builder.GetSize(), cpuVariantPack);
    cpuOutput.markHostModified();
    cpuMean.markHostModified();
    cpuInvVariance.markHostModified();
    cpuNextRunningMean.markHostModified();
    cpuNextRunningVariance.markHostModified();

    const auto* cpuOutputData = static_cast<const DType*>(cpuOutput.rawHostData());
    const auto* gpuOutputData = static_cast<const DType*>(gpuOutput.rawHostData());
    for(size_t i = 0; i < cpuOutput.elementCount(); ++i)
    {
        EXPECT_NEAR(static_cast<float>(gpuOutputData[i]),
                    static_cast<float>(cpuOutputData[i]),
                    batchnorm::getToleranceTraining<DType>())
            << "Mismatch in output Y at index " << i;
    }

    const auto* cpuMeanData = static_cast<const float*>(cpuMean.rawHostData());
    const auto* gpuMeanData = static_cast<const float*>(gpuMean.rawHostData());
    for(size_t i = 0; i < cpuMean.elementCount(); ++i)
    {
        EXPECT_NEAR(static_cast<float>(gpuMeanData[i]),
                    static_cast<float>(cpuMeanData[i]),
                    batchnorm::getToleranceTraining<float>())
            << "Mismatch in mean at index " << i;
    }

    const auto* cpuInvVarianceData = static_cast<const float*>(cpuInvVariance.rawHostData());
    const auto* gpuInvVarianceData = static_cast<const float*>(gpuInvVariance.rawHostData());
    for(size_t i = 0; i < cpuInvVariance.elementCount(); ++i)
    {
        EXPECT_NEAR(static_cast<float>(gpuInvVarianceData[i]),
                    static_cast<float>(cpuInvVarianceData[i]),
                    batchnorm::getToleranceTraining<float>())
            << "Mismatch in inverse variance at index " << i;
    }

    const auto* cpuNextRunningMeanData
        = static_cast<const float*>(cpuNextRunningMean.rawHostData());
    const auto* gpuNextRunningMeanData
        = static_cast<const float*>(gpuNextRunningMean.rawHostData());
    for(size_t i = 0; i < cpuNextRunningMean.elementCount(); ++i)
    {
        EXPECT_NEAR(static_cast<float>(gpuNextRunningMeanData[i]),
                    static_cast<float>(cpuNextRunningMeanData[i]),
                    batchnorm::getToleranceTraining<float>())
            << "Mismatch in next running mean at index " << i;
    }

    const auto* cpuNextRunningVarianceData
        = static_cast<const float*>(cpuNextRunningVariance.rawHostData());
    const auto* gpuNextRunningVarianceData
        = static_cast<const float*>(gpuNextRunningVariance.rawHostData());
    for(size_t i = 0; i < cpuNextRunningVariance.elementCount(); ++i)
    {
        EXPECT_NEAR(static_cast<float>(gpuNextRunningVarianceData[i]),
                    static_cast<float>(cpuNextRunningVarianceData[i]),
                    batchnorm::getToleranceTraining<float>())
            << "Mismatch in next running variance at index " << i;
    }
}

} // namespace

TEST(TestGpuBatchnormFwdTrainPlanDeviceFp32, ExecutePlanNchw)
{
    SKIP_IF_NO_DEVICES();

    runPlanExecuteVsCpuRef<float>({1, 64, 56, 56}, TensorLayout::NCHW);
}

TEST(TestGpuBatchnormFwdTrainPlanDeviceFp32, ExecutePlanNhwc)
{
    SKIP_IF_NO_DEVICES();

    runPlanExecuteVsCpuRef<float>({1, 64, 56, 56}, TensorLayout::NHWC);
}

TEST(TestGpuBatchnormFwdTrainPlanDeviceFp32, ExecutePlanWithRuntimePassByValueEpsilonAndMomentum)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> dims = {2, 3, 8, 8};
    const auto strides = generateStrides(dims, TensorLayout::NCHW.strideOrder);
    const auto baseBuilder = createBatchnormFwdTrainGraph(dims, strides, true, true);
    const auto graphT = UnPackGraph(baseBuilder.GetBufferPointer());
    for(const auto& tensor : graphT->tensors)
    {
        if(tensor->uid == 5 || tensor->uid == 6)
        {
            tensor->value = {};
            tensor->is_runtime_pass_by_value = true;
        }
    }

    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(Graph::Pack(builder, graphT.get()));
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuBatchnormFwdTrainPlanBuilder planBuilder;
    ASSERT_TRUE(planBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()));
    const auto gpuPlan = planBuilder.buildNodePlan(graph, graph.getNode(0));

    const auto* nodeAttributes = graph.getNode(0).attributes_as_BatchnormAttributes();
    ASSERT_NE(nodeAttributes, nullptr);
    const auto& tensorMap = graph.getTensorMap();

    const auto derivedDims = hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
        tensorMap.at(nodeAttributes->scale_tensor_uid())->dims());
    const auto derivedStrides
        = hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
            tensorMap.at(nodeAttributes->scale_tensor_uid())->strides());

    Tensor<float> inputTensor(dims, strides);
    Tensor<float> scaleTensor(derivedDims, derivedStrides);
    Tensor<float> biasTensor(derivedDims, derivedStrides);
    Tensor<float> prevRunningMeanTensor(derivedDims, derivedStrides);
    Tensor<float> prevRunningVarianceTensor(derivedDims, derivedStrides);

    Tensor<float> cpuOutput(dims, strides);
    Tensor<float> gpuOutput(dims, strides);
    Tensor<float> cpuMean(derivedDims, derivedStrides);
    Tensor<float> gpuMean(derivedDims, derivedStrides);
    Tensor<float> cpuInvVariance(derivedDims, derivedStrides);
    Tensor<float> gpuInvVariance(derivedDims, derivedStrides);
    Tensor<float> cpuNextRunningMean(derivedDims, derivedStrides);
    Tensor<float> gpuNextRunningMean(derivedDims, derivedStrides);
    Tensor<float> cpuNextRunningVariance(derivedDims, derivedStrides);
    Tensor<float> gpuNextRunningVariance(derivedDims, derivedStrides);

    const auto seed = hipdnn_test_sdk::utilities::getGlobalTestSeed();
    inputTensor.fillWithRandomValues(-1.0f, 1.0f, seed);
    scaleTensor.fillWithRandomValues(-1.0f, 1.0f, seed + 1);
    biasTensor.fillWithRandomValues(-1.0f, 1.0f, seed + 2);
    prevRunningMeanTensor.fillWithRandomValues(-1.0f, 1.0f, seed + 3);
    prevRunningVarianceTensor.fillWithRandomValues(0.1f, 1.0f, seed + 4);

    float epsilonHost = 0.25f;
    float momentumHost = 0.35f;

    std::unordered_map<int64_t, void*> gpuVariantPack;
    gpuVariantPack[nodeAttributes->x_tensor_uid()] = inputTensor.rawDeviceData();
    gpuVariantPack[nodeAttributes->scale_tensor_uid()] = scaleTensor.rawDeviceData();
    gpuVariantPack[nodeAttributes->bias_tensor_uid()] = biasTensor.rawDeviceData();
    gpuVariantPack[nodeAttributes->y_tensor_uid()] = gpuOutput.rawDeviceData();
    gpuVariantPack[nodeAttributes->epsilon_tensor_uid()] = &epsilonHost;
    gpuVariantPack[nodeAttributes->momentum_tensor_uid().value()] = &momentumHost;
    gpuVariantPack[nodeAttributes->mean_tensor_uid().value()] = gpuMean.rawDeviceData();
    gpuVariantPack[nodeAttributes->inv_variance_tensor_uid().value()]
        = gpuInvVariance.rawDeviceData();
    gpuVariantPack[nodeAttributes->prev_running_mean_tensor_uid().value()]
        = prevRunningMeanTensor.rawDeviceData();
    gpuVariantPack[nodeAttributes->prev_running_variance_tensor_uid().value()]
        = prevRunningVarianceTensor.rawDeviceData();
    gpuVariantPack[nodeAttributes->next_running_mean_tensor_uid().value()]
        = gpuNextRunningMean.rawDeviceData();
    gpuVariantPack[nodeAttributes->next_running_variance_tensor_uid().value()]
        = gpuNextRunningVariance.rawDeviceData();

    gpuPlan->execute(gpuVariantPack);
    gpuOutput.markDeviceModified();
    gpuMean.markDeviceModified();
    gpuInvVariance.markDeviceModified();
    gpuNextRunningMean.markDeviceModified();
    gpuNextRunningVariance.markDeviceModified();

    std::unordered_map<int64_t, void*> cpuVariantPack;
    cpuVariantPack[nodeAttributes->x_tensor_uid()] = inputTensor.rawHostData();
    cpuVariantPack[nodeAttributes->scale_tensor_uid()] = scaleTensor.rawHostData();
    cpuVariantPack[nodeAttributes->bias_tensor_uid()] = biasTensor.rawHostData();
    cpuVariantPack[nodeAttributes->y_tensor_uid()] = cpuOutput.rawHostData();
    cpuVariantPack[nodeAttributes->epsilon_tensor_uid()] = &epsilonHost;
    cpuVariantPack[nodeAttributes->momentum_tensor_uid().value()] = &momentumHost;
    cpuVariantPack[nodeAttributes->mean_tensor_uid().value()] = cpuMean.rawHostData();
    cpuVariantPack[nodeAttributes->inv_variance_tensor_uid().value()]
        = cpuInvVariance.rawHostData();
    cpuVariantPack[nodeAttributes->prev_running_mean_tensor_uid().value()]
        = prevRunningMeanTensor.rawHostData();
    cpuVariantPack[nodeAttributes->prev_running_variance_tensor_uid().value()]
        = prevRunningVarianceTensor.rawHostData();
    cpuVariantPack[nodeAttributes->next_running_mean_tensor_uid().value()]
        = cpuNextRunningMean.rawHostData();
    cpuVariantPack[nodeAttributes->next_running_variance_tensor_uid().value()]
        = cpuNextRunningVariance.rawHostData();

    hipdnn_integration_tests::CpuReferenceGraphExecutorAdapter cpuExecutor;
    cpuExecutor.execute(builder.GetBufferPointer(), builder.GetSize(), cpuVariantPack);
    cpuOutput.markHostModified();
    cpuMean.markHostModified();
    cpuInvVariance.markHostModified();
    cpuNextRunningMean.markHostModified();
    cpuNextRunningVariance.markHostModified();

    const float tolerance = batchnorm::getToleranceTraining<float>();
    const auto* cpuOutputData = static_cast<const float*>(cpuOutput.rawHostData());
    const auto* gpuOutputData = static_cast<const float*>(gpuOutput.rawHostData());
    for(size_t i = 0; i < cpuOutput.elementCount(); ++i)
    {
        EXPECT_NEAR(gpuOutputData[i], cpuOutputData[i], tolerance) << "y[" << i << "]";
    }

    const auto* cpuMeanData = static_cast<const float*>(cpuMean.rawHostData());
    const auto* gpuMeanData = static_cast<const float*>(gpuMean.rawHostData());
    const auto* cpuInvVarData = static_cast<const float*>(cpuInvVariance.rawHostData());
    const auto* gpuInvVarData = static_cast<const float*>(gpuInvVariance.rawHostData());
    const auto* cpuNextRunMeanData = static_cast<const float*>(cpuNextRunningMean.rawHostData());
    const auto* gpuNextRunMeanData = static_cast<const float*>(gpuNextRunningMean.rawHostData());
    const auto* cpuNextRunVarData = static_cast<const float*>(cpuNextRunningVariance.rawHostData());
    const auto* gpuNextRunVarData = static_cast<const float*>(gpuNextRunningVariance.rawHostData());
    for(size_t i = 0; i < cpuMean.elementCount(); ++i)
    {
        EXPECT_NEAR(gpuMeanData[i], cpuMeanData[i], tolerance) << "mean[" << i << "]";
        EXPECT_NEAR(gpuInvVarData[i], cpuInvVarData[i], tolerance) << "invVar[" << i << "]";
        EXPECT_NEAR(gpuNextRunMeanData[i], cpuNextRunMeanData[i], tolerance)
            << "nextRunMean[" << i << "]";
        EXPECT_NEAR(gpuNextRunVarData[i], cpuNextRunVarData[i], tolerance)
            << "nextRunVar[" << i << "]";
    }
}
