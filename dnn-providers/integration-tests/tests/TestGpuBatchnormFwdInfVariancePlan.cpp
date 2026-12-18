// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include "ScalarTestUtils.hpp"
#include "harness/CpuReferenceGraphExecutorAdapter.hpp"
#include <cmath>
#include <cstdint>
#include <hipdnn-gpu-ref/GpuFpReferenceCommon.hpp>
#include <hipdnn_data_sdk/utilities/Constants.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/TestTolerances.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <vector>

#include "harness/gpu-graph-executor/detail/GpuBatchnormFwdInfVariancePlan.hpp"

using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_integration_tests::gpu_graph_executor::detail;
using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_integration_tests::test_utils;
using namespace hipdnn_gpu_ref::common::gpu_fp_reference_tensor;

namespace
{

flatbuffers::FlatBufferBuilder
    createValidBatchnormWithVarianceInferenceGraph(const int64_t xUid,
                                                   const int64_t yUid,
                                                   const int64_t scaleUid,
                                                   const int64_t biasUid,
                                                   const int64_t meanUid,
                                                   const int64_t varianceUid,
                                                   const int64_t epsilonUid,
                                                   const std::vector<int64_t>& ioDims,
                                                   const std::vector<int64_t>& channelOnlyDims,
                                                   const std::vector<int64_t>& ioStrides,
                                                   const std::vector<int64_t>& channelOnlyStrides,
                                                   double epsilon,
                                                   const DataType ioDataType,
                                                   const DataType scaleBiasDataType,
                                                   const DataType meanVarianceDataType,
                                                   const DataType computeDataType,
                                                   const DataType epsilonDataType)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;

    tensors.push_back(
        CreateTensorAttributesDirect(builder, xUid, "x", ioDataType, &ioStrides, &ioDims));
    tensors.push_back(
        CreateTensorAttributesDirect(builder, yUid, "y", ioDataType, &ioStrides, &ioDims));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, scaleUid, "scale", scaleBiasDataType, &channelOnlyStrides, &channelOnlyDims));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, biasUid, "bias", scaleBiasDataType, &channelOnlyStrides, &channelOnlyDims));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, meanUid, "mean", meanVarianceDataType, &channelOnlyStrides, &channelOnlyDims));
    tensors.push_back(CreateTensorAttributesDirect(builder,
                                                   varianceUid,
                                                   "variance",
                                                   meanVarianceDataType,
                                                   &channelOnlyStrides,
                                                   &channelOnlyDims));
    tensors.push_back(
        createScalarTensorAttributes(builder, epsilonUid, epsilon, epsilonDataType, "epsilon"));

    const auto attrs = CreateBatchnormInferenceAttributesVarianceExt(
        builder, xUid, meanUid, varianceUid, scaleUid, biasUid, yUid, epsilonUid);
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "batchnormWithVariance_Node",
                                     computeDataType,
                                     NodeAttributes::BatchnormInferenceAttributesVarianceExt,
                                     attrs.Union()));
    const auto graph = CreateGraphDirect(builder,
                                         "batchnormWithVariance_Graph",
                                         computeDataType,
                                         ioDataType,
                                         ioDataType,
                                         &tensors,
                                         &nodes);
    builder.Finish(graph);
    return builder;
}

flatbuffers::FlatBufferBuilder createBatchnormWithVarianceGraphWithRuntimeEpsilon()
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;

    const std::vector<int64_t> dims = {1, 2, 3, 4};
    const std::vector<int64_t> strides = {24, 12, 4, 1};
    const std::vector<int64_t> perChannelDims = {1, 2, 1, 1};
    const std::vector<int64_t> perChannelStrides = {2, 1, 1, 1};
    const std::vector<int64_t> scalarDims = {1};
    const Float32Value epsilonValue(1e-5f);

    tensors.push_back(
        CreateTensorAttributesDirect(builder, 1, "x", DataType::FLOAT, &strides, &dims));
    tensors.push_back(
        CreateTensorAttributesDirect(builder, 2, "y", DataType::FLOAT, &strides, &dims));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, 3, "scale", DataType::FLOAT, &perChannelStrides, &perChannelDims));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, 4, "bias", DataType::FLOAT, &perChannelStrides, &perChannelDims));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, 5, "mean", DataType::FLOAT, &perChannelStrides, &perChannelDims));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, 6, "variance", DataType::FLOAT, &perChannelStrides, &perChannelDims));
    tensors.push_back(CreateTensorAttributesDirect(builder,
                                                   7,
                                                   "epsilon",
                                                   DataType::FLOAT,
                                                   &scalarDims,
                                                   &scalarDims,
                                                   false,
                                                   TensorValue::Float32Value,
                                                   builder.CreateStruct(epsilonValue).Union(),
                                                   true));

    const auto attrs = CreateBatchnormInferenceAttributesVarianceExt(builder, 1, 5, 6, 3, 4, 2, 7);

    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "batchnormWithVariance",
                                     DataType::FLOAT,
                                     NodeAttributes::BatchnormInferenceAttributesVarianceExt,
                                     attrs.Union()));

    const auto graph = CreateGraphDirect(
        builder, "test", DataType::FLOAT, DataType::HALF, DataType::BFLOAT16, &tensors, &nodes);
    builder.Finish(graph);
    return builder;
}

} // namespace

TEST(TestGpuBatchnormFwdInfVariancePlanBuilder, PlanConstruction)
{
    const auto builder
        = hipdnn_test_sdk::utilities::createValidBatchnormWithVarianceInferenceGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuBatchnormFwdInfVariancePlanBuilder patient;

    const auto builtPlan = patient.buildNodePlan(graph, graph.getNode(0));

    const bool result = dynamic_cast<GpuBatchnormFwdInfVariancePlan*>(builtPlan.get()) != nullptr;
    EXPECT_TRUE(result);
}

TEST(TestGpuBatchnormFwdInfVariancePlanBuilder, IsApplicable)
{
    const auto builder
        = hipdnn_test_sdk::utilities::createValidBatchnormWithVarianceInferenceGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuBatchnormFwdInfVariancePlanBuilder patient;
    EXPECT_TRUE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));

    // Any reference float storage type is applicable, not only the one the graph was built with.
    const std::vector<int64_t> ioDims = {1, 3, 2, 2};
    const std::vector<int64_t> channelDims = {1, 3, 1, 1};
    const std::vector<int64_t> ioStrides = {12, 4, 2, 1};
    const std::vector<int64_t> channelStrides = {3, 1, 1, 1};
    const auto halfBuilder
        = createValidBatchnormWithVarianceInferenceGraph(1,
                                                         2,
                                                         3,
                                                         4,
                                                         5,
                                                         6,
                                                         7,
                                                         ioDims,
                                                         channelDims,
                                                         ioStrides,
                                                         channelStrides,
                                                         BATCHNORM_DEFAULT_EPSILON,
                                                         DataType::HALF,
                                                         DataType::HALF,
                                                         DataType::HALF,
                                                         DataType::HALF,
                                                         DataType::FLOAT);
    const auto halfGraph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        halfBuilder.GetBufferPointer(), halfBuilder.GetSize());
    EXPECT_TRUE(patient.isApplicable(halfGraph.getNode(0), halfGraph.getTensorMap()));

    // Missing input tensor must make the plan inapplicable
    auto tensorMapCopy = graph.getTensorMap();
    const auto* nodeAttributes
        = graph.getNode(0).attributes_as_BatchnormInferenceAttributesVarianceExt();
    EXPECT_NE(nodeAttributes, nullptr);
    tensorMapCopy.erase(nodeAttributes->x_tensor_uid());
    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), tensorMapCopy));
}

TEST(TestGpuBatchnormFwdInfVariancePlanBuilder, BuildNodePlanThrowsForWrongAttributesType)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidRMSNormGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuBatchnormFwdInfVariancePlanBuilder patient;

    EXPECT_THROW(patient.buildNodePlan(graph, graph.getNode(0)), std::runtime_error);
}

TEST(TestGpuBatchnormFwdInfVariancePlanBuilder, IsApplicableReturnsFalseForWrongAttributesType)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidRMSNormGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuBatchnormFwdInfVariancePlanBuilder patient;

    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
}

TEST(TestGpuBatchnormFwdInfVariancePlanBuilder, IsApplicableTrueWhenEpsilonIsRuntimePassByValue)
{
    const auto builder = createBatchnormWithVarianceGraphWithRuntimeEpsilon();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuBatchnormFwdInfVariancePlanBuilder patient;

    EXPECT_TRUE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
}

TEST(TestGpuBatchnormFwdInfVariancePlanBuilder, IsApplicableFalseWhenNonScalarOperandIsPassByValue)
{
    const auto baseBuilder
        = hipdnn_test_sdk::utilities::createValidBatchnormWithVarianceInferenceGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper baseGraph(
        baseBuilder.GetBufferPointer(), baseBuilder.GetSize());
    const auto* nodeAttrs
        = baseGraph.getNode(0).attributes_as_BatchnormInferenceAttributesVarianceExt();
    ASSERT_NE(nodeAttrs, nullptr);

    const GpuBatchnormFwdInfVariancePlanBuilder patient;
    ASSERT_TRUE(patient.isApplicable(baseGraph.getNode(0), baseGraph.getTensorMap()));

    const std::vector<int64_t> nonScalarUids = {nodeAttrs->x_tensor_uid(),
                                                nodeAttrs->scale_tensor_uid(),
                                                nodeAttrs->bias_tensor_uid(),
                                                nodeAttrs->mean_tensor_uid(),
                                                nodeAttrs->variance_tensor_uid(),
                                                nodeAttrs->y_tensor_uid()};

    for(const int64_t uid : nonScalarUids)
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

TEST(TestGpuBatchnormFwdInfVariancePlanBuilder, IsApplicableFalseWhenTensorIsRagged)
{
    const auto baseBuilder
        = hipdnn_test_sdk::utilities::createValidBatchnormWithVarianceInferenceGraph();
    const auto graphT = UnPackGraph(baseBuilder.GetBufferPointer());
    ASSERT_FALSE(graphT->tensors.empty());
    graphT->tensors[0]->ragged_offset_tensor_uid = graphT->tensors[0]->uid;

    flatbuffers::FlatBufferBuilder raggedBuilder;
    raggedBuilder.Finish(Graph::Pack(raggedBuilder, graphT.get()));
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper raggedGraph(
        raggedBuilder.GetBufferPointer(), raggedBuilder.GetSize());

    const GpuBatchnormFwdInfVariancePlanBuilder patient;
    EXPECT_FALSE(patient.isApplicable(raggedGraph.getNode(0), raggedGraph.getTensorMap()));
}

TEST(TestGpuBatchnormFwdInfVariancePlanBuilder,
     IsApplicableFalseWhenEpsilonIsUnsupportedRuntimePassByValueType)
{
    const auto baseBuilder = createBatchnormWithVarianceGraphWithRuntimeEpsilon();
    const auto graphT = UnPackGraph(baseBuilder.GetBufferPointer());
    for(const auto& tensor : graphT->tensors)
    {
        if(tensor->uid == 7)
        {
            tensor->data_type = DataType::INT8;
            tensor->value = {};
            tensor->is_runtime_pass_by_value = true;
        }
    }

    flatbuffers::FlatBufferBuilder badEpsilonBuilder;
    badEpsilonBuilder.Finish(Graph::Pack(badEpsilonBuilder, graphT.get()));
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper badEpsilonGraph(
        badEpsilonBuilder.GetBufferPointer(), badEpsilonBuilder.GetSize());

    const GpuBatchnormFwdInfVariancePlanBuilder patient;
    EXPECT_FALSE(patient.isApplicable(badEpsilonGraph.getNode(0), badEpsilonGraph.getTensorMap()));
}

TEST(TestGpuBatchnormFwdInfVariancePlanBuilder,
     IsApplicableAcceptsEpsilonTypeDifferentFromComputeType)
{
    // Helper uses float for epsilon type, which differs for double type we've passed for compute
    const auto builder = hipdnn_test_sdk::utilities::createValidBatchnormWithVarianceInferenceGraph(
        {150528, 50176, 224, 1},
        {1, 3, 224, 224},
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT, // input
        hipdnn_flatbuffers_sdk::data_objects::DataType::DOUBLE // compute
    );

    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuBatchnormFwdInfVariancePlanBuilder planBuilder;

    EXPECT_TRUE(planBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()));
}

// ====================================================
// Templated helper for plan execution vs CPU reference
// ====================================================

namespace
{

template <typename IOType, typename ScaleBiasType, typename MeanVarType, typename ComputeType>
void runPlanExecuteVsCpuRef(const std::vector<int64_t>& dims,
                            const TensorLayout& layout,
                            float tolerance,
                            DataType epsilonDataType = DataType::UNSET)
{

    const auto ioStrides = generateStrides(dims, layout.strideOrder);
    const auto perChannelDims = getDerivedShape(dims); // {1, C, 1, 1}
    const auto perChannelStrides = generateStrides(perChannelDims, layout.strideOrder);

    const auto ioDataType = nativeTypeToDataType<IOType>();
    const auto scaleBiasDataType = nativeTypeToDataType<ScaleBiasType>();
    const auto meanVarianceDataType = nativeTypeToDataType<MeanVarType>();
    const auto computeDataType = nativeTypeToDataType<ComputeType>();
    if(epsilonDataType == DataType::UNSET)
    {
        epsilonDataType = computeDataType;
    }

    constexpr int64_t X_UID = 1;
    constexpr int64_t Y_UID = 2;
    constexpr int64_t SCALE_UID = 3;
    constexpr int64_t BIAS_UID = 4;
    constexpr int64_t MEAN_UID = 5;
    constexpr int64_t VARIANCE_UID = 6;
    constexpr int64_t EPSILON_UID = 7;

    // NOLINTBEGIN(readability-suspicious-call-argument)
    const auto graphBuilder
        = createValidBatchnormWithVarianceInferenceGraph(X_UID,
                                                         Y_UID,
                                                         SCALE_UID,
                                                         BIAS_UID,
                                                         MEAN_UID,
                                                         VARIANCE_UID,
                                                         EPSILON_UID,
                                                         dims,
                                                         perChannelDims,
                                                         ioStrides,
                                                         perChannelStrides,
                                                         BATCHNORM_DEFAULT_EPSILON,
                                                         ioDataType,
                                                         scaleBiasDataType,
                                                         meanVarianceDataType,
                                                         computeDataType,
                                                         epsilonDataType);
    // NOLINTEND(readability-suspicious-call-argument)

    const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        graphBuilder.GetBufferPointer(), graphBuilder.GetSize());

    const auto* nodeAttributes
        = graphWrap.getNode(0).attributes_as_BatchnormInferenceAttributesVarianceExt();
    const auto& tensorMap = graphWrap.getTensorMap();

    // Construct the GPU plan directly from the tensor attributes
    GpuBatchnormFwdInfVarianceParams params(*tensorMap.at(nodeAttributes->x_tensor_uid()),
                                            *tensorMap.at(nodeAttributes->scale_tensor_uid()),
                                            *tensorMap.at(nodeAttributes->bias_tensor_uid()),
                                            *tensorMap.at(nodeAttributes->mean_tensor_uid()),
                                            *tensorMap.at(nodeAttributes->variance_tensor_uid()),
                                            *tensorMap.at(nodeAttributes->y_tensor_uid()),
                                            *tensorMap.at(nodeAttributes->epsilon_tensor_uid()),
                                            computeDataType);

    GpuBatchnormFwdInfVariancePlan gpuPlan(std::move(params));

    // Prepare tensors and fill with random data
    Tensor<IOType> xTensor(dims, ioStrides);
    Tensor<IOType> cpuY(dims, ioStrides);
    Tensor<IOType> gpuY(dims, ioStrides);
    Tensor<ScaleBiasType> scaleTensor(perChannelDims, perChannelStrides);
    Tensor<ScaleBiasType> biasTensor(perChannelDims, perChannelStrides);
    Tensor<MeanVarType> meanTensor(perChannelDims, perChannelStrides);
    Tensor<MeanVarType> varianceTensor(perChannelDims, perChannelStrides);
    Tensor<ComputeType> epsilonTensor(std::vector<int64_t>{1}, std::vector<int64_t>{1});

    constexpr float MEAN_RANGE = 0.5f;
    constexpr float SCALE_BIAS_RANGE = 1.0f;
    unsigned int seed = 42;
    fillWithRandomValues(xTensor, static_cast<IOType>(-1), static_cast<IOType>(1), seed++);
    fillWithRandomValues(scaleTensor,
                         static_cast<ScaleBiasType>(-SCALE_BIAS_RANGE),
                         static_cast<ScaleBiasType>(SCALE_BIAS_RANGE),
                         seed++);
    fillWithRandomValues(biasTensor,
                         static_cast<ScaleBiasType>(-SCALE_BIAS_RANGE),
                         static_cast<ScaleBiasType>(SCALE_BIAS_RANGE),
                         seed++);
    fillWithRandomValues(meanTensor,
                         static_cast<MeanVarType>(-MEAN_RANGE),
                         static_cast<MeanVarType>(MEAN_RANGE),
                         seed++);
    fillWithRandomValues(
        varianceTensor, static_cast<MeanVarType>(0.1f), static_cast<MeanVarType>(1.f), seed++);
    epsilonTensor.fillWithValue(static_cast<ComputeType>(BATCHNORM_DEFAULT_EPSILON));

    // Run the GPU reference executor
    std::unordered_map<int64_t, void*> gpuVariantPack;
    gpuVariantPack[X_UID] = xTensor.rawDeviceData();
    gpuVariantPack[Y_UID] = gpuY.rawDeviceData();
    gpuVariantPack[SCALE_UID] = scaleTensor.rawDeviceData();
    gpuVariantPack[BIAS_UID] = biasTensor.rawDeviceData();
    gpuVariantPack[MEAN_UID] = meanTensor.rawDeviceData();
    gpuVariantPack[VARIANCE_UID] = varianceTensor.rawDeviceData();
    gpuVariantPack[EPSILON_UID] = epsilonTensor.rawDeviceData();

    gpuPlan.execute(gpuVariantPack);
    gpuY.markDeviceModified();

    // Run the CPU reference executor
    std::unordered_map<int64_t, void*> cpuVariantPack;
    cpuVariantPack[nodeAttributes->x_tensor_uid()] = xTensor.rawHostData();
    cpuVariantPack[nodeAttributes->y_tensor_uid()] = cpuY.rawHostData();
    cpuVariantPack[nodeAttributes->scale_tensor_uid()] = scaleTensor.rawHostData();
    cpuVariantPack[nodeAttributes->bias_tensor_uid()] = biasTensor.rawHostData();
    cpuVariantPack[nodeAttributes->mean_tensor_uid()] = meanTensor.rawHostData();
    cpuVariantPack[nodeAttributes->variance_tensor_uid()] = varianceTensor.rawHostData();
    cpuVariantPack[nodeAttributes->epsilon_tensor_uid()] = epsilonTensor.rawHostData();

    hipdnn_integration_tests::CpuReferenceGraphExecutorAdapter cpuExecutor;
    cpuExecutor.execute(graphBuilder.GetBufferPointer(), graphBuilder.GetSize(), cpuVariantPack);
    cpuY.markHostModified();

    // Compare
    const auto* cpuYData = static_cast<const IOType*>(cpuY.rawHostData());
    const auto* gpuYData = static_cast<const IOType*>(gpuY.rawHostData());
    constexpr size_t MAX_REPORTED_MISMATCHES = 10;
    size_t mismatches = 0;
    for(size_t i = 0; i < cpuY.elementCount(); ++i)
    {
        const auto gpuValue = static_cast<float>(gpuYData[i]);
        const auto cpuValue = static_cast<float>(cpuYData[i]);
        if(!(std::abs(gpuValue - cpuValue) <= tolerance))
        {
            if(mismatches < MAX_REPORTED_MISMATCHES)
            {
                ADD_FAILURE() << "Mismatch in y at index " << i << ": GPU " << gpuValue << ", CPU "
                              << cpuValue;
            }
            ++mismatches;
        }
    }
    EXPECT_EQ(mismatches, 0u) << "of " << cpuY.elementCount() << " elements";
}

} // anonymous namespace

// ============================================================================
// FP32 plan execution tests
// ============================================================================

TEST(TestGpuBatchnormFwdInfVariancePlanDevice, ExecutePlanNchw)
{
    SKIP_IF_NO_DEVICES();

    runPlanExecuteVsCpuRef<float, float, float, float>(
        {2, 3, 4, 4}, TensorLayout::NCHW, batchnorm::getToleranceInferenceWithVariance<float>());
}

TEST(TestGpuBatchnormFwdInfVariancePlanDevice, ExecutePlanNhwc)
{
    SKIP_IF_NO_DEVICES();

    runPlanExecuteVsCpuRef<float, float, float, float>(
        {2, 3, 4, 4}, TensorLayout::NHWC, batchnorm::getToleranceInferenceWithVariance<float>());
}

// More than 65,535 blocks of 256 positions on grid Y, so the kernel loops past the capped grid.
TEST(TestGpuBatchnormFwdInfVariancePlanDevice, ExecutePlanSpatialAboveGridYCap)
{
    SKIP_IF_NO_DEVICES();

    runPlanExecuteVsCpuRef<float, float, float, float>(
        {1, 1, int64_t{65537} * 256},
        TensorLayout::NCL,
        batchnorm::getToleranceInferenceWithVariance<float>());
}

TEST(TestGpuBatchnormFwdInfVariancePlanDevice, ExecutePlanWithDoubleEpsilon)
{
    SKIP_IF_NO_DEVICES();

    runPlanExecuteVsCpuRef<float, float, float, float>(
        {2, 3, 4, 4},
        TensorLayout::NHWC,
        batchnorm::getToleranceInferenceWithVariance<float>(),
        DataType::DOUBLE);
}

TEST(TestGpuBatchnormFwdInfVariancePlanDevice, ExecutePlanWithRuntimePassByValueEpsilon)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> dims = {2, 3, 4, 4};
    const auto ioStrides = generateStrides(dims, TensorLayout::NCHW.strideOrder);
    const auto perChannelDims = getDerivedShape(dims);
    const auto perChannelStrides = generateStrides(perChannelDims, TensorLayout::NCHW.strideOrder);
    const std::vector<int64_t> scalarDims = {1};

    constexpr int64_t X_UID = 1;
    constexpr int64_t Y_UID = 2;
    constexpr int64_t SCALE_UID = 3;
    constexpr int64_t BIAS_UID = 4;
    constexpr int64_t MEAN_UID = 5;
    constexpr int64_t VARIANCE_UID = 6;
    constexpr int64_t EPSILON_UID = 7;

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(
        CreateTensorAttributesDirect(builder, X_UID, "x", DataType::FLOAT, &ioStrides, &dims));
    tensors.push_back(
        CreateTensorAttributesDirect(builder, Y_UID, "y", DataType::FLOAT, &ioStrides, &dims));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, SCALE_UID, "scale", DataType::FLOAT, &perChannelStrides, &perChannelDims));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, BIAS_UID, "bias", DataType::FLOAT, &perChannelStrides, &perChannelDims));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, MEAN_UID, "mean", DataType::FLOAT, &perChannelStrides, &perChannelDims));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, VARIANCE_UID, "variance", DataType::FLOAT, &perChannelStrides, &perChannelDims));
    tensors.push_back(CreateTensorAttributesDirect(builder,
                                                   EPSILON_UID,
                                                   "epsilon",
                                                   DataType::FLOAT,
                                                   &scalarDims,
                                                   &scalarDims,
                                                   false,
                                                   TensorValue::NONE,
                                                   0,
                                                   true));

    const auto attrs = CreateBatchnormInferenceAttributesVarianceExt(
        builder, X_UID, MEAN_UID, VARIANCE_UID, SCALE_UID, BIAS_UID, Y_UID, EPSILON_UID);
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "batchnormWithVariance_Node",
                                     DataType::FLOAT,
                                     NodeAttributes::BatchnormInferenceAttributesVarianceExt,
                                     attrs.Union()));
    const auto graphOffset = CreateGraphDirect(builder,
                                               "batchnormWithVariance_Graph",
                                               DataType::FLOAT,
                                               DataType::FLOAT,
                                               DataType::FLOAT,
                                               &tensors,
                                               &nodes);
    builder.Finish(graphOffset);

    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());
    const GpuBatchnormFwdInfVariancePlanBuilder planBuilder;
    ASSERT_TRUE(planBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()));
    const auto gpuPlan = planBuilder.buildNodePlan(graph, graph.getNode(0));

    Tensor<float> xTensor(dims, ioStrides);
    Tensor<float> cpuY(dims, ioStrides);
    Tensor<float> gpuY(dims, ioStrides);
    Tensor<float> scaleTensor(perChannelDims, perChannelStrides);
    Tensor<float> biasTensor(perChannelDims, perChannelStrides);
    Tensor<float> meanTensor(perChannelDims, perChannelStrides);
    Tensor<float> varianceTensor(perChannelDims, perChannelStrides);
    float epsilonHost = 0.25f;

    unsigned int seed = 101;
    fillWithRandomValues(xTensor, -1.0f, 1.0f, seed++);
    fillWithRandomValues(scaleTensor, -1.0f, 1.0f, seed++);
    fillWithRandomValues(biasTensor, -1.0f, 1.0f, seed++);
    fillWithRandomValues(meanTensor, -0.5f, 0.5f, seed++);
    fillWithRandomValues(varianceTensor, 0.1f, 1.0f, seed++);

    std::unordered_map<int64_t, void*> gpuVariantPack;
    gpuVariantPack[X_UID] = xTensor.rawDeviceData();
    gpuVariantPack[Y_UID] = gpuY.rawDeviceData();
    gpuVariantPack[SCALE_UID] = scaleTensor.rawDeviceData();
    gpuVariantPack[BIAS_UID] = biasTensor.rawDeviceData();
    gpuVariantPack[MEAN_UID] = meanTensor.rawDeviceData();
    gpuVariantPack[VARIANCE_UID] = varianceTensor.rawDeviceData();
    gpuVariantPack[EPSILON_UID] = &epsilonHost;

    gpuPlan->execute(gpuVariantPack);
    gpuY.markDeviceModified();

    std::unordered_map<int64_t, void*> cpuVariantPack;
    cpuVariantPack[X_UID] = xTensor.rawHostData();
    cpuVariantPack[Y_UID] = cpuY.rawHostData();
    cpuVariantPack[SCALE_UID] = scaleTensor.rawHostData();
    cpuVariantPack[BIAS_UID] = biasTensor.rawHostData();
    cpuVariantPack[MEAN_UID] = meanTensor.rawHostData();
    cpuVariantPack[VARIANCE_UID] = varianceTensor.rawHostData();
    cpuVariantPack[EPSILON_UID] = &epsilonHost;

    hipdnn_integration_tests::CpuReferenceGraphExecutorAdapter cpuExecutor;
    cpuExecutor.execute(builder.GetBufferPointer(), builder.GetSize(), cpuVariantPack);
    cpuY.markHostModified();

    const auto* cpuYData = static_cast<const float*>(cpuY.rawHostData());
    const auto* gpuYData = static_cast<const float*>(gpuY.rawHostData());
    const float tolerance = batchnorm::getToleranceInferenceWithVariance<float>();
    for(size_t i = 0; i < cpuY.elementCount(); ++i)
    {
        EXPECT_NEAR(gpuYData[i], cpuYData[i], tolerance) << "Mismatch in y at index " << i;
    }
}

// ============================================================================
// Rejection test: data types outside the shared rule
// ============================================================================

TEST(TestGpuBatchnormFwdInfVariancePlanBuilder, IsNotApplicableForTypesOutsideRule)
{
    const std::vector<int64_t> ioDims = {1, 3, 2, 2};
    const std::vector<int64_t> channelDims = {1, 3, 1, 1};
    const std::vector<int64_t> ioStrides = {12, 4, 2, 1};
    const std::vector<int64_t> channelStrides = {3, 1, 1, 1};

    // INT8 tensors are outside acceptsBatchnormInferenceVariance, so the builder declines cleanly.
    const auto builder = createValidBatchnormWithVarianceInferenceGraph(1,
                                                                        2,
                                                                        3,
                                                                        4,
                                                                        5,
                                                                        6,
                                                                        7,
                                                                        ioDims,
                                                                        channelDims,
                                                                        ioStrides,
                                                                        channelStrides,
                                                                        BATCHNORM_DEFAULT_EPSILON,
                                                                        DataType::INT8,
                                                                        DataType::INT8,
                                                                        DataType::INT8,
                                                                        DataType::FLOAT,
                                                                        DataType::FLOAT);
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuBatchnormFwdInfVariancePlanBuilder patient;
    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
}

// ============================================================================
// Rejection test: shapes the GPU reference cannot run
// ============================================================================

TEST(TestGpuBatchnormFwdInfVariancePlanBuilder, IsNotApplicableForShapesTheReferenceRejects)
{
    struct Shape
    {
        const char* name;
        std::vector<int64_t> ioDims, channelDims, ioStrides, channelStrides;
    };
    const std::vector<Shape> shapes = {
        {"rank 2", {2, 3}, {1, 3}, {3, 1}, {3, 1}},
        {"rank 6",
         {1, 3, 2, 2, 2, 2},
         {1, 3, 1, 1, 1, 1},
         {48, 16, 8, 4, 2, 1},
         {3, 1, 1, 1, 1, 1}},
        {"padded strides", {1, 3, 2, 2}, {1, 3, 1, 1}, {24, 8, 4, 1}, {3, 1, 1, 1}},
        {"per-activation statistics", {1, 3, 2, 2}, {1, 3, 2, 2}, {12, 4, 2, 1}, {12, 4, 2, 1}},
    };

    const GpuBatchnormFwdInfVariancePlanBuilder patient;
    for(const auto& shape : shapes)
    {
        const auto builder
            = createValidBatchnormWithVarianceInferenceGraph(1,
                                                             2,
                                                             3,
                                                             4,
                                                             5,
                                                             6,
                                                             7,
                                                             shape.ioDims,
                                                             shape.channelDims,
                                                             shape.ioStrides,
                                                             shape.channelStrides,
                                                             BATCHNORM_DEFAULT_EPSILON,
                                                             DataType::FLOAT,
                                                             DataType::FLOAT,
                                                             DataType::FLOAT,
                                                             DataType::FLOAT,
                                                             DataType::FLOAT);
        const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(patient.isApplicable(graph.getNode(0), graph.getTensorMap())) << shape.name;
    }

    // Swap one tensor of a valid graph for a rejected one, so the gate must check each tensor
    // under its own uid (y is uid 2, the variance uid 6).
    const std::vector<int64_t> ioDims = {1, 3, 2, 2};
    const std::vector<int64_t> channelDims = {1, 3, 1, 1};
    const std::vector<int64_t> nchwStrides = {12, 4, 2, 1};
    const std::vector<int64_t> nhwcStrides = {12, 1, 6, 3};
    const std::vector<int64_t> channelStrides = {3, 1, 1, 1};
    const auto makeBuilder = [&](const std::vector<int64_t>& ioStrides,
                                 const std::vector<int64_t>& statDims,
                                 const std::vector<int64_t>& statStrides) {
        return createValidBatchnormWithVarianceInferenceGraph(1,
                                                              2,
                                                              3,
                                                              4,
                                                              5,
                                                              6,
                                                              7,
                                                              ioDims,
                                                              statDims,
                                                              ioStrides,
                                                              statStrides,
                                                              BATCHNORM_DEFAULT_EPSILON,
                                                              DataType::FLOAT,
                                                              DataType::FLOAT,
                                                              DataType::FLOAT,
                                                              DataType::FLOAT,
                                                              DataType::FLOAT);
    };
    const auto validBuilder = makeBuilder(nchwStrides, channelDims, channelStrides);
    const auto channelLastBuilder = makeBuilder(nhwcStrides, channelDims, channelStrides);
    const auto perActivationBuilder = makeBuilder(nchwStrides, ioDims, nchwStrides);
    const auto validGraph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        validBuilder.GetBufferPointer(), validBuilder.GetSize());
    const auto channelLastGraph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        channelLastBuilder.GetBufferPointer(), channelLastBuilder.GetSize());
    const auto perActivationGraph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        perActivationBuilder.GetBufferPointer(), perActivationBuilder.GetSize());
    ASSERT_TRUE(patient.isApplicable(validGraph.getNode(0), validGraph.getTensorMap()));

    auto yChannelLast = validGraph.getTensorMap();
    yChannelLast[2] = channelLastGraph.getTensorMap().at(2);
    EXPECT_FALSE(patient.isApplicable(validGraph.getNode(0), yChannelLast))
        << "y channel-last, x channel-first";

    auto perActivationVariance = validGraph.getTensorMap();
    perActivationVariance[6] = perActivationGraph.getTensorMap().at(6);
    EXPECT_FALSE(patient.isApplicable(validGraph.getNode(0), perActivationVariance))
        << "per-activation variance only";
}
