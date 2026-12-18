// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include "harness/CpuReferenceGraphExecutorAdapter.hpp"
#include "harness/gpu-graph-executor/detail/GpuBatchnormFwdInfPlan.hpp"
#include <hipdnn-gpu-ref/GpuFpReferenceCommon.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/TestTolerances.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_integration_tests::gpu_graph_executor::detail;
using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_gpu_ref::common::gpu_fp_reference_tensor;

namespace
{

flatbuffers::FlatBufferBuilder
    createValidBatchnormInferenceGraph(const int64_t xUid,
                                       const int64_t yUid,
                                       const int64_t scaleUid,
                                       const int64_t biasUid,
                                       const int64_t meanUid,
                                       const int64_t invVarianceUid,
                                       const std::vector<int64_t>& ioDims,
                                       const std::vector<int64_t>& channelOnlyDims,
                                       const std::vector<int64_t>& ioStrides,
                                       const std::vector<int64_t>& channelOnlyStrides,
                                       const DataType ioDataType,
                                       const DataType scaleBiasDataType,
                                       const DataType meanInvVarianceDataType,
                                       const DataType computeDataType)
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
        builder, meanUid, "mean", meanInvVarianceDataType, &channelOnlyStrides, &channelOnlyDims));
    tensors.push_back(CreateTensorAttributesDirect(builder,
                                                   invVarianceUid,
                                                   "variance",
                                                   meanInvVarianceDataType,
                                                   &channelOnlyStrides,
                                                   &channelOnlyDims));

    const auto attrs = CreateBatchnormInferenceAttributes(
        builder, xUid, meanUid, invVarianceUid, scaleUid, biasUid, yUid);
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "batchnormInf_Node",
                                     computeDataType,
                                     NodeAttributes::BatchnormInferenceAttributes,
                                     attrs.Union()));
    const auto graph = CreateGraphDirect(
        builder, "batchnormInf_Graph", computeDataType, ioDataType, ioDataType, &tensors, &nodes);
    builder.Finish(graph);
    return builder;
}

} // namespace

TEST(TestGpuBatchnormFwdInfPlanBuilder, PlanConstruction)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidBatchnormInferenceGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuBatchnormFwdInfPlanBuilder patient;

    const auto builtPlan = patient.buildNodePlan(graph, graph.getNode(0));

    const bool result = dynamic_cast<GpuBatchnormFwdInfPlan*>(builtPlan.get()) != nullptr;
    EXPECT_TRUE(result);
}

TEST(TestGpuBatchnormFwdInfPlanBuilder, IsApplicable)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidBatchnormInferenceGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuBatchnormFwdInfPlanBuilder patient;
    EXPECT_TRUE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));

    // Any reference float storage type is applicable, not only the one the graph was built with.
    const std::vector<int64_t> ioDims = {1, 3, 2, 2};
    const std::vector<int64_t> channelDims = {1, 3, 1, 1};
    const std::vector<int64_t> ioStrides = {12, 4, 2, 1};
    const std::vector<int64_t> channelStrides = {3, 1, 1, 1};
    const auto halfBuilder = createValidBatchnormInferenceGraph(1,
                                                                2,
                                                                3,
                                                                4,
                                                                5,
                                                                6,
                                                                ioDims,
                                                                channelDims,
                                                                ioStrides,
                                                                channelStrides,
                                                                DataType::HALF,
                                                                DataType::HALF,
                                                                DataType::HALF,
                                                                DataType::HALF);
    const auto halfGraph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        halfBuilder.GetBufferPointer(), halfBuilder.GetSize());
    EXPECT_TRUE(patient.isApplicable(halfGraph.getNode(0), halfGraph.getTensorMap()));

    auto tensorMapCopy = graph.getTensorMap();
    const auto* nodeAttributes = graph.getNode(0).attributes_as_BatchnormInferenceAttributes();
    ASSERT_NE(nodeAttributes, nullptr);
    tensorMapCopy.erase(nodeAttributes->x_tensor_uid());
    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), tensorMapCopy));
}

TEST(TestGpuBatchnormFwdInfPlanBuilder, BuildNodePlanThrowsForWrongAttributesType)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidRMSNormGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuBatchnormFwdInfPlanBuilder patient;

    EXPECT_THROW(patient.buildNodePlan(graph, graph.getNode(0)), std::runtime_error);
}

TEST(TestGpuBatchnormFwdInfPlanBuilder, IsApplicableReturnsFalseForWrongAttributesType)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidRMSNormGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuBatchnormFwdInfPlanBuilder patient;

    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
}

// ====================================================
// Templated helper for plan execution vs CPU reference
// ====================================================

namespace
{

template <typename IOType, typename ScaleBiasType, typename MeanVarType, typename ComputeType>
void runPlanExecuteVsCpuRef(const std::vector<int64_t>& dims,
                            const TensorLayout& layout,
                            float tolerance)
{

    const auto ioStrides = generateStrides(dims, layout.strideOrder);
    const auto perChannelDims = getDerivedShape(dims); // {1, C, 1, 1}
    const auto perChannelStrides = generateStrides(perChannelDims, layout.strideOrder);

    const auto ioDataType = nativeTypeToDataType<IOType>();
    const auto scaleBiasDataType = nativeTypeToDataType<ScaleBiasType>();
    const auto meanInvVarianceDataType = nativeTypeToDataType<MeanVarType>();
    const auto computeDataType = nativeTypeToDataType<ComputeType>();

    constexpr int64_t X_UID = 1;
    constexpr int64_t Y_UID = 2;
    constexpr int64_t SCALE_UID = 3;
    constexpr int64_t BIAS_UID = 4;
    constexpr int64_t MEAN_UID = 5;
    constexpr int64_t INV_VARIANCE_UID = 6;

    const auto graphBuilder = createValidBatchnormInferenceGraph(X_UID,
                                                                 Y_UID,
                                                                 SCALE_UID,
                                                                 BIAS_UID,
                                                                 MEAN_UID,
                                                                 INV_VARIANCE_UID,
                                                                 dims,
                                                                 perChannelDims,
                                                                 ioStrides,
                                                                 perChannelStrides,
                                                                 ioDataType,
                                                                 scaleBiasDataType,
                                                                 meanInvVarianceDataType,
                                                                 computeDataType);

    const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        graphBuilder.GetBufferPointer(), graphBuilder.GetSize());

    const auto* nodeAttributes = graphWrap.getNode(0).attributes_as_BatchnormInferenceAttributes();
    const auto& tensorMap = graphWrap.getTensorMap();

    // Construct the GPU plan directly from the tensor attributes
    GpuBatchnormFwdInfParams params(*tensorMap.at(nodeAttributes->x_tensor_uid()),
                                    *tensorMap.at(nodeAttributes->scale_tensor_uid()),
                                    *tensorMap.at(nodeAttributes->bias_tensor_uid()),
                                    *tensorMap.at(nodeAttributes->mean_tensor_uid()),
                                    *tensorMap.at(nodeAttributes->inv_variance_tensor_uid()),
                                    *tensorMap.at(nodeAttributes->y_tensor_uid()),
                                    computeDataType);

    GpuBatchnormFwdInfPlan gpuPlan(std::move(params));

    // Prepare tensors and fill with random data
    Tensor<IOType> xTensor(dims, ioStrides);
    Tensor<IOType> cpuY(dims, ioStrides);
    Tensor<IOType> gpuY(dims, ioStrides);
    Tensor<ScaleBiasType> scaleTensor(perChannelDims, perChannelStrides);
    Tensor<ScaleBiasType> biasTensor(perChannelDims, perChannelStrides);
    Tensor<MeanVarType> meanTensor(perChannelDims, perChannelStrides);
    Tensor<MeanVarType> invVarianceTensor(perChannelDims, perChannelStrides);

    unsigned int seed = 42;
    constexpr float MEAN_RANGE = 0.5f;
    constexpr float SCALE_BIAS_RANGE = 1.0f;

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
        invVarianceTensor, static_cast<MeanVarType>(0.1f), static_cast<MeanVarType>(1.f), seed++);

    // Run the GPU reference executor
    std::unordered_map<int64_t, void*> gpuVariantPack;
    gpuVariantPack[X_UID] = xTensor.rawDeviceData();
    gpuVariantPack[Y_UID] = gpuY.rawDeviceData();
    gpuVariantPack[SCALE_UID] = scaleTensor.rawDeviceData();
    gpuVariantPack[BIAS_UID] = biasTensor.rawDeviceData();
    gpuVariantPack[MEAN_UID] = meanTensor.rawDeviceData();
    gpuVariantPack[INV_VARIANCE_UID] = invVarianceTensor.rawDeviceData();

    gpuPlan.execute(gpuVariantPack);
    gpuY.markDeviceModified();

    // Run the CPU reference executor
    std::unordered_map<int64_t, void*> cpuVariantPack;
    cpuVariantPack[nodeAttributes->x_tensor_uid()] = xTensor.rawHostData();
    cpuVariantPack[nodeAttributes->y_tensor_uid()] = cpuY.rawHostData();
    cpuVariantPack[nodeAttributes->scale_tensor_uid()] = scaleTensor.rawHostData();
    cpuVariantPack[nodeAttributes->bias_tensor_uid()] = biasTensor.rawHostData();
    cpuVariantPack[nodeAttributes->mean_tensor_uid()] = meanTensor.rawHostData();
    cpuVariantPack[nodeAttributes->inv_variance_tensor_uid()] = invVarianceTensor.rawHostData();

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

TEST(TestGpuBatchnormFwdInfPlanDevice, ExecutePlanNchw)
{
    SKIP_IF_NO_DEVICES();

    runPlanExecuteVsCpuRef<float, float, float, float>(
        {2, 3, 4, 4}, TensorLayout::NCHW, batchnorm::getToleranceInference<float>());
}

TEST(TestGpuBatchnormFwdInfPlanDevice, ExecutePlanNhwc)
{
    SKIP_IF_NO_DEVICES();

    runPlanExecuteVsCpuRef<float, float, float, float>(
        {2, 3, 4, 4}, TensorLayout::NHWC, batchnorm::getToleranceInference<float>());
}

// Spatial extents that need more than 65,535 blocks on grid Y (256 positions per block
// channels-first, 128 for two channels channels-last, 1 for 256 channels channels-last), so the
// launch caps grid Y and the kernel loops over the rest. Every element is compared, so a skipped
// position fails.
TEST(TestGpuBatchnormFwdInfPlanDevice, ExecutePlanSpatialAboveGridYCapNcl)
{
    SKIP_IF_NO_DEVICES();

    runPlanExecuteVsCpuRef<float, float, float, float>(
        {1, 1, int64_t{65537} * 256}, TensorLayout::NCL, batchnorm::getToleranceInference<float>());
}

TEST(TestGpuBatchnormFwdInfPlanDevice, ExecutePlanSpatialAboveGridYCapNlc)
{
    SKIP_IF_NO_DEVICES();

    runPlanExecuteVsCpuRef<float, float, float, float>(
        {1, 2, int64_t{65537} * 128}, TensorLayout::NLC, batchnorm::getToleranceInference<float>());
}

// A 256 x 1 block, wider on X than on Y, so a spatial stride built from the wrong block axis fails.
TEST(TestGpuBatchnormFwdInfPlanDevice, ExecutePlanSpatialAboveGridYCapNlcWideBlock)
{
    SKIP_IF_NO_DEVICES();

    runPlanExecuteVsCpuRef<float, float, float, float>(
        {1, 256, 65536}, TensorLayout::NLC, batchnorm::getToleranceInference<float>());
}

// ============================================================================
// Rejection test: data types outside the shared rule
// ============================================================================

TEST(TestGpuBatchnormFwdInfPlanBuilder, IsNotApplicableForTypesOutsideRule)
{
    const std::vector<int64_t> ioDims = {1, 3, 2, 2};
    const std::vector<int64_t> channelDims = {1, 3, 1, 1};
    const std::vector<int64_t> ioStrides = {12, 4, 2, 1};
    const std::vector<int64_t> channelStrides = {3, 1, 1, 1};

    // INT8 tensors are outside acceptsBatchnormInference, so the builder declines cleanly.
    const auto builder = createValidBatchnormInferenceGraph(1,
                                                            2,
                                                            3,
                                                            4,
                                                            5,
                                                            6,
                                                            ioDims,
                                                            channelDims,
                                                            ioStrides,
                                                            channelStrides,
                                                            DataType::INT8,
                                                            DataType::INT8,
                                                            DataType::INT8,
                                                            DataType::FLOAT);
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuBatchnormFwdInfPlanBuilder patient;
    EXPECT_FALSE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
}

TEST(TestGpuBatchnormFwdInfPlanBuilder, IsApplicableFalseWhenTensorIsRagged)
{
    const auto baseBuilder = hipdnn_test_sdk::utilities::createValidBatchnormInferenceGraph();
    const auto graphT = UnPackGraph(baseBuilder.GetBufferPointer());
    ASSERT_FALSE(graphT->tensors.empty());
    graphT->tensors[0]->ragged_offset_tensor_uid = graphT->tensors[0]->uid;

    flatbuffers::FlatBufferBuilder raggedBuilder;
    raggedBuilder.Finish(Graph::Pack(raggedBuilder, graphT.get()));
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper raggedGraph(
        raggedBuilder.GetBufferPointer(), raggedBuilder.GetSize());

    const GpuBatchnormFwdInfPlanBuilder patient;
    EXPECT_FALSE(patient.isApplicable(raggedGraph.getNode(0), raggedGraph.getTensorMap()));
}

TEST(TestGpuBatchnormFwdInfPlanBuilder, IsApplicableFalseWhenNonScalarOperandIsPassByValue)
{
    const auto baseBuilder = hipdnn_test_sdk::utilities::createValidBatchnormInferenceGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper baseGraph(
        baseBuilder.GetBufferPointer(), baseBuilder.GetSize());
    const GpuBatchnormFwdInfPlanBuilder patient;
    ASSERT_TRUE(patient.isApplicable(baseGraph.getNode(0), baseGraph.getTensorMap()));

    // Runtime pass-by-value on any operand must be declined.
    for(size_t i = 0; i < baseGraph.getTensorMap().size(); ++i)
    {
        const auto graphT = UnPackGraph(baseBuilder.GetBufferPointer());
        graphT->tensors[i]->is_runtime_pass_by_value = true;
        flatbuffers::FlatBufferBuilder pbvBuilder;
        pbvBuilder.Finish(Graph::Pack(pbvBuilder, graphT.get()));
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper pbvGraph(
            pbvBuilder.GetBufferPointer(), pbvBuilder.GetSize());

        EXPECT_FALSE(patient.isApplicable(pbvGraph.getNode(0), pbvGraph.getTensorMap()));
    }

    // Baked pass-by-value value != NONE on a non-scalar operand must also be declined.
    const auto bakedGraphT = UnPackGraph(baseBuilder.GetBufferPointer());
    bakedGraphT->tensors[0]->value.Set(Float32Value(1.0f));
    flatbuffers::FlatBufferBuilder bakedBuilder;
    bakedBuilder.Finish(Graph::Pack(bakedBuilder, bakedGraphT.get()));
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper bakedGraph(
        bakedBuilder.GetBufferPointer(), bakedBuilder.GetSize());

    EXPECT_FALSE(patient.isApplicable(bakedGraph.getNode(0), bakedGraph.getTensorMap()));
}

// ============================================================================
// Rejection test: shapes the GPU reference cannot run
// ============================================================================

TEST(TestGpuBatchnormFwdInfPlanBuilder, IsNotApplicableForShapesTheReferenceRejects)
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

    const GpuBatchnormFwdInfPlanBuilder patient;
    for(const auto& shape : shapes)
    {
        const auto builder = createValidBatchnormInferenceGraph(1,
                                                                2,
                                                                3,
                                                                4,
                                                                5,
                                                                6,
                                                                shape.ioDims,
                                                                shape.channelDims,
                                                                shape.ioStrides,
                                                                shape.channelStrides,
                                                                DataType::FLOAT,
                                                                DataType::FLOAT,
                                                                DataType::FLOAT,
                                                                DataType::FLOAT);
        const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(patient.isApplicable(graph.getNode(0), graph.getTensorMap())) << shape.name;
    }

    // Swap one tensor of a valid graph for a rejected one, so the gate must check each tensor
    // under its own uid (y is uid 2, the inverse variance uid 6).
    const std::vector<int64_t> ioDims = {1, 3, 2, 2};
    const std::vector<int64_t> channelDims = {1, 3, 1, 1};
    const std::vector<int64_t> nchwStrides = {12, 4, 2, 1};
    const std::vector<int64_t> nhwcStrides = {12, 1, 6, 3};
    const std::vector<int64_t> channelStrides = {3, 1, 1, 1};
    const auto makeBuilder = [&](const std::vector<int64_t>& ioStrides,
                                 const std::vector<int64_t>& statDims,
                                 const std::vector<int64_t>& statStrides) {
        return createValidBatchnormInferenceGraph(1,
                                                  2,
                                                  3,
                                                  4,
                                                  5,
                                                  6,
                                                  ioDims,
                                                  statDims,
                                                  ioStrides,
                                                  statStrides,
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

    auto perActivationInvVariance = validGraph.getTensorMap();
    perActivationInvVariance[6] = perActivationGraph.getTensorMap().at(6);
    EXPECT_FALSE(patient.isApplicable(validGraph.getNode(0), perActivationInvVariance))
        << "per-activation inverse variance only";
}
