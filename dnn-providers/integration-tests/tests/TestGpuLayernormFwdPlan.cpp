// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <cstdint>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <memory>
#include <stdexcept>
#include <unordered_map>

#include <hip/hip_runtime.h>
#include <hipdnn-gpu-ref/GpuFpReferenceCommon.hpp>
#include <hipdnn_data_sdk/utilities/Constants.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferDatatypeMapping.hpp>
#include <hipdnn_test_sdk/utilities/TestTolerances.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "LayernormFwdGraphTestUtils.hpp"
#include "RaggedGraphTestUtils.hpp"
#include "harness/CpuReferenceGraphExecutorAdapter.hpp"
#include "harness/gpu-graph-executor/detail/GpuLayernormFwdPlan.hpp"
#include <tuple>

using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_flatbuffers_sdk::flatbuffer_utilities;
using namespace hipdnn_integration_tests::test_utils;
using namespace hipdnn_integration_tests::gpu_graph_executor::detail;
using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_gpu_ref::common::gpu_fp_reference_tensor;

TEST(TestGpuLayernormFwdPlanBuilder, PlanConstruction)
{
    constexpr int64_t X_UID = 10;
    constexpr int64_t Y_UID = 11;
    constexpr int64_t SCALE_UID = 12;
    constexpr int64_t BIAS_UID = 13;
    constexpr int64_t EPSILON_UID = 14;
    constexpr int64_t MEAN_UID = 15;
    constexpr int64_t INV_VARIANCE_UID = 16;

    const std::vector<int64_t> ioDims = {2, 3, 4, 5};
    const TensorLayout layout = TensorLayout::NCHW;
    const double epsilon = LAYERNORM_DEFAULT_EPSILON;
    const int64_t normalizedDimCount = 2;

    const auto graphBuilder = createLayernormFwdGraph(X_UID,
                                                      Y_UID,
                                                      SCALE_UID,
                                                      BIAS_UID,
                                                      EPSILON_UID,
                                                      MEAN_UID,
                                                      INV_VARIANCE_UID,
                                                      ioDims,
                                                      layout,
                                                      epsilon,
                                                      normalizedDimCount,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT);

    const auto graphWrapper = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        graphBuilder.GetBufferPointer(), graphBuilder.GetSize());

    const GpuLayernormFwdPlanBuilder planBuilder;

    const auto builtPlan = planBuilder.buildNodePlan(graphWrapper, graphWrapper.getNode(0));

    const bool result = dynamic_cast<GpuLayernormFwdPlan*>(builtPlan.get()) != nullptr;
    EXPECT_TRUE(result);

    // Layernorm fwd builder should not be able to build a batchnorm fwd graph
    const auto batchnormGraphBuilder = createValidBatchnormFwdTrainingGraph();

    const auto batchnormGraphWrapper = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        batchnormGraphBuilder.GetBufferPointer(), batchnormGraphBuilder.GetSize());

    EXPECT_THROW(planBuilder.buildNodePlan(batchnormGraphWrapper, batchnormGraphWrapper.getNode(0)),
                 std::runtime_error);
}

TEST(TestGpuLayernormFwdPlanBuilder, IsApplicable)
{
    constexpr int64_t X_UID = 10;
    constexpr int64_t Y_UID = 11;
    constexpr int64_t SCALE_UID = 12;
    constexpr int64_t BIAS_UID = 13;
    constexpr int64_t EPSILON_UID = 14;
    constexpr int64_t MEAN_UID = 15;
    constexpr int64_t INV_VARIANCE_UID = 16;

    const std::vector<int64_t> ioDims = {2, 3, 4, 5};
    const TensorLayout layout = TensorLayout::NCHW;
    const double epsilon = LAYERNORM_DEFAULT_EPSILON;
    const int64_t normalizedDimCount = 2;

    const auto graphBuilder = createLayernormFwdGraph(X_UID,
                                                      Y_UID,
                                                      SCALE_UID,
                                                      BIAS_UID,
                                                      EPSILON_UID,
                                                      MEAN_UID,
                                                      INV_VARIANCE_UID,
                                                      ioDims,
                                                      layout,
                                                      epsilon,
                                                      normalizedDimCount,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT);

    const auto graphWrapper = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        graphBuilder.GetBufferPointer(), graphBuilder.GetSize());

    const GpuLayernormFwdPlanBuilder floatPlanBuilder;

    EXPECT_TRUE(
        floatPlanBuilder.isApplicable(graphWrapper.getNode(0), graphWrapper.getTensorMap()));

    // The data types are read from the graph, not from the builder: the same builder applies to
    // a graph of other types the rule accepts, and declines one it does not
    const auto createGraph =
        [&](DataType xType, DataType scaleBiasType, DataType statisticsType, DataType computeType) {
            return createLayernormFwdGraph(X_UID,
                                           Y_UID,
                                           SCALE_UID,
                                           BIAS_UID,
                                           EPSILON_UID,
                                           MEAN_UID,
                                           INV_VARIANCE_UID,
                                           ioDims,
                                           layout,
                                           epsilon,
                                           normalizedDimCount,
                                           xType,
                                           xType,
                                           scaleBiasType,
                                           statisticsType,
                                           computeType,
                                           DataType::FLOAT);
        };
    for(const auto& [xType, scaleBiasType, statisticsType, computeType] :
        {std::make_tuple(DataType::HALF, DataType::FLOAT, DataType::FLOAT, DataType::FLOAT),
         std::make_tuple(
             DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16),
         std::make_tuple(DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, DataType::DOUBLE),
         std::make_tuple(DataType::FP8_E4M3, DataType::HALF, DataType::FLOAT, DataType::FLOAT)})
    {
        const auto accepted = createGraph(xType, scaleBiasType, statisticsType, computeType);
        const auto acceptedWrapper = GraphWrapper(accepted.GetBufferPointer(), accepted.GetSize());
        EXPECT_TRUE(floatPlanBuilder.isApplicable(acceptedWrapper.getNode(0),
                                                  acceptedWrapper.getTensorMap()))
            << "x=" << xType << " scaleBias=" << scaleBiasType << " statistics=" << statisticsType
            << " compute=" << computeType;
    }
    for(const auto& [xType, scaleBiasType, statisticsType, computeType] :
        {std::make_tuple(DataType::INT8, DataType::FLOAT, DataType::FLOAT, DataType::FLOAT),
         std::make_tuple(DataType::FLOAT, DataType::INT32, DataType::FLOAT, DataType::FLOAT),
         std::make_tuple(DataType::FLOAT, DataType::FLOAT, DataType::DOUBLE, DataType::FLOAT),
         std::make_tuple(DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, DataType::INT32),
         std::make_tuple(DataType::FLOAT, DataType::FP8_E4M3, DataType::FLOAT, DataType::FLOAT),
         std::make_tuple(DataType::FLOAT, DataType::FLOAT, DataType::FP8_E4M3, DataType::FLOAT)})
    {
        const auto declined = createGraph(xType, scaleBiasType, statisticsType, computeType);
        const auto declinedWrapper = GraphWrapper(declined.GetBufferPointer(), declined.GetSize());
        EXPECT_FALSE(floatPlanBuilder.isApplicable(declinedWrapper.getNode(0),
                                                   declinedWrapper.getTensorMap()))
            << "x=" << xType << " scaleBias=" << scaleBiasType << " statistics=" << statisticsType
            << " compute=" << computeType;
    }

    // Missing tensor should return false
    auto tensorMapCopy = graphWrapper.getTensorMap();
    tensorMapCopy.erase(X_UID);
    EXPECT_FALSE(floatPlanBuilder.isApplicable(graphWrapper.getNode(0), tensorMapCopy));

    // Layernorm fwd builder should not be applicable for a batchnorm fwd graph
    const auto batchnormGraphBuilder = createValidBatchnormFwdTrainingGraph();

    const auto batchnormGraphWrapper = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        batchnormGraphBuilder.GetBufferPointer(), batchnormGraphBuilder.GetSize());

    EXPECT_FALSE(floatPlanBuilder.isApplicable(batchnormGraphWrapper.getNode(0),
                                               batchnormGraphWrapper.getTensorMap()));
}

TEST(TestGpuLayernormFwdPlanBuilder, IsNotApplicableForRaggedTensors)
{
    constexpr int64_t X_UID = 10;
    constexpr int64_t Y_UID = 11;
    constexpr int64_t SCALE_UID = 12;
    constexpr int64_t BIAS_UID = 13;
    constexpr int64_t EPSILON_UID = 14;
    constexpr int64_t MEAN_UID = 15;
    constexpr int64_t INV_VARIANCE_UID = 16;
    const double epsilon = LAYERNORM_DEFAULT_EPSILON;

    const auto graphBuilder = createLayernormFwdGraph(X_UID,
                                                      Y_UID,
                                                      SCALE_UID,
                                                      BIAS_UID,
                                                      EPSILON_UID,
                                                      MEAN_UID,
                                                      INV_VARIANCE_UID,
                                                      {2, 3, 4, 5},
                                                      TensorLayout::NCHW,
                                                      epsilon,
                                                      2,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT);

    const GpuLayernormFwdPlanBuilder floatPlanBuilder;

    const auto denseWrap = GraphWrapper(graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
    ASSERT_TRUE(floatPlanBuilder.isApplicable(denseWrap.getNode(0), denseWrap.getTensorMap()));

    auto ragged = markFirstTensorRagged(graphBuilder.GetBufferPointer());
    const auto raggedWrap = GraphWrapper(ragged.data(), ragged.size());
    EXPECT_FALSE(floatPlanBuilder.isApplicable(raggedWrap.getNode(0), raggedWrap.getTensorMap()));
}

namespace
{

flatbuffers::DetachedBuffer markTensorRuntimePassByValue(const void* graphBuffer, int64_t uid)
{
    const auto graphT = std::unique_ptr<GraphT>(GetGraph(graphBuffer)->UnPack());
    for(const auto& tensor : graphT->tensors)
    {
        if(tensor->uid == uid)
        {
            tensor->is_runtime_pass_by_value = true;
        }
    }

    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(CreateGraph(builder, graphT.get()));
    return builder.Release();
}

} // namespace

TEST(TestGpuLayernormFwdPlanBuilder, IsApplicableTrueWhenEpsilonIsRuntimePassByValue)
{
    constexpr int64_t X_UID = 10;
    constexpr int64_t Y_UID = 11;
    constexpr int64_t SCALE_UID = 12;
    constexpr int64_t BIAS_UID = 13;
    constexpr int64_t EPSILON_UID = 14;
    constexpr int64_t MEAN_UID = 15;
    constexpr int64_t INV_VARIANCE_UID = 16;
    const double epsilon = LAYERNORM_DEFAULT_EPSILON;

    const auto graphBuilder = createLayernormFwdGraph(X_UID,
                                                      Y_UID,
                                                      SCALE_UID,
                                                      BIAS_UID,
                                                      EPSILON_UID,
                                                      MEAN_UID,
                                                      INV_VARIANCE_UID,
                                                      {2, 3, 4, 5},
                                                      TensorLayout::NCHW,
                                                      epsilon,
                                                      2,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT);

    const auto graphT = UnPackGraph(graphBuilder.GetBufferPointer());
    for(const auto& tensor : graphT->tensors)
    {
        if(tensor->uid == EPSILON_UID)
        {
            tensor->value = {};
            tensor->is_runtime_pass_by_value = true;
        }
    }
    flatbuffers::FlatBufferBuilder pbvBuilder;
    pbvBuilder.Finish(Graph::Pack(pbvBuilder, graphT.get()));
    const GraphWrapper pbvWrap(pbvBuilder.GetBufferPointer(), pbvBuilder.GetSize());

    const GpuLayernormFwdPlanBuilder planBuilder;
    EXPECT_TRUE(planBuilder.isApplicable(pbvWrap.getNode(0), pbvWrap.getTensorMap()));
}

TEST(TestGpuLayernormFwdPlanBuilder, IsApplicableFalseWhenEpsilonIsUnsupportedPassByValueType)
{
    constexpr int64_t X_UID = 10;
    constexpr int64_t Y_UID = 11;
    constexpr int64_t SCALE_UID = 12;
    constexpr int64_t BIAS_UID = 13;
    constexpr int64_t EPSILON_UID = 14;
    constexpr int64_t MEAN_UID = 15;
    constexpr int64_t INV_VARIANCE_UID = 16;
    const double epsilon = LAYERNORM_DEFAULT_EPSILON;

    const auto graphBuilder = createLayernormFwdGraph(X_UID,
                                                      Y_UID,
                                                      SCALE_UID,
                                                      BIAS_UID,
                                                      EPSILON_UID,
                                                      MEAN_UID,
                                                      INV_VARIANCE_UID,
                                                      {2, 3, 4, 5},
                                                      TensorLayout::NCHW,
                                                      epsilon,
                                                      2,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT);

    const auto graphT = UnPackGraph(graphBuilder.GetBufferPointer());
    for(const auto& tensor : graphT->tensors)
    {
        if(tensor->uid == EPSILON_UID)
        {
            tensor->data_type = DataType::INT8;
            tensor->value = {};
            tensor->is_runtime_pass_by_value = true;
        }
    }
    flatbuffers::FlatBufferBuilder badBuilder;
    badBuilder.Finish(Graph::Pack(badBuilder, graphT.get()));
    const GraphWrapper badWrap(badBuilder.GetBufferPointer(), badBuilder.GetSize());

    const GpuLayernormFwdPlanBuilder planBuilder;
    EXPECT_FALSE(planBuilder.isApplicable(badWrap.getNode(0), badWrap.getTensorMap()));
}

TEST(TestGpuLayernormFwdPlanBuilder, IsApplicableFalseWhenNonScalarOperandIsPassByValue)
{
    constexpr int64_t X_UID = 10;
    constexpr int64_t Y_UID = 11;
    constexpr int64_t SCALE_UID = 12;
    constexpr int64_t BIAS_UID = 13;
    constexpr int64_t EPSILON_UID = 14;
    constexpr int64_t MEAN_UID = 15;
    constexpr int64_t INV_VARIANCE_UID = 16;
    const double epsilon = LAYERNORM_DEFAULT_EPSILON;

    const auto graphBuilder = createLayernormFwdGraph(X_UID,
                                                      Y_UID,
                                                      SCALE_UID,
                                                      BIAS_UID,
                                                      EPSILON_UID,
                                                      MEAN_UID,
                                                      INV_VARIANCE_UID,
                                                      {2, 3, 4, 5},
                                                      TensorLayout::NCHW,
                                                      epsilon,
                                                      2,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT);

    const GpuLayernormFwdPlanBuilder planBuilder;
    const auto denseWrap = GraphWrapper(graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
    ASSERT_TRUE(planBuilder.isApplicable(denseWrap.getNode(0), denseWrap.getTensorMap()));

    for(const int64_t uid : {X_UID, Y_UID, SCALE_UID, BIAS_UID, MEAN_UID, INV_VARIANCE_UID})
    {
        SCOPED_TRACE(testing::Message() << "uid=" << uid);
        const auto marked = markTensorRuntimePassByValue(graphBuilder.GetBufferPointer(), uid);
        const auto markedWrap = GraphWrapper(marked.data(), marked.size());
        EXPECT_FALSE(planBuilder.isApplicable(markedWrap.getNode(0), markedWrap.getTensorMap()));

        const auto bakedGraphT = UnPackGraph(graphBuilder.GetBufferPointer());
        for(const auto& tensor : bakedGraphT->tensors)
        {
            if(tensor->uid == uid)
            {
                tensor->value.Set(Float32Value(1.0f));
            }
        }
        flatbuffers::FlatBufferBuilder bakedBuilder;
        bakedBuilder.Finish(Graph::Pack(bakedBuilder, bakedGraphT.get()));
        const GraphWrapper bakedWrap(bakedBuilder.GetBufferPointer(), bakedBuilder.GetSize());
        EXPECT_FALSE(planBuilder.isApplicable(bakedWrap.getNode(0), bakedWrap.getTensorMap()));
    }
}

TEST(TestGpuLayernormFwdPlanBuilder, IsNotApplicableForNormalizedDimCountOutOfRange)
{
    constexpr int64_t X_UID = 10;
    constexpr int64_t Y_UID = 11;
    constexpr int64_t SCALE_UID = 12;
    constexpr int64_t BIAS_UID = 13;
    constexpr int64_t EPSILON_UID = 14;

    const double epsilon = LAYERNORM_DEFAULT_EPSILON;
    const GpuLayernormFwdPlanBuilder planBuilder;
    for(const int64_t badNormDimCount : {int64_t{0}, int64_t{5}})
    {
        const auto graphBuilder = createLayernormFwdGraph(X_UID,
                                                          Y_UID,
                                                          SCALE_UID,
                                                          BIAS_UID,
                                                          EPSILON_UID,
                                                          std::nullopt,
                                                          std::nullopt,
                                                          {2, 3, 4, 5},
                                                          TensorLayout::NCHW,
                                                          epsilon,
                                                          badNormDimCount,
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          std::nullopt,
                                                          DataType::FLOAT,
                                                          DataType::FLOAT);
        const GraphWrapper wrap(graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
        EXPECT_FALSE(planBuilder.isApplicable(wrap.getNode(0), wrap.getTensorMap()))
            << "normDimCount=" << badNormDimCount;
    }
}

TEST(TestGpuLayernormFwdPlanBuilder, IsApplicableAcceptsEpsilonTypeDifferentFromComputeType)
{
    constexpr int64_t X_UID = 10;
    constexpr int64_t Y_UID = 11;
    constexpr int64_t SCALE_UID = 12;
    constexpr int64_t BIAS_UID = 13;
    constexpr int64_t EPSILON_UID = 14;
    constexpr int64_t MEAN_UID = 15;
    constexpr int64_t INV_VARIANCE_UID = 16;

    const std::vector<int64_t> ioDims = {2, 3, 4, 5};
    const TensorLayout layout = TensorLayout::NCHW;
    const double epsilon = LAYERNORM_DEFAULT_EPSILON;
    const int64_t normalizedDimCount = 2;

    const auto graphBuilder = createLayernormFwdGraph(X_UID,
                                                      Y_UID,
                                                      SCALE_UID,
                                                      BIAS_UID,
                                                      EPSILON_UID,
                                                      MEAN_UID,
                                                      INV_VARIANCE_UID,
                                                      ioDims,
                                                      layout,
                                                      epsilon,
                                                      normalizedDimCount,
                                                      DataType::FLOAT, // x
                                                      DataType::FLOAT, // y
                                                      DataType::FLOAT, // scale/bias
                                                      DataType::FLOAT, // mean/inv_variance
                                                      DataType::FLOAT, // compute
                                                      DataType::HALF); // epsilon

    const auto graphWrapper = GraphWrapper(graphBuilder.GetBufferPointer(), graphBuilder.GetSize());

    const GpuLayernormFwdPlanBuilder planBuilder;

    EXPECT_TRUE(planBuilder.isApplicable(graphWrapper.getNode(0), graphWrapper.getTensorMap()));
}

// ====================================================
// Templated helper for plan execution vs CPU reference
// ====================================================

namespace
{

template <typename XType,
          typename ScaleBiasType,
          typename MeanInvVarianceType,
          typename YType,
          typename ComputeType>
void runPlanExecuteVsCpuRef(const std::vector<int64_t>& ioDims,
                            const TensorLayout& layout,
                            int64_t normalizedDimCount,
                            float tolerance,
                            DataType epsilonDataType = DataType::UNSET)
{
    const auto normalizedDim = static_cast<int64_t>(ioDims.size()) - normalizedDimCount;

    auto normDims = std::vector<int64_t>(ioDims.size(), 1);
    auto batchDims = std::vector<int64_t>(ioDims.size(), 1);
    for(size_t i = 0; i < ioDims.size(); ++i)
    {
        if(static_cast<int64_t>(i) < normalizedDim)
        {
            batchDims[i] = ioDims[i];
        }
        else
        {
            normDims[i] = ioDims[i];
        }
    }

    const auto ioStrides = generateStrides(ioDims, layout.strideOrder);
    const auto normStrides = generateStrides(normDims, layout.strideOrder);
    const auto batchStrides = generateStrides(batchDims, layout.strideOrder);

    constexpr int64_t X_UID = 1;
    constexpr int64_t Y_UID = 2;
    constexpr int64_t SCALE_UID = 3;
    constexpr int64_t BIAS_UID = 4;
    constexpr int64_t EPSILON_UID = 5;
    constexpr int64_t MEAN_UID = 6;
    constexpr int64_t INV_VARIANCE_UID = 7;

    const auto xDataType = nativeTypeToDataType<XType>();
    const auto yDataType = nativeTypeToDataType<YType>();
    const auto scaleBiasDataType = nativeTypeToDataType<ScaleBiasType>();
    auto meanInvVarianceDataType = nativeTypeToDataType<MeanInvVarianceType>();
    const auto computeDataType = nativeTypeToDataType<ComputeType>();
    if(epsilonDataType == DataType::UNSET)
    {
        epsilonDataType = computeDataType;
    }

    const double epsilon = LAYERNORM_DEFAULT_EPSILON;
    const auto graphBuilder = createLayernormFwdGraph(X_UID,
                                                      Y_UID,
                                                      SCALE_UID,
                                                      BIAS_UID,
                                                      EPSILON_UID,
                                                      MEAN_UID,
                                                      INV_VARIANCE_UID,
                                                      ioDims,
                                                      layout,
                                                      epsilon,
                                                      normalizedDimCount,
                                                      xDataType,
                                                      yDataType,
                                                      scaleBiasDataType,
                                                      meanInvVarianceDataType,
                                                      computeDataType,
                                                      epsilonDataType);

    const GraphWrapper graphWrapper(graphBuilder.GetBufferPointer(), graphBuilder.GetSize());

    const auto* nodeAttributes = graphWrapper.getNode(0).attributes_as_LayernormAttributes();
    const auto& tensorMap = graphWrapper.getTensorMap();

    GpuLayernormFwdParams params(
        *tensorMap.at(nodeAttributes->x_tensor_uid()),
        *tensorMap.at(nodeAttributes->y_tensor_uid()),
        *tensorMap.at(nodeAttributes->scale_tensor_uid()),
        *tensorMap.at(nodeAttributes->bias_tensor_uid()),
        *tensorMap.at(nodeAttributes->epsilon_tensor_uid()),
        normalizedDimCount,
        nodeAttributes->mean_tensor_uid().has_value()
            ? tensorMap.at(nodeAttributes->mean_tensor_uid().value())
            : nullptr,
        nodeAttributes->inv_variance_tensor_uid().has_value()
            ? tensorMap.at(nodeAttributes->inv_variance_tensor_uid().value())
            : nullptr,
        computeDataType);

    GpuLayernormFwdPlan gpuPlan(std::move(params));

    Tensor<XType> xTensor(ioDims, ioStrides);
    Tensor<ScaleBiasType> scaleTensor(normDims, normStrides);
    Tensor<ScaleBiasType> biasTensor(normDims, normStrides);
    Tensor<ComputeType> epsilonTensor(std::vector<int64_t>{1}, std::vector<int64_t>{1});
    Tensor<YType> cpuY(ioDims, ioStrides);
    Tensor<MeanInvVarianceType> cpuMean(batchDims, batchStrides);
    Tensor<MeanInvVarianceType> cpuRstd(batchDims, batchStrides);

    constexpr unsigned int SEED = 42;
    fillWithRandomValues(xTensor, static_cast<XType>(-1.0), static_cast<XType>(1.0), SEED);
    fillWithRandomValues(
        scaleTensor, static_cast<ScaleBiasType>(-1.0), static_cast<ScaleBiasType>(1.0), SEED + 1);
    fillWithRandomValues(
        biasTensor, static_cast<ScaleBiasType>(-1.0), static_cast<ScaleBiasType>(1.0), SEED + 2);
    epsilonTensor.fillWithValue(static_cast<ComputeType>(LAYERNORM_DEFAULT_EPSILON));

    Tensor<YType> gpuY(ioDims, ioStrides);
    Tensor<MeanInvVarianceType> gpuMean(batchDims, batchStrides);
    Tensor<MeanInvVarianceType> gpuRstd(batchDims, batchStrides);

    std::unordered_map<int64_t, void*> gpuVariantPack;
    gpuVariantPack[X_UID] = xTensor.rawDeviceData();
    gpuVariantPack[Y_UID] = gpuY.rawDeviceData();
    gpuVariantPack[SCALE_UID] = scaleTensor.rawDeviceData();
    gpuVariantPack[BIAS_UID] = biasTensor.rawDeviceData();
    gpuVariantPack[EPSILON_UID] = epsilonTensor.rawDeviceData();
    gpuVariantPack[MEAN_UID] = gpuMean.rawDeviceData();
    gpuVariantPack[INV_VARIANCE_UID] = gpuRstd.rawDeviceData();

    gpuPlan.execute(gpuVariantPack);
    gpuY.markDeviceModified();
    gpuMean.markDeviceModified();
    gpuRstd.markDeviceModified();

    std::unordered_map<int64_t, void*> cpuVariantPack;
    cpuVariantPack[X_UID] = xTensor.rawHostData();
    cpuVariantPack[Y_UID] = cpuY.rawHostData();
    cpuVariantPack[SCALE_UID] = scaleTensor.rawHostData();
    cpuVariantPack[BIAS_UID] = biasTensor.rawHostData();
    cpuVariantPack[EPSILON_UID] = epsilonTensor.rawHostData();
    cpuVariantPack[MEAN_UID] = cpuMean.rawHostData();
    cpuVariantPack[INV_VARIANCE_UID] = cpuRstd.rawHostData();

    hipdnn_integration_tests::CpuReferenceGraphExecutorAdapter cpuExecutor;
    cpuExecutor.execute(graphBuilder.GetBufferPointer(), graphBuilder.GetSize(), cpuVariantPack);
    cpuY.markHostModified();
    cpuMean.markHostModified();
    cpuRstd.markHostModified();

    const auto* cpuYData = static_cast<const YType*>(cpuY.rawHostData());
    const auto* gpuYData = static_cast<const YType*>(gpuY.rawHostData());
    for(size_t i = 0; i < cpuY.elementCount(); ++i)
    {
        EXPECT_NEAR(static_cast<float>(gpuYData[i]), static_cast<float>(cpuYData[i]), tolerance)
            << "Mismatch in y at index " << i;
    }
    const auto* cpuMeanData = static_cast<const MeanInvVarianceType*>(cpuMean.rawHostData());
    const auto* gpuMeanData = static_cast<const MeanInvVarianceType*>(gpuMean.rawHostData());
    for(size_t i = 0; i < cpuMean.elementCount(); ++i)
    {
        EXPECT_NEAR(
            static_cast<float>(gpuMeanData[i]), static_cast<float>(cpuMeanData[i]), tolerance)
            << "Mismatch in mean at index " << i;
    }
    const auto* cpuRstdData = static_cast<const MeanInvVarianceType*>(cpuRstd.rawHostData());
    const auto* gpuRstdData = static_cast<const MeanInvVarianceType*>(gpuRstd.rawHostData());
    for(size_t i = 0; i < cpuRstd.elementCount(); ++i)
    {
        EXPECT_NEAR(
            static_cast<float>(gpuRstdData[i]), static_cast<float>(cpuRstdData[i]), tolerance)
            << "Mismatch in rstd at index " << i;
    }
}

} // namespace

// =========================
// FP32 plan execution tests
// =========================

TEST(TestGpuLayernormFwdPlanDeviceFp32, ExecutePlanNchw)
{
    SKIP_IF_NO_DEVICES();

    runPlanExecuteVsCpuRef<float, float, float, float, float>(
        {5, 4, 3, 2}, TensorLayout::NCHW, 3, layernorm::getTolerance<float>());
}

TEST(TestGpuLayernormFwdPlanDeviceFp32, ExecutePlanNhwc)
{
    SKIP_IF_NO_DEVICES();

    runPlanExecuteVsCpuRef<float, float, float, float, float>(
        {5, 4, 3, 2}, TensorLayout::NHWC, 3, layernorm::getTolerance<float>());
}

TEST(TestGpuLayernormFwdPlanDeviceFp32, ExecutePlanNchwWithDoubleEpsilon)
{
    SKIP_IF_NO_DEVICES();

    runPlanExecuteVsCpuRef<float, float, float, float, float>(
        {5, 4, 3, 2}, TensorLayout::NCHW, 3, layernorm::getTolerance<float>(), DataType::DOUBLE);
}

TEST(TestGpuLayernormFwdPlanDeviceFp32, ExecutePlanWithRuntimePassByValueEpsilon)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t X_UID = 1;
    constexpr int64_t Y_UID = 2;
    constexpr int64_t SCALE_UID = 3;
    constexpr int64_t BIAS_UID = 4;
    constexpr int64_t EPSILON_UID = 5;

    const std::vector<int64_t> ioDims = {2, 3, 4, 5};
    const std::vector<int64_t> normDims = {1, 3, 4, 5};
    const auto ioStrides = generateStrides(ioDims, TensorLayout::NCHW.strideOrder);
    const auto normStrides = generateStrides(normDims, TensorLayout::NCHW.strideOrder);
    const std::vector<int64_t> scalarDims = {1};

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(
        CreateTensorAttributesDirect(builder, X_UID, "x", DataType::FLOAT, &ioStrides, &ioDims));
    tensors.push_back(
        CreateTensorAttributesDirect(builder, Y_UID, "y", DataType::FLOAT, &ioStrides, &ioDims));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, SCALE_UID, "scale", DataType::FLOAT, &normStrides, &normDims));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, BIAS_UID, "bias", DataType::FLOAT, &normStrides, &normDims));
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

    const auto attrs
        = CreateLayernormAttributes(builder, X_UID, SCALE_UID, BIAS_UID, EPSILON_UID, Y_UID, 3);
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "layernorm_fwd",
                                     DataType::FLOAT,
                                     NodeAttributes::LayernormAttributes,
                                     attrs.Union()));
    builder.Finish(CreateGraphDirect(builder,
                                     "layernorm_fwd_pbv",
                                     DataType::FLOAT,
                                     DataType::FLOAT,
                                     DataType::FLOAT,
                                     &tensors,
                                     &nodes));

    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    const GpuLayernormFwdPlanBuilder planBuilder;
    ASSERT_TRUE(planBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()));
    const auto gpuPlan = planBuilder.buildNodePlan(graph, graph.getNode(0));

    Tensor<float> xTensor(ioDims, ioStrides);
    Tensor<float> scaleTensor(normDims, normStrides);
    Tensor<float> biasTensor(normDims, normStrides);
    Tensor<float> cpuY(ioDims, ioStrides);
    Tensor<float> gpuY(ioDims, ioStrides);
    float epsilonHost = 0.05f;

    fillWithRandomValues(xTensor, -1.0f, 1.0f, 101);
    fillWithRandomValues(scaleTensor, -1.0f, 1.0f, 102);
    fillWithRandomValues(biasTensor, -1.0f, 1.0f, 103);

    std::unordered_map<int64_t, void*> gpuVariantPack;
    gpuVariantPack[X_UID] = xTensor.rawDeviceData();
    gpuVariantPack[Y_UID] = gpuY.rawDeviceData();
    gpuVariantPack[SCALE_UID] = scaleTensor.rawDeviceData();
    gpuVariantPack[BIAS_UID] = biasTensor.rawDeviceData();
    gpuVariantPack[EPSILON_UID] = &epsilonHost;
    gpuPlan->execute(gpuVariantPack);
    gpuY.markDeviceModified();

    std::unordered_map<int64_t, void*> cpuVariantPack;
    cpuVariantPack[X_UID] = xTensor.rawHostData();
    cpuVariantPack[Y_UID] = cpuY.rawHostData();
    cpuVariantPack[SCALE_UID] = scaleTensor.rawHostData();
    cpuVariantPack[BIAS_UID] = biasTensor.rawHostData();
    cpuVariantPack[EPSILON_UID] = &epsilonHost;
    hipdnn_integration_tests::CpuReferenceGraphExecutorAdapter cpuExecutor;
    cpuExecutor.execute(builder.GetBufferPointer(), builder.GetSize(), cpuVariantPack);
    cpuY.markHostModified();

    const auto* cpuYData = static_cast<const float*>(cpuY.rawHostData());
    const auto* gpuYData = static_cast<const float*>(gpuY.rawHostData());
    const float tol = layernorm::getTolerance<float>();
    for(size_t i = 0; i < cpuY.elementCount(); ++i)
    {
        EXPECT_NEAR(gpuYData[i], cpuYData[i], tol) << "index=" << i;
    }
}

TEST(TestGpuLayernormFwdPlanDeviceFp32, ExecutePlan2DAnd6DAndNonPacked)
{
    SKIP_IF_NO_DEVICES();

    runPlanExecuteVsCpuRef<float, float, float, float, float>(
        {4, 16}, TensorLayout{"NC", {1, 0}}, 1, layernorm::getTolerance<float>());
    runPlanExecuteVsCpuRef<float, float, float, float, float>(
        {2, 2, 2, 2, 3, 4},
        TensorLayout{"6D", {5, 4, 3, 2, 1, 0}},
        4,
        layernorm::getTolerance<float>());
}
