// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <cstdint>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <stdexcept>
#include <unordered_map>

#include <hip/hip_runtime.h>
#include <hipdnn-gpu-ref/GpuFpReferenceCommon.hpp>
#include <hipdnn_data_sdk/utilities/Constants.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferDatatypeMapping.hpp>
#include <hipdnn_test_sdk/utilities/TestTolerances.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "LayernormBwdGraphTestUtils.hpp"
#include "RaggedGraphTestUtils.hpp"
#include "harness/CpuReferenceGraphExecutorAdapter.hpp"
#include "harness/gpu-graph-executor/detail/GpuLayernormBwdPlan.hpp"
#include <tuple>

using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_flatbuffers_sdk::flatbuffer_utilities;
using namespace hipdnn_integration_tests::test_utils;
using namespace hipdnn_integration_tests::gpu_graph_executor::detail;
using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_gpu_ref::common::gpu_fp_reference_tensor;

TEST(TestGpuLayernormBwdPlanBuilder, PlanConstruction)
{
    constexpr int64_t DY_UID = 10;
    constexpr int64_t X_UID = 11;
    constexpr int64_t SCALE_UID = 12;
    constexpr int64_t DX_UID = 13;
    constexpr int64_t DSCALE_UID = 14;
    constexpr int64_t DBIAS_UID = 15;
    constexpr int64_t EPSILON_UID = 16;
    constexpr int64_t MEAN_UID = 17;
    constexpr int64_t INV_VARIANCE_UID = 18;

    const std::vector<int64_t> ioDims = {2, 3, 4, 5};
    const TensorLayout layout = TensorLayout::NCHW;
    const double epsilon = LAYERNORM_DEFAULT_EPSILON;
    const int64_t normalizedDimCount = 2;

    const auto graphBuilder = createLayernormBwdGraph(DY_UID,
                                                      X_UID,
                                                      SCALE_UID,
                                                      DX_UID,
                                                      DSCALE_UID,
                                                      DBIAS_UID,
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

    const GpuLayernormBwdPlanBuilder planBuilder;

    const auto builtPlan = planBuilder.buildNodePlan(graphWrapper, graphWrapper.getNode(0));

    const bool result = dynamic_cast<GpuLayernormBwdPlan*>(builtPlan.get()) != nullptr;
    EXPECT_TRUE(result);

    // Layernorm bwd builder should not be able to build a batchnorm bwd graph
    const auto batchnormGraphBuilder = createValidBatchnormBwdGraph();

    const auto batchnormGraphWrapper = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        batchnormGraphBuilder.GetBufferPointer(), batchnormGraphBuilder.GetSize());

    EXPECT_THROW(planBuilder.buildNodePlan(batchnormGraphWrapper, batchnormGraphWrapper.getNode(0)),
                 std::runtime_error);
}

TEST(TestGpuLayernormBwdPlanBuilder, IsApplicable)
{
    constexpr int64_t DY_UID = 10;
    constexpr int64_t X_UID = 11;
    constexpr int64_t SCALE_UID = 12;
    constexpr int64_t DX_UID = 13;
    constexpr int64_t DSCALE_UID = 14;
    constexpr int64_t DBIAS_UID = 15;
    constexpr int64_t EPSILON_UID = 16;
    constexpr int64_t MEAN_UID = 17;
    constexpr int64_t INV_VARIANCE_UID = 18;

    const std::vector<int64_t> ioDims = {2, 3, 4, 5};
    const TensorLayout layout = TensorLayout::NCHW;
    const double epsilon = LAYERNORM_DEFAULT_EPSILON;
    const int64_t normalizedDimCount = 2;

    const auto graphBuilder = createLayernormBwdGraph(DY_UID,
                                                      X_UID,
                                                      SCALE_UID,
                                                      DX_UID,
                                                      DSCALE_UID,
                                                      DBIAS_UID,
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

    const GpuLayernormBwdPlanBuilder floatPlanBuilder;

    EXPECT_TRUE(
        floatPlanBuilder.isApplicable(graphWrapper.getNode(0), graphWrapper.getTensorMap()));

    // The data types are read from the graph, not from the builder: the same builder applies to
    // a graph of other types the rule accepts, and declines one it does not
    const auto createGraph = [&](DataType dyType,
                                 DataType dxType,
                                 DataType scaleBiasType,
                                 DataType statisticsType,
                                 DataType computeType) {
        return createLayernormBwdGraph(DY_UID,
                                       X_UID,
                                       SCALE_UID,
                                       DX_UID,
                                       DSCALE_UID,
                                       DBIAS_UID,
                                       EPSILON_UID,
                                       MEAN_UID,
                                       INV_VARIANCE_UID,
                                       ioDims,
                                       layout,
                                       epsilon,
                                       normalizedDimCount,
                                       dyType,
                                       dxType,
                                       scaleBiasType,
                                       statisticsType,
                                       computeType,
                                       DataType::FLOAT);
    };
    for(const auto& [dyType, dxType, scaleBiasType, statisticsType, computeType] :
        {std::make_tuple(
             DataType::HALF, DataType::HALF, DataType::FLOAT, DataType::FLOAT, DataType::FLOAT),
         std::make_tuple(DataType::BFLOAT16,
                         DataType::BFLOAT16,
                         DataType::BFLOAT16,
                         DataType::BFLOAT16,
                         DataType::BFLOAT16),
         std::make_tuple(
             DataType::FLOAT, DataType::HALF, DataType::FLOAT, DataType::FLOAT, DataType::FLOAT),
         std::make_tuple(
             DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, DataType::DOUBLE),
         std::make_tuple(DataType::FP8_E5M2,
                         DataType::FP8_E4M3,
                         DataType::HALF,
                         DataType::FLOAT,
                         DataType::FLOAT)})
    {
        const auto accepted
            = createGraph(dyType, dxType, scaleBiasType, statisticsType, computeType);
        const auto acceptedWrapper = GraphWrapper(accepted.GetBufferPointer(), accepted.GetSize());
        EXPECT_TRUE(floatPlanBuilder.isApplicable(acceptedWrapper.getNode(0),
                                                  acceptedWrapper.getTensorMap()))
            << "dy=" << dyType << " dx=" << dxType << " scaleBias=" << scaleBiasType
            << " statistics=" << statisticsType << " compute=" << computeType;
    }
    for(const auto& [dyType, dxType, scaleBiasType, statisticsType, computeType] :
        {std::make_tuple(
             DataType::INT8, DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, DataType::FLOAT),
         std::make_tuple(
             DataType::FLOAT, DataType::INT8, DataType::FLOAT, DataType::FLOAT, DataType::FLOAT),
         std::make_tuple(
             DataType::FLOAT, DataType::FLOAT, DataType::INT32, DataType::FLOAT, DataType::FLOAT),
         std::make_tuple(
             DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, DataType::DOUBLE, DataType::FLOAT),
         std::make_tuple(
             DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, DataType::INT32)})
    {
        const auto declined
            = createGraph(dyType, dxType, scaleBiasType, statisticsType, computeType);
        const auto declinedWrapper = GraphWrapper(declined.GetBufferPointer(), declined.GetSize());
        EXPECT_FALSE(floatPlanBuilder.isApplicable(declinedWrapper.getNode(0),
                                                   declinedWrapper.getTensorMap()))
            << "dy=" << dyType << " dx=" << dxType << " scaleBias=" << scaleBiasType
            << " statistics=" << statisticsType << " compute=" << computeType;
    }

    // Missing tensor should return false
    auto tensorMapCopy = graphWrapper.getTensorMap();
    tensorMapCopy.erase(X_UID);
    EXPECT_FALSE(floatPlanBuilder.isApplicable(graphWrapper.getNode(0), tensorMapCopy));

    // Layernorm bwd builder should not be applicable for a batchnorm bwd graph
    const auto batchnormGraphBuilder = createValidBatchnormBwdGraph();

    const auto batchnormGraphWrapper = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        batchnormGraphBuilder.GetBufferPointer(), batchnormGraphBuilder.GetSize());

    EXPECT_FALSE(floatPlanBuilder.isApplicable(batchnormGraphWrapper.getNode(0),
                                               batchnormGraphWrapper.getTensorMap()));
}

TEST(TestGpuLayernormBwdPlanBuilder, IsNotApplicableForRaggedTensors)
{
    constexpr int64_t DY_UID = 10;
    constexpr int64_t X_UID = 11;
    constexpr int64_t SCALE_UID = 12;
    constexpr int64_t DX_UID = 13;
    constexpr int64_t DSCALE_UID = 14;
    constexpr int64_t DBIAS_UID = 15;
    constexpr int64_t EPSILON_UID = 16;
    constexpr int64_t MEAN_UID = 17;
    constexpr int64_t INV_VARIANCE_UID = 18;
    const double epsilon = LAYERNORM_DEFAULT_EPSILON;

    const auto graphBuilder = createLayernormBwdGraph(DY_UID,
                                                      X_UID,
                                                      SCALE_UID,
                                                      DX_UID,
                                                      DSCALE_UID,
                                                      DBIAS_UID,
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

    const GpuLayernormBwdPlanBuilder floatPlanBuilder;

    const auto denseWrap = GraphWrapper(graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
    ASSERT_TRUE(floatPlanBuilder.isApplicable(denseWrap.getNode(0), denseWrap.getTensorMap()));

    auto ragged = markFirstTensorRagged(graphBuilder.GetBufferPointer());
    const auto raggedWrap = GraphWrapper(ragged.data(), ragged.size());
    EXPECT_FALSE(floatPlanBuilder.isApplicable(raggedWrap.getNode(0), raggedWrap.getTensorMap()));
}

TEST(TestGpuLayernormBwdPlanBuilder, IsApplicableAcceptsEpsilonTypeDifferentFromComputeType)
{
    constexpr int64_t DY_UID = 10;
    constexpr int64_t X_UID = 11;
    constexpr int64_t SCALE_UID = 12;
    constexpr int64_t DX_UID = 13;
    constexpr int64_t DSCALE_UID = 14;
    constexpr int64_t DBIAS_UID = 15;
    constexpr int64_t EPSILON_UID = 16;
    constexpr int64_t MEAN_UID = 17;
    constexpr int64_t INV_VARIANCE_UID = 18;

    const std::vector<int64_t> ioDims = {2, 3, 4, 5};
    const TensorLayout layout = TensorLayout::NCHW;
    const double epsilon = LAYERNORM_DEFAULT_EPSILON;
    const int64_t normalizedDimCount = 2;

    const auto graphBuilder = createLayernormBwdGraph(DY_UID,
                                                      X_UID,
                                                      SCALE_UID,
                                                      DX_UID,
                                                      DSCALE_UID,
                                                      DBIAS_UID,
                                                      EPSILON_UID,
                                                      MEAN_UID,
                                                      INV_VARIANCE_UID,
                                                      ioDims,
                                                      layout,
                                                      epsilon,
                                                      normalizedDimCount,
                                                      DataType::FLOAT, // dy
                                                      DataType::FLOAT, // dx/x
                                                      DataType::FLOAT, // scale/bias
                                                      DataType::FLOAT, // mean/inv_variance
                                                      DataType::FLOAT, // compute
                                                      DataType::DOUBLE // epsilon
    );

    const auto graphWrapper = GraphWrapper(graphBuilder.GetBufferPointer(), graphBuilder.GetSize());

    const GpuLayernormBwdPlanBuilder planBuilder;

    EXPECT_TRUE(planBuilder.isApplicable(graphWrapper.getNode(0), graphWrapper.getTensorMap()));
}

TEST(TestGpuLayernormBwdPlanBuilder, IsApplicableTrueWhenEpsilonIsRuntimePassByValue)
{
    const auto graphBuilder = createLayernormBwdGraph(10,
                                                      11,
                                                      12,
                                                      13,
                                                      14,
                                                      15,
                                                      16,
                                                      17,
                                                      18,
                                                      {2, 3, 4, 5},
                                                      TensorLayout::NCHW,
                                                      LAYERNORM_DEFAULT_EPSILON,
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
        if(tensor->uid == 16)
        {
            tensor->value = {};
            tensor->is_runtime_pass_by_value = true;
        }
    }
    flatbuffers::FlatBufferBuilder pbvBuilder;
    pbvBuilder.Finish(Graph::Pack(pbvBuilder, graphT.get()));
    const GraphWrapper pbvWrap(pbvBuilder.GetBufferPointer(), pbvBuilder.GetSize());

    const GpuLayernormBwdPlanBuilder planBuilder;
    EXPECT_TRUE(planBuilder.isApplicable(pbvWrap.getNode(0), pbvWrap.getTensorMap()));
}

TEST(TestGpuLayernormBwdPlanBuilder, IsApplicableFalseWhenEpsilonIsUnsupportedPassByValueType)
{
    const auto graphBuilder = createLayernormBwdGraph(10,
                                                      11,
                                                      12,
                                                      13,
                                                      14,
                                                      15,
                                                      16,
                                                      17,
                                                      18,
                                                      {2, 3, 4, 5},
                                                      TensorLayout::NCHW,
                                                      LAYERNORM_DEFAULT_EPSILON,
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
        if(tensor->uid == 16)
        {
            tensor->data_type = DataType::INT8;
            tensor->value = {};
            tensor->is_runtime_pass_by_value = true;
        }
    }
    flatbuffers::FlatBufferBuilder badBuilder;
    badBuilder.Finish(Graph::Pack(badBuilder, graphT.get()));
    const GraphWrapper badWrap(badBuilder.GetBufferPointer(), badBuilder.GetSize());

    const GpuLayernormBwdPlanBuilder planBuilder;
    EXPECT_FALSE(planBuilder.isApplicable(badWrap.getNode(0), badWrap.getTensorMap()));
}

TEST(TestGpuLayernormBwdPlanBuilder, IsApplicableFalseWhenNonScalarOperandIsPassByValue)
{
    const auto graphBuilder = createLayernormBwdGraph(10,
                                                      11,
                                                      12,
                                                      13,
                                                      14,
                                                      15,
                                                      16,
                                                      17,
                                                      18,
                                                      {2, 3, 4, 5},
                                                      TensorLayout::NCHW,
                                                      LAYERNORM_DEFAULT_EPSILON,
                                                      2,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT);

    const GpuLayernormBwdPlanBuilder planBuilder;
    for(const int64_t uid : {10, 11, 12, 13, 14, 15, 17, 18})
    {
        SCOPED_TRACE(testing::Message() << "uid=" << uid);
        const auto runtimeGraphT = UnPackGraph(graphBuilder.GetBufferPointer());
        for(const auto& tensor : runtimeGraphT->tensors)
        {
            if(tensor->uid == uid)
            {
                tensor->is_runtime_pass_by_value = true;
            }
        }
        flatbuffers::FlatBufferBuilder runtimeBuilder;
        runtimeBuilder.Finish(Graph::Pack(runtimeBuilder, runtimeGraphT.get()));
        const GraphWrapper runtimeWrap(runtimeBuilder.GetBufferPointer(), runtimeBuilder.GetSize());
        EXPECT_FALSE(planBuilder.isApplicable(runtimeWrap.getNode(0), runtimeWrap.getTensorMap()));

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

TEST(TestGpuLayernormBwdPlanBuilder, IsNotApplicableForNormalizedDimCountOutOfRange)
{
    const GpuLayernormBwdPlanBuilder planBuilder;
    for(const int64_t badNormDimCount : {int64_t{0}, int64_t{5}})
    {
        const auto graphBuilder = createLayernormBwdGraph(10,
                                                          11,
                                                          12,
                                                          13,
                                                          14,
                                                          15,
                                                          16,
                                                          std::nullopt,
                                                          std::nullopt,
                                                          {2, 3, 4, 5},
                                                          TensorLayout::NCHW,
                                                          LAYERNORM_DEFAULT_EPSILON,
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

// ====================================================
// Templated helper for plan execution vs CPU reference
// ====================================================

namespace
{

template <typename DyType,
          typename ScaleBiasType,
          typename MeanInvVarianceType,
          typename DxType,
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

    constexpr int64_t DY_UID = 1;
    constexpr int64_t X_UID = 2;
    constexpr int64_t SCALE_UID = 3;
    constexpr int64_t DX_UID = 4;
    constexpr int64_t DSCALE_UID = 5;
    constexpr int64_t DBIAS_UID = 6;
    constexpr int64_t EPSILON_UID = 7;
    constexpr int64_t MEAN_UID = 8;
    constexpr int64_t INV_VARIANCE_UID = 9;

    const auto dyDataType = nativeTypeToDataType<DyType>();
    const auto dxDataType = nativeTypeToDataType<DxType>();
    const auto scaleBiasDataType = nativeTypeToDataType<ScaleBiasType>();
    auto meanInvVarianceDataType = nativeTypeToDataType<MeanInvVarianceType>();
    const auto computeDataType = nativeTypeToDataType<ComputeType>();
    if(epsilonDataType == DataType::UNSET)
    {
        epsilonDataType = computeDataType;
    }

    const double epsilon = LAYERNORM_DEFAULT_EPSILON;
    const auto graphBuilder = createLayernormBwdGraph(DY_UID,
                                                      X_UID,
                                                      SCALE_UID,
                                                      DX_UID,
                                                      DSCALE_UID,
                                                      DBIAS_UID,
                                                      EPSILON_UID,
                                                      MEAN_UID,
                                                      INV_VARIANCE_UID,
                                                      ioDims,
                                                      layout,
                                                      epsilon,
                                                      normalizedDimCount,
                                                      dyDataType,
                                                      dxDataType,
                                                      scaleBiasDataType,
                                                      meanInvVarianceDataType,
                                                      computeDataType,
                                                      epsilonDataType);

    const GraphWrapper graphWrapper(graphBuilder.GetBufferPointer(), graphBuilder.GetSize());

    const auto* nodeAttributes
        = graphWrapper.getNode(0).attributes_as_LayernormBackwardAttributes();
    const auto& tensorMap = graphWrapper.getTensorMap();

    GpuLayernormBwdParams params(
        *tensorMap.at(nodeAttributes->dy_tensor_uid()),
        *tensorMap.at(nodeAttributes->x_tensor_uid()),
        *tensorMap.at(nodeAttributes->scale_tensor_uid()),
        *tensorMap.at(nodeAttributes->dx_tensor_uid()),
        *tensorMap.at(nodeAttributes->dscale_tensor_uid()),
        *tensorMap.at(nodeAttributes->dbias_tensor_uid()),
        normalizedDimCount,
        nodeAttributes->mean_tensor_uid().has_value()
            ? tensorMap.at(nodeAttributes->mean_tensor_uid().value())
            : nullptr,
        nodeAttributes->inv_variance_tensor_uid().has_value()
            ? tensorMap.at(nodeAttributes->inv_variance_tensor_uid().value())
            : nullptr,
        nodeAttributes->epsilon_tensor_uid().has_value()
            ? tensorMap.at(nodeAttributes->epsilon_tensor_uid().value())
            : nullptr,
        computeDataType);

    GpuLayernormBwdPlan gpuPlan(std::move(params));

    Tensor<DyType> dyTensor(ioDims, ioStrides);
    Tensor<DxType> xTensor(ioDims, ioStrides);
    Tensor<ScaleBiasType> scaleTensor(normDims, normStrides);
    Tensor<ComputeType> epsilonTensor(std::vector<int64_t>{1}, std::vector<int64_t>{1});
    Tensor<MeanInvVarianceType> meanTensor(batchDims, batchStrides);
    Tensor<MeanInvVarianceType> rstdTensor(batchDims, batchStrides);
    Tensor<DxType> cpuDx(ioDims, ioStrides);
    Tensor<ScaleBiasType> cpuDscale(normDims, normStrides);
    Tensor<ScaleBiasType> cpuDbias(normDims, normStrides);

    constexpr unsigned int SEED = 42;
    fillWithRandomValues(dyTensor, static_cast<DyType>(-1.0), static_cast<DyType>(1.0), SEED);
    fillWithRandomValues(xTensor, static_cast<DxType>(-1.0), static_cast<DxType>(1.0), SEED + 1);
    fillWithRandomValues(
        scaleTensor, static_cast<ScaleBiasType>(-1.0), static_cast<ScaleBiasType>(1.0), SEED + 2);
    epsilonTensor.fillWithValue(static_cast<ComputeType>(LAYERNORM_DEFAULT_EPSILON));
    fillWithRandomValues(meanTensor,
                         static_cast<MeanInvVarianceType>(-1.0),
                         static_cast<MeanInvVarianceType>(1.0),
                         SEED + 3);
    fillWithRandomValues(rstdTensor,
                         static_cast<MeanInvVarianceType>(-1.0),
                         static_cast<MeanInvVarianceType>(1.0),
                         SEED + 4);

    Tensor<DxType> gpuDx(ioDims, ioStrides);
    Tensor<ScaleBiasType> gpuDscale(normDims, normStrides);
    Tensor<ScaleBiasType> gpuDbias(normDims, normStrides);

    std::unordered_map<int64_t, void*> gpuVariantPack;
    gpuVariantPack[DY_UID] = dyTensor.rawDeviceData();
    gpuVariantPack[X_UID] = xTensor.rawDeviceData();
    gpuVariantPack[SCALE_UID] = scaleTensor.rawDeviceData();
    gpuVariantPack[DX_UID] = gpuDx.rawDeviceData();
    gpuVariantPack[DSCALE_UID] = gpuDscale.rawDeviceData();
    gpuVariantPack[DBIAS_UID] = gpuDbias.rawDeviceData();
    gpuVariantPack[EPSILON_UID] = epsilonTensor.rawDeviceData();
    if(nodeAttributes->mean_tensor_uid().has_value())
    {
        gpuVariantPack[MEAN_UID] = meanTensor.rawDeviceData();
    }
    if(nodeAttributes->inv_variance_tensor_uid().has_value())
    {
        gpuVariantPack[INV_VARIANCE_UID] = rstdTensor.rawDeviceData();
    }

    gpuPlan.execute(gpuVariantPack);
    gpuDx.markDeviceModified();
    gpuDscale.markDeviceModified();
    gpuDbias.markDeviceModified();

    std::unordered_map<int64_t, void*> cpuVariantPack;
    cpuVariantPack[DY_UID] = dyTensor.rawHostData();
    cpuVariantPack[X_UID] = xTensor.rawHostData();
    cpuVariantPack[SCALE_UID] = scaleTensor.rawHostData();
    cpuVariantPack[DX_UID] = cpuDx.rawHostData();
    cpuVariantPack[DSCALE_UID] = cpuDscale.rawHostData();
    cpuVariantPack[DBIAS_UID] = cpuDbias.rawHostData();
    cpuVariantPack[EPSILON_UID] = epsilonTensor.rawHostData();
    if(nodeAttributes->mean_tensor_uid().has_value())
    {
        cpuVariantPack[MEAN_UID] = meanTensor.rawHostData();
    }
    if(nodeAttributes->inv_variance_tensor_uid().has_value())
    {
        cpuVariantPack[INV_VARIANCE_UID] = rstdTensor.rawHostData();
    }

    hipdnn_integration_tests::CpuReferenceGraphExecutorAdapter cpuExecutor;
    cpuExecutor.execute(graphBuilder.GetBufferPointer(), graphBuilder.GetSize(), cpuVariantPack);
    cpuDx.markHostModified();
    cpuDscale.markHostModified();
    cpuDbias.markHostModified();

    const auto* cpuDxData = static_cast<const DxType*>(cpuDx.rawHostData());
    const auto* gpuDxData = static_cast<const DxType*>(gpuDx.rawHostData());
    for(size_t i = 0; i < cpuDx.elementCount(); ++i)
    {
        EXPECT_NEAR(static_cast<float>(gpuDxData[i]), static_cast<float>(cpuDxData[i]), tolerance)
            << "Mismatch in dx at index " << i;
    }
    const auto* cpuDscaleData = static_cast<const ScaleBiasType*>(cpuDscale.rawHostData());
    const auto* gpuDscaleData = static_cast<const ScaleBiasType*>(gpuDscale.rawHostData());
    for(size_t i = 0; i < cpuDscale.elementCount(); ++i)
    {
        EXPECT_NEAR(
            static_cast<float>(gpuDscaleData[i]), static_cast<float>(cpuDscaleData[i]), tolerance)
            << "Mismatch in dscale at index " << i;
    }
    const auto* cpuDbiasData = static_cast<const ScaleBiasType*>(cpuDbias.rawHostData());
    const auto* gpuDbiasData = static_cast<const ScaleBiasType*>(gpuDbias.rawHostData());
    for(size_t i = 0; i < cpuDbias.elementCount(); ++i)
    {
        EXPECT_NEAR(
            static_cast<float>(gpuDbiasData[i]), static_cast<float>(cpuDbiasData[i]), tolerance)
            << "Mismatch in dbias at index " << i;
    }
}

} // namespace

// =========================
// FP32 plan execution tests
// =========================

TEST(TestGpuLayernormBwdPlanDeviceFp32, ExecutePlanNchw)
{
    SKIP_IF_NO_DEVICES();

    runPlanExecuteVsCpuRef<float, float, float, float, float>(
        {5, 4, 3, 2}, TensorLayout::NCHW, 3, layernorm::getTolerance<float>());
}

TEST(TestGpuLayernormBwdPlanDeviceFp32, ExecutePlanNhwc)
{
    SKIP_IF_NO_DEVICES();

    runPlanExecuteVsCpuRef<float, float, float, float, float>(
        {5, 4, 3, 2}, TensorLayout::NHWC, 3, layernorm::getTolerance<float>());
}

TEST(TestGpuLayernormBwdPlanDeviceFp32, ExecutePlanNchwWithDoubleEpsilon)
{
    SKIP_IF_NO_DEVICES();

    runPlanExecuteVsCpuRef<float, float, float, float, float>(
        {5, 4, 3, 2}, TensorLayout::NCHW, 3, layernorm::getTolerance<float>(), DataType::DOUBLE);
}

TEST(TestGpuLayernormBwdPlanDeviceFp32, ExecutePlanWithRuntimePassByValueEpsilon)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> ioDims = {2, 3, 4, 5};
    const std::vector<int64_t> normDims = {1, 3, 4, 5};
    const auto ioStrides = generateStrides(ioDims, TensorLayout::NCHW.strideOrder);
    const auto normStrides = generateStrides(normDims, TensorLayout::NCHW.strideOrder);
    const std::vector<int64_t> scalarDims = {1};

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(
        CreateTensorAttributesDirect(builder, 1, "dy", DataType::FLOAT, &ioStrides, &ioDims));
    tensors.push_back(
        CreateTensorAttributesDirect(builder, 2, "x", DataType::FLOAT, &ioStrides, &ioDims));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, 3, "scale", DataType::FLOAT, &normStrides, &normDims));
    tensors.push_back(
        CreateTensorAttributesDirect(builder, 4, "dx", DataType::FLOAT, &ioStrides, &ioDims));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, 5, "dscale", DataType::FLOAT, &normStrides, &normDims));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, 6, "dbias", DataType::FLOAT, &normStrides, &normDims));
    tensors.push_back(CreateTensorAttributesDirect(builder,
                                                   7,
                                                   "epsilon",
                                                   DataType::FLOAT,
                                                   &scalarDims,
                                                   &scalarDims,
                                                   false,
                                                   TensorValue::NONE,
                                                   0,
                                                   true));

    const auto attrs = CreateLayernormBackwardAttributes(
        builder, 1, 2, 3, flatbuffers::nullopt, flatbuffers::nullopt, 7, 4, 5, 6, 3);
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "layernorm_bwd",
                                     DataType::FLOAT,
                                     NodeAttributes::LayernormBackwardAttributes,
                                     attrs.Union()));
    builder.Finish(CreateGraphDirect(builder,
                                     "layernorm_bwd_pbv",
                                     DataType::FLOAT,
                                     DataType::FLOAT,
                                     DataType::FLOAT,
                                     &tensors,
                                     &nodes));

    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    const GpuLayernormBwdPlanBuilder planBuilder;
    ASSERT_TRUE(planBuilder.isApplicable(graph.getNode(0), graph.getTensorMap()));
    const auto gpuPlan = planBuilder.buildNodePlan(graph, graph.getNode(0));

    Tensor<float> dyTensor(ioDims, ioStrides);
    Tensor<float> xTensor(ioDims, ioStrides);
    Tensor<float> scaleTensor(normDims, normStrides);
    Tensor<float> cpuDx(ioDims, ioStrides);
    Tensor<float> gpuDx(ioDims, ioStrides);
    Tensor<float> cpuDscale(normDims, normStrides);
    Tensor<float> gpuDscale(normDims, normStrides);
    Tensor<float> cpuDbias(normDims, normStrides);
    Tensor<float> gpuDbias(normDims, normStrides);
    float epsilonHost = 0.05f;

    fillWithRandomValues(dyTensor, -1.0f, 1.0f, 201);
    fillWithRandomValues(xTensor, -1.0f, 1.0f, 202);
    fillWithRandomValues(scaleTensor, -1.0f, 1.0f, 203);

    std::unordered_map<int64_t, void*> gpuVariantPack;
    gpuVariantPack[1] = dyTensor.rawDeviceData();
    gpuVariantPack[2] = xTensor.rawDeviceData();
    gpuVariantPack[3] = scaleTensor.rawDeviceData();
    gpuVariantPack[4] = gpuDx.rawDeviceData();
    gpuVariantPack[5] = gpuDscale.rawDeviceData();
    gpuVariantPack[6] = gpuDbias.rawDeviceData();
    gpuVariantPack[7] = &epsilonHost;
    gpuPlan->execute(gpuVariantPack);
    gpuDx.markDeviceModified();
    gpuDscale.markDeviceModified();
    gpuDbias.markDeviceModified();

    std::unordered_map<int64_t, void*> cpuVariantPack;
    cpuVariantPack[1] = dyTensor.rawHostData();
    cpuVariantPack[2] = xTensor.rawHostData();
    cpuVariantPack[3] = scaleTensor.rawHostData();
    cpuVariantPack[4] = cpuDx.rawHostData();
    cpuVariantPack[5] = cpuDscale.rawHostData();
    cpuVariantPack[6] = cpuDbias.rawHostData();
    cpuVariantPack[7] = &epsilonHost;
    hipdnn_integration_tests::CpuReferenceGraphExecutorAdapter cpuExecutor;
    cpuExecutor.execute(builder.GetBufferPointer(), builder.GetSize(), cpuVariantPack);
    cpuDx.markHostModified();
    cpuDscale.markHostModified();
    cpuDbias.markHostModified();

    const float tol = layernorm::getTolerance<float>();
    const auto* cpuDxData = static_cast<const float*>(cpuDx.rawHostData());
    const auto* gpuDxData = static_cast<const float*>(gpuDx.rawHostData());
    for(size_t i = 0; i < cpuDx.elementCount(); ++i)
    {
        EXPECT_NEAR(gpuDxData[i], cpuDxData[i], tol) << "dx index=" << i;
    }
    const auto* cpuDsData = static_cast<const float*>(cpuDscale.rawHostData());
    const auto* gpuDsData = static_cast<const float*>(gpuDscale.rawHostData());
    for(size_t i = 0; i < cpuDscale.elementCount(); ++i)
    {
        EXPECT_NEAR(gpuDsData[i], cpuDsData[i], tol) << "dscale index=" << i;
    }
    const auto* cpuDbData = static_cast<const float*>(cpuDbias.rawHostData());
    const auto* gpuDbData = static_cast<const float*>(gpuDbias.rawHostData());
    for(size_t i = 0; i < cpuDbias.elementCount(); ++i)
    {
        EXPECT_NEAR(gpuDbData[i], cpuDbData[i], tol) << "dbias index=" << i;
    }
}

TEST(TestGpuLayernormBwdPlanDeviceFp32, ExecutePlan2DAnd6D)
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
