// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <cstring>

#include "BatchnormGraphUtils.hpp"
#include "BatchnormTensorBundles.hpp"
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceBatchnorm.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceValidation.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerancesBatchNorm.hpp>
#include <hipdnn_test_sdk/utilities/Seeds.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/BatchnormBwdPlan.hpp>

using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_test_sdk::detail;
using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_flatbuffers_sdk::flatbuffer_utilities;
using namespace ::testing;
namespace
{

template <typename Mutate>
flatbuffers::FlatBufferBuilder mutateSerializedGraph(const std::vector<uint8_t>& serialized,
                                                     Mutate&& mutate)
{
    const auto graph = UnPackGraph(serialized.data());
    mutate(*graph);
    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(CreateGraph(builder, graph.get()));
    return builder;
}

std::vector<uint8_t> buildSerializedBwdGraph()
{
    const std::vector<int64_t> dims = {2, 3, 4, 4};
    hipdnn_sdk_test_utils::BatchnormBwdTensorBundle<float, float, float> tensorBundle(
        dims, 1, TensorLayout::NCHW);
    auto graphTuple = hipdnn_sdk_test_utils::buildBatchnormBwdGraph(
        tensorBundle, DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, DataType::FLOAT);
    auto [serialized, err] = std::get<0>(graphTuple)->to_binary();
    EXPECT_TRUE(err.is_good()) << err.get_message();
    return serialized;
}

} // namespace

using namespace hipdnn_sdk_test_utils;

class TestBatchnormBwdPlan : public ::testing::Test
{
protected:
    template <typename T>
    static void
        initTensorValues(hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& tensorAttr,
                         DataType dataType,
                         const Tensor<T>& tensor,
                         int64_t uid)
    {
        tensorAttr.data_type = dataType;
        tensorAttr.dims = tensor.dims();
        tensorAttr.strides = tensor.strides();
        tensorAttr.uid = uid;
    }

    template <typename T>
    static bool sameBytes(const Tensor<T>& expected, const Tensor<T>& actual)
    {
        return expected.elementSpace() == actual.elementSpace()
               && std::memcmp(expected.memory().hostData(),
                              actual.memory().hostData(),
                              expected.elementSpace() * sizeof(T))
                      == 0;
    }
};

TEST_F(TestBatchnormBwdPlan, ExecutePlan)
{
    const std::vector<int64_t> dims = {6, 3, 32, 32};
    const unsigned int seed = getGlobalTestSeed();
    BatchnormBwdTensorBundle<float, float, float> planTensorBundle(dims, seed, TensorLayout::NHWC);
    BatchnormBwdTensorBundle<float, float, float> directTensorBundle(
        dims, seed, TensorLayout::NHWC);

    BatchnormBwdParams params;
    initTensorValues(params.dyTensor, DataType::FLOAT, planTensorBundle.dyTensor, 1);
    initTensorValues(params.xTensor, DataType::FLOAT, planTensorBundle.xTensor, 2);
    params.meanTensor.emplace();
    initTensorValues(*params.meanTensor, DataType::FLOAT, planTensorBundle.meanTensor, 3);
    params.invVarianceTensor.emplace();
    initTensorValues(
        *params.invVarianceTensor, DataType::FLOAT, planTensorBundle.invVarianceTensor, 4);
    initTensorValues(params.scaleTensor, DataType::FLOAT, planTensorBundle.scaleTensor, 5);
    initTensorValues(params.dxTensor, DataType::FLOAT, planTensorBundle.dxTensor, 6);
    initTensorValues(params.dscaleTensor, DataType::FLOAT, planTensorBundle.dscaleTensor, 7);
    initTensorValues(params.dbiasTensor, DataType::FLOAT, planTensorBundle.dbiasTensor, 8);

    BatchnormBwdPlan bwdPlan(std::move(params));

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = planTensorBundle.dyTensor.memory().hostData();
    variantPack[2] = planTensorBundle.xTensor.memory().hostData();
    variantPack[3] = planTensorBundle.meanTensor.memory().hostData();
    variantPack[4] = planTensorBundle.invVarianceTensor.memory().hostData();
    variantPack[5] = planTensorBundle.scaleTensor.memory().hostData();
    variantPack[6] = planTensorBundle.dxTensor.memory().hostData();
    variantPack[7] = planTensorBundle.dscaleTensor.memory().hostData();
    variantPack[8] = planTensorBundle.dbiasTensor.memory().hostData();

    CpuFpReferenceBatchnorm::backward(directTensorBundle.dyTensor,
                                      directTensorBundle.xTensor,
                                      directTensorBundle.scaleTensor,
                                      directTensorBundle.dxTensor,
                                      directTensorBundle.dscaleTensor,
                                      directTensorBundle.dbiasTensor,
                                      &directTensorBundle.meanTensor,
                                      &directTensorBundle.invVarianceTensor);

    bwdPlan.execute(variantPack);

    // Known ranges from BatchnormBwdTensorBundle constructor:
    //   dy: [-0.1, 0.1], x: [-1.0, 1.0], scale: [-0.1, 0.1]
    const auto nhw = dims[0] * dims[2] * dims[3];

    const auto dbiasTol
        = batchnorm::calculateBatchnormBackwardDbiasTolerance<float, float>(-0.1, 0.1, nhw);
    const auto dscaleTol = batchnorm::calculateBatchnormBackwardDscaleTolerance<float, float>(
        -0.1, 0.1, -1.0, 1.0, nhw);
    const auto dxTol = batchnorm::calculateBatchnormBackwardDxTolerance<float, float>(
        -0.1, 0.1, -1.0, 1.0, -0.1, 0.1, nhw);

    const CpuFpReferenceValidation<float> dxValidation(dxTol, dxTol);
    const CpuFpReferenceValidation<float> dscaleValidation(dscaleTol, dscaleTol);
    const CpuFpReferenceValidation<float> dbiasValidation(dbiasTol, dbiasTol);

    EXPECT_TRUE(dxValidation.allClose(directTensorBundle.dxTensor, planTensorBundle.dxTensor));
    EXPECT_TRUE(
        dscaleValidation.allClose(directTensorBundle.dscaleTensor, planTensorBundle.dscaleTensor));
    EXPECT_TRUE(
        dbiasValidation.allClose(directTensorBundle.dbiasTensor, planTensorBundle.dbiasTensor));
}

TEST(TestBatchnormBwdPlanBuilder, PlanConstruction)
{
    const std::vector<int64_t> dims = {2, 1, 1, 1};
    BatchnormBwdTensorBundle<float, float, float> tensorBundle(dims, 1, TensorLayout::NCHW);

    auto graphTuple = buildBatchnormBwdGraph(
        tensorBundle, DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, DataType::FLOAT);

    const auto& graph = std::get<0>(graphTuple);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();

    const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        serializedGraph.data(), serializedGraph.size());

    const BatchnormBwdPlanBuilder bwdPlanBuilder;

    const auto builtPlan = bwdPlanBuilder.buildNodePlan(graphWrap, graphWrap.getNode(0));

    const bool result = dynamic_cast<BatchnormBwdPlan*>(builtPlan.get()) != nullptr;
    EXPECT_TRUE(result);
}

TEST_F(TestBatchnormBwdPlan, ExecutePlanNoStats)
{
    const std::vector<int64_t> dims = {6, 3, 32, 32};
    const unsigned int seed = getGlobalTestSeed();
    BatchnormBwdTensorBundle<float, float, float> planTensorBundle(dims, seed, TensorLayout::NHWC);
    BatchnormBwdTensorBundle<float, float, float> directTensorBundle(
        dims, seed, TensorLayout::NHWC);

    BatchnormBwdParams params;
    initTensorValues(params.dyTensor, DataType::FLOAT, planTensorBundle.dyTensor, 1);
    initTensorValues(params.xTensor, DataType::FLOAT, planTensorBundle.xTensor, 2);
    // Do NOT set meanTensor or invVarianceTensor - testing NoStats case
    initTensorValues(params.scaleTensor, DataType::FLOAT, planTensorBundle.scaleTensor, 5);
    initTensorValues(params.dxTensor, DataType::FLOAT, planTensorBundle.dxTensor, 6);
    initTensorValues(params.dscaleTensor, DataType::FLOAT, planTensorBundle.dscaleTensor, 7);
    initTensorValues(params.dbiasTensor, DataType::FLOAT, planTensorBundle.dbiasTensor, 8);

    BatchnormBwdPlan bwdPlan(std::move(params));

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = planTensorBundle.dyTensor.memory().hostData();
    variantPack[2] = planTensorBundle.xTensor.memory().hostData();
    variantPack[5] = planTensorBundle.scaleTensor.memory().hostData();
    variantPack[6] = planTensorBundle.dxTensor.memory().hostData();
    variantPack[7] = planTensorBundle.dscaleTensor.memory().hostData();
    variantPack[8] = planTensorBundle.dbiasTensor.memory().hostData();

    CpuFpReferenceBatchnorm::backward(directTensorBundle.dyTensor,
                                      directTensorBundle.xTensor,
                                      directTensorBundle.scaleTensor,
                                      directTensorBundle.dxTensor,
                                      directTensorBundle.dscaleTensor,
                                      directTensorBundle.dbiasTensor);

    bwdPlan.execute(variantPack);

    // Known ranges from BatchnormBwdTensorBundle constructor:
    //   dy: [-0.1, 0.1], x: [-1.0, 1.0], scale: [-0.1, 0.1]
    const auto nhw = dims[0] * dims[2] * dims[3];

    const auto dbiasTol
        = batchnorm::calculateBatchnormBackwardDbiasTolerance<float, float>(-0.1, 0.1, nhw);
    const auto dscaleTol = batchnorm::calculateBatchnormBackwardDscaleTolerance<float, float>(
        -0.1, 0.1, -1.0, 1.0, nhw);
    const auto dxTol = batchnorm::calculateBatchnormBackwardDxTolerance<float, float>(
        -0.1, 0.1, -1.0, 1.0, -0.1, 0.1, nhw);

    const CpuFpReferenceValidation<float> dxValidation(dxTol, dxTol);
    const CpuFpReferenceValidation<float> dscaleValidation(dscaleTol, dscaleTol);
    const CpuFpReferenceValidation<float> dbiasValidation(dbiasTol, dbiasTol);

    EXPECT_TRUE(dxValidation.allClose(directTensorBundle.dxTensor, planTensorBundle.dxTensor));
    EXPECT_TRUE(
        dscaleValidation.allClose(directTensorBundle.dscaleTensor, planTensorBundle.dscaleTensor));
    EXPECT_TRUE(
        dbiasValidation.allClose(directTensorBundle.dbiasTensor, planTensorBundle.dbiasTensor));
}

TEST(TestBatchnormBwdPlanBuilder, IsApplicable)
{
    const std::vector<int64_t> dims = {2, 1, 1, 1};
    BatchnormBwdTensorBundle<float, float, float> tensorBundle(dims, 1, TensorLayout::NCHW);

    auto graphTuple = buildBatchnormBwdGraph(
        tensorBundle, DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, DataType::FLOAT);

    const auto& graph = std::get<0>(graphTuple);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();

    const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        serializedGraph.data(), serializedGraph.size());

    const BatchnormBwdPlanBuilder patient;

    EXPECT_TRUE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));

    // Any reference float storage type is applicable, not only the one the graph was built with.
    BatchnormBwdTensorBundle<hipdnn_data_sdk::types::half, float, float> halfBundle(
        dims, 1, TensorLayout::NCHW);
    auto halfGraphTuple = buildBatchnormBwdGraph(
        halfBundle, DataType::HALF, DataType::FLOAT, DataType::FLOAT, DataType::FLOAT);
    auto [halfSerialized, halfSerErr] = std::get<0>(halfGraphTuple)->to_binary();
    ASSERT_TRUE(halfSerErr.is_good()) << halfSerErr.get_message();
    const GraphWrapper halfWrap(halfSerialized.data(), halfSerialized.size());
    EXPECT_TRUE(patient.isApplicable(halfWrap.getNode(0), halfWrap.getTensorMap()));

    // Scale, dscale and dbias share one type: a HALF scale beside FLOAT dscale and dbias is
    // outside the rule.
    const auto* attributes = graphWrap.getNode(0).attributes_as_BatchnormBackwardAttributes();
    ASSERT_NE(attributes, nullptr);
    BatchnormBwdTensorBundle<float, hipdnn_data_sdk::types::half, float> scaleHalfBundle(
        dims, 1, TensorLayout::NCHW);
    auto scaleHalfTuple = buildBatchnormBwdGraph(
        scaleHalfBundle, DataType::FLOAT, DataType::HALF, DataType::FLOAT, DataType::FLOAT);
    auto [scaleHalfSerialized, scaleHalfSerErr] = std::get<0>(scaleHalfTuple)->to_binary();
    ASSERT_TRUE(scaleHalfSerErr.is_good()) << scaleHalfSerErr.get_message();
    const GraphWrapper scaleHalfWrap(scaleHalfSerialized.data(), scaleHalfSerialized.size());
    auto tieBroken = graphWrap.getTensorMap();
    tieBroken[attributes->scale_tensor_uid()]
        = scaleHalfWrap.getTensorMap().at(attributes->scale_tensor_uid());
    EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), tieBroken));

    auto tensorMapCopy = graphWrap.getTensorMap();
    tensorMapCopy.erase(4);
    EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), tensorMapCopy));
}

// dy, x and dx are HALF and the parameters, statistics and compute are FLOAT: the plan loads dy
// and x into FLOAT copies, runs the FLOAT kernel and stores dx back as HALF. That is the
// arithmetic of the kernel run on the HALF tensors directly with FLOAT compute, so the outputs
// match bit for bit.
TEST_F(TestBatchnormBwdPlan, ExecutePlanHalfStorageFloatComputeIsBitIdentical)
{
    using Half = hipdnn_data_sdk::types::half;
    const std::vector<int64_t> dims = {4, 3, 8, 8};
    const unsigned int seed = getGlobalTestSeed();
    BatchnormBwdTensorBundle<Half, float, float> planTensorBundle(dims, seed, TensorLayout::NHWC);
    BatchnormBwdTensorBundle<Half, float, float> directTensorBundle(dims, seed, TensorLayout::NHWC);

    BatchnormBwdParams params;
    initTensorValues(params.dyTensor, DataType::HALF, planTensorBundle.dyTensor, 1);
    initTensorValues(params.xTensor, DataType::HALF, planTensorBundle.xTensor, 2);
    params.meanTensor.emplace();
    initTensorValues(*params.meanTensor, DataType::FLOAT, planTensorBundle.meanTensor, 3);
    params.invVarianceTensor.emplace();
    initTensorValues(
        *params.invVarianceTensor, DataType::FLOAT, planTensorBundle.invVarianceTensor, 4);
    initTensorValues(params.scaleTensor, DataType::FLOAT, planTensorBundle.scaleTensor, 5);
    initTensorValues(params.dxTensor, DataType::HALF, planTensorBundle.dxTensor, 6);
    initTensorValues(params.dscaleTensor, DataType::FLOAT, planTensorBundle.dscaleTensor, 7);
    initTensorValues(params.dbiasTensor, DataType::FLOAT, planTensorBundle.dbiasTensor, 8);
    params.computeType = DataType::FLOAT;

    BatchnormBwdPlan bwdPlan(std::move(params));

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = planTensorBundle.dyTensor.memory().hostData();
    variantPack[2] = planTensorBundle.xTensor.memory().hostData();
    variantPack[3] = planTensorBundle.meanTensor.memory().hostData();
    variantPack[4] = planTensorBundle.invVarianceTensor.memory().hostData();
    variantPack[5] = planTensorBundle.scaleTensor.memory().hostData();
    variantPack[6] = planTensorBundle.dxTensor.memory().hostData();
    variantPack[7] = planTensorBundle.dscaleTensor.memory().hostData();
    variantPack[8] = planTensorBundle.dbiasTensor.memory().hostData();

    CpuFpReferenceBatchnorm::backward<Half, Half, float, float, Half, float>(
        directTensorBundle.dyTensor,
        directTensorBundle.xTensor,
        directTensorBundle.scaleTensor,
        directTensorBundle.dxTensor,
        directTensorBundle.dscaleTensor,
        directTensorBundle.dbiasTensor,
        &directTensorBundle.meanTensor,
        &directTensorBundle.invVarianceTensor);

    bwdPlan.execute(variantPack);

    EXPECT_TRUE(sameBytes(directTensorBundle.dxTensor, planTensorBundle.dxTensor));
    EXPECT_TRUE(sameBytes(directTensorBundle.dscaleTensor, planTensorBundle.dscaleTensor));
    EXPECT_TRUE(sameBytes(directTensorBundle.dbiasTensor, planTensorBundle.dbiasTensor));
}

TEST(TestBatchnormBwdPlanBuilder, IsApplicableReturnsFalseWhenPeerStatsNonEmpty)
{
    const auto base = buildSerializedBwdGraph();
    const auto mutated = mutateSerializedGraph(base, [](GraphT& graph) {
        auto* attrs = graph.nodes[0]->attributes.AsBatchnormBackwardAttributes();
        ASSERT_NE(attrs, nullptr);
        attrs->peer_stats_tensor_uid = {attrs->x_tensor_uid};
    });
    const GraphWrapper wrapper(mutated.GetBufferPointer(), mutated.GetSize());
    const BatchnormBwdPlanBuilder patient;
    EXPECT_FALSE(patient.isApplicable(wrapper.getNode(0), wrapper.getTensorMap()));
}

TEST(TestBatchnormBwdPlanBuilder, IsApplicableReturnsFalseWhenSavedStatsPartial)
{
    const auto base = buildSerializedBwdGraph();
    const BatchnormBwdPlanBuilder patient;

    const auto missingMean = mutateSerializedGraph(base, [](GraphT& graph) {
        auto* attrs = graph.nodes[0]->attributes.AsBatchnormBackwardAttributes();
        ASSERT_NE(attrs, nullptr);
        attrs->mean_tensor_uid = flatbuffers::nullopt;
    });
    const GraphWrapper missingMeanWrap(missingMean.GetBufferPointer(), missingMean.GetSize());
    EXPECT_FALSE(patient.isApplicable(missingMeanWrap.getNode(0), missingMeanWrap.getTensorMap()));

    const auto missingInvVar = mutateSerializedGraph(base, [](GraphT& graph) {
        auto* attrs = graph.nodes[0]->attributes.AsBatchnormBackwardAttributes();
        ASSERT_NE(attrs, nullptr);
        attrs->inv_variance_tensor_uid = flatbuffers::nullopt;
    });
    const GraphWrapper missingInvVarWrap(missingInvVar.GetBufferPointer(), missingInvVar.GetSize());
    EXPECT_FALSE(
        patient.isApplicable(missingInvVarWrap.getNode(0), missingInvVarWrap.getTensorMap()));

    const auto neitherSaved = mutateSerializedGraph(base, [](GraphT& graph) {
        auto* attrs = graph.nodes[0]->attributes.AsBatchnormBackwardAttributes();
        ASSERT_NE(attrs, nullptr);
        attrs->mean_tensor_uid = flatbuffers::nullopt;
        attrs->inv_variance_tensor_uid = flatbuffers::nullopt;
    });
    const GraphWrapper neitherSavedWrap(neitherSaved.GetBufferPointer(), neitherSaved.GetSize());
    EXPECT_TRUE(patient.isApplicable(neitherSavedWrap.getNode(0), neitherSavedWrap.getTensorMap()));
}

TEST(TestBatchnormBwdPlanBuilder, IsApplicableReturnsFalseWhenNonScalarOperandIsPassByValue)
{
    const auto base = buildSerializedBwdGraph();
    const GraphWrapper baseWrap(base.data(), base.size());
    const auto* baseAttrs = baseWrap.getNode(0).attributes_as_BatchnormBackwardAttributes();
    ASSERT_NE(baseAttrs, nullptr);
    ASSERT_TRUE(baseAttrs->mean_tensor_uid().has_value());
    ASSERT_TRUE(baseAttrs->inv_variance_tensor_uid().has_value());

    const std::vector<int64_t> nonScalarUids = {
        baseAttrs->dy_tensor_uid(),
        baseAttrs->x_tensor_uid(),
        baseAttrs->scale_tensor_uid(),
        baseAttrs->dx_tensor_uid(),
        baseAttrs->dscale_tensor_uid(),
        baseAttrs->dbias_tensor_uid(),
        baseAttrs->mean_tensor_uid().value(),
        baseAttrs->inv_variance_tensor_uid().value(),
    };

    const BatchnormBwdPlanBuilder patient;
    for(const int64_t uid : nonScalarUids)
    {
        const auto mutated = mutateSerializedGraph(base, [uid](GraphT& graph) {
            for(auto& tensor : graph.tensors)
            {
                if(tensor->uid == uid)
                {
                    tensor->is_runtime_pass_by_value = true;
                }
            }
        });
        const GraphWrapper wrapper(mutated.GetBufferPointer(), mutated.GetSize());
        EXPECT_FALSE(patient.isApplicable(wrapper.getNode(0), wrapper.getTensorMap()))
            << "Expected non-scalar uid " << uid << " PBV to be declined";
    }

    const auto bakedX = mutateSerializedGraph(base, [xUid = baseAttrs->x_tensor_uid()](GraphT& g) {
        for(auto& tensor : g.tensors)
        {
            if(tensor->uid == xUid)
            {
                tensor->value.Set(Float32Value(1.0f));
            }
        }
    });
    const GraphWrapper bakedXWrap(bakedX.GetBufferPointer(), bakedX.GetSize());
    EXPECT_FALSE(patient.isApplicable(bakedXWrap.getNode(0), bakedXWrap.getTensorMap()));
}

TEST(TestBatchnormBwdPlanBuilder, IsApplicableReturnsFalseWhenXDimsInvalid)
{
    const auto base = buildSerializedBwdGraph();
    const BatchnormBwdPlanBuilder patient;

    const std::vector<std::vector<int64_t>> invalidDimsList = {
        {},
        {4},
        {0, 3, 4, 4},
        {2, 0, 4, 4},
        {2, 3, -1, 4},
    };
    for(const auto& invalidDims : invalidDimsList)
    {
        const auto mutated = mutateSerializedGraph(base, [&invalidDims](GraphT& graph) {
            const auto xUid
                = graph.nodes[0]->attributes.AsBatchnormBackwardAttributes()->x_tensor_uid;
            for(auto& tensor : graph.tensors)
            {
                if(tensor->uid == xUid)
                {
                    tensor->dims = invalidDims;
                }
            }
        });
        const GraphWrapper wrapper(mutated.GetBufferPointer(), mutated.GetSize());
        EXPECT_FALSE(patient.isApplicable(wrapper.getNode(0), wrapper.getTensorMap()));
    }

    // Rank 2 with positive dims must remain applicable.
    const auto valid2D = mutateSerializedGraph(base, [](GraphT& graph) {
        const auto xUid = graph.nodes[0]->attributes.AsBatchnormBackwardAttributes()->x_tensor_uid;
        for(auto& tensor : graph.tensors)
        {
            if(tensor->uid == xUid)
            {
                tensor->dims = {2, 3};
                tensor->strides = {3, 1};
            }
        }
    });
    const GraphWrapper valid2DWrap(valid2D.GetBufferPointer(), valid2D.GetSize());
    EXPECT_TRUE(patient.isApplicable(valid2DWrap.getNode(0), valid2DWrap.getTensorMap()));
}
