// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <cstring>

#include "BatchnormGraphUtils.hpp"
#include "BatchnormTensorBundles.hpp"
#include <hipdnn_data_sdk/utilities/Constants.hpp>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceBatchnorm.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceValidation.hpp>
#include <hipdnn_test_sdk/utilities/Seeds.hpp>
#include <hipdnn_test_sdk/utilities/TestTolerances.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/BatchnormTrainPlan.hpp>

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

std::vector<uint8_t> buildSerializedTrainGraph(bool useOptionalTensors,
                                               bool runtimeEpsilon = false,
                                               bool runtimeMomentum = false)
{
    const std::vector<int64_t> dims = {2, 3, 4, 4};
    hipdnn_sdk_test_utils::BatchnormTrainTensorBundle<float, float, float> tensorBundle(
        dims, 1, TensorLayout::NCHW, useOptionalTensors);
    auto graphTuple = hipdnn_sdk_test_utils::buildBatchnormTrainGraph(tensorBundle,
                                                                      DataType::FLOAT,
                                                                      DataType::FLOAT,
                                                                      DataType::FLOAT,
                                                                      DataType::FLOAT,
                                                                      useOptionalTensors,
                                                                      runtimeEpsilon,
                                                                      runtimeMomentum);
    auto [serialized, err] = std::get<0>(graphTuple)->to_binary();
    EXPECT_TRUE(err.is_good()) << err.get_message();
    return serialized;
}

} // namespace

using namespace hipdnn_sdk_test_utils;

class TestBatchnormTrainPlan : public ::testing::Test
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

TEST_F(TestBatchnormTrainPlan, ExecutePlan)
{
    const double epsilon = BATCHNORM_DEFAULT_EPSILON;
    const double momentum = 0.1;
    const std::vector<int64_t> dims = {6, 3, 32, 32};
    const unsigned int seed = getGlobalTestSeed();
    BatchnormTrainTensorBundle<float, float, float> planTensorBundle(
        dims, seed, TensorLayout::NHWC);
    BatchnormTrainTensorBundle<float, float, float> directTensorBundle(
        dims, seed, TensorLayout::NHWC);

    BatchnormTrainParams params;
    initTensorValues(params.xTensor, DataType::FLOAT, planTensorBundle.xTensor, 1);
    initTensorValues(params.scaleTensor, DataType::FLOAT, planTensorBundle.scaleTensor, 2);
    initTensorValues(params.biasTensor, DataType::FLOAT, planTensorBundle.biasTensor, 3);
    initTensorValues(params.epsilonTensor, DataType::DOUBLE, planTensorBundle.epsilonTensor, 4);
    params.epsilonTensor.value.Set(hipdnn_flatbuffers_sdk::data_objects::Float64Value(epsilon));
    initTensorValues(params.yTensor, DataType::FLOAT, planTensorBundle.yTensor, 5);

    // Initialize optional mean and invVariance tensors
    params.meanTensor = TensorAttributesT();
    initTensorValues(params.meanTensor.value(), DataType::FLOAT, planTensorBundle.meanTensor, 6);

    params.invVarianceTensor = TensorAttributesT();
    initTensorValues(
        params.invVarianceTensor.value(), DataType::FLOAT, planTensorBundle.invVarianceTensor, 7);

    BatchnormTrainPlan patient(std::move(params));

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = planTensorBundle.xTensor.memory().hostData();
    variantPack[2] = planTensorBundle.scaleTensor.memory().hostData();
    variantPack[3] = planTensorBundle.biasTensor.memory().hostData();
    variantPack[4] = planTensorBundle.epsilonTensor.memory().hostData();
    variantPack[5] = planTensorBundle.yTensor.memory().hostData();
    variantPack[6] = planTensorBundle.meanTensor.memory().hostData();
    variantPack[7] = planTensorBundle.invVarianceTensor.memory().hostData();

    CpuFpReferenceBatchnorm::fwdTraining(directTensorBundle.xTensor,
                                         directTensorBundle.scaleTensor,
                                         directTensorBundle.biasTensor,
                                         directTensorBundle.yTensor,
                                         epsilon,
                                         momentum,
                                         &directTensorBundle.meanTensor,
                                         &directTensorBundle.invVarianceTensor);

    patient.execute(variantPack);

    const auto tolerance = batchnorm::getToleranceTraining<float>();
    const CpuFpReferenceValidation<float> cpuRefOutputValidation(tolerance, tolerance);

    EXPECT_TRUE(
        cpuRefOutputValidation.allClose(directTensorBundle.yTensor, planTensorBundle.yTensor));
    EXPECT_TRUE(cpuRefOutputValidation.allClose(directTensorBundle.meanTensor,
                                                planTensorBundle.meanTensor));
    EXPECT_TRUE(cpuRefOutputValidation.allClose(directTensorBundle.invVarianceTensor,
                                                planTensorBundle.invVarianceTensor));
}

TEST_F(TestBatchnormTrainPlan, ExecutePlanWithRuntimeEpsilonAndMomentumFromPack)
{
    const std::vector<int64_t> dims = {6, 3, 32, 32};
    const unsigned int seed = getGlobalTestSeed();

    // Runtime pass-by-value epsilon and momentum: neither carries a baked
    // value; both host values are delivered through the variant pack at
    // execute.
    BatchnormTrainTensorBundle<float, float, float> runtimeBundle(
        dims, seed, TensorLayout::NHWC, /*useOptionalTensors=*/true);
    auto runtimeGraphTuple = buildBatchnormTrainGraph(runtimeBundle,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      /*useOptionalTensors=*/true,
                                                      /*runtimeEpsilon=*/true,
                                                      /*runtimeMomentum=*/true);
    const auto& runtimeGraph = std::get<0>(runtimeGraphTuple);
    auto& runtimeVariantPack = std::get<1>(runtimeGraphTuple);
    auto [runtimeSerialized, runtimeSerErr] = runtimeGraph->to_binary();
    ASSERT_TRUE(runtimeSerErr.is_good()) << runtimeSerErr.get_message();
    const GraphWrapper runtimeWrapper(runtimeSerialized.data(), runtimeSerialized.size());

    const auto epsilonHostValue = static_cast<float>(BATCHNORM_DEFAULT_EPSILON);
    const float momentumHostValue = 0.1f;
    const auto* runtimeAttrs = runtimeWrapper.getNode(0).attributes_as_BatchnormAttributes();
    *static_cast<float*>(runtimeVariantPack.at(runtimeAttrs->epsilon_tensor_uid()))
        = epsilonHostValue;
    ASSERT_TRUE(runtimeAttrs->momentum_tensor_uid().has_value());
    *static_cast<float*>(runtimeVariantPack.at(runtimeAttrs->momentum_tensor_uid().value()))
        = momentumHostValue;

    const BatchnormTrainPlanBuilder builder;
    const auto runtimePlan = builder.buildNodePlan(runtimeWrapper, runtimeWrapper.getNode(0));
    runtimePlan->execute(runtimeVariantPack);

    // Baked-value reference graph with the same seed and equal epsilon/momentum.
    BatchnormTrainTensorBundle<float, float, float> bakedBundle(
        dims, seed, TensorLayout::NHWC, /*useOptionalTensors=*/true);
    auto bakedGraphTuple = buildBatchnormTrainGraph(bakedBundle,
                                                    DataType::FLOAT,
                                                    DataType::FLOAT,
                                                    DataType::FLOAT,
                                                    DataType::FLOAT,
                                                    /*useOptionalTensors=*/true);
    const auto& bakedGraph = std::get<0>(bakedGraphTuple);
    const auto& bakedVariantPack = std::get<1>(bakedGraphTuple);
    auto [bakedSerialized, bakedSerErr] = bakedGraph->to_binary();
    ASSERT_TRUE(bakedSerErr.is_good()) << bakedSerErr.get_message();
    const GraphWrapper bakedWrapper(bakedSerialized.data(), bakedSerialized.size());

    const BatchnormTrainPlanBuilder bakedBuilder;
    const auto bakedPlan = bakedBuilder.buildNodePlan(bakedWrapper, bakedWrapper.getNode(0));
    bakedPlan->execute(bakedVariantPack);

    const auto tolerance = batchnorm::getToleranceTraining<float>();
    const CpuFpReferenceValidation<float> cpuRefOutputValidation(tolerance, tolerance);
    EXPECT_TRUE(cpuRefOutputValidation.allClose(bakedBundle.yTensor, runtimeBundle.yTensor));
    EXPECT_TRUE(cpuRefOutputValidation.allClose(bakedBundle.meanTensor, runtimeBundle.meanTensor));
    EXPECT_TRUE(cpuRefOutputValidation.allClose(bakedBundle.invVarianceTensor,
                                                runtimeBundle.invVarianceTensor));
    EXPECT_TRUE(cpuRefOutputValidation.allClose(*bakedBundle.nextRunningMeanTensor,
                                                *runtimeBundle.nextRunningMeanTensor));
    EXPECT_TRUE(cpuRefOutputValidation.allClose(*bakedBundle.nextRunningVarianceTensor,
                                                *runtimeBundle.nextRunningVarianceTensor));
}

TEST(TestBatchnormTrainPlanBuilder, PlanConstruction)
{
    const std::vector<int64_t> dims = {2, 1, 1, 1};
    BatchnormTrainTensorBundle<float, float, float> tensorBundle(dims, 1, TensorLayout::NCHW);

    auto graphTuple = buildBatchnormTrainGraph(
        tensorBundle, DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, false);

    const auto& graph = std::get<0>(graphTuple);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();

    const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        serializedGraph.data(), serializedGraph.size());

    const BatchnormTrainPlanBuilder patient;

    const auto builtPlan = patient.buildNodePlan(graphWrap, graphWrap.getNode(0));

    const bool result = dynamic_cast<BatchnormTrainPlan*>(builtPlan.get()) != nullptr;
    EXPECT_TRUE(result);
}

TEST(TestBatchnormTrainPlanBuilder, IsApplicable)
{
    const std::vector<int64_t> dims = {2, 1, 1, 1};
    BatchnormTrainTensorBundle<float, float, float> tensorBundle(dims, 1, TensorLayout::NCHW);

    auto graphTuple = buildBatchnormTrainGraph(
        tensorBundle, DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, false);

    const auto& graph = std::get<0>(graphTuple);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();

    const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        serializedGraph.data(), serializedGraph.size());

    const BatchnormTrainPlanBuilder patient;

    EXPECT_TRUE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));

    // Any reference float storage type is applicable, not only the one the graph was built with.
    BatchnormTrainTensorBundle<hipdnn_data_sdk::types::half, float, float> halfBundle(
        dims, 1, TensorLayout::NCHW);
    auto halfGraphTuple = buildBatchnormTrainGraph(
        halfBundle, DataType::HALF, DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, false);
    auto [halfSerialized, halfSerErr] = std::get<0>(halfGraphTuple)->to_binary();
    ASSERT_TRUE(halfSerErr.is_good()) << halfSerErr.get_message();
    const GraphWrapper halfWrap(halfSerialized.data(), halfSerialized.size());
    EXPECT_TRUE(patient.isApplicable(halfWrap.getNode(0), halfWrap.getTensorMap()));

    // Scale and bias share one type: a HALF scale beside a FLOAT bias is outside the rule.
    const auto* attributes = graphWrap.getNode(0).attributes_as_BatchnormAttributes();
    ASSERT_NE(attributes, nullptr);
    auto tieBroken = graphWrap.getTensorMap();
    BatchnormTrainTensorBundle<float, hipdnn_data_sdk::types::half, float> scaleHalfBundle(
        dims, 1, TensorLayout::NCHW);
    auto scaleHalfTuple = buildBatchnormTrainGraph(
        scaleHalfBundle, DataType::FLOAT, DataType::HALF, DataType::FLOAT, DataType::FLOAT, false);
    auto [scaleHalfSerialized, scaleHalfSerErr] = std::get<0>(scaleHalfTuple)->to_binary();
    ASSERT_TRUE(scaleHalfSerErr.is_good()) << scaleHalfSerErr.get_message();
    const GraphWrapper scaleHalfWrap(scaleHalfSerialized.data(), scaleHalfSerialized.size());
    tieBroken[attributes->scale_tensor_uid()]
        = scaleHalfWrap.getTensorMap().at(attributes->scale_tensor_uid());
    EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), tieBroken));

    auto tensorMapCopy = graphWrap.getTensorMap();
    tensorMapCopy.erase(6);
    EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), tensorMapCopy));
}

// x and y are HALF and the parameters, statistics and compute are FLOAT: the plan loads x into a
// FLOAT copy, runs the FLOAT kernel and stores y back as HALF. That is the arithmetic of the kernel
// run on the HALF tensors directly with FLOAT compute, so the outputs match bit for bit.
TEST_F(TestBatchnormTrainPlan, ExecutePlanHalfStorageFloatComputeIsBitIdentical)
{
    using Half = hipdnn_data_sdk::types::half;
    const double epsilon = BATCHNORM_DEFAULT_EPSILON;
    const double momentum = 0.1;
    const std::vector<int64_t> dims = {4, 3, 8, 8};
    const unsigned int seed = getGlobalTestSeed();
    BatchnormTrainTensorBundle<Half, float, float> planTensorBundle(
        dims, seed, TensorLayout::NHWC, /*useOptionalTensors=*/true);
    BatchnormTrainTensorBundle<Half, float, float> directTensorBundle(
        dims, seed, TensorLayout::NHWC, /*useOptionalTensors=*/true);

    BatchnormTrainParams params;
    initTensorValues(params.xTensor, DataType::HALF, planTensorBundle.xTensor, 1);
    initTensorValues(params.scaleTensor, DataType::FLOAT, planTensorBundle.scaleTensor, 2);
    initTensorValues(params.biasTensor, DataType::FLOAT, planTensorBundle.biasTensor, 3);
    initTensorValues(params.epsilonTensor, DataType::DOUBLE, planTensorBundle.epsilonTensor, 4);
    params.epsilonTensor.value.Set(hipdnn_flatbuffers_sdk::data_objects::Float64Value(epsilon));
    initTensorValues(params.yTensor, DataType::HALF, planTensorBundle.yTensor, 5);
    params.meanTensor = TensorAttributesT();
    initTensorValues(params.meanTensor.value(), DataType::FLOAT, planTensorBundle.meanTensor, 6);
    params.invVarianceTensor = TensorAttributesT();
    initTensorValues(
        params.invVarianceTensor.value(), DataType::FLOAT, planTensorBundle.invVarianceTensor, 7);
    params.momentumTensor = TensorAttributesT();
    initTensorValues(
        params.momentumTensor.value(), DataType::DOUBLE, *planTensorBundle.momentumTensor, 8);
    params.momentumTensor->value.Set(hipdnn_flatbuffers_sdk::data_objects::Float64Value(momentum));
    params.prevRunningMeanTensor = TensorAttributesT();
    initTensorValues(params.prevRunningMeanTensor.value(),
                     DataType::FLOAT,
                     *planTensorBundle.prevRunningMeanTensor,
                     9);
    params.prevRunningVarianceTensor = TensorAttributesT();
    initTensorValues(params.prevRunningVarianceTensor.value(),
                     DataType::FLOAT,
                     *planTensorBundle.prevRunningVarianceTensor,
                     10);
    params.nextRunningMeanTensor = TensorAttributesT();
    initTensorValues(params.nextRunningMeanTensor.value(),
                     DataType::FLOAT,
                     *planTensorBundle.nextRunningMeanTensor,
                     11);
    params.nextRunningVarianceTensor = TensorAttributesT();
    initTensorValues(params.nextRunningVarianceTensor.value(),
                     DataType::FLOAT,
                     *planTensorBundle.nextRunningVarianceTensor,
                     12);
    params.computeType = DataType::FLOAT;

    BatchnormTrainPlan patient(std::move(params));

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = planTensorBundle.xTensor.memory().hostData();
    variantPack[2] = planTensorBundle.scaleTensor.memory().hostData();
    variantPack[3] = planTensorBundle.biasTensor.memory().hostData();
    variantPack[4] = planTensorBundle.epsilonTensor.memory().hostData();
    variantPack[5] = planTensorBundle.yTensor.memory().hostData();
    variantPack[6] = planTensorBundle.meanTensor.memory().hostData();
    variantPack[7] = planTensorBundle.invVarianceTensor.memory().hostData();
    variantPack[8] = planTensorBundle.momentumTensor->memory().hostData();
    variantPack[9] = planTensorBundle.prevRunningMeanTensor->memory().hostData();
    variantPack[10] = planTensorBundle.prevRunningVarianceTensor->memory().hostData();
    variantPack[11] = planTensorBundle.nextRunningMeanTensor->memory().hostData();
    variantPack[12] = planTensorBundle.nextRunningVarianceTensor->memory().hostData();

    CpuFpReferenceBatchnorm::fwdTraining<Half, float, float, Half, float>(
        directTensorBundle.xTensor,
        directTensorBundle.scaleTensor,
        directTensorBundle.biasTensor,
        directTensorBundle.yTensor,
        epsilon,
        momentum,
        &directTensorBundle.meanTensor,
        &directTensorBundle.invVarianceTensor,
        &directTensorBundle.prevRunningMeanTensor.value(),
        &directTensorBundle.prevRunningVarianceTensor.value(),
        &directTensorBundle.nextRunningMeanTensor.value(),
        &directTensorBundle.nextRunningVarianceTensor.value());

    patient.execute(variantPack);

    EXPECT_TRUE(sameBytes(directTensorBundle.yTensor, planTensorBundle.yTensor));
    EXPECT_TRUE(sameBytes(directTensorBundle.meanTensor, planTensorBundle.meanTensor));
    EXPECT_TRUE(
        sameBytes(directTensorBundle.invVarianceTensor, planTensorBundle.invVarianceTensor));
    EXPECT_TRUE(sameBytes(*directTensorBundle.nextRunningMeanTensor,
                          *planTensorBundle.nextRunningMeanTensor));
    EXPECT_TRUE(sameBytes(*directTensorBundle.nextRunningVarianceTensor,
                          *planTensorBundle.nextRunningVarianceTensor));
}

TEST(TestBatchnormTrainPlanBuilder, IsApplicableReturnsFalseWhenPeerStatsNonEmpty)
{
    const auto base = buildSerializedTrainGraph(/*useOptionalTensors=*/true);
    const auto mutated = mutateSerializedGraph(base, [](GraphT& graph) {
        auto* attrs = graph.nodes[0]->attributes.AsBatchnormAttributes();
        ASSERT_NE(attrs, nullptr);
        attrs->peer_stats_tensor_uid = {attrs->x_tensor_uid};
    });
    const GraphWrapper wrapper(mutated.GetBufferPointer(), mutated.GetSize());
    const BatchnormTrainPlanBuilder patient;
    EXPECT_FALSE(patient.isApplicable(wrapper.getNode(0), wrapper.getTensorMap()));
}

TEST(TestBatchnormTrainPlanBuilder, IsApplicableReturnsFalseWhenSavedStatsPartial)
{
    const auto base = buildSerializedTrainGraph(/*useOptionalTensors=*/true);
    const BatchnormTrainPlanBuilder patient;

    const auto missingMean = mutateSerializedGraph(base, [](GraphT& graph) {
        auto* attrs = graph.nodes[0]->attributes.AsBatchnormAttributes();
        ASSERT_NE(attrs, nullptr);
        attrs->mean_tensor_uid = flatbuffers::nullopt;
    });
    const GraphWrapper missingMeanWrap(missingMean.GetBufferPointer(), missingMean.GetSize());
    EXPECT_FALSE(patient.isApplicable(missingMeanWrap.getNode(0), missingMeanWrap.getTensorMap()));

    const auto missingInvVar = mutateSerializedGraph(base, [](GraphT& graph) {
        auto* attrs = graph.nodes[0]->attributes.AsBatchnormAttributes();
        ASSERT_NE(attrs, nullptr);
        attrs->inv_variance_tensor_uid = flatbuffers::nullopt;
    });
    const GraphWrapper missingInvVarWrap(missingInvVar.GetBufferPointer(), missingInvVar.GetSize());
    EXPECT_FALSE(
        patient.isApplicable(missingInvVarWrap.getNode(0), missingInvVarWrap.getTensorMap()));

    const auto neitherSaved = mutateSerializedGraph(base, [](GraphT& graph) {
        auto* attrs = graph.nodes[0]->attributes.AsBatchnormAttributes();
        ASSERT_NE(attrs, nullptr);
        attrs->mean_tensor_uid = flatbuffers::nullopt;
        attrs->inv_variance_tensor_uid = flatbuffers::nullopt;
    });
    const GraphWrapper neitherSavedWrap(neitherSaved.GetBufferPointer(), neitherSaved.GetSize());
    EXPECT_TRUE(patient.isApplicable(neitherSavedWrap.getNode(0), neitherSavedWrap.getTensorMap()));
}

TEST(TestBatchnormTrainPlanBuilder, IsApplicableReturnsFalseWhenRunningStatsPartial)
{
    const auto base = buildSerializedTrainGraph(/*useOptionalTensors=*/true);
    const BatchnormTrainPlanBuilder patient;

    // 1 of 4 running stats present
    const auto oneOfFour = mutateSerializedGraph(base, [](GraphT& graph) {
        auto* attrs = graph.nodes[0]->attributes.AsBatchnormAttributes();
        ASSERT_NE(attrs, nullptr);
        attrs->prev_running_variance_tensor_uid = flatbuffers::nullopt;
        attrs->next_running_mean_tensor_uid = flatbuffers::nullopt;
        attrs->next_running_variance_tensor_uid = flatbuffers::nullopt;
    });
    const GraphWrapper oneOfFourWrap(oneOfFour.GetBufferPointer(), oneOfFour.GetSize());
    EXPECT_FALSE(patient.isApplicable(oneOfFourWrap.getNode(0), oneOfFourWrap.getTensorMap()));

    // 2 of 4 running stats present
    const auto twoOfFour = mutateSerializedGraph(base, [](GraphT& graph) {
        auto* attrs = graph.nodes[0]->attributes.AsBatchnormAttributes();
        ASSERT_NE(attrs, nullptr);
        attrs->next_running_mean_tensor_uid = flatbuffers::nullopt;
        attrs->next_running_variance_tensor_uid = flatbuffers::nullopt;
    });
    const GraphWrapper twoOfFourWrap(twoOfFour.GetBufferPointer(), twoOfFour.GetSize());
    EXPECT_FALSE(patient.isApplicable(twoOfFourWrap.getNode(0), twoOfFourWrap.getTensorMap()));

    // 3 of 4 running stats present
    const auto threeOfFour = mutateSerializedGraph(base, [](GraphT& graph) {
        auto* attrs = graph.nodes[0]->attributes.AsBatchnormAttributes();
        ASSERT_NE(attrs, nullptr);
        attrs->next_running_variance_tensor_uid = flatbuffers::nullopt;
    });
    const GraphWrapper threeOfFourWrap(threeOfFour.GetBufferPointer(), threeOfFour.GetSize());
    EXPECT_FALSE(patient.isApplicable(threeOfFourWrap.getNode(0), threeOfFourWrap.getTensorMap()));

    // 0 of 4 running stats present (saved stats still present)
    const auto zeroOfFour = mutateSerializedGraph(base, [](GraphT& graph) {
        auto* attrs = graph.nodes[0]->attributes.AsBatchnormAttributes();
        ASSERT_NE(attrs, nullptr);
        attrs->prev_running_mean_tensor_uid = flatbuffers::nullopt;
        attrs->prev_running_variance_tensor_uid = flatbuffers::nullopt;
        attrs->next_running_mean_tensor_uid = flatbuffers::nullopt;
        attrs->next_running_variance_tensor_uid = flatbuffers::nullopt;
    });
    const GraphWrapper zeroOfFourWrap(zeroOfFour.GetBufferPointer(), zeroOfFour.GetSize());
    EXPECT_TRUE(patient.isApplicable(zeroOfFourWrap.getNode(0), zeroOfFourWrap.getTensorMap()));
}

TEST(TestBatchnormTrainPlanBuilder, IsApplicableReturnsFalseWhenNonScalarOperandIsPassByValue)
{
    const auto base = buildSerializedTrainGraph(/*useOptionalTensors=*/true);
    const GraphWrapper baseWrap(base.data(), base.size());
    const auto* baseAttrs = baseWrap.getNode(0).attributes_as_BatchnormAttributes();
    ASSERT_NE(baseAttrs, nullptr);
    ASSERT_TRUE(baseAttrs->mean_tensor_uid().has_value());
    ASSERT_TRUE(baseAttrs->inv_variance_tensor_uid().has_value());
    ASSERT_TRUE(baseAttrs->prev_running_mean_tensor_uid().has_value());
    ASSERT_TRUE(baseAttrs->prev_running_variance_tensor_uid().has_value());
    ASSERT_TRUE(baseAttrs->next_running_mean_tensor_uid().has_value());
    ASSERT_TRUE(baseAttrs->next_running_variance_tensor_uid().has_value());

    const std::vector<int64_t> nonScalarUids = {
        baseAttrs->x_tensor_uid(),
        baseAttrs->scale_tensor_uid(),
        baseAttrs->bias_tensor_uid(),
        baseAttrs->y_tensor_uid(),
        baseAttrs->mean_tensor_uid().value(),
        baseAttrs->inv_variance_tensor_uid().value(),
        baseAttrs->prev_running_mean_tensor_uid().value(),
        baseAttrs->prev_running_variance_tensor_uid().value(),
        baseAttrs->next_running_mean_tensor_uid().value(),
        baseAttrs->next_running_variance_tensor_uid().value(),
    };

    const BatchnormTrainPlanBuilder patient;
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

    // Baked pass-by-value on a non-scalar operand must also be declined.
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

TEST(TestBatchnormTrainPlanBuilder, IsApplicableAcceptsPassByValueEpsilonAndMomentum)
{
    const BatchnormTrainPlanBuilder patient;

    const auto bakedSerialized = buildSerializedTrainGraph(
        /*useOptionalTensors=*/true, /*runtimeEpsilon=*/false, /*runtimeMomentum=*/false);
    const GraphWrapper bakedWrap(bakedSerialized.data(), bakedSerialized.size());
    EXPECT_TRUE(patient.isApplicable(bakedWrap.getNode(0), bakedWrap.getTensorMap()));

    const auto runtimeSerialized = buildSerializedTrainGraph(
        /*useOptionalTensors=*/true, /*runtimeEpsilon=*/true, /*runtimeMomentum=*/true);
    const GraphWrapper runtimeWrap(runtimeSerialized.data(), runtimeSerialized.size());
    EXPECT_TRUE(patient.isApplicable(runtimeWrap.getNode(0), runtimeWrap.getTensorMap()));
}

TEST(TestBatchnormTrainPlanBuilder, IsApplicableReturnsFalseWhenXDimsInvalid)
{
    const auto base = buildSerializedTrainGraph(/*useOptionalTensors=*/false);
    const BatchnormTrainPlanBuilder patient;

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
            const auto xUid = graph.nodes[0]->attributes.AsBatchnormAttributes()->x_tensor_uid;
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
        const auto xUid = graph.nodes[0]->attributes.AsBatchnormAttributes()->x_tensor_uid;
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
