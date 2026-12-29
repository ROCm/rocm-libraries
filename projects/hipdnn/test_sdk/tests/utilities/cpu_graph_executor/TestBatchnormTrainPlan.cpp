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
