// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <cstring>

#include "BatchnormGraphUtils.hpp"
#include "BatchnormTensorBundles.hpp"
#include <hipdnn_data_sdk/utilities/Constants.hpp>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceBatchnorm.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceValidation.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerancesBatchNorm.hpp>
#include <hipdnn_test_sdk/utilities/Seeds.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/BatchnormFwdInferenceWithVariancePlan.hpp>

using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_test_sdk::detail;
using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_flatbuffers_sdk::flatbuffer_utilities;
using namespace ::testing;
using namespace hipdnn_sdk_test_utils;

class TestBatchnormFwdWithVariancePlan : public ::testing::Test
{
};

TEST_F(TestBatchnormFwdWithVariancePlan, ExecutePlan)
{
    // Tensor ranges from BatchnormFwdWithVarianceTensorBundle:
    // x=[0,1], scale=[0,1], bias=[0,1], mean=[0,1], var=[0.1,1.0]
    // epsilon = BATCHNORM_DEFAULT_EPSILON = 1e-5
    const auto tolerance
        = batchnorm::calculateBatchnormInferenceWithVarianceTolerance<float, float>(
            0.0,
            1.0,
            0.0,
            1.0,
            0.1,
            1.0,
            0.0,
            1.0,
            0.0,
            1.0,
            hipdnn_data_sdk::utilities::BATCHNORM_DEFAULT_EPSILON);
    const std::vector<int64_t> dims = {6, 3, 32, 32};
    const unsigned int seed = getGlobalTestSeed();
    const auto graph = buildBatchnormFwdInferenceWithVarianceGraph(DataType::FLOAT,
                                                                   DataType::FLOAT,
                                                                   DataType::FLOAT,
                                                                   DataType::FLOAT,
                                                                   dims,
                                                                   TensorLayout::NHWC);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());
    const INodeWrapper& node = graphWrapper.getNodeWrapper(0);
    BatchnormFwdWithVarianceTensorBundle planTensorBundle(node, graphWrapper.getTensorMap(), seed);
    BatchnormFwdWithVarianceTensorBundle directTensorBundle(
        node, graphWrapper.getTensorMap(), seed);

    const auto& attributes = node.attributesAs<
        hipdnn_flatbuffers_sdk::data_objects::BatchnormInferenceAttributesVarianceExt>();
    const auto& tensorMap = graphWrapper.getTensorMap();
    BatchnormFwdInferenceWithVarianceParams params(*tensorMap.at(attributes.x_tensor_uid()),
                                                   *tensorMap.at(attributes.y_tensor_uid()),
                                                   *tensorMap.at(attributes.scale_tensor_uid()),
                                                   *tensorMap.at(attributes.bias_tensor_uid()),
                                                   *tensorMap.at(attributes.mean_tensor_uid()),
                                                   *tensorMap.at(attributes.variance_tensor_uid()),
                                                   *tensorMap.at(attributes.epsilon_tensor_uid()));

    const std::unordered_map<int64_t, void*> variantPack = planTensorBundle.toHostVariantPack();

    const auto shallowXTensor = createShallowTensor<float>(
        params.xTensor, directTensorBundle.tensors[attributes.x_tensor_uid()]->rawHostData());
    const auto shallowScaleTensor = createShallowTensor<float>(
        params.scaleTensor,
        directTensorBundle.tensors[attributes.scale_tensor_uid()]->rawHostData());
    const auto shallowBiasTensor = createShallowTensor<float>(
        params.biasTensor, directTensorBundle.tensors[attributes.bias_tensor_uid()]->rawHostData());
    const auto shallowMeanTensor = createShallowTensor<float>(
        params.meanTensor, directTensorBundle.tensors[attributes.mean_tensor_uid()]->rawHostData());
    const auto shallowVarianceTensor = createShallowTensor<float>(
        params.varianceTensor,
        directTensorBundle.tensors[attributes.variance_tensor_uid()]->rawHostData());
    const auto shallowYTensor = createShallowTensor<float>(
        params.yTensor, directTensorBundle.tensors[attributes.y_tensor_uid()]->rawHostData());

    const double epsilon = hipdnn_flatbuffers_sdk::utilities::extractDoubleFromTensorValue(
        params.epsilonTensor, "Epsilon");

    CpuFpReferenceBatchnorm::fwdInferenceWithVariance(*shallowXTensor,
                                                      *shallowScaleTensor,
                                                      *shallowBiasTensor,
                                                      *shallowMeanTensor,
                                                      *shallowVarianceTensor,
                                                      *shallowYTensor,
                                                      epsilon);

    BatchnormFwdInferenceWithVariancePlan fwdPlan(std::move(params));
    fwdPlan.execute(variantPack);

    const CpuFpReferenceValidation<float> cpuRefOutputValidation(tolerance, tolerance);
    EXPECT_TRUE(cpuRefOutputValidation.allClose(
        *directTensorBundle.tensors[attributes.y_tensor_uid()].get(),
        *planTensorBundle.tensors[attributes.y_tensor_uid()].get()));
}

TEST_F(TestBatchnormFwdWithVariancePlan, ExecutePlanWithRuntimeEpsilonFromPack)
{
    const std::vector<int64_t> dims = {6, 3, 32, 32};
    const unsigned int seed = getGlobalTestSeed();

    // Pure runtime pass-by-value epsilon delivered through the variant pack.
    const auto runtimeGraph = buildBatchnormFwdInferenceWithVarianceGraph(DataType::FLOAT,
                                                                          DataType::FLOAT,
                                                                          DataType::FLOAT,
                                                                          DataType::FLOAT,
                                                                          dims,
                                                                          TensorLayout::NHWC,
                                                                          /*isOutputVirtual=*/false,
                                                                          /*runtimeEpsilon=*/true);
    auto [runtimeSerialized, runtimeSerErr] = runtimeGraph->to_binary();
    ASSERT_TRUE(runtimeSerErr.is_good()) << runtimeSerErr.get_message();
    const GraphWrapper runtimeWrapper(runtimeSerialized.data(), runtimeSerialized.size());
    const INodeWrapper& runtimeNode = runtimeWrapper.getNodeWrapper(0);
    BatchnormFwdWithVarianceTensorBundle runtimeBundle(
        runtimeNode, runtimeWrapper.getTensorMap(), seed);

    const auto& runtimeAttrs = runtimeNode.attributesAs<
        hipdnn_flatbuffers_sdk::data_objects::BatchnormInferenceAttributesVarianceExt>();

    const auto epsilonHostValue = static_cast<float>(BATCHNORM_DEFAULT_EPSILON);
    *static_cast<float*>(runtimeBundle.tensors[runtimeAttrs.epsilon_tensor_uid()]->rawHostData())
        = epsilonHostValue;

    BatchnormFwdInferenceWithVarianceParams runtimeParams(
        *runtimeWrapper.getTensorMap().at(runtimeAttrs.x_tensor_uid()),
        *runtimeWrapper.getTensorMap().at(runtimeAttrs.y_tensor_uid()),
        *runtimeWrapper.getTensorMap().at(runtimeAttrs.scale_tensor_uid()),
        *runtimeWrapper.getTensorMap().at(runtimeAttrs.bias_tensor_uid()),
        *runtimeWrapper.getTensorMap().at(runtimeAttrs.mean_tensor_uid()),
        *runtimeWrapper.getTensorMap().at(runtimeAttrs.variance_tensor_uid()),
        *runtimeWrapper.getTensorMap().at(runtimeAttrs.epsilon_tensor_uid()));
    const std::unordered_map<int64_t, void*> runtimeVariantPack = runtimeBundle.toHostVariantPack();
    BatchnormFwdInferenceWithVariancePlan runtimePlan(std::move(runtimeParams));
    runtimePlan.execute(runtimeVariantPack);

    // Baked-epsilon reference graph with the same seed and equal epsilon value.
    const auto bakedGraph = buildBatchnormFwdInferenceWithVarianceGraph(DataType::FLOAT,
                                                                        DataType::FLOAT,
                                                                        DataType::FLOAT,
                                                                        DataType::FLOAT,
                                                                        dims,
                                                                        TensorLayout::NHWC);
    auto [bakedSerialized, bakedSerErr] = bakedGraph->to_binary();
    ASSERT_TRUE(bakedSerErr.is_good()) << bakedSerErr.get_message();
    const GraphWrapper bakedWrapper(bakedSerialized.data(), bakedSerialized.size());
    const INodeWrapper& bakedNode = bakedWrapper.getNodeWrapper(0);
    BatchnormFwdWithVarianceTensorBundle bakedBundle(bakedNode, bakedWrapper.getTensorMap(), seed);

    const auto& bakedAttrs = bakedNode.attributesAs<
        hipdnn_flatbuffers_sdk::data_objects::BatchnormInferenceAttributesVarianceExt>();
    BatchnormFwdInferenceWithVarianceParams bakedParams(
        *bakedWrapper.getTensorMap().at(bakedAttrs.x_tensor_uid()),
        *bakedWrapper.getTensorMap().at(bakedAttrs.y_tensor_uid()),
        *bakedWrapper.getTensorMap().at(bakedAttrs.scale_tensor_uid()),
        *bakedWrapper.getTensorMap().at(bakedAttrs.bias_tensor_uid()),
        *bakedWrapper.getTensorMap().at(bakedAttrs.mean_tensor_uid()),
        *bakedWrapper.getTensorMap().at(bakedAttrs.variance_tensor_uid()),
        *bakedWrapper.getTensorMap().at(bakedAttrs.epsilon_tensor_uid()));
    const std::unordered_map<int64_t, void*> bakedVariantPack = bakedBundle.toHostVariantPack();
    BatchnormFwdInferenceWithVariancePlan bakedPlan(std::move(bakedParams));
    bakedPlan.execute(bakedVariantPack);

    const auto tolerance
        = batchnorm::calculateBatchnormInferenceWithVarianceTolerance<float, float>(
            0.0, 1.0, 0.0, 1.0, 0.1, 1.0, 0.0, 1.0, 0.0, 1.0, BATCHNORM_DEFAULT_EPSILON);
    const CpuFpReferenceValidation<float> cpuRefOutputValidation(tolerance, tolerance);
    EXPECT_TRUE(
        cpuRefOutputValidation.allClose(*bakedBundle.tensors[bakedAttrs.y_tensor_uid()].get(),
                                        *runtimeBundle.tensors[runtimeAttrs.y_tensor_uid()].get()));
}

TEST(TestBatchnormFwdWithVariancePlanBuilder, PlanConstruction)
{
    const std::vector<int64_t> dims = {1, 1, 1, 1};
    const auto graph = buildBatchnormFwdInferenceWithVarianceGraph(DataType::FLOAT,
                                                                   DataType::FLOAT,
                                                                   DataType::FLOAT,
                                                                   DataType::FLOAT,
                                                                   dims,
                                                                   TensorLayout::NHWC);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());

    const BatchnormFwdInferenceWithVariancePlanBuilder patient;

    const auto builtPlan = patient.buildNodePlan(graphWrapper, graphWrapper.getNode(0));

    const bool result
        = dynamic_cast<BatchnormFwdInferenceWithVariancePlan*>(builtPlan.get()) != nullptr;
    EXPECT_TRUE(result);
}

TEST(TestBatchnormFwdWithVariancePlanBuilder, IsApplicable)
{
    const std::vector<int64_t> dims = {1, 1, 1, 1};
    const auto graph = buildBatchnormFwdInferenceWithVarianceGraph(DataType::FLOAT,
                                                                   DataType::FLOAT,
                                                                   DataType::FLOAT,
                                                                   DataType::FLOAT,
                                                                   dims,
                                                                   TensorLayout::NHWC);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());

    const BatchnormFwdInferenceWithVariancePlanBuilder patient;

    EXPECT_TRUE(patient.isApplicable(graphWrapper.getNode(0), graphWrapper.getTensorMap()));

    // Any reference float storage type is applicable, not only the one the graph was built with.
    const auto halfGraph = buildBatchnormFwdInferenceWithVarianceGraph(
        DataType::HALF, DataType::HALF, DataType::HALF, DataType::HALF, dims, TensorLayout::NHWC);
    auto [halfSerialized, halfSerErr] = halfGraph->to_binary();
    ASSERT_TRUE(halfSerErr.is_good()) << halfSerErr.get_message();
    const GraphWrapper halfWrapper(halfSerialized.data(), halfSerialized.size());
    EXPECT_TRUE(patient.isApplicable(halfWrapper.getNode(0), halfWrapper.getTensorMap()));

    // Mean and variance share one type: a HALF variance beside a FLOAT mean is outside the rule.
    const auto* attributes
        = graphWrapper.getNode(0).attributes_as_BatchnormInferenceAttributesVarianceExt();
    ASSERT_NE(attributes, nullptr);
    auto tieBroken = graphWrapper.getTensorMap();
    tieBroken[attributes->variance_tensor_uid()]
        = halfWrapper.getTensorMap().at(attributes->variance_tensor_uid());
    EXPECT_FALSE(patient.isApplicable(graphWrapper.getNode(0), tieBroken));

    auto tensorMapCopy = graphWrapper.getTensorMap();
    const auto& node = graphWrapper.getNode(0);
    const auto* nodeAttributes = node.attributes_as_BatchnormInferenceAttributesVarianceExt();
    tensorMapCopy.erase(nodeAttributes->epsilon_tensor_uid());
    EXPECT_FALSE(patient.isApplicable(node, tensorMapCopy));
}

// x and y are HALF and the parameters and compute are FLOAT: the plan loads x into a FLOAT copy,
// runs the FLOAT kernel and stores y back as HALF. That is the arithmetic of the kernel run on the
// HALF tensors directly with FLOAT compute, so the two outputs match bit for bit.
TEST_F(TestBatchnormFwdWithVariancePlan, ExecutePlanHalfStorageFloatComputeIsBitIdentical)
{
    using Half = hipdnn_data_sdk::types::half;
    const std::vector<int64_t> dims = {2, 3, 8, 8};
    const unsigned int seed = getGlobalTestSeed();
    const auto graph = buildBatchnormFwdInferenceWithVarianceGraph(DataType::HALF,
                                                                   DataType::FLOAT,
                                                                   DataType::FLOAT,
                                                                   DataType::FLOAT,
                                                                   dims,
                                                                   TensorLayout::NHWC);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());
    const INodeWrapper& node = graphWrapper.getNodeWrapper(0);
    BatchnormFwdWithVarianceTensorBundle planTensorBundle(node, graphWrapper.getTensorMap(), seed);
    BatchnormFwdWithVarianceTensorBundle directTensorBundle(
        node, graphWrapper.getTensorMap(), seed);

    const auto& attributes = node.attributesAs<
        hipdnn_flatbuffers_sdk::data_objects::BatchnormInferenceAttributesVarianceExt>();
    const auto& tensorMap = graphWrapper.getTensorMap();
    BatchnormFwdInferenceWithVarianceParams params(*tensorMap.at(attributes.x_tensor_uid()),
                                                   *tensorMap.at(attributes.y_tensor_uid()),
                                                   *tensorMap.at(attributes.scale_tensor_uid()),
                                                   *tensorMap.at(attributes.bias_tensor_uid()),
                                                   *tensorMap.at(attributes.mean_tensor_uid()),
                                                   *tensorMap.at(attributes.variance_tensor_uid()),
                                                   *tensorMap.at(attributes.epsilon_tensor_uid()),
                                                   DataType::FLOAT);

    const auto shallowXTensor = createShallowTensor<Half>(
        params.xTensor, directTensorBundle.tensors[attributes.x_tensor_uid()]->rawHostData());
    const auto shallowScaleTensor = createShallowTensor<float>(
        params.scaleTensor,
        directTensorBundle.tensors[attributes.scale_tensor_uid()]->rawHostData());
    const auto shallowBiasTensor = createShallowTensor<float>(
        params.biasTensor, directTensorBundle.tensors[attributes.bias_tensor_uid()]->rawHostData());
    const auto shallowMeanTensor = createShallowTensor<float>(
        params.meanTensor, directTensorBundle.tensors[attributes.mean_tensor_uid()]->rawHostData());
    const auto shallowVarianceTensor = createShallowTensor<float>(
        params.varianceTensor,
        directTensorBundle.tensors[attributes.variance_tensor_uid()]->rawHostData());
    const auto shallowYTensor = createShallowTensor<Half>(
        params.yTensor, directTensorBundle.tensors[attributes.y_tensor_uid()]->rawHostData());

    const double epsilon = hipdnn_flatbuffers_sdk::utilities::extractDoubleFromTensorValue(
        params.epsilonTensor, "Epsilon");

    CpuFpReferenceBatchnorm::fwdInferenceWithVariance<Half, float, float, Half, float>(
        *shallowXTensor,
        *shallowScaleTensor,
        *shallowBiasTensor,
        *shallowMeanTensor,
        *shallowVarianceTensor,
        *shallowYTensor,
        epsilon);

    BatchnormFwdInferenceWithVariancePlan fwdPlan(std::move(params));
    fwdPlan.execute(planTensorBundle.toHostVariantPack());

    const auto& directY = *directTensorBundle.tensors[attributes.y_tensor_uid()];
    const auto& planY = *planTensorBundle.tensors[attributes.y_tensor_uid()];
    ASSERT_EQ(directY.elementSpace(), planY.elementSpace());
    EXPECT_EQ(std::memcmp(directTensorBundle.tensors[attributes.y_tensor_uid()]->rawHostData(),
                          planTensorBundle.tensors[attributes.y_tensor_uid()]->rawHostData(),
                          directY.elementSpace() * sizeof(Half)),
              0);
}
