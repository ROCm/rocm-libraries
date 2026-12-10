// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include "RMSNormGraphUtils.hpp"
#include "RMSNormTensorBundles.hpp"
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceRMSNorm.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceValidation.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerances.hpp>
#include <hipdnn_test_sdk/utilities/Seeds.hpp>
#include <hipdnn_test_sdk/utilities/TestTolerances.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/RMSNormFwdPlan.hpp>

using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_test_sdk::detail;
using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_flatbuffers_sdk::flatbuffer_utilities;
using namespace ::testing;
using namespace hipdnn_sdk_test_utils;
namespace rmsnorm = hipdnn_test_sdk::utilities::rmsnorm;

TEST(TestRMSNormFwdPlan, ExecutePlan)
{
    const std::vector<int64_t> dims = {6, 3, 32, 32};
    const unsigned int seed = getGlobalTestSeed();
    const auto graph = buildRMSNormFwdGraph(
        DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, dims, TensorLayout::NHWC);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());
    const INodeWrapper& node = graphWrapper.getNodeWrapper(0);
    RMSNormFwdTensorBundle planTensorBundle(node, graphWrapper.getTensorMap(), seed);
    RMSNormFwdTensorBundle directTensorBundle(node, graphWrapper.getTensorMap(), seed);

    const auto& attributes
        = node.attributesAs<hipdnn_flatbuffers_sdk::data_objects::RMSNormAttributes>();
    const auto& tensorMap = graphWrapper.getTensorMap();

    const auto* invRmsPtr = attributes.inv_rms_tensor_uid().has_value()
                                ? tensorMap.at(attributes.inv_rms_tensor_uid().value())
                                : nullptr;
    RMSNormFwdParams params(*tensorMap.at(attributes.x_tensor_uid()),
                            *tensorMap.at(attributes.scale_tensor_uid()),
                            *tensorMap.at(attributes.epsilon_tensor_uid()),
                            *tensorMap.at(attributes.y_tensor_uid()),
                            invRmsPtr);

    const std::unordered_map<int64_t, void*> variantPack = planTensorBundle.toHostVariantPack();

    const double epsilon = hipdnn_flatbuffers_sdk::utilities::extractDoubleFromTensorValue(
        params.epsilonTensor, "Epsilon");

    const auto shallowXTensor = createShallowTensor<float>(
        params.xTensor, directTensorBundle.tensors[attributes.x_tensor_uid()]->rawHostData());
    const auto shallowScaleTensor = createShallowTensor<float>(
        params.scaleTensor,
        directTensorBundle.tensors[attributes.scale_tensor_uid()]->rawHostData());
    const auto shallowYTensor = createShallowTensor<float>(
        params.yTensor, directTensorBundle.tensors[attributes.y_tensor_uid()]->rawHostData());

    CpuFpReferenceRMSNorm::forward(*shallowXTensor, *shallowScaleTensor, *shallowYTensor, epsilon);

    RMSNormFwdPlan fwdPlan(std::move(params));
    fwdPlan.execute(variantPack);

    // x in [0, 1], scale in [0, 1], C=3, no bias
    const float tolerance
        = rmsnorm::calculateRMSNormFwdTolerance<float, float, float>(0.0, 1.0, 0.0, 1.0, dims[1]);
    const CpuFpReferenceValidation<float> cpuRefOutputValidation(tolerance, tolerance);
    EXPECT_TRUE(cpuRefOutputValidation.allClose(
        *directTensorBundle.tensors[attributes.y_tensor_uid()].get(),
        *planTensorBundle.tensors[attributes.y_tensor_uid()].get()));
}

TEST(TestRMSNormFwdPlan, ExecutePlanWithRuntimeEpsilonFromPack)
{
    const std::vector<int64_t> dims = {6, 3, 32, 32};
    const unsigned int seed = getGlobalTestSeed();

    // Runtime pass-by-value epsilon graph: epsilon carries no baked value; the
    // host value is delivered through the variant pack at execute.
    const auto runtimeGraph = buildRMSNormFwdGraph(DataType::FLOAT,
                                                   DataType::FLOAT,
                                                   DataType::FLOAT,
                                                   dims,
                                                   TensorLayout::NHWC,
                                                   /*runtimeEpsilon=*/true);
    auto [runtimeSerialized, runtimeErr] = runtimeGraph->to_binary();
    ASSERT_TRUE(runtimeErr.is_good()) << runtimeErr.get_message();
    const GraphWrapper runtimeWrapper(runtimeSerialized.data(), runtimeSerialized.size());
    const INodeWrapper& runtimeNode = runtimeWrapper.getNodeWrapper(0);
    RMSNormFwdTensorBundle runtimeBundle(runtimeNode, runtimeWrapper.getTensorMap(), seed);

    const auto& runtimeAttrs
        = runtimeNode.attributesAs<hipdnn_flatbuffers_sdk::data_objects::RMSNormAttributes>();
    const auto& runtimeMap = runtimeWrapper.getTensorMap();

    // Deliver the runtime epsilon host value in the variant pack.
    const float epsilonHostValue = 1e-5f;
    *static_cast<float*>(runtimeBundle.tensors[runtimeAttrs.epsilon_tensor_uid()]->rawHostData())
        = epsilonHostValue;

    const auto* runtimeInvRmsPtr = runtimeAttrs.inv_rms_tensor_uid().has_value()
                                       ? runtimeMap.at(runtimeAttrs.inv_rms_tensor_uid().value())
                                       : nullptr;
    RMSNormFwdParams runtimeParams(*runtimeMap.at(runtimeAttrs.x_tensor_uid()),
                                   *runtimeMap.at(runtimeAttrs.scale_tensor_uid()),
                                   *runtimeMap.at(runtimeAttrs.epsilon_tensor_uid()),
                                   *runtimeMap.at(runtimeAttrs.y_tensor_uid()),
                                   runtimeInvRmsPtr);
    const std::unordered_map<int64_t, void*> runtimePack = runtimeBundle.toHostVariantPack();
    RMSNormFwdPlan runtimePlan(std::move(runtimeParams));
    runtimePlan.execute(runtimePack);

    // Baked-epsilon reference graph with the same seed and the same epsilon value.
    const auto bakedGraph = buildRMSNormFwdGraph(
        DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, dims, TensorLayout::NHWC);
    auto [bakedSerialized, bakedErr] = bakedGraph->to_binary();
    ASSERT_TRUE(bakedErr.is_good()) << bakedErr.get_message();
    const GraphWrapper bakedWrapper(bakedSerialized.data(), bakedSerialized.size());
    const INodeWrapper& bakedNode = bakedWrapper.getNodeWrapper(0);
    RMSNormFwdTensorBundle bakedBundle(bakedNode, bakedWrapper.getTensorMap(), seed);

    const auto& bakedAttrs
        = bakedNode.attributesAs<hipdnn_flatbuffers_sdk::data_objects::RMSNormAttributes>();
    const auto& bakedMap = bakedWrapper.getTensorMap();
    const auto* bakedInvRmsPtr = bakedAttrs.inv_rms_tensor_uid().has_value()
                                     ? bakedMap.at(bakedAttrs.inv_rms_tensor_uid().value())
                                     : nullptr;
    RMSNormFwdParams bakedParams(*bakedMap.at(bakedAttrs.x_tensor_uid()),
                                 *bakedMap.at(bakedAttrs.scale_tensor_uid()),
                                 *bakedMap.at(bakedAttrs.epsilon_tensor_uid()),
                                 *bakedMap.at(bakedAttrs.y_tensor_uid()),
                                 bakedInvRmsPtr);
    const std::unordered_map<int64_t, void*> bakedPack = bakedBundle.toHostVariantPack();
    RMSNormFwdPlan bakedPlan(std::move(bakedParams));
    bakedPlan.execute(bakedPack);

    const float tolerance
        = rmsnorm::calculateRMSNormFwdTolerance<float, float, float>(0.0, 1.0, 0.0, 1.0, dims[1]);
    const CpuFpReferenceValidation<float> cpuRefOutputValidation(tolerance, tolerance);
    EXPECT_TRUE(
        cpuRefOutputValidation.allClose(*bakedBundle.tensors[bakedAttrs.y_tensor_uid()].get(),
                                        *runtimeBundle.tensors[runtimeAttrs.y_tensor_uid()].get()));
}

TEST(TestRMSNormFwdPlanBuilder, PlanConstruction)
{
    const std::vector<int64_t> dims = {1, 2, 1, 1};
    const auto graph = buildRMSNormFwdGraph(
        DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, dims, TensorLayout::NHWC);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());

    const RMSNormFwdPlanBuilder patient;

    const auto builtPlan = patient.buildNodePlan(graphWrapper, graphWrapper.getNode(0));

    const bool result = dynamic_cast<RMSNormFwdPlan*>(builtPlan.get()) != nullptr;
    EXPECT_TRUE(result);
}

TEST(TestRMSNormFwdPlanBuilder, IsApplicable)
{
    const std::vector<int64_t> dims = {1, 2, 1, 1};
    const auto graph = buildRMSNormFwdGraph(
        DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, dims, TensorLayout::NHWC);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());

    const RMSNormFwdPlanBuilder floatPlanBuilder;

    EXPECT_TRUE(
        floatPlanBuilder.isApplicable(graphWrapper.getNode(0), graphWrapper.getTensorMap()));

    // A tensor the node names must be in the graph
    const auto yUid = graphWrapper.getNode(0).attributes_as_RMSNormAttributes()->y_tensor_uid();
    auto tensorMapCopy = graphWrapper.getTensorMap();
    tensorMapCopy.erase(yUid);
    EXPECT_FALSE(floatPlanBuilder.isApplicable(graphWrapper.getNode(0), tensorMapCopy));
}

TEST(TestRMSNormFwdPlan, ExecutePlanWithBias)
{
    const std::vector<int64_t> dims = {4, 3, 16, 16};
    const unsigned int seed = getGlobalTestSeed();
    const auto graph = buildRMSNormFwdGraphWithBias(
        DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, dims, TensorLayout::NHWC);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());
    const INodeWrapper& node = graphWrapper.getNodeWrapper(0);
    RMSNormFwdWithBiasTensorBundle planTensorBundle(node, graphWrapper.getTensorMap(), seed);
    RMSNormFwdWithBiasTensorBundle directTensorBundle(node, graphWrapper.getTensorMap(), seed);

    const auto& attributes
        = node.attributesAs<hipdnn_flatbuffers_sdk::data_objects::RMSNormAttributes>();
    const auto& tensorMap = graphWrapper.getTensorMap();

    const auto* invRmsBiasPtr = attributes.inv_rms_tensor_uid().has_value()
                                    ? tensorMap.at(attributes.inv_rms_tensor_uid().value())
                                    : nullptr;
    ASSERT_TRUE(attributes.bias_tensor_uid().has_value());
    const auto* biasPtr = tensorMap.at(attributes.bias_tensor_uid().value());

    RMSNormFwdParams params(*tensorMap.at(attributes.x_tensor_uid()),
                            *tensorMap.at(attributes.scale_tensor_uid()),
                            *tensorMap.at(attributes.epsilon_tensor_uid()),
                            *tensorMap.at(attributes.y_tensor_uid()),
                            invRmsBiasPtr,
                            biasPtr);

    const double epsilon = hipdnn_flatbuffers_sdk::utilities::extractDoubleFromTensorValue(
        params.epsilonTensor, "Epsilon");

    const auto shallowXTensor = createShallowTensor<float>(
        params.xTensor, directTensorBundle.tensors[attributes.x_tensor_uid()]->rawHostData());
    const auto shallowScaleTensor = createShallowTensor<float>(
        params.scaleTensor,
        directTensorBundle.tensors[attributes.scale_tensor_uid()]->rawHostData());
    const auto shallowBiasTensor = createShallowTensor<float>(
        params.biasTensor.value(),
        directTensorBundle.tensors[attributes.bias_tensor_uid().value()]->rawHostData());
    const auto shallowYTensor = createShallowTensor<float>(
        params.yTensor, directTensorBundle.tensors[attributes.y_tensor_uid()]->rawHostData());

    CpuFpReferenceRMSNorm::forward<float, float, float, float>(*shallowXTensor,
                                                               *shallowScaleTensor,
                                                               *shallowYTensor,
                                                               epsilon,
                                                               nullptr,
                                                               shallowBiasTensor.get());

    const std::unordered_map<int64_t, void*> variantPack = planTensorBundle.toHostVariantPack();
    RMSNormFwdPlan fwdPlan(std::move(params));
    fwdPlan.execute(variantPack);

    // x in [0, 1], scale in [0, 1], C=3, bias in [-0.5, 0.5]
    const float tolerance = rmsnorm::calculateRMSNormFwdTolerance<float, float, float>(
        0.0, 1.0, 0.0, 1.0, dims[1], -0.5, 0.5);
    const CpuFpReferenceValidation<float> cpuRefOutputValidation(tolerance, tolerance);
    EXPECT_TRUE(cpuRefOutputValidation.allClose(
        *directTensorBundle.tensors[attributes.y_tensor_uid()].get(),
        *planTensorBundle.tensors[attributes.y_tensor_uid()].get()));
}

TEST(TestRMSNormFwdPlanBuilder, PlanConstructionWithBias)
{
    const std::vector<int64_t> dims = {1, 2, 1, 1};
    const auto graph = buildRMSNormFwdGraphWithBias(
        DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, dims, TensorLayout::NHWC);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());

    const RMSNormFwdPlanBuilder patient;

    const auto builtPlan = patient.buildNodePlan(graphWrapper, graphWrapper.getNode(0));

    const bool result = dynamic_cast<RMSNormFwdPlan*>(builtPlan.get()) != nullptr;
    EXPECT_TRUE(result);
}

TEST(TestRMSNormFwdPlanBuilder, IsApplicableWithBias)
{
    const std::vector<int64_t> dims = {1, 2, 1, 1};
    const auto graph = buildRMSNormFwdGraphWithBias(
        DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, dims, TensorLayout::NHWC);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());

    const RMSNormFwdPlanBuilder floatPlanBuilder;

    EXPECT_TRUE(
        floatPlanBuilder.isApplicable(graphWrapper.getNode(0), graphWrapper.getTensorMap()));
}

template <typename XT, typename ScaleT, typename ComputeT>
struct RMSNormFwdPlanTypes
{
    using X = XT;
    using Scale = ScaleT;
    using Compute = ComputeT;
};

// Mixed storage types, and every compute type the rule accepts: the plan converts operands at
// run time and must match the reference instantiated on those storage types.
using RMSNormFwdMixedTypes = ::testing::Types<RMSNormFwdPlanTypes<half, float, float>,
                                              RMSNormFwdPlanTypes<bfloat16, float, float>,
                                              RMSNormFwdPlanTypes<half, half, float>,
                                              RMSNormFwdPlanTypes<half, half, half>,
                                              RMSNormFwdPlanTypes<bfloat16, bfloat16, bfloat16>,
                                              RMSNormFwdPlanTypes<float, float, double>>;

template <class T>
class RMSNormFwdPlanTyped : public ::testing::Test
{
};

TYPED_TEST_SUITE(RMSNormFwdPlanTyped, RMSNormFwdMixedTypes, );

TYPED_TEST(RMSNormFwdPlanTyped, ExecutePlanMatchesTypedReference)
{
    using XType = typename TypeParam::X;
    using ScaleType = typename TypeParam::Scale;
    using ComputeType = typename TypeParam::Compute;

    const std::vector<int64_t> dims = {4, 3, 8, 8};
    const unsigned int seed = getGlobalTestSeed();
    const auto graph = buildRMSNormFwdGraphWithBias(nativeTypeToDataType<XType>(),
                                                    nativeTypeToDataType<ScaleType>(),
                                                    nativeTypeToDataType<ComputeType>(),
                                                    dims,
                                                    TensorLayout::NHWC);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());
    const INodeWrapper& node = graphWrapper.getNodeWrapper(0);
    RMSNormFwdWithBiasTensorBundle planTensorBundle(node, graphWrapper.getTensorMap(), seed);
    RMSNormFwdWithBiasTensorBundle directTensorBundle(node, graphWrapper.getTensorMap(), seed);

    const auto& attributes
        = node.attributesAs<hipdnn_flatbuffers_sdk::data_objects::RMSNormAttributes>();
    const auto& tensorMap = graphWrapper.getTensorMap();

    // The rule accepts this node and the plan builder applies to it
    const RMSNormFwdPlanBuilder builder;
    ASSERT_TRUE(builder.isApplicable(graphWrapper.getNode(0), tensorMap));

    ASSERT_TRUE(attributes.bias_tensor_uid().has_value());
    ASSERT_TRUE(attributes.inv_rms_tensor_uid().has_value());
    RMSNormFwdParams params(*tensorMap.at(attributes.x_tensor_uid()),
                            *tensorMap.at(attributes.scale_tensor_uid()),
                            *tensorMap.at(attributes.epsilon_tensor_uid()),
                            *tensorMap.at(attributes.y_tensor_uid()),
                            tensorMap.at(attributes.inv_rms_tensor_uid().value()),
                            tensorMap.at(attributes.bias_tensor_uid().value()),
                            graphWrapper.getNode(0).compute_data_type());

    const double epsilon = hipdnn_flatbuffers_sdk::utilities::extractDoubleFromTensorValue(
        params.epsilonTensor, "Epsilon");

    const auto shallowXTensor = createShallowTensor<XType>(
        params.xTensor, directTensorBundle.tensors[attributes.x_tensor_uid()]->rawHostData());
    const auto shallowScaleTensor = createShallowTensor<ScaleType>(
        params.scaleTensor,
        directTensorBundle.tensors[attributes.scale_tensor_uid()]->rawHostData());
    const auto shallowBiasTensor = createShallowTensor<ScaleType>(
        params.biasTensor.value(),
        directTensorBundle.tensors[attributes.bias_tensor_uid().value()]->rawHostData());
    const auto shallowYTensor = createShallowTensor<XType>(
        params.yTensor, directTensorBundle.tensors[attributes.y_tensor_uid()]->rawHostData());
    const auto shallowInvRmsTensor = createShallowTensor<ComputeType>(
        params.invRmsTensor.value(),
        directTensorBundle.tensors[attributes.inv_rms_tensor_uid().value()]->rawHostData());

    CpuFpReferenceRMSNorm::forward<XType, ScaleType, XType, ComputeType>(*shallowXTensor,
                                                                         *shallowScaleTensor,
                                                                         *shallowYTensor,
                                                                         epsilon,
                                                                         shallowInvRmsTensor.get(),
                                                                         shallowBiasTensor.get());

    const std::unordered_map<int64_t, void*> variantPack = planTensorBundle.toHostVariantPack();
    RMSNormFwdPlan fwdPlan(std::move(params));
    fwdPlan.execute(variantPack);

    // The same arithmetic on the same values: the results are identical
    const CpuFpReferenceValidation<XType> yValidation(0.0, 0.0);
    EXPECT_TRUE(yValidation.allClose(*directTensorBundle.tensors[attributes.y_tensor_uid()].get(),
                                     *planTensorBundle.tensors[attributes.y_tensor_uid()].get()));
    const CpuFpReferenceValidation<ComputeType> invRmsValidation(0.0, 0.0);
    EXPECT_TRUE(invRmsValidation.allClose(
        *directTensorBundle.tensors[attributes.inv_rms_tensor_uid().value()].get(),
        *planTensorBundle.tensors[attributes.inv_rms_tensor_uid().value()].get()));
}
