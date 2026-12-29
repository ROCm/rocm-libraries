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
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/RMSNormBwdPlan.hpp>

using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_test_sdk::detail;
using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_flatbuffers_sdk::flatbuffer_utilities;
using namespace ::testing;
using namespace hipdnn_sdk_test_utils;

TEST(TestRMSNormBwdPlanBuilder, PlanConstruction)
{
    const std::vector<int64_t> dims = {1, 2, 3, 4};
    const auto graph = buildRMSNormBwdGraph(
        DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, dims, TensorLayout::NCHW);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());

    const RMSNormBwdPlanBuilder builder;

    const auto builtPlan = builder.buildNodePlan(graphWrapper, graphWrapper.getNode(0));

    const bool result = dynamic_cast<RMSNormBwdPlan*>(builtPlan.get()) != nullptr;
    EXPECT_TRUE(result);
}

TEST(TestRMSNormBwdPlanBuilder, IsApplicable)
{
    const std::vector<int64_t> dims = {1, 2, 3, 4};
    const auto graph = buildRMSNormBwdGraph(
        DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, dims, TensorLayout::NHWC);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());

    const RMSNormBwdPlanBuilder floatPlanBuilder;
    EXPECT_TRUE(
        floatPlanBuilder.isApplicable(graphWrapper.getNode(0), graphWrapper.getTensorMap()));

    // A tensor the node names must be in the graph
    const auto invRmsUid
        = graphWrapper.getNode(0).attributes_as_RMSNormBackwardAttributes()->inv_rms_tensor_uid();
    auto tensorMapCopy = graphWrapper.getTensorMap();
    tensorMapCopy.erase(invRmsUid);
    EXPECT_FALSE(floatPlanBuilder.isApplicable(graphWrapper.getNode(0), tensorMapCopy));
}

TEST(TestRMSNormBwdPlan, ExecutePlan)
{
    const std::vector<int64_t> dims = {4, 8, 16, 32};
    const unsigned int seed = getGlobalTestSeed();

    const auto graph = buildRMSNormBwdGraph(
        DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, dims, TensorLayout::NHWC);

    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());
    const INodeWrapper& node = graphWrapper.getNodeWrapper(0);

    RMSNormBwdTensorBundle planTensorBundle(node, graphWrapper.getTensorMap(), seed);
    RMSNormBwdTensorBundle directTensorBundle(node, graphWrapper.getTensorMap(), seed);

    const auto& attributes
        = node.attributesAs<hipdnn_flatbuffers_sdk::data_objects::RMSNormBackwardAttributes>();
    const auto& tensorMap = graphWrapper.getTensorMap();

    RMSNormBwdParams params(*tensorMap.at(attributes.dy_tensor_uid()),
                            *tensorMap.at(attributes.x_tensor_uid()),
                            *tensorMap.at(attributes.scale_tensor_uid()),
                            *tensorMap.at(attributes.inv_rms_tensor_uid()),
                            *tensorMap.at(attributes.dx_tensor_uid()),
                            *tensorMap.at(attributes.dscale_tensor_uid()));

    const std::unordered_map<int64_t, void*> variantPack = planTensorBundle.toHostVariantPack();

    const auto shallowDyTensor = createShallowTensor<float>(
        params.dyTensor, directTensorBundle.tensors[attributes.dy_tensor_uid()]->rawHostData());
    const auto shallowXTensor = createShallowTensor<float>(
        params.xTensor, directTensorBundle.tensors[attributes.x_tensor_uid()]->rawHostData());
    const auto shallowScaleTensor = createShallowTensor<float>(
        params.scaleTensor,
        directTensorBundle.tensors[attributes.scale_tensor_uid()]->rawHostData());
    const auto shallowInvRmsTensor = createShallowTensor<float>(
        params.invRmsTensor,
        directTensorBundle.tensors[attributes.inv_rms_tensor_uid()]->rawHostData());

    const auto shallowDxTensor = createShallowTensor<float>(
        params.dxTensor, directTensorBundle.tensors[attributes.dx_tensor_uid()]->rawHostData());
    const auto shallowDScaleTensor = createShallowTensor<float>(
        params.dscaleTensor,
        directTensorBundle.tensors[attributes.dscale_tensor_uid()]->rawHostData());

    CpuFpReferenceRMSNorm::backward<float, float, float, float, float>(*shallowDyTensor,
                                                                       *shallowXTensor,
                                                                       *shallowScaleTensor,
                                                                       *shallowInvRmsTensor,
                                                                       *shallowDxTensor,
                                                                       *shallowDScaleTensor);

    RMSNormBwdPlan bwdPlan(std::move(params));
    bwdPlan.execute(variantPack);

    const float tolerance = 1e-5f;
    const CpuFpReferenceValidation<float> cpuRefOutputValidation(tolerance, tolerance);

    EXPECT_TRUE(cpuRefOutputValidation.allClose(
        *directTensorBundle.tensors[attributes.dx_tensor_uid()].get(),
        *planTensorBundle.tensors[attributes.dx_tensor_uid()].get()));
    EXPECT_TRUE(cpuRefOutputValidation.allClose(
        *directTensorBundle.tensors[attributes.dscale_tensor_uid()].get(),
        *planTensorBundle.tensors[attributes.dscale_tensor_uid()].get()));
}

TEST(TestRMSNormBwdPlan, ExecutePlanWithOptionalDbias)
{
    const std::vector<int64_t> dims = {4, 8, 16, 32};
    const unsigned int seed = getGlobalTestSeed();

    const auto graph = buildRMSNormBwdGraph(
        DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, dims, TensorLayout::NHWC);

    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());
    const INodeWrapper& node = graphWrapper.getNodeWrapper(0);

    RMSNormBwdTensorBundle planTensorBundle(node, graphWrapper.getTensorMap(), seed);
    RMSNormBwdTensorBundle directTensorBundle(node, graphWrapper.getTensorMap(), seed);

    const auto& attributes
        = node.attributesAs<hipdnn_flatbuffers_sdk::data_objects::RMSNormBackwardAttributes>();
    const auto& tensorMap = graphWrapper.getTensorMap();

    RMSNormBwdParams params(*tensorMap.at(attributes.dy_tensor_uid()),
                            *tensorMap.at(attributes.x_tensor_uid()),
                            *tensorMap.at(attributes.scale_tensor_uid()),
                            *tensorMap.at(attributes.inv_rms_tensor_uid()),
                            *tensorMap.at(attributes.dx_tensor_uid()),
                            *tensorMap.at(attributes.dscale_tensor_uid()),
                            tensorMap.at(attributes.dbias_tensor_uid().value()));

    const std::unordered_map<int64_t, void*> variantPack = planTensorBundle.toHostVariantPack();

    const auto shallowDyTensor = createShallowTensor<float>(
        params.dyTensor, directTensorBundle.tensors[attributes.dy_tensor_uid()]->rawHostData());
    const auto shallowXTensor = createShallowTensor<float>(
        params.xTensor, directTensorBundle.tensors[attributes.x_tensor_uid()]->rawHostData());
    const auto shallowScaleTensor = createShallowTensor<float>(
        params.scaleTensor,
        directTensorBundle.tensors[attributes.scale_tensor_uid()]->rawHostData());
    const auto shallowInvRmsTensor = createShallowTensor<float>(
        params.invRmsTensor,
        directTensorBundle.tensors[attributes.inv_rms_tensor_uid()]->rawHostData());

    const auto shallowDxTensor = createShallowTensor<float>(
        params.dxTensor, directTensorBundle.tensors[attributes.dx_tensor_uid()]->rawHostData());
    const auto shallowDScaleTensor = createShallowTensor<float>(
        params.dscaleTensor,
        directTensorBundle.tensors[attributes.dscale_tensor_uid()]->rawHostData());
    const auto shallowDBiasTensor = createShallowTensor<float>(
        params.dbiasTensor.value(),
        directTensorBundle.tensors[attributes.dbias_tensor_uid().value()]->rawHostData());

    CpuFpReferenceRMSNorm::backward<float, float, float, float, float>(*shallowDyTensor,
                                                                       *shallowXTensor,
                                                                       *shallowScaleTensor,
                                                                       *shallowInvRmsTensor,
                                                                       *shallowDxTensor,
                                                                       *shallowDScaleTensor,
                                                                       shallowDBiasTensor.get());

    RMSNormBwdPlan bwdPlan(std::move(params));
    bwdPlan.execute(variantPack);

    const float tolerance = 1e-5f;
    const CpuFpReferenceValidation<float> cpuRefOutputValidation(tolerance, tolerance);

    EXPECT_TRUE(cpuRefOutputValidation.allClose(
        *directTensorBundle.tensors[attributes.dx_tensor_uid()].get(),
        *planTensorBundle.tensors[attributes.dx_tensor_uid()].get()));
    EXPECT_TRUE(cpuRefOutputValidation.allClose(
        *directTensorBundle.tensors[attributes.dscale_tensor_uid()].get(),
        *planTensorBundle.tensors[attributes.dscale_tensor_uid()].get()));
    EXPECT_TRUE(cpuRefOutputValidation.allClose(
        *directTensorBundle.tensors[attributes.dbias_tensor_uid().value()].get(),
        *planTensorBundle.tensors[attributes.dbias_tensor_uid().value()].get()));
}

template <typename XT, typename ScaleT, typename ComputeT>
struct RMSNormBwdPlanTypes
{
    using X = XT;
    using Scale = ScaleT;
    using Compute = ComputeT;
};

// Mixed storage types, and every compute type the rule accepts: the plan converts operands at
// run time and must match the reference instantiated on those storage types.
using RMSNormBwdMixedTypes = ::testing::Types<RMSNormBwdPlanTypes<half, float, float>,
                                              RMSNormBwdPlanTypes<bfloat16, float, float>,
                                              RMSNormBwdPlanTypes<half, half, float>,
                                              RMSNormBwdPlanTypes<half, half, half>,
                                              RMSNormBwdPlanTypes<bfloat16, bfloat16, bfloat16>,
                                              RMSNormBwdPlanTypes<float, float, double>>;

template <class T>
class RMSNormBwdPlanTyped : public ::testing::Test
{
};

TYPED_TEST_SUITE(RMSNormBwdPlanTyped, RMSNormBwdMixedTypes, );

TYPED_TEST(RMSNormBwdPlanTyped, ExecutePlanMatchesTypedReference)
{
    using XType = typename TypeParam::X;
    using ScaleType = typename TypeParam::Scale;
    using ComputeType = typename TypeParam::Compute;

    const std::vector<int64_t> dims = {4, 3, 8, 8};
    const unsigned int seed = getGlobalTestSeed();
    const auto graph = buildRMSNormBwdGraph(nativeTypeToDataType<XType>(),
                                            nativeTypeToDataType<ScaleType>(),
                                            nativeTypeToDataType<ComputeType>(),
                                            dims,
                                            TensorLayout::NHWC);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());
    const INodeWrapper& node = graphWrapper.getNodeWrapper(0);
    RMSNormBwdTensorBundle planTensorBundle(node, graphWrapper.getTensorMap(), seed);
    RMSNormBwdTensorBundle directTensorBundle(node, graphWrapper.getTensorMap(), seed);

    const auto& attributes
        = node.attributesAs<hipdnn_flatbuffers_sdk::data_objects::RMSNormBackwardAttributes>();
    const auto& tensorMap = graphWrapper.getTensorMap();

    // The rule accepts this node and the plan builder applies to it
    const RMSNormBwdPlanBuilder builder;
    ASSERT_TRUE(builder.isApplicable(graphWrapper.getNode(0), tensorMap));

    ASSERT_TRUE(attributes.dbias_tensor_uid().has_value());
    RMSNormBwdParams params(*tensorMap.at(attributes.dy_tensor_uid()),
                            *tensorMap.at(attributes.x_tensor_uid()),
                            *tensorMap.at(attributes.scale_tensor_uid()),
                            *tensorMap.at(attributes.inv_rms_tensor_uid()),
                            *tensorMap.at(attributes.dx_tensor_uid()),
                            *tensorMap.at(attributes.dscale_tensor_uid()),
                            tensorMap.at(attributes.dbias_tensor_uid().value()),
                            graphWrapper.getNode(0).compute_data_type());

    const std::unordered_map<int64_t, void*> variantPack = planTensorBundle.toHostVariantPack();

    const auto shallowDyTensor = createShallowTensor<XType>(
        params.dyTensor, directTensorBundle.tensors[attributes.dy_tensor_uid()]->rawHostData());
    const auto shallowXTensor = createShallowTensor<XType>(
        params.xTensor, directTensorBundle.tensors[attributes.x_tensor_uid()]->rawHostData());
    const auto shallowScaleTensor = createShallowTensor<ScaleType>(
        params.scaleTensor,
        directTensorBundle.tensors[attributes.scale_tensor_uid()]->rawHostData());
    const auto shallowInvRmsTensor = createShallowTensor<ComputeType>(
        params.invRmsTensor,
        directTensorBundle.tensors[attributes.inv_rms_tensor_uid()]->rawHostData());
    const auto shallowDxTensor = createShallowTensor<XType>(
        params.dxTensor, directTensorBundle.tensors[attributes.dx_tensor_uid()]->rawHostData());
    const auto shallowDScaleTensor = createShallowTensor<ScaleType>(
        params.dscaleTensor,
        directTensorBundle.tensors[attributes.dscale_tensor_uid()]->rawHostData());
    const auto shallowDBiasTensor = createShallowTensor<ScaleType>(
        params.dbiasTensor.value(),
        directTensorBundle.tensors[attributes.dbias_tensor_uid().value()]->rawHostData());

    CpuFpReferenceRMSNorm::backward<XType, XType, ScaleType, XType, ComputeType>(
        *shallowDyTensor,
        *shallowXTensor,
        *shallowScaleTensor,
        *shallowInvRmsTensor,
        *shallowDxTensor,
        *shallowDScaleTensor,
        shallowDBiasTensor.get());

    RMSNormBwdPlan bwdPlan(std::move(params));
    bwdPlan.execute(variantPack);

    // The same arithmetic on the same values: the results are identical
    const CpuFpReferenceValidation<XType> dxValidation(0.0, 0.0);
    EXPECT_TRUE(dxValidation.allClose(*directTensorBundle.tensors[attributes.dx_tensor_uid()].get(),
                                      *planTensorBundle.tensors[attributes.dx_tensor_uid()].get()));
    const CpuFpReferenceValidation<ScaleType> weightsValidation(0.0, 0.0);
    EXPECT_TRUE(weightsValidation.allClose(
        *directTensorBundle.tensors[attributes.dscale_tensor_uid()].get(),
        *planTensorBundle.tensors[attributes.dscale_tensor_uid()].get()));
    EXPECT_TRUE(weightsValidation.allClose(
        *directTensorBundle.tensors[attributes.dbias_tensor_uid().value()].get(),
        *planTensorBundle.tensors[attributes.dbias_tensor_uid().value()].get()));
}
