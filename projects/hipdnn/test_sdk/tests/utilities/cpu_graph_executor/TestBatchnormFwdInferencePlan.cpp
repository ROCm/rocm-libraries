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
#include <hipdnn_test_sdk/utilities/DynamicTolerancesBatchNorm.hpp>
#include <hipdnn_test_sdk/utilities/Seeds.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/BatchnormFwdInferencePlan.hpp>

using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_test_sdk::detail;
using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_flatbuffers_sdk::flatbuffer_utilities;
using namespace ::testing;
using namespace hipdnn_sdk_test_utils;

class TestBatchnormFwdPlan : public ::testing::Test
{
protected:
    static void
        initTensorValues(hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& tensorAttr,
                         DataType dataType,
                         const std::vector<int64_t>& dims,
                         const std::vector<int64_t>& strides,
                         int64_t uid)
    {
        tensorAttr.data_type = dataType;
        tensorAttr.dims = dims;
        tensorAttr.strides = strides;
        tensorAttr.uid = uid;
    }
};

TEST_F(TestBatchnormFwdPlan, ExecutePlan)
{
    // Tensor ranges from BatchnormFwdTensorBundle:
    // x=[0,1], scale=[0,1], bias=[0,1], mean=[0,1], invVar=[1,3]
    const auto tolerance = batchnorm::calculateBatchnormInferenceTolerance<float, float>(
        0.0, 1.0, 0.0, 1.0, 1.0, 3.0, 0.0, 1.0, 0.0, 1.0);
    const std::vector<int64_t> dims = {6, 3, 32, 32};
    const unsigned int seed = getGlobalTestSeed();
    const auto graph = buildBatchnormFwdInferenceGraph(DataType::FLOAT,
                                                       DataType::FLOAT,
                                                       DataType::FLOAT,
                                                       DataType::FLOAT,
                                                       dims,
                                                       TensorLayout::NHWC);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());
    const INodeWrapper& node = graphWrapper.getNodeWrapper(0);
    BatchnormFwdTensorBundle planTensorBundle(node, graphWrapper.getTensorMap(), seed);
    BatchnormFwdTensorBundle directTensorBundle(node, graphWrapper.getTensorMap(), seed);

    const auto& attributes
        = node.attributesAs<hipdnn_flatbuffers_sdk::data_objects::BatchnormInferenceAttributes>();
    const auto& tensorMap = graphWrapper.getTensorMap();
    BatchnormFwdInferenceParams params(*tensorMap.at(attributes.x_tensor_uid()),
                                       *tensorMap.at(attributes.y_tensor_uid()),
                                       *tensorMap.at(attributes.scale_tensor_uid()),
                                       *tensorMap.at(attributes.bias_tensor_uid()),
                                       *tensorMap.at(attributes.mean_tensor_uid()),
                                       *tensorMap.at(attributes.inv_variance_tensor_uid()));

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
    const auto shallowInvVarTensor = createShallowTensor<float>(
        params.invVarianceTensor,
        directTensorBundle.tensors[attributes.inv_variance_tensor_uid()]->rawHostData());
    const auto shallowYTensor = createShallowTensor<float>(
        params.yTensor, directTensorBundle.tensors[attributes.y_tensor_uid()]->rawHostData());

    CpuFpReferenceBatchnorm::fwdInference(*shallowXTensor,
                                          *shallowScaleTensor,
                                          *shallowBiasTensor,
                                          *shallowMeanTensor,
                                          *shallowInvVarTensor,
                                          *shallowYTensor);

    BatchnormFwdPlan fwdPlan(std::move(params));
    fwdPlan.execute(variantPack);

    const CpuFpReferenceValidation<float> cpuRefOutputValidation(tolerance, tolerance);
    EXPECT_TRUE(cpuRefOutputValidation.allClose(
        *directTensorBundle.tensors[attributes.y_tensor_uid()].get(),
        *planTensorBundle.tensors[attributes.y_tensor_uid()].get()));
}

TEST(TestBatchnormFwdInferencePlanBuilder, PlanConstruction)
{
    const std::vector<int64_t> dims = {1, 1, 1, 1};
    const auto graph = buildBatchnormFwdInferenceGraph(DataType::FLOAT,
                                                       DataType::FLOAT,
                                                       DataType::FLOAT,
                                                       DataType::FLOAT,
                                                       dims,
                                                       TensorLayout::NHWC);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());

    const BatchnormFwdInferencePlanBuilder patient;

    const auto builtPlan = patient.buildNodePlan(graphWrapper, graphWrapper.getNode(0));

    const bool result = dynamic_cast<BatchnormFwdPlan*>(builtPlan.get()) != nullptr;
    EXPECT_TRUE(result);
}

TEST(TestBatchnormFwdInferencePlanBuilder, IsApplicable)
{
    const std::vector<int64_t> dims = {1, 1, 1, 1};
    const auto graph = buildBatchnormFwdInferenceGraph(DataType::FLOAT,
                                                       DataType::FLOAT,
                                                       DataType::FLOAT,
                                                       DataType::FLOAT,
                                                       dims,
                                                       TensorLayout::NHWC);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());

    const BatchnormFwdInferencePlanBuilder patient;

    EXPECT_TRUE(patient.isApplicable(graphWrapper.getNode(0), graphWrapper.getTensorMap()));

    // Any reference float storage type is applicable, not only the one the graph was built with.
    const auto halfGraph = buildBatchnormFwdInferenceGraph(
        DataType::HALF, DataType::HALF, DataType::HALF, DataType::HALF, dims, TensorLayout::NHWC);
    auto [halfSerialized, halfSerErr] = halfGraph->to_binary();
    ASSERT_TRUE(halfSerErr.is_good()) << halfSerErr.get_message();
    const GraphWrapper halfWrapper(halfSerialized.data(), halfSerialized.size());
    EXPECT_TRUE(patient.isApplicable(halfWrapper.getNode(0), halfWrapper.getTensorMap()));

    // Scale and bias share one type: a HALF scale beside a FLOAT bias is outside the rule.
    const auto* attributes = graphWrapper.getNode(0).attributes_as_BatchnormInferenceAttributes();
    ASSERT_NE(attributes, nullptr);
    auto tieBroken = graphWrapper.getTensorMap();
    tieBroken[attributes->scale_tensor_uid()]
        = halfWrapper.getTensorMap().at(attributes->scale_tensor_uid());
    EXPECT_FALSE(patient.isApplicable(graphWrapper.getNode(0), tieBroken));

    auto tensorMapCopy = graphWrapper.getTensorMap();
    tensorMapCopy.erase(6);
    EXPECT_FALSE(patient.isApplicable(graphWrapper.getNode(0), tensorMapCopy));
}

// x and y are HALF and the parameters and compute are FLOAT: the plan loads x into a FLOAT copy,
// runs the FLOAT kernel and stores y back as HALF. That is the arithmetic of the kernel run on the
// HALF tensors directly with FLOAT compute, so the two outputs match bit for bit.
TEST_F(TestBatchnormFwdPlan, ExecutePlanHalfStorageFloatComputeIsBitIdentical)
{
    using Half = hipdnn_data_sdk::types::half;
    const std::vector<int64_t> dims = {2, 3, 8, 8};
    const unsigned int seed = getGlobalTestSeed();
    const auto graph = buildBatchnormFwdInferenceGraph(DataType::HALF,
                                                       DataType::FLOAT,
                                                       DataType::FLOAT,
                                                       DataType::FLOAT,
                                                       dims,
                                                       TensorLayout::NHWC);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());
    const INodeWrapper& node = graphWrapper.getNodeWrapper(0);
    BatchnormFwdTensorBundle planTensorBundle(node, graphWrapper.getTensorMap(), seed);
    BatchnormFwdTensorBundle directTensorBundle(node, graphWrapper.getTensorMap(), seed);

    const auto& attributes
        = node.attributesAs<hipdnn_flatbuffers_sdk::data_objects::BatchnormInferenceAttributes>();
    const auto& tensorMap = graphWrapper.getTensorMap();
    BatchnormFwdInferenceParams params(*tensorMap.at(attributes.x_tensor_uid()),
                                       *tensorMap.at(attributes.y_tensor_uid()),
                                       *tensorMap.at(attributes.scale_tensor_uid()),
                                       *tensorMap.at(attributes.bias_tensor_uid()),
                                       *tensorMap.at(attributes.mean_tensor_uid()),
                                       *tensorMap.at(attributes.inv_variance_tensor_uid()),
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
    const auto shallowInvVarTensor = createShallowTensor<float>(
        params.invVarianceTensor,
        directTensorBundle.tensors[attributes.inv_variance_tensor_uid()]->rawHostData());
    const auto shallowYTensor = createShallowTensor<Half>(
        params.yTensor, directTensorBundle.tensors[attributes.y_tensor_uid()]->rawHostData());

    CpuFpReferenceBatchnorm::fwdInference<Half, float, float, Half, float>(*shallowXTensor,
                                                                           *shallowScaleTensor,
                                                                           *shallowBiasTensor,
                                                                           *shallowMeanTensor,
                                                                           *shallowInvVarTensor,
                                                                           *shallowYTensor);

    BatchnormFwdPlan fwdPlan(std::move(params));
    fwdPlan.execute(planTensorBundle.toHostVariantPack());

    const auto& directY = *directTensorBundle.tensors[attributes.y_tensor_uid()];
    const auto& planY = *planTensorBundle.tensors[attributes.y_tensor_uid()];
    ASSERT_EQ(directY.elementSpace(), planY.elementSpace());
    EXPECT_EQ(std::memcmp(directTensorBundle.tensors[attributes.y_tensor_uid()]->rawHostData(),
                          planTensorBundle.tensors[attributes.y_tensor_uid()]->rawHostData(),
                          directY.elementSpace() * sizeof(Half)),
              0);
}
