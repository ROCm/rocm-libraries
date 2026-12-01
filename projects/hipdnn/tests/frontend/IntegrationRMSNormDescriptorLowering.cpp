// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/rmsnorm_attributes_generated.h>
#include <hipdnn_frontend.hpp>
#include <hipdnn_test_sdk/constants/RMSNormConstants.hpp>
#include <hipdnn_test_sdk/utilities/IntegrationTestFixture.hpp>
#include <hipdnn_test_sdk/utilities/LoweringTestHelpers.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <hipdnn_test_sdk/utilities/TestableGraph.hpp>
#include <hipdnn_test_sdk/utilities/ToVec.hpp>

#include "test_plugins/TestPluginConstants.hpp"

using namespace hipdnn_frontend;
using namespace hipdnn_frontend::graph;
using namespace hipdnn_tests::constants;
using hipdnn_tests::toVec;
using DataTypeSdk = hipdnn_flatbuffers_sdk::data_objects::DataType;
using NodeAttrType = hipdnn_flatbuffers_sdk::data_objects::NodeAttributes;
using NormFwdPhaseSdk = hipdnn_flatbuffers_sdk::data_objects::NormFwdPhase;
using hipdnn_tests::buildTensorMap;
using hipdnn_tests::IntegrationTestFixture;
using hipdnn_tests::lowerAndDeserialize;
using hipdnn_tests::TestableGraphLowering;

namespace
{

class IntegrationRMSNormDescriptorLowering : public IntegrationTestFixture
{
};

TEST_F(IntegrationRMSNormDescriptorLowering, RMSNormGraphRoundTrip)
{
    const auto graph = std::make_shared<TestableGraphLowering>();
    graph->set_name("TestRMSNormGraph")
        .set_io_data_type(DataType::FLOAT)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_compute_data_type(DataType::FLOAT);

    const auto x = std::make_shared<TensorAttributes>();
    x->set_uid(K_RMSNORM_TENSOR_X_UID).set_name("X").set_data_type(DataType::FLOAT);
    x->set_dim(toVec(K_RMSNORM_TENSOR_X_DIMS)).set_stride(toVec(K_RMSNORM_TENSOR_X_STRIDES));

    const auto scale = std::make_shared<TensorAttributes>();
    scale->set_uid(K_RMSNORM_TENSOR_SCALE_UID).set_name("Scale").set_data_type(DataType::FLOAT);
    scale->set_dim(toVec(K_RMSNORM_TENSOR_SCALE_DIMS))
        .set_stride(toVec(K_RMSNORM_TENSOR_SCALE_STRIDES));

    const auto epsilon = std::make_shared<TensorAttributes>(1e-5f);
    epsilon->set_uid(K_RMSNORM_TENSOR_EPSILON_UID).set_name("Epsilon");

    RMSNormAttributes rmsnormAttrs;
    rmsnormAttrs.set_name("rmsnorm_op");
    rmsnormAttrs.set_epsilon(epsilon);
    rmsnormAttrs.set_forward_phase(NormFwdPhase::TRAINING);

    auto outputs = graph->rmsnorm(x, scale, std::move(rmsnormAttrs));
    const auto& y = outputs[0];
    const auto& invRms = outputs[1];

    y->set_uid(K_RMSNORM_TENSOR_Y_UID).set_output(true).set_name("Y");
    ASSERT_NE(invRms, nullptr);
    invRms->set_uid(K_RMSNORM_TENSOR_INV_RMS_UID).set_output(true).set_name("InvRms");

    auto graphT = lowerAndDeserialize(*graph, _handle);

    EXPECT_EQ(graphT.compute_data_type, DataTypeSdk::FLOAT);
    EXPECT_EQ(graphT.intermediate_data_type, DataTypeSdk::FLOAT);
    EXPECT_EQ(graphT.io_data_type, DataTypeSdk::FLOAT);

    ASSERT_EQ(graphT.tensors.size(), 5u);

    auto tensorMap = buildTensorMap(graphT);

    ASSERT_NE(tensorMap.count(K_RMSNORM_TENSOR_X_UID), 0u);
    auto* xT = tensorMap[K_RMSNORM_TENSOR_X_UID];
    EXPECT_EQ(xT->name, "X");
    EXPECT_EQ(xT->data_type, DataTypeSdk::FLOAT);
    EXPECT_EQ(xT->dims, toVec(K_RMSNORM_TENSOR_X_DIMS));
    EXPECT_EQ(xT->strides, toVec(K_RMSNORM_TENSOR_X_STRIDES));
    EXPECT_FALSE(xT->virtual_);

    ASSERT_NE(tensorMap.count(K_RMSNORM_TENSOR_SCALE_UID), 0u);
    auto* scaleT = tensorMap[K_RMSNORM_TENSOR_SCALE_UID];
    EXPECT_EQ(scaleT->name, "Scale");
    EXPECT_EQ(scaleT->data_type, DataTypeSdk::FLOAT);

    ASSERT_NE(tensorMap.count(K_RMSNORM_TENSOR_EPSILON_UID), 0u);
    auto* epsilonT = tensorMap[K_RMSNORM_TENSOR_EPSILON_UID];
    EXPECT_EQ(epsilonT->name, "Epsilon");
    EXPECT_EQ(epsilonT->data_type, DataTypeSdk::FLOAT);

    ASSERT_NE(tensorMap.count(K_RMSNORM_TENSOR_Y_UID), 0u);
    auto* yT = tensorMap[K_RMSNORM_TENSOR_Y_UID];
    EXPECT_EQ(yT->name, "Y");
    EXPECT_EQ(yT->data_type, DataTypeSdk::FLOAT);
    EXPECT_FALSE(yT->virtual_);

    ASSERT_NE(tensorMap.count(K_RMSNORM_TENSOR_INV_RMS_UID), 0u);
    auto* invRmsT = tensorMap[K_RMSNORM_TENSOR_INV_RMS_UID];
    EXPECT_EQ(invRmsT->name, "InvRms");
    EXPECT_EQ(invRmsT->data_type, DataTypeSdk::FLOAT);

    ASSERT_EQ(graphT.nodes.size(), 1u);
    const auto& node = graphT.nodes[0];
    EXPECT_EQ(node->compute_data_type, DataTypeSdk::FLOAT);
    EXPECT_EQ(node->attributes.type, NodeAttrType::RMSNormAttributes);

    auto* rmsnorm = node->attributes.AsRMSNormAttributes();
    ASSERT_NE(rmsnorm, nullptr);

    EXPECT_EQ(rmsnorm->x_tensor_uid, K_RMSNORM_TENSOR_X_UID);
    EXPECT_EQ(rmsnorm->scale_tensor_uid, K_RMSNORM_TENSOR_SCALE_UID);
    EXPECT_EQ(rmsnorm->epsilon_tensor_uid, K_RMSNORM_TENSOR_EPSILON_UID);
    EXPECT_EQ(rmsnorm->y_tensor_uid, K_RMSNORM_TENSOR_Y_UID);
    ASSERT_TRUE(rmsnorm->inv_rms_tensor_uid.has_value());
    EXPECT_EQ(*rmsnorm->inv_rms_tensor_uid, K_RMSNORM_TENSOR_INV_RMS_UID);
    EXPECT_EQ(rmsnorm->forward_phase, NormFwdPhaseSdk::TRAINING);
}

TEST_F(IntegrationRMSNormDescriptorLowering, AutoAssignedUidsPreservedInRoundTrip)
{
    const auto graph = std::make_shared<TestableGraphLowering>();
    graph->set_name("AutoUidRMSNormGraph")
        .set_io_data_type(DataType::FLOAT)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_compute_data_type(DataType::FLOAT);

    const auto x = std::make_shared<TensorAttributes>();
    x->set_name("X").set_data_type(DataType::FLOAT);
    x->set_dim(toVec(K_RMSNORM_TENSOR_X_DIMS)).set_stride(toVec(K_RMSNORM_TENSOR_X_STRIDES));

    const auto scale = std::make_shared<TensorAttributes>();
    scale->set_name("Scale").set_data_type(DataType::FLOAT);
    scale->set_dim(toVec(K_RMSNORM_TENSOR_SCALE_DIMS))
        .set_stride(toVec(K_RMSNORM_TENSOR_SCALE_STRIDES));

    const auto epsilon = std::make_shared<TensorAttributes>(1e-5f);
    epsilon->set_name("Epsilon");

    RMSNormAttributes rmsnormAttrs;
    rmsnormAttrs.set_epsilon(epsilon);
    rmsnormAttrs.set_forward_phase(NormFwdPhase::TRAINING);

    auto outputs = graph->rmsnorm(x, scale, std::move(rmsnormAttrs));
    outputs[0]->set_output(true);
    if(outputs[1])
    {
        outputs[1]->set_output(true);
    }

    auto graphT = lowerAndDeserialize(*graph, _handle);

    ASSERT_EQ(graphT.tensors.size(), 5u);
    std::unordered_set<int64_t> uids;
    for(const auto& t : graphT.tensors)
    {
        uids.insert(t->uid);
    }
    EXPECT_EQ(uids.size(), 5u)
        << "Tensor UIDs are not unique"; // NOLINT(readability-implicit-bool-conversion)

    ASSERT_EQ(graphT.nodes.size(), 1u);
    auto* rmsnorm = graphT.nodes[0]->attributes.AsRMSNormAttributes();
    ASSERT_NE(rmsnorm, nullptr);

    EXPECT_TRUE(uids.count(rmsnorm->x_tensor_uid) > 0)
        << "X tensor UID " << rmsnorm->x_tensor_uid
        << " not found in graph tensors"; // NOLINT(readability-implicit-bool-conversion)
    EXPECT_TRUE(uids.count(rmsnorm->scale_tensor_uid) > 0)
        << "Scale tensor UID " << rmsnorm->scale_tensor_uid
        << " not found in graph tensors"; // NOLINT(readability-implicit-bool-conversion)
    EXPECT_TRUE(uids.count(rmsnorm->epsilon_tensor_uid) > 0)
        << "Epsilon tensor UID " << rmsnorm->epsilon_tensor_uid
        << " not found in graph tensors"; // NOLINT(readability-implicit-bool-conversion)
    EXPECT_TRUE(uids.count(rmsnorm->y_tensor_uid) > 0)
        << "Y tensor UID " << rmsnorm->y_tensor_uid
        << " not found in graph tensors"; // NOLINT(readability-implicit-bool-conversion)
    if(rmsnorm->inv_rms_tensor_uid.has_value())
    {
        EXPECT_TRUE(uids.count(*rmsnorm->inv_rms_tensor_uid) > 0)
            << "InvRms tensor UID "
            << *rmsnorm->inv_rms_tensor_uid // NOLINT(readability-implicit-bool-conversion)
            << " not found in graph tensors"; // NOLINT(readability-implicit-bool-conversion)
    }

    std::unordered_set<int64_t> nodeUids = {rmsnorm->x_tensor_uid,
                                            rmsnorm->scale_tensor_uid,
                                            rmsnorm->epsilon_tensor_uid,
                                            rmsnorm->y_tensor_uid};
    if(rmsnorm->inv_rms_tensor_uid.has_value())
    {
        nodeUids.insert(*rmsnorm->inv_rms_tensor_uid);
    }
    EXPECT_EQ(nodeUids.size(), 5u)
        << "RMSNorm node tensor UIDs are not distinct"; // NOLINT(readability-implicit-bool-conversion)
}

TEST_F(IntegrationRMSNormDescriptorLowering, RMSNormWithBiasRoundTrip)
{
    const auto graph = std::make_shared<TestableGraphLowering>();
    graph->set_name("BiasRMSNormGraph")
        .set_io_data_type(DataType::FLOAT)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_compute_data_type(DataType::FLOAT);

    const auto x = std::make_shared<TensorAttributes>();
    x->set_uid(K_RMSNORM_TENSOR_X_UID).set_name("X").set_data_type(DataType::FLOAT);
    x->set_dim(toVec(K_RMSNORM_TENSOR_X_DIMS)).set_stride(toVec(K_RMSNORM_TENSOR_X_STRIDES));

    const auto scale = std::make_shared<TensorAttributes>();
    scale->set_uid(K_RMSNORM_TENSOR_SCALE_UID).set_name("Scale").set_data_type(DataType::FLOAT);
    scale->set_dim(toVec(K_RMSNORM_TENSOR_SCALE_DIMS))
        .set_stride(toVec(K_RMSNORM_TENSOR_SCALE_STRIDES));

    const auto epsilon = std::make_shared<TensorAttributes>(1e-5f);
    epsilon->set_uid(K_RMSNORM_TENSOR_EPSILON_UID).set_name("Epsilon");

    const auto bias = std::make_shared<TensorAttributes>();
    bias->set_uid(K_RMSNORM_TENSOR_BIAS_UID).set_name("Bias").set_data_type(DataType::FLOAT);
    bias->set_dim(toVec(K_RMSNORM_TENSOR_BIAS_DIMS))
        .set_stride(toVec(K_RMSNORM_TENSOR_BIAS_STRIDES));

    RMSNormAttributes rmsnormAttrs;
    rmsnormAttrs.set_name("rmsnorm_op");
    rmsnormAttrs.set_epsilon(epsilon);
    rmsnormAttrs.set_bias(bias);
    rmsnormAttrs.set_forward_phase(NormFwdPhase::TRAINING);

    auto outputs = graph->rmsnorm(x, scale, std::move(rmsnormAttrs));
    const auto& y = outputs[0];
    const auto& invRms = outputs[1];
    y->set_uid(K_RMSNORM_TENSOR_Y_UID).set_output(true).set_name("Y");
    ASSERT_NE(invRms, nullptr);
    invRms->set_uid(K_RMSNORM_TENSOR_INV_RMS_UID).set_output(true).set_name("InvRms");

    auto graphT = lowerAndDeserialize(*graph, _handle);

    ASSERT_EQ(graphT.tensors.size(), 6u);

    auto tensorMap = buildTensorMap(graphT);

    ASSERT_NE(tensorMap.count(K_RMSNORM_TENSOR_BIAS_UID), 0u);
    auto* biasT = tensorMap[K_RMSNORM_TENSOR_BIAS_UID];
    EXPECT_EQ(biasT->name, "Bias");
    EXPECT_EQ(biasT->data_type, DataTypeSdk::FLOAT);

    ASSERT_EQ(graphT.nodes.size(), 1u);
    auto* rmsnorm = graphT.nodes[0]->attributes.AsRMSNormAttributes();
    ASSERT_NE(rmsnorm, nullptr);
    ASSERT_TRUE(rmsnorm->bias_tensor_uid.has_value());
    EXPECT_EQ(*rmsnorm->bias_tensor_uid, K_RMSNORM_TENSOR_BIAS_UID);
    ASSERT_TRUE(rmsnorm->inv_rms_tensor_uid.has_value());
    EXPECT_EQ(*rmsnorm->inv_rms_tensor_uid, K_RMSNORM_TENSOR_INV_RMS_UID);
    EXPECT_EQ(rmsnorm->forward_phase, NormFwdPhaseSdk::TRAINING);
}

TEST_F(IntegrationRMSNormDescriptorLowering, InferenceModeOmitsInvRms)
{
    const auto graph = std::make_shared<TestableGraphLowering>();
    graph->set_name("InferenceRMSNormGraph")
        .set_io_data_type(DataType::FLOAT)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_compute_data_type(DataType::FLOAT);

    const auto x = std::make_shared<TensorAttributes>();
    x->set_uid(K_RMSNORM_TENSOR_X_UID).set_name("X").set_data_type(DataType::FLOAT);
    x->set_dim(toVec(K_RMSNORM_TENSOR_X_DIMS)).set_stride(toVec(K_RMSNORM_TENSOR_X_STRIDES));

    const auto scale = std::make_shared<TensorAttributes>();
    scale->set_uid(K_RMSNORM_TENSOR_SCALE_UID).set_name("Scale").set_data_type(DataType::FLOAT);
    scale->set_dim(toVec(K_RMSNORM_TENSOR_SCALE_DIMS))
        .set_stride(toVec(K_RMSNORM_TENSOR_SCALE_STRIDES));

    const auto epsilon = std::make_shared<TensorAttributes>(1e-5f);
    epsilon->set_uid(K_RMSNORM_TENSOR_EPSILON_UID).set_name("Epsilon");

    RMSNormAttributes rmsnormAttrs;
    rmsnormAttrs.set_name("rmsnorm_op");
    rmsnormAttrs.set_epsilon(epsilon);
    rmsnormAttrs.set_forward_phase(NormFwdPhase::INFERENCE);

    auto outputs = graph->rmsnorm(x, scale, std::move(rmsnormAttrs));
    const auto& y = outputs[0];
    y->set_uid(K_RMSNORM_TENSOR_Y_UID).set_output(true).set_name("Y");

    auto graphT = lowerAndDeserialize(*graph, _handle);

    ASSERT_EQ(graphT.tensors.size(), 4u);

    ASSERT_EQ(graphT.nodes.size(), 1u);
    auto* rmsnorm = graphT.nodes[0]->attributes.AsRMSNormAttributes();
    ASSERT_NE(rmsnorm, nullptr);
    EXPECT_FALSE(rmsnorm->inv_rms_tensor_uid.has_value());
    EXPECT_FALSE(rmsnorm->bias_tensor_uid.has_value());
    EXPECT_EQ(rmsnorm->forward_phase, NormFwdPhaseSdk::INFERENCE);
}

} // namespace
