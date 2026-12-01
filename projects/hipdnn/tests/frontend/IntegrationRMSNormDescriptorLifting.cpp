// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <memory>
#include <unordered_set>
#include <vector>

#include <hipdnn_frontend.hpp>
#include <hipdnn_frontend/node/RMSNormNode.hpp>
#include <hipdnn_test_sdk/constants/RMSNormConstants.hpp>
#include <hipdnn_test_sdk/utilities/IntegrationTestFixture.hpp>
#include <hipdnn_test_sdk/utilities/LiftingTestHelpers.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <hipdnn_test_sdk/utilities/TestableGraph.hpp>
#include <hipdnn_test_sdk/utilities/ToVec.hpp>

using namespace hipdnn_frontend;
using namespace hipdnn_frontend::graph;
using hipdnn_tests::IntegrationTestFixture;
using hipdnn_tests::liftGraph;
using hipdnn_tests::liftGraphWithoutFinalization;
using hipdnn_tests::TestableGraphLifting;
using hipdnn_tests::toVec;
namespace rms_constants = hipdnn_tests::constants;

namespace
{
class IntegrationRMSNormDescriptorLifting : public IntegrationTestFixture
{
protected:
    static std::shared_ptr<TestableGraphLifting> buildTrainingGraph()
    {
        auto graph = std::make_shared<TestableGraphLifting>();
        graph->set_name("RMSNormLiftingTest")
            .set_compute_data_type(DataType::FLOAT)
            .set_intermediate_data_type(DataType::FLOAT)
            .set_io_data_type(DataType::FLOAT);

        const auto x = std::make_shared<TensorAttributes>();
        x->set_uid(rms_constants::K_RMSNORM_TENSOR_X_UID)
            .set_name("X")
            .set_data_type(DataType::FLOAT)
            .set_dim(toVec(rms_constants::K_RMSNORM_TENSOR_X_DIMS))
            .set_stride(toVec(rms_constants::K_RMSNORM_TENSOR_X_STRIDES));

        const auto scale = std::make_shared<TensorAttributes>();
        scale->set_uid(rms_constants::K_RMSNORM_TENSOR_SCALE_UID)
            .set_name("SCALE")
            .set_data_type(DataType::FLOAT)
            .set_dim(toVec(rms_constants::K_RMSNORM_TENSOR_SCALE_DIMS))
            .set_stride(toVec(rms_constants::K_RMSNORM_TENSOR_SCALE_STRIDES));

        const auto epsilon = std::make_shared<TensorAttributes>(1e-5f);
        epsilon->set_uid(rms_constants::K_RMSNORM_TENSOR_EPSILON_UID)
            .set_name("EPSILON")
            .set_data_type(DataType::FLOAT)
            .set_dim(toVec(rms_constants::K_RMSNORM_TENSOR_EPSILON_DIMS))
            .set_stride(toVec(rms_constants::K_RMSNORM_TENSOR_EPSILON_STRIDES));

        RMSNormAttributes rmsnormAttrs;
        rmsnormAttrs.set_name("rmsnorm_op");
        rmsnormAttrs.set_forward_phase(NormFwdPhase::TRAINING);
        rmsnormAttrs.set_epsilon(epsilon);

        auto [y, invRms] = graph->rmsnorm(x, scale, std::move(rmsnormAttrs));
        y->set_uid(rms_constants::K_RMSNORM_TENSOR_Y_UID).set_output(true).set_name("Y");
        invRms->set_uid(rms_constants::K_RMSNORM_TENSOR_INV_RMS_UID)
            .set_output(true)
            .set_name("INV_RMS");

        return graph;
    }
};

TEST_F(IntegrationRMSNormDescriptorLifting, RMSNormTrainingRoundTripViaCApi)
{
    const auto graph = buildTrainingGraph();

    const auto liftedGraph = liftGraph(*graph, _handle);
    ASSERT_NE(liftedGraph, nullptr);

    EXPECT_EQ(liftedGraph->get_compute_data_type(), DataType::FLOAT);
    EXPECT_EQ(liftedGraph->get_intermediate_data_type(), DataType::FLOAT);
    EXPECT_EQ(liftedGraph->get_io_data_type(), DataType::FLOAT);

    auto tensorMap = liftedGraph->getTensorsByUid();
    ASSERT_EQ(tensorMap.size(), 5u);

    ASSERT_NE(tensorMap.count(rms_constants::K_RMSNORM_TENSOR_X_UID), 0u);
    EXPECT_EQ(tensorMap[rms_constants::K_RMSNORM_TENSOR_X_UID]->get_name(), "X");
    EXPECT_EQ(tensorMap[rms_constants::K_RMSNORM_TENSOR_X_UID]->get_dim(),
              toVec(rms_constants::K_RMSNORM_TENSOR_X_DIMS));
    EXPECT_EQ(tensorMap[rms_constants::K_RMSNORM_TENSOR_X_UID]->get_stride(),
              toVec(rms_constants::K_RMSNORM_TENSOR_X_STRIDES));
    EXPECT_EQ(tensorMap[rms_constants::K_RMSNORM_TENSOR_X_UID]->get_data_type(), DataType::FLOAT);

    ASSERT_NE(tensorMap.count(rms_constants::K_RMSNORM_TENSOR_SCALE_UID), 0u);
    EXPECT_EQ(tensorMap[rms_constants::K_RMSNORM_TENSOR_SCALE_UID]->get_name(), "SCALE");
    EXPECT_EQ(tensorMap[rms_constants::K_RMSNORM_TENSOR_SCALE_UID]->get_dim(),
              toVec(rms_constants::K_RMSNORM_TENSOR_SCALE_DIMS));
    EXPECT_EQ(tensorMap[rms_constants::K_RMSNORM_TENSOR_SCALE_UID]->get_stride(),
              toVec(rms_constants::K_RMSNORM_TENSOR_SCALE_STRIDES));

    ASSERT_NE(tensorMap.count(rms_constants::K_RMSNORM_TENSOR_EPSILON_UID), 0u);
    const auto liftedEpsilon = tensorMap[rms_constants::K_RMSNORM_TENSOR_EPSILON_UID];
    EXPECT_EQ(liftedEpsilon->get_name(), "EPSILON");
    EXPECT_EQ(liftedEpsilon->get_dim(), toVec(rms_constants::K_RMSNORM_TENSOR_EPSILON_DIMS));
    EXPECT_EQ(liftedEpsilon->get_stride(), toVec(rms_constants::K_RMSNORM_TENSOR_EPSILON_STRIDES));
    EXPECT_EQ(liftedEpsilon->get_data_type(), DataType::FLOAT);
    EXPECT_TRUE(liftedEpsilon->get_is_pass_by_value());
    ASSERT_TRUE(liftedEpsilon->get_compile_time_constant<float>().has_value());
    EXPECT_FLOAT_EQ(liftedEpsilon->get_compile_time_constant<float>().value(), 1e-5f);

    ASSERT_NE(tensorMap.count(rms_constants::K_RMSNORM_TENSOR_Y_UID), 0u);
    EXPECT_EQ(tensorMap[rms_constants::K_RMSNORM_TENSOR_Y_UID]->get_name(), "Y");
    EXPECT_EQ(tensorMap[rms_constants::K_RMSNORM_TENSOR_Y_UID]->get_dim(),
              toVec(rms_constants::K_RMSNORM_TENSOR_Y_DIMS));
    EXPECT_EQ(tensorMap[rms_constants::K_RMSNORM_TENSOR_Y_UID]->get_stride(),
              toVec(rms_constants::K_RMSNORM_TENSOR_Y_STRIDES));
    EXPECT_EQ(tensorMap[rms_constants::K_RMSNORM_TENSOR_Y_UID]->get_data_type(), DataType::FLOAT);

    ASSERT_NE(tensorMap.count(rms_constants::K_RMSNORM_TENSOR_INV_RMS_UID), 0u);
    EXPECT_EQ(tensorMap[rms_constants::K_RMSNORM_TENSOR_INV_RMS_UID]->get_name(), "INV_RMS");
    EXPECT_EQ(tensorMap[rms_constants::K_RMSNORM_TENSOR_INV_RMS_UID]->get_dim(),
              toVec(rms_constants::K_RMSNORM_TENSOR_INV_RMS_DIMS));

    auto& subNodes = liftedGraph->getSubNodes();
    ASSERT_EQ(subNodes.size(), 1u);

    auto* rmsNode = dynamic_cast<RMSNormNode*>(subNodes[0].get());
    ASSERT_NE(rmsNode, nullptr);

    EXPECT_EQ(rmsNode->attributes.get_forward_phase(), NormFwdPhase::TRAINING);
    EXPECT_EQ(rmsNode->attributes.get_name(), "rmsnorm_op");

    EXPECT_EQ(rmsNode->attributes.get_x()->get_uid(), rms_constants::K_RMSNORM_TENSOR_X_UID);
    EXPECT_EQ(rmsNode->attributes.get_scale()->get_uid(),
              rms_constants::K_RMSNORM_TENSOR_SCALE_UID);
    EXPECT_EQ(rmsNode->attributes.get_epsilon()->get_uid(),
              rms_constants::K_RMSNORM_TENSOR_EPSILON_UID);
    EXPECT_EQ(rmsNode->attributes.get_y()->get_uid(), rms_constants::K_RMSNORM_TENSOR_Y_UID);
    ASSERT_NE(rmsNode->attributes.get_inv_rms(), nullptr);
    EXPECT_EQ(rmsNode->attributes.get_inv_rms()->get_uid(),
              rms_constants::K_RMSNORM_TENSOR_INV_RMS_UID);
}

TEST_F(IntegrationRMSNormDescriptorLifting, RMSNormInferenceRoundTripViaCApi)
{
    const auto graph = std::make_shared<TestableGraphLifting>();
    graph->set_name("RMSNormInferenceLiftingTest")
        .set_compute_data_type(DataType::FLOAT)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_io_data_type(DataType::FLOAT);

    const auto x = std::make_shared<TensorAttributes>();
    x->set_uid(rms_constants::K_RMSNORM_TENSOR_X_UID)
        .set_name("X")
        .set_data_type(DataType::FLOAT)
        .set_dim(toVec(rms_constants::K_RMSNORM_TENSOR_X_DIMS))
        .set_stride(toVec(rms_constants::K_RMSNORM_TENSOR_X_STRIDES));

    const auto scale = std::make_shared<TensorAttributes>();
    scale->set_uid(rms_constants::K_RMSNORM_TENSOR_SCALE_UID)
        .set_name("SCALE")
        .set_data_type(DataType::FLOAT)
        .set_dim(toVec(rms_constants::K_RMSNORM_TENSOR_SCALE_DIMS))
        .set_stride(toVec(rms_constants::K_RMSNORM_TENSOR_SCALE_STRIDES));

    const auto epsilon = std::make_shared<TensorAttributes>(1e-5f);
    epsilon->set_uid(rms_constants::K_RMSNORM_TENSOR_EPSILON_UID)
        .set_name("EPSILON")
        .set_data_type(DataType::FLOAT)
        .set_dim(toVec(rms_constants::K_RMSNORM_TENSOR_EPSILON_DIMS))
        .set_stride(toVec(rms_constants::K_RMSNORM_TENSOR_EPSILON_STRIDES));

    RMSNormAttributes rmsnormAttrs;
    rmsnormAttrs.set_name("rmsnorm_inference_op");
    rmsnormAttrs.set_forward_phase(NormFwdPhase::INFERENCE);
    rmsnormAttrs.set_epsilon(epsilon);

    auto [y, invRms] = graph->rmsnorm(x, scale, std::move(rmsnormAttrs));
    y->set_uid(rms_constants::K_RMSNORM_TENSOR_Y_UID).set_output(true).set_name("Y");
    EXPECT_EQ(invRms, nullptr);

    const auto liftedGraph = liftGraph(*graph, _handle);
    ASSERT_NE(liftedGraph, nullptr);

    const auto tensorMap = liftedGraph->getTensorsByUid();
    ASSERT_EQ(tensorMap.size(), 4u);

    ASSERT_NE(tensorMap.count(rms_constants::K_RMSNORM_TENSOR_X_UID), 0u);
    ASSERT_NE(tensorMap.count(rms_constants::K_RMSNORM_TENSOR_SCALE_UID), 0u);
    ASSERT_NE(tensorMap.count(rms_constants::K_RMSNORM_TENSOR_EPSILON_UID), 0u);
    ASSERT_NE(tensorMap.count(rms_constants::K_RMSNORM_TENSOR_Y_UID), 0u);

    EXPECT_EQ(tensorMap.count(rms_constants::K_RMSNORM_TENSOR_INV_RMS_UID), 0u);

    auto& subNodes = liftedGraph->getSubNodes();
    ASSERT_EQ(subNodes.size(), 1u);

    auto* rmsNode = dynamic_cast<RMSNormNode*>(subNodes[0].get());
    ASSERT_NE(rmsNode, nullptr);

    EXPECT_EQ(rmsNode->attributes.get_forward_phase(), NormFwdPhase::INFERENCE);
    EXPECT_EQ(rmsNode->attributes.get_name(), "rmsnorm_inference_op");

    EXPECT_EQ(rmsNode->attributes.get_inv_rms(), nullptr);
}

TEST_F(IntegrationRMSNormDescriptorLifting, RMSNormTensorSharingPreserved)
{
    const auto graph = buildTrainingGraph();
    graph->set_name("RMSNormTensorSharingTest");

    const auto liftedGraph = liftGraph(*graph, _handle);
    ASSERT_NE(liftedGraph, nullptr);

    auto tensorMap = liftedGraph->getTensorsByUid();
    auto& subNodes = liftedGraph->getSubNodes();
    ASSERT_EQ(subNodes.size(), 1u);

    auto* rmsNode = dynamic_cast<RMSNormNode*>(subNodes[0].get());
    ASSERT_NE(rmsNode, nullptr);

    EXPECT_EQ(tensorMap[rms_constants::K_RMSNORM_TENSOR_X_UID].get(),
              rmsNode->attributes.get_x().get());
    EXPECT_EQ(tensorMap[rms_constants::K_RMSNORM_TENSOR_SCALE_UID].get(),
              rmsNode->attributes.get_scale().get());
    EXPECT_EQ(tensorMap[rms_constants::K_RMSNORM_TENSOR_EPSILON_UID].get(),
              rmsNode->attributes.get_epsilon().get());
    EXPECT_EQ(tensorMap[rms_constants::K_RMSNORM_TENSOR_Y_UID].get(),
              rmsNode->attributes.get_y().get());
    EXPECT_EQ(tensorMap[rms_constants::K_RMSNORM_TENSOR_INV_RMS_UID].get(),
              rmsNode->attributes.get_inv_rms().get());
}

TEST_F(IntegrationRMSNormDescriptorLifting, RMSNormLiftWithoutFinalization)
{
    const auto graph = buildTrainingGraph();
    graph->set_name("RMSNormFlatBufferLiftTest");

    const auto liftedGraph = liftGraphWithoutFinalization(*graph);
    ASSERT_NE(liftedGraph, nullptr);

    EXPECT_EQ(liftedGraph->get_compute_data_type(), DataType::FLOAT);

    auto& subNodes = liftedGraph->getSubNodes();
    ASSERT_EQ(subNodes.size(), 1u);

    auto* rmsNode = dynamic_cast<RMSNormNode*>(subNodes[0].get());
    ASSERT_NE(rmsNode, nullptr);

    EXPECT_EQ(rmsNode->attributes.get_forward_phase(), NormFwdPhase::TRAINING);
    EXPECT_EQ(rmsNode->attributes.get_name(), "rmsnorm_op");
    EXPECT_EQ(rmsNode->attributes.get_x()->get_uid(), rms_constants::K_RMSNORM_TENSOR_X_UID);
    EXPECT_EQ(rmsNode->attributes.get_scale()->get_uid(),
              rms_constants::K_RMSNORM_TENSOR_SCALE_UID);
    EXPECT_EQ(rmsNode->attributes.get_epsilon()->get_uid(),
              rms_constants::K_RMSNORM_TENSOR_EPSILON_UID);
    EXPECT_EQ(rmsNode->attributes.get_y()->get_uid(), rms_constants::K_RMSNORM_TENSOR_Y_UID);
    ASSERT_NE(rmsNode->attributes.get_inv_rms(), nullptr);
    EXPECT_EQ(rmsNode->attributes.get_inv_rms()->get_uid(),
              rms_constants::K_RMSNORM_TENSOR_INV_RMS_UID);

    auto tensorMap = liftedGraph->getTensorsByUid();
    ASSERT_EQ(tensorMap.size(), 5u);
    EXPECT_EQ(tensorMap[rms_constants::K_RMSNORM_TENSOR_X_UID]->get_dim(),
              toVec(rms_constants::K_RMSNORM_TENSOR_X_DIMS));
    EXPECT_EQ(tensorMap[rms_constants::K_RMSNORM_TENSOR_X_UID]->get_stride(),
              toVec(rms_constants::K_RMSNORM_TENSOR_X_STRIDES));
    EXPECT_EQ(tensorMap[rms_constants::K_RMSNORM_TENSOR_Y_UID]->get_dim(),
              toVec(rms_constants::K_RMSNORM_TENSOR_Y_DIMS));
    EXPECT_EQ(tensorMap[rms_constants::K_RMSNORM_TENSOR_Y_UID]->get_stride(),
              toVec(rms_constants::K_RMSNORM_TENSOR_Y_STRIDES));

    const auto liftedEpsilon = tensorMap[rms_constants::K_RMSNORM_TENSOR_EPSILON_UID];
    EXPECT_EQ(liftedEpsilon->get_dim(), toVec(rms_constants::K_RMSNORM_TENSOR_EPSILON_DIMS));
    EXPECT_EQ(liftedEpsilon->get_stride(), toVec(rms_constants::K_RMSNORM_TENSOR_EPSILON_STRIDES));
    EXPECT_TRUE(liftedEpsilon->get_is_pass_by_value());
    ASSERT_TRUE(liftedEpsilon->get_compile_time_constant<float>().has_value());
    EXPECT_FLOAT_EQ(liftedEpsilon->get_compile_time_constant<float>().value(), 1e-5f);
}

TEST_F(IntegrationRMSNormDescriptorLifting, RMSNormDeserializeViaBackendWithHandle)
{
    const auto graph = buildTrainingGraph();
    graph->set_name("RMSNormDeserializeTest");

    auto result = graph->validate();
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

    auto [data, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();

    const auto liftedGraph = std::make_shared<TestableGraphLifting>();
    result = liftedGraph->deserialize(_handle, data);
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

    EXPECT_EQ(liftedGraph->get_compute_data_type(), DataType::FLOAT);
    EXPECT_EQ(liftedGraph->get_intermediate_data_type(), DataType::FLOAT);
    EXPECT_EQ(liftedGraph->get_io_data_type(), DataType::FLOAT);

    auto& subNodes = liftedGraph->getSubNodes();
    ASSERT_EQ(subNodes.size(), 1u);

    auto* rmsNode = dynamic_cast<RMSNormNode*>(subNodes[0].get());
    ASSERT_NE(rmsNode, nullptr);

    EXPECT_EQ(rmsNode->attributes.get_forward_phase(), NormFwdPhase::TRAINING);
    EXPECT_EQ(rmsNode->attributes.get_name(), "rmsnorm_op");

    auto tensorMap = liftedGraph->getTensorsByUid();
    ASSERT_EQ(tensorMap.size(), 5u);
    EXPECT_EQ(tensorMap[rms_constants::K_RMSNORM_TENSOR_X_UID]->get_dim(),
              toVec(rms_constants::K_RMSNORM_TENSOR_X_DIMS));
    EXPECT_EQ(tensorMap[rms_constants::K_RMSNORM_TENSOR_SCALE_UID]->get_dim(),
              toVec(rms_constants::K_RMSNORM_TENSOR_SCALE_DIMS));
}

TEST_F(IntegrationRMSNormDescriptorLifting, RMSNormWithBiasRoundTrip)
{
    const auto graph = std::make_shared<TestableGraphLifting>();
    graph->set_name("BiasRMSNormLiftingTest")
        .set_compute_data_type(DataType::FLOAT)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_io_data_type(DataType::FLOAT);

    const auto x = std::make_shared<TensorAttributes>();
    x->set_uid(rms_constants::K_RMSNORM_TENSOR_X_UID)
        .set_name("X")
        .set_data_type(DataType::FLOAT)
        .set_dim(toVec(rms_constants::K_RMSNORM_TENSOR_X_DIMS))
        .set_stride(toVec(rms_constants::K_RMSNORM_TENSOR_X_STRIDES));

    const auto scale = std::make_shared<TensorAttributes>();
    scale->set_uid(rms_constants::K_RMSNORM_TENSOR_SCALE_UID)
        .set_name("SCALE")
        .set_data_type(DataType::FLOAT)
        .set_dim(toVec(rms_constants::K_RMSNORM_TENSOR_SCALE_DIMS))
        .set_stride(toVec(rms_constants::K_RMSNORM_TENSOR_SCALE_STRIDES));

    const auto epsilon = std::make_shared<TensorAttributes>(1e-5f);
    epsilon->set_uid(rms_constants::K_RMSNORM_TENSOR_EPSILON_UID)
        .set_name("EPSILON")
        .set_data_type(DataType::FLOAT)
        .set_dim(toVec(rms_constants::K_RMSNORM_TENSOR_EPSILON_DIMS))
        .set_stride(toVec(rms_constants::K_RMSNORM_TENSOR_EPSILON_STRIDES));

    const auto bias = std::make_shared<TensorAttributes>();
    bias->set_uid(rms_constants::K_RMSNORM_TENSOR_BIAS_UID)
        .set_name("BIAS")
        .set_data_type(DataType::FLOAT)
        .set_dim(toVec(rms_constants::K_RMSNORM_TENSOR_BIAS_DIMS))
        .set_stride(toVec(rms_constants::K_RMSNORM_TENSOR_BIAS_STRIDES));

    RMSNormAttributes rmsnormAttrs;
    rmsnormAttrs.set_name("rmsnorm_bias_op");
    rmsnormAttrs.set_forward_phase(NormFwdPhase::TRAINING);
    rmsnormAttrs.set_epsilon(epsilon);
    rmsnormAttrs.set_bias(bias);

    auto [y, invRms] = graph->rmsnorm(x, scale, std::move(rmsnormAttrs));
    y->set_uid(rms_constants::K_RMSNORM_TENSOR_Y_UID).set_output(true).set_name("Y");
    ASSERT_NE(invRms, nullptr);
    invRms->set_uid(rms_constants::K_RMSNORM_TENSOR_INV_RMS_UID)
        .set_output(true)
        .set_name("INV_RMS");

    const auto liftedGraph = liftGraph(*graph, _handle);
    ASSERT_NE(liftedGraph, nullptr);

    auto tensorMap = liftedGraph->getTensorsByUid();
    ASSERT_EQ(tensorMap.size(), 6u);

    ASSERT_NE(tensorMap.count(rms_constants::K_RMSNORM_TENSOR_BIAS_UID), 0u);
    EXPECT_EQ(tensorMap[rms_constants::K_RMSNORM_TENSOR_BIAS_UID]->get_name(), "BIAS");
    EXPECT_EQ(tensorMap[rms_constants::K_RMSNORM_TENSOR_BIAS_UID]->get_dim(),
              toVec(rms_constants::K_RMSNORM_TENSOR_BIAS_DIMS));

    auto& subNodes = liftedGraph->getSubNodes();
    ASSERT_EQ(subNodes.size(), 1u);

    auto* rmsNode = dynamic_cast<RMSNormNode*>(subNodes[0].get());
    ASSERT_NE(rmsNode, nullptr);

    ASSERT_NE(rmsNode->attributes.get_bias(), nullptr);
    EXPECT_EQ(rmsNode->attributes.get_bias()->get_uid(), rms_constants::K_RMSNORM_TENSOR_BIAS_UID);
    ASSERT_NE(rmsNode->attributes.get_inv_rms(), nullptr);
    EXPECT_EQ(rmsNode->attributes.get_inv_rms()->get_uid(),
              rms_constants::K_RMSNORM_TENSOR_INV_RMS_UID);
}

TEST_F(IntegrationRMSNormDescriptorLifting, AutoAssignedUidsPreservedInRoundTrip)
{
    const auto graph = std::make_shared<TestableGraphLifting>();
    graph->set_name("AutoUidRMSNormLiftingTest")
        .set_compute_data_type(DataType::FLOAT)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_io_data_type(DataType::FLOAT);

    const auto x = std::make_shared<TensorAttributes>();
    x->set_name("X")
        .set_data_type(DataType::FLOAT)
        .set_dim(toVec(rms_constants::K_RMSNORM_TENSOR_X_DIMS))
        .set_stride(toVec(rms_constants::K_RMSNORM_TENSOR_X_STRIDES));

    const auto scale = std::make_shared<TensorAttributes>();
    scale->set_name("SCALE")
        .set_data_type(DataType::FLOAT)
        .set_dim(toVec(rms_constants::K_RMSNORM_TENSOR_SCALE_DIMS))
        .set_stride(toVec(rms_constants::K_RMSNORM_TENSOR_SCALE_STRIDES));

    const auto epsilon = std::make_shared<TensorAttributes>(1e-5f);
    epsilon->set_name("EPSILON")
        .set_data_type(DataType::FLOAT)
        .set_dim(toVec(rms_constants::K_RMSNORM_TENSOR_EPSILON_DIMS))
        .set_stride(toVec(rms_constants::K_RMSNORM_TENSOR_EPSILON_STRIDES));

    RMSNormAttributes rmsnormAttrs;
    rmsnormAttrs.set_name("rmsnorm_auto_uid_op");
    rmsnormAttrs.set_forward_phase(NormFwdPhase::TRAINING);
    rmsnormAttrs.set_epsilon(epsilon);

    auto [y, invRms] = graph->rmsnorm(x, scale, std::move(rmsnormAttrs));
    y->set_output(true).set_name("Y");
    ASSERT_NE(invRms, nullptr);
    invRms->set_output(true).set_name("INV_RMS");

    const auto liftedGraph = liftGraph(*graph, _handle);
    ASSERT_NE(liftedGraph, nullptr);

    const auto tensorMap = liftedGraph->getTensorsByUid();
    ASSERT_EQ(tensorMap.size(), 5u);

    std::unordered_set<int64_t> uids;
    for(const auto& [uid, tensor] : tensorMap)
    {
        uids.insert(uid);
    }
    EXPECT_EQ(uids.size(), 5u)
        << "Tensor UIDs are not unique"; // NOLINT(readability-implicit-bool-conversion)

    auto& subNodes = liftedGraph->getSubNodes();
    ASSERT_EQ(subNodes.size(), 1u);

    auto* rmsNode = dynamic_cast<RMSNormNode*>(subNodes[0].get());
    ASSERT_NE(rmsNode, nullptr);

    EXPECT_EQ(rmsNode->attributes.get_name(), "rmsnorm_auto_uid_op");
    EXPECT_EQ(rmsNode->attributes.get_forward_phase(), NormFwdPhase::TRAINING);

    EXPECT_TRUE(uids.count(rmsNode->attributes.get_x()->get_uid()) > 0);
    EXPECT_TRUE(uids.count(rmsNode->attributes.get_scale()->get_uid()) > 0);
    EXPECT_TRUE(uids.count(rmsNode->attributes.get_epsilon()->get_uid()) > 0);
    EXPECT_TRUE(uids.count(rmsNode->attributes.get_y()->get_uid()) > 0);
    ASSERT_NE(rmsNode->attributes.get_inv_rms(), nullptr);
    EXPECT_TRUE(uids.count(rmsNode->attributes.get_inv_rms()->get_uid()) > 0);

    const std::unordered_set<int64_t> nodeUids = {rmsNode->attributes.get_x()->get_uid(),
                                                  rmsNode->attributes.get_scale()->get_uid(),
                                                  rmsNode->attributes.get_epsilon()->get_uid(),
                                                  rmsNode->attributes.get_y()->get_uid(),
                                                  rmsNode->attributes.get_inv_rms()->get_uid()};
    EXPECT_EQ(nodeUids.size(), 5u)
        << "RMSNorm node tensor UIDs are not distinct"; // NOLINT(readability-implicit-bool-conversion)
}

} // namespace
