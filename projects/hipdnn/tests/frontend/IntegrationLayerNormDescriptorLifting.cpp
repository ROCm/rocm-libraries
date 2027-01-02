// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <memory>
#include <vector>

#include <hipdnn_frontend.hpp>
#include <hipdnn_frontend/node/LayerNormNode.hpp>
#include <hipdnn_test_sdk/constants/LayernormConstants.hpp>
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
namespace ln_constants = hipdnn_tests::constants;

namespace
{
class IntegrationLayerNormDescriptorLifting : public IntegrationTestFixture
{
protected:
    static std::shared_ptr<TestableGraphLifting> buildTrainingGraph()
    {
        auto graph = std::make_shared<TestableGraphLifting>();
        graph->set_name("LayernormLiftingTest")
            .set_compute_data_type(DataType::FLOAT)
            .set_intermediate_data_type(DataType::FLOAT)
            .set_io_data_type(DataType::FLOAT);

        const auto x = std::make_shared<TensorAttributes>();
        x->set_uid(ln_constants::K_LAYERNORM_TENSOR_X_UID)
            .set_name("X")
            .set_data_type(DataType::FLOAT)
            .set_dim(toVec(ln_constants::K_LAYERNORM_TENSOR_X_DIMS))
            .set_stride(toVec(ln_constants::K_LAYERNORM_TENSOR_X_STRIDES));

        const auto scale = std::make_shared<TensorAttributes>();
        scale->set_uid(ln_constants::K_LAYERNORM_TENSOR_SCALE_UID)
            .set_name("SCALE")
            .set_data_type(DataType::FLOAT)
            .set_dim(toVec(ln_constants::K_LAYERNORM_TENSOR_SCALE_DIMS))
            .set_stride(toVec(ln_constants::K_LAYERNORM_TENSOR_SCALE_STRIDES));

        const auto bias = std::make_shared<TensorAttributes>();
        bias->set_uid(ln_constants::K_LAYERNORM_TENSOR_BIAS_UID)
            .set_name("BIAS")
            .set_data_type(DataType::FLOAT)
            .set_dim(toVec(ln_constants::K_LAYERNORM_TENSOR_BIAS_DIMS))
            .set_stride(toVec(ln_constants::K_LAYERNORM_TENSOR_BIAS_STRIDES));

        const auto epsilon = std::make_shared<TensorAttributes>();
        epsilon->set_uid(ln_constants::K_LAYERNORM_TENSOR_EPSILON_UID)
            .set_name("EPSILON")
            .set_data_type(DataType::FLOAT)
            .set_dim(toVec(ln_constants::K_LAYERNORM_TENSOR_EPSILON_DIMS))
            .set_stride(toVec(ln_constants::K_LAYERNORM_TENSOR_EPSILON_STRIDES))
            .set_value(1e-5f);

        LayernormAttributes layernormAttrs;
        layernormAttrs.set_name("layernorm_op");
        layernormAttrs.set_forward_phase(NormFwdPhase::TRAINING);
        layernormAttrs.set_epsilon(epsilon);

        auto [y, mean, invVariance] = graph->layernorm(x, scale, bias, layernormAttrs);
        y->set_uid(ln_constants::K_LAYERNORM_TENSOR_Y_UID).set_output(true).set_name("Y");
        mean->set_uid(ln_constants::K_LAYERNORM_TENSOR_MEAN_UID).set_output(true).set_name("MEAN");
        invVariance->set_uid(ln_constants::K_LAYERNORM_TENSOR_INV_VARIANCE_UID)
            .set_output(true)
            .set_name("INV_VARIANCE");

        return graph;
    }
};

TEST_F(IntegrationLayerNormDescriptorLifting, LayernormTrainingRoundTripViaCApi)
{
    const auto graph = buildTrainingGraph();

    const auto liftedGraph = liftGraph(*graph, _handle);
    ASSERT_NE(liftedGraph, nullptr);

    EXPECT_EQ(liftedGraph->get_compute_data_type(), DataType::FLOAT);
    EXPECT_EQ(liftedGraph->get_intermediate_data_type(), DataType::FLOAT);
    EXPECT_EQ(liftedGraph->get_io_data_type(), DataType::FLOAT);

    auto tensorMap = liftedGraph->getTensorsByUid();
    ASSERT_EQ(tensorMap.size(), 7u);

    ASSERT_NE(tensorMap.count(ln_constants::K_LAYERNORM_TENSOR_X_UID), 0u);
    EXPECT_EQ(tensorMap[ln_constants::K_LAYERNORM_TENSOR_X_UID]->get_name(), "X");
    EXPECT_EQ(tensorMap[ln_constants::K_LAYERNORM_TENSOR_X_UID]->get_dim(),
              toVec(ln_constants::K_LAYERNORM_TENSOR_X_DIMS));
    EXPECT_EQ(tensorMap[ln_constants::K_LAYERNORM_TENSOR_X_UID]->get_stride(),
              toVec(ln_constants::K_LAYERNORM_TENSOR_X_STRIDES));
    EXPECT_EQ(tensorMap[ln_constants::K_LAYERNORM_TENSOR_X_UID]->get_data_type(), DataType::FLOAT);

    ASSERT_NE(tensorMap.count(ln_constants::K_LAYERNORM_TENSOR_SCALE_UID), 0u);
    EXPECT_EQ(tensorMap[ln_constants::K_LAYERNORM_TENSOR_SCALE_UID]->get_name(), "SCALE");
    EXPECT_EQ(tensorMap[ln_constants::K_LAYERNORM_TENSOR_SCALE_UID]->get_dim(),
              toVec(ln_constants::K_LAYERNORM_TENSOR_SCALE_DIMS));
    EXPECT_EQ(tensorMap[ln_constants::K_LAYERNORM_TENSOR_SCALE_UID]->get_stride(),
              toVec(ln_constants::K_LAYERNORM_TENSOR_SCALE_STRIDES));

    ASSERT_NE(tensorMap.count(ln_constants::K_LAYERNORM_TENSOR_BIAS_UID), 0u);
    EXPECT_EQ(tensorMap[ln_constants::K_LAYERNORM_TENSOR_BIAS_UID]->get_name(), "BIAS");
    EXPECT_EQ(tensorMap[ln_constants::K_LAYERNORM_TENSOR_BIAS_UID]->get_dim(),
              toVec(ln_constants::K_LAYERNORM_TENSOR_BIAS_DIMS));
    EXPECT_EQ(tensorMap[ln_constants::K_LAYERNORM_TENSOR_BIAS_UID]->get_stride(),
              toVec(ln_constants::K_LAYERNORM_TENSOR_BIAS_STRIDES));

    ASSERT_NE(tensorMap.count(ln_constants::K_LAYERNORM_TENSOR_EPSILON_UID), 0u);
    EXPECT_EQ(tensorMap[ln_constants::K_LAYERNORM_TENSOR_EPSILON_UID]->get_name(), "EPSILON");
    EXPECT_EQ(tensorMap[ln_constants::K_LAYERNORM_TENSOR_EPSILON_UID]->get_dim(),
              toVec(ln_constants::K_LAYERNORM_TENSOR_EPSILON_DIMS));

    ASSERT_NE(tensorMap.count(ln_constants::K_LAYERNORM_TENSOR_Y_UID), 0u);
    EXPECT_EQ(tensorMap[ln_constants::K_LAYERNORM_TENSOR_Y_UID]->get_name(), "Y");
    EXPECT_EQ(tensorMap[ln_constants::K_LAYERNORM_TENSOR_Y_UID]->get_dim(),
              toVec(ln_constants::K_LAYERNORM_TENSOR_Y_DIMS));
    EXPECT_EQ(tensorMap[ln_constants::K_LAYERNORM_TENSOR_Y_UID]->get_stride(),
              toVec(ln_constants::K_LAYERNORM_TENSOR_Y_STRIDES));
    EXPECT_EQ(tensorMap[ln_constants::K_LAYERNORM_TENSOR_Y_UID]->get_data_type(), DataType::FLOAT);

    ASSERT_NE(tensorMap.count(ln_constants::K_LAYERNORM_TENSOR_MEAN_UID), 0u);
    EXPECT_EQ(tensorMap[ln_constants::K_LAYERNORM_TENSOR_MEAN_UID]->get_name(), "MEAN");
    EXPECT_EQ(tensorMap[ln_constants::K_LAYERNORM_TENSOR_MEAN_UID]->get_dim(),
              toVec(ln_constants::K_LAYERNORM_TENSOR_MEAN_DIMS));

    ASSERT_NE(tensorMap.count(ln_constants::K_LAYERNORM_TENSOR_INV_VARIANCE_UID), 0u);
    EXPECT_EQ(tensorMap[ln_constants::K_LAYERNORM_TENSOR_INV_VARIANCE_UID]->get_name(),
              "INV_VARIANCE");
    EXPECT_EQ(tensorMap[ln_constants::K_LAYERNORM_TENSOR_INV_VARIANCE_UID]->get_dim(),
              toVec(ln_constants::K_LAYERNORM_TENSOR_INV_VARIANCE_DIMS));

    auto& subNodes = liftedGraph->getSubNodes();
    ASSERT_EQ(subNodes.size(), 1u);

    auto* lnNode = dynamic_cast<LayerNormNode*>(subNodes[0].get());
    ASSERT_NE(lnNode, nullptr);

    EXPECT_EQ(lnNode->attributes.get_forward_phase(), NormFwdPhase::TRAINING);
    EXPECT_EQ(lnNode->attributes.get_name(), "layernorm_op");
    EXPECT_EQ(lnNode->attributes.get_normalized_dim_count(), 3);

    EXPECT_EQ(lnNode->attributes.get_x()->get_uid(), ln_constants::K_LAYERNORM_TENSOR_X_UID);
    EXPECT_EQ(lnNode->attributes.get_scale()->get_uid(),
              ln_constants::K_LAYERNORM_TENSOR_SCALE_UID);
    EXPECT_EQ(lnNode->attributes.get_bias()->get_uid(), ln_constants::K_LAYERNORM_TENSOR_BIAS_UID);
    EXPECT_EQ(lnNode->attributes.get_epsilon()->get_uid(),
              ln_constants::K_LAYERNORM_TENSOR_EPSILON_UID);
    EXPECT_EQ(lnNode->attributes.get_y()->get_uid(), ln_constants::K_LAYERNORM_TENSOR_Y_UID);
    ASSERT_NE(lnNode->attributes.get_mean(), nullptr);
    EXPECT_EQ(lnNode->attributes.get_mean()->get_uid(), ln_constants::K_LAYERNORM_TENSOR_MEAN_UID);
    ASSERT_NE(lnNode->attributes.get_inv_variance(), nullptr);
    EXPECT_EQ(lnNode->attributes.get_inv_variance()->get_uid(),
              ln_constants::K_LAYERNORM_TENSOR_INV_VARIANCE_UID);
}

TEST_F(IntegrationLayerNormDescriptorLifting, LayernormInferenceRoundTripViaCApi)
{
    const auto graph = std::make_shared<TestableGraphLifting>();
    graph->set_name("LayernormInferenceLiftingTest")
        .set_compute_data_type(DataType::FLOAT)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_io_data_type(DataType::FLOAT);

    const auto x = std::make_shared<TensorAttributes>();
    x->set_uid(ln_constants::K_LAYERNORM_TENSOR_X_UID)
        .set_name("X")
        .set_data_type(DataType::FLOAT)
        .set_dim(toVec(ln_constants::K_LAYERNORM_TENSOR_X_DIMS))
        .set_stride(toVec(ln_constants::K_LAYERNORM_TENSOR_X_STRIDES));

    const auto scale = std::make_shared<TensorAttributes>();
    scale->set_uid(ln_constants::K_LAYERNORM_TENSOR_SCALE_UID)
        .set_name("SCALE")
        .set_data_type(DataType::FLOAT)
        .set_dim(toVec(ln_constants::K_LAYERNORM_TENSOR_SCALE_DIMS))
        .set_stride(toVec(ln_constants::K_LAYERNORM_TENSOR_SCALE_STRIDES));

    const auto bias = std::make_shared<TensorAttributes>();
    bias->set_uid(ln_constants::K_LAYERNORM_TENSOR_BIAS_UID)
        .set_name("BIAS")
        .set_data_type(DataType::FLOAT)
        .set_dim(toVec(ln_constants::K_LAYERNORM_TENSOR_BIAS_DIMS))
        .set_stride(toVec(ln_constants::K_LAYERNORM_TENSOR_BIAS_STRIDES));

    const auto epsilon = std::make_shared<TensorAttributes>();
    epsilon->set_uid(ln_constants::K_LAYERNORM_TENSOR_EPSILON_UID)
        .set_name("EPSILON")
        .set_data_type(DataType::FLOAT)
        .set_dim(toVec(ln_constants::K_LAYERNORM_TENSOR_EPSILON_DIMS))
        .set_stride(toVec(ln_constants::K_LAYERNORM_TENSOR_EPSILON_STRIDES))
        .set_value(1e-5f);

    LayernormAttributes layernormAttrs;
    layernormAttrs.set_name("layernorm_inference_op");
    layernormAttrs.set_forward_phase(NormFwdPhase::INFERENCE);
    layernormAttrs.set_epsilon(epsilon);

    auto [y, mean, invVariance] = graph->layernorm(x, scale, bias, layernormAttrs);
    y->set_uid(ln_constants::K_LAYERNORM_TENSOR_Y_UID).set_output(true).set_name("Y");
    EXPECT_EQ(mean, nullptr);
    EXPECT_EQ(invVariance, nullptr);

    const auto liftedGraph = liftGraph(*graph, _handle);
    ASSERT_NE(liftedGraph, nullptr);

    const auto tensorMap = liftedGraph->getTensorsByUid();
    ASSERT_EQ(tensorMap.size(), 5u);

    ASSERT_NE(tensorMap.count(ln_constants::K_LAYERNORM_TENSOR_X_UID), 0u);
    ASSERT_NE(tensorMap.count(ln_constants::K_LAYERNORM_TENSOR_SCALE_UID), 0u);
    ASSERT_NE(tensorMap.count(ln_constants::K_LAYERNORM_TENSOR_BIAS_UID), 0u);
    ASSERT_NE(tensorMap.count(ln_constants::K_LAYERNORM_TENSOR_EPSILON_UID), 0u);
    ASSERT_NE(tensorMap.count(ln_constants::K_LAYERNORM_TENSOR_Y_UID), 0u);

    EXPECT_EQ(tensorMap.count(ln_constants::K_LAYERNORM_TENSOR_MEAN_UID), 0u);
    EXPECT_EQ(tensorMap.count(ln_constants::K_LAYERNORM_TENSOR_INV_VARIANCE_UID), 0u);

    auto& subNodes = liftedGraph->getSubNodes();
    ASSERT_EQ(subNodes.size(), 1u);

    auto* lnNode = dynamic_cast<LayerNormNode*>(subNodes[0].get());
    ASSERT_NE(lnNode, nullptr);

    EXPECT_EQ(lnNode->attributes.get_forward_phase(), NormFwdPhase::INFERENCE);
    EXPECT_EQ(lnNode->attributes.get_name(), "layernorm_inference_op");

    EXPECT_EQ(lnNode->attributes.get_mean(), nullptr);
    EXPECT_EQ(lnNode->attributes.get_inv_variance(), nullptr);
}

TEST_F(IntegrationLayerNormDescriptorLifting, LayernormTensorSharingPreserved)
{
    const auto graph = buildTrainingGraph();
    graph->set_name("LayernormTensorSharingTest");

    const auto liftedGraph = liftGraph(*graph, _handle);
    ASSERT_NE(liftedGraph, nullptr);

    auto tensorMap = liftedGraph->getTensorsByUid();
    auto& subNodes = liftedGraph->getSubNodes();
    ASSERT_EQ(subNodes.size(), 1u);

    auto* lnNode = dynamic_cast<LayerNormNode*>(subNodes[0].get());
    ASSERT_NE(lnNode, nullptr);

    EXPECT_EQ(tensorMap[ln_constants::K_LAYERNORM_TENSOR_X_UID].get(),
              lnNode->attributes.get_x().get());
    EXPECT_EQ(tensorMap[ln_constants::K_LAYERNORM_TENSOR_SCALE_UID].get(),
              lnNode->attributes.get_scale().get());
    EXPECT_EQ(tensorMap[ln_constants::K_LAYERNORM_TENSOR_BIAS_UID].get(),
              lnNode->attributes.get_bias().get());
    EXPECT_EQ(tensorMap[ln_constants::K_LAYERNORM_TENSOR_EPSILON_UID].get(),
              lnNode->attributes.get_epsilon().get());
    EXPECT_EQ(tensorMap[ln_constants::K_LAYERNORM_TENSOR_Y_UID].get(),
              lnNode->attributes.get_y().get());
    EXPECT_EQ(tensorMap[ln_constants::K_LAYERNORM_TENSOR_MEAN_UID].get(),
              lnNode->attributes.get_mean().get());
    EXPECT_EQ(tensorMap[ln_constants::K_LAYERNORM_TENSOR_INV_VARIANCE_UID].get(),
              lnNode->attributes.get_inv_variance().get());
}

TEST_F(IntegrationLayerNormDescriptorLifting, LayernormLiftWithoutFinalization)
{
    const auto graph = buildTrainingGraph();
    graph->set_name("LayernormFlatBufferLiftTest");

    const auto liftedGraph = liftGraphWithoutFinalization(*graph);
    ASSERT_NE(liftedGraph, nullptr);

    EXPECT_EQ(liftedGraph->get_compute_data_type(), DataType::FLOAT);

    auto& subNodes = liftedGraph->getSubNodes();
    ASSERT_EQ(subNodes.size(), 1u);

    auto* lnNode = dynamic_cast<LayerNormNode*>(subNodes[0].get());
    ASSERT_NE(lnNode, nullptr);

    EXPECT_EQ(lnNode->attributes.get_forward_phase(), NormFwdPhase::TRAINING);
    EXPECT_EQ(lnNode->attributes.get_name(), "layernorm_op");
    EXPECT_EQ(lnNode->attributes.get_x()->get_uid(), ln_constants::K_LAYERNORM_TENSOR_X_UID);
    EXPECT_EQ(lnNode->attributes.get_scale()->get_uid(),
              ln_constants::K_LAYERNORM_TENSOR_SCALE_UID);
    EXPECT_EQ(lnNode->attributes.get_bias()->get_uid(), ln_constants::K_LAYERNORM_TENSOR_BIAS_UID);
    EXPECT_EQ(lnNode->attributes.get_epsilon()->get_uid(),
              ln_constants::K_LAYERNORM_TENSOR_EPSILON_UID);
    EXPECT_EQ(lnNode->attributes.get_y()->get_uid(), ln_constants::K_LAYERNORM_TENSOR_Y_UID);
    ASSERT_NE(lnNode->attributes.get_mean(), nullptr);
    EXPECT_EQ(lnNode->attributes.get_mean()->get_uid(), ln_constants::K_LAYERNORM_TENSOR_MEAN_UID);
    ASSERT_NE(lnNode->attributes.get_inv_variance(), nullptr);
    EXPECT_EQ(lnNode->attributes.get_inv_variance()->get_uid(),
              ln_constants::K_LAYERNORM_TENSOR_INV_VARIANCE_UID);

    auto tensorMap = liftedGraph->getTensorsByUid();
    ASSERT_EQ(tensorMap.size(), 7u);
    EXPECT_EQ(tensorMap[ln_constants::K_LAYERNORM_TENSOR_X_UID]->get_dim(),
              toVec(ln_constants::K_LAYERNORM_TENSOR_X_DIMS));
    EXPECT_EQ(tensorMap[ln_constants::K_LAYERNORM_TENSOR_X_UID]->get_stride(),
              toVec(ln_constants::K_LAYERNORM_TENSOR_X_STRIDES));
    EXPECT_EQ(tensorMap[ln_constants::K_LAYERNORM_TENSOR_Y_UID]->get_dim(),
              toVec(ln_constants::K_LAYERNORM_TENSOR_Y_DIMS));
    EXPECT_EQ(tensorMap[ln_constants::K_LAYERNORM_TENSOR_Y_UID]->get_stride(),
              toVec(ln_constants::K_LAYERNORM_TENSOR_Y_STRIDES));
}

TEST_F(IntegrationLayerNormDescriptorLifting, LayernormDeserializeViaBackendWithHandle)
{
    const auto graph = buildTrainingGraph();
    graph->set_name("LayernormDeserializeTest");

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

    auto* lnNode = dynamic_cast<LayerNormNode*>(subNodes[0].get());
    ASSERT_NE(lnNode, nullptr);

    EXPECT_EQ(lnNode->attributes.get_forward_phase(), NormFwdPhase::TRAINING);
    EXPECT_EQ(lnNode->attributes.get_name(), "layernorm_op");

    auto tensorMap = liftedGraph->getTensorsByUid();
    ASSERT_EQ(tensorMap.size(), 7u);
    EXPECT_EQ(tensorMap[ln_constants::K_LAYERNORM_TENSOR_X_UID]->get_dim(),
              toVec(ln_constants::K_LAYERNORM_TENSOR_X_DIMS));
    EXPECT_EQ(tensorMap[ln_constants::K_LAYERNORM_TENSOR_SCALE_UID]->get_dim(),
              toVec(ln_constants::K_LAYERNORM_TENSOR_SCALE_DIMS));
}

} // namespace
