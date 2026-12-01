// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/matmul_attributes_generated.h>
#include <hipdnn_frontend.hpp>
#include <hipdnn_test_sdk/constants/MatmulConstants.hpp>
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
using hipdnn_tests::buildTensorMap;
using hipdnn_tests::IntegrationTestFixture;
using hipdnn_tests::lowerAndDeserialize;
using hipdnn_tests::TestableGraphLowering;

namespace
{

class IntegrationMatmulDescriptorLowering : public IntegrationTestFixture
{
};

TEST_F(IntegrationMatmulDescriptorLowering, MatmulGraphRoundTrip)
{
    const auto graph = std::make_shared<TestableGraphLowering>();
    graph->set_name("TestMatmulGraph")
        .set_io_data_type(DataType::FLOAT)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_compute_data_type(DataType::FLOAT);

    const auto a = std::make_shared<TensorAttributes>();
    a->set_uid(K_MATMUL_TENSOR_A_UID).set_name("A").set_data_type(DataType::FLOAT);
    a->set_dim(toVec(K_MATMUL_TENSOR_A_DIMS)).set_stride(toVec(K_MATMUL_TENSOR_A_STRIDES));

    const auto b = std::make_shared<TensorAttributes>();
    b->set_uid(K_MATMUL_TENSOR_B_UID).set_name("B").set_data_type(DataType::FLOAT);
    b->set_dim(toVec(K_MATMUL_TENSOR_B_DIMS)).set_stride(toVec(K_MATMUL_TENSOR_B_STRIDES));

    MatmulAttributes matmulAttrs;
    matmulAttrs.set_name("matmul_op");

    const auto c = graph->matmul(a, b, matmulAttrs);
    c->set_uid(K_MATMUL_TENSOR_C_UID).set_output(true).set_name("C");

    auto graphT = lowerAndDeserialize(*graph, _handle);

    EXPECT_EQ(graphT.compute_data_type, DataTypeSdk::FLOAT);
    EXPECT_EQ(graphT.intermediate_data_type, DataTypeSdk::FLOAT);
    EXPECT_EQ(graphT.io_data_type, DataTypeSdk::FLOAT);

    ASSERT_EQ(graphT.tensors.size(), 3u);

    auto tensorMap = buildTensorMap(graphT);

    ASSERT_NE(tensorMap.count(K_MATMUL_TENSOR_A_UID), 0u);
    auto* aT = tensorMap[K_MATMUL_TENSOR_A_UID];
    EXPECT_EQ(aT->name, "A");
    EXPECT_EQ(aT->data_type, DataTypeSdk::FLOAT);
    EXPECT_EQ(aT->dims, toVec(K_MATMUL_TENSOR_A_DIMS));
    EXPECT_EQ(aT->strides, toVec(K_MATMUL_TENSOR_A_STRIDES));
    EXPECT_FALSE(aT->virtual_);

    ASSERT_NE(tensorMap.count(K_MATMUL_TENSOR_B_UID), 0u);
    auto* bT = tensorMap[K_MATMUL_TENSOR_B_UID];
    EXPECT_EQ(bT->name, "B");
    EXPECT_EQ(bT->data_type, DataTypeSdk::FLOAT);
    EXPECT_EQ(bT->dims, toVec(K_MATMUL_TENSOR_B_DIMS));
    EXPECT_EQ(bT->strides, toVec(K_MATMUL_TENSOR_B_STRIDES));
    EXPECT_FALSE(bT->virtual_);

    ASSERT_NE(tensorMap.count(K_MATMUL_TENSOR_C_UID), 0u);
    auto* cT = tensorMap[K_MATMUL_TENSOR_C_UID];
    EXPECT_EQ(cT->name, "C");
    EXPECT_EQ(cT->data_type, DataTypeSdk::FLOAT);
    EXPECT_EQ(cT->dims, toVec(K_MATMUL_TENSOR_C_DIMS));
    EXPECT_EQ(cT->strides, toVec(K_MATMUL_TENSOR_C_STRIDES));
    EXPECT_FALSE(cT->virtual_);

    ASSERT_EQ(graphT.nodes.size(), 1u);
    const auto& node = graphT.nodes[0];
    EXPECT_EQ(node->compute_data_type, DataTypeSdk::FLOAT);
    EXPECT_EQ(node->attributes.type, NodeAttrType::MatmulAttributes);

    auto* matmul = node->attributes.AsMatmulAttributes();
    ASSERT_NE(matmul, nullptr);

    EXPECT_EQ(matmul->a_tensor_uid, K_MATMUL_TENSOR_A_UID);
    EXPECT_EQ(matmul->b_tensor_uid, K_MATMUL_TENSOR_B_UID);
    EXPECT_EQ(matmul->c_tensor_uid, K_MATMUL_TENSOR_C_UID);
}

TEST_F(IntegrationMatmulDescriptorLowering, AutoAssignedUidsPreservedInRoundTrip)
{
    const auto graph = std::make_shared<TestableGraphLowering>();
    graph->set_name("AutoUidMatmulGraph")
        .set_io_data_type(DataType::FLOAT)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_compute_data_type(DataType::FLOAT);

    const auto a = std::make_shared<TensorAttributes>();
    a->set_name("A").set_data_type(DataType::FLOAT);
    a->set_dim(toVec(K_MATMUL_TENSOR_A_DIMS)).set_stride(toVec(K_MATMUL_TENSOR_A_STRIDES));

    const auto b = std::make_shared<TensorAttributes>();
    b->set_name("B").set_data_type(DataType::FLOAT);
    b->set_dim(toVec(K_MATMUL_TENSOR_B_DIMS)).set_stride(toVec(K_MATMUL_TENSOR_B_STRIDES));

    const MatmulAttributes matmulAttrs;

    const auto c = graph->matmul(a, b, matmulAttrs);
    c->set_output(true);

    auto graphT = lowerAndDeserialize(*graph, _handle);

    ASSERT_EQ(graphT.tensors.size(), 3u);
    std::unordered_set<int64_t> uids;
    for(const auto& t : graphT.tensors)
    {
        uids.insert(t->uid);
    }
    EXPECT_EQ(uids.size(), 3u)
        << "Tensor UIDs are not unique"; // NOLINT(readability-implicit-bool-conversion)

    ASSERT_EQ(graphT.nodes.size(), 1u);
    auto* matmul = graphT.nodes[0]->attributes.AsMatmulAttributes();
    ASSERT_NE(matmul, nullptr);

    EXPECT_TRUE(uids.count(matmul->a_tensor_uid) > 0)
        << "A tensor UID " << matmul->a_tensor_uid
        << " not found in graph tensors"; // NOLINT(readability-implicit-bool-conversion)
    EXPECT_TRUE(uids.count(matmul->b_tensor_uid) > 0)
        << "B tensor UID " << matmul->b_tensor_uid
        << " not found in graph tensors"; // NOLINT(readability-implicit-bool-conversion)
    EXPECT_TRUE(uids.count(matmul->c_tensor_uid) > 0)
        << "C tensor UID " << matmul->c_tensor_uid
        << " not found in graph tensors"; // NOLINT(readability-implicit-bool-conversion)

    const std::unordered_set<int64_t> nodeUids
        = {matmul->a_tensor_uid, matmul->b_tensor_uid, matmul->c_tensor_uid};
    EXPECT_EQ(nodeUids.size(), 3u)
        << "Matmul node tensor UIDs are not distinct"; // NOLINT(readability-implicit-bool-conversion)
}

} // namespace
