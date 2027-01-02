// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <algorithm>
#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <memory>
#include <vector>

#include <hipdnn_frontend.hpp>
#include <hipdnn_frontend/node/MatmulNode.hpp>
#include <hipdnn_test_sdk/constants/MatmulConstants.hpp>
#include <hipdnn_test_sdk/utilities/IntegrationTestFixture.hpp>
#include <hipdnn_test_sdk/utilities/LiftingTestHelpers.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <hipdnn_test_sdk/utilities/TestableGraph.hpp>
#include <hipdnn_test_sdk/utilities/ToVec.hpp>

using namespace hipdnn_frontend;
using namespace hipdnn_frontend::graph;
using namespace hipdnn_tests::constants;
using hipdnn_tests::IntegrationTestFixture;
using hipdnn_tests::liftGraph;
using hipdnn_tests::liftGraphWithoutFinalization;
using hipdnn_tests::TestableGraphLifting;
using hipdnn_tests::toVec;

namespace
{
class IntegrationMatmulDescriptorLifting : public IntegrationTestFixture
{
protected:
    static std::shared_ptr<TestableGraphLifting> buildMatmulGraph()
    {
        auto graph = std::make_shared<TestableGraphLifting>();
        graph->set_name("MatmulLiftingTestGraph")
            .set_compute_data_type(DataType::FLOAT)
            .set_intermediate_data_type(DataType::FLOAT)
            .set_io_data_type(DataType::FLOAT);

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

        return graph;
    }
};

TEST_F(IntegrationMatmulDescriptorLifting, BasicMatmulRoundTrip)
{
    const auto originalGraph = buildMatmulGraph();

    const auto liftedGraph = liftGraph(*originalGraph, _handle);
    ASSERT_NE(liftedGraph, nullptr);

    EXPECT_EQ(liftedGraph->get_compute_data_type(), DataType::FLOAT);
    EXPECT_EQ(liftedGraph->get_intermediate_data_type(), DataType::FLOAT);
    EXPECT_EQ(liftedGraph->get_io_data_type(), DataType::FLOAT);

    auto tensorMap = liftedGraph->getTensorsByUid();
    ASSERT_EQ(tensorMap.size(), 3u)
        << "Expected 3 tensors (A, B, C) in lifted graph"; // NOLINT(readability-implicit-bool-conversion)

    ASSERT_NE(tensorMap.count(K_MATMUL_TENSOR_A_UID), 0u);
    const auto liftedA = tensorMap[K_MATMUL_TENSOR_A_UID];
    EXPECT_EQ(liftedA->get_uid(), K_MATMUL_TENSOR_A_UID);
    EXPECT_EQ(liftedA->get_name(), "A");
    EXPECT_EQ(liftedA->get_dim(), toVec(K_MATMUL_TENSOR_A_DIMS));
    EXPECT_EQ(liftedA->get_stride(), toVec(K_MATMUL_TENSOR_A_STRIDES));
    EXPECT_EQ(liftedA->get_data_type(), DataType::FLOAT);

    ASSERT_NE(tensorMap.count(K_MATMUL_TENSOR_B_UID), 0u);
    const auto liftedB = tensorMap[K_MATMUL_TENSOR_B_UID];
    EXPECT_EQ(liftedB->get_uid(), K_MATMUL_TENSOR_B_UID);
    EXPECT_EQ(liftedB->get_name(), "B");
    EXPECT_EQ(liftedB->get_dim(), toVec(K_MATMUL_TENSOR_B_DIMS));
    EXPECT_EQ(liftedB->get_stride(), toVec(K_MATMUL_TENSOR_B_STRIDES));
    EXPECT_EQ(liftedB->get_data_type(), DataType::FLOAT);

    ASSERT_NE(tensorMap.count(K_MATMUL_TENSOR_C_UID), 0u);
    const auto liftedC = tensorMap[K_MATMUL_TENSOR_C_UID];
    EXPECT_EQ(liftedC->get_uid(), K_MATMUL_TENSOR_C_UID);
    EXPECT_EQ(liftedC->get_name(), "C");
    EXPECT_EQ(liftedC->get_dim(), toVec(K_MATMUL_TENSOR_C_DIMS));
    EXPECT_EQ(liftedC->get_stride(), toVec(K_MATMUL_TENSOR_C_STRIDES));
    EXPECT_EQ(liftedC->get_data_type(), DataType::FLOAT);

    auto& subNodes = liftedGraph->getSubNodes();
    ASSERT_EQ(subNodes.size(), 1u)
        << "Expected 1 operation node in lifted graph"; // NOLINT(readability-implicit-bool-conversion)

    auto* matmulNode = dynamic_cast<MatmulNode*>(subNodes[0].get());
    ASSERT_NE(matmulNode, nullptr)
        << "Expected a MatmulNode"; // NOLINT(readability-implicit-bool-conversion)

    EXPECT_EQ(matmulNode->attributes.get_name(), "matmul_op");
}

TEST_F(IntegrationMatmulDescriptorLifting, MatmulTensorSharingPreserved)
{
    const auto originalGraph = buildMatmulGraph();

    const auto liftedGraph = liftGraph(*originalGraph, _handle);
    ASSERT_NE(liftedGraph, nullptr);

    auto tensorMap = liftedGraph->getTensorsByUid();

    auto& subNodes = liftedGraph->getSubNodes();
    ASSERT_EQ(subNodes.size(), 1u);

    auto* matmulNode = dynamic_cast<MatmulNode*>(subNodes[0].get());
    ASSERT_NE(matmulNode, nullptr);

    EXPECT_EQ(matmulNode->attributes.get_a()->get_uid(), K_MATMUL_TENSOR_A_UID);
    EXPECT_EQ(matmulNode->attributes.get_b()->get_uid(), K_MATMUL_TENSOR_B_UID);
    EXPECT_EQ(matmulNode->attributes.get_c()->get_uid(), K_MATMUL_TENSOR_C_UID);

    EXPECT_EQ(matmulNode->attributes.get_a()->get_name(), "A");
    EXPECT_EQ(matmulNode->attributes.get_b()->get_name(), "B");
    EXPECT_EQ(matmulNode->attributes.get_c()->get_name(), "C");

    EXPECT_EQ(tensorMap[K_MATMUL_TENSOR_A_UID].get(), matmulNode->attributes.get_a().get());
    EXPECT_EQ(tensorMap[K_MATMUL_TENSOR_B_UID].get(), matmulNode->attributes.get_b().get());
    EXPECT_EQ(tensorMap[K_MATMUL_TENSOR_C_UID].get(), matmulNode->attributes.get_c().get());
}

TEST_F(IntegrationMatmulDescriptorLifting, AutoAssignedUidsPreservedInRoundTrip)
{
    const auto graph = std::make_shared<TestableGraphLifting>();
    graph->set_name("AutoUidMatmulLiftTest")
        .set_compute_data_type(DataType::FLOAT)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_io_data_type(DataType::FLOAT);

    const auto a = std::make_shared<TensorAttributes>();
    a->set_name("A").set_data_type(DataType::FLOAT);
    a->set_dim(toVec(K_MATMUL_TENSOR_A_DIMS)).set_stride(toVec(K_MATMUL_TENSOR_A_STRIDES));

    const auto b = std::make_shared<TensorAttributes>();
    b->set_name("B").set_data_type(DataType::FLOAT);
    b->set_dim(toVec(K_MATMUL_TENSOR_B_DIMS)).set_stride(toVec(K_MATMUL_TENSOR_B_STRIDES));

    MatmulAttributes matmulAttrs;
    matmulAttrs.set_name("auto_uid_matmul_op");

    const auto c = graph->matmul(a, b, matmulAttrs);
    c->set_output(true).set_name("C");

    const auto liftedGraph = liftGraph(*graph, _handle);
    ASSERT_NE(liftedGraph, nullptr);

    auto tensorMap = liftedGraph->getTensorsByUid();
    ASSERT_EQ(tensorMap.size(), 3u)
        << "Expected 3 tensors in lifted graph"; // NOLINT(readability-implicit-bool-conversion)

    std::vector<int64_t> uids;
    uids.reserve(tensorMap.size());
    for(const auto& [uid, tensor] : tensorMap)
    {
        uids.push_back(uid);
    }
    std::sort(uids.begin(), uids.end());
    EXPECT_EQ(std::adjacent_find(uids.begin(), uids.end()), uids.end())
        << "All auto-assigned UIDs must be distinct"; // NOLINT(readability-implicit-bool-conversion)

    auto& subNodes = liftedGraph->getSubNodes();
    ASSERT_EQ(subNodes.size(), 1u);

    auto* matmulNode = dynamic_cast<MatmulNode*>(subNodes[0].get());
    ASSERT_NE(matmulNode, nullptr);

    const auto aUid = matmulNode->attributes.get_a()->get_uid();
    const auto bUid = matmulNode->attributes.get_b()->get_uid();
    const auto cUid = matmulNode->attributes.get_c()->get_uid();

    EXPECT_NE(aUid, bUid);
    EXPECT_NE(aUid, cUid);
    EXPECT_NE(bUid, cUid);

    EXPECT_EQ(tensorMap[aUid]->get_dim(), toVec(K_MATMUL_TENSOR_A_DIMS));
    EXPECT_EQ(tensorMap[bUid]->get_dim(), toVec(K_MATMUL_TENSOR_B_DIMS));
}

TEST_F(IntegrationMatmulDescriptorLifting, MatmulLiftWithoutFinalization)
{
    const auto originalGraph = buildMatmulGraph();

    const auto liftedGraph = liftGraphWithoutFinalization(*originalGraph);
    ASSERT_NE(liftedGraph, nullptr);

    EXPECT_EQ(liftedGraph->get_compute_data_type(), DataType::FLOAT);
    EXPECT_EQ(liftedGraph->get_intermediate_data_type(), DataType::FLOAT);
    EXPECT_EQ(liftedGraph->get_io_data_type(), DataType::FLOAT);

    auto& subNodes = liftedGraph->getSubNodes();
    ASSERT_EQ(subNodes.size(), 1u);

    auto* matmulNode = dynamic_cast<MatmulNode*>(subNodes[0].get());
    ASSERT_NE(matmulNode, nullptr);

    EXPECT_EQ(matmulNode->attributes.get_name(), "matmul_op");

    auto tensorMap = liftedGraph->getTensorsByUid();
    ASSERT_EQ(tensorMap.size(), 3u);

    ASSERT_NE(tensorMap.count(K_MATMUL_TENSOR_A_UID), 0u);
    EXPECT_EQ(tensorMap[K_MATMUL_TENSOR_A_UID]->get_dim(), toVec(K_MATMUL_TENSOR_A_DIMS));
    EXPECT_EQ(tensorMap[K_MATMUL_TENSOR_A_UID]->get_stride(), toVec(K_MATMUL_TENSOR_A_STRIDES));
    EXPECT_EQ(tensorMap[K_MATMUL_TENSOR_A_UID]->get_name(), "A");

    ASSERT_NE(tensorMap.count(K_MATMUL_TENSOR_B_UID), 0u);
    EXPECT_EQ(tensorMap[K_MATMUL_TENSOR_B_UID]->get_dim(), toVec(K_MATMUL_TENSOR_B_DIMS));
    EXPECT_EQ(tensorMap[K_MATMUL_TENSOR_B_UID]->get_stride(), toVec(K_MATMUL_TENSOR_B_STRIDES));
    EXPECT_EQ(tensorMap[K_MATMUL_TENSOR_B_UID]->get_name(), "B");

    ASSERT_NE(tensorMap.count(K_MATMUL_TENSOR_C_UID), 0u);
    EXPECT_EQ(tensorMap[K_MATMUL_TENSOR_C_UID]->get_dim(), toVec(K_MATMUL_TENSOR_C_DIMS));
    EXPECT_EQ(tensorMap[K_MATMUL_TENSOR_C_UID]->get_stride(), toVec(K_MATMUL_TENSOR_C_STRIDES));
    EXPECT_EQ(tensorMap[K_MATMUL_TENSOR_C_UID]->get_name(), "C");
}

} // namespace
