// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <memory>
#include <unordered_set>
#include <vector>

#include <hipdnn_frontend.hpp>
#include <hipdnn_frontend/node/BlockScaleQuantizeNode.hpp>
#include <hipdnn_test_sdk/constants/BlockScaleQuantizeConstants.hpp>
#include <hipdnn_test_sdk/utilities/IntegrationTestFixture.hpp>
#include <hipdnn_test_sdk/utilities/LiftingTestHelpers.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <hipdnn_test_sdk/utilities/TestableGraph.hpp>
#include <hipdnn_test_sdk/utilities/ToVec.hpp>

using namespace hipdnn_frontend;
using namespace hipdnn_frontend::graph;
using hipdnn_tests::toVec;
using namespace hipdnn_tests::constants;
using hipdnn_tests::IntegrationTestFixture;
using hipdnn_tests::liftGraph;
using hipdnn_tests::liftGraphWithoutFinalization;
using hipdnn_tests::TestableGraphLifting;

namespace
{
class IntegrationBlockScaleQuantizeDescriptorLifting : public IntegrationTestFixture
{
protected:
    static std::shared_ptr<TestableGraphLifting> buildBsqGraph()
    {
        auto graph = std::make_shared<TestableGraphLifting>();
        graph->set_name("BsqLiftingTestGraph")
            .set_compute_data_type(DataType::FLOAT)
            .set_intermediate_data_type(DataType::FLOAT)
            .set_io_data_type(DataType::FLOAT);

        const auto x = std::make_shared<TensorAttributes>();
        x->set_uid(K_BSQ_TENSOR_X_UID).set_name("X").set_data_type(DataType::FLOAT);
        x->set_dim(toVec(K_BSQ_TENSOR_X_DIMS)).set_stride(toVec(K_BSQ_TENSOR_X_STRIDES));

        BlockScaleQuantizeAttributes bsqAttrs;
        bsqAttrs.set_name("bsq_op");
        bsqAttrs.set_block_size(K_BSQ_BLOCK_SIZE);

        auto [y, scale] = graph->block_scale_quantize(x, std::move(bsqAttrs));
        y->set_uid(K_BSQ_TENSOR_Y_UID).set_output(true).set_name("Y");
        scale->set_uid(K_BSQ_TENSOR_SCALE_UID).set_output(true).set_name("Scale");

        return graph;
    }
};

TEST_F(IntegrationBlockScaleQuantizeDescriptorLifting, BasicBsqRoundTrip)
{
    const auto originalGraph = buildBsqGraph();

    const auto liftedGraph = liftGraph(*originalGraph, _handle);
    ASSERT_NE(liftedGraph, nullptr);

    EXPECT_EQ(liftedGraph->get_compute_data_type(), DataType::FLOAT);
    EXPECT_EQ(liftedGraph->get_intermediate_data_type(), DataType::FLOAT);
    EXPECT_EQ(liftedGraph->get_io_data_type(), DataType::FLOAT);

    auto tensorMap = liftedGraph->getTensorsByUid();
    ASSERT_EQ(tensorMap.size(), 3u)
        << "Expected 3 tensors (X, Y, Scale) in lifted graph"; // NOLINT(readability-implicit-bool-conversion)

    ASSERT_NE(tensorMap.count(K_BSQ_TENSOR_X_UID), 0u);
    const auto liftedX = tensorMap[K_BSQ_TENSOR_X_UID];
    EXPECT_EQ(liftedX->get_uid(), K_BSQ_TENSOR_X_UID);
    EXPECT_EQ(liftedX->get_name(), "X");
    EXPECT_EQ(liftedX->get_dim(), toVec(K_BSQ_TENSOR_X_DIMS));
    EXPECT_EQ(liftedX->get_stride(), toVec(K_BSQ_TENSOR_X_STRIDES));
    EXPECT_EQ(liftedX->get_data_type(), DataType::FLOAT);

    ASSERT_NE(tensorMap.count(K_BSQ_TENSOR_Y_UID), 0u);
    const auto liftedY = tensorMap[K_BSQ_TENSOR_Y_UID];
    EXPECT_EQ(liftedY->get_uid(), K_BSQ_TENSOR_Y_UID);
    EXPECT_EQ(liftedY->get_name(), "Y");
    EXPECT_EQ(liftedY->get_dim(), toVec(K_BSQ_TENSOR_Y_DIMS));
    EXPECT_EQ(liftedY->get_stride(), toVec(K_BSQ_TENSOR_Y_STRIDES));
    EXPECT_EQ(liftedY->get_data_type(), DataType::FLOAT);

    ASSERT_NE(tensorMap.count(K_BSQ_TENSOR_SCALE_UID), 0u);
    const auto liftedScale = tensorMap[K_BSQ_TENSOR_SCALE_UID];
    EXPECT_EQ(liftedScale->get_uid(), K_BSQ_TENSOR_SCALE_UID);
    EXPECT_EQ(liftedScale->get_name(), "Scale");

    auto& subNodes = liftedGraph->getSubNodes();
    ASSERT_EQ(subNodes.size(), 1u)
        << "Expected 1 operation node in lifted graph"; // NOLINT(readability-implicit-bool-conversion)

    auto* bsqNode = dynamic_cast<BlockScaleQuantizeNode*>(subNodes[0].get());
    ASSERT_NE(bsqNode, nullptr)
        << "Expected a BlockScaleQuantizeNode"; // NOLINT(readability-implicit-bool-conversion)

    EXPECT_EQ(bsqNode->attributes.get_block_size(), K_BSQ_BLOCK_SIZE);
    EXPECT_FALSE(bsqNode->attributes.get_axis().has_value());
    EXPECT_FALSE(bsqNode->attributes.get_transpose());
    EXPECT_EQ(bsqNode->attributes.get_name(), "bsq_op");
}

TEST_F(IntegrationBlockScaleQuantizeDescriptorLifting, BsqWithAxisAndTransposePreserved)
{
    const std::vector<int64_t> xDims = {2, 64, 32, 32};
    const std::vector<int64_t> xStrides = {65536, 1024, 32, 1};
    constexpr int32_t BLOCK_SIZE = 32;
    constexpr int64_t X_UID = 50;
    constexpr int64_t Y_UID = 51;
    constexpr int64_t SCALE_UID = 52;

    const auto graph = std::make_shared<TestableGraphLifting>();
    graph->set_name("BsqAxisTransposeLiftTest")
        .set_compute_data_type(DataType::FLOAT)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_io_data_type(DataType::FLOAT);

    const auto x = std::make_shared<TensorAttributes>();
    x->set_uid(X_UID).set_name("X").set_data_type(DataType::FLOAT);
    x->set_dim(xDims).set_stride(xStrides);

    BlockScaleQuantizeAttributes bsqAttrs;
    bsqAttrs.set_name("bsq_transpose_op");
    bsqAttrs.set_block_size(BLOCK_SIZE);
    bsqAttrs.set_axis(1);
    bsqAttrs.set_transpose(true);

    auto [y, scale] = graph->block_scale_quantize(x, std::move(bsqAttrs));
    y->set_uid(Y_UID).set_output(true).set_name("Y");
    scale->set_uid(SCALE_UID).set_output(true).set_name("Scale");

    const auto liftedGraph = liftGraph(*graph, _handle);
    ASSERT_NE(liftedGraph, nullptr);

    auto& subNodes = liftedGraph->getSubNodes();
    ASSERT_EQ(subNodes.size(), 1u);

    auto* bsqNode = dynamic_cast<BlockScaleQuantizeNode*>(subNodes[0].get());
    ASSERT_NE(bsqNode, nullptr)
        << "Expected a BlockScaleQuantizeNode"; // NOLINT(readability-implicit-bool-conversion)

    EXPECT_EQ(bsqNode->attributes.get_block_size(), BLOCK_SIZE);
    EXPECT_TRUE(bsqNode->attributes.get_axis().has_value());
    EXPECT_EQ(bsqNode->attributes.get_axis().value(), 1);
    EXPECT_TRUE(bsqNode->attributes.get_transpose());
    EXPECT_EQ(bsqNode->attributes.get_name(), "bsq_transpose_op");
}

TEST_F(IntegrationBlockScaleQuantizeDescriptorLifting, BsqTensorSharingPreserved)
{
    const auto originalGraph = buildBsqGraph();

    const auto liftedGraph = liftGraph(*originalGraph, _handle);
    ASSERT_NE(liftedGraph, nullptr);

    auto tensorMap = liftedGraph->getTensorsByUid();

    auto& subNodes = liftedGraph->getSubNodes();
    ASSERT_EQ(subNodes.size(), 1u);

    auto* bsqNode = dynamic_cast<BlockScaleQuantizeNode*>(subNodes[0].get());
    ASSERT_NE(bsqNode, nullptr);

    EXPECT_EQ(bsqNode->attributes.get_x()->get_uid(), K_BSQ_TENSOR_X_UID);
    EXPECT_EQ(bsqNode->attributes.get_y()->get_uid(), K_BSQ_TENSOR_Y_UID);
    EXPECT_EQ(bsqNode->attributes.get_scale()->get_uid(), K_BSQ_TENSOR_SCALE_UID);

    EXPECT_EQ(bsqNode->attributes.get_x()->get_name(), "X");
    EXPECT_EQ(bsqNode->attributes.get_y()->get_name(), "Y");
    EXPECT_EQ(bsqNode->attributes.get_scale()->get_name(), "Scale");

    EXPECT_EQ(tensorMap[K_BSQ_TENSOR_X_UID].get(), bsqNode->attributes.get_x().get());
    EXPECT_EQ(tensorMap[K_BSQ_TENSOR_Y_UID].get(), bsqNode->attributes.get_y().get());
    EXPECT_EQ(tensorMap[K_BSQ_TENSOR_SCALE_UID].get(), bsqNode->attributes.get_scale().get());
}

TEST_F(IntegrationBlockScaleQuantizeDescriptorLifting, AutoAssignedUidsPreservedInRoundTrip)
{
    const auto graph = std::make_shared<TestableGraphLifting>();
    graph->set_name("AutoUidBsqLiftTest")
        .set_compute_data_type(DataType::FLOAT)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_io_data_type(DataType::FLOAT);

    const auto x = std::make_shared<TensorAttributes>();
    x->set_name("X").set_data_type(DataType::FLOAT);
    x->set_dim(toVec(K_BSQ_TENSOR_X_DIMS)).set_stride(toVec(K_BSQ_TENSOR_X_STRIDES));

    BlockScaleQuantizeAttributes bsqAttrs;
    bsqAttrs.set_block_size(K_BSQ_BLOCK_SIZE);

    auto [y, scale] = graph->block_scale_quantize(x, std::move(bsqAttrs));
    y->set_output(true).set_name("Y");
    scale->set_output(true).set_name("Scale");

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

    auto* bsqNode = dynamic_cast<BlockScaleQuantizeNode*>(subNodes[0].get());
    ASSERT_NE(bsqNode, nullptr);

    const auto xUid = bsqNode->attributes.get_x()->get_uid();
    const auto yUid = bsqNode->attributes.get_y()->get_uid();
    const auto scaleUid = bsqNode->attributes.get_scale()->get_uid();

    EXPECT_NE(xUid, yUid);
    EXPECT_NE(xUid, scaleUid);
    EXPECT_NE(yUid, scaleUid);

    EXPECT_EQ(tensorMap[xUid]->get_dim(), toVec(K_BSQ_TENSOR_X_DIMS));
}

TEST_F(IntegrationBlockScaleQuantizeDescriptorLifting, BsqLiftWithoutFinalization)
{
    const auto originalGraph = buildBsqGraph();

    const auto liftedGraph = liftGraphWithoutFinalization(*originalGraph);
    ASSERT_NE(liftedGraph, nullptr);

    EXPECT_EQ(liftedGraph->get_compute_data_type(), DataType::FLOAT);
    EXPECT_EQ(liftedGraph->get_intermediate_data_type(), DataType::FLOAT);
    EXPECT_EQ(liftedGraph->get_io_data_type(), DataType::FLOAT);

    auto& subNodes = liftedGraph->getSubNodes();
    ASSERT_EQ(subNodes.size(), 1u);

    auto* bsqNode = dynamic_cast<BlockScaleQuantizeNode*>(subNodes[0].get());
    ASSERT_NE(bsqNode, nullptr);

    EXPECT_EQ(bsqNode->attributes.get_block_size(), K_BSQ_BLOCK_SIZE);
    EXPECT_FALSE(bsqNode->attributes.get_axis().has_value());
    EXPECT_FALSE(bsqNode->attributes.get_transpose());
    EXPECT_EQ(bsqNode->attributes.get_name(), "bsq_op");

    auto tensorMap = liftedGraph->getTensorsByUid();
    ASSERT_EQ(tensorMap.size(), 3u);

    ASSERT_NE(tensorMap.count(K_BSQ_TENSOR_X_UID), 0u);
    EXPECT_EQ(tensorMap[K_BSQ_TENSOR_X_UID]->get_dim(), toVec(K_BSQ_TENSOR_X_DIMS));
    EXPECT_EQ(tensorMap[K_BSQ_TENSOR_X_UID]->get_stride(), toVec(K_BSQ_TENSOR_X_STRIDES));
    EXPECT_EQ(tensorMap[K_BSQ_TENSOR_X_UID]->get_name(), "X");

    ASSERT_NE(tensorMap.count(K_BSQ_TENSOR_Y_UID), 0u);
    EXPECT_EQ(tensorMap[K_BSQ_TENSOR_Y_UID]->get_dim(), toVec(K_BSQ_TENSOR_Y_DIMS));
    EXPECT_EQ(tensorMap[K_BSQ_TENSOR_Y_UID]->get_stride(), toVec(K_BSQ_TENSOR_Y_STRIDES));
    EXPECT_EQ(tensorMap[K_BSQ_TENSOR_Y_UID]->get_name(), "Y");

    ASSERT_NE(tensorMap.count(K_BSQ_TENSOR_SCALE_UID), 0u);
    EXPECT_EQ(tensorMap[K_BSQ_TENSOR_SCALE_UID]->get_name(), "Scale");
}

} // namespace
