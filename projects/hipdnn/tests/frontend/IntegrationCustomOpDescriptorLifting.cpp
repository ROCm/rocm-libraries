// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <memory>
#include <unordered_set>
#include <vector>

#include <hipdnn_frontend.hpp>
#include <hipdnn_frontend/node/CustomOpNode.hpp>
#include <hipdnn_test_sdk/constants/CustomOpConstants.hpp>
#include <hipdnn_test_sdk/utilities/IntegrationTestFixture.hpp>
#include <hipdnn_test_sdk/utilities/LiftingTestHelpers.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <hipdnn_test_sdk/utilities/TestableGraph.hpp>

using namespace hipdnn_frontend;
using namespace hipdnn_frontend::graph;
using namespace hipdnn_tests::constants;
using hipdnn_tests::IntegrationTestFixture;
using hipdnn_tests::liftGraph;
using hipdnn_tests::liftGraphWithoutFinalization;
using hipdnn_tests::TestableGraphLifting;

namespace
{
// Builds a standard custom op graph for round-trip testing
std::shared_ptr<TestableGraphLifting> buildCustomOpGraph(DataType computeType = DataType::FLOAT,
                                                         DataType intermediateType
                                                         = DataType::FLOAT,
                                                         DataType ioType = DataType::FLOAT)
{
    auto graph = std::make_shared<TestableGraphLifting>();
    graph->set_name("CustomOpLiftingTestGraph")
        .set_compute_data_type(computeType)
        .set_intermediate_data_type(intermediateType)
        .set_io_data_type(ioType);

    const auto input0 = std::make_shared<TensorAttributes>();
    input0->set_uid(K_CUSTOM_OP_INPUT_UID_0).set_name("input0").set_data_type(DataType::FLOAT);
    input0->set_dim({2, 3}).set_stride({3, 1});

    const auto input1 = std::make_shared<TensorAttributes>();
    input1->set_uid(K_CUSTOM_OP_INPUT_UID_1).set_name("input1").set_data_type(DataType::FLOAT);
    input1->set_dim({2, 3}).set_stride({3, 1});

    CustomOpAttributes attrs;
    attrs.set_name("custom_op_test")
        .set_custom_op_id(K_CUSTOM_OP_ID)
        .set_data(K_CUSTOM_OP_OPAQUE_DATA);

    auto outputs = graph->custom_op({input0, input1}, 1, attrs);
    EXPECT_EQ(outputs.size(), 1u);
    outputs[0]
        ->set_uid(K_CUSTOM_OP_OUTPUT_UID_0)
        .set_output(true)
        .set_name("output0")
        .set_dim({2, 3})
        .set_stride({3, 1})
        .set_data_type(DataType::FLOAT);

    return graph;
}

class IntegrationCustomOpDescriptorLifting : public IntegrationTestFixture
{
protected:
    // Builds a zero-input custom op graph for round-trip testing
    static std::shared_ptr<TestableGraphLifting> buildZeroInputCustomOpGraph()
    {
        auto graph = std::make_shared<TestableGraphLifting>();
        graph->set_name("ZeroInputCustomOpLiftingTestGraph")
            .set_compute_data_type(DataType::FLOAT)
            .set_intermediate_data_type(DataType::FLOAT)
            .set_io_data_type(DataType::FLOAT);

        CustomOpAttributes attrs;
        attrs.set_name("zero_input_custom_op")
            .set_custom_op_id(K_CUSTOM_OP_ID)
            .set_data(K_CUSTOM_OP_OPAQUE_DATA);

        auto outputs = graph->custom_op({}, 1, attrs);
        EXPECT_EQ(outputs.size(), 1u);
        outputs[0]
            ->set_uid(K_CUSTOM_OP_OUTPUT_UID_0)
            .set_output(true)
            .set_name("output0")
            .set_dim({2, 3})
            .set_stride({3, 1})
            .set_data_type(DataType::FLOAT);

        return graph;
    }

    // Builds a zero-output custom op graph for round-trip testing
    static std::shared_ptr<TestableGraphLifting> buildZeroOutputCustomOpGraph()
    {
        auto graph = std::make_shared<TestableGraphLifting>();
        graph->set_name("ZeroOutputCustomOpLiftingTestGraph")
            .set_compute_data_type(DataType::FLOAT)
            .set_intermediate_data_type(DataType::FLOAT)
            .set_io_data_type(DataType::FLOAT);

        const auto input0 = std::make_shared<TensorAttributes>();
        input0->set_uid(K_CUSTOM_OP_INPUT_UID_0).set_name("input0").set_data_type(DataType::FLOAT);
        input0->set_dim({2, 3}).set_stride({3, 1});

        const auto input1 = std::make_shared<TensorAttributes>();
        input1->set_uid(K_CUSTOM_OP_INPUT_UID_1).set_name("input1").set_data_type(DataType::FLOAT);
        input1->set_dim({2, 3}).set_stride({3, 1});

        CustomOpAttributes attrs;
        attrs.set_name("zero_output_custom_op")
            .set_custom_op_id(K_CUSTOM_OP_ID)
            .set_data(K_CUSTOM_OP_OPAQUE_DATA);

        const auto outputs = graph->custom_op({input0, input1}, 0, attrs);
        EXPECT_EQ(outputs.size(), 0u);

        return graph;
    }
};

// Builds a standard custom op graph, lowers via build_operation_graph(handle),
// lifts back with fromBackendDescriptor(), and performs comprehensive field-by-field
// validation of graph data types, tensor attributes, and custom op parameters.
TEST_F(IntegrationCustomOpDescriptorLifting, BasicCustomOpRoundTrip)
{
    const auto originalGraph = buildCustomOpGraph();

    const auto liftedGraph = liftGraph(*originalGraph, _handle);
    ASSERT_NE(liftedGraph, nullptr);

    // Verify graph-level data types
    EXPECT_EQ(liftedGraph->get_compute_data_type(), DataType::FLOAT);
    EXPECT_EQ(liftedGraph->get_intermediate_data_type(), DataType::FLOAT);
    EXPECT_EQ(liftedGraph->get_io_data_type(), DataType::FLOAT);

    // Verify tensors by UID
    auto tensorMap = liftedGraph->getTensorsByUid();
    ASSERT_EQ(tensorMap.size(), 3u)
        << "Expected 3 tensors in lifted graph"; // NOLINT(readability-implicit-bool-conversion)

    // Verify input0 tensor
    ASSERT_NE(tensorMap.count(K_CUSTOM_OP_INPUT_UID_0), 0u);
    const auto liftedInput0 = tensorMap[K_CUSTOM_OP_INPUT_UID_0];
    EXPECT_EQ(liftedInput0->get_uid(), K_CUSTOM_OP_INPUT_UID_0);
    EXPECT_EQ(liftedInput0->get_name(), "input0");
    EXPECT_EQ(liftedInput0->get_dim(), (std::vector<int64_t>{2, 3}));
    EXPECT_EQ(liftedInput0->get_stride(), (std::vector<int64_t>{3, 1}));
    EXPECT_EQ(liftedInput0->get_data_type(), DataType::FLOAT);

    // Verify input1 tensor
    ASSERT_NE(tensorMap.count(K_CUSTOM_OP_INPUT_UID_1), 0u);
    const auto liftedInput1 = tensorMap[K_CUSTOM_OP_INPUT_UID_1];
    EXPECT_EQ(liftedInput1->get_uid(), K_CUSTOM_OP_INPUT_UID_1);
    EXPECT_EQ(liftedInput1->get_name(), "input1");
    EXPECT_EQ(liftedInput1->get_dim(), (std::vector<int64_t>{2, 3}));
    EXPECT_EQ(liftedInput1->get_stride(), (std::vector<int64_t>{3, 1}));

    // Verify output0 tensor
    ASSERT_NE(tensorMap.count(K_CUSTOM_OP_OUTPUT_UID_0), 0u);
    const auto liftedOutput0 = tensorMap[K_CUSTOM_OP_OUTPUT_UID_0];
    EXPECT_EQ(liftedOutput0->get_uid(), K_CUSTOM_OP_OUTPUT_UID_0);
    EXPECT_EQ(liftedOutput0->get_name(), "output0");
    EXPECT_EQ(liftedOutput0->get_dim(), (std::vector<int64_t>{2, 3}));
    EXPECT_EQ(liftedOutput0->get_stride(), (std::vector<int64_t>{3, 1}));

    // Verify 1 sub-node of the correct type
    auto& subNodes = liftedGraph->getSubNodes();
    ASSERT_EQ(subNodes.size(), 1u)
        << "Expected 1 operation node in lifted graph"; // NOLINT(readability-implicit-bool-conversion)

    auto* customOpNode = dynamic_cast<CustomOpNode*>(subNodes[0].get());
    ASSERT_NE(customOpNode, nullptr)
        << "Expected a CustomOpNode"; // NOLINT(readability-implicit-bool-conversion)

    // Verify custom op parameters
    EXPECT_EQ(customOpNode->attributes.get_custom_op_id(), K_CUSTOM_OP_ID);
    EXPECT_EQ(customOpNode->attributes.get_data(), K_CUSTOM_OP_OPAQUE_DATA);
    EXPECT_EQ(customOpNode->attributes.get_name(), "custom_op_test");
    EXPECT_EQ(customOpNode->attributes.get_compute_data_type(), DataType::FLOAT);
    EXPECT_FALSE(customOpNode->attributes.get_declared_flops().has_value());

    // Verify tensor references
    ASSERT_EQ(customOpNode->attributes.get_inputs().size(), 2u);
    EXPECT_EQ(customOpNode->attributes.get_inputs()[0]->get_uid(), K_CUSTOM_OP_INPUT_UID_0);
    EXPECT_EQ(customOpNode->attributes.get_inputs()[1]->get_uid(), K_CUSTOM_OP_INPUT_UID_1);
    ASSERT_EQ(customOpNode->attributes.get_outputs().size(), 1u);
    EXPECT_EQ(customOpNode->attributes.get_outputs()[0]->get_uid(), K_CUSTOM_OP_OUTPUT_UID_0);
}

// The declared work survives the backend's fromNode and the frontend's lifting. Host-only:
// lifting from serialized bytes needs no handle or device, so this runs as a plain test.
TEST(IntegrationCustomOpDescriptorLiftingHost, DeclaredFlopsRoundTrip)
{
    const auto originalGraph = buildCustomOpGraph();
    auto* original = dynamic_cast<CustomOpNode*>(originalGraph->getSubNodes()[0].get());
    ASSERT_NE(original, nullptr);
    original->attributes.set_declared_flops(4096);

    const auto liftedGraph = liftGraphWithoutFinalization(*originalGraph);
    ASSERT_NE(liftedGraph, nullptr);
    auto* lifted = dynamic_cast<CustomOpNode*>(liftedGraph->getSubNodes()[0].get());
    ASSERT_NE(lifted, nullptr);
    EXPECT_EQ(lifted->attributes.get_declared_flops(), 4096);
}

// After lifting, verifies tensor objects in the node attributes are the same
// shared_ptr instances as in the tensor map (pointer equality).
TEST_F(IntegrationCustomOpDescriptorLifting, CustomOpTensorSharingPreserved)
{
    const auto originalGraph = buildCustomOpGraph();

    const auto liftedGraph = liftGraph(*originalGraph, _handle);
    ASSERT_NE(liftedGraph, nullptr);

    auto tensorMap = liftedGraph->getTensorsByUid();

    auto& subNodes = liftedGraph->getSubNodes();
    ASSERT_EQ(subNodes.size(), 1u);

    auto* customOpNode = dynamic_cast<CustomOpNode*>(subNodes[0].get());
    ASSERT_NE(customOpNode, nullptr);

    // Verify pointer equality: tensor map and node attributes share the same objects
    EXPECT_EQ(tensorMap[K_CUSTOM_OP_INPUT_UID_0].get(),
              customOpNode->attributes.get_inputs()[0].get());
    EXPECT_EQ(tensorMap[K_CUSTOM_OP_INPUT_UID_1].get(),
              customOpNode->attributes.get_inputs()[1].get());
    EXPECT_EQ(tensorMap[K_CUSTOM_OP_OUTPUT_UID_0].get(),
              customOpNode->attributes.get_outputs()[0].get());
}

// Creates tensors without explicit set_uid(), verifies that auto-assigned UIDs
// survive the round trip and are all distinct.
TEST_F(IntegrationCustomOpDescriptorLifting, AutoAssignedUidsPreservedInRoundTrip)
{
    const auto graph = std::make_shared<TestableGraphLifting>();
    graph->set_name("AutoUidCustomOpLiftTest")
        .set_compute_data_type(DataType::FLOAT)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_io_data_type(DataType::FLOAT);

    // Create tensors without explicit UIDs (auto-assigned)
    const auto input0 = std::make_shared<TensorAttributes>();
    input0->set_name("input0").set_data_type(DataType::FLOAT);
    input0->set_dim({2, 3}).set_stride({3, 1});

    const auto input1 = std::make_shared<TensorAttributes>();
    input1->set_name("input1").set_data_type(DataType::FLOAT);
    input1->set_dim({2, 3}).set_stride({3, 1});

    CustomOpAttributes attrs;
    attrs.set_name("auto_uid_custom_op")
        .set_custom_op_id(K_CUSTOM_OP_ID)
        .set_data(K_CUSTOM_OP_OPAQUE_DATA);

    auto outputs = graph->custom_op({input0, input1}, 1, attrs);
    ASSERT_EQ(outputs.size(), 1u);
    outputs[0]->set_output(true).set_name("output0");
    outputs[0]->set_dim({2, 3}).set_stride({3, 1}).set_data_type(DataType::FLOAT);

    const auto liftedGraph = liftGraph(*graph, _handle);
    ASSERT_NE(liftedGraph, nullptr);

    const auto tensorMap = liftedGraph->getTensorsByUid();
    ASSERT_EQ(tensorMap.size(), 3u)
        << "Expected 3 tensors in lifted graph"; // NOLINT(readability-implicit-bool-conversion)

    // Collect all UIDs and verify they are distinct
    std::vector<int64_t> uids;
    uids.reserve(tensorMap.size());
    for(const auto& [uid, tensor] : tensorMap)
    {
        uids.push_back(uid);
    }
    std::sort(uids.begin(), uids.end());
    EXPECT_EQ(std::adjacent_find(uids.begin(), uids.end()), uids.end())
        << "All auto-assigned UIDs must be distinct"; // NOLINT(readability-implicit-bool-conversion)

    // Verify the node references tensors with auto-assigned UIDs
    auto& subNodes = liftedGraph->getSubNodes();
    ASSERT_EQ(subNodes.size(), 1u);

    auto* customOpNode = dynamic_cast<CustomOpNode*>(subNodes[0].get());
    ASSERT_NE(customOpNode, nullptr);

    // Verify all tensor UIDs are unique across inputs and outputs
    std::unordered_set<int64_t> nodeUids;
    for(const auto& tensor : customOpNode->attributes.get_inputs())
    {
        nodeUids.insert(tensor->get_uid());
    }
    for(const auto& tensor : customOpNode->attributes.get_outputs())
    {
        nodeUids.insert(tensor->get_uid());
    }
    EXPECT_EQ(nodeUids.size(), 3u)
        << "CustomOp node tensor UIDs are not distinct"; // NOLINT(readability-implicit-bool-conversion)
}

// Builds a custom op graph, serializes to binary, creates a backend descriptor
// from bytes (no handle, no finalize), calls fromBackendDescriptor(), and verifies
// all custom op fields survive the FlatBuffer-direct path.
TEST_F(IntegrationCustomOpDescriptorLifting, CustomOpLiftWithoutFinalization)
{
    const auto originalGraph = buildCustomOpGraph();

    const auto liftedGraph = liftGraphWithoutFinalization(*originalGraph);
    ASSERT_NE(liftedGraph, nullptr);

    // Verify graph-level data types
    EXPECT_EQ(liftedGraph->get_compute_data_type(), DataType::FLOAT);
    EXPECT_EQ(liftedGraph->get_intermediate_data_type(), DataType::FLOAT);
    EXPECT_EQ(liftedGraph->get_io_data_type(), DataType::FLOAT);

    // Verify the lifted graph has 1 operation node
    auto& subNodes = liftedGraph->getSubNodes();
    ASSERT_EQ(subNodes.size(), 1u);

    auto* customOpNode = dynamic_cast<CustomOpNode*>(subNodes[0].get());
    ASSERT_NE(customOpNode, nullptr);

    // Verify custom op parameters
    EXPECT_EQ(customOpNode->attributes.get_custom_op_id(), K_CUSTOM_OP_ID);
    EXPECT_EQ(customOpNode->attributes.get_data(), K_CUSTOM_OP_OPAQUE_DATA);
    EXPECT_EQ(customOpNode->attributes.get_name(), "custom_op_test");

    // Verify tensor dims and strides
    auto tensorMap = liftedGraph->getTensorsByUid();
    ASSERT_EQ(tensorMap.size(), 3u);

    ASSERT_NE(tensorMap.count(K_CUSTOM_OP_INPUT_UID_0), 0u);
    EXPECT_EQ(tensorMap[K_CUSTOM_OP_INPUT_UID_0]->get_dim(), (std::vector<int64_t>{2, 3}));
    EXPECT_EQ(tensorMap[K_CUSTOM_OP_INPUT_UID_0]->get_stride(), (std::vector<int64_t>{3, 1}));
    EXPECT_EQ(tensorMap[K_CUSTOM_OP_INPUT_UID_0]->get_name(), "input0");

    ASSERT_NE(tensorMap.count(K_CUSTOM_OP_INPUT_UID_1), 0u);
    EXPECT_EQ(tensorMap[K_CUSTOM_OP_INPUT_UID_1]->get_dim(), (std::vector<int64_t>{2, 3}));
    EXPECT_EQ(tensorMap[K_CUSTOM_OP_INPUT_UID_1]->get_stride(), (std::vector<int64_t>{3, 1}));
    EXPECT_EQ(tensorMap[K_CUSTOM_OP_INPUT_UID_1]->get_name(), "input1");

    ASSERT_NE(tensorMap.count(K_CUSTOM_OP_OUTPUT_UID_0), 0u);
    EXPECT_EQ(tensorMap[K_CUSTOM_OP_OUTPUT_UID_0]->get_dim(), (std::vector<int64_t>{2, 3}));
    EXPECT_EQ(tensorMap[K_CUSTOM_OP_OUTPUT_UID_0]->get_stride(), (std::vector<int64_t>{3, 1}));
    EXPECT_EQ(tensorMap[K_CUSTOM_OP_OUTPUT_UID_0]->get_name(), "output0");
}

// Builds a custom op graph with 1 input and 2 outputs, verifies the round-trip
// preserves tensor counts and UIDs correctly.
TEST_F(IntegrationCustomOpDescriptorLifting, SingleInputTwoOutputsRoundTrip)
{
    const auto graph = std::make_shared<TestableGraphLifting>();
    graph->set_name("SingleInputTwoOutputsTest")
        .set_compute_data_type(DataType::FLOAT)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_io_data_type(DataType::FLOAT);

    const auto input0 = std::make_shared<TensorAttributes>();
    input0->set_uid(K_CUSTOM_OP_INPUT_UID_0).set_name("input0").set_data_type(DataType::FLOAT);
    input0->set_dim({2, 3}).set_stride({3, 1});

    CustomOpAttributes attrs;
    attrs.set_name("single_input_two_outputs")
        .set_custom_op_id(K_CUSTOM_OP_ID)
        .set_data(K_CUSTOM_OP_OPAQUE_DATA);

    auto outputs = graph->custom_op({input0}, 2, attrs);
    ASSERT_EQ(outputs.size(), 2u);
    outputs[0]
        ->set_uid(K_CUSTOM_OP_OUTPUT_UID_0)
        .set_output(true)
        .set_name("output0")
        .set_dim({2, 3})
        .set_stride({3, 1})
        .set_data_type(DataType::FLOAT);
    outputs[1]
        ->set_uid(K_CUSTOM_OP_OUTPUT_UID_1)
        .set_output(true)
        .set_name("output1")
        .set_dim({2, 3})
        .set_stride({3, 1})
        .set_data_type(DataType::FLOAT);

    const auto liftedGraph = liftGraph(*graph, _handle);
    ASSERT_NE(liftedGraph, nullptr);

    // Verify 3 tensors: 1 input + 2 outputs
    const auto tensorMap = liftedGraph->getTensorsByUid();
    ASSERT_EQ(tensorMap.size(), 3u);

    ASSERT_NE(tensorMap.count(K_CUSTOM_OP_INPUT_UID_0), 0u);
    ASSERT_NE(tensorMap.count(K_CUSTOM_OP_OUTPUT_UID_0), 0u);
    ASSERT_NE(tensorMap.count(K_CUSTOM_OP_OUTPUT_UID_1), 0u);

    auto& subNodes = liftedGraph->getSubNodes();
    ASSERT_EQ(subNodes.size(), 1u);

    auto* customOpNode = dynamic_cast<CustomOpNode*>(subNodes[0].get());
    ASSERT_NE(customOpNode, nullptr);

    ASSERT_EQ(customOpNode->attributes.get_inputs().size(), 1u);
    EXPECT_EQ(customOpNode->attributes.get_inputs()[0]->get_uid(), K_CUSTOM_OP_INPUT_UID_0);
    ASSERT_EQ(customOpNode->attributes.get_outputs().size(), 2u);
    EXPECT_EQ(customOpNode->attributes.get_outputs()[0]->get_uid(), K_CUSTOM_OP_OUTPUT_UID_0);
    EXPECT_EQ(customOpNode->attributes.get_outputs()[1]->get_uid(), K_CUSTOM_OP_OUTPUT_UID_1);
    EXPECT_EQ(customOpNode->attributes.get_name(), "single_input_two_outputs");
}

TEST_F(IntegrationCustomOpDescriptorLifting, ZeroInputCustomOpRoundTrip)
{
    const auto originalGraph = buildZeroInputCustomOpGraph();

    const auto liftedGraph = liftGraph(*originalGraph, _handle);
    ASSERT_NE(liftedGraph, nullptr);

    auto& subNodes = liftedGraph->getSubNodes();
    ASSERT_EQ(subNodes.size(), 1u);

    auto* customOpNode = dynamic_cast<CustomOpNode*>(subNodes[0].get());
    ASSERT_NE(customOpNode, nullptr);

    ASSERT_EQ(customOpNode->attributes.get_inputs().size(), 0u);
    ASSERT_EQ(customOpNode->attributes.get_outputs().size(), 1u);
    EXPECT_EQ(customOpNode->attributes.get_outputs()[0]->get_uid(), K_CUSTOM_OP_OUTPUT_UID_0);
}

TEST_F(IntegrationCustomOpDescriptorLifting, ZeroOutputCustomOpRoundTrip)
{
    const auto originalGraph = buildZeroOutputCustomOpGraph();

    const auto liftedGraph = liftGraph(*originalGraph, _handle);
    ASSERT_NE(liftedGraph, nullptr);

    auto& subNodes = liftedGraph->getSubNodes();
    ASSERT_EQ(subNodes.size(), 1u);

    auto* customOpNode = dynamic_cast<CustomOpNode*>(subNodes[0].get());
    ASSERT_NE(customOpNode, nullptr);

    ASSERT_EQ(customOpNode->attributes.get_inputs().size(), 2u);
    ASSERT_EQ(customOpNode->attributes.get_outputs().size(), 0u);
}

} // namespace
