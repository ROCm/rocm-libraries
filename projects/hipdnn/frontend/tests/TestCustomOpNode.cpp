// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_frontend/Types.hpp>
#include <hipdnn_frontend/attributes/CustomOpAttributes.hpp>
#include <hipdnn_frontend/attributes/GraphAttributes.hpp>
#include <hipdnn_frontend/node/CustomOpNode.hpp>
#include <hipdnn_frontend/node/PointwiseNode.hpp>

#include "fake_backend/MockHipdnnBackend.hpp"

#include <array>
#include <optional>
#include <unordered_map>
#include <vector>

using namespace hipdnn_frontend;
using namespace hipdnn_frontend::graph;

namespace
{
std::shared_ptr<TensorAttributes> makeTensor(const std::string& name,
                                             int64_t uid,
                                             const std::vector<int64_t>& dims,
                                             DataType dtype)
{
    auto tensor = std::make_shared<TensorAttributes>();
    tensor->set_name(name)
        .set_uid(uid)
        .set_dim(dims)
        .set_stride(hipdnn_data_sdk::utilities::generateStrides(dims))
        .set_data_type(dtype);
    return tensor;
}

// Lowers a custom op that declares 4096 FLOPs against a mock backend that gives a chosen
// answer to the declared FLOPs attribute, and records what it received.
class TestCustomOpNodeCreateOperation : public ::testing::Test
{
protected:
    std::shared_ptr<Mock_hipdnn_backend> _mockBackend;
    std::array<char, 4> _fakeDescriptors{};
    size_t _nextDescriptor = 0;

    void SetUp() override
    {
        using ::testing::_;
        using ::testing::Return;
        _mockBackend = std::make_shared<Mock_hipdnn_backend>();
        hipdnn_frontend::detail::IHipdnnBackend::setInstance(_mockBackend);
        EXPECT_CALL(*_mockBackend, backendCreateDescriptor(_, _))
            .WillRepeatedly(
                [this](hipdnnBackendDescriptorType_t, hipdnnBackendDescriptor_t* descriptor) {
                    *descriptor = reinterpret_cast<hipdnnBackendDescriptor_t>(
                        std::addressof(_fakeDescriptors.at(_nextDescriptor++)));
                    return HIPDNN_STATUS_SUCCESS;
                });
        EXPECT_CALL(*_mockBackend, backendSetAttribute(_, _, _, _, _))
            .WillRepeatedly(Return(HIPDNN_STATUS_SUCCESS));
        EXPECT_CALL(*_mockBackend, backendFinalize(_))
            .WillRepeatedly(Return(HIPDNN_STATUS_SUCCESS));
        EXPECT_CALL(*_mockBackend, backendDestroyDescriptor(_))
            .WillRepeatedly(Return(HIPDNN_STATUS_SUCCESS));
    }

    void TearDown() override
    {
        hipdnn_frontend::detail::IHipdnnBackend::resetInstance();
        _mockBackend.reset();
    }

    struct Lowered
    {
        Error error;
        size_t operations = 0;
        std::optional<int64_t> received;
    };

    // Lowers the op; the backend answers `answer` when the declared FLOPs attribute is set.
    Lowered lower(hipdnnStatus_t answer)
    {
        using ::testing::_;
        Lowered result;
        EXPECT_CALL(
            *_mockBackend,
            backendSetAttribute(
                _, HIPDNN_ATTR_OPERATION_CUSTOM_OP_DECLARED_FLOPS_EXT, HIPDNN_TYPE_INT64, 1, _))
            .WillRepeatedly([&result, answer](hipdnnBackendDescriptor_t,
                                              hipdnnBackendAttributeName_t,
                                              hipdnnBackendAttributeType_t,
                                              int64_t,
                                              const void* arrayOfElements) {
                result.received = *static_cast<const int64_t*>(arrayOfElements);
                return answer;
            });

        const GraphAttributes graphAttrs;
        CustomOpAttributes attr;
        attr.set_name("test_op")
            .set_custom_op_id("example.my_add")
            .set_outputs({makeTensor("output", 2, {2, 3}, DataType::FLOAT)})
            .set_declared_flops(4096)
            .set_compute_data_type(DataType::FLOAT);
        const CustomOpNode node(std::move(attr), graphAttrs);

        std::unordered_map<int64_t, hipdnn_frontend::detail::ScopedHipdnnBackendDescriptor>
            tensorDescs;
        std::vector<hipdnn_frontend::detail::ScopedHipdnnBackendDescriptor> operations;
        result.error = node.create_operation(tensorDescs, operations);
        result.operations = operations.size();
        return result;
    }
};
} // namespace

TEST_F(TestCustomOpNodeCreateOperation, SendsDeclaredFlopsToTheBackend)
{
    const auto lowered = lower(HIPDNN_STATUS_SUCCESS);
    EXPECT_TRUE(lowered.error.is_good()) << lowered.error.err_msg;
    EXPECT_EQ(lowered.operations, 1u);
    EXPECT_EQ(lowered.received, 4096);
}

// A backend built before the attribute answers NOT_SUPPORTED, whatever version it reports, so
// the frontend logs, leaves the value out and the op still lowers.
TEST_F(TestCustomOpNodeCreateOperation, BackendWithoutTheAttributeStillLowersTheOp)
{
    EXPECT_CALL(*_mockBackend, versionString()).WillRepeatedly(::testing::Return("0.5.0"));
    const auto lowered = lower(HIPDNN_STATUS_NOT_SUPPORTED);
    EXPECT_TRUE(lowered.error.is_good()) << lowered.error.err_msg;
    EXPECT_EQ(lowered.operations, 1u);
}

// Only NOT_SUPPORTED is tolerated: any other failure still fails the lowering.
TEST_F(TestCustomOpNodeCreateOperation, OtherBackendFailuresStillFail)
{
    EXPECT_CALL(*_mockBackend, getLastErrorString(::testing::_, ::testing::_))
        .Times(::testing::AnyNumber());
    const auto lowered = lower(HIPDNN_STATUS_BAD_PARAM);
    EXPECT_EQ(lowered.error.code, ErrorCode::HIPDNN_BACKEND_ERROR);
    EXPECT_EQ(lowered.operations, 0u);
}

TEST(TestCustomOpNode, GetNodeName)
{
    GraphAttributes graphAttrs;
    graphAttrs.set_compute_data_type(DataType::FLOAT);

    CustomOpAttributes attr;
    attr.set_name("my_custom_op");

    const CustomOpNode node(std::move(attr), graphAttrs);
    EXPECT_EQ(node.getNodeName(), "my_custom_op");
}

TEST(TestCustomOpNode, GatherTensors)
{
    GraphAttributes graphAttrs;
    graphAttrs.set_compute_data_type(DataType::FLOAT);

    const auto input = makeTensor("input", 1, {2, 3}, DataType::FLOAT);
    const auto output = makeTensor("output", 2, {2, 3}, DataType::FLOAT);

    CustomOpAttributes attr;
    attr.set_name("test_op").set_inputs({input}).set_outputs({output});

    const CustomOpNode node(std::move(attr), graphAttrs);

    hipdnn_frontend::detail::OrderedTensorSet allTensors;
    node.gather_hipdnn_tensors(allTensors);

    EXPECT_EQ(allTensors.size(), 2u);
    EXPECT_TRUE(allTensors.count(input));
    EXPECT_TRUE(allTensors.count(output));
}

TEST(TestCustomOpNode, GatherTensorsIncludesRaggedOffsetAux)
{
    GraphAttributes graphAttrs;
    graphAttrs.set_compute_data_type(DataType::FLOAT);

    // The aux tensors carry no UID; gathering them is what lets the graph assign one.
    const auto inputAux = std::make_shared<TensorAttributes>();
    inputAux->set_dim({5}).set_stride({1}).set_data_type(DataType::INT32);
    const auto outputAux = std::make_shared<TensorAttributes>();
    outputAux->set_dim({5}).set_stride({1}).set_data_type(DataType::INT32);

    const auto input = makeTensor("input", 1, {2, 3}, DataType::FLOAT);
    input->set_ragged_offset(inputAux);
    const auto output = makeTensor("output", 2, {2, 3}, DataType::FLOAT);
    output->set_ragged_offset(outputAux);

    CustomOpAttributes attr;
    attr.set_name("test_op").set_inputs({input}).set_outputs({output});

    const CustomOpNode node(std::move(attr), graphAttrs);

    hipdnn_frontend::detail::OrderedTensorSet allTensors;
    node.gather_hipdnn_tensors(allTensors);

    EXPECT_EQ(allTensors.size(), 4u);
    EXPECT_TRUE(allTensors.count(input));
    EXPECT_TRUE(allTensors.count(output));
    EXPECT_TRUE(allTensors.count(inputAux));
    EXPECT_TRUE(allTensors.count(outputAux));
}

TEST(TestCustomOpNode, GetInputOutputTensorAttributes)
{
    GraphAttributes graphAttrs;
    graphAttrs.set_compute_data_type(DataType::FLOAT);

    const auto inputA = makeTensor("input_a", 1, {2, 3}, DataType::FLOAT);
    const auto inputB = makeTensor("input_b", 2, {2, 3}, DataType::FLOAT);
    const auto output = makeTensor("output", 3, {2, 3}, DataType::FLOAT);

    CustomOpAttributes attr;
    attr.set_name("test_op").set_inputs({inputA, inputB}).set_outputs({output});

    const CustomOpNode node(std::move(attr), graphAttrs);

    const auto inputs = node.getNodeInputTensorAttributes();
    const auto outputs = node.getNodeOutputTensorAttributes();

    EXPECT_EQ(inputs.size(), 2u);
    EXPECT_EQ(outputs.size(), 1u);
}

TEST(TestCustomOpNode, PreValidateSucceeds)
{
    GraphAttributes graphAttrs;
    graphAttrs.set_compute_data_type(DataType::FLOAT);

    const auto input = makeTensor("input", 1, {2, 3}, DataType::FLOAT);
    const auto output = makeTensor("output", 2, {2, 3}, DataType::FLOAT);

    CustomOpAttributes attr;
    attr.set_name("test_op")
        .set_custom_op_id("example.my_add")
        .set_inputs({input})
        .set_outputs({output});

    const CustomOpNode node(std::move(attr), graphAttrs);

    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, ErrorCode::OK);
}

TEST(TestCustomOpNode, PreValidateSucceedsWithMultipleInputsAndOutputs)
{
    GraphAttributes graphAttrs;
    graphAttrs.set_compute_data_type(DataType::FLOAT);

    const auto inputA = makeTensor("input_a", 1, {2, 3}, DataType::FLOAT);
    const auto inputB = makeTensor("input_b", 2, {2, 3}, DataType::FLOAT);
    const auto inputC = makeTensor("input_c", 3, {2, 3}, DataType::FLOAT);
    const auto outputA = makeTensor("output_a", 4, {2, 3}, DataType::FLOAT);
    const auto outputB = makeTensor("output_b", 5, {2, 3}, DataType::FLOAT);

    CustomOpAttributes attr;
    attr.set_name("test_op")
        .set_custom_op_id("example.multi_io")
        .set_inputs({inputA, inputB, inputC})
        .set_outputs({outputA, outputB});

    const CustomOpNode node(std::move(attr), graphAttrs);

    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, ErrorCode::OK);
}

TEST(TestCustomOpNode, PreValidateSucceedsWithNoInputs)
{
    GraphAttributes graphAttrs;
    graphAttrs.set_compute_data_type(DataType::FLOAT);

    const auto output = makeTensor("output", 1, {2, 3}, DataType::FLOAT);

    CustomOpAttributes attr;
    attr.set_name("test_op").set_custom_op_id("example.generator").set_outputs({output});

    const CustomOpNode node(std::move(attr), graphAttrs);

    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, ErrorCode::OK);
}

TEST(TestCustomOpNode, PreValidateFailsWithNullInput)
{
    GraphAttributes graphAttrs;
    graphAttrs.set_compute_data_type(DataType::FLOAT);

    const auto output = makeTensor("output", 2, {2, 3}, DataType::FLOAT);

    CustomOpAttributes attr;
    attr.set_name("test_op")
        .set_custom_op_id("example.my_add")
        .set_inputs({nullptr})
        .set_outputs({output});

    const CustomOpNode node(std::move(attr), graphAttrs);

    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, ErrorCode::INVALID_VALUE);
}

TEST(TestCustomOpNode, PreValidateFailsWithNonPositiveDeclaredFlops)
{
    GraphAttributes graphAttrs;
    graphAttrs.set_compute_data_type(DataType::FLOAT);

    for(const int64_t declared : {int64_t{0}, int64_t{-1}})
    {
        SCOPED_TRACE(declared);
        CustomOpAttributes attr;
        attr.set_name("test_op")
            .set_custom_op_id("example.my_add")
            .set_outputs({makeTensor("output", 2, {2, 3}, DataType::FLOAT)})
            .set_declared_flops(declared);
        const CustomOpNode node(std::move(attr), graphAttrs);
        EXPECT_EQ(node.pre_validate_node().code, ErrorCode::INVALID_VALUE);
    }

    CustomOpAttributes positive;
    positive.set_name("test_op")
        .set_custom_op_id("example.my_add")
        .set_outputs({makeTensor("output", 2, {2, 3}, DataType::FLOAT)})
        .set_declared_flops(1);
    const CustomOpNode node(std::move(positive), graphAttrs);
    EXPECT_EQ(node.pre_validate_node().code, ErrorCode::OK);
}

TEST(TestCustomOpNode, PreValidateFailsWithNullOutput)
{
    GraphAttributes graphAttrs;
    graphAttrs.set_compute_data_type(DataType::FLOAT);

    const auto input = makeTensor("input", 1, {2, 3}, DataType::FLOAT);

    CustomOpAttributes attr;
    attr.set_name("test_op")
        .set_custom_op_id("example.my_add")
        .set_inputs({input})
        .set_outputs({nullptr});

    const CustomOpNode node(std::move(attr), graphAttrs);

    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, ErrorCode::INVALID_VALUE);
}

TEST(TestCustomOpNode, PostValidateSucceeds)
{
    GraphAttributes graphAttrs;
    graphAttrs.set_compute_data_type(DataType::FLOAT);

    const auto input = makeTensor("input", 1, {2, 3}, DataType::FLOAT);
    const auto output = makeTensor("output", 2, {2, 3}, DataType::FLOAT);

    CustomOpAttributes attr;
    attr.set_name("test_op")
        .set_custom_op_id("example.my_add")
        .set_compute_data_type(DataType::FLOAT)
        .set_inputs({input})
        .set_outputs({output});

    const CustomOpNode node(std::move(attr), graphAttrs);

    const auto err = node.post_validate_node();
    EXPECT_EQ(err.code, ErrorCode::OK);
}

TEST(TestCustomOpNode, PostValidateFailsWithoutCustomOpId)
{
    GraphAttributes graphAttrs;
    graphAttrs.set_compute_data_type(DataType::FLOAT);

    const auto input = makeTensor("input", 1, {2, 3}, DataType::FLOAT);
    const auto output = makeTensor("output", 2, {2, 3}, DataType::FLOAT);

    CustomOpAttributes attr;
    attr.set_name("test_op")
        .set_compute_data_type(DataType::FLOAT)
        .set_inputs({input})
        .set_outputs({output});

    const CustomOpNode node(std::move(attr), graphAttrs);

    const auto err = node.post_validate_node();
    EXPECT_EQ(err.code, ErrorCode::ATTRIBUTE_NOT_SET);
}

TEST(TestCustomOpNode, PostValidateFailsWithoutComputeDataType)
{
    const GraphAttributes graphAttrs;

    const auto input = makeTensor("input", 1, {2, 3}, DataType::FLOAT);
    const auto output = makeTensor("output", 2, {2, 3}, DataType::FLOAT);

    CustomOpAttributes attr;
    attr.set_name("test_op")
        .set_custom_op_id("example.my_add")
        .set_inputs({input})
        .set_outputs({output});

    const CustomOpNode node(std::move(attr), graphAttrs);

    const auto err = node.post_validate_node();
    EXPECT_EQ(err.code, ErrorCode::ATTRIBUTE_NOT_SET);
    EXPECT_NE(err.get_message().find("compute_data_type"), std::string::npos) << err.get_message();
    EXPECT_NE(err.get_message().find("Set the graph data types before adding nodes"),
              std::string::npos)
        << err.get_message();
}

TEST(TestCustomOpNode, InferPropertiesPropagatesContext)
{
    GraphAttributes graphAttrs;
    graphAttrs.set_compute_data_type(DataType::FLOAT);
    graphAttrs.set_io_data_type(DataType::HALF);

    const auto input = std::make_shared<TensorAttributes>();
    input->set_uid(1).set_dim({2, 3}).set_stride({3, 1});

    const auto output = std::make_shared<TensorAttributes>();
    output->set_uid(2).set_dim({2, 3}).set_stride({3, 1});

    CustomOpAttributes attr;
    attr.set_name("test_op").set_inputs({input}).set_outputs({output});

    CustomOpNode node(std::move(attr), graphAttrs);

    const auto err = node.infer_properties_node();
    EXPECT_EQ(err.code, ErrorCode::OK);
    EXPECT_EQ(input->get_data_type(), DataType::HALF);
    EXPECT_EQ(output->get_data_type(), DataType::HALF);
}

TEST(TestCustomOpNode, GetNodeTypeReturnsCustomOp)
{
    const GraphAttributes graphAttrs;
    const CustomOpNode node(CustomOpAttributes{}, graphAttrs);
    EXPECT_EQ(node.getNodeType(), NodeType::CUSTOM_OP);
}

TEST(TestCustomOpNode, NodeEqualsItselfAndEquivalentNodes)
{
    GraphAttributes graphAttrs;
    graphAttrs.set_compute_data_type(DataType::FLOAT);

    const auto makeAttr = [](const std::string& name) {
        CustomOpAttributes attr;
        attr.set_name(name)
            .set_custom_op_id("example.my_add")
            .set_compute_data_type(DataType::FLOAT)
            .set_inputs({makeTensor("input", 1, {2, 3}, DataType::FLOAT)})
            .set_outputs({makeTensor("output", 2, {2, 3}, DataType::FLOAT)})
            .set_data({1, 2, 3});
        return attr;
    };

    const CustomOpNode node(makeAttr("op"), graphAttrs);
    const INode& sameObject = node;
    EXPECT_TRUE(node == sameObject);
    EXPECT_TRUE(node.logicallyEquals(sameObject));

    const CustomOpNode sameNode(makeAttr("op"), graphAttrs);
    EXPECT_TRUE(node == sameNode);
    EXPECT_TRUE(node.logicallyEquals(sameNode));

    const CustomOpNode renamedNode(makeAttr("renamed_op"), graphAttrs);
    EXPECT_FALSE(node == renamedNode);
    EXPECT_TRUE(node.logicallyEquals(renamedNode));

    auto otherIdAttr = makeAttr("op");
    otherIdAttr.set_custom_op_id("example.my_mul");
    const CustomOpNode otherIdNode(std::move(otherIdAttr), graphAttrs);
    EXPECT_FALSE(node == otherIdNode);
    EXPECT_FALSE(node.logicallyEquals(otherIdNode));
}

TEST(TestCustomOpNode, NodeNotEqualToOtherNodeType)
{
    GraphAttributes graphAttrs;
    graphAttrs.set_compute_data_type(DataType::FLOAT);

    const CustomOpNode node(CustomOpAttributes{}, graphAttrs);
    const CustomOpNode emptyNode(CustomOpAttributes{}, graphAttrs);
    const PointwiseNode pointwiseNode(PointwiseAttributes{}, graphAttrs);

    EXPECT_TRUE(node == emptyNode);
    EXPECT_FALSE(node == pointwiseNode);
    EXPECT_FALSE(node.logicallyEquals(pointwiseNode));
    EXPECT_FALSE(pointwiseNode == node);
}
