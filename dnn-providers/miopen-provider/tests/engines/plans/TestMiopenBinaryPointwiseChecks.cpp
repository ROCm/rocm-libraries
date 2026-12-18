// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <array>
#include <cstdint>
#include <gtest/gtest.h>
#include <string>
#include <vector>

#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>
#include <hipdnn_test_sdk/utilities/MockGraph.hpp>

#include "common/MiopenTensorAlignmentTestUtils.hpp"
#include "common/PointwiseCommon.hpp"
#include "engines/plans/MiopenBinaryPointwiseChecks.hpp"

using namespace miopen_plugin;
using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_flatbuffers_sdk::flatbuffer_utilities;
using namespace pointwise_common;

using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_flatbuffers_sdk::data_objects::PointwiseMode;

class TestMiopenBinaryPointwiseChecksModes : public ::testing::TestWithParam<ModeCase>
{
};

TEST_P(TestMiopenBinaryPointwiseChecksModes, IsSupportedTrueForValidGraph)
{
    const auto builder = createPointwiseGraph(PointwiseGraphSpec::binary(GetParam().mode));
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_TRUE(binary_pointwise_applicability::isSupported(graph));
}

INSTANTIATE_TEST_SUITE_P(AllCases,
                         TestMiopenBinaryPointwiseChecksModes,
                         ::testing::ValuesIn(getBinaryModeCases()),
                         [](const ::testing::TestParamInfo<ModeCase>& info) {
                             return std::string(info.param.name);
                         });

// Mode-independent decline cases.

TEST(TestMiopenBinaryPointwiseChecks, IsSupportedFalseForMultiNodeGraph)
{
    const MockGraph mockGraph;
    EXPECT_CALL(mockGraph, nodeCount()).WillRepeatedly(::testing::Return(2));
    // The node-count guard must reject the graph before anything else is inspected: if it were
    // deleted or weakened, hasOnlySupportedAttributes() would be reached next, and this
    // expectation would fail the test instead of silently passing via gmock's default action.
    EXPECT_CALL(mockGraph, hasOnlySupportedAttributes(::testing::_)).Times(0);

    EXPECT_FALSE(binary_pointwise_applicability::isSupported(mockGraph));
}

TEST(TestMiopenBinaryPointwiseChecks, IsSupportedFalseForUnsupportedAttributes)
{
    const MockGraph mockGraph;
    EXPECT_CALL(mockGraph, nodeCount()).WillRepeatedly(::testing::Return(1));
    EXPECT_CALL(mockGraph, hasOnlySupportedAttributes(::testing::_))
        .WillOnce(::testing::Return(false));

    EXPECT_FALSE(binary_pointwise_applicability::isSupported(mockGraph));
}

TEST(TestMiopenBinaryPointwiseChecks, IsSupportedFalseForNonFloatComputeType)
{
    const auto builder
        = createPointwiseGraph(PointwiseGraphSpec::binary(PointwiseMode::ADD,
                                                          {1, 3, 4, 4},
                                                          std::vector<int64_t>{48, 16, 4, 1},
                                                          {1, 3, 4, 4},
                                                          std::vector<int64_t>{48, 16, 4, 1},
                                                          std::vector<int64_t>{1, 3, 1, 1},
                                                          std::vector<int64_t>{3, 1, 1, 1},
                                                          DataType::FLOAT,
                                                          DataType::HALF));
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(binary_pointwise_applicability::isSupported(graph));
}

TEST(TestMiopenBinaryPointwiseChecks, IsSupportedFalseForMissingSecondInput)
{
    // A node with no in_1_tensor_uid is a unary node, not this provider's concern.
    const auto builder = createPointwiseGraph(PointwiseGraphSpec::unary(PointwiseMode::ADD));
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(binary_pointwise_applicability::isSupported(graph));
}

TEST(TestMiopenBinaryPointwiseChecks, IsSupportedFalseForThirdInputPresent)
{
    auto spec = PointwiseGraphSpec::binary();
    spec.thirdInputDims = std::vector<int64_t>{1, 3, 4, 4};
    const auto builder = createPointwiseGraph(spec);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(binary_pointwise_applicability::isSupported(graph));
}

TEST(TestMiopenBinaryPointwiseChecks, IsSupportedFalseForVirtualFirstInput)
{
    const auto builder
        = createPointwiseGraph(PointwiseGraphSpec::binary(PointwiseMode::ADD,
                                                          {1, 3, 4, 4},
                                                          std::vector<int64_t>{48, 16, 4, 1},
                                                          {1, 3, 4, 4},
                                                          std::vector<int64_t>{48, 16, 4, 1},
                                                          std::vector<int64_t>{1, 3, 1, 1},
                                                          std::vector<int64_t>{3, 1, 1, 1},
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          std::nullopt,
                                                          /*virtualInput=*/true));
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(binary_pointwise_applicability::isSupported(graph));
}

TEST(TestMiopenBinaryPointwiseChecks, IsSupportedFalseForVirtualSecondInput)
{
    const auto builder
        = createPointwiseGraph(PointwiseGraphSpec::binary(PointwiseMode::ADD,
                                                          {1, 3, 4, 4},
                                                          std::vector<int64_t>{48, 16, 4, 1},
                                                          {1, 3, 4, 4},
                                                          std::vector<int64_t>{48, 16, 4, 1},
                                                          std::vector<int64_t>{1, 3, 1, 1},
                                                          std::vector<int64_t>{3, 1, 1, 1},
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          std::nullopt,
                                                          false,
                                                          false,
                                                          /*virtualSecondInput=*/true));
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(binary_pointwise_applicability::isSupported(graph));
}

TEST(TestMiopenBinaryPointwiseChecks, IsSupportedFalseForVirtualOutput)
{
    const auto builder
        = createPointwiseGraph(PointwiseGraphSpec::binary(PointwiseMode::ADD,
                                                          {1, 3, 4, 4},
                                                          std::vector<int64_t>{48, 16, 4, 1},
                                                          {1, 3, 4, 4},
                                                          std::vector<int64_t>{48, 16, 4, 1},
                                                          std::vector<int64_t>{1, 3, 1, 1},
                                                          std::vector<int64_t>{3, 1, 1, 1},
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          std::nullopt,
                                                          false,
                                                          true));
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(binary_pointwise_applicability::isSupported(graph));
}

TEST(TestMiopenBinaryPointwiseChecks, IsSupportedFalseForBfloat16Dtype)
{
    const auto builder
        = createPointwiseGraph(PointwiseGraphSpec::binary(PointwiseMode::ADD,
                                                          {1, 3, 4, 4},
                                                          std::vector<int64_t>{48, 16, 4, 1},
                                                          {1, 3, 4, 4},
                                                          std::vector<int64_t>{48, 16, 4, 1},
                                                          std::vector<int64_t>{1, 3, 1, 1},
                                                          std::vector<int64_t>{3, 1, 1, 1},
                                                          DataType::BFLOAT16,
                                                          DataType::FLOAT,
                                                          DataType::BFLOAT16));
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(binary_pointwise_applicability::isSupported(graph));
}

TEST(TestMiopenBinaryPointwiseChecks, IsSupportedTrueForHalfDtype)
{
    const auto builder
        = createPointwiseGraph(PointwiseGraphSpec::binary(PointwiseMode::ADD,
                                                          {1, 3, 4, 4},
                                                          std::vector<int64_t>{48, 16, 4, 1},
                                                          {1, 3, 4, 4},
                                                          std::vector<int64_t>{48, 16, 4, 1},
                                                          std::vector<int64_t>{1, 3, 1, 1},
                                                          std::vector<int64_t>{3, 1, 1, 1},
                                                          DataType::HALF,
                                                          DataType::FLOAT,
                                                          DataType::HALF));
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_TRUE(binary_pointwise_applicability::isSupported(graph));
}

TEST(TestMiopenBinaryPointwiseChecks, IsSupportedFalseForMismatchedDtypes)
{
    const auto builder
        = createPointwiseGraph(PointwiseGraphSpec::binary(PointwiseMode::ADD,
                                                          {1, 3, 4, 4},
                                                          std::vector<int64_t>{48, 16, 4, 1},
                                                          {1, 3, 4, 4},
                                                          std::vector<int64_t>{48, 16, 4, 1},
                                                          std::vector<int64_t>{1, 3, 1, 1},
                                                          std::vector<int64_t>{3, 1, 1, 1},
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          DataType::HALF));
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(binary_pointwise_applicability::isSupported(graph));
}

TEST(TestMiopenBinaryPointwiseChecks, IsSupportedFalseForNullSecondInputStrides)
{
    const auto builder
        = createPointwiseGraph(PointwiseGraphSpec::binary(PointwiseMode::ADD,
                                                          {1, 3, 4, 4},
                                                          std::vector<int64_t>{48, 16, 4, 1},
                                                          {1, 3, 4, 4},
                                                          std::vector<int64_t>{48, 16, 4, 1},
                                                          std::vector<int64_t>{1, 3, 1, 1},
                                                          std::nullopt));
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(binary_pointwise_applicability::isSupported(graph));
}

TEST(TestMiopenBinaryPointwiseChecks, IsSupportedFalseForOutputRankBelowThree)
{
    const auto builder
        = createPointwiseGraph(PointwiseGraphSpec::binary(PointwiseMode::ADD,
                                                          {3, 4},
                                                          std::vector<int64_t>{4, 1},
                                                          {3, 4},
                                                          std::vector<int64_t>{4, 1},
                                                          std::vector<int64_t>{3, 4},
                                                          std::vector<int64_t>{4, 1}));
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(binary_pointwise_applicability::isSupported(graph));
}

TEST(TestMiopenBinaryPointwiseChecks, IsSupportedFalseForOutputRankAboveFive)
{
    const auto builder = createPointwiseGraph(
        PointwiseGraphSpec::binary(PointwiseMode::ADD,
                                   {1, 2, 3, 4, 5, 1},
                                   std::vector<int64_t>{120, 60, 20, 5, 1, 1},
                                   {1, 2, 3, 4, 5, 1},
                                   std::vector<int64_t>{120, 60, 20, 5, 1, 1},
                                   std::vector<int64_t>{1, 2, 3, 4, 5, 1},
                                   std::vector<int64_t>{120, 60, 20, 5, 1, 1}));
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(binary_pointwise_applicability::isSupported(graph));
}

TEST(TestMiopenBinaryPointwiseChecks, IsSupportedFalseForSecondInputRankMismatch)
{
    const auto builder
        = createPointwiseGraph(PointwiseGraphSpec::binary(PointwiseMode::ADD,
                                                          {1, 3, 4, 4},
                                                          std::vector<int64_t>{48, 16, 4, 1},
                                                          {1, 3, 4, 4},
                                                          std::vector<int64_t>{48, 16, 4, 1},
                                                          std::vector<int64_t>{3, 1, 1},
                                                          std::vector<int64_t>{1, 1, 1}));
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(binary_pointwise_applicability::isSupported(graph));
}

TEST(TestMiopenBinaryPointwiseChecks, IsSupportedFalseForNonPositiveDim)
{
    const auto builder
        = createPointwiseGraph(PointwiseGraphSpec::binary(PointwiseMode::ADD,
                                                          {1, 3, 4, 4},
                                                          std::vector<int64_t>{48, 16, 4, 1},
                                                          {1, 3, 4, 4},
                                                          std::vector<int64_t>{48, 16, 4, 1},
                                                          std::vector<int64_t>{1, 3, 1, 0},
                                                          std::vector<int64_t>{3, 1, 1, 1}));
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(binary_pointwise_applicability::isSupported(graph));
}

TEST(TestMiopenBinaryPointwiseChecks, IsSupportedFalseForNonPackedFirstInput)
{
    // Channel stride does not equal the product of trailing dims (4*4=16, not 8).
    const auto builder
        = createPointwiseGraph(PointwiseGraphSpec::binary(PointwiseMode::ADD,
                                                          {1, 3, 4, 4},
                                                          std::vector<int64_t>{48, 8, 4, 1},
                                                          {1, 3, 4, 4},
                                                          std::vector<int64_t>{48, 16, 4, 1},
                                                          std::vector<int64_t>{1, 3, 1, 1},
                                                          std::vector<int64_t>{3, 1, 1, 1}));
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(binary_pointwise_applicability::isSupported(graph));
}

TEST(TestMiopenBinaryPointwiseChecks, IsSupportedFalseForFirstInputBroadcasting)
{
    // A must equal the output shape exactly; MIOpen's tensorOp cannot broadcast its first
    // operand and this provider does not swap operands to make it fit.
    const auto builder
        = createPointwiseGraph(PointwiseGraphSpec::binary(PointwiseMode::ADD,
                                                          {1, 1, 4, 4},
                                                          std::vector<int64_t>{16, 16, 4, 1},
                                                          {1, 3, 4, 4},
                                                          std::vector<int64_t>{48, 16, 4, 1},
                                                          std::vector<int64_t>{1, 3, 1, 1},
                                                          std::vector<int64_t>{3, 1, 1, 1}));
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(binary_pointwise_applicability::isSupported(graph));
}

TEST(TestMiopenBinaryPointwiseChecks, IsSupportedFalseForSecondInputNotBroadcastable)
{
    // b's dim at an axis must be either 1 or equal to c's -- 2 is neither.
    const auto builder
        = createPointwiseGraph(PointwiseGraphSpec::binary(PointwiseMode::ADD,
                                                          {1, 3, 4, 4},
                                                          std::vector<int64_t>{48, 16, 4, 1},
                                                          {1, 3, 4, 4},
                                                          std::vector<int64_t>{48, 16, 4, 1},
                                                          std::vector<int64_t>{1, 2, 1, 1},
                                                          std::vector<int64_t>{2, 1, 1, 1}));
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(binary_pointwise_applicability::isSupported(graph));
}

TEST(TestMiopenBinaryPointwiseChecks, IsSupportedTrueForFullSizeSecondInputNoBroadcast)
{
    const auto builder
        = createPointwiseGraph(PointwiseGraphSpec::binary(PointwiseMode::ADD,
                                                          {1, 3, 4, 4},
                                                          std::vector<int64_t>{48, 16, 4, 1},
                                                          {1, 3, 4, 4},
                                                          std::vector<int64_t>{48, 16, 4, 1},
                                                          std::vector<int64_t>{1, 3, 4, 4},
                                                          std::vector<int64_t>{48, 16, 4, 1}));
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_TRUE(binary_pointwise_applicability::isSupported(graph));
}

TEST(TestMiopenBinaryPointwiseChecks, IsSupportedTrueRegardlessOfOverrideShape)
{
    // isApplicable (in the plan builder) declines override-shape graphs; the applicability
    // resolver tested here has no opinion on that flag at all.
    const auto builder
        = createPointwiseGraph(PointwiseGraphSpec::binary(PointwiseMode::ADD,
                                                          {1, 3, 4, 4},
                                                          std::vector<int64_t>{48, 16, 4, 1},
                                                          {1, 3, 4, 4},
                                                          std::vector<int64_t>{48, 16, 4, 1},
                                                          std::vector<int64_t>{1, 3, 1, 1},
                                                          std::vector<int64_t>{3, 1, 1, 1},
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          std::nullopt,
                                                          false,
                                                          false,
                                                          false,
                                                          /*overrideShapeEnabled=*/true));
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_TRUE(binary_pointwise_applicability::isSupported(graph));
}

// Modes this provider doesn't map to a miopenTensorOp_t.

class TestMiopenBinaryPointwiseChecksUnsupportedModes : public ::testing::TestWithParam<ModeCase>
{
};

TEST_P(TestMiopenBinaryPointwiseChecksUnsupportedModes, IsSupportedFalseForUnsupportedMode)
{
    const auto builder = createPointwiseGraph(PointwiseGraphSpec::binary(GetParam().mode));
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(binary_pointwise_applicability::isSupported(graph));
}

INSTANTIATE_TEST_SUITE_P(AllCases,
                         TestMiopenBinaryPointwiseChecksUnsupportedModes,
                         ::testing::Values(ModeCase{PointwiseMode::DIV, "Div"},
                                           ModeCase{PointwiseMode::CMP_GT, "CmpGt"},
                                           ModeCase{PointwiseMode::CMP_EQ, "CmpEq"},
                                           ModeCase{PointwiseMode::LOGICAL_AND, "LogicalAnd"},
                                           ModeCase{PointwiseMode::ADD_SQUARE, "AddSquare"},
                                           ModeCase{PointwiseMode::RELU_BWD, "ReluBwd"},
                                           ModeCase{PointwiseMode::SIGMOID_BWD, "SigmoidBwd"},
                                           ModeCase{PointwiseMode::TANH_BWD, "TanhBwd"},
                                           ModeCase{PointwiseMode::BINARY_SELECT, "BinarySelect"}),
                         [](const ::testing::TestParamInfo<ModeCase>& info) {
                             return std::string(info.param.name);
                         });

namespace
{

flatbuffers::FlatBufferBuilder buildGraphWithUnresolvableSecondInputUid()
{
    namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
    flatbuffers::FlatBufferBuilder fbb;

    const std::vector<int64_t> dims{1, 3, 4, 4};
    const std::vector<int64_t> strides{48, 16, 4, 1};

    std::vector<::flatbuffers::Offset<data_objects::TensorAttributes>> tensorAttributes;
    tensorAttributes.push_back(data_objects::CreateTensorAttributesDirect(
        fbb, 1, "input", DataType::FLOAT, &strides, &dims, false));
    tensorAttributes.push_back(data_objects::CreateTensorAttributesDirect(
        fbb, 2, "output", DataType::FLOAT, &strides, &dims, false));
    // Deliberately no tensor with uid 3 -- in_1_tensor_uid below dangles.

    const auto pwAttr = data_objects::CreatePointwiseAttributes(fbb,
                                                                PointwiseMode::ADD,
                                                                flatbuffers::nullopt,
                                                                flatbuffers::nullopt,
                                                                flatbuffers::nullopt,
                                                                flatbuffers::nullopt,
                                                                1,
                                                                3,
                                                                flatbuffers::nullopt,
                                                                2);

    std::vector<::flatbuffers::Offset<data_objects::Node>> nodes;
    nodes.push_back(
        data_objects::CreateNodeDirect(fbb,
                                       "pointwise",
                                       DataType::FLOAT,
                                       data_objects::NodeAttributes::PointwiseAttributes,
                                       pwAttr.Union()));

    const auto graphOffset = data_objects::CreateGraphDirect(
        fbb, "test", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensorAttributes, &nodes);
    fbb.Finish(graphOffset);
    return fbb;
}

// Builds the canonical valid binary graph, except in_1 (uid 3) carries the given tweak so the
// caller can flip one flag (pass-by-value / ragged) without hand-rolling the whole graph.
flatbuffers::FlatBufferBuilder
    buildGraphWithTweakedSecondInput(bool isRuntimePassByValue,
                                     flatbuffers::Optional<int64_t> raggedOffsetTensorUid)
{
    namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
    flatbuffers::FlatBufferBuilder fbb;

    const std::vector<int64_t> dims{1, 3, 4, 4};
    const std::vector<int64_t> strides{48, 16, 4, 1};

    std::vector<::flatbuffers::Offset<data_objects::TensorAttributes>> tensorAttributes;
    tensorAttributes.push_back(data_objects::CreateTensorAttributesDirect(
        fbb, 1, "input", DataType::FLOAT, &strides, &dims, false));
    tensorAttributes.push_back(data_objects::CreateTensorAttributesDirect(
        fbb, 2, "output", DataType::FLOAT, &strides, &dims, false));
    tensorAttributes.push_back(
        data_objects::CreateTensorAttributesDirect(fbb,
                                                   3,
                                                   "second_input",
                                                   DataType::FLOAT,
                                                   &strides,
                                                   &dims,
                                                   false,
                                                   data_objects::TensorValue::NONE,
                                                   0,
                                                   isRuntimePassByValue,
                                                   raggedOffsetTensorUid));

    const auto pwAttr = data_objects::CreatePointwiseAttributes(fbb,
                                                                PointwiseMode::ADD,
                                                                flatbuffers::nullopt,
                                                                flatbuffers::nullopt,
                                                                flatbuffers::nullopt,
                                                                flatbuffers::nullopt,
                                                                1,
                                                                3,
                                                                flatbuffers::nullopt,
                                                                2);

    std::vector<::flatbuffers::Offset<data_objects::Node>> nodes;
    nodes.push_back(
        data_objects::CreateNodeDirect(fbb,
                                       "pointwise",
                                       DataType::FLOAT,
                                       data_objects::NodeAttributes::PointwiseAttributes,
                                       pwAttr.Union()));

    const auto graphOffset = data_objects::CreateGraphDirect(
        fbb, "test", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensorAttributes, &nodes);
    fbb.Finish(graphOffset);
    return fbb;
}

flatbuffers::FlatBufferBuilder buildGraphWithInPlaceOutput(int64_t outUid)
{
    namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
    flatbuffers::FlatBufferBuilder fbb;

    const std::vector<int64_t> dims{1, 3, 4, 4};
    const std::vector<int64_t> strides{48, 16, 4, 1};

    std::vector<::flatbuffers::Offset<data_objects::TensorAttributes>> tensorAttributes;
    tensorAttributes.push_back(data_objects::CreateTensorAttributesDirect(
        fbb, 1, "input", DataType::FLOAT, &strides, &dims, false));
    tensorAttributes.push_back(data_objects::CreateTensorAttributesDirect(
        fbb, 3, "second_input", DataType::FLOAT, &strides, &dims, false));

    const auto pwAttr
        = data_objects::CreatePointwiseAttributes(fbb,
                                                  PointwiseMode::ADD,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  flatbuffers::nullopt,
                                                  1,
                                                  3,
                                                  flatbuffers::nullopt,
                                                  outUid); // in-place: aliases in_0 or in_1

    std::vector<::flatbuffers::Offset<data_objects::Node>> nodes;
    nodes.push_back(
        data_objects::CreateNodeDirect(fbb,
                                       "pointwise",
                                       DataType::FLOAT,
                                       data_objects::NodeAttributes::PointwiseAttributes,
                                       pwAttr.Union()));

    const auto graphOffset = data_objects::CreateGraphDirect(
        fbb, "test", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensorAttributes, &nodes);
    fbb.Finish(graphOffset);
    return fbb;
}

} // namespace

TEST(TestMiopenBinaryPointwiseChecks, IsSupportedFalseForUnresolvableSecondInputUid)
{
    const auto builder = buildGraphWithUnresolvableSecondInputUid();
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(binary_pointwise_applicability::isSupported(graph));
}

TEST(TestMiopenBinaryPointwiseChecks, IsSupportedFalseForDimsStridesSizeMismatch)
{
    const auto builder
        = createPointwiseGraph(PointwiseGraphSpec::binary(PointwiseMode::ADD,
                                                          {1, 3, 4, 4},
                                                          std::vector<int64_t>{48, 16, 4, 1},
                                                          {1, 3, 4, 4},
                                                          std::vector<int64_t>{48, 16, 4, 1},
                                                          std::vector<int64_t>{1, 3, 1, 1},
                                                          std::vector<int64_t>{3, 1, 1}));
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(binary_pointwise_applicability::isSupported(graph));
}

TEST(TestMiopenBinaryPointwiseChecks, IsSupportedFalseForPassByValueSecondInput)
{
    const auto builder = buildGraphWithTweakedSecondInput(true, flatbuffers::nullopt);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(binary_pointwise_applicability::isSupported(graph));
}

TEST(TestMiopenBinaryPointwiseChecks, IsSupportedFalseForRaggedSecondInput)
{
    const auto builder = buildGraphWithTweakedSecondInput(false, 7);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(binary_pointwise_applicability::isSupported(graph));
}

TEST(TestMiopenBinaryPointwiseChecks, IsSupportedFalseForInPlaceOutputEqualsFirstInput)
{
    const auto builder = buildGraphWithInPlaceOutput(1);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(binary_pointwise_applicability::isSupported(graph));
}

TEST(TestMiopenBinaryPointwiseChecks, IsSupportedFalseForInPlaceOutputEqualsSecondInput)
{
    const auto builder = buildGraphWithInPlaceOutput(3);
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(binary_pointwise_applicability::isSupported(graph));
}

TEST(TestMiopenBinaryPointwiseChecks, IsSupportedFalseForOutputRankZero)
{
    const auto builder = createPointwiseGraph(PointwiseGraphSpec::binary(PointwiseMode::ADD,
                                                                         {},
                                                                         std::vector<int64_t>{},
                                                                         {},
                                                                         std::vector<int64_t>{},
                                                                         std::vector<int64_t>{},
                                                                         std::vector<int64_t>{}));
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(binary_pointwise_applicability::isSupported(graph));
}

TEST(TestMiopenBinaryPointwiseChecks, IsSupportedFalseForFirstInputRankMismatch)
{
    const auto builder
        = createPointwiseGraph(PointwiseGraphSpec::binary(PointwiseMode::ADD,
                                                          {3, 4, 4},
                                                          std::vector<int64_t>{16, 4, 1},
                                                          {1, 3, 4, 4},
                                                          std::vector<int64_t>{48, 16, 4, 1},
                                                          std::vector<int64_t>{1, 3, 1, 1},
                                                          std::vector<int64_t>{3, 1, 1, 1}));
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(binary_pointwise_applicability::isSupported(graph));
}

TEST(TestMiopenBinaryPointwiseChecks, IsSupportedFalseForNegativeStride)
{
    const auto builder
        = createPointwiseGraph(PointwiseGraphSpec::binary(PointwiseMode::ADD,
                                                          {1, 3, 4, 4},
                                                          std::vector<int64_t>{48, 16, 4, 1},
                                                          {1, 3, 4, 4},
                                                          std::vector<int64_t>{48, 16, 4, 1},
                                                          std::vector<int64_t>{1, 3, 1, 1},
                                                          std::vector<int64_t>{3, 1, 1, -1}));
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(binary_pointwise_applicability::isSupported(graph));
}

TEST(TestMiopenBinaryPointwiseChecks, IsSupportedFalseForOutputElementCountExceedsInt32Max)
{
    // 2 * 40000 * 40000 * 1 > INT32_MAX, and stays packed/channels-first.
    const std::vector<int64_t> dims{2, 40000, 40000, 1};
    const std::vector<int64_t> strides{1600000000, 40000, 1, 1};
    const auto builder = createPointwiseGraph(PointwiseGraphSpec::binary(
        PointwiseMode::ADD, dims, strides, dims, strides, dims, strides));
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(binary_pointwise_applicability::isSupported(graph));
}

TEST(TestMiopenBinaryPointwiseChecks, IsSupportedFalseForElementCountOverflowingInt64)
{
    const std::vector<int64_t> dims{8192, 8192, 8192, 8192, 8192};
    const std::vector<int64_t> strides{4503599627370496, 549755813888, 67108864, 8192, 1};
    const auto builder = createPointwiseGraph(PointwiseGraphSpec::binary(
        PointwiseMode::ADD, dims, strides, dims, strides, dims, strides));
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(binary_pointwise_applicability::isSupported(graph));
}

// ============================================================================
// Ragged tensors and byte alignment
// ============================================================================

namespace
{

namespace fb = hipdnn_flatbuffers_sdk::data_objects;

constexpr int64_t IN0_UID = 1;
constexpr int64_t OUT_UID = 2;
constexpr int64_t IN1_UID = 3;

constexpr std::array<DataType, 2> ALIGNMENT_DATA_TYPES = {DataType::FLOAT, DataType::HALF};

flatbuffers::FlatBufferBuilder validBinaryGraph(DataType dataType)
{
    return createPointwiseGraph(PointwiseGraphSpec::binary(PointwiseMode::ADD,
                                                           {1, 3, 4, 4},
                                                           std::vector<int64_t>{48, 16, 4, 1},
                                                           {1, 3, 4, 4},
                                                           std::vector<int64_t>{48, 16, 4, 1},
                                                           {1, 3, 1, 1},
                                                           std::vector<int64_t>{3, 1, 1, 1},
                                                           dataType));
}

bool isSupportedBuilder(const flatbuffers::FlatBufferBuilder& builder)
{
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    return binary_pointwise_applicability::isSupported(graph);
}

flatbuffers::FlatBufferBuilder
    withAlignment(const flatbuffers::FlatBufferBuilder& source, int64_t uid, int64_t alignment)
{
    return mutateGraph(source, [&](fb::GraphT& graph) {
        for(const auto& tensor : graph.tensors)
        {
            if(tensor->uid == uid)
            {
                tensor->alignment = alignment;
            }
        }
    });
}

// Every data type and operand gives `expected` for each alignment.
void expectAlignments(bool expected, const std::vector<int64_t>& alignments)
{
    for(const auto dataType : ALIGNMENT_DATA_TYPES)
    {
        for(const auto uid : {IN0_UID, OUT_UID, IN1_UID})
        {
            for(const auto alignment : alignments)
            {
                EXPECT_EQ(
                    isSupportedBuilder(withAlignment(validBinaryGraph(dataType), uid, alignment)),
                    expected)
                    << "uid " << uid << " alignment " << alignment;
            }
        }
    }
}

} // namespace

TEST(TestMiopenBinaryPointwiseChecks, IsSupportedFalseForUnreferencedRaggedTensor)
{
    EXPECT_FALSE(isSupportedBuilder(test_tensor_alignment_common::withUnreferencedRaggedTensor(
        validBinaryGraph(DataType::FLOAT))));
}

TEST(TestMiopenBinaryPointwiseChecks, IsSupportedTrueForAlignmentSixteenAndThirtyTwo)
{
    expectAlignments(true, {16, 32});
}

TEST(TestMiopenBinaryPointwiseChecks, IsSupportedFalseForAlignmentBelowSixteen)
{
    expectAlignments(false, {8, 1});
}

TEST(TestMiopenBinaryPointwiseChecks, IsSupportedFalseForNonMultipleAndNonPositiveAlignment)
{
    expectAlignments(false, {24, 0, -4});
}

TEST(TestMiopenBinaryPointwiseChecks, LogsDeclineReasonForMisalignedTensor)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);

    EXPECT_FALSE(isSupportedBuilder(withAlignment(validBinaryGraph(DataType::FLOAT), IN1_UID, 8)));

    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "Tensor uid 3"))
        << recorder.getRecordedLogsAsString();
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "byte alignment 8"))
        << recorder.getRecordedLogsAsString();
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "required 16 bytes"))
        << recorder.getRecordedLogsAsString();
}
