// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include "engines/kernel_ingestor_engine/packs/hip_mlops/batchnorm/BatchnormApplicabilityChecks.hpp"
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>

using namespace hip_kernel_provider;

TEST(TestBatchnormValidator, ValidInference)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidBatchnormInferenceGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());
    const auto& node = graph.getNode(0);
    const auto& attr = *node.attributes_as_BatchnormInferenceAttributes();

    BatchnormValidator validator(graph.getTensorMap());
    EXPECT_NO_THROW(validator.checkInferenceTensorConfigSupported(attr));
}

TEST(TestBatchnormValidator, ValidInferenceActiv)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidBatchnormFwdInferActGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& node = graph.getNode(0);
    const auto& attr = *node.attributes_as_BatchnormInferenceAttributes();

    const auto& activNode = graph.getNode(1);
    const auto& activAttrs = *activNode.attributes_as_PointwiseAttributes();

    BatchnormValidator validator(graph.getTensorMap());
    EXPECT_NO_THROW(validator.checkInferenceActivationTensorConfigSupported(attr, activAttrs));
}

TEST(TestBatchnormValidator, ValidVarianceExtInference)
{
    const auto builder
        = hipdnn_test_sdk::utilities::createValidBatchnormWithVarianceInferenceGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());
    const auto& node = graph.getNode(0);
    const auto& attr = *node.attributes_as_BatchnormInferenceAttributesVarianceExt();

    BatchnormValidator validator(graph.getTensorMap());
    EXPECT_NO_THROW(validator.checkInferenceVarianceExtTensorConfigSupported(attr));
}

TEST(TestBatchnormValidator, ValidVarianceExtInferenceActiv)
{
    const auto builder
        = hipdnn_test_sdk::utilities::createValidBatchnormWithVarianceInferenceActivGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& node = graph.getNode(0);
    const auto& attr = *node.attributes_as_BatchnormInferenceAttributesVarianceExt();

    const auto& activNode = graph.getNode(1);
    const auto& activAttrs = *activNode.attributes_as_PointwiseAttributes();

    BatchnormValidator validator(graph.getTensorMap());
    EXPECT_NO_THROW(
        validator.checkInferenceVarianceExtActivationTensorConfigSupported(attr, activAttrs));
}

TEST(TestBatchnormValidator, ValidFwdTraining)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidBatchnormFwdTrainingGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& node = graph.getNode(0);
    const auto& attr = *node.attributes_as_BatchnormAttributes();

    BatchnormValidator validator(graph.getTensorMap());
    EXPECT_NO_THROW(validator.checkFwdTrainingTensorConfigSupported(attr));
}

TEST(TestBatchnormValidator, ValidBwd)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidBatchnormBwdGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& node = graph.getNode(0);
    const auto& attr = *node.attributes_as_BatchnormBackwardAttributes();

    BatchnormValidator validator(graph.getTensorMap());
    EXPECT_NO_THROW(validator.checkBwdTensorConfigSupported(attr));
}

TEST(TestBatchnormValidator, ValidInferenceActivationBackward)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidBatchnormInferActBwdGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& bnInfNode = graph.getNode(0);
    const auto& actNode = graph.getNode(1);
    const auto& bnBwdNode = graph.getNode(2);

    const auto& bnInfAttr = *bnInfNode.attributes_as_BatchnormInferenceAttributes();
    const auto& actAttr = *actNode.attributes_as_PointwiseAttributes();
    const auto& bnBwdAttr = *bnBwdNode.attributes_as_BatchnormBackwardAttributes();

    BatchnormValidator validator(graph.getTensorMap());
    EXPECT_NO_THROW(
        validator.checkBwdActivationTensorConfigSupported(bnInfAttr, actAttr, bnBwdAttr));
}

namespace
{
using PointwiseMode = hipdnn_flatbuffers_sdk::data_objects::PointwiseMode;

struct ActivationCase
{
    PointwiseMode mode;
    flatbuffers::Optional<float> slope;
    bool forwardSupported;
    bool backwardSupported;
    flatbuffers::Optional<float> lowerClip = flatbuffers::nullopt;
};

class TestBatchnormActivationValidator : public ::testing::TestWithParam<ActivationCase>
{
};
} // namespace

TEST_P(TestBatchnormActivationValidator, SupportedReluParametersAndDirection)
{
    const auto& testCase = GetParam();
    for(const auto variant : {0, 1, 2, 3})
    {
        SCOPED_TRACE(variant);
        const auto original = [&]() {
            switch(variant)
            {
            case 0:
                return hipdnn_test_sdk::utilities::createValidBatchnormFwdInferActGraph();
            case 1:
                return hipdnn_test_sdk::utilities::
                    createValidBatchnormWithVarianceInferenceActivGraph();
            case 2:
                return hipdnn_test_sdk::utilities::createValidBatchnormFwdTrainingActivGraph();
            default:
                return hipdnn_test_sdk::utilities::createValidBatchnormInferActBwdGraph();
            }
        }();
        const auto nativeGraph
            = hipdnn_flatbuffers_sdk::data_objects::UnPackGraph(original.GetBufferPointer());
        auto* activation = nativeGraph->nodes[1]->attributes.AsPointwiseAttributes();
        activation->operation = testCase.mode;
        activation->relu_lower_clip_slope = testCase.slope;
        activation->relu_lower_clip = testCase.lowerClip;
        flatbuffers::FlatBufferBuilder builder;
        builder.Finish(
            hipdnn_flatbuffers_sdk::data_objects::CreateGraph(builder, nativeGraph.get()));
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
            builder.GetBufferPointer(), builder.GetSize());
        BatchnormValidator validator(graph.getTensorMap());
        const auto& attr = *graph.getNode(1).attributes_as_PointwiseAttributes();
        const auto validate = [&]() {
            switch(variant)
            {
            case 0:
                validator.checkInferenceActivationTensorConfigSupported(
                    *graph.getNode(0).attributes_as_BatchnormInferenceAttributes(), attr);
                break;
            case 1:
                validator.checkInferenceVarianceExtActivationTensorConfigSupported(
                    *graph.getNode(0).attributes_as_BatchnormInferenceAttributesVarianceExt(),
                    attr);
                break;
            case 2:
                validator.checkFwdTrainingActivationTensorConfigSupported(
                    *graph.getNode(0).attributes_as_BatchnormAttributes(), attr);
                break;
            default:
                validator.checkBwdActivationTensorConfigSupported(
                    *graph.getNode(0).attributes_as_BatchnormInferenceAttributes(),
                    attr,
                    *graph.getNode(2).attributes_as_BatchnormBackwardAttributes());
                break;
            }
        };
        if(variant == 3 ? testCase.backwardSupported : testCase.forwardSupported)
        {
            EXPECT_NO_THROW(validate());
        }
        else
        {
            EXPECT_THROW(validate(), hipdnn_plugin_sdk::HipdnnPluginException);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(
    ActivationContracts,
    TestBatchnormActivationValidator,
    ::testing::Values(
        ActivationCase{PointwiseMode::IDENTITY, flatbuffers::nullopt, true, true},
        ActivationCase{PointwiseMode::RELU_FWD, flatbuffers::nullopt, true, false},
        ActivationCase{PointwiseMode::RELU_BWD, flatbuffers::nullopt, false, true},
        ActivationCase{PointwiseMode::RELU_FWD, 0.1f, false, false},
        ActivationCase{PointwiseMode::RELU_BWD, 0.1f, false, false},
        ActivationCase{PointwiseMode::RELU_FWD, -0.1f, false, false},
        ActivationCase{PointwiseMode::RELU_BWD, -0.1f, false, false},
        ActivationCase{PointwiseMode::RELU_FWD, +0.0f, true, false},
        ActivationCase{PointwiseMode::RELU_BWD, +0.0f, false, true},
        ActivationCase{PointwiseMode::RELU_FWD, -0.0f, true, false},
        ActivationCase{PointwiseMode::RELU_BWD, -0.0f, false, true},
        ActivationCase{PointwiseMode::RELU_FWD, flatbuffers::nullopt, true, false, 0.5f},
        ActivationCase{PointwiseMode::RELU_BWD, flatbuffers::nullopt, false, true, 0.5f},
        ActivationCase{PointwiseMode::RELU_FWD, flatbuffers::nullopt, true, false, -0.5f},
        ActivationCase{PointwiseMode::RELU_BWD, flatbuffers::nullopt, false, true, -0.5f},
        ActivationCase{PointwiseMode::RELU_FWD, 0.0f, true, false, 0.5f},
        ActivationCase{PointwiseMode::RELU_BWD, 0.0f, false, true, 0.5f},
        ActivationCase{PointwiseMode::RELU_BWD, 0.1f, false, false, 0.5f}));

TEST(TestBatchnormValidator, MismatchShapes)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidBatchnormInferenceGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());
    const auto& node = graph.getNode(0);
    const auto& attr = *node.attributes_as_BatchnormInferenceAttributes();

    BatchnormValidator validator(graph.getTensorMap());
    EXPECT_NO_THROW(validator.checkInferenceTensorConfigSupported(attr));
}

namespace
{

flatbuffers::FlatBufferBuilder createInvalidTypeBatchnormActivGraph(
    hipdnn_flatbuffers_sdk::data_objects::DataType xType,
    hipdnn_flatbuffers_sdk::data_objects::DataType scaleType,
    hipdnn_flatbuffers_sdk::data_objects::DataType biasType,
    hipdnn_flatbuffers_sdk::data_objects::DataType meanType,
    hipdnn_flatbuffers_sdk::data_objects::DataType invVarianceType,
    hipdnn_flatbuffers_sdk::data_objects::DataType yType,
    hipdnn_flatbuffers_sdk::data_objects::DataType dyType,
    hipdnn_flatbuffers_sdk::data_objects::DataType computeDataType,
    hipdnn_flatbuffers_sdk::data_objects::PointwiseMode activ
    = hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensorAttributes;

    const std::vector<int64_t> strides{150528, 50176, 224, 1};
    const std::vector<int64_t> dims{1, 3, 224, 224};

    const std::vector<int64_t> derivedDims = hipdnn_data_sdk::utilities::getDerivedShape(dims);
    const std::vector<int64_t> derivedStrides = hipdnn_data_sdk::utilities::generateStrides(
        derivedDims, hipdnn_data_sdk::utilities::extractStrideOrder(strides));

    // inputs
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 1, "x", xType, &strides, &dims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 2, "scale", scaleType, &derivedStrides, &derivedDims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 3, "bias", biasType, &derivedStrides, &derivedDims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 4, "mean", meanType, &derivedStrides, &derivedDims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 5, "inv_variance", invVarianceType, &derivedStrides, &derivedDims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 6, "y", yType, &strides, &dims, true));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 7, "Dy", dyType, &strides, &dims, false)); // is_virtual = true

    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;

    // Node 0: Batchnorm Inference
    const auto bnInfAttributes
        = hipdnn_flatbuffers_sdk::data_objects::CreateBatchnormInferenceAttributes(
            builder,
            1, // x_tensor_uid
            4, // mean_tensor_uid
            5, // inv_variance_tensor_uid
            2, // scale_tensor_uid
            3, // bias_tensor_uid
            6 // y_tensor_uid (BN_Y - virtual)
        );

    nodes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "batchnorm_inference",
        computeDataType,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::BatchnormInferenceAttributes,
        bnInfAttributes.Union()));

    // Node 1: Pointwise
    const auto pointwiseAttributes
        = hipdnn_flatbuffers_sdk::data_objects::CreatePointwiseAttributes(
            builder,
            activ,
            std::nullopt, // relu_lower_clip
            std::nullopt, // relu_upper_clip
            std::nullopt, // relu_lower_clip_slope
            flatbuffers::nullopt, // axis_tensor_uid
            6, // in_0_tensor_uid (BN_Y)
            flatbuffers::nullopt, // in_1_tensor_uid
            flatbuffers::nullopt, // in_2_tensor_uid
            7 // out_0_tensor_uid (Dy - not virtual)
        );

    nodes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "relu_fwd",
        computeDataType,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::PointwiseAttributes,
        pointwiseAttributes.Union()));

    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builder,
        "test",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &tensorAttributes,
        &nodes);
    builder.Finish(graphOffset);
    return builder;
}
} // anonymous namespace

TEST(TestBatchnormValidator, ValidMismatchIOTypes)
{
    const auto builder = createInvalidTypeBatchnormActivGraph(
        hipdnn_flatbuffers_sdk::data_objects::DataType::HALF,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT);

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& node = graph.getNode(0);
    const auto& attr = *node.attributes_as_BatchnormInferenceAttributes();

    const auto& activNode = graph.getNode(1);
    const auto& activAttrs = *activNode.attributes_as_PointwiseAttributes();

    // Data type of input tensor can be upcasted to higher precision output tensor
    BatchnormValidator validator(graph.getTensorMap());
    EXPECT_NO_THROW(validator.checkInferenceActivationTensorConfigSupported(attr, activAttrs));
}

TEST(TestBatchnormValidator, InvalidIntermediateType)
{
    const auto builder = createInvalidTypeBatchnormActivGraph(
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::HALF,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT);

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& node = graph.getNode(0);
    const auto& attr = *node.attributes_as_BatchnormInferenceAttributes();

    const auto& activNode = graph.getNode(1);
    const auto& activAttrs = *activNode.attributes_as_PointwiseAttributes();

    // Y tensor is used an as intermediate tensor between batchnorm node and pointwise node.
    // Only the float type is supported for intermediate types
    BatchnormValidator validator(graph.getTensorMap());
    EXPECT_THROW(validator.checkInferenceActivationTensorConfigSupported(attr, activAttrs),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestBatchnormValidator, MismatchAffineTypes)
{
    const auto builder = createInvalidTypeBatchnormActivGraph(
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::HALF,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT);

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& node = graph.getNode(0);
    const auto& attr = *node.attributes_as_BatchnormInferenceAttributes();

    const auto& activNode = graph.getNode(1);
    const auto& activAttrs = *activNode.attributes_as_PointwiseAttributes();

    // Data type of affine tensors should match, expect exception when this isn't the case
    BatchnormValidator validator(graph.getTensorMap());
    EXPECT_THROW(validator.checkInferenceActivationTensorConfigSupported(attr, activAttrs),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestBatchnormValidator, MismatchStatTypes)
{
    const auto builder = createInvalidTypeBatchnormActivGraph(
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::HALF,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT);

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& node = graph.getNode(0);
    const auto& attr = *node.attributes_as_BatchnormInferenceAttributes();

    const auto& activNode = graph.getNode(1);
    const auto& activAttrs = *activNode.attributes_as_PointwiseAttributes();

    // Data type of stat tensors should match, expect exception when this isn't the case
    BatchnormValidator validator(graph.getTensorMap());
    EXPECT_THROW(validator.checkInferenceActivationTensorConfigSupported(attr, activAttrs),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestBatchnormValidator, MismatchIntermediateTypes)
{
    const auto builder = createInvalidTypeBatchnormActivGraph(
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::HALF,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT);

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& node = graph.getNode(0);
    const auto& attr = *node.attributes_as_BatchnormInferenceAttributes();

    const auto& activNode = graph.getNode(1);
    const auto& activAttrs = *activNode.attributes_as_PointwiseAttributes();

    // Data type of intermediate tensors should match, expect exception when this isn't the case
    BatchnormValidator validator(graph.getTensorMap());
    EXPECT_THROW(validator.checkInferenceActivationTensorConfigSupported(attr, activAttrs),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestBatchnormValidator, InvalidActivation)
{
    const auto builder = createInvalidTypeBatchnormActivGraph(
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RECIPROCAL);

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& node = graph.getNode(0);
    const auto& attr = *node.attributes_as_BatchnormInferenceAttributes();

    const auto& activNode = graph.getNode(1);
    const auto& activAttrs = *activNode.attributes_as_PointwiseAttributes();

    // Plan doesn't change to reciprocal activation mode yet
    BatchnormValidator validator(graph.getTensorMap());
    EXPECT_THROW(validator.checkInferenceActivationTensorConfigSupported(attr, activAttrs),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestBatchnormValidator, InvalidMixedTypes)
{
    const auto builder = createInvalidTypeBatchnormActivGraph(
        hipdnn_flatbuffers_sdk::data_objects::DataType::HALF,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT);

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& node = graph.getNode(0);
    const auto& attr = *node.attributes_as_BatchnormInferenceAttributes();

    const auto& activNode = graph.getNode(1);
    const auto& activAttrs = *activNode.attributes_as_PointwiseAttributes();

    // Mixed precision is only allowed if x and y are the same type or one of them is fp32
    BatchnormValidator validator(graph.getTensorMap());
    EXPECT_THROW(validator.checkInferenceActivationTensorConfigSupported(attr, activAttrs),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

namespace
{

flatbuffers::FlatBufferBuilder
    createExplicitShapeBatchnormActivGraph(const std::vector<int64_t>& xDims,
                                           const std::vector<int64_t>& xStrides,
                                           const std::vector<int64_t>& scaleDims,
                                           const std::vector<int64_t>& scaleStrides,
                                           const std::vector<int64_t>& biasDims,
                                           const std::vector<int64_t>& biasStrides,
                                           const std::vector<int64_t>& meanDims,
                                           const std::vector<int64_t>& meansStrides,
                                           const std::vector<int64_t>& invVarianceDims,
                                           const std::vector<int64_t>& invVarianceStrides,
                                           const std::vector<int64_t>& yDims,
                                           const std::vector<int64_t>& yStrides,
                                           const std::vector<int64_t>& dyDims,
                                           const std::vector<int64_t>& dyStrides)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensorAttributes;

    // inputs
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 1, "x", hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT, &xStrides, &xDims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        2,
        "scale",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &scaleStrides,
        &scaleDims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        3,
        "bias",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &biasStrides,
        &biasDims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        4,
        "mean",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &meansStrides,
        &meanDims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        5,
        "inv_variance",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &invVarianceStrides,
        &invVarianceDims));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        6,
        "y",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &yStrides,
        &yDims,
        true));

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        7,
        "Dy",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &dyStrides,
        &dyDims,
        false)); // is_virtual = true

    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;

    // Node 0: Batchnorm Inference
    const auto bnInfAttributes
        = hipdnn_flatbuffers_sdk::data_objects::CreateBatchnormInferenceAttributes(
            builder,
            1, // x_tensor_uid
            4, // mean_tensor_uid
            5, // inv_variance_tensor_uid
            2, // scale_tensor_uid
            3, // bias_tensor_uid
            6 // y_tensor_uid (BN_Y - virtual)
        );

    nodes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "batchnorm_inference",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::BatchnormInferenceAttributes,
        bnInfAttributes.Union()));

    // Node 1: Pointwise
    const auto pointwiseAttributes
        = hipdnn_flatbuffers_sdk::data_objects::CreatePointwiseAttributes(
            builder,
            hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD,
            std::nullopt, // relu_lower_clip
            std::nullopt, // relu_upper_clip
            std::nullopt, // relu_lower_clip_slope
            flatbuffers::nullopt, // axis_tensor_uid
            6, // in_0_tensor_uid (BN_Y)
            flatbuffers::nullopt, // in_1_tensor_uid
            flatbuffers::nullopt, // in_2_tensor_uid
            7 // out_0_tensor_uid (Dy - not virtual)
        );

    nodes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "relu_fwd",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::PointwiseAttributes,
        pointwiseAttributes.Union()));

    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builder,
        "test",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &tensorAttributes,
        &nodes);
    builder.Finish(graphOffset);
    return builder;
}
} // anonymous namespace

TEST(TestBatchnormValidator, MismatchIOShapes)
{
    const std::vector<int64_t> xDims{1, 3, 4, 4};
    const std::vector<int64_t> xStrides{48, 16, 4, 1};

    const std::vector<int64_t> dims{1, 3, 224, 224};
    const std::vector<int64_t> strides{150528, 50176, 224, 1};

    const std::vector<int64_t> derivedDims = hipdnn_data_sdk::utilities::getDerivedShape(dims);
    const std::vector<int64_t> derivedStrides = hipdnn_data_sdk::utilities::generateStrides(
        derivedDims, hipdnn_data_sdk::utilities::extractStrideOrder(strides));

    const auto builder = createExplicitShapeBatchnormActivGraph(xDims,
                                                                xStrides,
                                                                derivedDims,
                                                                derivedStrides,
                                                                derivedDims,
                                                                derivedStrides,
                                                                derivedDims,
                                                                derivedStrides,
                                                                derivedDims,
                                                                derivedStrides,
                                                                dims,
                                                                strides,
                                                                dims,
                                                                strides);

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& node = graph.getNode(0);
    const auto& attr = *node.attributes_as_BatchnormInferenceAttributes();

    const auto& activNode = graph.getNode(1);
    const auto& activAttrs = *activNode.attributes_as_PointwiseAttributes();

    // Data type of io tensors should match, expect exception when this isn't the case
    BatchnormValidator validator(graph.getTensorMap());
    EXPECT_THROW(validator.checkInferenceActivationTensorConfigSupported(attr, activAttrs),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestBatchnormValidator, MismatchAffineShapes)
{
    const std::vector<int64_t> dims{1, 3, 224, 224};
    const std::vector<int64_t> strides{150528, 50176, 224, 1};

    const std::vector<int64_t> scaleDims{1, 3, 4, 4};
    const std::vector<int64_t> scaleStrides{48, 16, 4, 1};

    const std::vector<int64_t> derivedDims = hipdnn_data_sdk::utilities::getDerivedShape(dims);
    const std::vector<int64_t> derivedStrides = hipdnn_data_sdk::utilities::generateStrides(
        derivedDims, hipdnn_data_sdk::utilities::extractStrideOrder(strides));

    const auto builder = createExplicitShapeBatchnormActivGraph(dims,
                                                                strides,
                                                                scaleDims,
                                                                scaleStrides,
                                                                derivedDims,
                                                                derivedStrides,
                                                                derivedDims,
                                                                derivedStrides,
                                                                derivedDims,
                                                                derivedStrides,
                                                                dims,
                                                                strides,
                                                                dims,
                                                                strides);

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& node = graph.getNode(0);
    const auto& attr = *node.attributes_as_BatchnormInferenceAttributes();

    const auto& activNode = graph.getNode(1);
    const auto& activAttrs = *activNode.attributes_as_PointwiseAttributes();

    // Data type of io tensors should match, expect exception when this isn't the case
    BatchnormValidator validator(graph.getTensorMap());
    EXPECT_THROW(validator.checkInferenceActivationTensorConfigSupported(attr, activAttrs),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestBatchnormValidator, MismatchStatShapes)
{
    const std::vector<int64_t> meanDims{1, 3, 4, 4};
    const std::vector<int64_t> meanStrides{48, 16, 4, 1};

    const std::vector<int64_t> dims{1, 3, 224, 224};
    const std::vector<int64_t> strides{150528, 50176, 224, 1};

    const std::vector<int64_t> derivedDims = hipdnn_data_sdk::utilities::getDerivedShape(dims);
    const std::vector<int64_t> derivedStrides = hipdnn_data_sdk::utilities::generateStrides(
        derivedDims, hipdnn_data_sdk::utilities::extractStrideOrder(strides));

    const auto builder = createExplicitShapeBatchnormActivGraph(dims,
                                                                strides,
                                                                derivedDims,
                                                                derivedStrides,
                                                                derivedDims,
                                                                derivedStrides,
                                                                meanDims,
                                                                meanStrides,
                                                                derivedDims,
                                                                derivedStrides,
                                                                dims,
                                                                strides,
                                                                dims,
                                                                strides);

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& node = graph.getNode(0);
    const auto& attr = *node.attributes_as_BatchnormInferenceAttributes();

    const auto& activNode = graph.getNode(1);
    const auto& activAttrs = *activNode.attributes_as_PointwiseAttributes();

    // Data type of io tensors should match, expect exception when this isn't the case
    BatchnormValidator validator(graph.getTensorMap());
    EXPECT_THROW(validator.checkInferenceActivationTensorConfigSupported(attr, activAttrs),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestBatchnormValidator, ValidAffineShapeNchwFullRank)
{
    const std::vector<int64_t> dims{1, 3, 224, 224};
    const std::vector<int64_t> strides{150528, 50176, 224, 1};

    const std::vector<int64_t> affineDims{1, 3, 1, 1};
    const std::vector<int64_t> affineStrides{3, 1, 1, 1};

    const std::vector<int64_t> derivedDims = hipdnn_data_sdk::utilities::getDerivedShape(dims);
    const std::vector<int64_t> derivedStrides = hipdnn_data_sdk::utilities::generateStrides(
        derivedDims, hipdnn_data_sdk::utilities::extractStrideOrder(strides));

    const auto builder = createExplicitShapeBatchnormActivGraph(dims,
                                                                strides,
                                                                affineDims,
                                                                affineStrides,
                                                                affineDims,
                                                                affineStrides,
                                                                derivedDims,
                                                                derivedStrides,
                                                                derivedDims,
                                                                derivedStrides,
                                                                dims,
                                                                strides,
                                                                dims,
                                                                strides);

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& node = graph.getNode(0);
    const auto& attr = *node.attributes_as_BatchnormInferenceAttributes();

    const auto& activNode = graph.getNode(1);
    const auto& activAttrs = *activNode.attributes_as_PointwiseAttributes();

    BatchnormValidator validator(graph.getTensorMap());
    EXPECT_NO_THROW(validator.checkInferenceActivationTensorConfigSupported(attr, activAttrs));
}

TEST(TestBatchnormValidator, ValidAffineShapeNchwRank3)
{
    const std::vector<int64_t> dims{1, 3, 224, 224};
    const std::vector<int64_t> strides{150528, 50176, 224, 1};

    const std::vector<int64_t> affineDims{3, 1, 1};
    const std::vector<int64_t> affineStrides{1, 1, 1};

    const std::vector<int64_t> derivedDims = hipdnn_data_sdk::utilities::getDerivedShape(dims);
    const std::vector<int64_t> derivedStrides = hipdnn_data_sdk::utilities::generateStrides(
        derivedDims, hipdnn_data_sdk::utilities::extractStrideOrder(strides));

    const auto builder = createExplicitShapeBatchnormActivGraph(dims,
                                                                strides,
                                                                affineDims,
                                                                affineStrides,
                                                                affineDims,
                                                                affineStrides,
                                                                derivedDims,
                                                                derivedStrides,
                                                                derivedDims,
                                                                derivedStrides,
                                                                dims,
                                                                strides,
                                                                dims,
                                                                strides);

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& node = graph.getNode(0);
    const auto& attr = *node.attributes_as_BatchnormInferenceAttributes();

    const auto& activNode = graph.getNode(1);
    const auto& activAttrs = *activNode.attributes_as_PointwiseAttributes();

    BatchnormValidator validator(graph.getTensorMap());
    EXPECT_NO_THROW(validator.checkInferenceActivationTensorConfigSupported(attr, activAttrs));
}

TEST(TestBatchnormValidator, InValidAffineShapeNchwRank2)
{
    const std::vector<int64_t> dims{1, 3, 224, 224};
    const std::vector<int64_t> strides{150528, 50176, 224, 1};

    const std::vector<int64_t> affineDims{3, 1};
    const std::vector<int64_t> affineStrides{1, 1};

    const std::vector<int64_t> derivedDims = hipdnn_data_sdk::utilities::getDerivedShape(dims);
    const std::vector<int64_t> derivedStrides = hipdnn_data_sdk::utilities::generateStrides(
        derivedDims, hipdnn_data_sdk::utilities::extractStrideOrder(strides));

    const auto builder = createExplicitShapeBatchnormActivGraph(dims,
                                                                strides,
                                                                affineDims,
                                                                affineStrides,
                                                                affineDims,
                                                                affineStrides,
                                                                derivedDims,
                                                                derivedStrides,
                                                                derivedDims,
                                                                derivedStrides,
                                                                dims,
                                                                strides,
                                                                dims,
                                                                strides);

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& node = graph.getNode(0);
    const auto& attr = *node.attributes_as_BatchnormInferenceAttributes();

    const auto& activNode = graph.getNode(1);
    const auto& activAttrs = *activNode.attributes_as_PointwiseAttributes();

    BatchnormValidator validator(graph.getTensorMap());
    EXPECT_THROW(validator.checkInferenceActivationTensorConfigSupported(attr, activAttrs),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestBatchnormValidator, InValidAffineShapeNchwRank1)
{
    const std::vector<int64_t> dims{1, 3, 224, 224};
    const std::vector<int64_t> strides{150528, 50176, 224, 1};

    const std::vector<int64_t> affineDims{3};
    const std::vector<int64_t> affineStrides{1};

    const std::vector<int64_t> derivedDims = hipdnn_data_sdk::utilities::getDerivedShape(dims);
    const std::vector<int64_t> derivedStrides = hipdnn_data_sdk::utilities::generateStrides(
        derivedDims, hipdnn_data_sdk::utilities::extractStrideOrder(strides));

    const auto builder = createExplicitShapeBatchnormActivGraph(dims,
                                                                strides,
                                                                affineDims,
                                                                affineStrides,
                                                                affineDims,
                                                                affineStrides,
                                                                derivedDims,
                                                                derivedStrides,
                                                                derivedDims,
                                                                derivedStrides,
                                                                dims,
                                                                strides,
                                                                dims,
                                                                strides);

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& node = graph.getNode(0);
    const auto& attr = *node.attributes_as_BatchnormInferenceAttributes();

    const auto& activNode = graph.getNode(1);
    const auto& activAttrs = *activNode.attributes_as_PointwiseAttributes();

    BatchnormValidator validator(graph.getTensorMap());
    EXPECT_THROW(validator.checkInferenceActivationTensorConfigSupported(attr, activAttrs),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestBatchnormValidator, ValidAffineShapeNhwcFullRank)
{
    const std::vector<int64_t> dims{1, 3, 224, 224};
    const std::vector<int64_t> strides{150528, 1, 672, 3}; // NHWC layout

    const std::vector<int64_t> affineDims{1, 3, 1, 1};
    const std::vector<int64_t> affineStrides{3, 1, 3, 3}; // NHWC layout

    const std::vector<int64_t> derivedDims = hipdnn_data_sdk::utilities::getDerivedShape(dims);
    const std::vector<int64_t> derivedStrides = hipdnn_data_sdk::utilities::generateStrides(
        derivedDims, hipdnn_data_sdk::utilities::extractStrideOrder(strides));

    const auto builder = createExplicitShapeBatchnormActivGraph(dims,
                                                                strides,
                                                                affineDims,
                                                                affineStrides,
                                                                affineDims,
                                                                affineStrides,
                                                                derivedDims,
                                                                derivedStrides,
                                                                derivedDims,
                                                                derivedStrides,
                                                                dims,
                                                                strides,
                                                                dims,
                                                                strides);

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& node = graph.getNode(0);
    const auto& attr = *node.attributes_as_BatchnormInferenceAttributes();

    const auto& activNode = graph.getNode(1);
    const auto& activAttrs = *activNode.attributes_as_PointwiseAttributes();

    BatchnormValidator validator(graph.getTensorMap());
    EXPECT_NO_THROW(validator.checkInferenceActivationTensorConfigSupported(attr, activAttrs));
}

TEST(TestBatchnormValidator, ValidAffineShapeNhwcRank3)
{
    const std::vector<int64_t> dims{1, 3, 224, 224};
    const std::vector<int64_t> strides{150528, 1, 672, 3}; // NHWC layout

    const std::vector<int64_t> affineDims{3, 1, 1};
    const std::vector<int64_t> affineStrides{1, 3, 3}; // Channel last layout

    const std::vector<int64_t> derivedDims = hipdnn_data_sdk::utilities::getDerivedShape(dims);
    const std::vector<int64_t> derivedStrides = hipdnn_data_sdk::utilities::generateStrides(
        derivedDims, hipdnn_data_sdk::utilities::extractStrideOrder(strides));

    const auto builder = createExplicitShapeBatchnormActivGraph(dims,
                                                                strides,
                                                                affineDims,
                                                                affineStrides,
                                                                affineDims,
                                                                affineStrides,
                                                                derivedDims,
                                                                derivedStrides,
                                                                derivedDims,
                                                                derivedStrides,
                                                                dims,
                                                                strides,
                                                                dims,
                                                                strides);

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& node = graph.getNode(0);
    const auto& attr = *node.attributes_as_BatchnormInferenceAttributes();

    const auto& activNode = graph.getNode(1);
    const auto& activAttrs = *activNode.attributes_as_PointwiseAttributes();

    BatchnormValidator validator(graph.getTensorMap());
    EXPECT_NO_THROW(validator.checkInferenceActivationTensorConfigSupported(attr, activAttrs));
}

TEST(TestBatchnormValidator, ValidAffineShapeNhwcRank2)
{
    const std::vector<int64_t> dims{1, 3, 224, 224};
    const std::vector<int64_t> strides{150528, 1, 672, 3}; // NHWC layout

    const std::vector<int64_t> affineDims{3, 1};
    const std::vector<int64_t> affineStrides{1, 3}; // Channel last layout

    const std::vector<int64_t> derivedDims = hipdnn_data_sdk::utilities::getDerivedShape(dims);
    const std::vector<int64_t> derivedStrides = hipdnn_data_sdk::utilities::generateStrides(
        derivedDims, hipdnn_data_sdk::utilities::extractStrideOrder(strides));

    const auto builder = createExplicitShapeBatchnormActivGraph(dims,
                                                                strides,
                                                                affineDims,
                                                                affineStrides,
                                                                affineDims,
                                                                affineStrides,
                                                                derivedDims,
                                                                derivedStrides,
                                                                derivedDims,
                                                                derivedStrides,
                                                                dims,
                                                                strides,
                                                                dims,
                                                                strides);

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& node = graph.getNode(0);
    const auto& attr = *node.attributes_as_BatchnormInferenceAttributes();

    const auto& activNode = graph.getNode(1);
    const auto& activAttrs = *activNode.attributes_as_PointwiseAttributes();

    BatchnormValidator validator(graph.getTensorMap());
    EXPECT_NO_THROW(validator.checkInferenceActivationTensorConfigSupported(attr, activAttrs));
}

TEST(TestBatchnormValidator, ValidAffineShapeNhwcRank1)
{
    const std::vector<int64_t> dims{1, 3, 224, 224};
    const std::vector<int64_t> strides{150528, 1, 672, 3}; // NHWC layout

    const std::vector<int64_t> affineDims{3};
    const std::vector<int64_t> affineStrides{1};

    const std::vector<int64_t> derivedDims = hipdnn_data_sdk::utilities::getDerivedShape(dims);
    const std::vector<int64_t> derivedStrides = hipdnn_data_sdk::utilities::generateStrides(
        derivedDims, hipdnn_data_sdk::utilities::extractStrideOrder(strides));

    const auto builder = createExplicitShapeBatchnormActivGraph(dims,
                                                                strides,
                                                                affineDims,
                                                                affineStrides,
                                                                affineDims,
                                                                affineStrides,
                                                                derivedDims,
                                                                derivedStrides,
                                                                derivedDims,
                                                                derivedStrides,
                                                                dims,
                                                                strides,
                                                                dims,
                                                                strides);

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& node = graph.getNode(0);
    const auto& attr = *node.attributes_as_BatchnormInferenceAttributes();

    const auto& activNode = graph.getNode(1);
    const auto& activAttrs = *activNode.attributes_as_PointwiseAttributes();

    BatchnormValidator validator(graph.getTensorMap());
    EXPECT_NO_THROW(validator.checkInferenceActivationTensorConfigSupported(attr, activAttrs));
}

TEST(TestBatchnormValidator, InvalidAffineShapeNchwBatchDimNotOne)
{
    const std::vector<int64_t> dims{1, 3, 224, 224};
    const std::vector<int64_t> strides{150528, 50176, 224, 1};

    const std::vector<int64_t> affineDims{2, 3, 1, 1};
    const std::vector<int64_t> affineStrides{3, 1, 1, 1};

    const std::vector<int64_t> derivedDims = hipdnn_data_sdk::utilities::getDerivedShape(dims);
    const std::vector<int64_t> derivedStrides = hipdnn_data_sdk::utilities::generateStrides(
        derivedDims, hipdnn_data_sdk::utilities::extractStrideOrder(strides));

    const auto builder = createExplicitShapeBatchnormActivGraph(dims,
                                                                strides,
                                                                affineDims,
                                                                affineStrides,
                                                                affineDims,
                                                                affineStrides,
                                                                derivedDims,
                                                                derivedStrides,
                                                                derivedDims,
                                                                derivedStrides,
                                                                dims,
                                                                strides,
                                                                dims,
                                                                strides);

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& node = graph.getNode(0);
    const auto& attr = *node.attributes_as_BatchnormInferenceAttributes();

    const auto& activNode = graph.getNode(1);
    const auto& activAttrs = *activNode.attributes_as_PointwiseAttributes();

    BatchnormValidator validator(graph.getTensorMap());
    EXPECT_THROW(validator.checkInferenceActivationTensorConfigSupported(attr, activAttrs),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestBatchnormValidator, InvalidAffineShapeNchwWrongChannelCount)
{
    const std::vector<int64_t> dims{1, 3, 224, 224};
    const std::vector<int64_t> strides{150528, 50176, 224, 1};

    const std::vector<int64_t> affineDims{1, 4, 1, 1};
    const std::vector<int64_t> affineStrides{4, 1, 1, 1};

    const std::vector<int64_t> derivedDims = hipdnn_data_sdk::utilities::getDerivedShape(dims);
    const std::vector<int64_t> derivedStrides = hipdnn_data_sdk::utilities::generateStrides(
        derivedDims, hipdnn_data_sdk::utilities::extractStrideOrder(strides));

    const auto builder = createExplicitShapeBatchnormActivGraph(dims,
                                                                strides,
                                                                affineDims,
                                                                affineStrides,
                                                                affineDims,
                                                                affineStrides,
                                                                derivedDims,
                                                                derivedStrides,
                                                                derivedDims,
                                                                derivedStrides,
                                                                dims,
                                                                strides,
                                                                dims,
                                                                strides);

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& node = graph.getNode(0);
    const auto& attr = *node.attributes_as_BatchnormInferenceAttributes();

    const auto& activNode = graph.getNode(1);
    const auto& activAttrs = *activNode.attributes_as_PointwiseAttributes();

    BatchnormValidator validator(graph.getTensorMap());
    EXPECT_THROW(validator.checkInferenceActivationTensorConfigSupported(attr, activAttrs),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestBatchnormValidator, InvalidAffineShapeNhwcSpatialDimsNotOne)
{
    const std::vector<int64_t> dims{1, 3, 224, 224};
    const std::vector<int64_t> strides{150528, 1, 672, 3}; // NHWC layout

    const std::vector<int64_t> affineDims{1, 3, 3, 1};
    const std::vector<int64_t> affineStrides{9, 1, 3, 3}; // NHWC layout

    const std::vector<int64_t> derivedDims = hipdnn_data_sdk::utilities::getDerivedShape(dims);
    const std::vector<int64_t> derivedStrides = hipdnn_data_sdk::utilities::generateStrides(
        derivedDims, hipdnn_data_sdk::utilities::extractStrideOrder(strides));

    const auto builder = createExplicitShapeBatchnormActivGraph(dims,
                                                                strides,
                                                                affineDims,
                                                                affineStrides,
                                                                affineDims,
                                                                affineStrides,
                                                                derivedDims,
                                                                derivedStrides,
                                                                derivedDims,
                                                                derivedStrides,
                                                                dims,
                                                                strides,
                                                                dims,
                                                                strides);

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& node = graph.getNode(0);
    const auto& attr = *node.attributes_as_BatchnormInferenceAttributes();

    const auto& activNode = graph.getNode(1);
    const auto& activAttrs = *activNode.attributes_as_PointwiseAttributes();

    BatchnormValidator validator(graph.getTensorMap());
    EXPECT_THROW(validator.checkInferenceActivationTensorConfigSupported(attr, activAttrs),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestBatchnormValidator, InvalidAffineShapeNhwcWrongChannelCount)
{
    const std::vector<int64_t> dims{1, 3, 224, 224};
    const std::vector<int64_t> strides{150528, 1, 672, 3}; // NHWC layout

    const std::vector<int64_t> affineDims{1, 4, 1, 1};
    const std::vector<int64_t> affineStrides{4, 1, 4, 4}; // NHWC layout

    const std::vector<int64_t> derivedDims = hipdnn_data_sdk::utilities::getDerivedShape(dims);
    const std::vector<int64_t> derivedStrides = hipdnn_data_sdk::utilities::generateStrides(
        derivedDims, hipdnn_data_sdk::utilities::extractStrideOrder(strides));

    const auto builder = createExplicitShapeBatchnormActivGraph(dims,
                                                                strides,
                                                                affineDims,
                                                                affineStrides,
                                                                affineDims,
                                                                affineStrides,
                                                                derivedDims,
                                                                derivedStrides,
                                                                derivedDims,
                                                                derivedStrides,
                                                                dims,
                                                                strides,
                                                                dims,
                                                                strides);

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& node = graph.getNode(0);
    const auto& attr = *node.attributes_as_BatchnormInferenceAttributes();

    const auto& activNode = graph.getNode(1);
    const auto& activAttrs = *activNode.attributes_as_PointwiseAttributes();

    BatchnormValidator validator(graph.getTensorMap());
    EXPECT_THROW(validator.checkInferenceActivationTensorConfigSupported(attr, activAttrs),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestBatchnormValidator, MismatchIOAffineLayouts)
{
    const std::vector<int64_t> dims{1, 3, 224, 224};
    const std::vector<int64_t> strides{150528, 50176, 224, 1};

    const std::vector<int64_t> affineDims{3, 1};
    const std::vector<int64_t> affineStrides{1, 3}; // Channel last layout

    const std::vector<int64_t> derivedDims = hipdnn_data_sdk::utilities::getDerivedShape(dims);
    const std::vector<int64_t> derivedStrides = hipdnn_data_sdk::utilities::generateStrides(
        derivedDims, hipdnn_data_sdk::utilities::extractStrideOrder(strides));

    const auto builder = createExplicitShapeBatchnormActivGraph(dims,
                                                                strides,
                                                                affineDims,
                                                                affineStrides,
                                                                affineDims,
                                                                affineStrides,
                                                                derivedDims,
                                                                derivedStrides,
                                                                derivedDims,
                                                                derivedStrides,
                                                                dims,
                                                                strides,
                                                                dims,
                                                                strides);

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& node = graph.getNode(0);
    const auto& attr = *node.attributes_as_BatchnormInferenceAttributes();

    const auto& activNode = graph.getNode(1);
    const auto& activAttrs = *activNode.attributes_as_PointwiseAttributes();

    BatchnormValidator validator(graph.getTensorMap());
    EXPECT_THROW(validator.checkInferenceActivationTensorConfigSupported(attr, activAttrs),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}
