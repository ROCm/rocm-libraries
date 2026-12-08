// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>
#include <limits>

#include "core/Utils.hpp"

#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>

using namespace hip_kernel_provider::core::utils;

namespace
{

/// Creates a minimal flatbuffer graph containing a single tensor with the given dims and strides.
/// Returns the FlatBufferBuilder that owns the buffer.
flatbuffers::FlatBufferBuilder createSingleTensorGraph(const std::vector<int64_t>& dims,
                                                       const std::vector<int64_t>& strides)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensorAttributes;

    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder,
        1,
        "tensor",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        &strides,
        &dims));

    const std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;
    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(
        builder,
        "test",
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        hipdnn_flatbuffers_sdk::data_objects::DataType::HALF,
        hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16,
        &tensorAttributes,
        &nodes);
    builder.Finish(graphOffset);
    return builder;
}

/// Extracts the TensorAttributes pointer (UID 1) from a single-tensor graph.
const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*
    getTensor(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& graph)
{
    return graph.getTensorMap().at(1);
}

} // namespace

// ============================================================================
// findTensorAttributes
// ============================================================================

TEST(TestFindTensorAttributes, FindsTensorWithMatchingUid)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidBatchnormInferenceGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& tensorMap = graph.getTensorMap();

    // UID 1 is the x tensor in the test graph
    const auto& attrs = findTensorAttributes(tensorMap, 1);
    EXPECT_EQ(attrs.uid(), 1);
}

TEST(TestFindTensorAttributes, ThrowsWhenUidNotFound)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidBatchnormInferenceGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& tensorMap = graph.getTensorMap();

    EXPECT_THROW(findTensorAttributes(tensorMap, 9999), hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestFindTensorAttributes, ThrowsWhenMapIsEmpty)
{
    const std::unordered_map<int64_t, const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>
        emptyMap;

    EXPECT_THROW(findTensorAttributes(emptyMap, 1), hipdnn_plugin_sdk::HipdnnPluginException);
}

// ============================================================================
// isChannelLastLayout - 3D
// ============================================================================

TEST(TestIsChannelLastLayout, ReturnsTrueForNlc3D)
{
    const std::vector<int64_t> dims = {1, 3, 224};
    const auto strides = hipdnn_data_sdk::utilities::generateStrides(
        dims, hipdnn_data_sdk::utilities::TensorLayout::NLC.strideOrder);

    const auto builder = createSingleTensorGraph(dims, strides);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    EXPECT_TRUE(isChannelLastLayout(getTensor(graph)));
}

TEST(TestIsChannelLastLayout, ReturnsFalseForNcl3D)
{
    const std::vector<int64_t> dims = {1, 3, 224};
    const auto strides = hipdnn_data_sdk::utilities::generateStrides(
        dims, hipdnn_data_sdk::utilities::TensorLayout::NCL.strideOrder);

    const auto builder = createSingleTensorGraph(dims, strides);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(isChannelLastLayout(getTensor(graph)));
}

// ============================================================================
// isChannelLastLayout - 4D
// ============================================================================

TEST(TestIsChannelLastLayout, ReturnsTrueForNhwc4D)
{
    const std::vector<int64_t> dims = {1, 3, 224, 224};
    const auto strides = hipdnn_data_sdk::utilities::generateStrides(
        dims, hipdnn_data_sdk::utilities::TensorLayout::NHWC.strideOrder);

    const auto builder = createSingleTensorGraph(dims, strides);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    EXPECT_TRUE(isChannelLastLayout(getTensor(graph)));
}

TEST(TestIsChannelLastLayout, ReturnsFalseForNchw4D)
{
    const std::vector<int64_t> dims = {1, 3, 224, 224};
    const auto strides = hipdnn_data_sdk::utilities::generateStrides(
        dims, hipdnn_data_sdk::utilities::TensorLayout::NCHW.strideOrder);

    const auto builder = createSingleTensorGraph(dims, strides);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(isChannelLastLayout(getTensor(graph)));
}

// ============================================================================
// isChannelLastLayout - 5D
// ============================================================================

TEST(TestIsChannelLastLayout, ReturnsTrueForNdhwc5D)
{
    const std::vector<int64_t> dims = {1, 3, 8, 224, 224};
    const auto strides = hipdnn_data_sdk::utilities::generateStrides(
        dims, hipdnn_data_sdk::utilities::TensorLayout::NDHWC.strideOrder);

    const auto builder = createSingleTensorGraph(dims, strides);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    EXPECT_TRUE(isChannelLastLayout(getTensor(graph)));
}

TEST(TestIsChannelLastLayout, ReturnsFalseForNcdhw5D)
{
    const std::vector<int64_t> dims = {1, 3, 8, 224, 224};
    const auto strides = hipdnn_data_sdk::utilities::generateStrides(
        dims, hipdnn_data_sdk::utilities::TensorLayout::NCDHW.strideOrder);

    const auto builder = createSingleTensorGraph(dims, strides);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    EXPECT_FALSE(isChannelLastLayout(getTensor(graph)));
}

// ============================================================================
// isChannelLastLayout - error cases
// ============================================================================

TEST(TestIsChannelLastLayout, ThrowsFor2DTensor)
{
    const std::vector<int64_t> dims = {3, 224};
    const std::vector<int64_t> strides = {224, 1};

    const auto builder = createSingleTensorGraph(dims, strides);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    EXPECT_THROW(isChannelLastLayout(getTensor(graph)), hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestIsChannelLastLayout, ThrowsFor6DTensor)
{
    const std::vector<int64_t> dims = {1, 3, 4, 8, 224, 224};
    const std::vector<int64_t> strides = {4816896, 1605632, 401408, 50176, 224, 1};

    const auto builder = createSingleTensorGraph(dims, strides);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    EXPECT_THROW(isChannelLastLayout(getTensor(graph)), hipdnn_plugin_sdk::HipdnnPluginException);
}

// ============================================================================
// parseActivation
// ============================================================================

namespace
{

// Helper function to create PointwiseAttributes
flatbuffers::FlatBufferBuilder
    createPointwiseAttributes(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode mode,
                              flatbuffers::Optional<float> reluLowerClip = flatbuffers::nullopt,
                              flatbuffers::Optional<float> reluUpperClip = flatbuffers::nullopt,
                              flatbuffers::Optional<float> reluLowerClipSlope
                              = flatbuffers::nullopt,
                              flatbuffers::Optional<float> eluAlpha = flatbuffers::nullopt,
                              flatbuffers::Optional<float> softplusBeta = flatbuffers::nullopt)
{
    flatbuffers::FlatBufferBuilder builder;
    const auto attrOffset
        = hipdnn_flatbuffers_sdk::data_objects::CreatePointwiseAttributes(builder,
                                                                          mode,
                                                                          reluLowerClip,
                                                                          reluUpperClip,
                                                                          reluLowerClipSlope,
                                                                          flatbuffers::nullopt,
                                                                          0,
                                                                          flatbuffers::nullopt,
                                                                          flatbuffers::nullopt,
                                                                          1,
                                                                          flatbuffers::nullopt,
                                                                          eluAlpha,
                                                                          softplusBeta);
    builder.Finish(attrOffset);
    return builder;
}

} // namespace

TEST(TestParseActivation, ReluDefault)
{
    const auto builder
        = createPointwiseAttributes(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD);
    const auto* attrs
        = flatbuffers::GetRoot<hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes>(
            builder.GetBufferPointer());

    const auto params = parseActivation(*attrs);

    EXPECT_EQ(params.mode, ActivationMode::RELU);
    EXPECT_DOUBLE_EQ(params.alpha, 0.0);
}

TEST(TestParseActivation, ReluSignedZeroSlopeBehavesAsUnset)
{
    using hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes;
    using hipdnn_flatbuffers_sdk::data_objects::PointwiseMode;

    for(const auto mode : {PointwiseMode::RELU_FWD, PointwiseMode::RELU_BWD})
    {
        SCOPED_TRACE(EnumNamePointwiseMode(mode));
        for(const auto slope : {+0.0f, -0.0f})
        {
            SCOPED_TRACE(slope);
            const auto parseRelu
                = [&](flatbuffers::Optional<float> lower, flatbuffers::Optional<float> upper) {
                      const auto builder = createPointwiseAttributes(mode, lower, upper, slope);
                      return parseActivation(
                          *flatbuffers::GetRoot<PointwiseAttributes>(builder.GetBufferPointer()));
                  };

            const auto relu = parseRelu(flatbuffers::nullopt, flatbuffers::nullopt);
            EXPECT_EQ(relu.mode, ActivationMode::RELU);
            EXPECT_DOUBLE_EQ(relu.alpha, 0.0);

            const auto clipped = parseRelu(flatbuffers::nullopt, 5.0f);
            EXPECT_EQ(clipped.mode, ActivationMode::CLIPPED_RELU);
            EXPECT_DOUBLE_EQ(clipped.alpha, 5.0);

            const auto clamp = parseRelu(0.5f, 10.0f);
            EXPECT_EQ(clamp.mode, ActivationMode::CLAMP);
            EXPECT_DOUBLE_EQ(clamp.alpha, 0.5);
            EXPECT_DOUBLE_EQ(clamp.beta, 10.0);

            const auto lowerOnlyClamp = parseRelu(0.5f, flatbuffers::nullopt);
            EXPECT_EQ(lowerOnlyClamp.mode, ActivationMode::CLAMP);
            EXPECT_DOUBLE_EQ(lowerOnlyClamp.alpha, 0.5);
            EXPECT_DOUBLE_EQ(lowerOnlyClamp.beta,
                             static_cast<double>(std::numeric_limits<float>::max()));
        }
    }
}

TEST(TestParseActivation, ReluClippedUpperOnly)
{
    const auto builder = createPointwiseAttributes(
        hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD, flatbuffers::nullopt, 5.0f);
    const auto* attrs
        = flatbuffers::GetRoot<hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes>(
            builder.GetBufferPointer());

    const auto params = parseActivation(*attrs);

    EXPECT_EQ(params.mode, ActivationMode::CLIPPED_RELU);
    EXPECT_NEAR(params.alpha, 5.0f, 1e-10);
}

TEST(TestParseActivation, ReluClampLowerAndUpper)
{
    const auto builder = createPointwiseAttributes(
        hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD, 0.5f, 10.0f);
    const auto* attrs
        = flatbuffers::GetRoot<hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes>(
            builder.GetBufferPointer());

    const auto params = parseActivation(*attrs);

    EXPECT_EQ(params.mode, ActivationMode::CLAMP);
    EXPECT_NEAR(params.alpha, 0.5f, 1e-10);
    EXPECT_NEAR(params.beta, 10.0f, 1e-10);
}

TEST(TestParseActivation, ReluLeaky)
{
    for(const auto slope : {0.01f, -0.01f})
    {
        SCOPED_TRACE(slope);
        const auto builder = createPointwiseAttributes(
            hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_BWD,
            flatbuffers::nullopt,
            flatbuffers::nullopt,
            slope);
        const auto* attrs
            = flatbuffers::GetRoot<hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes>(
                builder.GetBufferPointer());

        const auto params = parseActivation(*attrs);
        EXPECT_EQ(params.mode, ActivationMode::LEAKY_RELU);
        EXPECT_DOUBLE_EQ(params.alpha, static_cast<double>(slope));
    }
}

TEST(TestParseActivation, ReluLowerClipOnly)
{
    using hipdnn_flatbuffers_sdk::data_objects::PointwiseMode;
    for(const auto mode : {PointwiseMode::RELU_FWD, PointwiseMode::RELU_BWD})
    {
        for(const float lowerClip : {-0.5f, 0.5f})
        {
            SCOPED_TRACE(static_cast<int>(mode));
            SCOPED_TRACE(lowerClip);
            const auto builder = createPointwiseAttributes(mode, lowerClip);
            const auto* attrs
                = flatbuffers::GetRoot<hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes>(
                    builder.GetBufferPointer());

            const auto params = parseActivation(*attrs);
            EXPECT_EQ(params.mode, ActivationMode::CLAMP);
            EXPECT_DOUBLE_EQ(params.alpha, static_cast<double>(lowerClip));
            EXPECT_DOUBLE_EQ(params.beta, static_cast<double>(std::numeric_limits<float>::max()));
        }
    }
}

TEST(TestParseActivation, ReluExplicitZeroLowerClip)
{
    const auto builder = createPointwiseAttributes(
        hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD, 0.0f);
    const auto* attrs
        = flatbuffers::GetRoot<hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes>(
            builder.GetBufferPointer());
    EXPECT_EQ(parseActivation(*attrs).mode, ActivationMode::RELU);
}

TEST(TestParseActivation, EluCustomAlpha)
{
    const auto builder
        = createPointwiseAttributes(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::ELU_FWD,
                                    flatbuffers::nullopt,
                                    flatbuffers::nullopt,
                                    flatbuffers::nullopt,
                                    1.50f);
    const auto* attrs
        = flatbuffers::GetRoot<hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes>(
            builder.GetBufferPointer());

    const auto params = parseActivation(*attrs);

    EXPECT_EQ(params.mode, ActivationMode::ELU);
    EXPECT_NEAR(params.alpha, 1.50f, 1e-10);
}

TEST(TestParseActivation, SoftplusValidBeta)
{
    const auto builder = createPointwiseAttributes(
        hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::SOFTPLUS_FWD,
        flatbuffers::nullopt,
        flatbuffers::nullopt,
        flatbuffers::nullopt,
        flatbuffers::nullopt,
        1.0f);
    const auto* attrs
        = flatbuffers::GetRoot<hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes>(
            builder.GetBufferPointer());

    const auto params = parseActivation(*attrs);

    EXPECT_EQ(params.mode, ActivationMode::SOFTRELU);
}

TEST(TestParseActivation, SoftplusInvalidBeta)
{
    const auto builder = createPointwiseAttributes(
        hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::SOFTPLUS_FWD,
        flatbuffers::nullopt,
        flatbuffers::nullopt,
        flatbuffers::nullopt,
        flatbuffers::nullopt,
        2.0f);
    const auto* attrs
        = flatbuffers::GetRoot<hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes>(
            builder.GetBufferPointer());

    EXPECT_THROW(parseActivation(*attrs), hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestParseActivation, Sigmoid)
{
    const auto builder = createPointwiseAttributes(
        hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::SIGMOID_FWD);
    const auto* attrs
        = flatbuffers::GetRoot<hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes>(
            builder.GetBufferPointer());

    const auto params = parseActivation(*attrs);
    EXPECT_EQ(params.mode, ActivationMode::LOGISTIC);
}

TEST(TestParseActivation, TanhWithDefaults)
{
    const auto builder
        = createPointwiseAttributes(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::TANH_BWD);
    const auto* attrs
        = flatbuffers::GetRoot<hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes>(
            builder.GetBufferPointer());

    const auto params = parseActivation(*attrs);

    EXPECT_EQ(params.mode, ActivationMode::TANH);
    EXPECT_DOUBLE_EQ(params.alpha, 1.0);
    EXPECT_DOUBLE_EQ(params.beta, 1.0);
}

TEST(TestParseActivation, TanhFwdWithDefaults)
{
    const auto builder
        = createPointwiseAttributes(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::TANH_FWD);
    const auto* attrs
        = flatbuffers::GetRoot<hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes>(
            builder.GetBufferPointer());

    const auto params = parseActivation(*attrs);

    EXPECT_EQ(params.mode, ActivationMode::TANH);
    EXPECT_DOUBLE_EQ(params.alpha, 1.0);
    EXPECT_DOUBLE_EQ(params.beta, 1.0);
}

TEST(TestParseActivation, AbsWithDefaults)
{
    const auto builder
        = createPointwiseAttributes(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::ABS);
    const auto* attrs
        = flatbuffers::GetRoot<hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes>(
            builder.GetBufferPointer());

    const auto params = parseActivation(*attrs);

    EXPECT_EQ(params.mode, ActivationMode::ABS);
    EXPECT_DOUBLE_EQ(params.alpha, 0.0);
    EXPECT_DOUBLE_EQ(params.beta, 0.0);
}

TEST(TestParseActivation, Passthru)
{
    const auto builder
        = createPointwiseAttributes(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::IDENTITY);
    const auto* attrs
        = flatbuffers::GetRoot<hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes>(
            builder.GetBufferPointer());

    const auto params = parseActivation(*attrs);

    EXPECT_EQ(params.mode, ActivationMode::PASTHRU);
}
