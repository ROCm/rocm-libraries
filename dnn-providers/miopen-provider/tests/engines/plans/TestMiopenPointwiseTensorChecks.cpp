// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "engines/plans/MiopenPointwiseTensorChecks.hpp"

#include <vector>

#include <gtest/gtest.h>
#include <hipdnn_flatbuffers_sdk/data_objects/pointwise_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_plugin_sdk/PluginApiDataTypes.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>

using namespace miopen_plugin;

namespace
{

flatbuffers::FlatBufferBuilder
    buildTensorAttrBuffer(int64_t uid,
                          hipdnn_flatbuffers_sdk::data_objects::DataType dataType,
                          const std::vector<int64_t>* dims,
                          const std::vector<int64_t>* strides,
                          bool isVirtual = false,
                          hipdnn_flatbuffers_sdk::data_objects::TensorValue valueType
                          = hipdnn_flatbuffers_sdk::data_objects::TensorValue::NONE,
                          bool isRuntimePassByValue = false)
{
    using hipdnn_flatbuffers_sdk::data_objects::TensorValue;

    flatbuffers::FlatBufferBuilder builder;
    flatbuffers::Offset<void> valueOffset = 0;
    if(valueType == TensorValue::Float32Value)
    {
        valueOffset = builder.CreateStruct(hipdnn_flatbuffers_sdk::data_objects::Float32Value(1.0f))
                          .Union();
    }
    else if(valueType == TensorValue::Float64Value)
    {
        valueOffset
            = builder.CreateStruct(hipdnn_flatbuffers_sdk::data_objects::Float64Value(1.0)).Union();
    }
    const auto attrOffset
        = hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(builder,
                                                                             uid,
                                                                             "t",
                                                                             dataType,
                                                                             strides,
                                                                             dims,
                                                                             isVirtual,
                                                                             valueType,
                                                                             valueOffset,
                                                                             isRuntimePassByValue);
    builder.Finish(attrOffset);
    return builder;
}

flatbuffers::FlatBufferBuilder
    buildPointwiseAttrBuffer(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode mode,
                             flatbuffers::Optional<float> reluLowerClip = flatbuffers::nullopt,
                             flatbuffers::Optional<float> reluUpperClip = flatbuffers::nullopt,
                             flatbuffers::Optional<float> reluLowerClipSlope = flatbuffers::nullopt)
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
                                                                          1);
    builder.Finish(attrOffset);
    return builder;
}

} // namespace

TEST(TestMiopenPointwiseTensorChecks, ValidatePointwiseIoTensorsAcceptsUniformFloatTensors)
{
    const std::vector<int64_t> dims = {1, 3, 4, 4};
    const std::vector<int64_t> strides = {48, 16, 4, 1};

    const auto b1 = buildTensorAttrBuffer(
        1, hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT, &dims, &strides);
    const auto b2 = buildTensorAttrBuffer(
        2, hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT, &dims, &strides);

    const auto* t1 = flatbuffers::GetRoot<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>(
        b1.GetBufferPointer());
    const auto* t2 = flatbuffers::GetRoot<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>(
        b2.GetBufferPointer());

    EXPECT_NO_THROW(pointwise_applicability::validatePointwiseIoTensors({t1, t2}, "Test"));
}

TEST(TestMiopenPointwiseTensorChecks, ValidatePointwiseIoTensorsRejectsVirtualTensor)
{
    const std::vector<int64_t> dims = {1, 3, 4, 4};
    const std::vector<int64_t> strides = {48, 16, 4, 1};

    const auto b1 = buildTensorAttrBuffer(1,
                                          hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                                          &dims,
                                          &strides,
                                          /*isVirtual=*/true);
    const auto* t1 = flatbuffers::GetRoot<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>(
        b1.GetBufferPointer());

    EXPECT_THROW(pointwise_applicability::validatePointwiseIoTensors({t1}, "Test"),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestMiopenPointwiseTensorChecks, ValidatePointwiseIoTensorsRejectsBakedValueTensor)
{
    const std::vector<int64_t> dims = {1, 3, 4, 4};
    const std::vector<int64_t> strides = {48, 16, 4, 1};

    const auto b1
        = buildTensorAttrBuffer(1,
                                hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                                &dims,
                                &strides,
                                /*isVirtual=*/false,
                                hipdnn_flatbuffers_sdk::data_objects::TensorValue::Float32Value);
    const auto* t1 = flatbuffers::GetRoot<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>(
        b1.GetBufferPointer());

    EXPECT_THROW(pointwise_applicability::validatePointwiseIoTensors({t1}, "Test"),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestMiopenPointwiseTensorChecks, ValidatePointwiseIoTensorsRejectsRuntimePassByValueTensor)
{
    const std::vector<int64_t> dims = {1, 3, 4, 4};
    const std::vector<int64_t> strides = {48, 16, 4, 1};

    const auto b1 = buildTensorAttrBuffer(1,
                                          hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                                          &dims,
                                          &strides,
                                          /*isVirtual=*/false,
                                          hipdnn_flatbuffers_sdk::data_objects::TensorValue::NONE,
                                          /*isRuntimePassByValue=*/true);
    const auto* t1 = flatbuffers::GetRoot<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>(
        b1.GetBufferPointer());

    EXPECT_THROW(pointwise_applicability::validatePointwiseIoTensors({t1}, "Test"),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestMiopenPointwiseTensorChecks, ValidatePointwiseIoTensorsRejectsUnsupportedDtype)
{
    const std::vector<int64_t> dims = {1, 3, 4, 4};
    const std::vector<int64_t> strides = {48, 16, 4, 1};

    const auto b1 = buildTensorAttrBuffer(
        1, hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16, &dims, &strides);
    const auto* t1 = flatbuffers::GetRoot<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>(
        b1.GetBufferPointer());

    EXPECT_THROW(pointwise_applicability::validatePointwiseIoTensors({t1}, "Test"),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestMiopenPointwiseTensorChecks, ValidatePointwiseIoTensorsRejectsMismatchedDtypes)
{
    const std::vector<int64_t> dims = {1, 3, 4, 4};
    const std::vector<int64_t> strides = {48, 16, 4, 1};

    const auto b1 = buildTensorAttrBuffer(
        1, hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT, &dims, &strides);
    const auto b2 = buildTensorAttrBuffer(
        2, hipdnn_flatbuffers_sdk::data_objects::DataType::HALF, &dims, &strides);

    const auto* t1 = flatbuffers::GetRoot<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>(
        b1.GetBufferPointer());
    const auto* t2 = flatbuffers::GetRoot<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>(
        b2.GetBufferPointer());

    EXPECT_THROW(pointwise_applicability::validatePointwiseIoTensors({t1, t2}, "Test"),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestMiopenPointwiseTensorChecks, ValidatePointwiseIoTensorsRejectsNullDims)
{
    const std::vector<int64_t> strides = {48, 16, 4, 1};

    const auto b1 = buildTensorAttrBuffer(
        1, hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT, nullptr, &strides);
    const auto* t1 = flatbuffers::GetRoot<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>(
        b1.GetBufferPointer());

    EXPECT_THROW(pointwise_applicability::validatePointwiseIoTensors({t1}, "Test"),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestMiopenPointwiseTensorChecks, ValidatePointwiseIoTensorsRejectsNullStrides)
{
    const std::vector<int64_t> dims = {1, 3, 4, 4};

    const auto b1 = buildTensorAttrBuffer(
        1, hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT, &dims, nullptr);
    const auto* t1 = flatbuffers::GetRoot<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>(
        b1.GetBufferPointer());

    EXPECT_THROW(pointwise_applicability::validatePointwiseIoTensors({t1}, "Test"),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestMiopenPointwiseTensorChecks, ValidatePointwiseIoTensorsRejectsDimsStridesSizeMismatch)
{
    const std::vector<int64_t> dims = {1, 3, 4, 4};
    const std::vector<int64_t> strides = {16, 4, 1};

    const auto b1 = buildTensorAttrBuffer(
        1, hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT, &dims, &strides);
    const auto* t1 = flatbuffers::GetRoot<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>(
        b1.GetBufferPointer());

    EXPECT_THROW(pointwise_applicability::validatePointwiseIoTensors({t1}, "Test"),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestMiopenPointwiseTensorChecks, CheckReluParamsSupportedAcceptsValidCombinations)
{
    using hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes;
    using hipdnn_flatbuffers_sdk::data_objects::PointwiseMode;

    struct Case
    {
        PointwiseMode mode;
        flatbuffers::Optional<float> lowerClip;
        flatbuffers::Optional<float> upperClip;
        flatbuffers::Optional<float> slope;
    };

    const std::vector<Case> cases = {
        {PointwiseMode::RELU_FWD, flatbuffers::nullopt, flatbuffers::nullopt, flatbuffers::nullopt},
        {PointwiseMode::RELU_BWD, 0.0f, flatbuffers::nullopt, flatbuffers::nullopt},
        {PointwiseMode::RELU_BWD, flatbuffers::nullopt, 6.0f, flatbuffers::nullopt},
        {PointwiseMode::RELU_BWD, flatbuffers::nullopt, 6.0f, 0.0f},
        {PointwiseMode::RELU_BWD, -1.0f, 6.0f, flatbuffers::nullopt},
        {PointwiseMode::RELU_BWD, -1.0f, 6.0f, 0.0f},
        {PointwiseMode::RELU_BWD, 0.5f, flatbuffers::nullopt, flatbuffers::nullopt},
        {PointwiseMode::RELU_BWD, 0.5f, flatbuffers::nullopt, 0.0f},
        {PointwiseMode::RELU_BWD, flatbuffers::nullopt, flatbuffers::nullopt, 0.125f},
        {PointwiseMode::RELU_BWD, 0.0f, flatbuffers::nullopt, 0.125f},
    };

    for(const auto& c : cases)
    {
        const auto buf = buildPointwiseAttrBuffer(c.mode, c.lowerClip, c.upperClip, c.slope);
        const auto* attrs = flatbuffers::GetRoot<PointwiseAttributes>(buf.GetBufferPointer());
        EXPECT_NO_THROW(pointwise_applicability::checkReluParamsSupported(*attrs, "TestOp"));
    }
}

TEST(TestMiopenPointwiseTensorChecks, CheckReluParamsSupportedRejectsUnsupportedCombinations)
{
    using hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes;
    using hipdnn_flatbuffers_sdk::data_objects::PointwiseMode;

    struct Case
    {
        flatbuffers::Optional<float> lowerClip;
        flatbuffers::Optional<float> upperClip;
        flatbuffers::Optional<float> slope;
    };

    const std::vector<Case> cases = {
        {-1.0f, 6.0f, 0.1f},
        {flatbuffers::nullopt, 6.0f, 0.1f},
        {0.5f, flatbuffers::nullopt, 0.1f},
    };

    for(const auto& c : cases)
    {
        const auto buf
            = buildPointwiseAttrBuffer(PointwiseMode::RELU_BWD, c.lowerClip, c.upperClip, c.slope);
        const auto* attrs = flatbuffers::GetRoot<PointwiseAttributes>(buf.GetBufferPointer());
        try
        {
            pointwise_applicability::checkReluParamsSupported(*attrs, "TestOp");
            FAIL() << "Expected HipdnnPluginException";
        }
        catch(const hipdnn_plugin_sdk::HipdnnPluginException& ex)
        {
            EXPECT_EQ(ex.getStatus(), HIPDNN_PLUGIN_STATUS_BAD_PARAM);
            EXPECT_NE(std::string(ex.what()).find("TestOp:"), std::string::npos);
        }
    }
}
