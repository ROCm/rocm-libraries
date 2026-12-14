// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "MiopenTensor.hpp"
#include <gtest/gtest.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <limits>
#include <vector>

using namespace miopen_plugin;

TEST(TestMiopenTensor, CanCreateAndDestroy)
{
    // Use a real tensor attributes from a valid batchnorm graph
    const auto builder = hipdnn_test_sdk::utilities::createValidBatchnormInferenceGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    // Get the first tensor attributes from the tensor map
    const auto& tensorMap = graph.getTensorMap();
    ASSERT_FALSE(tensorMap.empty());
    const auto* tensorAttr = tensorMap.begin()->second;
    ASSERT_NE(tensorAttr, nullptr);

    // Construct and destroy MiopenTensor
    EXPECT_NO_THROW({
        const MiopenTensor tensor(*tensorAttr);
        EXPECT_EQ(tensor.uid(), tensorAttr->uid());
        EXPECT_NE(tensor.tensorDescriptor(), nullptr);
    });
}

TEST(TestMiopenTensor, TensorDescriptorIsValid)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidBatchnormInferenceGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& tensorMap = graph.getTensorMap();
    ASSERT_FALSE(tensorMap.empty());
    const auto* tensorAttr = tensorMap.begin()->second;
    const MiopenTensor tensor(*tensorAttr);

    // The descriptor should be non-null and can be used in MIOpen API calls
    EXPECT_NE(tensor.tensorDescriptor(), nullptr);
}

TEST(TestMiopenTensor, ConstructorWithDimsAndStridesSucceeds)
{
    constexpr int64_t UID = 42;
    const std::vector<int64_t> dims = {2, 16, 224};
    const std::vector<int64_t> strides = {static_cast<int64_t>(16) * 224, 224, 1};

    EXPECT_NO_THROW({
        const MiopenTensor tensor(
            UID, hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT, dims, strides);
        EXPECT_NE(tensor.tensorDescriptor(), nullptr);
    });
}

TEST(TestMiopenTensor, ConstructorThrowsOnDimsStridesSizeMismatch)
{
    constexpr int64_t UID = 1;
    const std::vector<int64_t> dims = {2, 16, 224};
    const std::vector<int64_t> strides = {224, 1}; // Wrong size

    EXPECT_THROW(
        MiopenTensor(UID, hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT, dims, strides),
        hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestMiopenTensor, ConstructorThrowsOnNegativeDimension)
{
    constexpr int64_t UID = 1;
    const std::vector<int64_t> dims = {2, -16, 224}; // Negative dimension
    const std::vector<int64_t> strides = {static_cast<int64_t>(16) * 224, 224, 1};

    EXPECT_THROW(
        MiopenTensor(UID, hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT, dims, strides),
        hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestMiopenTensor, ConstructorThrowsOnNegativeStride)
{
    constexpr int64_t UID = 1;
    const std::vector<int64_t> dims = {2, 16, 224};
    const std::vector<int64_t> strides
        = {static_cast<int64_t>(16) * 224, -224, 1}; // Negative stride

    EXPECT_THROW(
        MiopenTensor(UID, hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT, dims, strides),
        hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestMiopenTensor, ConstructorSetsCorrectUid)
{
    constexpr int64_t EXPECTED_UID = 12345;
    const std::vector<int64_t> dims = {2, 16};
    const std::vector<int64_t> strides = {16, 1};

    const MiopenTensor tensor(
        EXPECTED_UID, hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT, dims, strides);

    EXPECT_EQ(tensor.uid(), EXPECTED_UID);
}

TEST(TestMiopenTensor, CreateWithLayoutBuildsNdhwcDescriptor)
{
    constexpr int64_t UID = 77;
    const std::vector<int64_t> dims = {2, 4, 3, 5, 7};
    const auto tensor = MiopenTensor::createWithLayout(
        UID, hipdnn_flatbuffers_sdk::data_objects::DataType::HALF, miopenTensorNDHWC, dims);

    EXPECT_EQ(tensor.uid(), UID);
    ASSERT_NE(tensor.tensorDescriptor(), nullptr);

    int numDims = 0;
    ASSERT_EQ(miopenGetTensorDescriptorSize(tensor.tensorDescriptor(), &numDims),
              miopenStatusSuccess);
    ASSERT_EQ(numDims, 5);

    miopenDataType_t dtype = miopenFloat;
    std::vector<int> outDims(5, 0);
    std::vector<int> outStrides(5, 0);
    ASSERT_EQ(miopenGetTensorDescriptor(
                  tensor.tensorDescriptor(), &dtype, outDims.data(), outStrides.data()),
              miopenStatusSuccess);
    EXPECT_EQ(dtype, miopenHalf);
    EXPECT_EQ(outDims, (std::vector<int>{2, 4, 3, 5, 7}));
    EXPECT_EQ(outStrides, (std::vector<int>{420, 1, 140, 28, 4}));
}

TEST(TestMiopenTensor, CreateWithLayoutHandlesDegenerateNdhwcDims)
{
    constexpr int64_t UID = 88;
    const std::vector<int64_t> dims = {2, 1, 3, 4, 1};
    const auto tensor = MiopenTensor::createWithLayout(
        UID, hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT, miopenTensorNDHWC, dims);

    miopenDataType_t dtype = miopenHalf;
    std::vector<int> outDims(5, 0);
    std::vector<int> outStrides(5, 0);
    ASSERT_EQ(miopenGetTensorDescriptor(
                  tensor.tensorDescriptor(), &dtype, outDims.data(), outStrides.data()),
              miopenStatusSuccess);
    EXPECT_EQ(dtype, miopenFloat);
    EXPECT_EQ(outDims, (std::vector<int>{2, 1, 3, 4, 1}));
    EXPECT_EQ(outStrides, (std::vector<int>{12, 1, 4, 1, 1}));
}

TEST(TestMiopenTensor, CreateWithLayoutThrowsBadParamOnInvalidDims)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    const int64_t overIntMax = static_cast<int64_t>(std::numeric_limits<int>::max()) + 1;

    for(const std::vector<int64_t>& badDims : std::vector<std::vector<int64_t>>{
            {},
            {1, 0, 1, 1, 1},
            {1, -2, 1, 1, 1},
            {1, overIntMax, 1, 1, 1},
        })
    {
        try
        {
            static_cast<void>(
                MiopenTensor::createWithLayout(1, DataType::FLOAT, miopenTensorNDHWC, badDims));
            FAIL() << "Expected HipdnnPluginException";
        }
        catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
        {
            EXPECT_EQ(e.getStatus(), HIPDNN_PLUGIN_STATUS_BAD_PARAM);
        }
    }
}
