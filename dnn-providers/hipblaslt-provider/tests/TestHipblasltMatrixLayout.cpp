// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "HipblasltMatrixLayout.hpp"
#include <cstring>
#include <gtest/gtest.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/TensorAttributesWrapper.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <limits>

#ifdef HIPBLASLT_TEST_WRAP_LAYOUT_SET_ATTRIBUTE
namespace
{
struct LayoutAttributeCall
{
    hipblasLtMatrixLayoutAttribute_t attribute{};
    size_t size = 0;
    int32_t value = 0;
    int calls = 0;
};

thread_local LayoutAttributeCall* capturedLayoutAttribute = nullptr;
}

extern "C" hipblasStatus_t
    realMatrixLayoutSetAttribute(hipblasLtMatrixLayout_t layout,
                                 hipblasLtMatrixLayoutAttribute_t attribute,
                                 const void* value,
                                 size_t size) __asm__("__real_hipblasLtMatrixLayoutSetAttribute");

extern "C" hipblasStatus_t
    wrapMatrixLayoutSetAttribute(hipblasLtMatrixLayout_t layout,
                                 hipblasLtMatrixLayoutAttribute_t attribute,
                                 const void* value,
                                 size_t size) __asm__("__wrap_hipblasLtMatrixLayoutSetAttribute");

extern "C" hipblasStatus_t wrapMatrixLayoutSetAttribute(hipblasLtMatrixLayout_t layout,
                                                        hipblasLtMatrixLayoutAttribute_t attribute,
                                                        const void* value,
                                                        size_t size)
{
    if(capturedLayoutAttribute != nullptr)
    {
        capturedLayoutAttribute->attribute = attribute;
        capturedLayoutAttribute->size = size;
        ++capturedLayoutAttribute->calls;
        if(size == sizeof(int32_t))
        {
            std::memcpy(&capturedLayoutAttribute->value, value, size);
        }
    }
    return realMatrixLayoutSetAttribute(layout, attribute, value, size);
}
#endif
using namespace hipblaslt_plugin;

TEST(TestHipblasltMatrixLayout, CanCreateAndDestroy)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidMatmulGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& tensorMap = graph.getTensorMap();
    ASSERT_FALSE(tensorMap.empty());
    const auto* tensorAttr = tensorMap.begin()->second;
    ASSERT_NE(tensorAttr, nullptr);

    EXPECT_NO_THROW({
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::TensorAttributesWrapper tensorWrapper(
            tensorAttr);
        const HipblasltMatrixLayout matLayout(tensorWrapper);
        EXPECT_EQ(matLayout.uid(), tensorWrapper.uid());
        EXPECT_NE(matLayout.matrixLayout(), nullptr);
    });
}

TEST(TestHipblasltMatrixLayout, TensorDescriptorIsValid)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidMatmulGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& tensorMap = graph.getTensorMap();
    ASSERT_FALSE(tensorMap.empty());
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::TensorAttributesWrapper tensorWrapper(
        tensorMap.begin()->second);
    const HipblasltMatrixLayout matLayout(tensorWrapper);

    // The descriptor should be non-null and can be used in HipBLASLt API calls
    EXPECT_NE(matLayout.matrixLayout(), nullptr);
}

TEST(TestHipblasltMatrixLayout, CanCreateAndDestroyDefaultMatrix)
{
    EXPECT_NO_THROW({
        const HipblasltMatrixLayout matLayout;
        EXPECT_EQ(matLayout.uid(), 0);
        EXPECT_EQ(matLayout.matrixLayout(), nullptr);
    });
}

TEST(TestHipblasltMatrixLayout, RawDimensionsCreatesValidLayout)
{
    EXPECT_NO_THROW({
        // Byte (R_8I) layout from explicit dims, as used for scale transposes.
        const HipblasltMatrixLayout matLayout(HIP_R_8I, 4, 16, 4);
        // No associated tensor, so uid defaults to 0 while the handle is valid.
        EXPECT_EQ(matLayout.uid(), 0);
        EXPECT_NE(matLayout.matrixLayout(), nullptr);
    });
}

TEST(TestHipblasltMatrixLayout, TensorWithEmptyShape)
{
    const std::vector<int64_t> strides = {1};

    flatbuffers::FlatBufferBuilder builder;
    const auto attrOffset = hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 1, "", hipdnn_flatbuffers_sdk::data_objects::DataType::UNSET, &strides, nullptr);
    builder.Finish(attrOffset);

    auto attrPtr = flatbuffers::GetRoot<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>(
        builder.GetBufferPointer());

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::TensorAttributesWrapper tensorWrapper(
        attrPtr);
    EXPECT_THROW(const HipblasltMatrixLayout matLayout(tensorWrapper), std::invalid_argument);
}

TEST(TestHipblasltMatrixLayout, TensorWithEmptyStride)
{
    const std::vector<int64_t> dims = {10, 16};

    flatbuffers::FlatBufferBuilder builder;
    const auto attrOffset = hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 1, "", hipdnn_flatbuffers_sdk::data_objects::DataType::UNSET, nullptr, &dims);
    builder.Finish(attrOffset);

    auto attrPtr = flatbuffers::GetRoot<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>(
        builder.GetBufferPointer());

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::TensorAttributesWrapper tensorWrapper(
        attrPtr);
    EXPECT_THROW(const HipblasltMatrixLayout matLayout(tensorWrapper), std::invalid_argument);
}

TEST(TestHipblasltMatrixLayout, TensorWithInvalidShapeRank)
{
    const std::vector<int64_t> dims = {10};
    const std::vector<int64_t> strides = {1};

    flatbuffers::FlatBufferBuilder builder;
    const auto attrOffset = hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 1, "", hipdnn_flatbuffers_sdk::data_objects::DataType::UNSET, &strides, &dims);
    builder.Finish(attrOffset);

    auto attrPtr = flatbuffers::GetRoot<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>(
        builder.GetBufferPointer());

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::TensorAttributesWrapper tensorWrapper(
        attrPtr);
    EXPECT_THROW(const HipblasltMatrixLayout matLayout(tensorWrapper),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestHipblasltMatrixLayout, TensorWithInvalidMatrixType)
{
    const std::vector<int64_t> dims = {8, 2, 4};
    const std::vector<int64_t> strides = {1, 8, 16};

    flatbuffers::FlatBufferBuilder builder;
    const auto attrOffset = hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, 1, "", hipdnn_flatbuffers_sdk::data_objects::DataType::UNSET, &strides, &dims);
    builder.Finish(attrOffset);

    auto attrPtr = flatbuffers::GetRoot<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>(
        builder.GetBufferPointer());

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::TensorAttributesWrapper tensorWrapper(
        attrPtr);
    EXPECT_THROW(const HipblasltMatrixLayout matLayout(tensorWrapper),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestHipblasltMatrixLayout, SetBatchCount)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidMatmulGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& tensorMap = graph.getTensorMap();
    ASSERT_FALSE(tensorMap.empty());
    const auto* tensorAttr = tensorMap.begin()->second;

    EXPECT_NO_THROW({
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::TensorAttributesWrapper tensorWrapper(
            tensorAttr);
        HipblasltMatrixLayout matLayout(tensorWrapper);
        matLayout.setBatchCount(2);
    });
}

#ifdef HIPBLASLT_TEST_WRAP_LAYOUT_SET_ATTRIBUTE
TEST(TestHipblasltMatrixLayout, BatchCountUsesInt32Attribute)
{
    HipblasltMatrixLayout layout(HIP_R_32F, 1, 1, 1);
    for(const int64_t count :
        {int64_t{1}, int64_t{2}, int64_t{std::numeric_limits<int32_t>::max()}})
    {
        LayoutAttributeCall call;
        capturedLayoutAttribute = &call;
        EXPECT_NO_THROW(layout.setBatchCount(count));
        capturedLayoutAttribute = nullptr;
        EXPECT_EQ(call.calls, 1);
        EXPECT_EQ(call.attribute, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT);
        EXPECT_EQ(call.size, sizeof(int32_t));
        EXPECT_EQ(call.value, count);
    }
    for(const int64_t count :
        {int64_t{-1}, int64_t{std::numeric_limits<int32_t>::max()} + 1, (int64_t{1} << 32) + 1})
    {
        LayoutAttributeCall call;
        capturedLayoutAttribute = &call;
        EXPECT_THROW(layout.setBatchCount(count), hipdnn_plugin_sdk::HipdnnPluginException);
        capturedLayoutAttribute = nullptr;
        EXPECT_EQ(call.calls, 0);
    }
}
#endif

TEST(TestHipblasltMatrixLayout, BatchCountBoundaries)
{
    HipblasltMatrixLayout layout(HIP_R_32F, 1, 1, 1);
    for(const int64_t count :
        {int64_t{1}, int64_t{2}, int64_t{std::numeric_limits<int32_t>::max()}})
    {
        ASSERT_NO_THROW(layout.setBatchCount(count));
        int32_t actual = 0;
        size_t written = 0;
        ASSERT_EQ(hipblasLtMatrixLayoutGetAttribute(layout.matrixLayout(),
                                                    HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                                    &actual,
                                                    sizeof(actual),
                                                    &written),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(written, sizeof(int32_t));
        EXPECT_EQ(actual, count);
    }

    for(const int64_t count :
        {int64_t{-1}, int64_t{std::numeric_limits<int32_t>::max()} + 1, (int64_t{1} << 32) + 1})
    {
        try
        {
            layout.setBatchCount(count);
            FAIL() << "Accepted batch count " << count;
        }
        catch(const hipdnn_plugin_sdk::HipdnnPluginException& error)
        {
            EXPECT_EQ(error.getStatus(), HIPDNN_PLUGIN_STATUS_BAD_PARAM);
        }
    }
}

TEST(TestHipblasltMatrixLayout, setStridedBatchOffset)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidMatmulGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& tensorMap = graph.getTensorMap();
    ASSERT_FALSE(tensorMap.empty());
    const auto* tensorAttr = tensorMap.begin()->second;

    EXPECT_NO_THROW({
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::TensorAttributesWrapper tensorWrapper(
            tensorAttr);
        HipblasltMatrixLayout matLayout(tensorWrapper);
        matLayout.setStridedBatchOffset(2);
    });
}

namespace
{
// Builds a FLOAT tensor with the given dims and strides and keeps the builder alive.
struct FloatTensorHolder
{
    flatbuffers::FlatBufferBuilder builder;
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* attrs = nullptr;

    FloatTensorHolder(const std::vector<int64_t>& dims, const std::vector<int64_t>& strides)
    {
        builder.Finish(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
            builder,
            1,
            "t",
            hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
            &strides,
            &dims));
        attrs = flatbuffers::GetRoot<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>(
            builder.GetBufferPointer());
    }
};
} // namespace

TEST(TestHipblasltMatrixLayout, NegativeLeadingDimensionThrows)
{
    struct Row
    {
        std::vector<int64_t> dims;
        std::vector<int64_t> strides;
    };

    const std::vector<Row> rows = {
        // Row-major: the leading dimension is the row stride.
        {{6, 8}, {-1, 1}},
        {{2, 6, 8}, {48, -1, 1}},
        // Column-major: the leading dimension is the column stride.
        {{6, 8}, {1, -1}},
        {{2, 6, 8}, {48, 1, -1}},
    };

    for(const auto& row : rows)
    {
        const FloatTensorHolder holder(row.dims, row.strides);
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::TensorAttributesWrapper tensorWrapper(
            holder.attrs);
        EXPECT_THROW(const HipblasltMatrixLayout matLayout(tensorWrapper),
                     hipdnn_plugin_sdk::HipdnnPluginException)
            << "strides " << row.strides[row.strides.size() - 2] << ","
            << row.strides[row.strides.size() - 1];
    }
}

// Fails if a zero leading dimension, which hipBLASLt computes correctly for a broadcast
// operand, is rejected by the layout.
TEST(TestHipblasltMatrixLayout, ZeroLeadingDimensionIsAccepted)
{
    struct Row
    {
        std::vector<int64_t> dims;
        std::vector<int64_t> strides;
    };

    const std::vector<Row> rows = {
        {{6, 8}, {0, 1}},
        {{2, 6, 8}, {48, 0, 1}},
        {{6, 8}, {1, 0}},
        {{2, 6, 8}, {48, 1, 0}},
    };

    for(const auto& row : rows)
    {
        const FloatTensorHolder holder(row.dims, row.strides);
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::TensorAttributesWrapper tensorWrapper(
            holder.attrs);
        EXPECT_NO_THROW({
            const HipblasltMatrixLayout matLayout(tensorWrapper);
            EXPECT_NE(matLayout.matrixLayout(), nullptr);
        }) << "strides "
           << row.strides[row.strides.size() - 2] << "," << row.strides[row.strides.size() - 1];
    }
}

TEST(TestHipblasltMatrixLayout, NonPositiveStrideOfSizeOneDimIsNotALeadingDimension)
{
    struct Row
    {
        std::vector<int64_t> dims;
        std::vector<int64_t> strides;
    };

    const std::vector<Row> rows = {
        // A size-1 row count takes ld from the column count; its stride is ignored.
        {{1, 8}, {-1, 1}},
        {{1, 8}, {0, 1}},
        // A size-1 column count is row-major; the stride of that dim is ignored.
        {{6, 1}, {1, -5}},
        {{6, 1}, {1, 0}},
        {{1, 1}, {-3, -4}},
    };

    for(const auto& row : rows)
    {
        const FloatTensorHolder holder(row.dims, row.strides);
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::TensorAttributesWrapper tensorWrapper(
            holder.attrs);
        EXPECT_NO_THROW({
            const HipblasltMatrixLayout matLayout(tensorWrapper);
            EXPECT_NE(matLayout.matrixLayout(), nullptr);
        }) << "dims "
           << row.dims[0] << "x" << row.dims[1] << " strides " << row.strides[0] << ","
           << row.strides[1];
    }
}
