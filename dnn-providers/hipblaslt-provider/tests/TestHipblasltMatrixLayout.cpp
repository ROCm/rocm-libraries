// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "HipblasltMatrixLayout.hpp"
#include <gtest/gtest.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/TensorAttributesWrapper.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>

#include <cstdint>
#include <limits>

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

// The attribute is an int32_t, so a count that does not fit must be refused, not truncated.
TEST(TestHipblasltMatrixLayout, SetBatchCountStoresTheCountOrThrows)
{
    HipblasltMatrixLayout matLayout(HIP_R_32F, 4, 4, 4);
    const auto storedCount = [&] {
        int32_t stored = -1;
        size_t sizeWritten = 0;
        EXPECT_EQ(hipblasLtMatrixLayoutGetAttribute(matLayout.matrixLayout(),
                                                    HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                                    &stored,
                                                    sizeof(stored),
                                                    &sizeWritten),
                  HIPBLAS_STATUS_SUCCESS);
        return stored;
    };

    constexpr int32_t maxCount = std::numeric_limits<int32_t>::max();
    matLayout.setBatchCount(maxCount);
    EXPECT_EQ(storedCount(), maxCount);

    matLayout.setBatchCount(2);
    for(const int64_t count : {int64_t{maxCount} + 1, (int64_t{1} << 32) + 3, int64_t{-1}})
    {
        EXPECT_THROW(matLayout.setBatchCount(count), hipdnn_plugin_sdk::HipdnnPluginException)
            << "count " << count;
        EXPECT_EQ(storedCount(), 2) << "count " << count;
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
